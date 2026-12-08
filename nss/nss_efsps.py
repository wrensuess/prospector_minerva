"""The model builder of the NSS fits (build: a FitModel from a prior file) and their summary
(summarise), used by nss_jax.py and the analysis scripts.

Fits are run with nss_jax.py. This file's own runner (run_nss; its command line is retired) was
the first prototype: blackjax nested slice sampling (NSS; Yallup, Kroupa & Handley 2026,
arXiv:2601.23252) over the unit cube u with log-likelihood
    L(u) = FitModel.loglike(FitModel.prior_transform(u)),
the efsps numpy code called UNCHANGED through jax.pure_callback, every batched call counted.
It cannot apply the prior file's A_V cap (av_cap) and refuses a prior with the cap on.
"""
import os
import sys
import time

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
import blackjax
from blackjax.ns.utils import finalise, log_weights

sys.path.insert(0, os.environ.get("EFSPS_PARENT", "/Users/wren/Projects/MINERVA/efsps-photfit"))
from efsps_photfit import config as C
from efsps_photfit.catalog import read_catalog
from efsps_photfit.emulator import PhotEmulator, EmulatorRefusal
from efsps_photfit.fit import weighted_quantiles
from efsps_photfit.model import FitModel, table_for_run

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit_config import EMULATOR                                     # noqa: E402


class CallbackLikelihood:
    """Unit-cube rows -> efsps log-likelihood, in numpy batches. Counts the work."""

    def __init__(self, model):
        self.model = model
        self.n_calls = 0
        self.n_rows = 0          # rows handed to numpy (inside the cube)
        self.n_rows_outside = 0  # rows outside the cube: -inf without evaluation
        self.seconds = 0.0

    def _one(self, theta_row):
        try:
            return float(self.model.loglike(theta_row[None, :])[0])
        except EmulatorRefusal:
            return -np.inf

    def __call__(self, u):
        t0 = time.perf_counter()
        u = np.asarray(u, dtype=float)
        shape = u.shape[:-1]
        u = u.reshape(-1, u.shape[-1])
        out = np.full(u.shape[0], -np.inf)
        inside = np.all((u >= 0.0) & (u <= 1.0), axis=1)
        if inside.any():
            theta = self.model.prior_transform(u[inside])
            try:
                ll = self.model.loglike(theta)
            except EmulatorRefusal:
                ll = np.array([self._one(t) for t in theta])
            out[inside] = np.where(np.isfinite(ll), ll, -np.inf)
        self.n_calls += 1
        self.n_rows += int(inside.sum())
        self.n_rows_outside += int((~inside).sum())
        self.seconds += time.perf_counter() - t0
        return out.reshape(shape)


def build(phot, fix_z=None, z_window=None, priors=None, emu=None):
    """FitModel for one galaxy with the prior of a prior file (fit_config.py).

    priors: a path, a fit_config.PriorConfig, or None for priors/production.toml. Its zred must
    be resolved (a catalogue redshift: PriorConfig.resolve_redshift, as nss_jax.py does).
    fix_z / z_window: a programmatic redshift override for analysis scripts, applied to the
    config before building (PriorConfig.with_redshift), so model.nss_prior_config, and any
    prior stored from it, shows what was used. The efsps table comes from the prior through
    efsps's own config.apply_overrides, the NSS-only kinds and the chained z / mass priors
    through nss_priors.apply_nss_priors. The prior is checked against this emulator's inputs
    and trained ranges first.

    emu: an already loaded PhotEmulator to reuse (nss_jax.py --worker: one per process), used
    only if it is the production emulator file with exactly the photometry's band list, in
    order; otherwise (or None) the emulator is loaded here."""
    import fit_config
    from nss_priors import apply_nss_priors
    if not reusable_emulator(emu, phot.bands):
        emu = PhotEmulator(EMULATOR, bands=phot.bands, expected_md5=list(C.KNOWN_EMULATOR_MD5))
    cfg = fit_config.as_config(priors, limits=fit_config.limits_of(emu))
    if fit_config.limits_of(emu) != cfg.limits:
        raise fit_config.PriorConfigError("the prior config was checked against another "
                                          "emulator's inputs or ranges")
    cfg = cfg.with_redshift(fixed=fix_z, window=z_window)
    model = FitModel(emu, phot.bands, phot.flux, phot.err, phot.mu, table=cfg.efsps_table(),
                     nzsfh=cfg.nzsfh())
    return apply_nss_priors(model, cfg)


def reusable_emulator(emu, bands):
    """True if emu (a PhotEmulator or None) can stand in for a fresh load for this band list:
    the same file (EMULATOR) with a validated md5, the same bands in the same order, float64."""
    return (emu is not None and os.path.abspath(emu.path) == os.path.abspath(EMULATOR)
            and emu.md5 in C.KNOWN_EMULATOR_MD5 and list(emu.bands) == list(bands)
            and emu.dtype == np.float64)


def run_nss(model, n_live, num_delete, num_inner_steps, seed, termination=-3.0,
            max_seconds=np.inf, log_every=50):
    if model.nss_prior_config.dust_cap() is not None:
        raise ValueError(f"{model.nss_prior_config.label()} sets av_cap (the A_V cap), which this "
                         "numpy-callback runner cannot apply: use nss_jax.py")
    cb = CallbackLikelihood(model)
    d = model.n_dim

    def loglike(u):
        return jax.pure_callback(cb, jax.ShapeDtypeStruct(u.shape[:-1], jnp.float64), u,
                                 vmap_method="broadcast_all")

    def logprior(u):
        return jnp.where(jnp.all((u >= 0.0) & (u <= 1.0)), 0.0, -jnp.inf)

    algo = blackjax.nss(logprior_fn=logprior, loglikelihood_fn=loglike,
                        num_inner_steps=num_inner_steps, num_delete=num_delete)
    key = jax.random.PRNGKey(seed)
    key, k0 = jax.random.split(key)
    state = algo.init(jax.random.uniform(k0, (n_live, d), dtype=jnp.float64))
    step = jax.jit(algo.step)

    dead, it, t0 = [], 0, time.time()
    timed_out = False
    while not (state.integrator.logZ_live - state.integrator.logZ < termination):
        key, sub = jax.random.split(key)
        state, info = step(sub, state)
        dead.append(info)
        it += 1
        if it % log_every == 0:
            print(f"  it {it:6d}  logZ {float(state.integrator.logZ):9.2f}  "
                  f"max logL {float(state.particles.loglikelihood.max()):9.2f}  "
                  f"rows {cb.n_rows:>10d}  {time.time() - t0:7.0f} s", flush=True)
        if time.time() - t0 > max_seconds:
            timed_out = True
            break
    wall = time.time() - t0

    final = finalise(state, dead)
    key, kw = jax.random.split(key)
    logw = np.asarray(log_weights(kw, final, shape=100))         # (N, 100)
    logz_draws = np.asarray(jax.scipy.special.logsumexp(logw, axis=0))
    lw = logw.mean(axis=1)
    lw -= lw.max()
    w = np.exp(lw)
    w /= w.sum()
    u = np.asarray(final.particles.position)
    logl = np.asarray(final.particles.loglikelihood)
    return dict(u=u, logl=logl, w=w, logz_draws=logz_draws, iterations=it, wall_s=wall,
                timed_out=timed_out, cb=cb)


def _summary_head(model, res, phot, args, tag):
    """The summary entries that need no usable posterior weights."""
    w = res["w"]
    with np.errstate(invalid="ignore", divide="ignore"):    # NaN only for "nonfinite" runs
        ess = 1.0 / np.sum(w ** 2)
        logz, logz_err = float(np.mean(res["logz_draws"])), float(np.std(res["logz_draws"]))
    return {
        "id": phot.id, "tag": tag, "n_dim": model.n_dim, "n_bands_used": int(model.valid.sum()),
        "z_catalog": phot.z_catalog, "mu": phot.mu,
        "settings": {"n_live": args.n_live, "num_delete": args.num_delete,
                     "num_inner_steps": args.num_inner_steps, "seed": args.seed,
                     "termination": args.termination},
        "logZ": logz, "logZ_err": logz_err,
        "max_logL": float(res["logl"].max()),
        "chi2_at_max": None,
        "ess": float(ess), "n_dead": int(len(w)), "iterations": res["iterations"],
        "wall_s": res["wall_s"], "timed_out": res["timed_out"],
        "callback_calls": res["cb"].n_calls, "model_rows_evaluated": res["cb"].n_rows,
        "rows_outside_cube": res["cb"].n_rows_outside,
        "seconds_in_numpy_model": res["cb"].seconds,
    }


def summarise(model, res, phot, args, tag):
    """-> (summary dict, theta of every sample). A run with status "nonfinite" (nss_jax.py:
    no usable weights) gets the entries that need no weights, empty percentiles and
    theta None."""
    if res.get("status") == "nonfinite":
        out = _summary_head(model, res, phot, args, tag)
        out["percentiles"] = {}
        return out, None
    # sampling coordinates other than the standard cube (nss_jax --mass-coord marginal)
    # come with their own 26-d theta, including a posterior draw of logmass per sample
    theta = res["theta"] if "theta" in res else model.prior_transform(res["u"])
    w = res["w"]
    keep = w > 1e-8 * w.max()
    names = model.free
    out = _summary_head(model, res, phot, args, tag)
    out["percentiles"] = {n: weighted_quantiles(theta[keep, i], w[keep]) for i, n in enumerate(names)}
    best = theta[np.argmax(res["logl"])]
    fm, sig_emu, _ = model.model_fluxes(best[None, :])
    v = model.valid
    var = model._var_obs + sig_emu[0, v] ** 2
    out["chi2_at_max"] = float(np.sum((model._fv - fm[0, v]) ** 2 / var))
    if "zred" in model.col:
        z = theta[:, model.col["zred"]]
        edges = np.array([0.0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 10, 12, 15.1])
        frac = np.array([w[(z >= a) & (z < b)].sum() for a, b in zip(edges[:-1], edges[1:])])
        out["z_weight_by_bin"] = {f"{a:g}-{b:g}": float(f) for a, b, f in
                                  zip(edges[:-1], edges[1:], frac) if f > 1e-4}
        out["z_at_max_logL"] = float(best[model.col["zred"]])
    return out, theta


def main():
    raise SystemExit("nss_efsps.py no longer runs fits: its numpy-callback sampler cannot apply the "
                     "prior file's A_V cap (av_cap) and does not store the prior with the fit. Use "
                     "nss_jax.py (--catalog, --id, --priors FILE, ...).")


if __name__ == "__main__":
    main()
