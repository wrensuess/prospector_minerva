"""Run NSS fits of galaxy photometry: one galaxy, or a worker fitting a queue of galaxies.

One galaxy comes from the command line (--catalog, --id); a worker (--worker) fits queue items
one after another in one process. A fit builds the model (build_model.build), samples it with
nested slice sampling (the sampler from async_update.nss_algorithm; see --strategy) on the
pure-JAX likelihood (likelihood.JaxLogLike, or mass_integrated_likelihood.MassMarginal with the
mass integrated out), and writes a summary JSON <out>/<id>_<tag>.json plus, as asked, all weighted samples
(.npz), the stored posterior (_draws.npz) and the postprocessed products (_post.h5). The
summary reports wall time, and compile time separately.

Prior start (--n-prior-start N, N > n_live; default N = 1e6, 0 gives the standard start of
n_live random prior draws): draw N points from the prior, delete the worst N - n_live one at a
time WITHOUT replacement (no MCMC), and start NSS from the best n_live. This is ordinary nested
sampling with a live set that shrinks from N to n_live. The bookkeeping is split in two:
- discard phase: live counts N, N-1, ..., n_live+1 are known exactly. The handover contour is
  the last deleted point, the (n_live+1)-th best of N, so the volume left is
  X_h ~ Beta(n_live + 1, N - n_live), sampled exactly per Monte Carlo draw. The discards' own
  evidence uses the expected volumes.
- NSS phase: a standard run inside the constrained prior L > L* (its live points are iid
  uniform there). blackjax's weights for it are relative to that volume, and are scaled by X_h.
In both phases each sample's posterior weight is the mean of its Monte Carlo weights (its
likelihood times its expected volume element).
Termination uses the NSS-phase evidence alone, which is stricter than the total (the total
also includes the discard phase).

Only the best `keep_discards` discarded points keep their positions; the rest (the "dropped"
discards, ~989,000 at the defaults) enter logZ but have no stored position. Their posterior
weight (each ~ L / N, so the lowest-likelihood discards) is not always negligible: when the
posterior is broad (e.g. a lower-peak second redshift solution with a large prior volume) they
can hold a large share. With --resample-dropped M (default 10000) they are represented by M
draws from them with probability proportional to weight (systematic resampling with its own
random stream, positions regenerated from the prior start's keys), each carrying 1/M of their
weight, so the stored posterior is complete; the live set, every NSS iteration and logZ are the
same as with M = 0. The summary records the dropped share (prior_start.
log10_weight_fraction_dropped_discards) and the share missing from the stored posterior
(weight_fraction_unrepresented: 0 when resampled, the dropped share with M = 0, then warned
about in the log above 1%).

Compile once per process (fit_engine.py): the photometry is an argument of every compiled
function, and an engine per (band list, prior, settings) holds them, so a process fitting many
galaxies compiles once. With --mass-coord marginal, the prior start's network outputs are reused
by later galaxies on the same engine and seed.

Worker mode (--worker; the job scripts' fit lines, contract in blanca/README.md): fits queue items
`Q/<ID>_<PRIOR>_seed<SEED>` (one line `CATALOG ID PRIOR SEED OUTDIR`) until --max-fits fits have
started or the queue is empty; each fit as `run_fits.py --catalog CATALOG --id ID --tag
PRIOR_seedSEED --seed SEED --priors priors/PRIOR.toml --out OUTDIR <the worker's per-fit
options>` would run it, with its own log OUTDIR/<stem>.log, its rc in PD/<stem>.rc and its
_post.h5 queued for spectra (--spec-queue). See worker_main.
"""
import argparse
import os
import sys
import time
import traceback

_T_PROCESS0 = time.time()        # for the summary's process_elapsed_s (from the imports on)

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_model import build
from efsps_photfit.fit import weighted_quantiles
from efsps_photfit import config as C
from efsps_photfit.catalog import CatalogRefusal, _norm_id
from read_photometry import read_photometry
from likelihood import phot_args
from priors_nss import use_tabulated_mass_prior
from provenance import provenance, write_json_atomic
import posterior_store
import fit_engine
from async_update import STRATEGIES, nss_algorithm
from fit_engine import (ENGINES, EMULATORS, COMPILES, cube_logprior,
                        log_weights_fixed, finalise_np, logsumexp_np, PeakMemory)

#: Fit status in the summary JSON ("status"). Only "ok" is a finished fit whose posterior is
#: complete; pipeline_status.py treats "bad_input" as final (never retried) and anything
#: other than "ok" as not done; make_catalog.py writes non-"ok" fits as masked rows.
#:   ok         terminated normally, logZ / logZ_err / ESS finite, ESS > 0
#:   timed_out  stopped by --max-seconds (the summary's timed_out is true)
#:   capped     stopped by --max-iterations
#:   nonfinite  the termination criterion became NaN (e.g. every live point has
#:              log L = -inf), or logZ, logZ_err or ESS is not finite, or ESS = 0
#:   bad_input  deterministic input failure (id not in the catalogue, no usable band);
#:              written by main() with no fit and no logZ
STATUSES = ("ok", "timed_out", "capped", "nonfinite", "bad_input")


def _log1mexp(x):
    """log(1 - exp(x)) for x < 0."""
    return np.where(x > -0.693, np.log(-np.expm1(x)), np.log1p(-np.exp(x)))


#: default of --resample-dropped: posterior points drawn from the dropped discards by weight
RESAMPLE_DROPPED = 10000
#: folded into the prior start's key data to seed the resampling's own numpy stream (no jax key
#: is split or folded for it, so the live set, the NSS run and logZ do not depend on it)
_RESAMPLE_STREAM = 0x5D0B


def _regenerate_rows(key, idx, batch, d):
    """The prior draws with these original indices (prior_start's numbering: batch b = idx //
    batch, row idx % batch), regenerated exactly as prior_start's loop drew them:
    uniform(fold_in(key, b), (batch, d)) per batch, then those rows. -> (len(idx), d)."""
    idx = np.asarray(idx, np.int64)
    out = np.empty((idx.size, d))
    bs = idx // batch
    for b in np.unique(bs):
        sel = np.flatnonzero(bs == b)
        u = np.asarray(jax.random.uniform(jax.random.fold_in(key, int(b)), (batch, d),
                                          dtype=jnp.float64))
        out[sel] = u[idx[sel] - b * batch]
    return out


def _resample_dropped(key, order_dropped, logw_dropped_each, logw_dropped, n_res, batch, d):
    """Represent the dropped discards (original indices order_dropped, log weights
    logw_dropped_each, total logw_dropped) in the posterior. If there are no more of them than
    n_res: all of them, each with its own weight ("all"). Otherwise n_res systematic draws with
    probability proportional to weight (duplicates allowed), each carrying logw_dropped -
    log(n_res) ("resampled"). The resampling's random offset comes from its own numpy stream,
    seeded from the key's data and _RESAMPLE_STREAM (the key itself is not used up).
    -> (u, index into the dropped set, log w, how)."""
    n_drop = order_dropped.size
    if n_drop <= n_res:
        pick = np.flatnonzero(np.isfinite(logw_dropped_each))    # zero weight: left out
        lw, how = logw_dropped_each[pick], "all"
    else:
        p = np.exp(logw_dropped_each - logw_dropped)          # sums to 1 (up to rounding)
        cdf = np.cumsum(p)
        cdf /= cdf[-1]
        kd = (jax.random.key_data(key) if jnp.issubdtype(key.dtype, jax.dtypes.prng_key)
              else key)
        rng = np.random.default_rng([int(v) for v in np.asarray(kd, np.uint32).ravel()]
                                    + [_RESAMPLE_STREAM])
        pos = (rng.uniform() + np.arange(n_res)) / n_res
        pick = np.minimum(np.searchsorted(cdf, pos, side="right"), n_drop - 1)
        lw, how = np.full(n_res, logw_dropped - np.log(n_res)), "resampled"
    u = _regenerate_rows(key, order_dropped[pick], batch, d)
    return u, pick, lw, how


def prior_start(loglike_batch, d, n_live, n_total, key, batch=20000, keep_discards=10000,
                batch_eval=None, resample_dropped=0):
    """Evaluate n_total prior draws; return the best n_live as the first live set, plus
    the bookkeeping of the n_total - n_live points deleted without replacement.
    Batch b is u = uniform(fold_in(key, b), (batch, d)), ranked by loglike_batch(u), or by
    batch_eval(b, u) if given (fit_engine: the batch index finds cached network outputs).
    The best keep_discards discards keep their positions (kept_u, kept_l, kept_logw: by L,
    descending). resample_dropped = M > 0 also represents the rest (the "dropped" discards):
    res_u, res_l, res_logw are M draws from them by weight, each with weight logw_dropped -
    log M, or all of them with their own weights if there are no more than M (_resample_dropped);
    their positions are regenerated from the key. M = 0: none (res_* empty)."""
    n_batches = -(-n_total // batch)
    all_l = np.empty(n_total)
    m_keep = n_live + keep_discards
    buf_u, buf_l = np.empty((0, d)), np.empty(0)
    t0 = time.time()
    for b in range(n_batches):
        m = min(batch, n_total - b * batch)
        u = jax.random.uniform(jax.random.fold_in(key, b), (batch, d), dtype=jnp.float64)
        lb = np.asarray(loglike_batch(u) if batch_eval is None else batch_eval(b, u))[:m]
        u = np.asarray(u)[:m]
        all_l[b * batch:b * batch + m] = lb
        cu, cl = np.concatenate([buf_u, u]), np.concatenate([buf_l, lb])
        if cl.size > m_keep:
            idx = np.argpartition(-cl, m_keep - 1)[:m_keep]
            cu, cl = cu[idx], cl[idx]
        buf_u, buf_l = cu, cl
    eval_s = time.time() - t0
    order = np.argsort(buf_l)[::-1]
    buf_u, buf_l = buf_u[order], buf_l[order]

    # Discard phase: the k-th deletion (k = 1..N-n_live) happens with N-k+1 live points.
    # Expected log X after it is -sum_{j<=k} 1/(N-j+1); the shell is X_{k-1} - X_k, as in
    # blackjax's integrator. Done in chunks to keep memory at ~one copy of the N values.
    n_disc = n_total - n_live
    n_kept = min(keep_discards, n_disc)
    cut = n_disc - n_kept                                 # first index whose position is kept
    resample = resample_dropped > 0 and cut > 0
    if resample:
        # the same ascending values, plus each one's original index (to regenerate its draw)
        order = np.argsort(all_l)
        all_l = all_l[order]
        drop_logw = np.empty(cut)                         # log weight of each dropped discard
    else:
        all_l.sort()                                      # ascending = deletion order
    logz_disc = logw_dropped = -np.inf
    kept_logw_asc = np.empty(n_kept)
    logx_prev, chunk = 0.0, 1_000_000
    for a in range(0, n_disc, chunk):
        b = min(a + chunk, n_disc)
        n_i = (n_total - np.arange(a, b)).astype(float)
        logx = logx_prev - np.cumsum(1.0 / n_i)
        prev = np.concatenate([[logx_prev], logx[:-1]])
        logw = all_l[a:b] + prev + _log1mexp(-1.0 / n_i)
        logw = np.where(np.isfinite(logw), logw, -np.inf)
        logz_disc = np.logaddexp(logz_disc, np.logaddexp.reduce(logw))
        if a < cut:
            logw_dropped = np.logaddexp(logw_dropped, np.logaddexp.reduce(logw[:max(cut - a, 0)]))
            if resample:
                drop_logw[a:min(b, cut)] = logw[:min(b, cut) - a]
        if b > cut:
            lo = max(cut, a)
            kept_logw_asc[lo - cut:b - cut] = logw[lo - a:]
        logx_prev = logx[-1]
    logx_end = logx_prev
    kept_l = buf_l[n_live:n_live + n_kept]                # descending = last deletions first
    kept_logw = kept_logw_asc[::-1].copy()
    res_u, res_l, res_logw, res_how, resample_s = np.empty((0, d)), np.empty(0), np.empty(0), \
        "none", 0.0
    if resample and np.isfinite(logw_dropped):
        t1 = time.time()
        res_u, pick, res_logw, res_how = _resample_dropped(
            key, order[:cut], drop_logw, logw_dropped, int(resample_dropped), batch, d)
        res_l = all_l[pick]                               # all_l is in the sorted order here
        resample_s = time.time() - t1
    return dict(live_u=buf_u[:n_live], threshold=float(buf_l[n_live - 1]),
                kept_u=buf_u[n_live:n_live + n_kept], kept_l=kept_l, kept_logw=kept_logw,
                logz_disc=float(logz_disc), logw_dropped=float(logw_dropped),
                logx_expected=float(logx_end), eval_s=eval_s,
                n_total=n_total, n_live=n_live, n_dropped=int(cut),
                res_u=res_u, res_l=res_l, res_logw=res_logw, res_how=res_how,
                resample_s=resample_s)


def run_nss_jax(model, n_live, num_delete, num_inner_steps, seed, termination=-3.0,
                max_seconds=np.inf, log_every=50, n_prior_start=None, prior_batch=20000,
                strategy="async",     # async_update.STRATEGIES (part of the engine key)
                keep_discards=10000, mass_coord="cdf", dust_cap=None, max_iterations=None,
                engines=None, phot=None, resample_dropped=RESAMPLE_DROPPED):
    """One galaxy's NSS run (_nss_run) on an engine compiled once per process.

    dust_cap: None (default) = the A_V cap of the prior the model was built from
    (model.nss_prior_config, the prior file's av_cap); "none" = no cap; a dict (dust2 units)
    replaces it (mass_integrated_likelihood.model_dust_cap). The cap lives in the mass integral, so
    mass_coord "cdf" refuses a prior whose av_cap is on.

    The compiled functions come from an engine (fit_engine.py) of `engines` (default the
    process's fit_engine.ENGINES), built on first use and reused by every later call with the
    same band list, prior side and settings; phot (likelihood.PhotArgs) defaults to the model's
    own photometry. res["engine"] says whether the engine was reused and what this call
    compiled."""
    from mass_integrated_likelihood import model_dust_cap
    if model_dust_cap(model, dust_cap) is not None and mass_coord != "marginal":
        raise ValueError("the prior's A_V cap (av_cap) is applied only with --mass-coord "
                         f"marginal, not {mass_coord}; use a prior file with av_cap = \"none\"")
    if mass_coord not in ("cdf", "marginal"):
        raise ValueError(f"unknown mass coordinate {mass_coord!r}")
    engines = ENGINES if engines is None else engines
    c0 = COMPILES.snapshot()
    eng, how = engines.get(model, mass_coord, n_live, num_delete, num_inner_steps, prior_batch,
                           strategy=strategy,
                           dust_cap=dust_cap)
    eng_compile0 = eng.compile_s
    phot = phot_args(model) if phot is None else phot
    sampler = eng.sampler(phot)
    res = _nss_run(sampler, n_live, seed, termination, max_seconds, log_every, n_prior_start,
                   prior_batch, keep_discards, max_iterations, resample_dropped)
    res["emu_dtype"] = eng.emu_dtype
    if mass_coord == "marginal":
        res["mass_integrated_likelihood"] = eng.mm
        if res["status"] != "nonfinite":       # no usable weights: no mass draws (summary only)
            # the mass posterior: one draw of logmass from L(m, x) q(m; x) per sample
            m = eng.mass_draws(res["u"], seed, phot)
            res["theta"] = eng.theta(res["u"], m)
            res["logmass_draws"] = m
    eng.n_fits += 1
    c1 = COMPILES.snapshot()
    res["engine"] = {
        "reused": how == "reused", "how": how,
        "key": {"bands": len(eng.key[0]), "prior_sha256": eng.key[1], "emulator_md5": eng.key[2],
                "mass_coord": eng.key[3], "mass_prior": eng.key[4], "n_live": eng.key[5],
                "num_delete": eng.key[6], "num_inner_steps": eng.key[7],
                "strategy": eng.key[10],
                "prior_batch": eng.key[8], "emu_dtype": eng.key[9]},
        "prior_fingerprint": eng.fingerprint,
        "build_s": eng.build_s if how != "reused" else 0.0,
        "compile_once_s": eng.compile_s,
        "compile_s_this_fit": eng.compile_s - eng_compile0 + (eng.build_s if how != "reused" else 0.0),
        "prior_draw_cache": sampler.cache_info.get("cache", "off"),
        "prior_draw_cache_mb": eng.cache_mb(),
        "fits_on_engine": eng.n_fits,
        "engines_built_in_process": engines.n_built,
        # XLA compiles: of this call (sampling, mass draws, theta), then (fit_one) of the whole
        # fit from the model's build to the json, and of the process so far
        "xla_compiles_run": c1[0] - c0[0],
        "xla_compiles_this_fit": c1[0] - c0[0],
        "xla_compile_s_this_fit": c1[1] - c0[1],
        "xla_compiles_process": c1[0],
        "xla_compile_s_process": c1[1]}
    return res


class _PlainSampler:
    """run_nss_core's functions of u, compiled for this call (no photometry argument)."""

    def __init__(self, loglike, d, num_inner_steps, num_delete, logprior, d_u, loglike_u, to_x,
                 strategy="async"):
        self.loglike_u = loglike_u
        self.d, self.d_u = d, d_u
        self.other = to_x is not None
        self._to_x = to_x
        self.algo = nss_algorithm(logprior, loglike, num_inner_steps, num_delete, strategy=strategy)
        self.cache_info = {"cache": "off"}

    def prior_evaluator(self, k0, n_total, batch):
        t0 = time.time()
        f = jax.jit(jax.vmap(self.loglike_u)).lower(
            jnp.zeros((batch, self.d_u), jnp.float64)).compile()
        return (lambda b, u: f(u)), time.time() - t0

    def prior_done(self):
        pass

    def to_x(self, U):
        return self._to_x(U)

    def init(self, live0):
        return jax.jit(self.algo.init)(live0)

    def compile_step(self, key, state):
        return jax.jit(self.algo.step).lower(key, state).compile()


def run_nss_core(loglike, d, n_live, num_delete, num_inner_steps, seed, termination=-3.0,
                 max_seconds=np.inf, log_every=50, n_prior_start=None, prior_batch=20000,
                 strategy="async",    # update strategy: async_update.STRATEGIES
                 keep_discards=10000, logprior=None, d_u=None, loglike_u=None, to_x=None,
                 max_iterations=None, resample_dropped=RESAMPLE_DROPPED):
    """NSS on the unit cube for a single-row log-likelihood u -> log L (pure JAX).

    Stops when log Z_live - log Z < termination (status "ok"), or, earlier, when that
    criterion is NaN (status "nonfinite": e.g. every live point at log L = -inf, where it is
    -inf - -inf; the plain comparison is False for NaN and never ended), after
    max_iterations iterations ("capped"; None = no cap) or after max_seconds of sampling
    ("timed_out"; the prior start is not counted). A run that ends with non-finite logZ
    draws is "nonfinite" too. The returned dict has "status"; "timed_out" is kept.

    Other sampling coordinates (mass_integrated_likelihood.MassMarginal): logprior is their prior
    log-density; prior draws (standard start and prior start) are made in the standard
    d_u-dimensional cube, ranked with loglike_u, and mapped with to_x. With all four left
    at None this is the standard unit-cube run.

    Compiles everything for this call (fits use run_nss_jax, whose engine compiles once per
    process); the loop is the same (_nss_run)."""
    if logprior is None:
        logprior = cube_logprior
    d_u = d if d_u is None else d_u
    loglike_u = loglike if loglike_u is None else loglike_u
    sampler = _PlainSampler(loglike, d, num_inner_steps, num_delete, logprior, d_u, loglike_u, to_x,
                            strategy=strategy)
    return _nss_run(sampler, n_live, seed, termination, max_seconds, log_every, n_prior_start,
                    prior_batch, keep_discards, max_iterations, resample_dropped)


def _nss_run(sampler, n_live, seed, termination=-3.0, max_seconds=np.inf, log_every=50,
             n_prior_start=None, prior_batch=20000, keep_discards=10000, max_iterations=None,
             resample_dropped=RESAMPLE_DROPPED):
    """The NSS run of run_nss_core / run_nss_jax, driving `sampler` (prior_evaluator, to_x,
    init, compile_step: fit_engine.EngineSampler or _PlainSampler).

    The returned samples (u, logl, w) are, in this order: the kept discards, the NSS phase's
    dead points, then (resample_dropped > 0, prior start) the points standing in for the
    dropped discards (prior_start). Nothing downstream relies on the order."""
    d, d_u, other = sampler.d, sampler.d_u, sampler.other
    key = jax.random.PRNGKey(seed)
    key, k0 = jax.random.split(key)
    ps = None
    t_c = time.time()
    if n_prior_start is not None and n_prior_start > n_live:
        batch_eval, compile_prior_s = sampler.prior_evaluator(k0, int(n_prior_start), prior_batch)
        ps = prior_start(None, d_u, n_live, int(n_prior_start), k0, prior_batch,
                         keep_discards, batch_eval=batch_eval, resample_dropped=resample_dropped)
        sampler.prior_done()
        if other:
            ps["live_u"] = sampler.to_x(ps["live_u"])
            ps["kept_u"] = sampler.to_x(ps["kept_u"]) if len(ps["kept_u"]) else np.empty((0, d))
            ps["res_u"] = sampler.to_x(ps["res_u"]) if len(ps["res_u"]) else np.empty((0, d))
        fit_engine.release_free_memory()       # memory only
        print(f"  prior start: {ps['n_total']} draws in {ps['eval_s']:.1f} s; threshold "
              f"log L {ps['threshold']:.2f}; E[log X] at handover {ps['logx_expected']:.3f}",
              flush=True)
        t_c = time.time()
        live0 = jnp.asarray(ps["live_u"])
    else:
        compile_prior_s = 0.0
        live0 = jax.random.uniform(k0, (n_live, d_u), dtype=jnp.float64)
        if other:
            live0 = jnp.asarray(sampler.to_x(np.asarray(live0)))
    state = sampler.init(live0)
    step = sampler.compile_step(key, state)
    compile_s = time.time() - t_c + compile_prior_s
    # hand back the compile's ~0.8 GB, freed but kept by glibc (memory only)
    fit_engine.release_free_memory()

    dead, it, t0 = [], 0, time.time()
    timed_out = False
    status = "ok"
    while True:
        # the criterion as a Python float, so a NaN is caught (comparing NaN < termination is
        # False and would never stop). At the start log Z = -inf and the criterion is +inf.
        crit = float(state.integrator.logZ_live - state.integrator.logZ)
        if np.isnan(crit):
            status = "nonfinite"
            print(f"  it {it:6d}  termination criterion is NaN (log Z_live "
                  f"{float(state.integrator.logZ_live)}, log Z {float(state.integrator.logZ)}): "
                  "stopping, status nonfinite", flush=True)
            break
        if crit < termination:
            break
        if max_iterations is not None and it >= max_iterations:
            status = "capped"
            print(f"  it {it:6d}  iteration cap reached: stopping, status capped", flush=True)
            break
        key, sub = jax.random.split(key)
        state, info = step(sub, state)
        # keep only the dead particles: info.update_info holds every slice step's brackets
        # for every chain (~2 MB per iteration at 52 steps), which nothing uses and which can
        # push a many-fit job past its memory limit
        dead.append(info._replace(update_info=None))
        it += 1
        if it % log_every == 0:
            print(f"  it {it:6d}  logZ {float(state.integrator.logZ):9.2f}  "
                  f"max logL {float(state.particles.loglikelihood.max()):9.2f}  "
                  f"{time.time() - t0:7.1f} s", flush=True)
        if time.time() - t0 > max_seconds:
            timed_out = True
            status = "timed_out"
            print(f"  it {it:6d}  --max-seconds {max_seconds:g} reached: stopping, status "
                  "timed_out", flush=True)
            break
    jax.block_until_ready(state)
    wall = time.time() - t0
    # the arrays after the loop (log_weights, mass draws, theta) get their own mmaps, which go
    # back to the system when freed, instead of growing the heap (memory only)
    fit_engine.mmap_large_allocations()

    # finalise and log_weights as blackjax's, with fixed shapes (fit_engine: no compile per
    # number of dead points)
    u_out, logl_out, logl_birth = finalise_np(state, dead)
    key, kw = jax.random.split(key)
    logw = log_weights_fixed(kw, logl_out, logl_birth, shape=100)
    extra = {}
    if ps is not None:
        # Scale the NSS phase by the handover volume: the contour of the last deleted
        # point, the (n_live+1)-th best of N, i.e. the (n_live+1)-th smallest of N
        # uniform volumes: X_h ~ Beta(n_live + 1, N - n_live).
        # E[log X_h] = -sum_{k=n_live+1}^{N} 1/k, matching the discard-phase sum.
        key, kb = jax.random.split(key)
        log_xh = np.log(np.asarray(jax.random.beta(
            kb, n_live + 1, ps["n_total"] - n_live, shape=(logw.shape[1],), dtype=jnp.float64)))
        logw = logw + log_xh[None, :]
        logz_nss = logsumexp_np(logw, axis=0)
        logz_draws = np.logaddexp(logz_nss, ps["logz_disc"])
        kept = np.repeat(ps["kept_logw"][:, None], logw.shape[1], axis=1)
        logw = np.concatenate([kept, logw])
        u_out = np.concatenate([ps["kept_u"], u_out])
        logl_out = np.concatenate([ps["kept_l"], logl_out])
        n_res = int(ps["res_u"].shape[0])
        if n_res:
            # the dropped discards' stand-ins, after the dead points (so the earlier rows, and
            # their mass draws, are those of a run without them); weights as kept_logw's
            logw = np.concatenate([logw, np.repeat(ps["res_logw"][:, None], logw.shape[1], axis=1)])
            u_out = np.concatenate([u_out, ps["res_u"]])
            logl_out = np.concatenate([logl_out, ps["res_l"]])
        z_mean = float(np.mean(logz_draws))
        log10_drop = float((ps["logw_dropped"] - z_mean) / np.log(10))
        frac_drop = 10.0 ** log10_drop                  # 0.0 when nothing was dropped (-inf)
        frac_unrep = 0.0 if n_res else frac_drop
        extra = {"prior_start": {
            "n_prior_start": ps["n_total"], "threshold_logL": ps["threshold"],
            "logX_handover_expected": ps["logx_expected"],
            "logX_handover_draws_mean": float(log_xh.mean()),
            "logX_handover_draws_std": float(log_xh.std()),
            "logZ_discard_phase": ps["logz_disc"],
            "n_discards_with_positions": int(ps["kept_u"].shape[0]),
            # the share of the posterior in the discards outside that top set ("dropped")
            "log10_weight_fraction_dropped_discards": log10_drop,
            "n_dropped_discards": ps["n_dropped"],
            # how they are represented in the stored posterior: "resampled" (n_dropped_resampled
            # draws by weight, each with an equal share of their weight), "all" (each with its
            # own weight), "none" (not represented: --resample-dropped 0, or no weight to carry)
            "resample_dropped": int(resample_dropped),
            "dropped_represented_by": ps["res_how"],
            "n_dropped_resampled": n_res,
            "resample_s": ps["resample_s"],
            # the share of the posterior missing from the stored samples (0 once represented)
            "weight_fraction_unrepresented": frac_unrep,
            "eval_s": ps["eval_s"]}}
        if frac_unrep > 0.01:
            print(f"  WARNING: {100 * frac_unrep:.1f}% of the posterior weight is in "
                  f"{ps['n_dropped']} dropped prior-start discards that are NOT in the stored "
                  "posterior (--resample-dropped 0); percentiles and z weights are biased "
                  "towards the higher-likelihood solution", flush=True)
        elif n_res:
            print(f"  prior start: the {ps['n_dropped']} dropped discards ("
                  f"{100 * frac_drop:.2g}% of the posterior weight) are represented by {n_res} "
                  f"points ({ps['res_how']}, {ps['resample_s']:.2f} s)", flush=True)
        wall += ps["eval_s"]
    else:
        logz_draws = logsumexp_np(logw, axis=0)
    # Each sample's posterior weight: the MEAN of its Monte Carlo weights (log-mean-exp), i.e. its
    # likelihood times its expected volume element, as the discard phase's weights are. The mean
    # of the log weights would sit ln 2 - psi(2) = 0.27 nats lower for the NSS-phase points
    # (blackjax's trapezoid volume element) and overweight the prior-start discards ~1.3x.
    lw = logsumexp_np(logw, axis=1) - np.log(logw.shape[1])
    with np.errstate(invalid="ignore"):            # all -inf gives NaN weights: "nonfinite"
        lw -= lw.max()
        w = np.exp(lw)
        w /= w.sum()
    if not (np.all(np.isfinite(logz_draws)) and np.all(np.isfinite(w))):
        status = "nonfinite"
    return dict(u=u_out, logl=logl_out, w=w, logz_draws=logz_draws,
                iterations=it, wall_s=wall, compile_s=compile_s, timed_out=timed_out,
                status=status, **extra)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    # --catalog/--id are required, and --catalog/--id/--out/--tag/--seed/--priors are refused with
    # --worker (each queue item gives them); their defaults are applied in main
    p.add_argument("--catalog", default=None, help="the catalogue (required)")
    p.add_argument("--id", default=None, help="the galaxy's id (required)")
    p.add_argument("--out", default=None, help="output folder (default results)")
    p.add_argument("--tag", default=None, help="output name tag (default jax)")
    # defaults: the production settings
    p.add_argument("--n-live", type=int, default=1000)
    p.add_argument("--num-delete", type=int, default=100)
    p.add_argument("--strategy", choices=list(STRATEGIES), default="async",
                   help="the slice chains' update strategy. async (default): chains do not wait "
                        "for each other; the same new points as blackjax (same slice algorithm and "
                        "random numbers) with about 2.5x fewer likelihood evaluations. blackjax: "
                        "blackjax's own update (chains in lockstep), the reference; XLA may round "
                        "the likelihood differently from async in the last bits")
    p.add_argument("--num-inner-steps", type=int, default=None,
                   help="slice steps per new point. Default 32 with --mass-coord marginal "
                        "(robust in 20-seed tests of 16-78 steps on 21 galaxies), 130 with "
                        "--mass-coord cdf")
    p.add_argument("--seed", type=int, default=None, help="random seed (default 0)")
    p.add_argument("--termination", type=float, default=-3.0)
    p.add_argument("--max-seconds", type=float, default=5400.0,
                   help="stop sampling after this many seconds (prior start not counted); the "
                        "fit gets status timed_out and no postprocessing. Default 5400 (90 min; "
                        "production fits take ~6-9 min on one core)")
    p.add_argument("--max-iterations", type=int, default=5000,
                   help="stop after this many NSS iterations; the fit gets status capped and no "
                        "postprocessing. Default 5000 (production fits take ~60-400)")
    p.add_argument("--mass-prior", choices=["exact", "tabulated"], default="tabulated",
                   help="tabulated (default): priors_nss.py, no mass function per call; "
                        "exact: the mass function evaluated per call")
    p.add_argument("--n-prior-start", type=float, default=1e6,
                   help="start from the best n_live of this many prior draws (see module doc). "
                        "Default 1e6; 0 (or any value <= n_live) gives the standard start")
    p.add_argument("--keep-discards", type=int, default=10000,
                   help="the best this many discarded prior draws keep their positions for the "
                        "posterior (the rest are the 'dropped' discards; see --resample-dropped)")
    p.add_argument("--resample-dropped", type=int, default=RESAMPLE_DROPPED, metavar="M",
                   help="represent the dropped discards (the prior-start draws outside the best "
                        "n_live + --keep-discards) in the posterior by M draws from them with "
                        "probability proportional to weight, each carrying 1/M of their weight "
                        "(all of them, each with its own weight, if there are no more than M). "
                        f"Default {RESAMPLE_DROPPED}. 0: leave them out (logZ and the "
                        "sampling are the same either way; their weight share is then missing "
                        "from the posterior, recorded as prior_start.weight_fraction_unrepresented "
                        "and warned about above 1%%)")
    p.add_argument("--mass-coord", choices=["cdf", "marginal"], default="marginal",
                   help="marginal (default): integrate mass out of the likelihood "
                        "(mass_integrated_likelihood.py; needs --mass-prior tabulated); cdf: "
                        "sample logmass through its prior inverse CDF")
    p.add_argument("--priors", default=None, metavar="FILE",
                   help="the prior file (fit_config.py): every parameter's prior, the redshift "
                        "(free, fixed, or each galaxy's catalogue value), the chained mass / "
                        "metallicity / SFH priors and the A_V cap. Default priors/production.toml "
                        "next to this script. The fit JSON stores the prior used and its sha256 "
                        "(\"prior\")")
    p.add_argument("--no-full-npz", action="store_true",
                   help="don't write <id>_<tag>.npz (all weighted samples, ~14 MB); use with "
                        "--save-draws for large test runs where only the draws are copied back")
    p.add_argument("--save-draws", type=int, default=0,
                   help="also write <id>_<tag>_draws.npz, the stored posterior (posterior_store.py): "
                        "this many of the fit's weighted samples, kept without repeats with "
                        "chance proportional to weight^--draws-beta, each with its weight; read "
                        "it with posterior_store.load_draws (0 = off)")
    # 0.7 with --save-draws 2000 in the job scripts: re-weighting between two mass priors on 29
    # galaxies, thinning then moves a redshift solution's share by a median 1 percentage point,
    # at ~118 kB a fit
    p.add_argument("--draws-beta", type=float, default=0.7,
                   help="--save-draws: keep each sample with chance proportional to its weight to "
                        "this power (1: in proportion to the posterior; < 1 keeps low-weight "
                        "tails more often, for re-weighting to other priors). Default 0.7")
    p.add_argument("--no-postprocess", action="store_true",
                   help="don't write <id>_<tag>_post.h5 (postprocess.py: percentiles, SFH, "
                        "stellar mass, SFRs, model photometry, 1000 draws with their likelihood)")
    p.add_argument("--include-miri", action="store_true",
                   help="fit MIRI bands too. Off by default: MIRI is fitted only when "
                        "explicitly asked for")
    w = p.add_argument_group("worker mode (fit queue items until --max-fits or the queue is empty; "
                             "see worker_main)")
    w.add_argument("--worker", action="store_true",
                   help="fit queue items (files Q/<ID>_<PRIOR>_seed<SEED>, one line CATALOG ID "
                        "PRIOR SEED OUTDIR) in this one process, compiling once")
    w.add_argument("--queue", default=None, metavar="Q", help="the queue folder")
    w.add_argument("--pass-dir", default=None, metavar="PD",
                   help="folder of the rc, skip and claimed files")
    w.add_argument("--worker-id", default=None, metavar="NAME",
                   help="this worker's name (PD/NAME.claimed)")
    w.add_argument("--max-fits", type=int, default=10,
                   help="stop after this many fits have started (skips not counted); default 10")
    w.add_argument("--latest-start", type=float, default=None, metavar="EPOCH",
                   help="claims after this time (seconds since 1970) are skipped (PD/STEM.skip)")
    w.add_argument("--spec-queue", default=None, metavar="QS",
                   help="queue each finished fit's _post.h5 for spectra here")
    return p


#: per-fit options that a queue item gives, refused with --worker
ITEM_OPTIONS = ("catalog", "id", "out", "tag", "seed", "priors")


def main(argv=None):
    p = build_parser()
    args = p.parse_args(argv)
    if args.worker:
        given = [o for o in ITEM_OPTIONS if getattr(args, o) is not None]
        if given:
            p.error("with --worker, " + ", ".join("--" + o for o in given) + " come from each "
                    "queue item and must not be given")
        missing = [o for o in ("queue", "pass_dir", "worker_id") if getattr(args, o) is None]
        if missing:
            p.error("--worker needs " + ", ".join("--" + o.replace("_", "-") for o in missing))
        return worker_main(args)
    if args.catalog is None or args.id is None:
        p.error("the following arguments are required: "
                + ", ".join(o for o, v in (("--catalog", args.catalog), ("--id", args.id)) if v is None))
    args.out = "results" if args.out is None else args.out
    args.tag = "jax" if args.tag is None else args.tag
    args.seed = 0 if args.seed is None else args.seed
    pm = PeakMemory()
    pm.start()
    fit_one(args, t_fit0=_T_PROCESS0, elapsed_from="process start (imports included)", peak=pm)


def _refuse_exact_mass_prior(cfg, mass_prior):
    """--mass-prior exact evaluates the mass function per call; refused (SystemExit) for a prior
    whose mass prior is a table already (the top hat), or one that the exact path would not
    evaluate as written (a tabulated mass function such as cosmos2020, or a flat_below floor):
    it would silently run the table and record "exact". getattr: such priors' config fields
    may not exist in this version of fit_config."""
    if mass_prior != "exact":
        return
    if cfg.mass_kind == "uniform":
        raise SystemExit(f"REFUSED: {cfg.label()} has the top-hat mass prior (logmass prior "
                         "\"uniform\"), a table that is already exact "
                         "(priors_nss.TopHatMassPrior): use --mass-prior tabulated "
                         "(the default)")
    mf, fb = getattr(cfg, "mass_function", None), getattr(cfg, "flat_below", None)
    if mf == "cosmos2020" or fb is not None:
        what = " and ".join(([f"mass_function {mf!r}"] if mf == "cosmos2020" else [])
                            + ([f"flat_below {fb!r}"] if fb is not None else []))
        raise SystemExit(f"REFUSED: {cfg.label()} has a tabulated mass prior ({what}), which "
                         "--mass-prior exact does not evaluate: use --mass-prior tabulated "
                         "(the default)")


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
    }


def summarise(model, res, phot, args, tag):
    """-> (summary dict, theta of every sample). A run with status "nonfinite" (no usable
    weights) gets the entries that need no weights, empty percentiles and
    theta None."""
    if res.get("status") == "nonfinite":
        out = _summary_head(model, res, phot, args, tag)
        out["percentiles"] = {}
        return out, None
    # sampling coordinates other than the standard cube (--mass-coord marginal)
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


def fit_one(args, t_fit0, elapsed_from, peak=None, engines=None):
    """One galaxy's fit, exactly as the one-galaxy command line runs it (args: the parsed
    options with --catalog/--id/--out/--tag/--seed/--priors set). Writes <out>/<id>_<tag>.json
    (and .npz, _draws.npz, _post.h5 as asked) and returns the summary written (None if
    nothing was written). Raises (SystemExit for refusals) on anything that is not this
    galaxy's deterministic input failure. t_fit0: the time process_elapsed_s counts from
    (elapsed_from says which); peak: a started PeakMemory for this fit's peak memory."""
    c_fit0 = COMPILES.snapshot()
    args.n_prior_start = int(args.n_prior_start)
    import fit_config
    # the prior file: a setup error (not this galaxy's), so it fails loudly, before any work
    try:
        cfg = fit_config.as_config(args.priors)
    except fit_config.PriorConfigError as e:
        raise SystemExit(f"REFUSED prior file: {e}")
    if cfg.dust_cap() is not None and args.mass_coord != "marginal":
        raise SystemExit(f"REFUSED: {cfg.label()} sets av_cap, which lives in the mass integral: "
                         f"it needs --mass-coord marginal, not {args.mass_coord} (or a prior file "
                         "with av_cap = \"none\")")
    _refuse_exact_mass_prior(cfg, args.mass_prior)
    if args.resample_dropped < 0:
        raise SystemExit(f"REFUSED: --resample-dropped {args.resample_dropped}: must be >= 0")

    # deterministic input failures: recorded once as status bad_input (exit code 0, so job
    # scripts judge by the file, and pipeline_status.py never retries it); anything else
    # propagates (non-zero exit, no json)
    try:
        phot = read_photometry(args.catalog, [args.id], include_miri=args.include_miri)[0]
    except CatalogRefusal as e:
        if not _per_object_refusal(e):
            raise                      # the catalogue itself is unreadable: not this galaxy's
        return write_bad_input(args, str(e), t_fit0, elapsed_from)
    try:                               # zred from the catalogue: this galaxy's value, or bad_input
        cfg = cfg.resolve_redshift(args.catalog, phot.id)
    except fit_config.BadRedshift as e:
        return write_bad_input(args, str(e), t_fit0, elapsed_from)
    try:
        # the emulator of this band list, if this process has loaded it (build_model.build checks it)
        model = build(phot, priors=cfg, emu=EMULATORS.get(phot.bands))
        EMULATORS.put(model.emu)
    except ValueError as e:
        if str(e) != NO_VALID_PHOTOMETRY:
            raise
        return write_bad_input(args, f"{args.catalog}: object {phot.id}: {e}", t_fit0,
                               elapsed_from)
    if args.mass_prior == "tabulated":
        use_tabulated_mass_prior(model)
    if args.num_inner_steps is None:
        args.num_inner_steps = 32 if args.mass_coord == "marginal" else 130
    print(f"[{phot.id}] JAX model: {model.n_dim} free params, {int(model.valid.sum())} bands, "
          f"n_live={args.n_live}, num_delete={args.num_delete}, "
          f"num_inner_steps={args.num_inner_steps}, seed={args.seed}, mass prior {args.mass_prior}, "
          f"prior start {args.n_prior_start} (dropped discards resampled to "
          f"{args.resample_dropped}), mass coordinate {args.mass_coord}, "
          f"emulator {C.net_for_md5(model.emu.md5)} ({model.emu.md5})",
          flush=True)
    print(f"[{phot.id}] {cfg.summary_line()}", flush=True)
    if args.mass_coord == "marginal" and args.mass_prior != "tabulated":
        raise SystemExit("--mass-coord marginal needs --mass-prior tabulated")
    res = run_nss_jax(model, args.n_live, args.num_delete, args.num_inner_steps, args.seed,
                      args.termination, args.max_seconds, n_prior_start=args.n_prior_start,
                      strategy=args.strategy,
                      keep_discards=args.keep_discards, mass_coord=args.mass_coord,
                      max_iterations=args.max_iterations, engines=engines,
                      resample_dropped=args.resample_dropped)
    summary, theta = summarise(model, res, phot, args, args.tag)
    status = res["status"]
    if status != "nonfinite" and not (np.isfinite(summary["logZ"]) and np.isfinite(summary["logZ_err"])
                                      and np.isfinite(summary["ess"]) and summary["ess"] > 0):
        status = "nonfinite"
    summary = {"status": status, **summary}
    summary["settings"]["n_prior_start"] = args.n_prior_start
    summary["settings"]["max_iterations"] = args.max_iterations
    summary["settings"]["strategy"] = args.strategy
    summary["settings"]["max_seconds"] = args.max_seconds
    summary["settings"]["keep_discards"] = args.keep_discards
    summary["settings"]["resample_dropped"] = args.resample_dropped
    if "prior_start" in res:
        summary["prior_start"] = res["prior_start"]
    summary["likelihood"] = ("pure JAX (likelihood.JaxLogLike)" if args.mass_coord == "cdf" else
                             "pure JAX, mass integrated out (mass_integrated_likelihood.MassMarginal); "
                             "logl/max_logL are the mass-marginal L', logZ is the same evidence")
    summary["mass_coord"] = args.mass_coord
    summary["compile_s"] = res["compile_s"]
    summary["engine"] = res["engine"]
    summary["mass_prior"] = args.mass_prior
    summary["malloc_tuning"] = fit_engine.MALLOC_TUNING
    summary["xla_flags"] = os.environ.get("XLA_FLAGS", "")
    # the whole prior: file, sha256, canonical content (what rebuilds use), final bounds
    summary["prior"] = cfg.record(model)
    summary["catalog"] = os.path.abspath(args.catalog)
    summary["emulator"] = {"file": os.path.basename(model.emu.path), "md5": model.emu.md5,
                           "net": C.net_for_md5(model.emu.md5)}
    summary["emu_dtype"] = res["emu_dtype"]
    summary["provenance"] = provenance(catalog=args.catalog, emulator=summary["emulator"])
    summary["photometry"] = {k: phot.meta.get(k) for k in ("dropped_bands", "masked_negative",
                                                         "mu_source", "z_spec",
                                                         "excluded_miri", "include_miri",
                                                         "miri_rule")}
    summary["bands_used"] = [b for b, ok in zip(phot.bands, phot.valid) if ok]
    os.makedirs(args.out, exist_ok=True)
    stem = os.path.join(args.out, f"{phot.id}_{args.tag}")

    def save_full_npz():
        np.savez_compressed(stem + ".npz", u=res["u"], theta=theta, logl=res["logl"], w=res["w"],
                            logz_draws=res["logz_draws"], names=np.array(model.free))

    if not args.no_full_npz and theta is not None:       # theta None: "nonfinite", no weights
        save_full_npz()
    draws_info = None
    if args.save_draws > 0 and theta is not None:
        # the stored posterior (posterior_store.py), from the same samples and weights, with its
        # own random stream: nothing the fit writes otherwise depends on it
        t_draws = time.time()
        log_cols = [n for n in model.free if n in cfg.params and cfg.params[n].status == "free"
                    and cfg.params[n].prior in fit_config.LOG_KINDS]
        store = posterior_store.build_store(theta, res["w"], res["logl"], model.free,
                                            args.save_draws, args.draws_beta, args.seed,
                                            log_columns=log_cols)
        nbytes = posterior_store.write_store(stem + "_draws.npz", store, logZ=summary["logZ"],
                                             logZ_err=summary["logZ_err"])
        draws_info = posterior_store.describe(store, nbytes)
        print(f"[{phot.id}] stored posterior written in {time.time() - t_draws:.2f} s: "
              f"{draws_info['n']} of {draws_info['n_source']} samples, beta {args.draws_beta:g}, "
              f"own ESS {draws_info['ess_own']:.0f}, {nbytes / 1e3:.0f} kB", flush=True)
    # postprocessing BEFORE the json: job scripts take the json as "this fit is finished".
    # Only for status ok: a timed-out, capped or non-finite posterior is incomplete.
    if not args.no_postprocess and status != "ok":
        summary["postprocess"] = {"skipped": f"fit status {status}: the posterior is incomplete"}
        print(f"[{phot.id}] status {status}: postprocessing skipped", flush=True)
    elif not args.no_postprocess:
        from postprocess import postprocess
        try:
            summary["postprocess"] = postprocess(model, phot, theta, res["w"], summary,
                                                 stem + "_post.h5", seed=args.seed)
            pp = summary["postprocess"]
            print(f"[{phot.id}] postprocessed in {pp['postprocess_s']:.1f} s (compute "
                  f"{pp['compute_s']:.2f} s, write {pp['write_s']:.2f} s, fsync {pp['fsync_s']:.2f} s, "
                  f"rename {pp['replace_s']:.3f} s) -> {pp['file']}", flush=True)
        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            print(f"[{phot.id}] POSTPROCESSING FAILED: {e!r}\n{tb}", flush=True)
            summary["postprocess"] = {"error": repr(e), "traceback": tb}
            if args.no_full_npz:
                # keep the posterior, so postprocess.py can be rerun on it standalone
                save_full_npz()
                summary["postprocess"]["full_npz_saved_for_rerun"] = True
    if draws_info is not None:            # after postprocessing, so _post.h5's copy of the
        summary["draws"] = draws_info     # summary has no "draws" entry
    c_fit1 = COMPILES.snapshot()          # every XLA compile of this fit, build to here
    summary["engine"]["xla_compiles_this_fit"] = c_fit1[0] - c_fit0[0]
    summary["engine"]["xla_compile_s_this_fit"] = c_fit1[1] - c_fit0[1]
    summary["engine"]["xla_compiles_process"] = c_fit1[0]
    summary["engine"]["xla_compile_s_process"] = c_fit1[1]
    summary["process_elapsed_s"] = time.time() - t_fit0
    summary["process_elapsed_from"] = elapsed_from
    if peak is not None:
        summary["peak_memory_mb"], summary["peak_memory_how"] = peak.peak_mb()
    if getattr(args, "worker", False):
        # a worker runs many fits: the process's lifetime RSS peak is not this fit's. Linux:
        # VmHWM after the per-fit reset (= peak_memory_mb); macOS: none (RSS keeps freed pages)
        per_fit = (peak is not None and sys.platform.startswith("linux")
                   and "reset per fit" in (summary.get("peak_memory_how") or ""))
        summary["peak_rss_mb"] = summary["peak_memory_mb"] if per_fit else None
        summary["peak_rss_how"] = ("worker mode: VmHWM this fit (reset at its start)" if per_fit
                                   else "worker mode: no per-fit RSS peak on this system "
                                        "(see peak_memory_mb)")
    else:
        summary["peak_rss_mb"] = fit_engine.peak_rss_mb()
        summary["peak_rss_how"] = ("ru_maxrss: peak resident set of this one-fit process"
                                   + (" (macOS: overstates, freed pages stay counted)"
                                      if sys.platform == "darwin" else ""))
    # atomically (tmp + fsync + replace): job scripts take a valid json as "this fit is
    # finished", so a fit killed while writing it must not leave a truncated one behind.
    # Non-finite numbers are written as null (JSON has no NaN).
    t_json = time.time()
    write_json_atomic(stem + ".json", summary)
    print(f"[{phot.id}] json written in {time.time() - t_json:.3f} s (with fsync)", flush=True)
    s = summary

    def num(x, fmt):
        return "n/a" if x is None or not np.isfinite(x) else format(x, fmt)

    print(f"[{phot.id}] done, status {status}: logZ {num(s['logZ'], '.2f')} +- "
          f"{num(s['logZ_err'], '.2f')}, max logL {num(s['max_logL'], '.2f')} (chi2 "
          f"{num(s['chi2_at_max'], '.1f')}), ESS {num(s['ess'], '.0f')}, "
          f"{s['iterations']} iterations, wall {s['wall_s']:.0f} s + compile "
          f"{s['compile_s']:.0f} s")
    if "z_weight_by_bin" in s:
        print(f"[{phot.id}] z weight by bin: {s['z_weight_by_bin']}; z at max logL "
              f"{s['z_at_max_logL']:.3f}")
    e = s["engine"]
    print(f"[{phot.id}] engine {'reused' if e['reused'] else 'new'}, prior-draw cache "
          f"{e['prior_draw_cache']}, {e['xla_compiles_this_fit']} XLA compiles this fit "
          f"({e['xla_compiles_process']} in the process)", flush=True)
    return summary




# ------------------------------------------------------------------ worker mode
def _affinity_line():
    """The job script's AFF line: the CPUs this process may run on and how many physical cores
    they are."""
    if not hasattr(os, "sched_getaffinity"):
        return f"affinity: not available on this system ({sys.platform})"
    a = sorted(os.sched_getaffinity(0))
    try:
        c = {open(f"/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list").read().strip()
             for i in a}
        return f"affinity {a} = {len(c)} physical core(s)"
    except OSError as e:
        return f"affinity {a} = ? physical core(s) ({e})"


def _read_item(path):
    """CATALOG ID PRIOR SEED OUTDIR of a queue file, or None if it is gone or malformed."""
    try:
        with open(path) as fh:
            f = fh.read().split()
    except OSError:
        return None
    if len(f) != 5:
        return None
    return f


def _claim(q, current):
    """Claim the next queue item: rename Q/STEM to Q/.taken/STEM (a rename failing because the
    item is gone means another worker took it; any other failure raises, see _rename_claim).
    Items with the CATALOG and PRIOR of `current` (the worker's engine) first, by name; then
    any, by name. -> (stem, fields or None if malformed) or None (queue empty)."""
    taken = os.path.join(q, ".taken")
    os.makedirs(taken, exist_ok=True)
    while True:
        names = sorted(n for n in os.listdir(q) if not n.startswith("."))
        if not names:
            return None
        items = [(n, _read_item(os.path.join(q, n))) for n in names]
        if current is not None:
            items = ([it for it in items if it[1] and (it[1][0], it[1][2]) == current]
                     + [it for it in items if not (it[1] and (it[1][0], it[1][2]) == current)])
        for n, f in items:
            try:
                _rename_claim(q, n, taken)
            except FileNotFoundError:
                if not os.path.exists(os.path.join(q, n)):
                    continue                 # the item is gone: another worker took it
                raise
            if f is None:                    # read before the rename failed: read the claimed copy
                f = _read_item(os.path.join(taken, n))
            return n, f
        # every rename failed: the queue changed under us; look again


def _rename_claim(q, n, taken):
    """os.rename(Q/n, Q/.taken/n). Only the item's own disappearance (ENOENT, the item gone)
    means another worker took it; anything else (Q/.taken missing, EACCES, ...) is not
    retried in a loop: Q/.taken is recreated once and the rename tried again, then it raises
    (the worker exits non-zero instead of spinning)."""
    src, dst = os.path.join(q, n), os.path.join(taken, n)
    try:
        os.rename(src, dst)
        return
    except FileNotFoundError:
        if not os.path.exists(src):
            raise                            # the item is gone (another worker): the caller skips it
        err = sys.exc_info()[1]
    except OSError as e:
        err = e
    print(f"[worker] claiming {n}: {err!r}; recreating {taken} and trying once more", flush=True)
    os.makedirs(taken, exist_ok=True)
    try:
        os.rename(src, dst)
    except FileNotFoundError as e:
        if not os.path.exists(src):
            raise                            # taken meanwhile
        raise OSError(f"cannot claim {src}: {e!r} (after recreating {taken})") from e


def _write_atomic(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        fh.write(text)
    os.replace(tmp, path)


class _FdRedirect:
    """fd-level redirect of stdout and stderr (C-level output included) to a file."""

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        sys.stdout.flush()
        sys.stderr.flush()
        self.fh = open(self.path, "w")
        try:
            self.saved = os.dup(1), os.dup(2)
        except OSError:
            self.fh.close()
            raise
        os.dup2(self.fh.fileno(), 1)
        os.dup2(self.fh.fileno(), 2)
        return self

    def __exit__(self, *exc):
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            os.dup2(self.saved[0], 1)
            os.dup2(self.saved[1], 2)
            os.close(self.saved[0])
            os.close(self.saved[1])
            self.fh.close()
        return False


def worker_main(args):
    """--worker: claim queue items one at a time and fit each in this process (contract:
    the job script blanca/tasklist_layout.sbatch). Per item STEM = <ID>_<PRIOR>_seed<SEED>:
    after a successful claim, STEM is appended to PD/NAME.claimed. Past --latest-start the item
    is skipped (empty PD/STEM.skip, not counted towards --max-fits). Otherwise stdout and stderr
    go to OUTDIR/STEM.log (the affinity line, the fit's own output, then the peak-memory line),
    the fit runs as the one-galaxy command line would (fit_one), rc = 0 for a fit that ended
    normally (any status, bad_input included), 1 for an exception, a SystemExit's non-zero int
    code otherwise 1; the worker goes on. Then: with --spec-queue, rc 0, a non-empty json and a
    _post.h5, the _post.h5 path is queued (QS/.STEM then renamed to QS/STEM; a failure there is
    logged and leaves rc 0); a fit log that cannot be opened is rc 1; if rc != 0, a 2 s
    pause; PD/STEM.rc written atomically; one line to the worker's own stdout. Exit 0 after
    --max-fits fits have started or when the queue is empty."""
    q, pd, name = args.queue, args.pass_dir, args.worker_id
    os.makedirs(pd, exist_ok=True)
    claimed_path = os.path.join(pd, f"{name}.claimed")
    n_started, current, t_w0 = 0, None, time.time()
    print(f"[worker {name}] queue {q}, pass dir {pd}, at most {args.max_fits} fits"
          + (f", latest start {args.latest_start:.0f}" if args.latest_start is not None else "")
          + f"; {_affinity_line()}", flush=True)
    while n_started < args.max_fits:
        got = _claim(q, current)
        if got is None:
            print(f"[worker {name}] queue empty", flush=True)
            break
        stem, fields = got
        with open(claimed_path, "a") as fh:
            fh.write(stem + "\n")
            fh.flush()
        if args.latest_start is not None and time.time() > args.latest_start:
            open(os.path.join(pd, f"{stem}.skip"), "w").close()
            print(f"[worker {name}] {stem} skipped (past --latest-start)", flush=True)
            continue
        n_started += 1
        rc, info = _run_item(args, stem, fields)
        if fields is not None:
            current = (fields[0], fields[2])
        if (rc == 0 and args.spec_queue and fields is not None):
            _queue_spectra(args.spec_queue, stem, fields[4], info)
        if rc != 0:
            time.sleep(2)
        _write_atomic(os.path.join(pd, f"{stem}.rc"), f"{rc}\n")
        pk = info.get("peak_mb")
        print(f"[worker {name}] {stem} rc {rc} status {info.get('status', '-')} "
              f"{info.get('seconds', 0.0):.0f} s, engine {info.get('engine', '-')}, prior-draw cache "
              f"{info.get('cache', '-')}, XLA compiles {info.get('compiles', '-')}, peak "
              f"{'n/a' if pk is None else f'{pk:.0f}'} MB" + (", spectra queued" if info.get("spectra") else "")
              + (f"; {info['error']}" if info.get("error") else ""), flush=True)
    print(f"[worker {name}] done: {n_started} fit(s) started in {time.time() - t_w0:.0f} s; "
          f"{ENGINES.n_built} engine(s) built, {COMPILES.count} XLA compiles "
          f"({COMPILES.seconds:.1f} s) in the process", flush=True)
    return 0


def _queue_spectra(qs, stem, out, info):
    """After a fit with rc 0: if OUT/STEM.json is non-empty and OUT/STEM_post.h5 exists, queue
    the _post.h5 path (QS/.STEM, renamed to QS/STEM). A failure here is printed (traceback) to
    the worker's log and noted in info; it never changes the fit's rc."""
    js, post = os.path.join(out, f"{stem}.json"), os.path.join(out, f"{stem}_post.h5")
    try:
        if os.path.exists(js) and os.path.getsize(js) > 0 and os.path.exists(post):
            os.makedirs(qs, exist_ok=True)
            tmp = os.path.join(qs, "." + stem)
            with open(tmp, "w") as fh:
                fh.write(post + "\n")
            os.rename(tmp, os.path.join(qs, stem))
            info["spectra"] = "queued"
    except Exception as e:                     # noqa: BLE001
        traceback.print_exc()
        sys.stderr.flush()
        info["error"] = f"spectra queue entry not written: {e!r}"[:200]


def _run_item(args, stem, fields):
    """One claimed item: its log, its fit (fit_one) and its rc. -> (rc, info for the log line)."""
    t0 = time.time()
    c0 = COMPILES.count
    info = {}
    if fields is None:
        info["error"] = "queue item missing or malformed (want: CATALOG ID PRIOR SEED OUTDIR)"
        return 1, info
    catalog, gid, prior, seed, outdir = fields
    try:                                       # the fit's log: failing to open it is this
        os.makedirs(outdir, exist_ok=True)     # fit's rc 1 (traceback to the worker's log)
        red = _FdRedirect(os.path.join(outdir, f"{stem}.log"))
        red.__enter__()
    except OSError as e:
        traceback.print_exc()
        sys.stderr.flush()
        info["error"] = f"cannot open the fit's log: {e!r}"
        info["seconds"] = time.time() - t0
        return 1, info
    rc = 0
    pm = PeakMemory()
    try:
        print(_affinity_line(), flush=True)
        try:
            fa = argparse.Namespace(**vars(args))
            fa.catalog, fa.id, fa.priors, fa.out = catalog, gid, f"priors/{prior}.toml", outdir
            fa.tag, fa.seed = f"{prior}_seed{seed}", int(seed)
            fit_engine.default_allocations()     # memory only: undo the last fit's mmap rule
            pm.start()
            summary = fit_one(fa, t_fit0=t0, elapsed_from="this fit's start (worker mode)",
                              peak=pm)
            if summary is not None:
                info["status"] = summary.get("status")
                e = summary.get("engine") or {}
                if e:
                    info["engine"] = "reused" if e.get("reused") else "new"
                    info["cache"] = e.get("prior_draw_cache")
        except SystemExit as e:
            code = e.code
            rc = code if isinstance(code, int) and code != 0 else 1
            if not isinstance(code, int) and code is not None:
                print(code, file=sys.stderr, flush=True)
            traceback.print_exc()
            info["error"] = f"SystemExit({code!r})"
        except Exception as e:                     # noqa: BLE001 (a fit's failure never stops the worker)
            traceback.print_exc()
            rc = 1
            info["error"] = repr(e)[:200]
        finally:
            mb, how = pm.peak_mb()
            info["peak_mb"] = mb
            print(f"[worker] peak memory this fit: {'n/a' if mb is None else f'{mb:.0f}'} MB ({how})",
                  flush=True)
    finally:
        red.__exit__(None, None, None)
    info["seconds"] = time.time() - t0
    info["compiles"] = COMPILES.count - c0
    return rc, info


#: FitModel's message when no band of the object is usable (efsps_photfit/model.py)
NO_VALID_PHOTOMETRY = "no valid photometry for this object."


def _per_object_refusal(e):
    """True for the CatalogRefusals about this one object (id absent, no valid
    magnification), which no retry can fix; False for refusals of the whole catalogue (missing
    error column, wrong unit, unknown file type), which must fail loudly instead."""
    m = str(e)
    return m.endswith("not found.") or "has no valid magnification" in m or "has invalid mu=" in m


def write_bad_input(args, reason, t_fit0=None, elapsed_from="process start (imports included)"):
    """<out>/<id>_<tag>.json = {"status": "bad_input", "reason", "id", "tag", "catalog",
    "provenance"}, with no logZ; returns from main() (exit code 0)."""
    t_fit0 = _T_PROCESS0 if t_fit0 is None else t_fit0
    from fit_config import EMULATOR
    os.makedirs(args.out, exist_ok=True)
    gid = _norm_id(args.id)
    out = {"status": "bad_input", "reason": reason, "id": gid, "tag": args.tag,
           "catalog": os.path.abspath(args.catalog),
           "provenance": provenance(catalog=args.catalog, emulator={"path": EMULATOR}),
           "process_elapsed_s": time.time() - t_fit0, "process_elapsed_from": elapsed_from}
    path = os.path.join(args.out, f"{gid}_{args.tag}.json")
    write_json_atomic(path, out)
    print(f"[{gid}] BAD INPUT (not retried): {reason} -> {path}", flush=True)
    return out


if __name__ == "__main__":
    sys.exit(main())
