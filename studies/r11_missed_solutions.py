"""Validation study R11 (missed solutions): why some seeds of a fit miss a narrow redshift
solution. Two questions, per seed: (1) did the narrow solution have live points when NSS
started (the prior start's best n_live of 10^6 draws), and (2) how many live points does it
hold at every NSS iteration, and when did it lose them?

Three subcommands:

  census   reproduces each seed's prior start exactly as run_fits.py does it (same model build
           as run_fits.fit_one, same keys PRNGKey(seed) -> split -> k0, the engine's own prior
           evaluator and sampler.prior_start) and keeps, for EVERY draw, its redshift and log L.
           Writes OUT/<ID>_seed<S>_census.npz (z, logL, order = draw indices best first,
           threshold, n_live, N) and prints per seed the threshold (= the fit JSON's
           prior_start.threshold_logL) and, per z window, how many of the best n_live and of
           the best n_live + 10000 lie in it, the best log L in it and that draw's rank.
           Several seeds run in one process (one engine, compiled once).

  track    runs exactly the fit run_fits.py would run with the same options (run_fits.fit_one,
           its normal outputs written to --out), with the sampler's step wrapped to record after
           every NSS iteration the live points' redshift and log L and the iteration's deletion
           threshold (the highest log L deleted). Also saves every dead point's redshift, log L
           and birth log L, and the prior-start live set's redshift. Writes
           TRACK_OUT/<ID>_<tag>_track.npz. The wrapper only reads the state: the fit is the same
           to every digit (test_r11_missed_solutions.py checks it).

  summary  prints the live count per z window per iteration (every 10th, the first iteration
           at 0, the minimum) of a track file and writes a plot next to it (<file>.png).

Redshift of a point: the zred coordinate of the sampling space (the unit-cube inverse-CDF
coordinate: MassMarginal.x_z with --mass-coord marginal, the zred column with cdf) mapped
through the model's prior transform (JaxPriorTransform.z_ppf), checked against the engine's
theta.

Run (EFSPS_PARENT set, from any folder; outputs for MINERVA galaxies go outside the repo):

  python studies/r11_missed_solutions.py census --catalog CAT.fits --id 2187194 --seeds 0-9 \\
      --windows 3.0:3.8 --out RESULTS_DIR
  python studies/r11_missed_solutions.py track --catalog CAT.fits --id 2187194 --seed 0 \\
      --strategy blackjax --tag blackjax_seed0 --out RESULTS_DIR --track-out RESULTS_DIR
  python studies/r11_missed_solutions.py summary --track RESULTS_DIR/2187194_blackjax_bb_mb_seed0_track.npz \\
      --windows 3.0:3.8

census options: --catalog, --id, --seeds (e.g. 0-9 or 0,3,7), --out, --n-live, --n-prior-start,
--priors, --mass-coord, --band-set, --windows (defaults: run_fits.py's). track takes every
run_fits.py one-galaxy option (--out required here) plus --track-out.

Test: test_r11_missed_solutions.py.
"""
import argparse
import inspect
import os
import sys
import time

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from minerva_nss.priors import read_prior_file                                     # noqa: E402
from minerva_nss.fit import fit_engine                                             # noqa: E402
from minerva_nss.fit import run_fits                                               # noqa: E402
from minerva_nss.fit.sampler import prior_start, run_nss_jax                       # noqa: E402
from minerva_nss.fit.likelihood import phot_args                                   # noqa: E402
from minerva_nss.fit.read_photometry import read_photometry                        # noqa: E402
from minerva_nss.priors.mass_and_redshift_priors import use_tabulated_mass_prior   # noqa: E402
from minerva_nss.utils import BAND_SET_NAMES                                       # noqa: E402

_T0 = time.time()
DEFAULT_WINDOWS = "3.0:3.8,9.3:9.9"
#: the prior start's batch size, as every fit uses it (run_nss_jax's default)
PRIOR_BATCH = inspect.signature(run_nss_jax).parameters["prior_batch"].default
#: how far past the best n_live the census also counts (the prior start's kept discards)
EXTRA = 10000


# ------------------------------------------------------------------ shared pieces
def parse_windows(text):
    """'3.0:3.8,9.3:9.9' -> [(3.0, 3.8), (9.3, 9.9)]."""
    out = []
    for w in (text or "").split(","):
        if w.strip():
            a, b = (float(v) for v in w.split(":"))
            out.append((a, b))
    return out


def parse_seeds(text):
    """'0-9' -> 0..9; '0,3,7' -> [0, 3, 7]; '2-4,8' -> [2, 3, 4, 8]."""
    out = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def z_coordinate_column(eng):
    """The column of the sampling coordinate x that holds zred, and the prior transform."""
    pt = eng.ll.pt
    if pt.z_fixed is not None:
        raise SystemExit("REFUSED: this prior fixes the redshift; there is nothing to track")
    return (pt.col["zred"] if eng.mm is None else eng.mm.x_z), pt


def z_from_coordinate(pt, c):
    """zred from its unit-cube coordinate (any shape), through the model's prior transform."""
    c = np.asarray(c, np.float64)
    if c.size == 0:
        return c.copy()
    z = jax.jit(jax.vmap(pt.z_ppf))(jnp.asarray(c.ravel()))
    return np.asarray(z).reshape(c.shape)


def z_from_theta(eng, x):
    """The engine's own theta of the sampling coordinates x -> its zred column (the check)."""
    pt = eng.ll.pt
    x = np.asarray(x, np.float64)
    if eng.mm is None:
        th = np.asarray(pt.batch(jnp.asarray(x)))
    else:
        th = eng.theta(x, np.full(x.shape[0], 10.0))     # zred does not depend on the mass
    return th[:, pt.col["zred"]]


def check_z(name, z_ours, z_theta):
    if not np.allclose(z_ours, z_theta, rtol=0, atol=1e-10):
        raise RuntimeError(f"{name}: z from the coordinate differs from the engine's theta by up "
                           f"to {np.max(np.abs(z_ours - z_theta)):.3g}")


def build_model(catalog, gid, priors, band_set="bb_mb", mass_prior="tabulated"):
    """The model run_fits.fit_one builds for this galaxy (its steps, the fitter's functions)."""
    cfg = read_prior_file.as_prior_file(priors)
    phot = read_photometry(catalog, [gid], band_set=band_set)[0]
    cfg = cfg.resolve_redshift(catalog, phot.id)
    model = run_fits.build(phot, priors=cfg, emu=fit_engine.EMULATORS.get(phot.bands))
    fit_engine.EMULATORS.put(model.emu)
    if mass_prior == "tabulated":
        use_tabulated_mass_prior(model)
    return model, phot


# ------------------------------------------------------------------ census
def census_one(eng, phot, seed, n_live, n_total, keep_discards):
    """One seed's prior start, as sampler._nss_run makes it, recording every draw.
    -> (z of every draw, log L of every draw, prior_start's result)."""
    sampler = eng.sampler(phot)
    key = jax.random.PRNGKey(seed)
    key, k0 = jax.random.split(key)                   # as _nss_run
    batch_eval, _ = sampler.prior_evaluator(k0, n_total, PRIOR_BATCH)
    zcol_u = eng.ll.pt.col["zred"]                    # zred's column of the standard cube u
    zc, ll = [], []

    def recording_eval(b, u):
        lb = batch_eval(b, u)
        zc.append(np.asarray(u)[:, zcol_u])
        ll.append(np.asarray(lb))
        return lb

    # resample_dropped 0: the live set and threshold do not depend on it, and it saves time
    ps = prior_start(None, sampler.d_u, n_live, n_total, k0, PRIOR_BATCH, keep_discards,
                             batch_eval=recording_eval, resample_dropped=0)
    # (no sampler.prior_done(): the prior-draw cache is not kept between seeds)
    z = z_from_coordinate(eng.ll.pt, np.concatenate(zc)[:n_total])
    logl = np.concatenate(ll)[:n_total]
    return z, logl, ps


def cmd_census(a):
    d = run_fits.build_parser()
    n_live = a.n_live if a.n_live is not None else d.get_default("n_live")
    n_total = int(a.n_prior_start if a.n_prior_start is not None else d.get_default("n_prior_start"))
    mass_coord = a.mass_coord or d.get_default("mass_coord")
    keep = d.get_default("keep_discards")
    if n_total <= n_live:
        raise SystemExit("--n-prior-start must exceed --n-live (the census is of the prior start)")
    windows = parse_windows(a.windows)
    model, phot = build_model(a.catalog, a.id, a.priors, a.band_set)
    # the engine's sampler settings are part of its key only; the prior start does not use them
    n_inner = 32 if mass_coord == "marginal" else 130            # fit_one's defaults
    eng, _ = fit_engine.EngineRegistry().get(model, mass_coord, n_live,
                                             d.get_default("num_delete"), n_inner, PRIOR_BATCH)
    ph = phot_args(model)
    zcol, pt = z_coordinate_column(eng)
    os.makedirs(a.out, exist_ok=True)
    print(f"[{phot.id}] census of the prior start: {n_total} draws, n_live {n_live}, "
          f"mass coordinate {mass_coord}, prior file {a.priors or 'run_fits.py default'}",
          flush=True)
    for seed in parse_seeds(a.seeds):
        t0 = time.time()
        z, logl, ps = census_one(eng, ph, seed, n_live, n_total, keep)
        order = np.argsort(-logl, kind="stable")              # draw indices, best first
        rank = np.empty(n_total, np.int64)
        rank[order] = np.arange(1, n_total + 1)               # 1 = best
        thr = float(logl[order[n_live - 1]])
        if thr != ps["threshold"]:
            raise RuntimeError(f"seed {seed}: census threshold {thr!r} != prior_start's "
                               f"{ps['threshold']!r}")
        # the fit's first live set, through the engine: its z must be the census's best n_live
        x_live = eng.to_x(ps["live_u"])
        z_live = z_from_coordinate(pt, x_live[:, zcol])
        check_z(f"seed {seed} live set", z_live, z_from_theta(eng, x_live))
        if not np.array_equal(np.sort(z_live), np.sort(z[order[:n_live]])):
            raise RuntimeError(f"seed {seed}: the census's best n_live are not the fit's first "
                               "live set")
        path = os.path.join(a.out, f"{phot.id}_seed{seed}_census.npz")
        np.savez_compressed(path, z=z.astype(np.float32), logL=logl.astype(np.float32),
                            order=order.astype(np.int32), threshold=thr, n_live=n_live,
                            N=n_total, seed=seed, id=str(phot.id))
        print(f"seed {seed}: threshold log L {thr:.4f} ({time.time() - t0:.0f} s) -> {path}",
              flush=True)
        for lo, hi in windows:
            inw = (z >= lo) & (z < hi)
            n_top = int(inw[order[:n_live]].sum())
            n_ext = int(inw[order[:n_live + EXTRA]].sum())
            if inw.any():
                i = np.flatnonzero(inw)[np.argmin(rank[inw])]
                best = f"best log L {logl[i]:.2f} at rank {rank[i]} (z {z[i]:.3f})"
            else:
                best = "no draws"
            print(f"  z {lo:g}-{hi:g}: {n_top} of the best {n_live}, {n_ext} of the best "
                  f"{n_live + EXTRA}; {best}; {int(inw.sum())} of {n_total} draws", flush=True)


# ------------------------------------------------------------------ track
class _Recorder:
    """What the tracking sampler records; numpy copies of the state only."""

    def __init__(self):
        self.zcol = self.eng = self.x0 = None       # x0: the start's positions (the check)
        self.live_c, self.live_l = [], []           # per iteration, the first = the start
        self.del_max = []                           # per iteration
        self.dead_c, self.dead_l, self.dead_b, self.dead_it = [], [], [], []

    def live(self, state):
        p = state.particles
        if self.x0 is None:
            self.x0 = np.asarray(p.position).copy()
        self.live_c.append(np.asarray(p.position)[:, self.zcol].copy())
        self.live_l.append(np.asarray(p.loglikelihood).copy())

    def step(self, state, info):
        d = info.particles
        dl = np.asarray(d.loglikelihood)
        self.dead_c.append(np.asarray(d.position)[:, self.zcol].copy())
        self.dead_l.append(dl.copy())
        self.dead_b.append(np.asarray(d.loglikelihood_birth).copy())
        self.dead_it.append(np.full(dl.size, len(self.del_max) + 1))
        self.del_max.append(float(dl.max()))
        self.live(state)


class _TrackingSampler:
    """An EngineSampler whose init and step also record; everything else is the sampler's."""

    def __init__(self, inner, rec):
        self._inner, self._rec = inner, rec

    def __getattr__(self, name):                    # d, d_u, other, cache_info, prior_*, to_x
        return getattr(self._inner, name)

    def init(self, live0):
        state = self._inner.init(live0)
        self._rec.live(state)
        return state

    def compile_step(self, key, state):
        f = self._inner.compile_step(key, state)
        rec = self._rec

        def step(k, s):
            s, info = f(k, s)
            rec.step(s, info)
            return s, info
        return step


class _TrackedEngine:
    """An Engine whose sampler records; every other attribute (read or set) is the engine's."""

    def __init__(self, eng, rec):
        object.__setattr__(self, "_eng", eng)
        object.__setattr__(self, "_rec", rec)

    def __getattr__(self, name):
        return getattr(self._eng, name)

    def __setattr__(self, name, value):             # e.g. run_nss_jax's eng.n_fits += 1
        setattr(self._eng, name, value)

    def sampler(self, phot):
        self._rec.eng = self._eng
        self._rec.zcol, _ = z_coordinate_column(self._eng)
        return _TrackingSampler(self._eng.sampler(phot), self._rec)


class TrackingRegistry:
    """Wraps an EngineRegistry (default fit_engine.ENGINES): the same engines, their samplers
    recording into self.rec. Pass as fit_one(..., engines=TrackingRegistry())."""

    def __init__(self, inner=None):
        self.inner = fit_engine.ENGINES if inner is None else inner
        self.rec = _Recorder()

    def get(self, *args, **kwargs):
        eng, how = self.inner.get(*args, **kwargs)
        return _TrackedEngine(eng, self.rec), how

    @property
    def n_built(self):
        return self.inner.n_built


def save_track(rec, summary, path):
    """The recorder's arrays, with z, -> path (npz)."""
    pt = rec.eng.ll.pt
    live_c = np.array(rec.live_c)                       # (iterations + 1, n_live)
    live_z = z_from_coordinate(pt, live_c)
    check_z("track start", live_z[0], z_from_theta(rec.eng, rec.x0))   # through theta
    cat = (lambda a, dt: np.concatenate(a).astype(dt) if a else np.empty(0, dt))
    s = summary or {}
    np.savez_compressed(
        path, live_z=live_z.astype(np.float32), live_logL=np.array(rec.live_l, np.float32),
        z0=live_z[0], del_logL=np.array(rec.del_max),
        dead_z=z_from_coordinate(pt, cat(rec.dead_c, np.float64)).astype(np.float32),
        dead_logL=cat(rec.dead_l, np.float32), dead_logL_birth=cat(rec.dead_b, np.float32),
        dead_iteration=cat(rec.dead_it, np.int32),
        # the prior start's threshold as the fit JSON has it (the start's own min log L is the
        # same draw's log L recomputed by init, equal to ~1e-11), else (standard start) that min
        threshold=float(s.get("prior_start", {}).get("threshold_logL", np.min(rec.live_l[0]))),
        n_live=live_c.shape[1],
        iterations=len(rec.del_max), id=str(s.get("id")), tag=str(s.get("tag")),
        seed=s.get("settings", {}).get("seed", -1), logZ=s.get("logZ", np.nan),
        status=str(s.get("status")))
    return path


def cmd_track(a, rest):
    p = run_fits.build_parser()
    args = p.parse_args(rest)
    if args.worker:
        p.error("track runs one fit: no --worker")
    if args.catalog is None or args.id is None or args.out is None:
        p.error("track needs --catalog, --id and --out")
    if args.include_miri or args.config_used:
        p.error("track takes --band-set (no --include-miri) and no --config-used")
    args.config_data = None
    args.seed = 0 if args.seed is None else args.seed          # run_fits.main's defaults
    args.tag = run_fits.one_galaxy_tag("jax" if args.tag is None else args.tag, args.band_set)
    pm = fit_engine.PeakMemory()
    pm.start()
    reg = TrackingRegistry()
    summary = run_fits.fit_one(args, t_fit0=_T0, elapsed_from="process start (imports included)",
                              peak=pm, engines=reg)
    if summary is None or reg.rec.eng is None:
        raise SystemExit("no fit was run (see above): no track file")
    os.makedirs(a.track_out, exist_ok=True)
    path = save_track(reg.rec, summary,
                      os.path.join(a.track_out, f"{summary['id']}_{args.tag}_track.npz"))
    print(f"[{summary['id']}] track: {summary['iterations']} iterations -> {path}", flush=True)
    return path


# ------------------------------------------------------------------ summary
def window_counts(live_z, windows):
    """(iterations + 1, n_windows + 1): live points per window, the last column the rest."""
    cols = [((live_z >= lo) & (live_z < hi)).sum(axis=1) for lo, hi in windows]
    rest = live_z.shape[1] - (np.sum(cols, axis=0) if cols else 0)
    return np.column_stack(cols + [rest])


def cmd_summary(a):
    t = np.load(a.track)
    windows = parse_windows(a.windows)
    counts = window_counts(t["live_z"], windows)
    its = np.arange(counts.shape[0])
    print(f"{a.track}: id {t['id']}, tag {t['tag']}, {int(t['iterations'])} iterations, "
          f"n_live {int(t['n_live'])}, start threshold log L {float(t['threshold']):.4f}, "
          f"log Z {float(t['logZ']):.3f}, status {t['status']}")
    names = [f"z {lo:g}-{hi:g}" for lo, hi in windows]
    for k, name in enumerate(names):
        c = counts[:, k]
        zero = np.flatnonzero(c == 0)
        first0 = int(zero[0]) if zero.size else None
        show = sorted(set(its[::10]) | ({first0} if first0 is not None else set()))
        print(f"{name}: start {c[0]}, minimum {c.min()} (iteration {int(np.argmin(c))}), "
              + (f"first 0 at iteration {first0}" if first0 is not None else "never 0"))
        print("  " + "  ".join(f"{i}:{c[i]}" for i in show))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 6.5), sharex=True)
    for k, name in enumerate(names + ["other z"]):
        ax1.plot(its, counts[:, k], label=name, color=None if k < len(names) else "0.5")
    ax1.set_yscale("symlog", linthresh=1)
    ax1.set_ylim(0, int(t["n_live"]) * 1.5)
    ax1.set_ylabel("live points (log above 1, 0 at bottom)")
    ax1.legend(fontsize=8)
    ax1.set_title(f"{t['id']} {t['tag']}: live points per redshift window", fontsize=10)
    ax2.plot(np.arange(1, counts.shape[0]), t["del_logL"], color="k", lw=1)
    ax2.axhline(float(t["threshold"]), color="0.6", ls="--", lw=0.8, label="prior-start threshold")
    ax2.set_ylabel("deletion threshold log L")
    ax2.set_xlabel("NSS iteration")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    png = os.path.splitext(a.track)[0] + ".png"
    fig.savefig(png, dpi=120)
    print(f"plot -> {png}")
    return counts


# ------------------------------------------------------------------ command line
def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("census", help="every prior-start draw's z and log L, per seed")
    c.add_argument("--catalog", required=True)
    c.add_argument("--id", required=True)
    c.add_argument("--seeds", required=True, help="e.g. 0-9 or 0,3,7")
    c.add_argument("--out", required=True, help="folder of the census files")
    c.add_argument("--n-live", type=int, default=None, help="default: run_fits.py's")
    c.add_argument("--n-prior-start", type=float, default=None, help="default: run_fits.py's")
    c.add_argument("--priors", default=None, help="default: run_fits.py's (production)")
    c.add_argument("--mass-coord", choices=["cdf", "marginal"], default=None,
                   help="default: run_fits.py's")
    c.add_argument("--band-set", choices=BAND_SET_NAMES, default="bb_mb")
    c.add_argument("--windows", default=DEFAULT_WINDOWS, help="z windows lo:hi,lo:hi")
    t = sub.add_parser("track", help="a fit as run_fits.py runs it, recording the live set; takes "
                                     "every run_fits.py one-galaxy option")
    t.add_argument("--track-out", required=True, help="folder of the track file")
    s = sub.add_parser("summary", help="live counts per window of a track file, and a plot")
    s.add_argument("--track", required=True)
    s.add_argument("--windows", default=DEFAULT_WINDOWS)
    return p


def main(argv=None):
    p = build_parser()
    a, rest = p.parse_known_args(argv)
    if a.cmd == "track":
        return cmd_track(a, rest)
    if rest:
        p.error(f"unrecognized arguments: {' '.join(rest)}")
    return cmd_census(a) if a.cmd == "census" else cmd_summary(a)


if __name__ == "__main__":
    main()
