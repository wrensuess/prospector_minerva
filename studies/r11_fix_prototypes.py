"""Validation study R11 (missed solutions), fix prototypes: two candidate fixes for nested
sampling losing a narrow mode, tried on the known-answer toys of test_prior_start.py.

Why a narrow mode is lost: blackjax's nested slice sampling replaces the deleted points by slice
chains started from random surviving live points, and the chains rarely cross between modes. So
the number of live points in a narrow mode is not tied to its volume; it can drift to zero by
chance, and once it is zero the mode is gone. The toys (test_prior_start.py: 10-d unit cube, broad
Gaussian sigma 0.06 at 0.3, narrow sigma 0.04 "moderate" or 0.035 "severe" at 0.7, equal true
weight 0.5, true log Z = 0) show the mid-run bottleneck: the narrow mode's share of the constrained
volume dips (to ~3% and ~0.5%) and later dominates.

The run loop here is sampler.run_nss_core's (_nss_run's) with a prior start, on a log-likelihood of
the unit cube, with two optional variants:

1. Start boost (boost_live=M, boost_until_logx=a): hand over the best M (> n_live) of the N prior
   draws (X_h ~ Beta(M + 1, N - M)), run NSS with M live points and num_delete scaled by M / n_live
   (the same iterations per e-fold) until the expected log X (absolute: E[log X_h] plus the NSS
   phase's) reaches a, then delete the worst M - n_live live points without replacement (dead
   points with their own birth log L, as in ordinary NS with a shrinking live set) and continue
   with n_live live points and the normal num_delete to the normal termination. The phase-2 state
   is built from the surviving particles keeping their log L and birth log L; its evidence
   integrator continues the phase-1 one through the drop (the same rule as blackjax's integrator),
   so the termination criterion (log Z_live - log Z < termination) is the same quantity across the
   switch. Weights and evidence: every dead point (phase 1, the drop, phase 2) plus the final live
   points through fit_engine.log_weights_fixed (blackjax's compute_num_live takes the changing live
   count from the births and deaths), scaled by X_h, plus the prior-start discards, as _nss_run.
   With both variants off the run is _nss_run's to every digit (the test checks log Z and the
   samples against run_nss_core).

2. Protected groups (protect_min=m, protect_live=k): before every iteration of the main run, the
   live points are split into groups along coordinate 0 (for real fits: redshift). Rule: sort the
   coordinate; a gap between neighbours wider than gap_frac (default 0.2) of the live points' range
   separates two groups. When a group holds 0 < n_k <= m live points it is split off as a sub-run:
     - region: the coordinate interval from the midpoint of the gap on its left to the midpoint of
       the gap on its right (0 / 1 at the ends, and never past an interval already split off);
       fixed from then on. The sub-run's prior is the cube restricted to the interval; the main
       run's prior excludes it (moves into it are rejected).
     - volume: X_now * f for the sub-run and X_now * (1 - f) for the main run, f ~ Beta(n_k,
       n - n_k) drawn per Monte Carlo weight draw (like X_h), X_now the volume of the last deleted
       contour L* (its Monte Carlo draws, per draw).
     - refill: the sub-run gets k live points (its n_k members plus k - n_k new points), the main
       run gets back to n_live (its n - n_k plus n_k new points); new points come from slice chains
       (the async strategy's update, num_inner_steps steps each) started from the run's own
       members, under L > L* and the run's region. A sub-run's chains use its members' covariance
       when it has at least 2d members, otherwise the covariance of the whole live set at the split
       (wider; the slice shrinks it).
     - the sub-run then runs as an ordinary NSS run (k live points, num_delete scaled by k / n_live)
       to its own termination; the main run continues. At most EXCL_MAX sub-runs per run.
   Evidence and posterior: a tree of segments (the main run is cut at every split; each sub-run is
   one segment). Each segment is an ordinary NS run in its own region starting with all its live
   points at birth -inf: its log X draws come from its own births and deaths (compute_num_live's
   rule, num_live_np), its weights are L_i (X_{i-1} - X_i) (the shell rule of blackjax's integrator
   and of the prior start's discards; blackjax's log_weights uses the trapezoid, a difference far
   below the noise), times the segment's starting volume draw. Total evidence = all segments plus
   the prior-start discards, per draw.
   Simplified: (a) sub-runs never split again; (b) a sub-run runs to completion right away, then the
   main run continues (same result as running them side by side); (c) the region is an interval of
   one coordinate, so the parts of a mode outside it stay with the main run; (d) the volume share
   f uses the count at the moment the group first falls to m (a stopping rule on a falling count),
   which can bias f low; the toys measure whether it matters; (e) each segment's live points at its
   start are treated as fresh draws from its region (they are survivors and refills, uniform there
   only as far as the slice chains have mixed).

Cost: the prior draws (N) are counted separately from the sampling evaluations, which are counted
by the async strategy's recorder (async_update.nss_algorithm(..., strategy="async", recorder=...)):
"used" = the evaluations the slice chains need (the sum of every chain's stepping-out and shrink
evaluations); "computed" = what the async strategy's batch computes (passes x batch width). All runs
here use the async strategy (the same new points as blackjax's own).

Settings (the `run` subcommand; n_live 200, num_delete 20, 30 inner steps, N = 1e5 unless named):
  std_1e5, std_1e6, std_1e7   standard runs with prior starts of N draws (the live counts per mode
                              per iteration are tracked: the `dip` subcommand reads them)
  nlive400, nlive600          n_live 400 / 600 (num_delete 40 / 60), N = 1e5
  boost600, boost1000         start boost M = 600 / 1000 until log X = BOOST_UNTIL[toy] (or
                              --boost-until-logx)
  p_m10_k50, p_m10_k100, p_m20_k50, p_m20_k100   protected groups, m and k as named
  p_m10_k50_1e6, p_m10_k50_1e7                    protected groups m 10, k 50 with N = 1e6 / 1e7

Run (any folder; ~/envs/nss python; outputs by argument; keep at most 3 processes, single-threaded):
  export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
  python studies/r11_fix_prototypes.py run --toys moderate severe --settings std_1e5 std_1e6 std_1e7 \\
      --seeds 0-29 --out OUT
  python studies/r11_fix_prototypes.py dip --out OUT            # where the narrow share dips (std_* runs)
  python studies/r11_fix_prototypes.py run --toys moderate severe --settings boost600 boost1000 \\
      --seeds 0-29 --out OUT
  python studies/r11_fix_prototypes.py table --out OUT          # the comparison tables (and OUT/table.txt)
Per (toy, setting) one OUT/<toy>__<setting>.json, rewritten after every seed; seeds already in it
are skipped (rerun with --redo to replace them).

Test: test_r11_fix_prototypes.py.
"""
import argparse
import contextlib
import io
import json
import os
import sys
import time
from functools import partial
from types import SimpleNamespace

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))   # test_prior_start.py's toys
from blackjax.ns.base import StateWithLogLikelihood                    # noqa: E402
from blackjax.ns.integrator import NSIntegrator                         # noqa: E402
from blackjax.smc.tuning.from_particles import particles_covariance_matrix   # noqa: E402
from minerva_nss.fit.fit_engine import cube_logprior, log_weights_fixed, finalise_np, logsumexp_np   # noqa: E402
from minerva_nss.fit.async_update import nss_algorithm, async_levels, _blackjax_nss_default          # noqa: E402
from minerva_nss.fit.sampler import prior_start, RESAMPLE_DROPPED, log1mexp                          # noqa: E402
from minerva_nss.fit.async_update import async_strategy                                              # noqa: E402
from test_prior_start import make_loglike, D, TOYS                                                   # noqa: E402

N_LIVE, NUM_DELETE, NUM_INNER = 200, 20, 3 * D
N_PRIOR = 100000
KEEP_DISCARDS = 2000          # as test_prior_start.py's toys
PRIOR_BATCH = 20000           # run_nss_core's default
SHAPE = 100                   # Monte Carlo weight draws (as _nss_run)
TERMINATION = -3.0
MAX_ITERATIONS = 20000        # safety cap per run / sub-run
EXCL_MAX = 4                  # sub-runs per run at most
GAP_FRAC = 0.2                # a gap wider than this share of the live range separates groups
LOST = 0.05                   # narrow weight below this: the narrow mode is lost
#: boost's switch point per toy (absolute expected log X). The narrow mode's true share of the
#: constrained volume (`dip` prints it: true_narrow_share) bottoms out at log X ~ -5.5 (moderate
#: 3.2%, severe 1.1%) and stays low for ~10 e-folds; at these log X it is back to ~15% (moderate)
#: and ~12% (severe), i.e. >= 20 expected of 200 live points: the end of the low-count stretch.
BOOST_UNTIL = {"single": -14.0, "moderate": -14.0, "severe": -15.0}

SETTINGS = {
    "std_1e5": dict(n_prior=1e5), "std_1e6": dict(n_prior=1e6), "std_1e7": dict(n_prior=1e7),
    "nlive400": dict(n_live=400), "nlive600": dict(n_live=600),
    "boost600": dict(boost_live=600), "boost1000": dict(boost_live=1000),
    "p_m10_k50": dict(protect_min=10, protect_live=50),
    "p_m10_k100": dict(protect_min=10, protect_live=100),
    "p_m20_k50": dict(protect_min=20, protect_live=50),
    "p_m20_k100": dict(protect_min=20, protect_live=100),
    # protection on top of a larger prior start (the handover bottleneck is out of its reach)
    "p_m10_k50_1e6": dict(protect_min=10, protect_live=50, n_prior=1e6),
    "p_m10_k50_1e7": dict(protect_min=10, protect_live=50, n_prior=1e7),
}


# ------------------------------------------------------------------ evaluation counter
class EvalCounter:
    """The async strategy's recorder: likelihood evaluations of every NS iteration (and refill)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.used = 0          # what the slice chains need (sum of their own counts)
        self.computed = 0      # what the async batch computes (passes x width)
        self.calls = 0

    def __call__(self, info):
        self.used += int(np.sum(info["n_left"]) + np.sum(info["n_right"]) +
                         np.sum(info["n_shrink"]))
        self.computed += int(np.sum(np.asarray(info["passes"]) * np.asarray(info["widths"])))
        self.calls += 1

    def read(self):
        jax.effects_barrier()
        return self.used, self.computed


COUNTER = EvalCounter()
_CACHE = {}


def _cached(key, make):
    if key not in _CACHE:
        _CACHE[key] = make()
    return _CACHE[key]


def _loglike(toy):
    return _cached(("ll", toy), lambda: make_loglike(TOYS[toy]))


def _prior_eval(toy):
    """run_nss_core's prior-start evaluator (_PlainSampler.prior_evaluator), compiled once."""
    def make():
        f = jax.jit(jax.vmap(_loglike(toy)[0])).lower(
            jnp.zeros((PRIOR_BATCH, D), jnp.float64)).compile()
        return lambda b, u: f(u)
    return _cached(("prior", toy), make)


# ------------------------------------------------------------------ plain cube (base, boost)
def _algo(toy, nd, count):
    return _cached(("algo", toy, nd, count), lambda: nss_algorithm(
        cube_logprior, _loglike(toy)[0], NUM_INNER, nd, strategy="async",
        recorder=COUNTER if count else None))


def _init(toy, nd, count):
    return _cached(("init", toy, nd, count), lambda: jax.jit(_algo(toy, nd, count).init))


def _step(toy, n, nd, count, key, state):
    """_PlainSampler.compile_step, compiled once per (toy, n live, num_delete)."""
    return _cached(("step", toy, n, nd, count),
                   lambda: jax.jit(_algo(toy, nd, count).step).lower(key, state).compile())


def _f64(x):
    return jnp.asarray(np.float64(x), dtype=jnp.float64)


def _np_particles(p, idx=None):
    q = jax.tree.map(np.asarray, p)
    return q if idx is None else jax.tree.map(lambda a: a[idx], q)


def shrink_live(state, n_keep, init_fn):
    """Delete the worst len - n_keep live points without replacement. -> (state with n_keep live
    points: their own log L and birth log L, the integrator continued through the deletions as
    blackjax's update_integrator does it; the deleted points as a dead record)."""
    p = _np_particles(state.particles)
    L = p.loglikelihood
    n = L.size
    order = np.argsort(L, kind="stable")
    drop_i, keep_i = order[:n - n_keep], order[n - n_keep:]
    dropped, kept = _np_particles(p, drop_i), _np_particles(p, keep_i)
    n_i = np.arange(n, n_keep, -1).astype(float)          # live count before each deletion
    logx0 = float(state.integrator.logX)
    logx = logx0 - np.cumsum(1.0 / n_i)
    prev = np.concatenate([[logx0], logx[:-1]])
    logw = L[drop_i] + prev + log1mexp(-1.0 / n_i)
    logz = np.logaddexp(float(state.integrator.logZ), logsumexp_np(logw))
    logz_live = logsumexp_np(kept.loglikelihood) - np.log(n_keep) + logx[-1]
    new = init_fn(jnp.asarray(kept.position))
    new = new._replace(
        particles=new.particles._replace(loglikelihood=jnp.asarray(kept.loglikelihood),
                                         loglikelihood_birth=jnp.asarray(kept.loglikelihood_birth)),
        integrator=NSIntegrator(_f64(logx[-1]), _f64(logz), _f64(logz_live)))
    return new, SimpleNamespace(particles=dropped)


def _prior(toy, n_hand, n_prior, k0):
    """The prior start (sampler.prior_start, as _nss_run calls it) or the standard start."""
    if n_prior and n_prior > n_hand:
        with contextlib.redirect_stdout(io.StringIO()):
            ps = prior_start(None, D, n_hand, int(n_prior), k0, PRIOR_BATCH, KEEP_DISCARDS,
                             batch_eval=_prior_eval(toy), resample_dropped=RESAMPLE_DROPPED)
        return ps, jnp.asarray(ps["live_u"])
    return None, jax.random.uniform(k0, (n_hand, D), dtype=jnp.float64)


def _assemble(ps, logw, u_out, logl_out):
    """_nss_run's end (after the NSS-phase weights are scaled by X_h): add the prior start's
    discards, then logZ draws and the posterior weights (log-mean-exp over the draws)."""
    if ps is not None:
        logz_draws = np.logaddexp(logsumexp_np(logw, axis=0), ps["logz_disc"])
        kept = np.repeat(ps["kept_logw"][:, None], logw.shape[1], axis=1)
        logw = np.concatenate([kept, logw])
        u_out = np.concatenate([ps["kept_u"], u_out])
        logl_out = np.concatenate([ps["kept_l"], logl_out])
        if ps["res_u"].shape[0]:
            logw = np.concatenate([logw, np.repeat(ps["res_logw"][:, None], logw.shape[1], 1)])
            u_out = np.concatenate([u_out, ps["res_u"]])
            logl_out = np.concatenate([logl_out, ps["res_l"]])
    else:
        logz_draws = logsumexp_np(logw, axis=0)
    lw = logsumexp_np(logw, axis=1) - np.log(logw.shape[1])
    with np.errstate(invalid="ignore"):
        lw -= lw.max()
        w = np.exp(lw)
        w /= w.sum()
    return logz_draws, u_out, logl_out, w


def _summary(toy, res, ps, n_prior_draws, t0):
    is_narrow = _loglike(toy)[1]
    used, computed = COUNTER.read()
    lz = res["logz_draws"]
    out = dict(logz=float(np.mean(lz)), logz_err=float(np.std(lz)),
               evals_used=used, evals_computed=computed, prior_draws=int(n_prior_draws),
               wall_s=time.time() - t0, status=res.get("status", "ok"))
    if is_narrow is not None:
        out["narrow_w"] = float(res["w"][is_narrow(res["u"])].sum())
    return out


def run_boost(toy, seed, n_live=N_LIVE, num_delete=NUM_DELETE, n_prior=N_PRIOR, boost_live=None,
              boost_until_logx=None, termination=TERMINATION, count=True, track=False,
              max_iterations=MAX_ITERATIONS, full=False):
    """The base run (boost_live None: _nss_run with a prior start of n_prior draws, or the
    standard start if n_prior <= n_live) or the start boost. count: attach the evaluation
    recorder (False: the algorithm exactly as run_nss_core builds it). track: record per iteration
    the live points in the narrow mode and the absolute expected log X. full: also return the
    samples (u, logl, w) and logZ draws."""
    t0 = time.time()
    loglike, is_narrow = _loglike(toy)
    m_hand = n_live if boost_live is None else int(boost_live)
    if boost_live is not None:
        if not (m_hand > n_live and n_prior and n_prior > m_hand and boost_until_logx is not None):
            raise ValueError("boost needs boost_live > n_live, a prior start of more draws, and "
                             "boost_until_logx")
    nd1 = num_delete if m_hand == n_live else int(round(num_delete * m_hand / n_live))
    COUNTER.reset()
    key = jax.random.PRNGKey(seed)
    key, k0 = jax.random.split(key)
    ps, live0 = _prior(toy, m_hand, n_prior, k0)
    state = _init(toy, nd1, count)(live0)
    step = _step(toy, m_hand, nd1, count, key, state)
    logx_h = ps["logx_expected"] if ps is not None else 0.0
    dead, it, phase, status, switch = [], 0, (1 if boost_live is not None else 2), "ok", None
    trk_n, trk_x = [], []
    while True:
        crit = float(state.integrator.logZ_live - state.integrator.logZ)
        if np.isnan(crit):
            status = "nonfinite"
            break
        if crit < termination:
            break
        if it >= max_iterations:
            status = "capped"
            break
        if phase == 1 and logx_h + float(state.integrator.logX) <= boost_until_logx:
            state, drop = shrink_live(state, n_live, _init(toy, num_delete, count))
            dead.append(drop)
            step = _step(toy, n_live, num_delete, count, key, state)
            phase, switch = 2, dict(iteration=it, logx=logx_h + float(state.integrator.logX))
            continue
        if track and is_narrow is not None:
            trk_n.append(int(is_narrow(np.asarray(state.particles.position)).sum()))
            trk_x.append(logx_h + float(state.integrator.logX))
        key, sub = jax.random.split(key)
        state, info = step(sub, state)
        dead.append(info._replace(update_info=None))
        it += 1
    jax.block_until_ready(state)
    u_out, logl_out, logl_birth = finalise_np(state, dead)
    key, kw = jax.random.split(key)
    logw = log_weights_fixed(kw, logl_out, logl_birth, shape=SHAPE)
    if ps is not None:
        key, kb = jax.random.split(key)
        log_xh = np.log(np.asarray(jax.random.beta(
            kb, m_hand + 1, ps["n_total"] - m_hand, shape=(logw.shape[1],), dtype=jnp.float64)))
        logw = logw + log_xh[None, :]
    logz_draws, u, logl, w = _assemble(ps, logw, u_out, logl_out)
    if not (np.all(np.isfinite(logz_draws)) and np.all(np.isfinite(w))):
        status = "nonfinite"
    res = dict(logz_draws=logz_draws, u=u, logl=logl, w=w, status=status)
    out = _summary(toy, res, ps, ps["n_total"] if ps is not None else m_hand, t0)
    out.update(iterations=it, switch=switch)
    if track:
        out.update(track_narrow=trk_n, track_logx=trk_x)
    if full:
        out.update(res, logl_birth=logl_birth, logl_nss=logl_out)
    return out


# ------------------------------------------------------------------ protected groups
def region_logprior(u, reg):
    """The unit cube, restricted to reg[0] = [lo, hi] in coordinate 0 and outside every open
    interval reg[1:] (unused rows: [2, 2], empty)."""
    u0 = u[0]
    inside = jnp.all((u >= 0.0) & (u <= 1.0)) & (u0 >= reg[0, 0]) & (u0 <= reg[0, 1])
    excl = jnp.any((u0 > reg[1:, 0]) & (u0 < reg[1:, 1]))
    return jnp.where(inside & ~excl, 0.0, -jnp.inf)


def _ralgo(toy, nd, reg):
    return nss_algorithm(partial(region_logprior, reg=reg), _loglike(toy)[0], NUM_INNER, nd,
                         strategy="async", recorder=COUNTER)


def _rinit(toy):
    return _cached(("rinit", toy), lambda: jax.jit(
        lambda pos, reg: _ralgo(toy, 1, reg).init(pos)))


def _rstep(toy, nd):
    return _cached(("rstep", toy, nd), lambda: jax.jit(
        lambda key, state, reg: _ralgo(toy, nd, reg).step(key, state)))


def _rrefill(toy, r):
    """r new particles by slice chains (the async strategy's update, NUM_INNER steps) started from
    random particles with L > L0, under L > L0 and the region."""
    def make():
        def f(key, particles, l0, cf, reg):
            upd = async_strategy(partial(region_logprior, reg=reg), _loglike(toy)[0],
                                 max_expansions=_blackjax_nss_default("max_steps"),
                                 max_shrinkage=_blackjax_nss_default("max_shrinkage"),
                                 levels=async_levels(r), recorder=COUNTER)(None, NUM_INNER, r)
            return upd(key, SimpleNamespace(particles=particles), l0, cf)[0]
        return jax.jit(f)
    return _cached(("refill", toy, r), make)


def _empty_region():
    reg = np.full((EXCL_MAX + 1, 2), 2.0)
    reg[0] = [0.0, 1.0]
    return reg


def find_groups(x, gap_frac=GAP_FRAC):
    """Groups of the values x along their sorted order, split where the gap between neighbours is
    wider than gap_frac of their range. -> (list of index arrays in increasing x, gap midpoints)."""
    x = np.asarray(x, float)
    order = np.argsort(x, kind="stable")
    xs = x[order]
    rng = xs[-1] - xs[0]
    if x.size < 2 or rng <= 0:
        return [order], np.empty(0)
    cut = np.flatnonzero(np.diff(xs) > gap_frac * rng)
    return np.split(order, cut + 1), (xs[cut] + xs[cut + 1]) / 2


def merge_small(groups, mids, m):
    """Merge every run of neighbouring groups that each hold <= m points into one group (a small
    mode whose few points happen to leave a gap is not cut into pieces; the merged group may then
    hold more than m and wait). -> (groups, mids)."""
    out, out_mids, last = [groups[0]], [], groups[0].size
    for g, mid in zip(groups[1:], mids):
        small = last <= m and g.size <= m
        last = g.size
        if small:
            out[-1] = np.concatenate([out[-1], g])
        else:
            out.append(g)
            out_mids.append(mid)
    return out, np.asarray(out_mids)


def pick_group(x, m, gap_frac=GAP_FRAC, edges=(0.0, 1.0)):
    """The smallest group with 0 < size <= m (None if none, or only one group), and its interval:
    from the gap midpoint on its left to the one on its right, never past an edge (0, 1, the ends
    of intervals already split off). Groups: find_groups, then runs of neighbouring groups of
    <= m points each merged (merge_small). -> (members, lo, hi) or None."""
    groups, mids = merge_small(*find_groups(x, gap_frac), m)
    if len(groups) < 2:
        return None
    sizes = np.array([g.size for g in groups])
    ok = np.flatnonzero((sizes > 0) & (sizes <= m))
    if ok.size == 0:
        return None
    i = ok[np.argmin(sizes[ok])]
    g = groups[i]
    gmin, gmax = float(np.min(x[g])), float(np.max(x[g]))
    los = [e for e in edges if e <= gmin] + ([mids[i - 1]] if i > 0 else [])
    his = [e for e in edges if e >= gmax] + ([mids[i]] if i < len(groups) - 1 else [])
    return g, float(max(los)), float(min(his))


def _chol(pos):
    return jnp.linalg.cholesky(jnp.atleast_2d(particles_covariance_matrix(jnp.asarray(pos))))


def _refill(toy, key, members, n_slots, r, l0, cf, reg):
    """members (numpy particles) plus n_slots - len(members) new points (r per refill call).
    -> (key, positions (n_slots, d))."""
    nm = members.loglikelihood.size
    need = n_slots - nm
    if need <= 0:
        return key, members.position[:n_slots]
    pos = np.repeat(members.position[:1], n_slots, axis=0)
    pos[:nm] = members.position
    ll = np.full(n_slots, -np.inf)
    ll[:nm] = members.loglikelihood
    parts = StateWithLogLikelihood(jnp.asarray(pos), jnp.zeros(n_slots), jnp.asarray(ll),
                                   jnp.full(n_slots, jnp.nan))
    new = []
    while sum(a.shape[0] for a in new) < need:
        key, kk = jax.random.split(key)
        new.append(np.asarray(_rrefill(toy, r)(kk, parts, _f64(l0), cf, jnp.asarray(reg)).position))
    return key, np.concatenate([members.position] + new)[:n_slots]


def _fresh(toy, pos, reg, logx=0.0, logz=-np.inf):
    """A state for a new segment: positions with births -inf (NaN, blackjax's init), and the
    integrator at volume logx with evidence logz so far (termination bookkeeping only)."""
    st = _rinit(toy)(jnp.asarray(pos), jnp.asarray(reg))
    ll = np.asarray(st.particles.loglikelihood)
    logz_live = logsumexp_np(ll) - np.log(ll.size) + logx
    return st._replace(integrator=NSIntegrator(_f64(logx), _f64(logz), _f64(logz_live)))


def num_live_np(death, birth):
    """blackjax.ns.utils.compute_num_live in numpy: the live count just before each death, deaths
    in increasing log L; births at the same log L count after the deaths there; NaN birth = -inf.
    death: the dead points' log L; birth: the birth log L of EVERY point of the run (also those
    still alive). -> (order of the deaths, num_live)."""
    death = np.asarray(death, float)
    b = np.sort(np.where(np.isnan(birth), -np.inf, np.asarray(birth, float)))
    order = np.argsort(death, kind="stable")
    nb = np.searchsorted(b, death[order], side="left")
    return order, nb - np.arange(death.size)


def segment_logx(death, birth, rng, ndraw=SHAPE):
    """Monte Carlo log X after each death (in increasing log L) of one NS run whose points have
    these births. -> (order, logX (n, ndraw))."""
    order, nl = num_live_np(death, birth)
    if np.any(nl < 1):
        raise RuntimeError("segment bookkeeping: a death with no live point")
    t = np.log1p(-rng.uniform(size=(death.size, ndraw))) / nl[:, None]
    return order, np.cumsum(t, axis=0)


def tree_log_weights(segs, splits, log_xh, rng, ndraw=SHAPE):
    """Weights of every dead point of every segment (see the module docstring), per draw.
    segs: in creation order (a parent before its children), each dict(parent, frac=(kind, split
    id) or None, death, birth_all, u). -> (u, logl, logw (n, ndraw), per-segment log V draws)."""
    f = {i: rng.beta(s["n_k"], s["n"] - s["n_k"], ndraw) for i, s in enumerate(splits)}
    logv, logx_end, out_u, out_l, out_w = {}, {}, [], [], []
    for i, s in enumerate(segs):
        if s["parent"] is None:
            lv = log_xh
        else:
            kind, sid = s["frac"]
            lf = np.log(f[sid]) if kind == "group" else np.log1p(-f[sid])
            lv = logv[s["parent"]] + logx_end[s["parent"]] + lf
        logv[i] = lv
        death = s["death"]
        if death.size == 0:
            logx_end[i] = np.zeros(ndraw)
            continue
        order, lx = segment_logx(death, s["birth_all"], rng, ndraw)
        prev = np.concatenate([np.zeros((1, ndraw)), lx[:-1]])
        lw = death[order][:, None] + lv[None, :] + prev + log1mexp(lx - prev)
        logx_end[i] = lx[-1]
        out_u.append(s["u"][order])
        out_l.append(death[order])
        out_w.append(lw)
    return np.concatenate(out_u), np.concatenate(out_l), np.concatenate(out_w), logv


def _close(seg, dead, final=None, live_birth=None):
    """Turn a segment's dead records into arrays: death log L, positions, the births of all its
    points (dead, plus the live points at its end: as deaths too if final)."""
    parts = [_np_particles(d.particles) for d in dead]
    if final is not None:
        parts.append(_np_particles(final))
    seg["death"] = np.concatenate([p.loglikelihood for p in parts]) if parts else np.empty(0)
    seg["u"] = np.concatenate([p.position for p in parts]) if parts else np.empty((0, D))
    births = [p.loglikelihood_birth for p in parts]
    if live_birth is not None:
        births.append(np.asarray(live_birth))
    seg["birth_all"] = np.concatenate(births) if births else np.empty(0)


def _sub_loop(toy, key, state, step, reg, termination, max_iterations):
    dead, it = [], 0
    while it < max_iterations:
        crit = float(state.integrator.logZ_live - state.integrator.logZ)
        if not crit >= termination:            # below termination, or NaN
            break
        key, sub = jax.random.split(key)
        state, info = step(sub, state, reg)
        dead.append(info._replace(update_info=None))
        it += 1
    return key, state, dead, it


def run_protected(toy, seed, n_live=N_LIVE, num_delete=NUM_DELETE, n_prior=N_PRIOR,
                  protect_min=10, protect_live=50, gap_frac=GAP_FRAC, termination=TERMINATION,
                  max_iterations=MAX_ITERATIONS, force_split=None, full=False):
    """The protected-groups variant (module docstring). force_split=(iteration, lo, hi): split off
    the live points with lo <= u0 <= hi at that iteration (a test of the bookkeeping), and no
    automatic splits."""
    t0 = time.time()
    k = int(protect_live)
    nd_sub = max(1, int(round(num_delete * k / n_live)))
    COUNTER.reset()
    key = jax.random.PRNGKey(seed)
    key, k0 = jax.random.split(key)
    ps, live0 = _prior(toy, n_live, n_prior, k0)
    reg_main = _empty_region()
    n_excl = 0
    state = _fresh(toy, live0, reg_main)
    step_m, step_s = _rstep(toy, num_delete), _rstep(toy, nd_sub)
    l_star = float(ps["kept_l"][0]) if ps is not None and ps["kept_l"].size else -np.inf
    segs, splits, dead, it, it_sub, status = [dict(parent=None, frac=None)], [], [], 0, 0, "ok"
    cur = 0
    while True:
        crit = float(state.integrator.logZ_live - state.integrator.logZ)
        if np.isnan(crit):
            status = "nonfinite"
            break
        if crit < termination:
            break
        if it >= max_iterations:
            status = "capped"
            break
        g = None
        if force_split is not None:
            if it == force_split[0] and not splits:
                x0 = np.asarray(state.particles.position[:, 0])
                g = (np.flatnonzero((x0 >= force_split[1]) & (x0 <= force_split[2])),
                     float(force_split[1]), float(force_split[2]))
        elif n_excl < EXCL_MAX:
            edges = [0.0, 1.0] + list(reg_main[1:1 + n_excl].ravel())
            g = pick_group(np.asarray(state.particles.position[:, 0]), protect_min, gap_frac,
                           edges)
        if g is not None and 0 < g[0].size < n_live:
            members, lo, hi = g
            p = _np_particles(state.particles)
            rest = np.setdiff1d(np.arange(n_live), members)
            n_k = members.size
            _close(segs[cur], dead, live_birth=p.loglikelihood_birth)
            sid = len(splits)
            splits.append(dict(n=n_live, n_k=int(n_k), lo=lo, hi=hi, iteration=it,
                               logL_star=l_star, logx_expected_rel=float(state.integrator.logX)))
            cf_all = _chol(p.position)
            cf_g = _chol(p.position[members]) if n_k >= 2 * D else cf_all
            # the sub-run, to its own termination
            reg_sub = _empty_region()
            reg_sub[0] = [lo, hi]
            key, pos = _refill(toy, key, _np_particles(p, members), max(k, n_k), nd_sub, l_star,
                               cf_g, reg_sub)
            st_s = _fresh(toy, pos, reg_sub)
            key, st_s, dead_s, its = _sub_loop(toy, key, st_s, step_s, jnp.asarray(reg_sub),
                                               termination, max_iterations)
            it_sub += its
            seg_s = dict(parent=cur, frac=("group", sid))
            _close(seg_s, dead_s, final=st_s.particles)
            splits[-1]["sub_iterations"] = its
            segs.append(seg_s)
            # the main run, refilled to n_live outside the interval
            reg_main[1 + n_excl] = [lo, hi]
            n_excl += 1
            key, pos = _refill(toy, key, _np_particles(p, rest), n_live, num_delete, l_star,
                               _chol(p.position[rest]), reg_main)
            logx_m = float(state.integrator.logX) + np.log((n_live - n_k) / n_live)
            state = _fresh(toy, pos, reg_main, logx_m, float(state.integrator.logZ))
            segs.append(dict(parent=cur, frac=("rest", sid)))
            cur, dead = len(segs) - 1, []
            continue
        key, sub = jax.random.split(key)
        state, info = step_m(sub, state, jnp.asarray(reg_main))
        dead.append(info._replace(update_info=None))
        l_star = max(l_star, float(np.max(np.asarray(info.particles.loglikelihood))))
        it += 1
    _close(segs[cur], dead, final=state.particles)
    for s in segs:
        if "death" not in s:
            raise RuntimeError("protected run: a segment was never closed")
    key, kw = jax.random.split(key)          # as run_boost (kw unused here)
    key, kb = jax.random.split(key)
    if ps is not None:
        log_xh = np.log(np.asarray(jax.random.beta(kb, n_live + 1, ps["n_total"] - n_live,
                                                   shape=(SHAPE,), dtype=jnp.float64)))
    else:
        log_xh = np.zeros(SHAPE)
    rng = np.random.default_rng([seed, 0x511])
    u_out, logl_out, logw, _ = tree_log_weights(segs, splits, log_xh, rng, SHAPE)
    logz_draws, u, logl, w = _assemble(ps, logw, u_out, logl_out)
    if not (np.all(np.isfinite(logz_draws)) and np.all(np.isfinite(w))):
        status = "nonfinite"
    res = dict(logz_draws=logz_draws, u=u, logl=logl, w=w, status=status)
    out = _summary(toy, res, ps, ps["n_total"] if ps is not None else n_live, t0)
    is_narrow = _loglike(toy)[1]
    if is_narrow is not None:   # which mode each sub-run holds (share of its points in the narrow)
        for s, seg in zip(splits, [x for x in segs if x["frac"] and x["frac"][0] == "group"]):
            s["narrow_share_of_subrun"] = float(np.mean(is_narrow(seg["u"]))) if seg["u"].size \
                else float("nan")
    out.update(iterations=it, sub_iterations=it_sub, n_splits=len(splits),
               splits=[{kk: (float(v) if isinstance(v, (np.floating, float)) else v)
                        for kk, v in s.items()} for s in splits])
    if full:
        out.update(res, segs=segs)
    return out


# ------------------------------------------------------------------ driver
def run_setting(toy, setting, seed, boost_until=None):
    kw = dict(SETTINGS[setting])
    n_live = kw.pop("n_live", N_LIVE)
    nd = int(round(NUM_DELETE * n_live / N_LIVE))
    n_prior = kw.pop("n_prior", N_PRIOR)
    if "protect_min" in kw:
        return run_protected(toy, seed, n_live, nd, n_prior, **kw)
    if "boost_live" in kw:
        kw["boost_until_logx"] = BOOST_UNTIL[toy] if boost_until is None else boost_until
    return run_boost(toy, seed, n_live, nd, n_prior, track=setting.startswith("std"), **kw)


def parse_seeds(text):
    out = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def _path(out, toy, setting):
    return os.path.join(out, f"{toy}__{setting}.json")


def _write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=0, default=float)
    os.replace(tmp, path)


def cmd_run(a):
    os.makedirs(a.out, exist_ok=True)
    for toy in a.toys:
        for setting in a.settings:
            path = _path(a.out, toy, setting)
            doc = json.load(open(path)) if os.path.exists(path) else dict(
                toy=toy, setting=setting, settings=SETTINGS[setting], runs={})
            if setting.startswith("boost"):
                doc["boost_until_logx"] = BOOST_UNTIL[toy] if a.boost_until_logx is None \
                    else a.boost_until_logx
            for s in parse_seeds(a.seeds):
                if str(s) in doc["runs"] and not a.redo:
                    continue
                r = run_setting(toy, setting, s, a.boost_until_logx)
                doc["runs"][str(s)] = r
                _write_json(path, doc)
                msg = (f"{toy:8s} {setting:11s} seed {s:3d}: logZ {r['logz']:+.3f} +- "
                       f"{r['logz_err']:.3f}  narrow {r.get('narrow_w', float('nan')):.3f}  it "
                       f"{r['iterations']}  evals {r['evals_used']}  {r['wall_s']:.1f} s")
                if "n_splits" in r:
                    msg += f"  splits {r['n_splits']} (sub it {r['sub_iterations']})"
                if r.get("switch"):
                    msg += f"  switch at it {r['switch']['iteration']}"
                print(msg, flush=True)


def _load(out):
    docs = {}
    for f in sorted(os.listdir(out)):
        if f.endswith(".json") and "__" in f:
            d = json.load(open(os.path.join(out, f)))
            docs[(d["toy"], d["setting"])] = d
    return docs


def true_narrow_share(toy, logx, n_mc=2_000_000, seed=0):
    """The narrow mode's share (points where the narrow component dominates) of the volume above
    the contour at each log X: Monte Carlo of n_mc uniform draws for log X >= log(2000 / n_mc);
    below, the two disjoint balls (r_i^2 = 2 s_i^2 (c_i + log 0.5 - lambda); exact while the broad
    ball, centre 0.3, has r < 0.3)."""
    from math import lgamma
    s2 = TOYS[toy]
    c1 = -D * np.log(np.sqrt(2 * np.pi) * 0.06)
    c2 = -D * np.log(np.sqrt(2 * np.pi) * s2)
    u = np.random.default_rng(seed).uniform(size=(n_mc, D))
    a_ = -0.5 * np.sum((u - 0.3) ** 2, 1) / 0.06 ** 2 + c1
    b_ = -0.5 * np.sum((u - 0.7) ** 2, 1) / s2 ** 2 + c2
    nar = (b_ > a_)[np.argsort(-np.logaddexp(a_, b_))]
    lam = c1 + np.log(0.5) - np.geomspace(1e-3, 80, 20000)
    r1, r2 = (np.sqrt(2 * s ** 2 * (c + np.log(0.5) - lam)) for s, c in ((0.06, c1), (s2, c2)))
    lx_ball = D / 2 * np.log(np.pi) - lgamma(D / 2 + 1) + np.log(r1 ** D + r2 ** D)
    out = []
    for lx in logx:
        m = int(np.exp(lx) * n_mc)
        if m >= 2000:
            out.append(float(nar[:m].mean()))
        else:
            j = np.argmin(np.abs(lx_ball - lx))
            out.append(float(r2[j] ** D / (r1[j] ** D + r2[j] ** D)))
    return np.array(out)


def cmd_dip(a):
    """The narrow mode's true volume share vs log X, and where its live count bottoms out in the
    tracked std_* runs."""
    grid = np.arange(-1.0, -21.0, -1.0)
    lines = []
    for toy in ("moderate", "severe"):
        sh = true_narrow_share(toy, grid)
        lines.append(f"{toy:8s} true narrow share: " + "  ".join(
            f"{x:.0f}:{v:.3f}" for x, v in zip(grid, sh)))
    for (toy, setting), d in sorted(_load(a.out).items()):
        if not setting.startswith("std"):
            continue
        kept, lost = [], []
        for r in d["runs"].values():
            n, x = np.array(r["track_narrow"]), np.array(r["track_logx"])
            if n.size == 0:
                continue
            if np.any(n == 0):
                j = int(np.argmax(n == 0))
                lost.append((x[j], j, n[0]))
            else:
                j = int(np.argmin(n))
                kept.append((n[j], x[j], j, n[0]))
        line = f"{toy:8s} {setting:8s}: kept {len(kept)}, "
        if kept:
            k_ = np.array(kept)
            line += (f"min narrow count median {np.median(k_[:, 0]):.0f} (range {k_[:, 0].min():.0f}"
                     f"-{k_[:, 0].max():.0f}) at log X median {np.median(k_[:, 1]):.2f} (range "
                     f"{k_[:, 1].min():.2f} to {k_[:, 1].max():.2f}), iteration median "
                     f"{np.median(k_[:, 2]):.0f}; at the handover median {np.median(k_[:, 3]):.0f}")
        if lost:
            l_ = np.array(lost)
            line += (f"; lost {len(lost)}: count 0 reached at log X median {np.median(l_[:, 0]):.2f}"
                     f" (range {l_[:, 0].min():.2f} to {l_[:, 0].max():.2f}), iteration median "
                     f"{np.median(l_[:, 1]):.0f}; at the handover median {np.median(l_[:, 2]):.0f}")
        lines.append(line)
    print("\n".join(lines))


def _stats(runs):
    lz = np.array([r["logz"] for r in runs])
    le = np.array([r["logz_err"] for r in runs])
    wn = np.array([r.get("narrow_w", np.nan) for r in runs])
    return dict(n=len(runs), lost=int(np.sum(wn < LOST)), wn_mean=float(np.mean(wn)),
                wn_std=float(np.std(wn, ddof=1)), lz_mean=float(lz.mean()),
                lz_se=float(lz.std(ddof=1) / np.sqrt(lz.size)),
                ratio=float(lz.std(ddof=1) / le.mean()),
                evals=float(np.median([r["evals_used"] for r in runs])),
                evals_computed=float(np.median([r["evals_computed"] for r in runs])),
                prior=float(np.median([r["prior_draws"] for r in runs])),
                splits=float(np.mean([r.get("n_splits", 0) for r in runs])))


def cmd_table(a):
    docs = _load(a.out)
    toys = sorted({t for t, _ in docs}, key=lambda t: list(TOYS).index(t))
    lines = []
    for toy in toys:
        ref = docs.get((toy, "std_1e5"))
        ref_ev = _stats(list(ref["runs"].values()))["evals"] if ref else np.nan
        lines.append(f"\n{toy} (true log Z 0, narrow weight 0.5; lost = narrow weight < {LOST})")
        lines.append(f"{'setting':14s} {'seeds':>3s} {'lost':>5s} {'narrow w':>13s} "
                     f"{'log Z':>15s} {'scat/quot':>9s} {'evals/std':>9s} {'evals med':>10s} "
                     f"{'prior draws':>11s} {'splits':>6s}")
        for setting in SETTINGS:
            d = docs.get((toy, setting))
            if not d or not d["runs"]:
                continue
            s = _stats(list(d["runs"].values()))
            lines.append(f"{setting:14s} {s['n']:3d} {s['lost']:2d}/{s['n']:<2d} "
                         f"{s['wn_mean']:.3f}+-{s['wn_std']:.3f} {s['lz_mean']:+.3f}+-{s['lz_se']:.3f}"
                         f"    {s['ratio']:6.2f}   {s['evals'] / ref_ev:7.2f}  {s['evals']:10.0f} "
                         f"{s['prior']:11.0f} {s['splits']:6.2f}")
            if setting == "std_1e5":
                lines.append(_pooled(toy, d, ref_ev))
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(a.out, "table.txt"), "w") as fh:
        fh.write(text + "\n")


def _pooled(toy, d, ref_ev):
    """Pooling 3 standard seeds (0-2, 3-5, ...): evidence-weighted narrow weight, log of the mean
    evidence, lost if the pooled weight < LOST; and p^3 from the single-run loss rate p (the pool
    loses the mode only when all three runs lose it; 1 - p^3 = found by at least one)."""
    runs = [d["runs"][k] for k in sorted(d["runs"], key=int)]
    trip = [runs[i:i + 3] for i in range(0, len(runs) - len(runs) % 3, 3)]
    if not trip:
        return ""
    wn, lz = [], []
    for t in trip:
        z = np.array([r["logz"] for r in t])
        w = np.exp(z - z.max())
        wn.append(float(np.sum(w * np.array([r["narrow_w"] for r in t])) / w.sum()))
        lz.append(float(z.max() + np.log(w.mean())))
    wn, lz = np.array(wn), np.array(lz)
    p = np.mean([r["narrow_w"] < LOST for r in runs])
    return (f"{'pool3 std_1e5':14s} {len(trip):3d} {int(np.sum(wn < LOST)):2d}/{len(trip):<2d} "
            f"{wn.mean():.3f}+-{wn.std(ddof=1):.3f} {lz.mean():+.3f}+-"
            f"{lz.std(ddof=1) / np.sqrt(lz.size):.3f}    {'':6s}   {3.0:7.2f}  {3 * ref_ev:10.0f} "
            f"{3 * N_PRIOR:11.0f}   (all 3 lose it: p^3 = {p ** 3:.3f}, p = {p:.2f})")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--toys", nargs="+", default=["moderate", "severe"], choices=list(TOYS))
    r.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=list(SETTINGS))
    r.add_argument("--seeds", default="0-29")
    r.add_argument("--out", required=True)
    r.add_argument("--boost-until-logx", type=float, default=None,
                   help="absolute expected log X of the boost's switch (default BOOST_UNTIL[toy])")
    r.add_argument("--redo", action="store_true", help="rerun seeds already in the json")
    for name in ("dip", "table"):
        q = sp.add_parser(name)
        q.add_argument("--out", required=True)
    a = p.parse_args(argv)
    {"run": cmd_run, "dip": cmd_dip, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    main()
