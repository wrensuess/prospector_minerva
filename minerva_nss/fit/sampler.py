"""The nested slice sampler of a fit.

A run starts from a live set: n_live prior draws, or with the prior start the best n_live of many
prior draws. It then runs nested slice sampling (async_update.nss_algorithm: the async update by
default, or blackjax's own) until the evidence left in the live set is small, and with the prior
start represents the discarded draws that keep no position by resampling them. It returns the
weighted samples (u, log L, posterior weight w), the Monte Carlo draws of log Z, a status and
the timings. run_nss_jax runs one galaxy on an engine compiled once per process (fit_engine.py);
run_nss_core compiles everything for one call (tests and toy problems).

Prior start (n_prior_start N > n_live): draw N points from the prior, delete the worst N - n_live
one at a time WITHOUT replacement (no MCMC), and start NSS from the best n_live. This is ordinary
nested sampling with a live set that shrinks from N to n_live. The bookkeeping is split in two:
- discard phase: live counts N, N-1, ..., n_live+1 are known exactly. The handover contour is
  the last deleted point, the (n_live+1)-th best of N, so the volume left is
  X_h ~ Beta(n_live + 1, N - n_live), sampled exactly per Monte Carlo draw. The discards' own
  evidence uses the expected volumes.
- NSS phase: a standard run inside the constrained prior L > L* (its live points are iid
  uniform there). blackjax's weights for it are relative to that volume, and are scaled by X_h.
In both phases each sample's posterior weight is the mean of its Monte Carlo weights (its
likelihood times its expected volume element). Termination uses the NSS-phase evidence alone,
which is stricter than the total (the total also includes the discard phase).

Only the best `keep_discards` discarded points keep their positions; the rest (the "dropped"
discards, ~989,000 at the defaults) enter logZ but have no stored position. Their posterior
weight (each ~ L / N, so the lowest-likelihood discards) is not always negligible: when the
posterior is broad (e.g. a lower-peak second redshift solution with a large prior volume) they
can hold a large share. With resample_dropped = M > 0 (run_fits.py --resample-dropped, default
10000) they are represented by M draws from them with probability proportional to weight
(systematic resampling with its own random stream, positions regenerated from the prior start's
keys), each carrying 1/M of their weight, so the stored posterior is complete; the live set,
every NSS iteration and logZ are the same as with M = 0. The result records the dropped share
(prior_start.log10_weight_fraction_dropped_discards) and the share missing from the stored
posterior (weight_fraction_unrepresented: 0 when resampled, the dropped share with M = 0, then
warned about in the log above 1%).

Every run also returns its sampling diagnostics (sampling_diagnostics: the insertion-rank test
and a summary of the slice chains), made from what the async update counted per chain.
"""
import os
import time

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from minerva_nss.fit import fit_engine
from minerva_nss.fit.async_update import nss_algorithm
from minerva_nss.fit.fit_engine import (ENGINES, COMPILES, cube_logprior, log_weights_fixed, finalise_np,
                        logsumexp_np)
from minerva_nss.fit.likelihood import phot_args

#: default of --resample-dropped: posterior points drawn from the dropped discards by weight
RESAMPLE_DROPPED = 10000
#: folded into the prior start's key data to seed the resampling's own numpy stream (no jax key
#: is split or folded for it, so the live set, the NSS run and logZ do not depend on it)
_RESAMPLE_STREAM = 0x5D0B


def log1mexp(x):
    """log(1 - exp(x)) for x < 0."""
    return np.where(x > -0.693, np.log(-np.expm1(x)), np.log1p(-np.exp(x)))


# ------------------------------------------------------------------ prior start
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
        logw = all_l[a:b] + prev + log1mexp(-1.0 / n_i)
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


# ------------------------------------------------------------------ the run
def _first_live_set(sampler, n_live, k0, n_prior_start, prior_batch, keep_discards,
                    resample_dropped):
    """The starting live set, from key k0: the best n_live of n_prior_start prior draws
    (prior_start, when n_prior_start > n_live), or n_live prior draws. -> (live set, the prior
    start's results or None, seconds of the start counted as compile time)."""
    d, d_u, other = sampler.d, sampler.d_u, sampler.other
    t_c = time.time()
    if n_prior_start is None or n_prior_start <= n_live:
        live0 = jax.random.uniform(k0, (n_live, d_u), dtype=jnp.float64)
        if other:
            live0 = jnp.asarray(sampler.to_x(np.asarray(live0)))
        return live0, None, time.time() - t_c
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
    return jnp.asarray(ps["live_u"]), ps, compile_prior_s


def _iterate(step, state, key, termination, max_seconds, max_iterations, log_every):
    """NSS iterations from `state` until log Z_live - log Z < termination (status "ok"), the
    criterion is NaN ("nonfinite"), max_iterations ("capped") or max_seconds ("timed_out").
    Each iteration splits `key`. -> (state, dead points, per-chain records of the async update
    (async_update.chain_summary, one per iteration; empty for blackjax's own update),
    iterations, status, seconds, key)."""
    dead, chains, it, t0 = [], [], 0, time.time()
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
        # keep the dead particles and the async update's few numbers per chain; blackjax's own
        # update_info holds every slice step's brackets for every chain (~2 MB per iteration
        # at 52 steps), which nothing uses and which can push a many-fit job past its memory
        # limit
        if isinstance(info.update_info, dict) and "rank" in info.update_info:
            chains.append(info.update_info)
        dead.append(info._replace(update_info=None))
        it += 1
        if it % log_every == 0:
            print(f"  it {it:6d}  logZ {float(state.integrator.logZ):9.2f}  "
                  f"max logL {float(state.particles.loglikelihood.max()):9.2f}  "
                  f"{time.time() - t0:7.1f} s", flush=True)
        if time.time() - t0 > max_seconds:
            status = "timed_out"
            print(f"  it {it:6d}  --max-seconds {max_seconds:g} reached: stopping, status "
                  "timed_out", flush=True)
            break
    jax.block_until_ready(state)
    return state, dead, chains, it, status, time.time() - t0, key


def _merge_prior_start(ps, logw, u_out, logl_out, kb, n_live, resample_dropped):
    """Join the prior start (ps, from prior_start) to the NSS phase's samples (u_out, logl_out)
    and Monte Carlo log weights (logw, one column per draw). The NSS phase is scaled by the
    handover volume, drawn per column from key kb; the kept discards go first and the dropped
    discards' stand-ins last. -> (logw, u_out, logl_out, log Z draws, the summary's
    "prior_start" record)."""
    # The handover contour is the last deleted point, the (n_live+1)-th best of N, i.e. the
    # (n_live+1)-th smallest of N uniform volumes: X_h ~ Beta(n_live + 1, N - n_live).
    # E[log X_h] = -sum_{k=n_live+1}^{N} 1/k, matching the discard-phase sum.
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
    record = {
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
        "eval_s": ps["eval_s"]}
    if frac_unrep > 0.01:
        print(f"  WARNING: {100 * frac_unrep:.1f}% of the posterior weight is in "
              f"{ps['n_dropped']} dropped prior-start discards that are NOT in the stored "
              "posterior (--resample-dropped 0); percentiles and z weights are biased "
              "towards the higher-likelihood solution", flush=True)
    elif n_res:
        print(f"  prior start: the {ps['n_dropped']} dropped discards ("
              f"{100 * frac_drop:.2g}% of the posterior weight) are represented by {n_res} "
              f"points ({ps['res_how']}, {ps['resample_s']:.2f} s)", flush=True)
    return logw, u_out, logl_out, logz_draws, record


def _posterior_weights(logw):
    """Each sample's normalised posterior weight: the MEAN of its Monte Carlo weights
    (log-mean-exp), i.e. its likelihood times its expected volume element, as the discard
    phase's weights are. The mean of the log weights would sit ln 2 - psi(2) = 0.27 nats lower
    for the NSS-phase points (blackjax's trapezoid volume element) and overweight the
    prior-start discards ~1.3x. All -inf gives NaN weights."""
    lw = logsumexp_np(logw, axis=1) - np.log(logw.shape[1])
    with np.errstate(invalid="ignore"):
        lw -= lw.max()
        w = np.exp(lw)
        w /= w.sum()
    return w


# ------------------------------------------------------------------ diagnostics of the run
#: seeds the numpy stream that spreads each insertion rank over its unit interval (no jax key)
_DIAG_STREAM = 0xD1A6
#: the run is also judged in this many parts of equal numbers of iterations
DIAG_PARTS = 4


def _sig(x, digits=4):
    """x rounded to `digits` significant digits (None if not finite), to keep the JSON short."""
    x = float(x)
    return float(f"{x:.{digits}g}") if np.isfinite(x) else None


def _ks_uniform(u):
    """Kolmogorov-Smirnov distance of u from the uniform distribution on [0, 1) and its p-value
    (the asymptotic distribution with Stephens' small-sample correction)."""
    from scipy.special import kolmogorov
    u = np.sort(u)
    n = u.size
    i = np.arange(1, n + 1)
    dist = max(np.max(i / n - u), np.max(u - (i - 1) / n))
    sn = np.sqrt(n)
    return float(dist), float(kolmogorov((sn + 0.12 + 0.11 / sn) * dist))


def _insertion_part(rank, nsurv, jitter):
    """The insertion-rank test of some iterations: each new point's rank among the n survivors,
    spread over its interval ((rank + U) / (n + 1), U uniform), should be uniform on [0, 1)."""
    u = (rank + jitter) / (np.maximum(nsurv, 0)[:, None] + 1.0)
    dist, p = _ks_uniform(u.ravel())
    return {"n_ranks": int(u.size), "ks_distance": _sig(dist), "p_value": _sig(p),
            "mean_rank": _sig(u.mean())}


def _quantiles(x):
    q = np.percentile(x, (5, 50, 95))
    return {"mean": _sig(x.mean()), "p5": _sig(q[0]), "p50": _sig(q[1]), "p95": _sig(q[2])}


def _slice_part(c, k):
    """The slice chains of some iterations: per new point, its k slice steps' expansions and
    shrinks (per step), accepted steps, likelihood evaluations, and the memory of its start."""
    acc = c["accepted"]
    r, s = c["rank"].astype(float), c["start_rank"].astype(float)
    r -= r.mean(axis=1, keepdims=True)
    s -= s.mean(axis=1, keepdims=True)
    den = np.sqrt((r ** 2).sum(axis=1) * (s ** 2).sum(axis=1))
    ok = den > 0
    memory = float(np.mean((r * s).sum(axis=1)[ok] / den[ok])) if ok.any() else np.nan
    return {"expansions_per_step": _quantiles(c["expansions"].ravel() / k),
            "shrinks_per_step": _quantiles(c["shrinks"].ravel() / k),
            "accepted_share": _sig(acc.mean() / k),
            "share_chains_under_half_accepted": _sig(np.mean(acc < k / 2)),
            "share_chains_not_moved": _sig(np.mean(acc == 0)),
            "evaluations_per_new_point": _sig(c["evaluations"].mean()),
            "memory": _sig(memory)}


def sampling_diagnostics(chains, num_inner_steps, seed, parts=DIAG_PARTS):
    """The fit's sampling diagnostics from the async update's per-chain records (one dict of
    async_update.chain_summary per iteration; none for blackjax's own update).

    "insertion": the insertion-rank test (Fowlie, Handley & Su 2020). Each new live point's rank
    by log L among the survivors of its iteration is uniform when the new points are fair draws
    from the constrained prior. Kolmogorov-Smirnov distance and p-value, and the mean rank
    (0.5; lower: new points come out too low in L, higher: too high). A chain that does not
    move keeps its start point's rank, which is uniform too: "memory" below shows that.
    "slice": per new point (one chain of num_inner_steps slice steps) the stepping-out
    expansions and shrinks per step (mean and 5/50/95th percentiles over chains), the share of
    steps accepted (a step is refused only after blackjax's shrink cap), the shares of chains
    with fewer than half accepted and with none, the likelihood evaluations per new point, and
    "memory": the correlation, within an iteration, between a new point's rank and its start
    point's rank, averaged over iterations (0: the chains forgot where they started; 1: they did
    not move). Both for the whole run ("run") and for `parts` parts of equal numbers of
    iterations ("parts": one list per quantity, part by part, the slice quantities by their
    means; "iterations" gives each part's first and last iteration, counted from 1).
    The ranks are spread over their intervals with a numpy stream of the fit's seed
    (_DIAG_STREAM), so the diagnostics are reproducible and use none of the run's random
    numbers."""
    out = {"what": "insertion-rank test and slice-chain summary (sampler.sampling_diagnostics)",
           "num_inner_steps": int(num_inner_steps), "iterations_recorded": len(chains)}
    if not chains:
        out.update(insertion=None, slice=None,
                   note="not recorded: no iterations, or an update strategy (blackjax's own) "
                        "that reports no per-chain counts")
        return out
    c = {k: np.stack([np.asarray(x[k]) for x in chains]) for k in chains[0]}
    n_it = c["rank"].shape[0]
    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, _DIAG_STREAM])
    jitter = rng.uniform(size=c["rank"].shape)
    k = int(num_inner_steps)

    def both(idx):
        sub = {name: v[idx] for name, v in c.items()}
        return (_insertion_part(sub["rank"], sub["nsurv"], jitter[idx]), _slice_part(sub, k))

    ins, sl = both(np.arange(n_it))
    split = np.array_split(np.arange(n_it), min(parts, n_it))
    per = [both(idx) for idx in split]
    spans = [[int(idx[0]) + 1, int(idx[-1]) + 1] for idx in split]
    # the parts as one list per quantity (part by part), the slice quantities by their means
    mean = lambda v: v["mean"] if isinstance(v, dict) else v
    out["insertion"] = {"run": ins, "parts": {"iterations": spans, **{
        name: [i[name] for i, _ in per] for name in ins}}}
    out["slice"] = {"run": sl, "parts": {"iterations": spans, **{
        name: [mean(s[name]) for _, s in per] for name in sl}}}
    return out


def _nss_run(sampler, n_live, seed, num_inner_steps, termination=-3.0, max_seconds=np.inf,
             log_every=50, n_prior_start=None, prior_batch=20000, keep_discards=10000,
             max_iterations=None, resample_dropped=RESAMPLE_DROPPED):
    """The NSS run of run_nss_core / run_nss_jax, driving `sampler` (prior_evaluator, to_x,
    init, compile_step: fit_engine.EngineSampler or _PlainSampler).

    The returned samples (u, logl, w) are, in this order: the kept discards, the NSS phase's
    dead points, then (resample_dropped > 0, prior start) the points standing in for the
    dropped discards (prior_start). Nothing downstream relies on the order. "diagnostics":
    sampling_diagnostics of the run, made from numbers the update counted (no random number
    of the run is used)."""
    key = jax.random.PRNGKey(seed)
    key, k0 = jax.random.split(key)
    live0, ps, start_compile_s = _first_live_set(sampler, n_live, k0, n_prior_start, prior_batch,
                                                 keep_discards, resample_dropped)
    t_c = time.time()
    state = sampler.init(live0)
    step = sampler.compile_step(key, state)
    compile_s = time.time() - t_c + start_compile_s
    # hand back the compile's ~0.8 GB, freed but kept by glibc (memory only)
    fit_engine.release_free_memory()

    state, dead, chains, it, status, wall, key = _iterate(step, state, key, termination,
                                                          max_seconds, max_iterations, log_every)
    t_d = time.time()
    diagnostics = sampling_diagnostics(chains, num_inner_steps, seed)
    del chains
    diagnostics["seconds"] = _sig(time.time() - t_d)
    timed_out = status == "timed_out"
    # the arrays after the loop (log_weights, mass draws, theta) get their own mmaps, which go
    # back to the system when freed, instead of growing the heap (memory only)
    fit_engine.mmap_large_allocations()

    # finalise and log_weights as blackjax's, with fixed shapes (fit_engine: no compile per
    # number of dead points)
    u_out, logl_out, logl_birth = finalise_np(state, dead)
    key, kw = jax.random.split(key)
    logw = log_weights_fixed(kw, logl_out, logl_birth, shape=100)
    extra = {}
    if ps is None:
        logz_draws = logsumexp_np(logw, axis=0)
    else:
        key, kb = jax.random.split(key)
        logw, u_out, logl_out, logz_draws, extra["prior_start"] = _merge_prior_start(
            ps, logw, u_out, logl_out, kb, n_live, resample_dropped)
        wall += ps["eval_s"]
    w = _posterior_weights(logw)
    if not (np.all(np.isfinite(logz_draws)) and np.all(np.isfinite(w))):
        status = "nonfinite"
    return dict(u=u_out, logl=logl_out, w=w, logz_draws=logz_draws,
                iterations=it, wall_s=wall, compile_s=compile_s, timed_out=timed_out,
                status=status, diagnostics=diagnostics, **extra)


# ------------------------------------------------------------------ entry points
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
    from minerva_nss.fit.mass_integrated_likelihood import model_dust_cap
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
    res = _nss_run(sampler, n_live, seed, num_inner_steps, termination, max_seconds, log_every,
                   n_prior_start, prior_batch, keep_discards, max_iterations, resample_dropped)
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
        "key": {**eng.key._asdict(), "bands": len(eng.key.bands)},
        "prior_fingerprint": eng.fingerprint,
        "build_s": eng.build_s if how != "reused" else 0.0,
        "compile_once_s": eng.compile_s,
        "compile_s_this_fit": eng.compile_s - eng_compile0 + (eng.build_s if how != "reused" else 0.0),
        "prior_draw_cache": sampler.cache_info.get("cache", "off"),
        "prior_draw_cache_mb": eng.cache_mb(),
        "fits_on_engine": eng.n_fits,
        "engines_built_in_process": engines.n_built,
        # XLA compiles: of this call (sampling, mass draws, theta), then (run_fits.fit_one) of
        # the whole fit from the model's build to the json, and of the process so far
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
    return _nss_run(sampler, n_live, seed, num_inner_steps, termination, max_seconds, log_every,
                    n_prior_start, prior_batch, keep_discards, max_iterations, resample_dropped)
