"""Task S5 prototype: blackjax's nested slice sampling without the lockstep waste.

blackjax 1.7.1 (ns/from_mcmc.update_with_mcmc_take_last) grows the num_delete new points
with ``jax.vmap`` over chains of ``num_inner_steps`` slice steps. Inside every slice step
there are three ``while_loop``s (stepping out to the left, to the right, shrinking), and a
vmapped while loop runs its body, i.e. a likelihood evaluation, for EVERY chain until the
SLOWEST chain is done. So per slice step the batch computes

    num_delete x (2 + max_i left_i + max_i right_i + max_i shrink_i)

likelihood evaluations, while chain i needs only 2 + left_i + right_i + shrink_i.

This module holds two update strategies with blackjax's interface (``update_strategy=`` of
``blackjax.nss``):

``lockstep_strategy``  a copy of blackjax's update and slice kernel (stepping out, shrink),
                       the same arithmetic and the same random numbers, which also records
                       per chain and slice step how many evaluations each loop took, and
                       optionally the share of the bracket inside the slice (for costing
                       other schemes). It is the measurement tool, and is checked to give
                       blackjax's results bit for bit (test_lockstep.py).

``async_strategy``     the prototype. Each chain runs the SAME slice-sampling algorithm with
                       the SAME random numbers (keys split exactly as blackjax does), but as
                       a small state machine: every pass of one while loop does exactly one
                       likelihood evaluation per chain, and each chain then moves on by
                       itself (next stepping-out point, next shrink point, next slice step).
                       Chains no longer wait for each other at the end of every loop of
                       every slice step; they only wait once, at the end of all
                       num_inner_steps steps. ``levels`` (e.g. (100, 50, 25)) also packs the
                       chains still running into a narrower batch once few are left, so the
                       last stragglers do not keep the full batch busy.

Because each chain's computation is unchanged (same keys, same comparisons, same order of
operations; only WHEN it is computed changes), the async strategy is not a new sampler: it
produces the same new points as blackjax, so its validity is blackjax's. The only possible
difference is floating-point rounding if XLA compiles the likelihood differently inside a
different program or batch width, which the tests measure.

Records (``recorder``): for each NS iteration, per chain and slice step, the evaluations of
the left and right stepping out (counting the initial bracket ends as blackjax computes
them) and of the shrinking; for the async strategy also the number of passes of each loop
level (evaluations computed = passes x batch width). ``insertion`` ranks of the new points
among the survivors (uniform if the new points are fair draws, Fowlie, Handley & Su 2020).

Only flat (array) positions are supported, as in every NSS fit of this project.
"""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import random

from blackjax.ns.base import init_state_strategy

LEFT, RIGHT, SHRINK, DONE = 0, 1, 2, 3


# ---------------------------------------------------------------------------- shared pieces
def _direction(prop_key, cf):
    """blackjax.ns.nss.sample_direction_from_covariance_factor for a flat position."""
    return _direction_from_z(random.normal(prop_key, shape=(cf.shape[-1],), dtype=cf.dtype), cf)


def _direction_from_z(z, cf):
    return 2.0 * (cf @ z) / jnp.linalg.norm(z)


def _setup(step_key, cf, width, max_expansions):
    """Everything blackjax draws at the start of one slice step, from that step's key, in
    blackjax's order: kernel (prop_key, slice_key), _univariate_slice (level, interval,
    shrink keys), stepping_out (u, jk keys). None of it depends on the chain's state except
    the slice level, logdensity + logu, which the caller adds (in blackjax's order)."""
    prop_key, slice_key = random.split(step_key)
    direction = _direction(prop_key, cf)
    level_key, interval_key, shrink_key = random.split(slice_key, 3)
    logu = jnp.log(random.uniform(level_key))
    u_key, jk_key = random.split(interval_key)
    left = -width * random.uniform(u_key)
    right = left + width
    j = jnp.floor(max_expansions * random.uniform(jk_key)).astype(int)
    k = (max_expansions - 1) - j
    return direction, logu, left, right, j, k, shrink_key


def _check_caps(max_expansions, max_shrinkage):
    # blackjax tests the shrink budget before its first evaluation; the state machines here
    # evaluate first, so a budget below 1 would differ from blackjax (review, 2026-12-07)
    if int(max_shrinkage) < 1 or int(max_expansions) < 1:
        raise ValueError(f"max_shrinkage and max_expansions must be >= 1, not "
                         f"{max_shrinkage} and {max_expansions}")


def _insertion(particles, loglikelihood_0, new_loglikelihood):
    """Rank of each new point's log L among the survivors (L > L0): the number of survivors
    below it (0..nsurv) and nsurv. Under fair draws the rank is uniform on 0..nsurv, so
    (rank + U) / (nsurv + 1), U uniform on [0, 1), is exactly uniform on [0, 1)."""
    surv = particles.loglikelihood > loglikelihood_0
    nsurv = surv.sum()
    below = (particles.loglikelihood[None, :] < new_loglikelihood[:, None]) & surv[None, :]
    return below.sum(axis=1), nsurv


def _ins_info(particles, loglikelihood_0, new_loglikelihood):
    rank, nsurv = _insertion(particles, loglikelihood_0, new_loglikelihood)
    return dict(insertion=rank / jnp.maximum(nsurv, 1), insertion_rank=rank,
                insertion_nsurv=nsurv)


def uniform_insertion(rank, nsurv, seed=0):
    """Randomised insertion ranks, exactly uniform on [0, 1) under fair draws (numpy)."""
    rank = np.asarray(rank, float)
    n = np.broadcast_to(np.asarray(nsurv, float).reshape(np.shape(nsurv) + (1,) *
                        (rank.ndim - np.ndim(nsurv))), rank.shape)
    return (rank + np.random.default_rng(seed).uniform(size=rank.shape)) / (n + 1.0)


def _start_states(rng_key, state, loglikelihood_0, num_delete):
    """blackjax's choice of start points (random survivors, with replacement)."""
    choice_key, sample_key = random.split(rng_key)
    particles = state.particles
    weights = (particles.loglikelihood > loglikelihood_0).astype(jnp.float32)
    weights = jnp.where(weights.sum() > 0.0, weights, jnp.ones_like(weights))
    start_idx = random.choice(choice_key, len(weights), shape=(num_delete,),
                              p=weights / weights.sum(), replace=True)
    return jax.tree.map(lambda x: x[start_idx], particles), sample_key


def _emit(recorder, info):
    if recorder is not None:
        jax.debug.callback(recorder, info, ordered=True)


# ------------------------------------------------------------- the measured lockstep copy
def lockstep_strategy(logprior_fn, loglikelihood_fn, width=1.0, max_expansions=10,
                      max_shrinkage=100, recorder=None, slice_grid=0):
    """blackjax's update_with_mcmc_take_last + slice kernel with stepping out, copied, with
    per-chain counters. slice_grid > 0: for the FIRST slice step of every chain, also
    evaluate the slice on a grid of that many points across the stepped-out bracket and
    record the share inside (costs slice_grid extra evaluations per chain and iteration;
    does not change the sampling: it uses no random numbers)."""
    _check_caps(max_expansions, max_shrinkage)
    init_state_fn = partial(init_state_strategy, logprior_fn=logprior_fn,
                            loglikelihood_fn=loglikelihood_fn)

    def factory(constrained_mcmc_step_fn, num_mcmc_steps, num_delete):
        del constrained_mcmc_step_fn          # replaced by the copy below

        def update_function(rng_key, state, loglikelihood_0, covariance_factor):
            start_state, sample_key = _start_states(rng_key, state, loglikelihood_0,
                                                    num_delete)
            cf = covariance_factor

            def slice_step(state_i, step_key, first):
                direction, logu, left, right, j, k, shrink_key = _setup(
                    step_key, cf, width, max_expansions)
                level = state_i.logdensity + logu

                def cand(t):
                    return init_state_fn(state_i.position + t * direction,
                                         loglikelihood_birth=loglikelihood_0)

                def in_slice(t):
                    c = cand(t)
                    return (c.logdensity >= level) & (c.loglikelihood > loglikelihood_0)

                # stepping_out (blackjax.mcmc.slice), unchanged
                def cond(carry):
                    _, n, inside = carry
                    return inside & (n > 0)

                def expand(step):
                    def body(carry):
                        t, n, _ = carry
                        return t + step, n - 1, in_slice(t + step)
                    return body

                left, jl, _ = jax.lax.while_loop(cond, expand(-width), (left, j, in_slice(left)))
                right, kr, _ = jax.lax.while_loop(cond, expand(width), (right, k, in_slice(right)))

                # _shrink, unchanged
                def scond(carry):
                    _, _, _, _, n, _, found = carry
                    return jnp.logical_not(found) & (n < max_shrinkage)

                def sbody(carry):
                    _, lo, hi, key, n, st, _ = carry
                    key, subkey = random.split(key)
                    t = lo + random.uniform(subkey) * (hi - lo)
                    c = cand(t)
                    found = (c.logdensity >= level) & (c.loglikelihood > loglikelihood_0)
                    lo = jnp.where(t < 0.0, t, lo)
                    hi = jnp.where(t >= 0.0, t, hi)
                    st = jax.tree.map(lambda a, b: jnp.where(found, a, b), c, st)
                    return t, lo, hi, key, n + 1, st, found

                _, _, _, _, nshr, new_state, found = jax.lax.while_loop(
                    scond, sbody, (0.0, left, right, shrink_key, jnp.asarray(0), state_i,
                                   jnp.asarray(False)))
                # evaluations: 1 initial end + expansions on each side (blackjax computes
                # the initial ends even when j or k is 0), then the shrinks
                rec = (1 + (j - jl), 1 + (k - kr), nshr, found)
                if slice_grid:
                    tg = left + (right - left) * (jnp.arange(slice_grid) + 0.5) / slice_grid
                    # `first` is the same for every chain (not batched), so this is a real
                    # branch: the grid is evaluated for the first slice step only
                    # (float32 in both branches: the galaxy likelihood is float32, the
                    # toys float64, and cond needs one type)
                    frac = jax.lax.cond(
                        first,
                        lambda: jnp.mean(jax.vmap(in_slice)(tg).astype(jnp.float32)),
                        lambda: jnp.float32(jnp.nan))
                    rec = rec + (frac, right - left)
                return new_state, rec

            def mcmc_kernel(key, s0):
                keys = random.split(key, num_mcmc_steps)
                first = jnp.arange(num_mcmc_steps) == 0

                def body(s, kf):
                    return slice_step(s, kf[0], kf[1])

                return jax.lax.scan(body, s0, (keys, first))

            new_particles, rec = jax.vmap(mcmc_kernel)(random.split(sample_key, num_delete),
                                                       start_state)
            new_particles = new_particles._replace(loglikelihood_birth=jnp.full_like(
                new_particles.loglikelihood_birth, loglikelihood_0))
            info = dict(n_left=rec[0], n_right=rec[1], n_shrink=rec[2], accepted=rec[3],
                        **_ins_info(state.particles, loglikelihood_0,
                                    new_particles.loglikelihood))
            if slice_grid:
                info.update(slice_frac=rec[4][:, 0], bracket_width=rec[5][:, 0])
            _emit(recorder, info)
            return new_particles, None

        return update_function

    return factory


# ------------------------------------------------------------------- the async prototype
def async_strategy(logprior_fn, loglikelihood_fn, width=1.0, max_expansions=10,
                   max_shrinkage=100, levels=None, recorder=None):
    """The same slice sampling as blackjax, chain by chain, run as a state machine with one
    likelihood evaluation per chain per loop pass. levels: batch widths, the first equal to
    num_delete, then narrower ones (e.g. (100, 50, 25)); the loop at width levels[i] stops
    when at most levels[i+1] chains are still running, and those are packed into the
    narrower batch. None = (num_delete,), no packing."""
    _check_caps(max_expansions, max_shrinkage)
    init_state_fn = partial(init_state_strategy, logprior_fn=logprior_fn,
                            loglikelihood_fn=loglikelihood_fn)

    def factory(constrained_mcmc_step_fn, num_mcmc_steps, num_delete):
        del constrained_mcmc_step_fn
        lv = (num_delete,) if levels is None else tuple(int(x) for x in levels)
        if lv[0] != num_delete or any(b >= a for a, b in zip(lv, lv[1:])) or lv[-1] < 1:
            raise ValueError(f"levels must start at num_delete={num_delete} and decrease: {lv}")
        K = num_mcmc_steps

        def update_function(rng_key, state, loglikelihood_0, covariance_factor):
            start_state, sample_key = _start_states(rng_key, state, loglikelihood_0,
                                                    num_delete)
            cf = covariance_factor
            L0 = loglikelihood_0
            step_keys = jax.vmap(lambda k: random.split(k, K))(
                random.split(sample_key, num_delete))                     # (n, K, 2)

            setup = jax.vmap(lambda key: _setup(key, cf, width, max_expansions))

            def begin(step, pk, ld):
                """per lane: setup of slice step `step` (< K) from the lane's keys, level
                from logdensity ld. Drawn here, inside the loop, on every pass: drawing all
                (n, K) setups once per iteration would be cheaper but rounds the direction
                differently (~1e-16, XLA fuses it differently), losing bit-for-bit equality
                with blackjax"""
                d, logu, lo, hi, j, k, skey = setup(pk[jnp.arange(pk.shape[0]), step])
                phase = jnp.where(j > 0, LEFT, RIGHT)     # j == 0: blackjax's left end is
                return d, ld + logu, lo, hi, j, k, skey, phase  # evaluated but never used: skip

            d, lev, lo, hi, j, k, skey, phase = begin(
                jnp.zeros(num_delete, int), step_keys, start_state.logdensity)
            zeros = jnp.zeros((num_delete, K), int)
            carry = dict(p=start_state, step=jnp.zeros(num_delete, int), phase=phase,
                         d=d, lev=lev, lo=lo, hi=hi, j=j, k=k, skey=skey,
                         nshr=jnp.zeros(num_delete, int), keys=step_keys,
                         n_left=zeros, n_right=zeros, n_shrink=zeros,
                         accepted=jnp.zeros((num_delete, K), bool))

            def one_pass(c):
                """one likelihood evaluation per lane, then each lane's own transition"""
                ph = c["phase"]
                is_s = ph == SHRINK
                nk = jax.vmap(random.split)(c["skey"])                       # (m, 2, 2)
                skey = jnp.where(is_s[:, None], nk[:, 0], c["skey"])
                ushr = jax.vmap(random.uniform)(nk[:, 1])
                t_s = c["lo"] + ushr * (c["hi"] - c["lo"])
                t = jnp.where(ph == LEFT, c["lo"], jnp.where(ph == RIGHT, c["hi"], t_s))
                x = c["p"].position + t[:, None] * c["d"]
                cand = jax.vmap(lambda xi: init_state_fn(xi, loglikelihood_birth=L0))(x)
                inside = (cand.logdensity >= c["lev"]) & (cand.loglikelihood > L0)
                st = c["step"]
                rows = jnp.arange(st.shape[0])
                active = ph != DONE
                # LEFT: blackjax's left while loop (cond: inside and n > 0)
                isl = ph == LEFT
                go_l = isl & inside & (c["j"] > 0)
                lo = jnp.where(go_l, c["lo"] - width, c["lo"])
                j = jnp.where(go_l, c["j"] - 1, c["j"])
                left_done = isl & ~go_l
                # RIGHT
                isr = ph == RIGHT
                go_r = isr & inside & (c["k"] > 0)
                hi = jnp.where(go_r, c["hi"] + width, c["hi"])
                k = jnp.where(go_r, c["k"] - 1, c["k"])
                right_done = isr & ~go_r
                # SHRINK: blackjax's _shrink body
                found = is_s & inside
                lo = jnp.where(is_s & (t_s < 0.0), t_s, lo)
                hi = jnp.where(is_s & (t_s >= 0.0), t_s, hi)
                nshr = jnp.where(is_s, c["nshr"] + 1, c["nshr"])
                p = jax.tree.map(lambda a, b: jnp.where(
                    found.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), cand, c["p"])
                step_done = is_s & (found | (nshr >= max_shrinkage))
                # counters (in blackjax's terms: the initial end of each side counts 1)
                n_left = c["n_left"].at[rows, jnp.minimum(st, K - 1)].add(isl.astype(int))
                n_right = c["n_right"].at[rows, jnp.minimum(st, K - 1)].add(isr.astype(int))
                n_shrink = c["n_shrink"].at[rows, jnp.minimum(st, K - 1)].add(is_s.astype(int))
                accepted = c["accepted"].at[rows, jnp.minimum(st, K - 1)].set(
                    jnp.where(step_done, found, c["accepted"][rows, jnp.minimum(st, K - 1)]))
                # phase transitions; k == 0 after the left side: skip the right end
                ph2 = jnp.where(left_done, jnp.where(k > 0, RIGHT, SHRINK), ph)
                ph2 = jnp.where(right_done, SHRINK, ph2)
                # a finished slice step: next step's setup from the new state
                st2 = jnp.where(step_done, st + 1, st)
                finished = step_done & (st2 >= K)
                nd, nlev, nlo, nhi, nj, nk2, nskey, nph = begin(
                    jnp.minimum(st2, K - 1), c["keys"], p.logdensity)
                new = step_done & ~finished
                sel = lambda a, b: jnp.where(new.reshape((-1,) + (1,) * (a.ndim - 1)), a, b)
                ph2 = jnp.where(new, nph, jnp.where(finished, DONE, ph2))
                ph2 = jnp.where(active, ph2, DONE)
                return dict(p=p, step=st2, phase=ph2, d=sel(nd, c["d"]),
                            lev=sel(nlev, c["lev"]), lo=sel(nlo, lo), hi=sel(nhi, hi),
                            j=sel(nj, j), k=sel(nk2, k), skey=sel(nskey, skey),
                            nshr=jnp.where(new, 0, nshr), keys=c["keys"], n_left=n_left,
                            n_right=n_right, n_shrink=n_shrink, accepted=accepted)

            passes = []
            for li, width_l in enumerate(lv):
                stop_at = lv[li + 1] if li + 1 < len(lv) else 0
                if li == 0:
                    sub, idx = carry, None
                else:
                    # pack the running lanes (at most width_l of them) into a narrower batch
                    idx = jnp.argsort(carry["phase"] == DONE, stable=True)[:width_l]
                    sub = jax.tree.map(lambda a: a[idx], carry)

                def cond(sc, stop_at=stop_at):
                    return jnp.sum(sc[0]["phase"] != DONE) > stop_at

                def body(sc):
                    return one_pass(sc[0]), sc[1] + 1

                sub, npass = jax.lax.while_loop(cond, body, (sub, jnp.asarray(0)))
                passes.append(npass)
                if idx is None:
                    carry = sub
                else:
                    carry = jax.tree.map(lambda a, b: a.at[idx].set(b), carry, sub)

            new_particles = carry["p"]._replace(loglikelihood_birth=jnp.full_like(
                carry["p"].loglikelihood_birth, L0))
            info = dict(n_left=carry["n_left"], n_right=carry["n_right"],
                        n_shrink=carry["n_shrink"], accepted=carry["accepted"],
                        passes=jnp.stack(passes), widths=jnp.asarray(lv),
                        **_ins_info(state.particles, L0, new_particles.loglikelihood))
            _emit(recorder, info)
            return new_particles, None

        return update_function

    return factory


# ------------------------------------------------------------------ cost bookkeeping
def lockstep_cost(n_left, n_right, n_shrink):
    """Evaluations blackjax COMPUTES in one NS iteration from per-chain counts (chains, K):
    every chain runs each loop as long as the slowest; the initial bracket ends always."""
    n = n_left.shape[0]
    return int(n * np.sum(n_left.max(axis=0) + n_right.max(axis=0) + n_shrink.max(axis=0)))


def used_evals(n_left, n_right, n_shrink):
    """Evaluations the chains actually need (the sum of their own counts)."""
    return int(n_left.sum() + n_right.sum() + n_shrink.sum())


def async_cost(n_left, n_right, n_shrink, levels):
    """Evaluations the async strategy computes for one NS iteration, from per-chain counts
    of the async strategy itself (which skips unused bracket ends): per level, passes x
    width. The simulation matches the strategy's own pass counts (checked in the tests)."""
    per_chain = (n_left + n_right + n_shrink).sum(axis=1)       # each chain's evaluations
    lv = list(levels)
    srt = np.sort(per_chain)[::-1]                              # when chains finish
    cost, done_passes = 0, 0
    for li, w in enumerate(lv):
        stop_at = lv[li + 1] if li + 1 < len(lv) else 0
        # the loop at width w runs until at most stop_at chains remain: that is, until the
        # (stop_at+1)-th longest chain has finished
        end = srt[stop_at] if stop_at < len(srt) else 0
        p = max(int(end) - done_passes, 0)
        cost += p * w
        done_passes += p
    return cost
