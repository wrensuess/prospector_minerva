"""Measurement tools for the async update (async_update.py), used by the lockstep studies and
their test; not used by fits.

lockstep_strategy  a copy of blackjax's own update and slice kernel (stepping out, shrinking),
                   the same arithmetic and random numbers, which also records per chain and
                   slice step how many evaluations each loop took, and optionally the share of
                   the bracket inside the slice. It gives blackjax's results bit for bit
                   (studies/test_lockstep_tools.py).
lockstep_cost, used_evals, async_cost
                   evaluations computed by blackjax's update, needed by the chains, and computed
                   by the async update, from the per-chain counts.
uniform_insertion  randomised insertion ranks, exactly uniform under fair draws.
"""
import os
import sys
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import random

from blackjax.ns.base import init_state_strategy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from minerva_nss.fit.async_update import (_check_caps, _emit, _ins_info, _setup,   # noqa: E402
                          _start_states)

def uniform_insertion(rank, nsurv, seed=0):
    """Randomised insertion ranks, exactly uniform on [0, 1) under fair draws (numpy)."""
    rank = np.asarray(rank, float)
    n = np.broadcast_to(np.asarray(nsurv, float).reshape(np.shape(nsurv) + (1,) *
                        (rank.ndim - np.ndim(nsurv))), rank.shape)
    return (rank + np.random.default_rng(seed).uniform(size=rank.shape)) / (n + 1.0)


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
