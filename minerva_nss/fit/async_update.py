"""The update step of every fit's nested slice sampler: how the new live points are grown.

blackjax.nss grows the num_delete new points with ``jax.vmap`` over chains of num_inner_steps
slice steps. Each slice step has three while loops (stepping out to the left, to the right,
shrinking), and a vmapped while loop runs its body, a likelihood evaluation, for every chain
until the slowest chain is done. So each slice step computes

    num_delete x (2 + max_i left_i + max_i right_i + max_i shrink_i)

likelihood evaluations, where chain i needs only 2 + left_i + right_i + shrink_i.

``async_strategy`` runs the same slice sampling with the same random numbers (keys split
exactly as blackjax splits them), but as a small state machine: each pass of one while loop does
one likelihood evaluation per chain, and each chain then moves on by itself (next stepping-out
point, next shrink point, next slice step). Chains wait for each other only once, at the end of
all num_inner_steps steps. Once few chains are left, the ones still running are packed into a
narrower batch (``levels``, e.g. (100, 50, 25)), so the last stragglers do not keep the full
batch busy. Each chain's computation is unchanged (same keys, same comparisons, same order of
operations; only when it is computed changes), so this is blackjax's sampler, not a new one.
It gives blackjax's new points bit for bit on the test problems (tests/test_async_update.py);
in a different program XLA may round the likelihood differently in the last bits.

``nss_algorithm`` builds the sampler of every fit: blackjax.nss with this update ("async", the
default) or with blackjax's own ("blackjax", the reference).

The recorder (optional) is called once per NS iteration with, per chain and slice step, the
evaluations of the left and right stepping out (each side's first bracket end counts 1) and of
the shrinking, whether the step accepted a point, the number of passes of each loop level
(evaluations computed = passes x batch width), and the insertion rank of each new point among
the survivors (uniform if the new points are fair draws; Fowlie, Handley & Su 2020).

Every async step returns, as blackjax's update_info, the same counts summed per chain
(chain_summary: a few int32 numbers per new point), which sampler.py keeps for the fit's
diagnostics. They are read from the update's counters; nothing the update computes changes.

Positions are flat arrays, as in every fit of this project.
"""
import inspect
from functools import partial

import jax
import jax.numpy as jnp
from jax import random

import blackjax
from blackjax.ns import nss as _blackjax_nss
from blackjax.ns.base import init_state_strategy

LEFT, RIGHT, SHRINK, DONE = 0, 1, 2, 3
#: update strategies of nss_algorithm
STRATEGIES = ("async", "blackjax")


# ---------------------------------------------------------------------------- the sampler
def _blackjax_nss_default(name):
    """A default of blackjax.nss's own signature (max_steps 10, max_shrinkage 100 in blackjax
    1.7.1), read so the async caps cannot drift from what blackjax's kernel uses."""
    return inspect.signature(_blackjax_nss.as_top_level_api).parameters[name].default


def async_levels(num_delete):
    """Batch widths of the async update: num_delete, then half and a quarter of it (100 -> (100,
    50, 25)), dropping widths that are zero or not smaller than the one before."""
    out = []
    for w in (int(num_delete), int(num_delete) // 2, int(num_delete) // 4):
        if w >= 1 and (not out or w < out[-1]):
            out.append(w)
    return tuple(out)


def nss_algorithm(logprior_fn, loglikelihood_fn, num_inner_steps, num_delete,
                  strategy="async", recorder=None):
    """The nested slice sampler of every fit (blackjax.nss), built in this one place.

    strategy "async": async_strategy with levels async_levels(num_delete) and blackjax.nss's
    own caps on stepping out and shrinking. "blackjax": blackjax.nss's own update. recorder
    (async only): see the module docstring; blackjax's own update reports its counts in the
    step's update_info instead."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown update strategy {strategy!r}; one of {STRATEGIES}")
    if strategy == "blackjax":
        if recorder is not None:
            raise ValueError("a recorder needs strategy \"async\": blackjax's own strategy "
                             "reports its counts in the step's update_info")
        return blackjax.nss(logprior_fn=logprior_fn, loglikelihood_fn=loglikelihood_fn,
                            num_inner_steps=num_inner_steps, num_delete=num_delete)
    st = async_strategy(logprior_fn, loglikelihood_fn,
                        max_expansions=_blackjax_nss_default("max_steps"),
                        max_shrinkage=_blackjax_nss_default("max_shrinkage"),
                        levels=async_levels(num_delete), recorder=recorder)
    return blackjax.nss(logprior_fn=logprior_fn, loglikelihood_fn=loglikelihood_fn,
                        num_inner_steps=num_inner_steps, num_delete=num_delete,
                        update_strategy=st)


# ---------------------------------------------------------------------------- pieces of blackjax
def _direction(prop_key, cf):
    """blackjax.ns.nss.sample_direction_from_covariance_factor for a flat position."""
    return _direction_from_z(random.normal(prop_key, shape=(cf.shape[-1],), dtype=cf.dtype), cf)


def _direction_from_z(z, cf):
    return 2.0 * (cf @ z) / jnp.linalg.norm(z)


def _setup(step_key, cf, width, max_expansions):
    """Everything blackjax draws at the start of one slice step, from that step's key, in
    blackjax's order: kernel (prop_key, slice_key), _univariate_slice (level, interval, shrink
    keys), stepping_out (u, jk keys). None of it depends on the chain's state except the slice
    level, logdensity + logu, which the caller adds (in blackjax's order)."""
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
    # blackjax tests the shrink budget before its first evaluation, the state machine here
    # evaluates first, so a budget below 1 would differ from blackjax
    if int(max_shrinkage) < 1 or int(max_expansions) < 1:
        raise ValueError(f"max_shrinkage and max_expansions must be >= 1, not "
                         f"{max_shrinkage} and {max_expansions}")


def _insertion(particles, loglikelihood_0, new_loglikelihood):
    """Rank of each new point's log L among the survivors (L > L0): the number of survivors
    below it (0..nsurv), and nsurv. Under fair draws the rank is uniform on 0..nsurv."""
    surv = particles.loglikelihood > loglikelihood_0
    nsurv = surv.sum()
    below = (particles.loglikelihood[None, :] < new_loglikelihood[:, None]) & surv[None, :]
    return below.sum(axis=1), nsurv


def _ins_info(particles, loglikelihood_0, new_loglikelihood):
    rank, nsurv = _insertion(particles, loglikelihood_0, new_loglikelihood)
    return dict(insertion=rank / jnp.maximum(nsurv, 1), insertion_rank=rank,
                insertion_nsurv=nsurv)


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


# ---------------------------------------------------------------------------- the async update
def async_strategy(logprior_fn, loglikelihood_fn, width=1.0, max_expansions=10,
                   max_shrinkage=100, levels=None, recorder=None):
    """blackjax's slice sampling, chain by chain, as a state machine with one likelihood
    evaluation per chain per loop pass; an update_strategy for blackjax.nss.

    levels: batch widths, the first equal to num_delete, then narrower ones (e.g. (100, 50,
    25)); the loop at width levels[i] stops when at most levels[i+1] chains are still running,
    and those are packed into the narrower batch. None = (num_delete,), no packing."""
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
                """Per chain: the set-up of slice step `step` (< K) from the chain's keys, its
                level from logdensity ld. Drawn inside the loop on every pass: drawing all
                (n, K) set-ups once per iteration would be cheaper, but XLA then rounds the
                direction differently (~1e-16) and the points are no longer blackjax's bit for
                bit."""
                d, logu, lo, hi, j, k, skey = setup(pk[jnp.arange(pk.shape[0]), step])
                # j == 0: blackjax evaluates the left end but never uses it, so skip it
                phase = jnp.where(j > 0, LEFT, RIGHT)
                return d, ld + logu, lo, hi, j, k, skey, phase

            d, lev, lo, hi, j, k, skey, phase = begin(
                jnp.zeros(num_delete, int), step_keys, start_state.logdensity)
            zeros = jnp.zeros((num_delete, K), int)
            carry = dict(p=start_state, step=jnp.zeros(num_delete, int), phase=phase,
                         d=d, lev=lev, lo=lo, hi=hi, j=j, k=k, skey=skey,
                         nshr=jnp.zeros(num_delete, int), keys=step_keys,
                         n_left=zeros, n_right=zeros, n_shrink=zeros,
                         accepted=jnp.zeros((num_delete, K), bool))

            def one_pass(c):
                """One likelihood evaluation per chain, then each chain's own transition."""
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
                # LEFT: blackjax's left while loop (continue while inside and n > 0)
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
                # counters, in blackjax's terms (each side's first bracket end counts 1)
                n_left = c["n_left"].at[rows, jnp.minimum(st, K - 1)].add(isl.astype(int))
                n_right = c["n_right"].at[rows, jnp.minimum(st, K - 1)].add(isr.astype(int))
                n_shrink = c["n_shrink"].at[rows, jnp.minimum(st, K - 1)].add(is_s.astype(int))
                accepted = c["accepted"].at[rows, jnp.minimum(st, K - 1)].set(
                    jnp.where(step_done, found, c["accepted"][rows, jnp.minimum(st, K - 1)]))
                # phase transitions; k == 0 after the left side: skip the right end
                ph2 = jnp.where(left_done, jnp.where(k > 0, RIGHT, SHRINK), ph)
                ph2 = jnp.where(right_done, SHRINK, ph2)
                # a finished slice step: the next step's set-up from the new state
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
                    # pack the running chains (at most width_l of them) into a narrower batch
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
            return new_particles, chain_summary(info, state.particles, L0,
                                                start_state.loglikelihood)

        return update_function

    return factory


def chain_summary(info, particles, loglikelihood_0, start_loglikelihood):
    """The step's update_info: per new point (chain), int32 sums over its slice steps of what the
    update counted (expansions as blackjax counts them: each side's first bracket end not
    counted; shrinks; accepted steps; likelihood evaluations), the insertion rank of the new
    point and of the chain's start point among the survivors, and the number of survivors.
    sampler.py turns these into the fit's diagnostics."""
    nl, nr, ns = info["n_left"], info["n_right"], info["n_shrink"]
    expansions = jnp.maximum(nl - 1, 0) + jnp.maximum(nr - 1, 0)
    start_rank, _ = _insertion(particles, loglikelihood_0, start_loglikelihood)
    i32 = lambda a: a.astype(jnp.int32)
    return dict(expansions=i32(expansions.sum(axis=1)), shrinks=i32(ns.sum(axis=1)),
                accepted=i32(info["accepted"].sum(axis=1)),
                evaluations=i32((nl + nr + ns).sum(axis=1)),
                rank=i32(info["insertion_rank"]), start_rank=i32(start_rank),
                nsurv=i32(info["insertion_nsurv"]))
