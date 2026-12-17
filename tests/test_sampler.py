"""Tests of sampler.py's sampling diagnostics (sampling_diagnostics: the insertion-rank test and
the slice-chain summary) on toys with known answers (no fits, no survey data; ~2 min).

    python tests/test_sampler.py      -> ends RESULT: PASS or RESULT: FAIL

 1. A sound sampler: a 10-d Gaussian (sd 0.02 in the unit cube, log Z = 0), 500 live points,
    50 deleted per iteration, 20 slice steps, three seeds: log Z within 4 of its quoted errors
    of 0; the insertion ranks uniform (whole-run p-value above 0.001, mean rank within 0.01 of
    0.5); memory near 0 (|memory| < 0.06).
 2. A broken sampler: the same toy with the new points grown above the lowest live point's
    log L instead of the deleted points' highest, so some come out below every survivor; the
    insertion test must flag it (p-value below 1e-6, mean rank below 0.5).
 3. Too few slice steps: the same toy with 1 slice step per new point; memory must flag it
    (above 0.3, against near 0 at 20 steps).
 4. The diagnostics use no random number of the run: the same seed gives the same samples
    and the same diagnostics; blackjax's own update strategy records none (insertion None).
 5. sampling_diagnostics on made-up records: uniform ranks pass, ranks all 0 fail, ranks equal
    to their start ranks give memory 1, all-equal ranks give no NaN, no iterations give None;
    the output is valid JSON with no NaN; the parts cover every iteration once.
"""
import json
import os
import sys

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
import blackjax

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from minerva_nss.fit import sampler
from minerva_nss.fit.async_update import (_blackjax_nss_default, _insertion, async_levels,
                                          async_strategy)

D, SIG, N_LIVE, N_DEL = 10, 0.02, 500, 50
FAILS = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        FAILS.append(name)


def loglike(u):
    return -0.5 * jnp.sum(((u - 0.5) / SIG) ** 2) - D * jnp.log(SIG * np.sqrt(2 * np.pi))


def run(k, seed, strategy="async"):
    return sampler.run_nss_core(loglike, D, N_LIVE, N_DEL, k, seed, log_every=10 ** 9,
                                strategy=strategy)


def wrong_contour_algorithm(logprior_fn, loglikelihood_fn, num_inner_steps, num_delete,
                            strategy="async", recorder=None):
    """A broken nss_algorithm: the async update grows the new points above the LOWEST live
    point's log L instead of above the deleted points' highest (loglikelihood_0); its record
    keeps the counts but takes the insertion ranks against the true survivors."""
    st = async_strategy(logprior_fn, loglikelihood_fn,
                        max_expansions=_blackjax_nss_default("max_steps"),
                        max_shrinkage=_blackjax_nss_default("max_shrinkage"),
                        levels=async_levels(num_delete))

    def factory(step_fn, k, nd):
        upd = st(step_fn, k, nd)

        def update(rng_key, state, loglikelihood_0, covariance_factor):
            low = jnp.min(state.particles.loglikelihood)
            new, info = upd(rng_key, state, low, covariance_factor)
            rank, nsurv = _insertion(state.particles, loglikelihood_0, new.loglikelihood)
            info = dict(info, rank=rank.astype(jnp.int32), nsurv=nsurv.astype(jnp.int32))
            return new._replace(loglikelihood_birth=jnp.full_like(new.loglikelihood_birth,
                                                                  loglikelihood_0)), info
        return update

    return blackjax.nss(logprior_fn=logprior_fn, loglikelihood_fn=loglikelihood_fn,
                        num_inner_steps=num_inner_steps, num_delete=num_delete,
                        update_strategy=factory)


def describe(r):
    i, s = r["diagnostics"]["insertion"]["run"], r["diagnostics"]["slice"]["run"]
    lz, err = float(np.mean(r["logz_draws"])), float(np.std(r["logz_draws"]))
    return (f"log Z {lz:+.2f} +- {err:.2f}, KS p {i['p_value']:.3g}, mean rank "
            f"{i['mean_rank']:.4f}, memory {s['memory']:+.3f}"), lz, err, i, s


def main():
    print("1. a sound sampler: 10-d Gaussian, 20 slice steps")
    sound = {}
    for seed in (1, 2, 3):
        r = run(20, seed)
        sound[seed] = r
        txt, lz, err, i, s = describe(r)
        check(f"seed {seed}: log Z, ranks uniform, no memory", abs(lz) < 4 * err
              and i["p_value"] > 1e-3 and abs(i["mean_rank"] - 0.5) < 0.01
              and abs(s["memory"]) < 0.06, txt)
        print("       parts: KS p " + ", ".join(f"{p:.3g}" for p in
                                               r["diagnostics"]["insertion"]["parts"]["p_value"]))

    print("2. a broken sampler: new points grown above the lowest live point")
    orig = sampler.nss_algorithm
    sampler.nss_algorithm = wrong_contour_algorithm
    try:
        r = run(20, 1)
    finally:
        sampler.nss_algorithm = orig
    txt, lz, err, i, s = describe(r)
    check("insertion test flags it", i["p_value"] < 1e-6 and i["mean_rank"] < 0.5, txt)

    print("3. too few slice steps: 1 per new point")
    r1 = run(1, 1)
    txt, lz, err, i, s = describe(r1)
    m20 = sound[1]["diagnostics"]["slice"]["run"]["memory"]
    check("memory flags it", s["memory"] > 0.3, f"{txt}; memory at 20 steps {m20:+.3f}")

    print("4. no random number of the run is used")
    again = run(20, 1)
    same = (np.array_equal(again["u"], sound[1]["u"]) and np.array_equal(again["w"], sound[1]["w"])
            and np.array_equal(again["logz_draws"], sound[1]["logz_draws"]))
    strip = lambda d: {k: v for k, v in d.items() if k != "seconds"}
    check("same seed: same samples and diagnostics",
          same and strip(again["diagnostics"]) == strip(sound[1]["diagnostics"]))
    rb = run(20, 1, strategy="blackjax")
    check("blackjax's own update: no per-chain diagnostics",
          rb["diagnostics"]["insertion"] is None and rb["diagnostics"]["slice"] is None,
          rb["diagnostics"].get("note", ""))

    print("5. sampling_diagnostics on made-up records")
    rng = np.random.default_rng(0)
    n_it, n, ns = 300, 50, 450

    def recs(rank, start):
        return [dict(rank=rank[t], start_rank=start[t], nsurv=np.int32(ns),
                     expansions=np.full(n, 20), shrinks=np.full(n, 40),
                     accepted=np.full(n, 20), evaluations=np.full(n, 100)) for t in range(n_it)]
    uni = rng.integers(0, ns + 1, (n_it, n))
    d_uni = sampler.sampling_diagnostics(recs(uni, rng.integers(0, ns, (n_it, n))), 20, 0)
    check("uniform ranks pass", d_uni["insertion"]["run"]["p_value"] > 1e-3,
          f"p {d_uni['insertion']['run']['p_value']}")
    check("per-step quantities", d_uni["slice"]["run"]["expansions_per_step"]["mean"] == 1.0
          and d_uni["slice"]["run"]["shrinks_per_step"]["p50"] == 2.0
          and d_uni["slice"]["run"]["accepted_share"] == 1.0)
    d0 = sampler.sampling_diagnostics(recs(np.zeros((n_it, n), int), uni), 20, 0)
    check("ranks all 0 fail", d0["insertion"]["run"]["p_value"] < 1e-10
          and d0["insertion"]["run"]["mean_rank"] < 0.01)
    dm = sampler.sampling_diagnostics(recs(uni, uni), 20, 0)
    check("ranks equal to their start ranks: memory 1", dm["slice"]["run"]["memory"] == 1.0)
    flat = np.full((n_it, n), 7)
    df = sampler.sampling_diagnostics(recs(flat, flat), 20, 0)
    text = json.dumps(df, allow_nan=False)
    check("all-equal ranks: no NaN (memory None)", df["slice"]["run"]["memory"] is None
          and "NaN" not in text)
    de = sampler.sampling_diagnostics([], 32, 0)
    check("no iterations: None", de["insertion"] is None and de["slice"] is None)
    spans = d_uni["insertion"]["parts"]["iterations"]
    cover = sum(b - a + 1 for a, b in spans) == n_it and spans[0][0] == 1 and spans[-1][1] == n_it
    check("parts cover every iteration once", cover, str(spans))
    for d in (d_uni, d0, dm, de):
        json.dumps(d, allow_nan=False)
    three = sampler.sampling_diagnostics(recs(uni, uni)[:3], 20, 0)
    check("fewer iterations than parts", len(three["insertion"]["parts"]["p_value"]) == 3
          and len(three["slice"]["parts"]["memory"]) == 3)

    print("RESULT: " + ("PASS" if not FAILS else f"FAIL ({', '.join(FAILS)})"))


if __name__ == "__main__":
    main()
