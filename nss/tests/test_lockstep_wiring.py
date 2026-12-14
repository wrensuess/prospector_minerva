"""Tests of the update-strategy option of the fitter (async_update.nss_algorithm strategy=,
run_fits --strategy), on the toys of test_async_update.py and one real model (no full fits).

 1. nss_algorithm(strategy="blackjax") gives exactly what blackjax.nss gives, and
    nss_algorithm(strategy="async") the same, bit for bit, on the 26-d Gaussian and banana
    toys (live points, log L and log Z after 20 iterations, production batch: 1000 live points,
    100 deleted, 32 inner steps); the async recorder is called once per iteration with the
    packing levels (100, 50, 25) and blackjax.nss's own caps.
 2. run_nss_core(strategy=...) (sampler._PlainSampler): a 5-d toy run to termination gives the
    same iterations and the same log Z draws and samples to 1e-12 with both strategies (not bit
    for bit here: the packed batches of 5 and 2 chains round this 5-d likelihood differently
    from the batch of 10, ~1e-16 per point; without packing it is bit for bit).
 3. Refusals: an unknown strategy and a recorder with strategy "blackjax" raise ValueError
    (nss_algorithm, Engine, EngineRegistry.get).
 4. Engines: engine_key differs between the strategies (and appends the strategy as its last
    element, so the existing indices stay valid); an EngineRegistry(max_engines=2) given one
    model with strategy blackjax, async, blackjax returns new, new, reused (the first engine),
    never an engine of the other strategy; each engine builds its algorithm with its own
    strategy. Needs minerva_uds_test9.fits in $NSS_PRIVATE/catalogs (the private subset).
 5. The command line: --strategy defaults to async, --strategy blackjax sets it, anything else
    is refused; the worker's per-fit options (argparse.Namespace(**vars(args))) carry it.

    python tests/test_lockstep_wiring.py          (~2-3 min on the Intel Mac)
Ends RESULT: PASS or RESULT: FAIL.
"""
import argparse
import contextlib
import io
import os
import sys
import time

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
import blackjax

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "studies"))   # studies this test imports
CATS = os.path.join(os.environ["NSS_PRIVATE"], "catalogs") if os.environ.get("NSS_PRIVATE") else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")   # the private minerva_*.fits subsets: $NSS_PRIVATE/catalogs on the Mac, the top of nss_test/ in a Blanca bundle
import fit_engine as FE                                          # noqa: E402
import async_update                                              # noqa: E402
import run_fits                                                   # noqa: E402
import sampler                                                    # noqa: E402
from diagnose_nss import toy_loglike                             # noqa: E402
from test_async_update import D, logprior                            # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    if not ok:
        fails.append(name)
    return ok


def _run(algo, iters, seed=3, n_live=1000):
    key = jax.random.PRNGKey(seed)
    key, k0 = jax.random.split(key)
    state = jax.jit(algo.init)(jax.random.uniform(k0, (n_live, D), dtype=jnp.float64))
    step = jax.jit(algo.step)
    for _ in range(iters):
        key, sub = jax.random.split(key)
        state, _ = step(sub, state)
    return (np.asarray(state.particles.position), np.asarray(state.particles.loglikelihood),
            float(state.integrator.logZ))


def test_toys(iters=20):
    print(f"1. nss_algorithm against blackjax.nss, {iters} iterations, 26-d toys")
    for kind in ("gauss", "banana"):
        ll = toy_loglike(kind, D)
        ref = _run(blackjax.nss(logprior_fn=logprior, loglikelihood_fn=ll, num_inner_steps=32,
                                num_delete=100), iters)
        bj = _run(async_update.nss_algorithm(logprior, ll, 32, 100, strategy="blackjax"), iters)
        recs = []
        asy = _run(async_update.nss_algorithm(logprior, ll, 32, 100, strategy="async",
                                    recorder=lambda i: recs.append(jax.tree.map(np.asarray, i))),
                   iters)
        jax.effects_barrier()
        for lab, got in (("blackjax", bj), ("async", asy)):
            same = (np.array_equal(got[0], ref[0]) and np.array_equal(got[1], ref[1])
                    and got[2] == ref[2])
            check(f"{kind}: nss_algorithm(strategy={lab!r}) = blackjax.nss, bit for bit", same,
                  f"log Z {got[2]!r} vs {ref[2]!r}; max |d position| "
                  f"{np.max(np.abs(got[0] - ref[0])):.1e}")
        widths = {tuple(int(w) for w in r["widths"]) for r in recs}
        shapes = {r["n_shrink"].shape for r in recs}
        check(f"{kind}: async recorder once per iteration, levels (100, 50, 25), counts per "
              "chain and inner step", len(recs) == iters and widths == {(100, 50, 25)}
              and shapes == {(100, 32)}, f"{len(recs)} records, widths {widths}, shapes {shapes}")
    # the caps are blackjax.nss's own defaults
    seen = {}
    orig = async_update.async_strategy

    def spy(*a, **kw):
        seen.update(kw)
        return orig(*a, **kw)

    async_update.async_strategy = spy
    try:
        async_update.nss_algorithm(logprior, toy_loglike("gauss", D), 32, 100, strategy="async")
    finally:
        async_update.async_strategy = orig
    check("async uses blackjax.nss's caps (max_steps, max_shrinkage) and async_levels",
          (seen.get("max_expansions"), seen.get("max_shrinkage"), seen.get("levels"))
          == (10, 100, (100, 50, 25)),
          f"max_expansions {seen.get('max_expansions')}, max_shrinkage "
          f"{seen.get('max_shrinkage')}, levels {seen.get('levels')}")
    lv = {n: async_update.async_levels(n) for n in (100, 10, 3, 1)}
    check("async_levels", lv == {100: (100, 50, 25), 10: (10, 5, 2), 3: (3, 1), 1: (1,)}, str(lv))


def test_core():
    print("2. run_nss_core with both strategies (5-d Gaussian toy, 100 live points)")
    ll = toy_loglike("gauss", 5)
    out = {}
    for st in async_update.STRATEGIES:
        with contextlib.redirect_stdout(io.StringIO()):
            out[st] = sampler.run_nss_core(ll, 5, 100, 10, 10, 0, log_every=10 ** 9,
                                           strategy=st)
    a, b = out["blackjax"], out["async"]
    same_it = a["iterations"] == b["iterations"] and a["u"].shape == b["u"].shape
    dz = float(np.max(np.abs(a["logz_draws"] - b["logz_draws"]))) if same_it else np.inf
    du = float(np.max(np.abs(a["u"] - b["u"]))) if same_it else np.inf
    check("run_nss_core: async = blackjax (iterations; log Z draws and samples to 1e-12)",
          same_it and dz < 1e-12 and du < 1e-12 and a["status"] == b["status"] == "ok",
          f"{a['iterations']} / {b['iterations']} iterations, log Z {a['logz_draws'].mean():.6f} / "
          f"{b['logz_draws'].mean():.6f}, max |d log Z draw| {dz:.1e}, max |d u| {du:.1e}, "
          f"bit for bit {dz == 0.0 and du == 0.0}, status {a['status']}")


def _raises(f):
    try:
        f()
    except ValueError as e:
        return str(e)
    return None


def test_refusals(model=None):
    print("3. refusals")
    ll = toy_loglike("gauss", D)
    m = _raises(lambda: async_update.nss_algorithm(logprior, ll, 32, 100, strategy="lockstep"))
    check("unknown strategy: ValueError", m is not None, m or "not refused")
    m = _raises(lambda: async_update.nss_algorithm(logprior, ll, 32, 100, strategy="blackjax",
                                         recorder=lambda i: None))
    check("recorder with strategy blackjax: ValueError", m is not None, m or "not refused")
    if model is not None:
        m = _raises(lambda: FE.EngineRegistry().get(model, "marginal", 200, 20, 32, 20000,
                                                    strategy="nope"))
        check("EngineRegistry.get / Engine: unknown strategy: ValueError", m is not None,
              m or "not refused")


def load_model():
    from build_model import build
    from read_photometry import read_photometry
    from priors_nss import use_tabulated_mass_prior
    cat = os.path.join(CATS, "minerva_uds_test9.fits")
    phot = read_photometry(cat, ["1197855"])[0]
    model = build(phot)
    use_tabulated_mass_prior(model)
    return model


def test_engines(model):
    print("4. engines per strategy (one real model; registry only, no fits)")
    kw = dict(n_live=200, num_delete=20, num_inner_steps=32, prior_batch=20000)
    kb = FE.engine_key(model, "marginal", *kw.values())
    kb2 = FE.engine_key(model, "marginal", *kw.values(), strategy="blackjax")
    ka = FE.engine_key(model, "marginal", *kw.values(), strategy="async")
    check("engine_key: default = async, blackjax differs only in the appended last element",
          kb == ka and kb2 != kb and ka[:10] == kb2[:10] and (kb2[10], ka[10]) == ("blackjax", "async")
          and len(kb) == 11, f"len {len(kb)}; last {kb2[10]!r} / {ka[10]!r}")
    reg = FE.EngineRegistry(max_engines=2)
    e1, h1 = reg.get(model, "marginal", **kw, strategy="blackjax")
    e2, h2 = reg.get(model, "marginal", **kw, strategy="async")
    e3, h3 = reg.get(model, "marginal", **kw, strategy="blackjax")
    e4, h4 = reg.get(model, "marginal", **kw)                     # default strategy
    check("EngineRegistry(max_engines=2): blackjax, async, blackjax, default -> new, new, "
          "reused, reused", (h1, h2, h3, h4) == ("new", "new", "reused", "reused")
          and e3 is e1 and e4 is e2 and e2 is not e1
          and (e1.strategy, e2.strategy) == ("blackjax", "async")
          and (e1.key.strategy, e2.key.strategy) == ("blackjax", "async"),
          f"{h1}, {h2}, {h3}, {h4}; strategies {e1.strategy} / {e2.strategy}; built {reg.n_built}")
    # one engine per process (the default): a strategy change builds a new engine
    reg1 = FE.EngineRegistry(max_engines=1)
    _, g1 = reg1.get(model, "marginal", **kw, strategy="async")
    _, g2 = reg1.get(model, "marginal", **kw, strategy="blackjax")
    _, g3 = reg1.get(model, "marginal", **kw, strategy="async")
    check("EngineRegistry(max_engines=1): async, blackjax, async -> new, new, new",
          (g1, g2, g3) == ("new", "new", "new"), f"{g1}, {g2}, {g3}")
    # each engine's algorithm is built with its own strategy
    calls = []
    orig = async_update.async_strategy

    def spy(*a, **k):
        calls.append(k.get("levels"))
        return orig(*a, **k)

    from likelihood import phot_args
    ph = phot_args(model)
    async_update.async_strategy = spy
    try:
        e1._algo(ph)
        n_bj = len(calls)
        e2._algo(ph)
        n_as = len(calls) - n_bj
    finally:
        async_update.async_strategy = orig
    check("Engine._algo: the blackjax engine builds no async strategy, the async engine one "
          "(levels for num_delete 20)", n_bj == 0 and n_as == 1 and calls == [(20, 10, 5)],
          f"blackjax engine {n_bj}, async engine {n_as}; levels {calls}")


def test_cli():
    print("5. the command line")
    p = run_fits.build_parser()
    base = ["--catalog", "minerva_uds_test9.fits", "--id", "1197855"]
    d = p.parse_args(base)
    a = p.parse_args(base + ["--strategy", "blackjax"])
    with contextlib.redirect_stderr(io.StringIO()):
        try:
            p.parse_args(base + ["--strategy", "lockstep"])
            bad = False
        except SystemExit:
            bad = True
    check("--strategy: default async, blackjax sets it, others refused",
          d.strategy == "async" and a.strategy == "blackjax" and bad,
          f"default {d.strategy}, given {a.strategy}, 'lockstep' refused {bad}")
    w = p.parse_args(["--worker", "--queue", "Q", "--pass-dir", "PD", "--worker-id", "w0",
                      "--strategy", "async"])
    fa = argparse.Namespace(**vars(w))           # as run_fits._run_item builds each fit's options
    fa.catalog, fa.id = "c", "1"
    check("worker mode: each fit's options carry the worker's --strategy",
          fa.strategy == "async" and w.strategy == "async", f"{fa.strategy}")


def main():
    t0 = time.time()
    print(f"jax {jax.__version__}, blackjax {blackjax.__version__}")
    test_cli()
    test_toys()
    test_core()
    model = None
    if os.path.exists(os.path.join(CATS, "minerva_uds_test9.fits")):
        model = load_model()
    test_refusals(model)
    if model is not None:
        test_engines(model)
    else:
        check("4. engines (needs minerva_uds_test9.fits in $NSS_PRIVATE/catalogs)", False, "catalogue not found")
    print(f"({time.time() - t0:.0f} s)")
    print(f"RESULT: {'PASS' if not fails else 'FAIL ' + ', '.join(fails)}")


if __name__ == "__main__":
    main()
