"""Tests of the S5 prototype (lockstep_strategy.py) on known-answer toys.

1. Same numbers (always run, ~1-2 min): on the 26-d Gaussian and banana toys, 40 NSS
   iterations from the same start with blackjax's own update, the measured copy
   (lockstep_strategy) and the async strategy without and with packing (levels 100 50 25):
   the live points must be identical, bit for bit, and the async strategy's loop passes
   must equal the cost model (lockstep_strategy.async_cost).
2. Full runs (--seeds N, ~1 min per run): N seeds of each toy with blackjax and with the
   async strategy (packing on), production sampler settings (1000 live points, 100
   deleted per iteration, 32 inner steps, standard start), against the known answers:
     log Z    Gaussian d*log(s*sqrt(2 pi)); banana the same + log 3 (s = 0.01)
     moments  in y = (u - 0.5)/s: Gaussian mean 0, sd 1 in every coordinate; banana
              y1 sd 3, y2 sd sqrt(1 + 2*1.8^2), E[y2 (y1^2/9 - 1)] = 3.6 (the curvature)
     insertion ranks of the new points among the survivors: uniform (KS test, pooled)
   The async run must equal blackjax's at the same seed (same log Z to the last digit).

  python tests/test_lockstep.py                  # 1 only
  python tests/test_lockstep.py --seeds 10 --out logs/lockstep_toys   # 1 and 2, with plots
Ends RESULT: PASS or FAIL.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
import blackjax
from scipy.stats import kstest

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "studies"))   # studies this test imports
from diagnose_nss import toy_loglike
from lockstep_strategy import (async_cost, async_strategy, lockstep_strategy,
                               uniform_insertion)

D, S = 26, 0.01
LEVELS = (100, 50, 25)


def logprior(u):
    return jnp.where(jnp.all((u >= 0.0) & (u <= 1.0)), 0.0, -jnp.inf)


def true_logz(kind):
    lz = D * np.log(S * np.sqrt(2 * np.pi))
    return lz + (np.log(3.0) if kind == "banana" else 0.0)


def same_numbers(kind, iters=40, seed=3):
    ll = toy_loglike(kind, D)
    recs = {"copy": [], "async": [], "async_pack": []}
    rec = lambda n: (lambda info: recs[n].append(jax.tree.map(np.asarray, info)))
    strats = {"blackjax": None,
              "copy": lockstep_strategy(logprior, ll, recorder=rec("copy")),
              "async": async_strategy(logprior, ll, recorder=rec("async")),
              "async_pack": async_strategy(logprior, ll, levels=LEVELS,
                                           recorder=rec("async_pack"))}
    pos = {}
    for name, st in strats.items():
        kw = {} if st is None else dict(update_strategy=st)
        algo = blackjax.nss(logprior_fn=logprior, loglikelihood_fn=ll, num_inner_steps=32,
                            num_delete=100, **kw)
        key = jax.random.PRNGKey(seed)
        key, k0 = jax.random.split(key)
        state = jax.jit(algo.init)(jax.random.uniform(k0, (1000, D), dtype=jnp.float64))
        step = jax.jit(algo.step)
        for _ in range(iters):
            key, sub = jax.random.split(key)
            state, _ = step(sub, state)
        pos[name] = (np.asarray(state.particles.position),
                     np.asarray(state.particles.loglikelihood), float(state.integrator.logZ))
    ok = True
    for n in ("copy", "async", "async_pack"):
        same = all(np.array_equal(a, b) for a, b in zip(pos[n][:2], pos["blackjax"][:2]))
        same &= pos[n][2] == pos["blackjax"][2]
        print(f"  {kind:6s} {n:10s} live points and log Z identical to blackjax: {same}")
        ok &= same
    for n, lv in (("async", (100,)), ("async_pack", LEVELS)):
        model = [async_cost(r["n_left"], r["n_right"], r["n_shrink"], lv) for r in recs[n]]
        real = [int((r["passes"] * r["widths"]).sum()) for r in recs[n]]
        good = model == real
        print(f"  {kind:6s} {n:10s} evaluations computed = cost model in all {iters} "
              f"iterations: {good}")
        ok &= good
    shr = all(np.array_equal(a["n_shrink"], b["n_shrink"])
              for a, b in zip(recs["copy"], recs["async"]))
    print(f"  {kind:6s} shrink counts per chain and step identical (copy vs async): {shr}")
    return ok & shr


def full_run(kind, seed, strategy, n_live=1000, num_delete=100, k=32):
    """one toy fit; k: inner steps (production 32)"""
    import nss_jax
    ll = toy_loglike(kind, D)
    recs = []
    orig = blackjax.nss
    if strategy == "async":
        def patched(logprior_fn, loglikelihood_fn, num_inner_steps, num_delete, **kw):
            st = async_strategy(logprior_fn, loglikelihood_fn, levels=LEVELS,
                                recorder=lambda i: recs.append(jax.tree.map(np.asarray, i)))
            return orig(logprior_fn=logprior_fn, loglikelihood_fn=loglikelihood_fn,
                        num_inner_steps=num_inner_steps, num_delete=num_delete,
                        update_strategy=st, **kw)
        blackjax.nss = patched
    try:
        res = nss_jax.run_nss_core(ll, D, n_live, num_delete, k, seed, log_every=10 ** 9)
    finally:
        blackjax.nss = orig
    y = (res["u"] - 0.5) / S
    w = res["w"] / res["w"].sum()
    mean = w @ y
    sd = np.sqrt(w @ (y - mean) ** 2)
    out = dict(logz=float(res["logz_draws"].mean()), logz_err=float(res["logz_draws"].std()),
               iterations=res["iterations"], wall_s=res["wall_s"], k=k, mean=mean.tolist(),
               sd=sd.tolist())
    if kind == "banana":
        out["curv"] = float(w @ (y[:, 1] * (y[:, 0] ** 2 / 9.0 - 1.0)))
    if recs:
        out["insertion"] = np.concatenate([uniform_insertion(r["insertion_rank"],
                                                             r["insertion_nsurv"], seed + i)
                                           for i, r in enumerate(recs)]).tolist()
        out["computed"] = int(sum((r["passes"] * r["widths"]).sum() for r in recs))
        out["used"] = int(sum(r["n_left"].sum() + r["n_right"].sum() + r["n_shrink"].sum()
                              for r in recs))
        nl = [np.maximum(r["n_left"], 1) for r in recs]
        nr = [np.maximum(r["n_right"], 1) for r in recs]
        out["lockstep"] = int(sum(100 * np.sum(a.max(0) + b.max(0) + r["n_shrink"].max(0))
                                  for a, b, r in zip(nl, nr, recs)))
    return out


def summarise_toys(results, outdir, k=32):
    ok = True
    lines = []
    for kind in ("gauss", "banana"):
        tz = true_logz(kind)
        for strat in ("blackjax", "async"):
            rs = results[kind][strat]
            lz = np.array([r["logz"] for r in rs])
            le = np.array([r["logz_err"] for r in rs])
            n = len(lz)
            bias, se = lz.mean() - tz, lz.std(ddof=1) / np.sqrt(n)
            R = lz.std(ddof=1) / le.mean()
            mean = np.array([r["mean"] for r in rs])
            sd = np.array([r["sd"] for r in rs])
            tsd = np.ones(D)
            if kind == "banana":
                tsd[0], tsd[1] = 3.0, np.sqrt(1 + 2 * 1.8 ** 2)
            # per coordinate: mean over seeds of (estimate - truth), in units of the
            # posterior sd, and its z-score against the seed scatter
            zm = (mean.mean(0) / tsd) / (mean.std(0, ddof=1) / tsd / np.sqrt(n))
            zs = (sd.mean(0) - tsd) / (sd.std(0, ddof=1) / np.sqrt(n))
            lines.append(f"  {kind:6s} {strat:8s} {n} seeds: log Z {lz.mean():.3f} (true "
                         f"{tz:.3f}), bias {bias:+.3f} +- {se:.3f} ({bias / se:+.1f} SE); "
                         f"seed scatter / quoted error {R:.2f}; iterations "
                         f"{np.mean([r['iterations'] for r in rs]):.0f}")
            lines.append(f"  {'':6s} {'':8s} moments: max |z| of mean over 26 coords "
                         f"{np.abs(zm).max():.1f}, of sd {np.abs(zs).max():.1f}; mean |sd/true - 1| "
                         f"{np.mean(np.abs(sd.mean(0) / tsd - 1)):.3f}")
            okk = abs(bias / se) < 3.5 and np.abs(zm).max() < 4.0 and np.abs(zs).max() < 4.0
            if not okk:
                lines[-1] += "   <-- FAIL (bias)"
            if kind == "banana":
                c = np.array([r["curv"] for r in rs])
                zc = (c.mean() - 3.6) / (c.std(ddof=1) / np.sqrt(n))
                lines.append(f"  {'':6s} {'':8s} curvature E[y2 (y1^2/9-1)] {c.mean():.3f} "
                             f"(true 3.6), {zc:+.1f} SE")
                if abs(zc) >= 3.5:
                    lines[-1] += "   <-- FAIL"
                okk &= abs(zc) < 3.5
            if strat == "async":
                ins = np.concatenate([r["insertion"] for r in rs])
                p = kstest(ins, "uniform").pvalue
                comp = sum(r["computed"] for r in rs)
                used = sum(r["used"] for r in rs)
                lock = sum(r["lockstep"] for r in rs)
                lines.append(f"  {'':6s} {'':8s} insertion ranks: {ins.size} new points, mean "
                             f"{ins.mean():.4f}, KS p {p:.2f}; evaluations: blackjax lockstep "
                             f"{lock:,}, async {comp:,}, needed {used:,} -> {lock / comp:.2f}x "
                             "fewer")
                if p <= 1e-3:
                    lines[-1] += "   <-- FAIL"
                okk &= p > 1e-3
                same = all(a["logz"] == b["logz"] and a["iterations"] == b["iterations"]
                           for a, b in zip(results[kind]["blackjax"], rs))
                lines.append(f"  {'':6s} {'':8s} identical to blackjax at every seed: {same}")
                if not same:
                    lines[-1] += "   <-- FAIL"
                okk &= same
            ok &= okk
    print("\n".join(lines))
    plot_toys(results, outdir, k)
    return ok


def plot_toys(results, outdir, k=32):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for i, kind in enumerate(("gauss", "banana")):
        tz = true_logz(kind)
        for j, strat in enumerate(("blackjax", "async")):
            rs = results[kind][strat]
            lz = np.array([r["logz"] for r in rs]) - tz
            le = np.array([r["logz_err"] for r in rs])
            x = np.arange(len(lz)) + (0.15 if strat == "async" else -0.15) + i * (len(lz) + 2)
            ax[0].errorbar(x, lz, le, fmt="o" if strat == "async" else "s", ms=4,
                           label=f"{kind} {strat}")
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].set_ylabel("log Z - true")
    ax[0].set_xlabel("seed (Gaussian left, banana right)")
    ax[0].legend(fontsize=7)
    ax[0].set_title("evidence per seed (quoted errors)")
    for i, kind in enumerate(("gauss", "banana")):
        ins = np.concatenate([r["insertion"] for r in results[kind]["async"]])
        ax[1 + i].hist(ins, bins=50, density=True, histtype="step")
        ax[1 + i].axhline(1, color="k", lw=0.8)
        ax[1 + i].set_title(f"{kind}: insertion ranks of new points (async)")
        ax[1 + i].set_xlabel("randomised rank among survivors, (k + U) / (n + 1)")
    fig.tight_layout()
    fig.suptitle(f"{k} inner steps, 1000 live points, 100 deleted per iteration, 26-d")
    fig.tight_layout()
    f = os.path.join(outdir, f"lockstep_toys_k{k}.png")
    fig.savefig(f, dpi=110)
    print(f"  plot -> {f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=0)
    ap.add_argument("--out", default="logs/lockstep_toys")
    ap.add_argument("--k", type=int, default=32, help="inner steps of the full runs "
                    "(production 32; blackjax recommends >= 2d)")
    a = ap.parse_args()
    ok = True
    print("1. same numbers as blackjax (40 iterations, 26-d toys)")
    for kind in ("gauss", "banana"):
        ok &= same_numbers(kind)
    # a shrink or expansion budget below 1 would differ from blackjax: refused
    for caps in (dict(max_shrinkage=0), dict(max_expansions=0)):
        try:
            async_strategy(logprior, toy_loglike("gauss", D), **caps)
            print(f"  caps {caps}: NOT refused   <-- FAIL")
            ok = False
        except ValueError:
            print(f"  caps {caps}: refused, as it must be")
    if a.seeds:
        os.makedirs(a.out, exist_ok=True)
        print(f"\n2. full runs, {a.seeds} seeds per toy and strategy, {a.k} inner steps")
        results = {}
        for kind in ("gauss", "banana"):
            results[kind] = {}
            for strat in ("blackjax", "async"):
                results[kind][strat] = []
                for seed in range(a.seeds):
                    t0 = time.time()
                    r = full_run(kind, seed, strat, k=a.k)
                    results[kind][strat].append(r)
                    print(f"  {kind} {strat} seed {seed}: log Z {r['logz']:.3f} +- "
                          f"{r['logz_err']:.3f}, {r['iterations']} it, {time.time() - t0:.0f} s",
                          flush=True)
        with open(os.path.join(a.out, f"lockstep_toys_k{a.k}.json"), "w") as fh:
            json.dump(results, fh)
        ok &= summarise_toys(results, a.out, a.k)
    print(f"\nRESULT: {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
