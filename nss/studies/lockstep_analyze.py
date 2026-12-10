"""Where blackjax's lockstep waste is, and what each scheme would compute, from the counts
files of lockstep_fit.py (<id>_<tag>_counts.npz).

  python studies/lockstep_analyze.py <counts.npz> [...] [--plot out.png] [--json out.json]

Per fit:
  A. Evaluations per NS iteration: needed by the chains, computed by blackjax (lockstep),
     computed by the async strategy (no packing; packing at 100/50/25; 100/50/25/12).
  B. Where the lockstep waste is: per slice step, each loop runs as long as its slowest
     chain. Waste = num_delete x max_i n_i - sum_i n_i, per loop (left stepping out, right
     stepping out, shrinking), plus the bracket ends blackjax evaluates but never uses
     (a side with no expansions allowed, j or k = 0).
  C. Slice statistics: shrinks and expansions per step (mean, and the mean of the per-step
     maximum over chains).
  D. (lockstep counts with --slice-grid) The plan's scheme, "M candidates per round, take
     the first inside the slice" (rejection in the stepped-out bracket, no shrinking): a
     chain with slice share f needs Geometric(1 - (1 - f)^M) rounds; the batch computes
     M x num_delete per round until its slowest chain is done. Simulated per slice step from
     the measured shares, for M = 1..8, against the async strategy.
Expected one-core speed-up of a whole fit: sampling time is taken as proportional to the
evaluations computed, plus a fixed part (prior start, compile, mass draws, postprocessing)
worth 8.6 inner steps of 32 (STATUS.md §2.3, cost per fit proportional to k + 8.6,
measured on Blanca): speed-up = 1 / (f0 + (1 - f0) / r), f0 = 8.6 / 40.6.
"""
import argparse
import json
import os
import sys

import numpy as np

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lockstep_strategy import async_cost

F0 = 8.6 / 40.6
LEVEL_SETS = {"async": (100,), "async_pack3": (100, 50, 25), "async_pack4": (100, 50, 25, 12)}


def whole_fit(r, f0=F0):
    return 1.0 / (f0 + (1.0 - f0) / r)


def analyse(path, rng=None, verbose=True):
    rng = np.random.default_rng(0) if rng is None else rng
    c = dict(np.load(path, allow_pickle=True))
    strat = str(c["strategy"])
    nl, nr, ns = (c[k].astype(int) for k in ("n_left", "n_right", "n_shrink"))
    it, n, K = nl.shape
    # blackjax's counts: at least one evaluation per side (the initial end)
    bl, br = np.maximum(nl, 1), np.maximum(nr, 1)
    # the async strategy's counts: a side with no expansion allowed is skipped. From the
    # lockstep copy's counts that is not recorded; a side with 1 evaluation is either an
    # unused end (j or k = 0, 10% of sides) or an end outside the slice. Only exact for
    # async files; for lockstep files the async cost uses blackjax's counts (an upper bound)
    an, ar = (nl, nr) if strat == "async" else (bl, br)
    used_bj = (bl + br + ns).sum(axis=(1, 2))
    used_async = (an + ar + ns).sum(axis=(1, 2))
    lock = n * (bl.max(1) + br.max(1) + ns.max(1)).sum(axis=1)
    costs = {name: np.array([async_cost(an[i], ar[i], ns[i], lv) for i in range(it)])
             for name, lv in LEVEL_SETS.items()}
    if strat == "async":
        real = (c["passes"] * c["widths"]).sum(axis=1)
        lv = tuple(int(x) for x in c["widths"])
        key = {v: k for k, v in LEVEL_SETS.items()}.get(lv)
        if key is not None:
            assert np.array_equal(real, costs[key]), "cost model differs from the strategy"
    out = dict(file=os.path.basename(path), strategy=strat, iterations=it, chains=n, K=K,
               used=int(used_bj.sum()), used_async=int(used_async.sum()),
               lockstep=int(lock.sum()), **{k: int(v.sum()) for k, v in costs.items()})
    out["used_frac_lockstep"] = out["used"] / out["lockstep"]
    for k in costs:
        out[f"ratio_{k}"] = out["lockstep"] / out[k]
        out[f"used_frac_{k}"] = out["used_async"] / out[k]
        out[f"whole_fit_{k}"] = whole_fit(out[f"ratio_{k}"])
    # B. waste per loop
    w_left = (n * bl.max(1) - bl.sum(1)).sum()
    w_right = (n * br.max(1) - br.sum(1)).sum()
    w_shr = (n * ns.max(1) - ns.sum(1)).sum()
    if strat == "async":
        unused_ends = int((bl - nl).sum() + (br - nr).sum())
    else:
        unused_ends = None
    waste = out["lockstep"] - out["used"]
    out["waste"] = dict(total=int(waste), left=int(w_left), right=int(w_right),
                        shrink=int(w_shr), unused_ends=unused_ends)
    # C. slice statistics
    out["shrinks_per_step"] = float(ns.mean())
    out["max_shrinks_per_step"] = float(ns.max(1).mean())
    out["expansions_per_step"] = float(((bl - 1) + (br - 1)).mean())
    out["max_left_evals_per_step"] = float(bl.max(1).mean())
    out["max_right_evals_per_step"] = float(br.max(1).mean())
    out["evals_per_chain_step"] = float((bl + br + ns).mean())
    pc = (an + ar + ns).sum(axis=2)                   # per chain, all K steps
    out["per_chain_total_mean"] = float(pc.mean())
    out["per_chain_total_max"] = float(pc.max(1).mean())
    from scipy.stats import kstest
    from lockstep_strategy import uniform_insertion
    ins = (uniform_insertion(c["insertion_rank"], c["insertion_nsurv"])
           if "insertion_rank" in c else c["insertion"])   # older files: plain rank / nsurv
    out["insertion_mean"] = float(ins.mean())
    out["insertion_ks_p"] = float(kstest(ins.ravel(), "uniform").pvalue)
    # D. the multi-candidate rejection scheme
    if "slice_frac" in c:
        f = np.clip(c["slice_frac"], 0.5 / 64, 1.0)          # (it, n), the first step
        out["slice_frac_median"] = float(np.median(c["slice_frac"]))
        stepping = n * (bl.max(1) + br.max(1)).sum(axis=1)  # stepping out stays lockstep
        mc = {}
        for M in range(1, 9):
            p = 1.0 - (1.0 - f) ** M                          # (it, n)
            # rounds per chain and step: Geometric(p), K steps per iteration; use the
            # measured shares of each iteration for all its K steps
            R = rng.geometric(np.repeat(p[:, None, :], K, axis=1))   # (it, K, n)
            comp = stepping + n * M * R.max(axis=2).sum(axis=1)
            mc[M] = int(comp.sum())
        out["multi_candidate"] = mc
        out["multi_candidate_best"] = min(mc.items(), key=lambda kv: kv[1])
        # the rejection scheme's own need (M = 1, no waiting): mean of 1/f
        out["rejection_needed_per_step"] = float((1.0 / f).mean())
    if verbose:
        report(out)
    return out, dict(used=used_bj, used_async=used_async, lock=lock, **costs)


def report(o):
    print(f"\n{o['file']}  ({o['strategy']} counts; {o['iterations']} iterations x "
          f"{o['chains']} chains x {o['K']} inner steps)")
    print(f"  A. evaluations: needed {o['used']:,} (blackjax's chains), blackjax computes "
          f"{o['lockstep']:,} -> {o['used_frac_lockstep']:.0%} used")
    for k in LEVEL_SETS:
        print(f"     {k:12s} {LEVEL_SETS[k]}: computes {o[k]:,} -> {o[f'used_frac_{k}']:.0%} "
              f"used, {o[f'ratio_{k}']:.2f}x fewer than blackjax; whole fit "
              f"{o[f'whole_fit_{k}']:.2f}x")
    w = o["waste"]
    tot = w["total"]
    print(f"  B. lockstep waste {tot:,} = left stepping out {w['left'] / tot:.0%}, right "
          f"{w['right'] / tot:.0%}, shrinking {w['shrink'] / tot:.0%}"
          + (f"; of the needed, unused bracket ends {w['unused_ends']:,}"
             if w["unused_ends"] is not None else ""))
    print(f"  C. per chain and step: {o['evals_per_chain_step']:.2f} evaluations, "
          f"{o['shrinks_per_step']:.2f} shrinks (slowest chain {o['max_shrinks_per_step']:.1f}), "
          f"{o['expansions_per_step']:.2f} expansions (slowest left/right "
          f"{o['max_left_evals_per_step']:.1f}/{o['max_right_evals_per_step']:.1f} evaluations); "
          f"per chain over all steps {o['per_chain_total_mean']:.0f} (slowest "
          f"{o['per_chain_total_max']:.0f}); insertion mean {o['insertion_mean']:.3f}, KS p "
          f"{o['insertion_ks_p']:.2f}")
    if "multi_candidate" in o:
        mc = o["multi_candidate"]
        best = o["multi_candidate_best"]
        print(f"  D. slice share of the bracket, median {o['slice_frac_median']:.2f}; rejection "
              f"needs {o['rejection_needed_per_step']:.2f} candidates per step on average")
        print("     M candidates per round: computed " + ", ".join(
            f"M={m} {v / o['lockstep']:.2f}" for m, v in mc.items()) + " (of blackjax)")
        print(f"     best M={best[0]}: {o['lockstep'] / best[1]:.2f}x fewer than blackjax, "
              f"against {o['ratio_async_pack3']:.2f}x for the async strategy (packed)")


def plot(results, series, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nf = len(results)
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    for (o, s) in zip(results, series):
        lab = o["file"].split("_counts")[0]
        x = np.arange(len(s["lock"]))
        l, = ax[0, 0].plot(x, s["used"] / s["lock"], lw=1, label=f"{lab} blackjax")
        ax[0, 0].plot(x, s["used_async"] / s["async_pack3"], lw=1, ls="--", color=l.get_color())
    ax[0, 0].set_ylim(0, 1)
    ax[0, 0].set_xlabel("NS iteration")
    ax[0, 0].set_ylabel("evaluations needed / computed")
    ax[0, 0].set_title("share of computed evaluations a chain uses\n"
                       "solid: blackjax (lockstep); dashed: async, packed 100/50/25")
    ax[0, 0].legend(fontsize=6)
    labs = [o["file"].split("_counts")[0] for o in results]
    xx = np.arange(nf)
    names = ["lockstep", "async", "async_pack3", "async_pack4", "used"]
    for j, k in enumerate(names):
        v = [o[k] / o["iterations"] / o["chains"] / o["K"] if k != "used" else
             o["used_async"] / o["iterations"] / o["chains"] / o["K"] for o in results]
        ax[0, 1].bar(xx + (j - 2) * 0.16, v, 0.16, label={"lockstep": "blackjax",
                     "used": "needed (async)"}.get(k, k))
    ax[0, 1].set_xticks(xx)
    ax[0, 1].set_xticklabels(labs, rotation=30, fontsize=7)
    ax[0, 1].set_ylabel("evaluations computed per chain per inner step")
    ax[0, 1].legend(fontsize=7)
    ax[0, 1].set_title("evaluations computed, per scheme")
    for j, k in enumerate(["left", "right", "shrink"]):
        v = [o["waste"][k] / o["waste"]["total"] for o in results]
        ax[1, 0].bar(xx, v, 0.6, bottom=np.sum([[o["waste"][kk] / o["waste"]["total"]
                                                 for o in results]
                                                for kk in ["left", "right", "shrink"][:j]], axis=0)
                     if j else None, label=f"waiting in {k}" + (" stepping out" if j < 2 else "ing"))
    ax[1, 0].set_xticks(xx)
    ax[1, 0].set_xticklabels(labs, rotation=30, fontsize=7)
    ax[1, 0].set_ylabel("share of blackjax's wasted evaluations")
    ax[1, 0].legend(fontsize=7)
    ax[1, 0].set_title("where the lockstep waste is")
    have = [o for o in results if "multi_candidate" in o]
    for o in have:
        mc = o["multi_candidate"]
        l, = ax[1, 1].plot(list(mc), [o["lockstep"] / v for v in mc.values()], "o-",
                           label=o["file"].split("_counts")[0])
        ax[1, 1].axhline(o["ratio_async_pack3"], color=l.get_color(), ls="--")
    ax[1, 1].axhline(1, color="k", lw=0.8)
    ax[1, 1].set_xlabel("M candidates per round (plain rejection in the bracket)")
    ax[1, 1].set_ylabel("blackjax / scheme (evaluations computed)")
    ax[1, 1].set_title("plan's multi-candidate scheme (solid) vs async packed (dashed)")
    if have:
        ax[1, 1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print(f"\nplot -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--plot")
    ap.add_argument("--json")
    a = ap.parse_args()
    res = [analyse(f) for f in a.files]
    outs = [r[0] for r in res]
    if a.plot:
        plot(outs, [r[1] for r in res], a.plot)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(outs, fh, indent=1, default=str)


if __name__ == "__main__":
    main()
