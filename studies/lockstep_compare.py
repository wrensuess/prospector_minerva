"""Compare fits made with blackjax's own update (A) and with the async slice strategy (B,
async_update.py), galaxy by galaxy: are they the same, and how fast is each?

Fits are found as <dir>/<id>_<tag><seed>[_<band set>].json (plus _draws.npz, and _counts.npz for B):
  Mac runs (run_fits.py --strategy / lockstep_fit.py): --a DIR --a-tag bj_s --b DIR --b-tag async_s
  Blanca (lockstep_layout.sbatch): --a RUN/blackjax --a-tag seed --b RUN/async --b-tag seed
  Blanca queue workers (tasklist_layout.sbatch; `tar -xf` the shards in RUN, which gives
  RUN/<PRIOR>/<ID>_<PRIOR>_<BANDSET>_seed<S>.json): --a RUN_A/production --a-tag production_bb_mb_seed
  --b RUN_B/production --b-tag production_bb_mb_seed (the two strategies in different runs)

Per galaxy:
  1. Same seed: are A and B identical (iterations, logZ, every percentile, the draws)? If
     not, the largest differences against PRODUCTION_PLAN D9's limits (logZ 0.01 nats,
     percentiles 1% of the posterior width).
  2. Against the seed-to-seed scatter of A: logZ, the weight of the main redshift solution
     (find_solutions below, on the pooled draws of A and B), and every parameter's
     median and 16-84 width; difference of the B mean from the A mean, in units of A's seed
     scatter (the yardstick the task asks for).
  3. Convergence: rank-normalized R-hat per parameter across seeds (analyze_rhat.rhat_rank),
     median and worst, and the std of the main solution's weight, for A and B separately.
  4. Evaluations (B's counts): needed, computed by B, and what blackjax computes
     (lockstep_tools.lockstep_cost), per iteration; the ratio. Queue-worker fits keep no
     counts: then the plot's third panel shows the whole-fit time ratio of same-CPU pairs.
  5. Time (JSON): sampling (wall_s without the prior start) and the whole fit
     (process_elapsed_s). The two strategies may run in different jobs on different nodes, so
     (a) A / B paired by seed only for pairs whose fits ran on the same CPU model
     (provenance cpu_model), by CPU model; (b) unpaired, per CPU model: fits, median whole-fit
     and sampling time of A and of B, ratio of the medians; over all pairs the total core-time
     ratio sum(A whole) / sum(B whole); (c) per strategy, fits that reused an engine vs built
     one, and the median compile_s_this_fit (compile once). Meaningful on Blanca only (one
     core per fit). process_elapsed_s counts from the process start (imports, compile) for a
     one-galaxy run but from the fit's start in worker mode (process_elapsed_from): compare
     like with like.

  python studies/lockstep_compare.py --a ... --b ... [--ids 1197855 ...] [--plot out.png] [--json out.json]
--json: {"strategy_a", "strategy_b" (fit JSON settings), "timing" (section 5), "galaxies"}.
"""
import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict

import warnings

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from analyze_rhat import rhat_rank
from minerva_nss.products import posterior_store   # noqa: E402


def find_solutions(z, min_peak=0.05, depth=0.2):
    """Redshift solutions in pooled draws, as analyze_rhat.find_solutions (peaks of a
    smoothed density in log10(1+z), split where the density between two peaks falls below
    `depth` x the smaller of them) with one change: peaks lower than `min_peak` x the
    highest are ignored before looking for the minima. analyze_rhat's version compares only
    neighbouring peaks, so a small bump between two solutions (well under 1% of the draws)
    hides the gap and two clearly separate solutions come out as one."""
    x = np.log10(1 + np.asarray(z, float).ravel())
    bins = np.arange(x.min() - 0.02, x.max() + 0.025, 0.005)
    h, e = np.histogram(x, bins)
    k = np.exp(-0.5 * (np.arange(-6, 7) / 2.0) ** 2)
    s = np.convolve(h, k / k.sum(), mode="same")
    c = 0.5 * (e[1:] + e[:-1])
    peaks = [i for i in range(1, len(s) - 1) if s[i] >= s[i - 1] and s[i] > s[i + 1]]
    peaks = [i for i in peaks if s[i] >= min_peak * s.max()]
    cuts = []
    for a, b in zip(peaks[:-1], peaks[1:]):
        m = a + int(np.argmin(s[a:b + 1]))
        if s[m] < depth * min(s[a], s[b]):
            cuts.append(c[m])
    edges = np.concatenate([[-np.inf], cuts, [np.inf]])
    meds = [float(np.median(np.asarray(z).ravel()[(x >= lo) & (x < hi)]))
            for lo, hi in zip(edges[:-1], edges[1:])]
    return 10 ** edges - 1, meds


def load(d, tag, ids=None):
    """{id: {seed: dict(json, draws, names, counts)}}"""
    out = defaultdict(dict)
    for f in glob.glob(os.path.join(d, f"*_{tag}*.json")):
        m = re.match(rf"(.+)_{re.escape(tag)}(\d+)(?:_bb(?:_mb(?:_miri)?)?)?\.json$", os.path.basename(f))
        if not m or (ids and m.group(1) not in ids):
            continue
        s = json.load(open(f))
        if s.get("status") != "ok":
            print(f"  {os.path.basename(f)}: status {s.get('status')}, left out")
            continue
        stem = f[:-5]
        rec = dict(json=s)
        if os.path.exists(stem + "_draws.npz"):
            z = posterior_store.load_draws(stem + "_draws.npz")   # older files: rows as stored
            rec["draws"] = z.equal_weight_draws().astype(float)
            rec["names"] = z.names
        if os.path.exists(stem + "_counts.npz"):
            rec["counts"] = dict(np.load(stem + "_counts.npz", allow_pickle=True))
        out[m.group(1)][int(m.group(2))] = rec
    return out


def pct(s):
    return {k: np.array(v) for k, v in s["percentiles"].items()}


def sampling_s(s):
    if s.get("wall_s") is None:
        return np.nan
    return s["wall_s"] - (s.get("prior_start") or {}).get("eval_s", 0.0)


def whole_s(s):
    v = s.get("process_elapsed_s")
    return np.nan if v is None else float(v)


def cpu_of(s):
    return (s.get("provenance") or {}).get("cpu_model") or "?"


def strategy_of(s):
    """The fit's update strategy (settings.strategy; fits from before the option: blackjax,
    unless lockstep_fit.py injected one, which the JSON does not record)."""
    return (s.get("settings") or {}).get("strategy", "not recorded")


def fit_times(F):
    """per fit: (cpu model, whole-fit s, sampling s, engine reused or None, compile_s_this_fit)"""
    out = []
    for s in sorted(F):
        j = F[s]["json"]
        e = j.get("engine") or {}
        out.append((cpu_of(j), whole_s(j), sampling_s(j), e.get("reused"),
                    e.get("compile_s_this_fit")))
    return out


def galaxy(gid, A, B):
    r = dict(id=gid)
    seeds = sorted(set(A) & set(B))
    r["seeds_paired"] = seeds
    r["strategy_a"] = sorted({strategy_of(A[s]["json"]) for s in A})
    r["strategy_b"] = sorted({strategy_of(B[s]["json"]) for s in B})
    r["n_a"], r["n_b"] = len(A), len(B)
    # 1. same seed
    ident, worst_lz, worst_p, same_it = 0, 0.0, 0.0, 0
    for s in seeds:
        a, b = A[s]["json"], B[s]["json"]
        pa, pb = pct(a), pct(b)
        same_it += a["iterations"] == b["iterations"]
        dlz = abs(a["logZ"] - b["logZ"])
        dp = max(float(np.max(np.abs(pa[k] - pb[k]) / max(pa[k][2] - pa[k][0], 1e-300)))
                 for k in pa)
        same_draws = ("draws" in A[s] and "draws" in B[s]
                      and np.array_equal(A[s]["draws"], B[s]["draws"]))
        ident += (dlz == 0.0 and dp == 0.0 and same_draws)
        worst_lz, worst_p = max(worst_lz, dlz), max(worst_p, dp)
    r.update(identical=ident, same_iterations=same_it, max_dlogZ=worst_lz,
             max_dpct_over_width=worst_p,
             d9_ok=bool(worst_lz <= 0.01 and worst_p <= 0.01))
    # 2. against A's seed scatter
    la = np.array([A[s]["json"]["logZ"] for s in sorted(A)])
    lb = np.array([B[s]["json"]["logZ"] for s in sorted(B)])
    sa = la.std(ddof=1) if la.size > 1 else np.nan
    r["logZ"] = dict(a_mean=la.mean(), a_sd=sa, b_mean=lb.mean(),
                     b_sd=lb.std(ddof=1) if lb.size > 1 else np.nan,
                     diff_over_scatter=(lb.mean() - la.mean()) / sa,
                     quoted=np.mean([A[s]["json"]["logZ_err"] for s in A]))
    names = next(iter(A.values())).get("names")
    if names is not None:
        DA = np.stack([A[s]["draws"] for s in sorted(A)])
        DB = np.stack([B[s]["draws"] for s in sorted(B)])
        zc = names.index("zred")
        edges, meds = find_solutions(np.concatenate([DA[:, :, zc], DB[:, :, zc]]))
        wa = np.stack([(np.digitize(DA[i, :, zc], edges[1:-1]) == j).mean()
                       for i in range(len(DA)) for j in range(len(meds))]).reshape(len(DA), -1)
        wb = np.stack([(np.digitize(DB[i, :, zc], edges[1:-1]) == j).mean()
                       for i in range(len(DB)) for j in range(len(meds))]).reshape(len(DB), -1)
        r["solutions"] = [dict(z=m, a_mean=wa[:, j].mean(), a_sd=wa[:, j].std(ddof=1),
                               b_mean=wb[:, j].mean(), b_sd=wb[:, j].std(ddof=1))
                          for j, m in enumerate(meds)]
        # medians and widths per parameter
        med_a = np.median(DA, axis=1)
        med_b = np.median(DB, axis=1)
        q = lambda D: np.percentile(D, 84, axis=1) - np.percentile(D, 16, axis=1)
        wid_a, wid_b = q(DA), q(DB)
        dm = (med_b.mean(0) - med_a.mean(0)) / med_a.std(0, ddof=1)
        dw = (wid_b.mean(0) - wid_a.mean(0)) / wid_a.std(0, ddof=1)
        r["median_diff_over_scatter"] = dict(zip(names, dm.tolist()))
        r["width_diff_over_scatter"] = dict(zip(names, dw.tolist()))
        if np.isfinite(dm).any():                    # needs >= 2 seeds of A
            r["worst_median"] = (names[int(np.nanargmax(np.abs(dm)))],
                                 float(np.nanmax(np.abs(dm))))
            r["worst_width"] = (names[int(np.nanargmax(np.abs(dw)))],
                                float(np.nanmax(np.abs(dw))))
        # 3. R-hat
        if len(DA) >= 2 and len(DB) >= 2:
            ra = np.array([rhat_rank(list(DA[:, :, p]))[2] for p in range(DA.shape[2])])
            rb = np.array([rhat_rank(list(DB[:, :, p]))[2] for p in range(DB.shape[2])])
            r["rhat"] = dict(a_median=float(np.median(ra)), a_worst=float(ra.max()),
                             b_median=float(np.median(rb)), b_worst=float(rb.max()),
                             a_worst_param=names[int(ra.argmax())],
                             b_worst_param=names[int(rb.argmax())])
    # 4. evaluations
    cs = [B[s]["counts"] for s in sorted(B) if "counts" in B[s]]
    if cs:
        used = sum(int(c["used"].sum()) for c in cs)
        comp = sum(int(c["async_computed"].sum()) for c in cs)
        lock = sum(int(c["lockstep_cost"].sum()) for c in cs)
        it = sum(len(c["used"]) for c in cs)
        r["evals"] = dict(fits=len(cs), iterations=it, needed=used, async_computed=comp,
                          blackjax_computed=lock, used_frac_blackjax=
                          sum(int(c["used_blackjax"].sum()) for c in cs) / lock,
                          used_frac_async=used / comp, ratio=lock / comp)
    # 5. time: paired by seed (sampling ratio, whole ratio, cpu A, cpu B, sampling A, sampling B,
    # whole A, whole B), and every fit unpaired
    tr = []
    for s in seeds:
        a, b = A[s]["json"], B[s]["json"]
        sa, sb, wa, wb = sampling_s(a), sampling_s(b), whole_s(a), whole_s(b)
        tr.append((sa / sb, wa / wb, cpu_of(a), cpu_of(b), sa, sb, wa, wb))
    r["time_pairs"] = tr
    r["times_a"], r["times_b"] = fit_times(A), fit_times(B)
    return r


def report(rs):
    print("\n1. same seed: identical fits / pairs; largest |dlogZ|, largest |d percentile| / "
          "(p84 - p16); D9 limits 0.01 nats and 1%")
    sa = sorted({x for r in rs for x in r["strategy_a"]})
    sb = sorted({x for r in rs for x in r["strategy_b"]})
    print(f"   strategy (fit JSON settings): A {', '.join(sa)}; B {', '.join(sb)}")
    for r in rs:
        n = len(r["seeds_paired"])
        print(f"   {r['id']:>8s}: identical {r['identical']}/{n}, same iterations "
              f"{r['same_iterations']}/{n}; max dlogZ {r['max_dlogZ']:.2g}, max dpct "
              f"{r['max_dpct_over_width']:.2g} -> {'within D9' if r['d9_ok'] else 'OUTSIDE D9'}")
    print("\n2. B against A's seed-to-seed scatter (difference of means / A's seed sd)")
    for r in rs:
        L = r["logZ"]
        sol = "; ".join(f"z~{s['z']:.2f}: A {s['a_mean']:.3f}+-{s['a_sd']:.3f} B "
                        f"{s['b_mean']:.3f}+-{s['b_sd']:.3f}" for s in r.get("solutions", []))
        print(f"   {r['id']:>8s}: logZ A {L['a_mean']:.3f} (seed sd {L['a_sd']:.3f}, quoted "
              f"{L['quoted']:.3f}) B {L['b_mean']:.3f} (sd {L['b_sd']:.3f}) -> "
              f"{L['diff_over_scatter']:+.2f} sd; solution weights {sol}")
        if "worst_median" in r:
            print(f"   {'':8s}  worst parameter median {r['worst_median'][0]} "
                  f"{r['worst_median'][1]:.2f} sd; worst width {r['worst_width'][0]} "
                  f"{r['worst_width'][1]:.2f} sd"
                  + (f"; R-hat A median/worst {r['rhat']['a_median']:.3f}/{r['rhat']['a_worst']:.3f}"
                     f" B {r['rhat']['b_median']:.3f}/{r['rhat']['b_worst']:.3f}"
                     if "rhat" in r else ""))
    print("\n4. evaluations (B's counts): computed by blackjax / by async; share used")
    tot = defaultdict(int)
    for r in rs:
        e = r.get("evals")
        if not e:
            continue
        for k in ("needed", "async_computed", "blackjax_computed", "iterations", "fits"):
            tot[k] += e[k]
        print(f"   {r['id']:>8s}: {e['fits']} fits, {e['iterations'] / e['fits']:.0f} iterations; "
              f"blackjax {e['blackjax_computed'] / e['iterations']:,.0f} per iteration "
              f"({e['used_frac_blackjax']:.0%} used), async "
              f"{e['async_computed'] / e['iterations']:,.0f} ({e['used_frac_async']:.0%} used) "
              f"-> {e['ratio']:.2f}x fewer")
    if tot:
        print(f"   all: {tot['blackjax_computed'] / tot['async_computed']:.2f}x fewer "
              f"evaluations ({tot['fits']} fits)")
    else:
        print("   none recorded (queue-worker fits keep no evaluation counts; "
              "lockstep_fit.py runs do)")
    return timing(rs)


def _med(v):
    v = np.asarray([x for x in v if x is not None], float)
    v = v[np.isfinite(v)]
    return float(np.median(v)) if v.size else np.nan


def timing(rs):
    """Section 5 (see the module doc); returns its numbers (also stored in the --json output)."""
    out = {}
    print("\n5. time (one core per fit only on Blanca)")
    print("   (a) A / B paired by seed, only pairs whose A and B fits ran on the same CPU model")
    by, mixed = defaultdict(list), 0
    for r in rs:
        for t in r["time_pairs"]:
            if t[2] == t[3]:
                by[t[2]].append(t)
            else:
                mixed += 1
    out["paired"] = {}
    for cpu, ts in sorted(by.items()):
        a = np.array([t[0] for t in ts], float)
        b = np.array([t[1] for t in ts], float)
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        q = lambda v, p: np.percentile(v, p) if v.size else np.nan
        print(f"     {cpu}: {len(ts)} pairs; sampling A/B median {_med(a):.2f} "
              f"(16-84% {q(a, 16):.2f}-{q(a, 84):.2f}); whole fit {_med(b):.2f} "
              f"({q(b, 16):.2f}-{q(b, 84):.2f}); sampling s median A "
              f"{_med([t[4] for t in ts]):.0f} B {_med([t[5] for t in ts]):.0f}")
        out["paired"][cpu] = dict(pairs=len(ts), sampling_ratio_median=_med(a),
                                  whole_ratio_median=_med(b))
    if mixed:
        print(f"     ({mixed} pairs ran on different CPU models: left out of (a))")
    if not by:
        print("     no pair ran on the same CPU model")
    out["pairs_on_different_cpus"] = mixed
    print("   (b) unpaired, per CPU model: fits, median whole-fit and sampling time (s), A / B")
    ta = defaultdict(list)
    tb = defaultdict(list)
    for r in rs:
        for t in r["times_a"]:
            ta[t[0]].append(t)
        for t in r["times_b"]:
            tb[t[0]].append(t)
    out["unpaired"] = {}
    print(f"     {'CPU model':44s} {'n A':>4s} {'whole A':>8s} {'samp A':>7s} {'n B':>4s} "
          f"{'whole B':>8s} {'samp B':>7s}  whole A/B  samp A/B")
    for cpu in sorted(set(ta) | set(tb)):
        a, b = ta.get(cpu, []), tb.get(cpu, [])
        wa, sa = _med([t[1] for t in a]), _med([t[2] for t in a])
        wb, sb = _med([t[1] for t in b]), _med([t[2] for t in b])
        print(f"     {cpu[:44]:44s} {len(a):4d} {wa:8.0f} {sa:7.0f} {len(b):4d} {wb:8.0f} "
              f"{sb:7.0f}  {wa / wb:9.2f}  {sa / sb:8.2f}")
        out["unpaired"][cpu] = dict(n_a=len(a), whole_a=wa, sampling_a=sa, n_b=len(b),
                                    whole_b=wb, sampling_b=sb, whole_ratio=wa / wb,
                                    sampling_ratio=sa / sb)
    pairs = [t for r in rs for t in r["time_pairs"] if np.isfinite(t[6]) and np.isfinite(t[7])]
    if pairs:
        tot = sum(t[6] for t in pairs) / sum(t[7] for t in pairs)
        print(f"     all {len(pairs)} pairs (any CPU): total core time sum(A whole) / "
              f"sum(B whole) = {tot:.2f}")
        out["total_core_time_ratio"] = tot
    print("   (c) compile once: fits that reused an engine / built one; median compile_s_this_fit")
    out["engines"] = {}
    for lab, key in (("A", "times_a"), ("B", "times_b")):
        ts = [t for r in rs for t in r[key]]
        reused = sum(t[3] is True for t in ts)
        built = sum(t[3] is False for t in ts)
        unknown = len(ts) - reused - built
        cs = _med([t[4] for t in ts])
        print(f"     {lab}: {len(ts)} fits, engine reused {reused}, built {built}"
              + (f", not recorded {unknown}" if unknown else "")
              + f"; median compile_s_this_fit {cs:.1f} s")
        out["engines"][lab] = dict(fits=len(ts), reused=reused, built=built,
                                   not_recorded=unknown, compile_s_this_fit_median=cs)
    return out


def plot(rs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    labs = [r["id"] for r in rs]
    x = np.arange(len(rs))
    L = [r["logZ"] for r in rs]
    ax[0].errorbar(x - 0.1, [0] * len(rs), [l["a_sd"] for l in L], fmt="s", label="A: blackjax (seed sd)")
    ax[0].errorbar(x + 0.1, [l["b_mean"] - l["a_mean"] for l in L], [l["b_sd"] for l in L],
                   fmt="o", label="B: async, mean - A mean (seed sd)")
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(labs, rotation=30, fontsize=8)
    ax[0].set_ylabel("log Z (nats, relative to A's mean)")
    ax[0].legend(fontsize=7)
    ax[0].set_title("evidence, seed to seed")
    for i, r in enumerate(rs):
        if "median_diff_over_scatter" in r:
            v = np.array(list(r["median_diff_over_scatter"].values()))
            w = np.array(list(r["width_diff_over_scatter"].values()))
            ax[1].plot(np.full(v.size, i) - 0.1, v, "s", ms=3, color="C0",
                       label="medians" if i == 0 else None)
            ax[1].plot(np.full(w.size, i) + 0.1, w, "o", ms=3, color="C1",
                       label="16-84 widths" if i == 0 else None)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(labs, rotation=30, fontsize=8)
    ax[1].set_ylabel("(B mean - A mean) / A seed sd, per parameter")
    ax[1].legend(fontsize=7)
    ax[1].set_title("26 parameters: medians and widths")
    if not any(np.isfinite(list(r.get("median_diff_over_scatter", {}).values())).any() for r in rs):
        ax[1].text(0.5, 0.5, "one seed per galaxy: no seed-to-seed scatter\nto scale by "
                   "(same-seed agreement: section 1)", ha="center", va="center",
                   transform=ax[1].transAxes, fontsize=9)
    ev = [r.get("evals") for r in rs]
    if any(ev):
        ax[2].bar(x - 0.2, [e["blackjax_computed"] / e["iterations"] / 1e3 if e else 0 for e in ev],
                  0.4, label="blackjax computes")
        ax[2].bar(x + 0.2, [e["async_computed"] / e["iterations"] / 1e3 if e else 0 for e in ev],
                  0.4, label="async computes")
        ax[2].plot(x, [e["needed"] / e["iterations"] / 1e3 if e else 0 for e in ev], "k_",
                   ms=20, mew=2, label="needed by the chains")
        ax[2].set_xticks(x)
        ax[2].set_xticklabels(labs, rotation=30, fontsize=8)
        ax[2].set_ylabel("likelihood evaluations per NS iteration (thousands)")
        ax[2].legend(fontsize=7)
        ax[2].set_title("evaluations computed vs needed")
    else:
        # no evaluation counts (queue-worker runs): show the time ratio of each same-CPU pair
        by = defaultdict(list)
        for r in rs:
            for t in r["time_pairs"]:
                if t[2] == t[3] and np.isfinite(t[1]):
                    by[t[2]].append(t[1])
        for cpu, v in sorted(by.items()):
            ax[2].hist(v, bins=30, histtype="step", lw=1.5,
                       label=f"{cpu[:30]}: {len(v)} pairs, median {np.median(v):.2f}")
        ax[2].axvline(1, color="k", lw=0.8)
        ax[2].set_xlabel("whole-fit time A / B (same seed, same CPU model)")
        ax[2].set_ylabel("pairs")
        ax[2].legend(fontsize=7)
        ax[2].set_title("time: blackjax / async")
    if len(rs) > 40:
        for a in ax[:2]:
            a.set_xticklabels([])
            a.set_xlabel(f"{len(rs)} galaxies")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print(f"\nplot -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--a-tag", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--b-tag", required=True)
    ap.add_argument("--ids", nargs="+")
    ap.add_argument("--plot")
    ap.add_argument("--json")
    a = ap.parse_args()
    A, B = load(a.a, a.a_tag, a.ids), load(a.b, a.b_tag, a.ids)
    ids = [i for i in (a.ids or sorted(set(A) | set(B))) if i in A and i in B]
    rs = [galaxy(i, A[i], B[i]) for i in ids]
    tim = report(rs)
    if a.plot:
        plot(rs, a.plot)
    if a.json:
        out = dict(strategy_a=sorted({x for r in rs for x in r["strategy_a"]}),
                   strategy_b=sorted({x for r in rs for x in r["strategy_b"]}),
                   timing=tim, galaxies=rs)
        with open(a.json, "w") as fh:
            json.dump(out, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist")
                      else float(o) if isinstance(o, np.floating) else str(o))


if __name__ == "__main__":
    main()
