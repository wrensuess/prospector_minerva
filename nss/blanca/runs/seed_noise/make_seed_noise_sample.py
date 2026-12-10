"""Sample and task list for the seed-noise run: production NSS fits repeated with seeds 0-9 on
spec-z galaxies whose Z1 fit (seed 0, no MIRI) has two redshift solutions, to measure how much
the split of weight between the solutions changes from seed to seed.

Inputs (all private, read only; give them on the command line):
  --z1          the Z1 per-galaxy table (assess_z1.py output z1_per_galaxy.csv)
  --bench       the benchmark sample (benchmark_sample.csv: use_phot, snr_tot, catalog_file, ...)
  --dropped     z1_dropped.csv: share of the posterior the Z1 fit's stored draws leave out
  --catalog-dir folder holding the benchmark catalogues minerva_<field>_benchmark.fits
Outputs:
  --out-csv     the private per-galaxy table (one row per galaxy)
  --tasks       the public task list (default seed_noise_tasks.txt next to this script), one
                line per fit: CATALOG ID production SEED, sorted by
                (catalogue, seed, id) so each array element of tasklist_layout.sbatch sees mostly
                one catalogue (the fitter reuses its compiled engine within one band list).
                Catalogue names are relative to nss_test/, as in the other task lists.

Solutions are those of assess_z1.py: peaks in log10(1 + z) at least dz/(1+z) = 0.15 apart,
solutions under 2% not counted, sol1 = heaviest, sol2 = next.

Selection
  pool      Z1 galaxies with the benchmark clean flag (clean_flags in the Z1 table; the coverage
            cut cov_ok is NOT required, high-z galaxies are scarce), use_phot == 1, nm_status ok,
            spec_suspect != 1.
  main      n_sol >= 2, sol2_w >= 0.05, p_true >= 0.02, in z_spec bins with a target each; within
            a bin the picks go round-robin over the cells S/N (snr_tot < 20, 20-50, >= 50) x
            minor weight (sol2_w 0.05-0.2, >= 0.2), at random within a cell, empty cells skipped,
            until the target is met or the bin runs out. Galaxies whose stored draws drop a share
            of the posterior are NOT excluded; dropped is recorded.
  named     always included (stratum named; in_main marks those also picked as main, which then
            count towards their bin's target). A named galaxy outside the pool is reported and
            kept if it is in the Z1 table with use_phot 1 and nm_status ok.
  control   weak second solution (n_sol >= 2, 0.02 <= sol2_w < 0.05) and single solution
            (n_sol == 1, snr_tot < 50), each spread round-robin over z_spec bins [1.5, 3),
            [3, 5.5), [5.5, 9), at random within a bin.
All random picks use one numpy default_rng (seed --seed) in a fixed order on tables sorted by
(field, id), so the outputs are the same every run.

Cost printed: fits x --core-hours-per-fit (0.115: Z1's charged 0.14 core-hours per production
fit x 0.83 for queue-worker speed), and ceil(fits / CHUNK) array elements of 21 cores each.

Example (shown from the repository root; any working directory works, and the task list is
written next to this script unless --tasks says otherwise):
  python nss/blanca/runs/seed_noise/make_seed_noise_sample.py \\
      --z1 <private>/z1_per_galaxy.csv --bench <private>/benchmark_sample.csv \\
      --dropped <private>/z1_dropped.csv --catalog-dir <private>/ \\
      --out-csv <private>/seed_noise/sample.csv
"""
import argparse
import math
import os
import sys

import numpy as np
import pandas as pd
from astropy.io import fits

NAMED_DEFAULT = ("COSMOS:2264892,"
                 "COSMOS:2164565,COSMOS:2187194,COSMOS:2075640,COSMOS:2128029,COSMOS:2143210,"
                 "COSMOS:2316363,EGS:3285197,EGS:3428557,"
                 "UDS:1113827,UDS:1146183,UDS:1114049,UDS:1110035,UDS:1233837")

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--z1", required=True)
ap.add_argument("--bench", required=True)
ap.add_argument("--dropped", required=True)
ap.add_argument("--catalog-dir", required=True)
ap.add_argument("--out-csv", required=True)
HERE = os.path.dirname(os.path.abspath(__file__))
ap.add_argument("--tasks", default=os.path.join(HERE, "seed_noise_tasks.txt"))
ap.add_argument("--prior", default="production")
ap.add_argument("--n-seeds", type=int, default=10)
ap.add_argument("--seed", type=int, default=20261208, help="random seed of the selection")
ap.add_argument("--zedges", default="0,1.5,3,4,5.5,7,9,11", help="main z_spec bin lower edges")
ap.add_argument("--targets", default="10,14,12,14,16,20,all,all", help="per main bin")
ap.add_argument("--sol2-min", type=float, default=0.05)
ap.add_argument("--ptrue-min", type=float, default=0.02)
ap.add_argument("--snr-edges", default="20,50")
ap.add_argument("--w-split", type=float, default=0.2)
ap.add_argument("--named", default=NAMED_DEFAULT, help="FIELD:ID,...")
ap.add_argument("--weak-range", default="0.02,0.05")
ap.add_argument("--n-weak", type=int, default=10)
ap.add_argument("--n-single", type=int, default=10)
ap.add_argument("--single-snr-max", type=float, default=50.0)
ap.add_argument("--control-zedges", default="1.5,3,5.5,9")
ap.add_argument("--core-hours-per-fit", type=float, default=0.115)
ap.add_argument("--chunk", type=int, default=50)
ap.add_argument("--cores-per-element", type=int, default=21)
a = ap.parse_args()

zedges = [float(v) for v in a.zedges.split(",")] + [np.inf]
zlabels = [f"{lo:g}-{hi:g}" if np.isfinite(hi) else f">={lo:g}" for lo, hi in zip(zedges[:-1], zedges[1:])]
targets = [None if t.strip() == "all" else int(t) for t in a.targets.split(",")]
assert len(targets) == len(zlabels), "one target per z bin"
snr_edges = [float(v) for v in a.snr_edges.split(",")]
weak_lo, weak_hi = (float(v) for v in a.weak_range.split(","))
czedges = [float(v) for v in a.control_zedges.split(",")]
named = [(f.strip(), int(i)) for f, i in (s.split(":") for s in a.named.split(","))]
rng = np.random.default_rng(a.seed)
KEY = ["field", "id"]

# ---- inputs
z1 = pd.read_csv(a.z1, low_memory=False)
bench = pd.read_csv(a.bench, low_memory=False)
drop = pd.read_csv(a.dropped)
for t in (z1, bench, drop):
    assert not t.duplicated(KEY).any(), "duplicate (field, id)"
B = ["use_phot", "snr_tot", "catalog_file", "spec_suspect", "clean"]
g = z1.drop(columns=[c for c in B if c in z1.columns and c != "clean"]).merge(
    bench[KEY + B].rename(columns={"clean": "clean_bench"}), on=KEY, how="left", validate="1:1")
g = g.merge(drop[KEY + ["dropped"]], on=KEY, how="left", validate="1:1")
assert g.use_phot.notna().all(), "Z1 galaxy missing from the benchmark sample"
clean_flag = g.clean_flags if "clean_flags" in g.columns else g.clean_bench
assert (clean_flag.astype(bool) == g.clean_bench.astype(bool)).all(), "clean flag differs"
g["clean_flag"] = clean_flag.astype(bool)
g = g.sort_values(KEY).reset_index(drop=True)
g["zbin_i"] = np.searchsorted(zedges, g.z_spec.values, side="right") - 1
g["zbin"] = [zlabels[k] if 0 <= k < len(zlabels) else "" for k in g.zbin_i]
g["snr_cell"] = np.searchsorted(snr_edges, g.snr_tot.values, side="right")      # 0, 1, 2
g["w_cell"] = (g.nm_sol2_w >= a.w_split).astype(int)                             # 0, 1
snr_names = [f"S/N<{snr_edges[0]:g}"] + [f"{lo:g}-{hi:g}" for lo, hi in zip(snr_edges[:-1], snr_edges[1:])] \
    + [f">={snr_edges[-1]:g}"]
w_names = [f"w2 {a.sol2_min:g}-{a.w_split:g}", f"w2>={a.w_split:g}"]

ok = (g.use_phot == 1) & (g.nm_status == "ok")
pool = g[ok & g.clean_flag & (g.spec_suspect != 1)]
print(f"# Z1 {len(g)} galaxies; use_phot 1 & nm_status ok {int(ok.sum())}; pool (clean flag, "
      f"not spec_suspect) {len(pool)}")


def round_robin(groups, n):
    """groups: list of DataFrames (fixed order). Shuffle each, then take one per non-empty group in
    turn until n are taken (n None = all) or all are exhausted. Returns the list of index labels."""
    queues = [list(df.index[rng.permutation(len(df))]) for df in groups]
    out = []
    while (n is None or len(out) < n) and any(queues):
        for q in queues:
            if q and (n is None or len(out) < n):
                out.append(q.pop(0))
    return out


# ---- 1. main two-solution sample
main_ok = pool[(pool.nm_n_sol >= 2) & (pool.nm_sol2_w >= a.sol2_min) & (pool.nm_p_true >= a.ptrue_min)]
main_idx, shortfall = [], []
for k, lab in enumerate(zlabels):
    b = main_ok[main_ok.zbin_i == k]
    cells = [b[(b.snr_cell == s) & (b.w_cell == w)] for s in range(3) for w in range(2)]
    pick = round_robin(cells, targets[k])
    main_idx += pick
    if targets[k] is not None and len(pick) < targets[k]:
        shortfall.append(f"main bin {lab}: {len(pick)} of {targets[k]} (bin exhausted)")

sel = pd.DataFrame(index=pd.Index([], dtype=int))
rows = {i: "main" for i in main_idx}
in_main = {i: True for i in main_idx}

# ---- 2. named galaxies
loud = []
for f, i in named:
    m = g[(g.field == f) & (g.id == i)]
    if len(m) == 0:
        loud.append(f"NAMED {f} {i}: NOT in the Z1 table -- left out")
        continue
    ix = m.index[0]
    if ix not in pool.index:
        why = []
        if not ok[ix]:
            why.append("use_phot != 1 or nm_status != ok")
        if not g.clean_flag[ix]:
            why.append("not clean")
        if g.spec_suspect[ix] == 1:
            why.append("spec_suspect")
        if not ok[ix]:
            loud.append(f"NAMED {f} {i}: not in the pool ({', '.join(why)}) -- left out")
            continue
        loud.append(f"NAMED {f} {i}: not in the pool ({', '.join(why)}) -- included anyway")
    rows[ix] = "named"
    in_main.setdefault(ix, False)

# ---- 3. controls (never a galaxy already selected)
rest = pool[~pool.index.isin(list(rows))]
cz = np.searchsorted(czedges, rest.z_spec.values, side="right") - 1
weak = rest[(rest.nm_n_sol >= 2) & (rest.nm_sol2_w >= weak_lo) & (rest.nm_sol2_w < weak_hi)]
single = rest[(rest.nm_n_sol == 1) & (rest.snr_tot < a.single_snr_max)]
for name, df, n in (("weak 2nd sol", weak, a.n_weak), ("single sol", single, a.n_single)):
    czb = np.searchsorted(czedges, df.z_spec.values, side="right") - 1
    pick = round_robin([df[czb == k] for k in range(len(czedges) - 1)], n)
    if len(pick) < n:
        shortfall.append(f"control {name}: {len(pick)} of {n}")
    for ix in pick:
        rows[ix] = "control"
        in_main[ix] = False
    print(f"# control {name}: {len(pick)} picked from {len(df)} in z_spec "
          f"{czedges[0]:g}-{czedges[-1]:g} (per control bin: "
          f"{', '.join(str(int((czb[np.isin(df.index, pick)] == k).sum())) for k in range(len(czedges) - 1))})")

sel = g.loc[sorted(rows)].copy()
sel["stratum"] = [rows[i] for i in sel.index]
sel["in_main"] = [in_main[i] for i in sel.index]
sel["control_kind"] = np.where(sel.stratum != "control", "",
                               np.where(sel.nm_n_sol >= 2, "weak_sol2", "single_sol"))
sel["z1_outlier"] = (sel.nm_z50 - sel.z_spec).abs() / (1 + sel.z_spec) > 0.15
sel["sep"] = np.abs(np.log10((1 + sel.nm_sol1_z) / (1 + sel.nm_sol2_z)))
sel = sel.sort_values(KEY).reset_index(drop=True)

# ---- check every galaxy in its catalogue, with use_phot 1 there
cat_ids = {}
for cf in sorted(sel.catalog_file.unique()):
    d = fits.open(os.path.join(a.catalog_dir, cf))[1].data
    cat_ids[cf] = dict(zip(np.asarray(d["id"]).astype(int), np.asarray(d["use_phot"]).astype(int)))
bad = [(r.catalog_file, r.id) for r in sel.itertuples() if cat_ids[r.catalog_file].get(int(r.id)) != 1]
if bad:
    raise SystemExit(f"not in catalogue or use_phot != 1 there: {bad}")
assert (sel.use_phot == 1).all()
assert not sel.duplicated(KEY).any() and not sel.duplicated(["catalog_file", "id"]).any()

# ---- outputs
cols = ["field", "id", "catalog_file", "z_spec", "zbin", "stratum", "in_main", "control_kind",
        "snr_tot", "mag444", "nm_sol1_z", "nm_sol1_w", "nm_sol2_z", "nm_sol2_w", "nm_p_true",
        "nm_z50", "z1_outlier", "dropped", "sep", "half"]
os.makedirs(os.path.dirname(os.path.abspath(a.out_csv)), exist_ok=True)
sel[cols].to_csv(a.out_csv, index=False, float_format="%.6g")
seeds = list(range(a.n_seeds))
tasks = sorted(((r.catalog_file, s, int(r.id)) for r in sel.itertuples() for s in seeds))
with open(a.tasks, "w") as fh:
    for cf, s, i in tasks:
        fh.write(f"{cf} {i} {a.prior} {s}\n")

# verify the task list as written
lines = [ln.split() for ln in open(a.tasks).read().splitlines()]
assert len(lines) == len(sel) * a.n_seeds, "line count"
assert len({tuple(ln) for ln in lines}) == len(lines), "duplicate lines"
per = pd.DataFrame(lines, columns=["cat", "id", "prior", "seed"])
assert (per.groupby(["cat", "id"]).seed.apply(lambda s: sorted(map(int, s)) == seeds)).all(), "seeds"
assert all(cat_ids[c].get(int(i)) == 1 for c, i in zip(per.cat, per.id)), "catalogue"

# ---- report
pd.set_option("display.width", 200)
print("\n# pool and main-eligible galaxies per z_spec bin")
print(pd.DataFrame({"pool": pool.groupby("zbin").size(),
                    "main_eligible": main_ok.groupby("zbin").size()}).reindex(zlabels).fillna(0).astype(int)
      .assign(target=[t if t is not None else "all" for t in targets]).to_string())
print("\n# picks per z_spec bin x stratum (main = main only; named_in_main = named galaxies that are "
      "also main picks and count towards the bin target)")
tab = pd.crosstab(sel.zbin, sel.stratum).reindex(zlabels).fillna(0).astype(int)
tab["named_in_main"] = sel[(sel.stratum == "named") & sel.in_main].groupby("zbin").size() \
    .reindex(zlabels).fillna(0).astype(int)
tab.loc["total"] = tab.sum()
print(tab.to_string())
mm = sel[sel.in_main]
print("\n# main sample (incl. named picked as main): S/N x minor-weight cells per z_spec bin")
snr_c = pd.Categorical(np.array(snr_names)[np.searchsorted(snr_edges, mm.snr_tot.values, side="right")],
                       categories=snr_names, ordered=True)
w_c = pd.Categorical(np.where(mm.nm_sol2_w >= a.w_split, w_names[1], w_names[0]),
                     categories=w_names, ordered=True)
cell = pd.crosstab(mm.zbin.values, [snr_c, w_c], rownames=["zbin"], colnames=["S/N", "minor w"],
                   dropna=False).reindex(zlabels).fillna(0).astype(int)
print(cell.to_string())
print("\n# galaxies whose Z1 stored draws drop > 1% of the posterior, per z_spec bin")
dr = pd.DataFrame({"n": sel.groupby("zbin").size(),
                   "dropped>1%": sel[sel.dropped > 0.01].groupby("zbin").size(),
                   "main_dropped>1%": mm[mm.dropped > 0.01].groupby("zbin").size()}) \
    .reindex(zlabels).fillna(0).astype(int)
dr.loc["total"] = dr.sum()
print(dr.to_string())
if sel.dropped.isna().any():
    print(f"# WARNING: {int(sel.dropped.isna().sum())} galaxies with no dropped value")
nf = len(tasks)
print(f"\n# total {len(sel)} galaxies ({int(sel.in_main.sum())} main, "
      f"{int((sel.stratum == 'named').sum())} named, {int((sel.stratum == 'control').sum())} control); "
      f"z1_outlier {int(sel.z1_outlier.sum())}")
print(f"# fits {nf} = {len(sel)} x {a.n_seeds} seeds; cost {nf * a.core_hours_per_fit:.0f} core-hours "
      f"({a.core_hours_per_fit} per fit); {math.ceil(nf / a.chunk)} array elements at CHUNK {a.chunk}, "
      f"{a.cores_per_element} cores each")
print(f"# per catalogue: " + ", ".join(f"{c} {n // a.n_seeds}" for c, n in per.cat.value_counts().sort_index().items()))
for s in loud + shortfall:
    print("# !!! " + s)
print(f"# wrote {a.out_csv} and {a.tasks}")
