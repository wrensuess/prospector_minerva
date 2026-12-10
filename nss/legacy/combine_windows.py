"""Combine redshift-window NSS runs of one galaxy into one posterior and evidence, and compare
with free-redshift runs.

Each window run sampled the full z prior restricted to its window and renormalised, so

    Z_total = sum_w P_w Z_w,    P_w = the full z prior's mass inside the window,

with P_w from each fit's own prior (fit_config.window_prior_mass): uniform z -> the window's
fraction of the full z range; number_density -> the integral of efsps's n(z) over the table
nodes inside the window (window edges must be table nodes to tile the range exactly). The
combined posterior weights each window's samples by P_w Z_w / Z_total. Fits made before prior
files need --priors FILE (the prior they were made with).
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.special import logsumexp

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import fit_config                                                  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--id", required=True)
p.add_argument("--results", default="results")
p.add_argument("--windows", nargs="+", required=True, help="run tags of the window runs")
p.add_argument("--free", nargs="*", default=[], help="run tags of free-redshift runs")
p.add_argument("--priors", default=None, help="prior file, for window fits made before prior files")
args = p.parse_args()

edges = np.array([0.0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 10, 12, 15.1])


def zhist(z, w):
    return np.array([w[(z >= a) & (z < b)].sum() for a, b in zip(edges[:-1], edges[1:])])


rows, parts, full = [], [], None
for tag in args.windows:
    js = os.path.join(args.results, f"{args.id}_{tag}.json")
    s = json.load(open(js))
    d = np.load(os.path.join(args.results, f"{args.id}_{tag}.npz"))
    try:
        wp = fit_config.window_prior_mass(s, args.priors, what=js)
    except fit_config.PriorConfigError as e:
        raise SystemExit(f"REFUSED: {e}")
    if full is not None and wp["full"] != full:
        raise SystemExit(f"REFUSED: {js}: its full z prior {wp['full']} differs from the first "
                         f"window's {full}; windows of different priors do not combine")
    full = wp["full"]
    P = wp["P"]
    rows.append((tag, wp["lo"], wp["hi"], P, s["logZ"], s["logZ_err"], s["max_logL"],
                 s.get("model_rows_evaluated") or 0, s["wall_s"]))
    iz = list(d["names"]).index("zred")
    parts.append((d["theta"][:, iz], d["w"], s["logZ"] + np.log(P), s["logZ_err"]))
print(f"full z prior: {full}")

cover = sum(r[3] for r in rows)
logZ_terms = np.array([pt[2] for pt in parts])
logZ_tot = logsumexp(logZ_terms)
# error: propagate each window's logZ error through the sum
frac = np.exp(logZ_terms - logZ_tot)
logZ_err = float(np.sqrt(np.sum((frac * np.array([pt[3] for pt in parts])) ** 2)))

print(f"{'window':>14} {'z range':>13} {'P(window)':>10} {'logZ_w':>9} {'+-':>5} "
      f"{'log(P Z)':>9} {'share':>8} {'max logL':>9} {'rows':>10}")
for r, f in zip(rows, frac):
    tag, lo, hi, P, lz, le, ml, nr, wall = r
    print(f"{tag:>14} {lo:5.2f}-{hi:5.2f}  {P:10.4f} {lz:9.2f} {le:5.2f} {lz + np.log(P):9.2f} "
          f"{f:8.2e} {ml:9.2f} {nr:10d}")
print(f"prior mass covered by windows: {cover:.6f} (should be 1)")
print(f"COMBINED windows: logZ = {logZ_tot:.2f} +- {logZ_err:.2f}, "
      f"total model rows {sum(r[7] for r in rows)}")

zc = np.concatenate([pt[0] for pt in parts])
wc = np.concatenate([pt[1] * f for pt, f in zip(parts, frac)])
hc = zhist(zc, wc)
labels = [f"{a:g}-{b:g}" for a, b in zip(edges[:-1], edges[1:])]
print("combined p(z) by bin:", {l: f"{v:.3g}" for l, v in zip(labels, hc) if v > 1e-4})

for tag in args.free:
    fn = os.path.join(args.results, f"{args.id}_{tag}.json")
    if not os.path.exists(fn):
        print(f"[{tag}] not finished")
        continue
    s = json.load(open(fn))
    d = np.load(os.path.join(args.results, f"{args.id}_{tag}.npz"))
    iz = list(d["names"]).index("zred")
    h = zhist(d["theta"][:, iz], d["w"])
    print(f"FREE {tag}: logZ = {s['logZ']:.2f} +- {s['logZ_err']:.2f}, max logL "
          f"{s['max_logL']:.2f}, rows {s['model_rows_evaluated']}, wall {s['wall_s']:.0f} s")
    print("   p(z) by bin:", {l: f"{v:.3g}" for l, v in zip(labels, h) if v > 1e-4})
