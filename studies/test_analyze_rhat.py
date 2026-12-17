"""Tests of analyze_rhat.py's redshift solutions (find_solutions, solution_report), on toys with
known answers (no fits, no survey data; seconds).

    python studies/test_analyze_rhat.py      -> ends RESULT: PASS or RESULT: FAIL

 1. Two narrow solutions (z 1 and 3, 55% and 40%) with 5% of the draws spread thinly between
    them: two solutions, medians 1 and 3, the edge between them. (A finder that compares only
    neighbouring peaks joins them: the small peaks of the thin spread are each too close to
    their neighbours to be split from them.)
 2. One solution; three solutions (z 0.3, 2.5, 7): their number and medians.
 3. solution_report on 12 fits, each with its own share of the z = 1 solution: each fit's
    weights are its own shares, and every fit's weights add up to 1.
 4. find_solutions gives the solutions of the products' finder (posterior_store.solution_table).
"""
import contextlib
import io
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import analyze_rhat as AR
from minerva_nss.products.posterior_store import solution_table

FAILS = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        FAILS.append(name)


def draws(rng, shares, zs, n, width=0.01, spread=None):
    """n redshifts: narrow solutions (width in log10(1 + z)) with these shares, plus a share
    `spread` = (share, z_lo, z_hi) spread uniformly in log10(1 + z)."""
    parts = []
    k = np.round(np.asarray(shares) * n).astype(int)
    if spread is not None:
        ks = n - k.sum()
        parts.append(rng.uniform(np.log10(1 + spread[1]), np.log10(1 + spread[2]), ks))
    else:
        k[-1] = n - k[:-1].sum()
    parts += [np.log10(1 + z) + width * rng.standard_normal(m) for z, m in zip(zs, k)]
    return 10 ** rng.permutation(np.concatenate(parts)) - 1


def main():
    rng = np.random.default_rng(0)
    print("1. two narrow solutions with a thin spread between them")
    z = draws(rng, [0.55, 0.40], [1.0, 3.0], 40000, spread=(0.05, 1.0, 3.0))
    edges, meds = AR.find_solutions(z)
    check("two solutions at z 1 and 3, the edge between them",
          len(meds) == 2 and abs(meds[0] - 1.0) < 0.05 and abs(meds[1] - 3.0) < 0.1
          and 1.1 < edges[1] < 2.9, f"medians {np.round(meds, 3)}, edges {np.round(edges, 3)}")

    print("2. one and three solutions")
    _, m1 = AR.find_solutions(draws(rng, [1.0], [2.0], 20000, width=0.03))
    check("one solution", len(m1) == 1 and abs(m1[0] - 2.0) < 0.05, f"{np.round(m1, 3)}")
    _, m3 = AR.find_solutions(draws(rng, [0.5, 0.3, 0.2], [0.3, 2.5, 7.0], 30000))
    check("three solutions", len(m3) == 3 and np.allclose(m3, [0.3, 2.5, 7.0], rtol=0.03),
          f"{np.round(m3, 3)}")

    print("3. solution_report: per-fit weights")
    shares = np.linspace(0.3, 0.9, 12)
    D = np.stack([draws(rng, [p, 1 - p], [1.0, 3.0], 2000) for p in shares])[:, :, None]
    with contextlib.redirect_stdout(io.StringIO()):
        sols, W = AR.solution_report(D, ["zred"])
    check("each fit's weights are its own shares; they add up to 1",
          W.shape == (12, 2) and np.allclose(W[:, 0], shares, atol=1e-3)
          and np.allclose(W.sum(1), 1.0), f"worst {np.abs(W[:, 0] - shares).max():.1e}")

    print("4. the products' finder")
    rows = sorted(solution_table(z)["solutions"], key=lambda r: r["z_median"])
    check("find_solutions == posterior_store.solution_table",
          meds == [r["z_median"] for r in rows] and list(edges[1:-1]) == [r["z_hi"] for r in rows[:-1]])

    print("RESULT: " + ("PASS" if not FAILS else f"FAIL ({', '.join(FAILS)})"))


if __name__ == "__main__":
    main()
