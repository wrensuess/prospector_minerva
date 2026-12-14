"""Test of r11_fix_prototypes.py (validation study R11, fix prototypes), on the toys of
test_prior_start.py at small settings (a few CPU-minutes):

 1. variants off = run_nss_core: the base run (severe toy, prior start of 2e4 draws, async
    strategy) gives run_nss_core's logZ draws, samples and weights to every digit, with and without
    the evaluation recorder; the recorder counts evaluations (used <= computed);
 2. live counts: num_live_np equals blackjax's compute_num_live on a boosted run's finalised
    points (single toy, M = 300 -> n_live 100, num_delete 30 -> 10), whose live counts are 300..271
    within each phase-1 batch, 300..101 at the drop, 100..91 within each phase-2 batch, and
    100..1 for the final live points;
 3. boost is unbiased: single toy, 12 seeds, M = 300 -> 100 at log X = -8: |mean log Z| < 3
    standard errors and < 0.15;
 4. groups: find_groups / merge_small / pick_group on fixed numbers (gaps, merged small groups,
    interval ends at gap midpoints and at the edges of intervals already split off);
 5. the segment tree: on a plain run's points (one segment) tree_log_weights' mean log Z equals
    log_weights_fixed's within 0.02 (2000 draws each);
 6. a forced split is unbiased: single toy, 12 seeds, the live points with u0 <= 0.3 (about half)
    split off at iteration 5 into a sub-run: |mean log Z| < 3 standard errors and < 0.15, and the
    posterior weight at u0 < 0.3 is 0.5 within 0.1.

    python studies/test_r11_fix_prototypes.py
Ends RESULT: PASS or RESULT: FAIL.
"""
import contextlib
import io
import os
import sys
import time

import numpy as np

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import jax                                    # noqa: E402
import jax.numpy as jnp                       # noqa: E402
import r11_fix_prototypes as P                # noqa: E402
from blackjax.ns.base import NSInfo, StateWithLogLikelihood   # noqa: E402
from blackjax.ns.utils import compute_num_live                 # noqa: E402
from minerva_nss.fit.fit_engine import log_weights_fixed, logsumexp_np   # noqa: E402
from minerva_nss.fit.sampler import run_nss_core                         # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    if not ok:
        fails.append(name)


def unbiased(name, lz, wn=None):
    lz = np.asarray(lz)
    se = lz.std(ddof=1) / np.sqrt(lz.size)
    check(name, abs(lz.mean()) < 3 * se and abs(lz.mean()) < 0.15,
          f"mean log Z {lz.mean():+.3f} +- {se:.3f} over {lz.size} seeds (true 0)")


def main():
    t0 = time.time()
    # 1. variants off = run_nss_core
    with contextlib.redirect_stdout(io.StringIO()):
        ref = run_nss_core(P._loglike("severe")[0], P.D, 200, 20, P.NUM_INNER, 7,
                           n_prior_start=20000, keep_discards=P.KEEP_DISCARDS, strategy="async",
                           log_every=10 ** 9)
    for count in (False, True):
        r = P.run_boost("severe", 7, n_prior=20000, count=count, full=True)
        same = (np.array_equal(r["logz_draws"], ref["logz_draws"]) and
                np.array_equal(r["u"], ref["u"]) and np.array_equal(r["w"], ref["w"]) and
                r["iterations"] == ref["iterations"])
        check(f"base = run_nss_core ({'with' if count else 'without'} recorder)", same,
              f"log Z {r['logz']:.6f} vs {np.mean(ref['logz_draws']):.6f}, iterations "
              f"{r['iterations']} vs {ref['iterations']}")
    check("recorder counts", 0 < r["evals_used"] <= r["evals_computed"],
          f"used {r['evals_used']}, computed {r['evals_computed']}")

    # 2. live counts through the drop
    r = P.run_boost("single", 0, n_live=100, num_delete=10, n_prior=10000, boost_live=300,
                    boost_until_logx=-8.0, full=True)
    death, birth = r["logl_nss"], r["logl_birth"]
    order, nl = P.num_live_np(death, birth)
    srt = np.argsort(death, kind="stable")
    info = NSInfo(StateWithLogLikelihood(jnp.zeros((death.size, 1)), jnp.zeros(death.size),
                                         jnp.asarray(death[srt]), jnp.asarray(birth[srt])), None)
    bj = np.asarray(compute_num_live(info))
    check("num_live_np = blackjax compute_num_live", np.array_equal(nl, bj),
          f"{death.size} points, max |diff| {np.max(np.abs(nl - bj))}")
    n_ph1 = r["switch"]["iteration"] * 30          # phase 1: 30 deaths per iteration
    ok = (np.all((nl[:n_ph1] <= 300) & (nl[:n_ph1] > 270)) and
          np.array_equal(nl[n_ph1:n_ph1 + 200], np.arange(300, 100, -1)) and
          np.all((nl[n_ph1 + 200:-100] <= 100) & (nl[n_ph1 + 200:-100] > 90)) and
          np.array_equal(nl[-100:], np.arange(100, 0, -1)))
    check("live counts 300..271 per batch, the drop 300..101, then 100..91, last 100..1", ok,
          f"switch at iteration {r['switch']['iteration']}, log X {r['switch']['logx']:.2f}; "
          f"counts {nl[0]}, {nl[n_ph1]}..{nl[n_ph1 + 199]}, {nl[n_ph1 + 200]}, last {nl[-1]}")

    # 3. boost unbiased
    lz = [P.run_boost("single", s, n_live=100, num_delete=10, n_prior=10000, boost_live=300,
                      boost_until_logx=-8.0)["logz"] for s in range(12)]
    unbiased("boost unbiased (single toy)", lz)

    # 4. groups
    x = np.array([0.10, 0.12, 0.15, 0.20, 0.70, 0.72, 0.95])   # gaps > 0.2 x range: 2
    groups, mids = P.find_groups(x, 0.2)
    check("find_groups", [list(g) for g in groups] == [[0, 1, 2, 3], [4, 5], [6]] and
          np.allclose(mids, [0.45, 0.835]), f"{[list(g) for g in groups]}, mids {mids}")
    g2, m2 = P.merge_small(groups, mids, 2)
    check("merge_small", [sorted(g) for g in g2] == [[0, 1, 2, 3], [4, 5, 6]] and
          np.allclose(m2, [0.45]), f"{[list(g) for g in g2]}, mids {m2}")
    pg = P.pick_group(x, 3, 0.2)
    check("pick_group", sorted(pg[0]) == [4, 5, 6] and np.isclose(pg[1], 0.45) and pg[2] == 1.0,
          f"{pg}")
    pg = P.pick_group(x[:6], 3, 0.2, edges=[0.0, 1.0, 0.9, 0.97])   # (0.9, 0.97) split off
    check("pick_group edges", sorted(pg[0]) == [4, 5] and np.isclose(pg[1], 0.45) and pg[2] == 0.9,
          f"{pg}")
    check("pick_group none", P.pick_group(x[:4], 3, 0.2) is None, "one group")

    # 5. the segment tree on one plain run
    r = P.run_boost("single", 1, n_live=100, num_delete=10, n_prior=None, full=True)
    death, birth = r["logl_nss"], r["logl_birth"]
    lw_ref = log_weights_fixed(jax.random.PRNGKey(5), death, birth, shape=2000)
    seg = [dict(parent=None, frac=None, death=death, birth_all=birth,
                u=np.zeros((death.size, 1)))]
    _, _, lw, _ = P.tree_log_weights(seg, [], np.zeros(2000), np.random.default_rng(5), 2000)
    a, b = logsumexp_np(lw_ref, 0).mean(), logsumexp_np(lw, 0).mean()
    check("tree weights = log_weights_fixed (one segment)", abs(a - b) < 0.02,
          f"mean log Z {b:.4f} vs {a:.4f}")

    # 6. forced split unbiased
    lz, fr = [], []
    for s in range(12):
        r = P.run_protected("single", s, n_live=100, num_delete=10, n_prior=10000,
                            protect_live=100, force_split=(5, 0.0, 0.3), full=True)
        lz.append(r["logz"])
        fr.append(float(r["w"][r["u"][:, 0] < 0.3].sum()))
    unbiased("forced split unbiased (single toy)", lz)
    check("forced split posterior", abs(np.mean(fr) - 0.5) < 0.1,
          f"weight at u0 < 0.3: {np.mean(fr):.3f} (true 0.5)")
    print(f"{time.time() - t0:.0f} s")
    print("RESULT:", "FAIL " + ", ".join(fails) if fails else "PASS")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
