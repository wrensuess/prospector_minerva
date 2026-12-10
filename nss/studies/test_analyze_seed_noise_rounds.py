"""Synthetic checks of analyze_seed_noise_rounds.py with known answers (no survey data; ~1 s).

    python studies/test_analyze_seed_noise_rounds.py   -> ends with RESULT: PASS or RESULT: FAIL (exit code 1)

Runs from any working directory.

1. pools of seeds: the corrected std over all 3-seed pools equals std/sqrt(3) (pool_std,
   pool_means) and estimates the spread of independent 3-seed pools;
2. common boundaries (common_solutions): both rounds are measured in one set of solutions; a mode
   seen only in round two is a solution for round one too; no z_spec in a solution -> the heaviest
   is followed and flagged;
3. far-seed counts (far_counts), pool flips (preferred, majority), pair disagreement
   (pair_disagree) on a hand-built toy; galaxy_rounds on the same fits in both rounds.
"""
import math
import os
import sys

import numpy as np

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import seed_noise as sn  # noqa: E402
import analyze_seed_noise_rounds as asr  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        FAILS.append(name)


def toy(rng, shares, zs, n=4000, width=0.01):
    """n draws: a narrow Gaussian in log10(1+z) around each z in zs with exact shares."""
    k = np.round(np.asarray(shares) * n).astype(int)
    k[-1] = n - k[:-1].sum()
    x = np.concatenate([np.log10(1 + z) + width * rng.standard_normal(m) for z, m in zip(zs, k)])
    return 10 ** x - 1


def fit(z, seed, logz=100.0, err=0.1):
    return dict(id='1', field='?', prior='toy', seed=seed, status='ok', logZ=logz, logZ_err=err,
                dropped=0.0, z=np.asarray(z), logm=None)


rng = np.random.default_rng(1)


# 1. pool spread: the corrected std over all 3-subsets is exactly std(ddof 1)/sqrt(3); over many toy
# galaxies of 10 seeds it estimates the spread of the mean of 3 independent seeds (sigma/sqrt(3))
w = rng.normal(0.5, 0.1, 10)
check("pool std over all 3-seed subsets == std/sqrt(3) (identity)",
      math.isclose(asr.pool_std(w, 3), np.std(w, ddof=1) / math.sqrt(3), rel_tol=1e-12))
check("pool means: C(10,3) = 120 subsets, shape kept", asr.pool_means(np.c_[w, 1 - w], 3).shape == (120, 2))
v = np.array([asr.pool_std(rng.normal(0.5, 0.1, 10), 3) ** 2 for _ in range(400)])
indep = rng.normal(0.5, 0.1, (20000, 3)).mean(1).std()
check("pool std estimates the spread of an independent 3-seed pool (3%)",
      abs(math.sqrt(v.mean()) / (0.1 / math.sqrt(3)) - 1) < 0.03 and abs(indep / (0.1 / math.sqrt(3)) - 1) < 0.03,
      f"{math.sqrt(v.mean()):.4f} vs {0.1 / math.sqrt(3):.4f} (independent pools {indep:.4f})")
check("pool std works for N = 5 seeds (10 pools) and is NaN for N = npool",
      math.isclose(asr.pool_std(w[:5], 3), np.std(w[:5], ddof=1) / math.sqrt(3), rel_tol=1e-12)
      and math.isnan(asr.pool_std(w[:3], 3)))

# 2. common boundaries: the two rounds are measured in one set of solutions
zA = [toy(rng, [p, 1 - p], [1.0, 4.0]) for p in (0.7, 0.6, 0.8)]
zB = [toy(rng, [p, 1 - p], [1.0, 4.0]) for p in (0.65, 0.75)] + [toy(rng, [0.5, 0.2, 0.3], [1.0, 4.0, 9.0])]
Cs = asr.common_solutions(zA, zB, 1.02)
Pc = Cs['P']
same = all(np.array_equal(Cs[W], np.array([np.bincount(sn.assign(z, Pc['bounds']), minlength=len(Pc['w_pooled']))
                                           / z.size for z in zz])) for W, zz in (('WA', zA), ('WB', zB)))
check("common boundaries: A and B weights both from the one pooled segmentation", same
      and Cs['WA'].shape[1] == Cs['WB'].shape[1] == len(Pc['w_pooled']))
check("common boundaries: a mode seen only in B is a solution for A too (A weight 0)",
      len(Cs['sol']) == 3 and np.allclose(Cs['WA'][:, Pc['sol'][2]], 0) and Cs['kc'] == Cs['k'] and not Cs['fallback'])
check("common boundaries: A and B identical -> identical weights",
      np.array_equal(asr.common_solutions(zA, zA)['WA'], asr.common_solutions(zA, zA)['WB']))
check("no z_spec in a solution -> heaviest followed, flagged",
      asr.common_solutions(zA, zB, 6.0)['fallback'] and asr.common_solutions(zA, zB, 6.0)['k'] == Pc['sol'][0])

# 3. far seeds and pool flips on a hand-built toy: median 0.6; deviations 0.26, 0.35, 0.55
w = np.array([0.6] * 7 + [0.86, 0.95, 0.05])
check("far seeds > 0.2 / 0.3 / 0.5 from the median: 3 / 2 / 1", asr.far_counts(w) == [3, 2, 1], f"{asr.far_counts(w)}")
W = np.c_[w, 1 - w]
sol = [0, 1]
WC = asr.pool_means(W, 3)
maj = asr.majority(asr.preferred(W, sol), sol)
fl = np.mean([p != maj for p in asr.preferred(WC, sol)])
# only pools of 0.05 with two of the seven 0.6s fall below 0.5: C(7,2) = 21 of 120
check("pool flips: 21 of 120 pools prefer the minor solution", maj == 0 and math.isclose(fl, 21 / 120), f"{fl:.4f}")
check("pair disagreement: 9 of 45 pairs", math.isclose(asr.pair_disagree(asr.preferred(W, sol)), 9 / 45))
fa = [fit(toy(rng, [p, 1 - p], [1.0, 4.0]), i) for i, p in enumerate([0.7, 0.6, 0.8, 0.65])]
g6, _ = asr.galaxy_rounds(fa, fa, 1.02, 3)
check("galaxy_rounds, same fits in both rounds: B/A = 1, shift 0, same flips",
      g6['ratio_BA'] == 1.0 and g6['shift'] == 0.0 and g6['flips_A'] == g6['flips_B'] and g6['n_pools'] == 4)

print("RESULT: " + ("PASS" if not FAILS else "FAIL"))
sys.exit(1 if FAILS else 0)
