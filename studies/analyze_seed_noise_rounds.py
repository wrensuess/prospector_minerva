"""Two seed-repeat rounds of the same galaxies compared: does a larger n_live (round two), or
pooling several seeds of the production setting (round one), make the split of posterior weight
between redshift solutions less seed-dependent? Public: no survey paths or galaxy data live here;
callers pass the two runs, the sample table and the galaxy list.

    python studies/analyze_seed_noise_rounds.py --round1 RUN1/shards --round2 RUN2/shards --sample sample.csv \\
        --out DIR [--galaxies CSV] [--tag production] [--seeds1 0-9] [--seeds2 0-9] [--npool 3] \\
        [--nboot 2000] [--a 0.28] [--focus 2187194]
    (--round1-folder / --round2-folder DIR instead for the per-file layout
     <DIR>/<ID>_<TAG>_seed<S>.json + _draws.npz)

Inputs
  --sample CSV    one row per galaxy: id, z_spec (needed); field, snr_tot optional. z_spec is
                  always taken from here (the fit JSON's photometry.z_spec is a catalogue column
                  that is -99 or -1 for many galaxies).
  --galaxies CSV  the galaxies to compare (columns id [, field]); default: every sample galaxy
                  that has all its round-two seeds ok.

Three configurations per galaxy
  A  round-one single seeds (one fit each);
  B  round-two single seeds;
  C  pools of --npool round-one seeds: every --npool-subset of the A seeds, its draws concatenated.
     A pool's solution weight is the mean of its seeds' weights (equal draw counts), its log Z the
     mean of its seeds' log Z.

Definitions (solutions, pooled boundaries, correct solution, outlier, preferred solution, majority
tie rule): seed_noise.py module docstring. Here, in addition:
  common boundaries  the pooled-solution finder runs on the draws of ALL A and B seeds together,
           so both rounds are measured in the same solutions with the same boundaries.
  weight   of a fit: the fraction of its draws in the correct solution (the pooled solution
           containing z_spec); where z_spec lies in no solution, the heaviest pooled solution
           instead (marked * and listed). minor weight = 1 - weight of the heaviest pooled solution.
  std A, std B  std (ddof 1) of the weight over the seeds of the round.
  std C    (i) model: std A / sqrt(npool), the spread of the mean of npool independent seeds;
           (ii) empirical: the std (ddof 0) over all C(N, npool) pool means, times the
           finite-population correction sqrt(N / (N - npool)) for drawing the pools from the same N
           seeds. For a full enumeration this is EXACTLY std A / sqrt(npool) (an identity of
           sampling without replacement), so (ii) adds no information on the spread; the pool means
           are still what the flip and far-seed counts of C use. (The factor sqrt((N-1)/(N-npool))
           on the same ddof-0 std gives the ddof-0 single-seed std / sqrt(npool), a factor
           sqrt((N-1)/N) lower: 0.95 at N 10.)
  criterion  std <= 0.10 (seed_noise.CRIT_STD); model yardstick a sqrt(p (1 - p)) with a = --a
           (0.28, the bright-galaxy value), p = the round-one mean weight.
  mean shift  (mean B - mean A) / sqrt(std A^2 / n_A + std B^2 / n_B): does n_live change the
           split itself (e.g. a solution under-represented at the lower n_live)?
  flips    majority = the most common preferred solution over all A and B seeds. Per round: seeds
           whose preferred solution differs from it, and the fraction of seed pairs that disagree;
           for C: the fraction of pools whose preferred solution (from the pool-mean weights)
           differs from it.
  far seeds  seeds whose weight lies more than 0.2 / 0.3 / 0.5 from the median weight of their
           own round; for C the same on the pool means.
  log Z    R = std(log Z) / mean quoted logZ_err per round; shift (mean B - mean A) /
           sqrt(std A^2 / n_A + std B^2 / n_B) (log Z of a fit does not depend on n_live in
           expectation); C: the std of the pool means (as std C (ii)).
  outliers z50 (median of a fit's draws) with |z50 - z_spec| / (1 + z_spec) > 0.15.
  cost     wall_s, process_elapsed_s, iterations, n_dead, peak_memory_mb of each fit JSON.

Outputs in --out: numbers.txt (sections a-f), rounds_galaxies.csv (one row per galaxy),
rounds_fits.csv (one row per fit), rounds_std.png, rounds_strips.png, rounds_focus.png,
rounds_cost.png.
"""
import argparse
import itertools
import math
import os
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import seed_noise as sn  # noqa: E402
import photoz_metrics as pm  # noqa: E402
import analyze_seed_noise as asn  # noqa: E402   (Say, fnum, parse_seeds, shard_states, load_sample, plot helpers)

A_BRIGHT = 0.28
FAR = (0.2, 0.3, 0.5)
HI_BINS = (('7-9', 7.0, 9.0), ('9-11', 9.0, 11.0), ('>11', 11.0, np.inf))
FOCUS = '2187194'
NLIVE_SCALE = 1 / math.sqrt(2)      # expected std B / std A if the noise scales as 1/sqrt(n_live), n_live 1000 -> 2000
BLUE, ORANGE, AQUA, VIOLET, RED = sn.COLORS
GREY, INK = asn.GREY, asn.INK
fnum = asn.fnum


# ============================================================================ pure helpers (tested)
def pool_means(W, npool):
    """Means over every npool-subset of the rows of W ((N,) or (N, K)): (C(N, npool),) or (M, K)."""
    W = np.asarray(W, float)
    idx = np.array(list(itertools.combinations(range(len(W)), npool)), int)
    return W[idx].mean(1)


def pool_std(w, npool):
    """Spread of the mean of npool independent seeds, from all npool-subsets of the N seeds w:
    std (ddof 0) of the subset means times sqrt(N / (N - npool)) (= std(w, ddof=1) / sqrt(npool)
    exactly). NaN if N <= npool or N < 2."""
    w = np.asarray(w, float)
    N = w.size
    if N <= npool or N < 2:
        return np.nan
    return float(np.std(pool_means(w, npool)) * math.sqrt(N / (N - npool)))


def far_counts(w, th=FAR):
    """Number of values more than each threshold away from the median of w."""
    w = np.asarray(w, float)
    d = np.abs(w - np.median(w))
    return [int((d > t).sum()) for t in th]


def preferred(W, sol):
    """Heaviest counted solution per row of W (n, K)."""
    W = np.atleast_2d(W)
    return [max(sol, key=lambda k: W[i, k]) if sol else -1 for i in range(len(W))]


def majority(pref, sol):
    """Most common preferred solution; ties: the heaviest pooled solution (as seed_noise.seedset)."""
    cnt = Counter(pref)
    top = max(cnt.values())
    tied = [k for k in cnt if cnt[k] == top]
    return sol[0] if (sol and sol[0] in tied) else min(tied, key=lambda k: sol.index(k) if k in sol else 99)


def pair_disagree(pref):
    n = len(pref)
    npair = n * (n - 1) // 2
    return sum(pref[i] != pref[j] for i in range(n) for j in range(i + 1, n)) / npair if npair else np.nan


def common_solutions(zA, zB, z_spec=np.nan):
    """Pooled solutions from the draws of all A and B fits together (one set of boundaries for both
    rounds). Returns dict(P, sol, WA (n_A, K), WB (n_B, K), k = the solution followed (correct, else
    the heaviest), kc = correct or None, fallback = z_spec in no solution)."""
    zA, zB = list(zA), list(zB)
    P = sn.pooled_solutions(zA + zB)
    sol = P['sol']
    kc = sn.correct_segment(P, z_spec)
    k = kc if kc is not None else (sol[0] if sol else 0)
    return dict(P=P, sol=sol, WA=P['W'][:len(zA)], WB=P['W'][len(zA):], k=k, kc=kc, fallback=kc is None)


def _fk(t, rnd):
    """Column name of a far-seed count: far20_A = round-A seeds more than 0.20 from the median."""
    return f'far{int(round(100 * t))}_{rnd}'


def _std(x):
    x = np.asarray(x, float)
    return float(np.std(x, ddof=1)) if x.size > 1 else np.nan


def _shift(a, b):
    """(mean b - mean a) in units of the standard error of the difference (0 if both are identical)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b.mean() - a.mean()
    se = math.sqrt(_std(a) ** 2 / a.size + _std(b) ** 2 / b.size) if (a.size > 1 and b.size > 1) else np.nan
    if se > 0:
        return float(d / se)
    return 0.0 if d == 0 else np.nan


# ============================================================================ per galaxy
def galaxy_rounds(fA, fB, z_spec, npool, a=A_BRIGHT):
    """All per-galaxy numbers of the two rounds. Returns (row dict, extra dict)."""
    zs = z_spec if (z_spec is not None and np.isfinite(z_spec) and z_spec > 0) else np.nan
    C = common_solutions([f['z'] for f in fA], [f['z'] for f in fB], zs)
    P, sol, k = C['P'], C['sol'], C['k']
    WA, WB = C['WA'], C['WB']
    nA, nB = len(fA), len(fB)
    wA, wB = WA[:, k], WB[:, k]
    WC = pool_means(WA, npool) if nA >= npool else np.zeros((0, WA.shape[1]))
    wC = WC[:, k]
    sA, sB = _std(wA), _std(wB)
    sCm = sA / math.sqrt(npool) if np.isfinite(sA) else np.nan
    sCe = pool_std(wA, npool)
    pA = float(wA.mean())
    model = a * math.sqrt(max(pA * (1 - pA), 0))
    prefA, prefB, prefC = preferred(WA, sol), preferred(WB, sol), preferred(WC, sol) if len(WC) else []
    major = majority(prefA + prefB, sol)
    lzA, lzB = np.array([f['logZ'] for f in fA]), np.array([f['logZ'] for f in fB])
    leA, leB = np.array([f['logZ_err'] for f in fA]), np.array([f['logZ_err'] for f in fB])
    z50A, z50B = np.array([np.median(f['z']) for f in fA]), np.array([np.median(f['z']) for f in fB])
    outA = np.array([sn.is_outlier(v, zs) for v in z50A])
    outB = np.array([sn.is_outlier(v, zs) for v in z50B])
    farA, farB = far_counts(wA), far_counts(wB)
    farC = far_counts(wC) if wC.size else [0] * len(FAR)
    top = sol[0] if sol else k
    cost = {}
    for key in sn.COST_KEYS:
        ca = np.array([f.get(key, np.nan) for f in fA], float)
        cb = np.array([f.get(key, np.nan) for f in fB], float)
        ma = np.nanmedian(ca) if np.isfinite(ca).any() else np.nan
        mb = np.nanmedian(cb) if np.isfinite(cb).any() else np.nan
        cost[f'{key}_A_med'], cost[f'{key}_B_med'] = ma, mb
        cost[f'{key}_ratio'] = mb / ma if (np.isfinite(ma) and ma > 0) else np.nan
    g = dict(field=fA[0]['field'], id=fA[0]['id'], z_spec=zs, n_A=nA, n_B=nB, n_pools=len(wC),
             seeds_A=' '.join(str(f['seed']) for f in fA), seeds_B=' '.join(str(f['seed']) for f in fB),
             n_sol=len(sol), sol_z=' '.join(f'{P["zmed"][j]:.3f}' for j in sol),
             sol_w=' '.join(f'{P["w_pooled"][j]:.3f}' for j in sol),
             z_sol=float(P['zmed'][k]), fallback=C['fallback'], rank=(sol.index(k) + 1) if k in sol else 0,
             mean_A=pA, mean_B=float(wB.mean()), mean_C=float(wC.mean()) if wC.size else np.nan,
             std_A=sA, std_B=sB, std_C_model=sCm, std_C_emp=sCe,
             ratio_BA=sB / sA if sA > 0 else np.nan, ratio_CA=sCe / sA if sA > 0 else np.nan,
             model=model, std_A_over_model=sA / model if model > 0 else np.nan,
             std_B_over_model=sB / model if model > 0 else np.nan,
             pass_A=bool(sA <= sn.CRIT_STD), pass_B=bool(sB <= sn.CRIT_STD), pass_C=bool(sCe <= sn.CRIT_STD)
             if np.isfinite(sCe) else bool(sCm <= sn.CRIT_STD),
             shift=_shift(wA, wB),
             minor_A=float(np.mean(1 - WA[:, top])), minor_B=float(np.mean(1 - WB[:, top])),
             majority=(sol.index(major) + 1) if major in sol else 0,
             flips_A=int(sum(p != major for p in prefA)), flips_B=int(sum(p != major for p in prefB)),
             pair_flip_A=pair_disagree(prefA), pair_flip_B=pair_disagree(prefB),
             flips_C=int(sum(p != major for p in prefC)), flip_frac_C=float(np.mean([p != major for p in prefC]))
             if prefC else np.nan,
             **{_fk(t, 'A'): v for t, v in zip(FAR, farA)}, **{_fk(t, 'B'): v for t, v in zip(FAR, farB)},
             **{_fk(t, 'C'): v for t, v in zip(FAR, farC)},
             logZ_mean_A=float(lzA.mean()), logZ_mean_B=float(lzB.mean()), logZ_std_A=_std(lzA), logZ_std_B=_std(lzB),
             logZ_err_A=float(leA.mean()), logZ_err_B=float(leB.mean()),
             R_A=_std(lzA) / leA.mean() if leA.mean() > 0 else np.nan,
             R_B=_std(lzB) / leB.mean() if leB.mean() > 0 else np.nan,
             logZ_shift=_shift(lzA, lzB), logZ_std_C=pool_std(lzA, npool),
             n_out_A=int(np.nansum(outA)) if np.isfinite(zs) else -1, n_out_B=int(np.nansum(outB)) if np.isfinite(zs) else -1,
             unrep_max_A=float(max(sn.unrepresented(f) for f in fA)), unrep_max_B=float(max(sn.unrepresented(f) for f in fB)),
             w_seeds_A=' '.join(f'{v:.4f}' for v in wA), w_seeds_B=' '.join(f'{v:.4f}' for v in wB), **cost)
    ext = dict(C=C, WC=WC, wA=wA, wB=wB, wC=wC, prefA=prefA, prefB=prefB, major=major, z50A=z50A, z50B=z50B,
               outA=outA, outB=outB, lzA=lzA, lzB=lzB, leA=leA, leB=leB)
    return g, ext


# ============================================================================ reading
def read_round(shards_dir, folder, tag, ids):
    if shards_dir:
        F = sn.read_shards(shards_dir, prior=tag, ids=ids, need_draws=False)
    else:
        F = sn.read_folder(folder, pattern=f'*_{tag}_seed*.json', need_draws=False)
        if ids is not None:
            F = [f for f in F if f['id'] in ids]
    for f in F:
        if f['z'] is not None:
            f['z'] = np.asarray(f['z'], np.float64)
    return F


def sec_a_round(say, lab, src, is_shards, F, seeds, tag):
    say(f'\n  Round {lab}: {src}' + (' (shards)' if is_shards else ' (folder)'))
    if is_shards:
        st, bad = asn.shard_states(src, tag)
        say(f'    Shard index entries for prior "{tag}" (whole run): ' + ', '.join(f'{k} {v}' for k, v in sorted(st.items()))
            + (f'. Not DONE: {"; ".join(bad[:10])}' + (' ...' if len(bad) > 10 else '') if bad else '.'))
    nl = Counter('n/a' if not np.isfinite(f['n_live']) else str(int(f['n_live'])) for f in F)
    stc = Counter(f['status'] for f in F)
    say(f'    Fits read for the selected galaxies' + (f' and seeds {seeds[0]}-{seeds[-1]}' if seeds else '') + f': {len(F)}; '
        f'n_live (settings.n_live): ' + ', '.join(f'{k} ({v} fits)' for k, v in sorted(nl.items())) + '; status '
        + ', '.join(f'{k} {v}' for k, v in sorted(stc.items())) + f'; without draws {sum(f["z"] is None for f in F)}.')
    bad = [f for f in F if f['status'] != 'ok' or f['z'] is None]
    if bad:
        say(f'    Left out (status not ok or no draws): ' + ', '.join(f'{f["field"]} {f["id"]} seed {f["seed"]} ({f["status"]})'
                                                                     for f in bad))
    u = np.array([sn.unrepresented(f) for f in F if f['status'] == 'ok'])
    if u.size:
        say(f'    Stored draws leaving out > 1% of the posterior (unrepresented): {int((u > sn.DROP_MAX).sum())} of {u.size} ok fits.')
    return nl


# ============================================================================ summaries
def boot_median(x, nboot, rng):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan, (np.nan, np.nan), (np.nan, np.nan)
    if x.size == 1:
        return float(x[0]), (np.nan, np.nan), (np.nan, np.nan)
    b = np.median(x[rng.integers(0, x.size, (nboot, x.size))], 1)
    return float(np.median(x)), tuple(np.quantile(b, [.16, .84])), tuple(np.quantile(b, [.025, .975]))


def boot_rms_ratio(a, b, nboot, rng):
    """sqrt(sum b^2 / sum a^2) over galaxies (pooled ratio, robust to tiny single stds) with a bootstrap."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if not a.size or (a ** 2).sum() == 0:
        return np.nan, (np.nan, np.nan), (np.nan, np.nan)
    r = math.sqrt((b ** 2).sum() / (a ** 2).sum())
    if a.size == 1:
        return r, (np.nan, np.nan), (np.nan, np.nan)
    i = rng.integers(0, a.size, (nboot, a.size))
    with np.errstate(divide='ignore', invalid='ignore'):
        bb = np.sqrt((b[i] ** 2).sum(1) / (a[i] ** 2).sum(1))
    bb = bb[np.isfinite(bb)]
    return r, tuple(np.quantile(bb, [.16, .84])), tuple(np.quantile(bb, [.025, .975]))


def _iv(c68, c95):
    return f'68% {fnum(c68[0], ".2f")}-{fnum(c68[1], ".2f")}, 95% {fnum(c95[0], ".2f")}-{fnum(c95[1], ".2f")}'


def sign_test(a, b):
    """(n with b < a, n with b > a, ties, two-sided sign-test p over the untied galaxies)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    lo, hi = int((b[m] < a[m]).sum()), int((b[m] > a[m]).sum())
    n = lo + hi
    if n == 0:
        return lo, hi, int(m.sum()) - n, np.nan
    from scipy import stats
    return lo, hi, int(m.sum()) - n, float(stats.binomtest(lo, n, 0.5).pvalue)


def summary(say, D, nboot, seed=0, indent='  '):
    """Summary over the galaxies of D (rounds_galaxies rows)."""
    n = len(D)
    say(f'{indent}Galaxies: {n}' + ('' if n else ' (none).'))
    if not n:
        return {}
    rng = np.random.default_rng(seed)
    out = {}
    mBA, c68, c95 = boot_median(D.ratio_BA, nboot, rng)
    mCA, d68, d95 = boot_median(D.ratio_CA, nboot, rng)
    rBA, e68, e95 = boot_rms_ratio(D.std_A, D.std_B, nboot, rng)
    out.update(med_BA=mBA, med_BA_68=c68, med_BA_95=c95, rms_BA=rBA, rms_BA_68=e68, rms_BA_95=e95, med_CA=mCA)
    say(f'{indent}std B / std A per galaxy: median {fnum(mBA, ".3f")} (bootstrap over galaxies: {_iv(c68, c95)}); '
        f'pooled (sqrt of sum std B^2 / sum std A^2): {fnum(rBA, ".3f")} ({_iv(e68, e95)}).')
    dC = (D.std_C_emp - D.std_C_model).abs()
    say(f'{indent}std C / std A per galaxy: median {fnum(mCA, ".3f")} ({_iv(d68, d95)}); equal to 1/sqrt(npool) by '
        f'construction (see the definitions: the pool spread is fixed by std A). std C (ii) empirical over all pools vs '
        f'(i) model std A/sqrt(npool): largest difference {fnum(dC.max(), ".1e")}. Median std A {fnum(D.std_A.median(), ".3f")}, '
        f'B {fnum(D.std_B.median(), ".3f")}, C {fnum(D.std_C_emp.median(), ".3f")}; noise-model yardstick median '
        f'{fnum(D.model.median(), ".3f")} (std / model median: A {fnum(D.std_A_over_model.median(), ".2f")}, '
        f'B {fnum(D.std_B_over_model.median(), ".2f")}).')
    for lab, val, i95 in (('median ratio', mBA, c95), ('pooled ratio', rBA, e95)):
        if np.isfinite(i95[0]):
            v71 = i95[0] <= NLIVE_SCALE <= i95[1]
            v1 = i95[0] <= 1.0 <= i95[1]
            verdict = ('consistent with 1/sqrt(n_live) (0.71) and not with no change (1)' if v71 and not v1 else
                       'consistent with both 0.71 and 1: the data cannot tell them apart' if v71 and v1 else
                       'consistent with no change (1) and not with 1/sqrt(n_live) (0.71)' if v1 else
                       'consistent with neither 0.71 nor 1 (' + ('larger' if i95[0] > 1 else 'between them' if i95[0] > NLIVE_SCALE else 'smaller than 0.71') + ')')
            say(f'{indent}  {lab} {fnum(val, ".2f")} against 1/sqrt(n_live) scaling (0.71): {verdict} at 95%.')
        elif np.isfinite(val):
            say(f'{indent}  {lab} {fnum(val, ".2f")}: no interval with one galaxy; 1/sqrt(n_live) scaling expects 0.71.')
    if 1 < n < 10:
        say(f'{indent}  (Only {n} galaxies: a bootstrap interval cannot reach beyond the observed ratios and is too narrow; '
            f'read these verdicts as indicative.)')
    lo, hi, ties, p = sign_test(D.std_A, D.std_B)
    out.update(n_B_lower=lo, n_B_higher=hi, n_ties=ties, sign_p=p)
    say(f'{indent}Galaxies with std B < std A: {lo}; B > A: {hi}; equal: {ties}; two-sided sign test p '
        f'{fnum(p, ".3g")} (no change: p uniform; 1/sqrt(n_live): most galaxies B < A).')
    pa, pb, pc = int(D.pass_A.sum()), int(D.pass_B.sum()), int(D.pass_C.sum())
    out.update(pass_A=pa, pass_B=pb, pass_C=pc)
    say(f'{indent}Meeting std <= 0.10: A {pa} of {n}, B {pb} of {n}, C {pc} of {n}.')
    nA, nB, nP = int(D.n_A.sum()), int(D.n_B.sum()), int(D.n_pools.sum())
    say(f'{indent}Flips (preferred solution off the majority of all A and B seeds): A {int(D.flips_A.sum())} of {nA} seeds '
        f'({int((D.flips_A > 0).sum())} galaxies), B {int(D.flips_B.sum())} of {nB} seeds ({int((D.flips_B > 0).sum())} '
        f'galaxies), C {int(D.flips_C.sum())} of {nP} pools ({int((D.flips_C > 0).sum())} galaxies; mean pool flip '
        f'fraction {fnum(100 * D.flip_frac_C.mean(), ".1f")}%). Seed pairs that disagree: A {fnum(100 * D.pair_flip_A.mean(), ".1f")}%, '
        f'B {fnum(100 * D.pair_flip_B.mean(), ".1f")}% (mean over galaxies).')
    say(f'{indent}Far seeds (weight more than 0.2 / 0.3 / 0.5 from the median of the round): A '
        + ' / '.join(str(int(D[_fk(t, "A")].sum())) for t in FAR) + f' of {nA} seeds; B '
        + ' / '.join(str(int(D[_fk(t, "B")].sum())) for t in FAR) + f' of {nB} seeds; C (pool means) '
        + ' / '.join(str(int(D[_fk(t, "C")].sum())) for t in FAR) + f' of {nP} pools.')
    say(f'{indent}log Z R (std / mean quoted error; honest error 1): median A {fnum(D.R_A.median(), ".2f")}, '
        f'B {fnum(D.R_B.median(), ".2f")}; std(log Z) median A {fnum(D.logZ_std_A.median(), ".3f")}, B '
        f'{fnum(D.logZ_std_B.median(), ".3f")}, C {fnum(D.logZ_std_C.median(), ".3f")} nats; quoted error median A '
        f'{fnum(D.logZ_err_A.median(), ".3f")}, B {fnum(D.logZ_err_B.median(), ".3f")}. log Z shift B - A beyond 2 / 3 '
        f'standard errors: {int((D.logZ_shift.abs() > 2).sum())} / {int((D.logZ_shift.abs() > 3).sum())} galaxies.')
    s2, s3 = D[D['shift'].abs() > 2], D[D['shift'].abs() > 3]
    out.update(n_shift2=len(s2), n_shift3=len(s3))
    say(f'{indent}Mean weight B - A beyond 2 standard errors: {len(s2)} galaxies' + (': ' + ', '.join(
        f'{r.field} {r.id} ({r.mean_A:.3f} -> {r.mean_B:.3f}, {r.shift:+.1f})' for r in s2.itertuples()) if len(s2) else '')
        + f'; beyond 3: {len(s3)} (by chance with no real shift: {0.046 * n:.1f} and {0.0027 * n:.2f} expected).')
    return out


def outlier_block(say, gal, ext, rounds):
    """Outlier status per seed, A and B (galaxies with z_spec)."""
    D = gal[np.isfinite(gal.z_spec)]
    say(f'  Outliers (|z50 - z_spec| / (1 + z_spec) > {sn.OUTLIER_CUT}), {len(D)} galaxies with z_spec:')
    for r in rounds:
        mixed = [(g.field, g.id, int(np.nansum(ext[g.key][f'out{r}'])), len(ext[g.key][f'out{r}'])) for g in D.itertuples()
                 if 0 < np.nansum(ext[g.key][f'out{r}']) < len(ext[g.key][f'out{r}'])]
        # outlier fraction and NMAD per seed position (the i-th seed of every galaxy)
        nmax = max(len(ext[g.key][f'out{r}']) for g in D.itertuples()) if len(D) else 0
        fo, nm = [], []
        for i in range(nmax):
            keep = [g.key for g in D.itertuples() if len(ext[g.key][f'out{r}']) > i]
            zs = np.array([gal.loc[k, 'z_spec'] for k in keep])
            z50 = np.array([ext[k][f'z50{r}'][i] for k in keep])
            m = pm.metrics(zs, z50, nboot=0)
            fo.append(m['f_out'])
            nm.append(m['nmad'])
        fo, nm = np.array(fo), np.array(nm)
        say(f'    {r}: outliers in some seeds but not all: {len(mixed)} galaxies'
            + (': ' + ', '.join(f'{f} {i} ({k}/{n})' for f, i, k, n in mixed) if mixed else '')
            + (f'; outlier fraction per seed {100 * fo.min():.1f}-{100 * fo.max():.1f}% (std {100 * _std(fo):.1f}%), '
               f'sigma_NMAD per seed {np.nanmin(nm):.4f}-{np.nanmax(nm):.4f} (std {_std(nm):.4f})' if fo.size else '') + '.')


# ============================================================================ plots
def plot_std(out, gal, npool):
    plt = asn._plt()
    floor = 1e-3
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    pairs = ((axs[0], 'std_A', 'std_B', 'std A: one seed, round 1', 'std B: one seed, round 2', NLIVE_SCALE,
              '1/√2 (noise ∝ 1/√n_live)'),
             (axs[1], 'std_A', 'std_C_emp', 'std A: one seed, round 1', f'std C: pool of {npool} round-1 seeds',
              1 / math.sqrt(npool), f'1/√{npool}'),
             (axs[2], 'std_C_emp', 'std_B', f'std C: pool of {npool} round-1 seeds', 'std B: one seed, round 2', None, None))
    for ax, xk, yk, xl, yl, slope, sl in pairs:
        x, y = np.clip(gal[xk].values.astype(float), floor, None), np.clip(gal[yk].values.astype(float), floor, None)
        col = np.where(gal.fallback, ORANGE, BLUE)
        ax.scatter(x, y, s=34, c=col, edgecolor='white', lw=0.5, zorder=3)
        for xi, yi, i in zip(x, y, gal.id):
            ax.annotate(i, (xi, yi), fontsize=6, color=GREY, xytext=(3, 2), textcoords='offset points')
        lo = min(np.nanmin(x), np.nanmin(y)) / 2
        hi = max(np.nanmax(x), np.nanmax(y), 0.12) * 2
        g = np.array([lo, hi])
        ax.plot(g, g, color=INK, lw=1, label='equal')
        if slope:
            ax.plot(g, slope * g, color=RED, lw=1, ls='--', label=sl)
        ax.axvline(sn.CRIT_STD, color=GREY, lw=0.8, ls=':')
        ax.axhline(sn.CRIT_STD, color=GREY, lw=0.8, ls=':', label='0.10 criterion')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        asn._plain_log(ax)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc='upper left')
    axs[1].text(0.97, 0.03, 'on the line by construction:\nthe pool spread is fixed by std A', transform=axs[1].transAxes,
                ha='right', va='bottom', fontsize=7.5, color=GREY)
    fig.suptitle('Seed-to-seed std of the weight of the solution containing z_spec (orange: z_spec in no solution, heaviest '
                 f'solution used); values below {floor:g} plotted at {floor:g}', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(out, 'rounds_std.png'), dpi=100)
    plt.close(fig)


def plot_strips(out, gal, ext, nl_txt):
    plt = asn._plt()
    G = gal.sort_values('std_A', ascending=False)
    n = len(G)
    nc = min(6, max(n, 1))
    nr = int(math.ceil(n / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(2.4 * nc, 2.3 * nr + 0.9), squeeze=False)
    rng = np.random.default_rng(0)
    for ax, r in zip(axs.ravel(), G.itertuples()):
        e = ext[r.key]
        for x0, w, col in ((0, e['wA'], BLUE), (1, e['wB'], ORANGE)):
            m = float(np.mean(w))
            ax.add_patch(sn._rect(x0 - 0.35, m - sn.CRIT_STD, 0.7, 2 * sn.CRIT_STD, '#e8e8e8'))
            ax.scatter(x0 + rng.uniform(-0.15, 0.15, w.size), w, s=14, color=col, edgecolor='white', lw=0.4, zorder=3)
            ax.plot([x0 - 0.35, x0 + 0.35], [m, m], color=INK, lw=1.1, zorder=4)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([t.replace(' (', '\n(') for t in nl_txt], fontsize=7)
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(axis='y', alpha=0.3)
        zt = f'z_spec {r.z_spec:.2f}' if np.isfinite(r.z_spec) else 'no z_spec'
        ax.set_title(f'{r.field} {r.id}{" *" if r.fallback else ""}\n{zt}; std {fnum(r.std_A, ".3f")} / {fnum(r.std_B, ".3f")}',
                     fontsize=7.5)
    for ax in axs.ravel()[n:]:
        ax.axis('off')
    for ax in axs[:, 0]:
        ax.set_ylabel('weight of the solution\ncontaining z_spec', fontsize=8)
    top = asn._title(fig, 'Weight of the solution containing z_spec, one point per seed: round 1 (blue, left) and round 2 '
                          '(orange, right), same solution boundaries for both. Black: mean of the round; grey band: ±0.10 '
                          'around it. * = z_spec in no solution (heaviest solution shown). Ordered by round-1 std.',
                     2.4 * nc, 0)
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(os.path.join(out, 'rounds_strips.png'), dpi=95)
    plt.close(fig)


def plot_focus(out, r, e, nl_txt):
    plt = asn._plt()
    C = e['C']
    P, sol = C['P'], C['sol']
    n = max(len(sol), 1)
    fig, axs = plt.subplots(1, n, figsize=(4.2 * n, 3.8), squeeze=False)
    sA = np.array([int(s) for s in r.seeds_A.split()])
    sB = np.array([int(s) for s in r.seeds_B.split()])
    off = 0.15 if set(sA) & set(sB) else 0.0
    for ax, k in zip(axs[0], sol):
        ax.scatter(sA - off, C['WA'][:, k], s=36, color=BLUE, edgecolor='white', lw=0.5, zorder=3, label=nl_txt[0])
        ax.scatter(sB + off, C['WB'][:, k], s=36, marker='s', color=ORANGE, edgecolor='white', lw=0.5, zorder=3,
                   label=nl_txt[1])
        ax.axhline(0.5, color=GREY, lw=0.8, ls=':')
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel('seed')
        ax.set_ylabel('weight of this solution')
        ax.set_title(f'solution near z {P["zmed"][k]:.2f}' + (' (contains z_spec)' if k == C['kc'] else '')
                     + f'\nseeds with > 0.5: {int((C["WA"][:, k] > 0.5).sum())}/{len(sA)} and '
                       f'{int((C["WB"][:, k] > 0.5).sum())}/{len(sB)}', fontsize=9)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle(f'{r.field} {r.id} (z_spec {fnum(r.z_spec, ".2f")}): weight of each pooled solution per seed, '
                 'round 1 vs round 2 (same boundaries)', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(os.path.join(out, 'rounds_focus.png'), dpi=100)
    plt.close(fig)


def plot_cost(out, gal, fits, nl_txt):
    plt = asn._plt()
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
    ax = axs[0]
    x, y = gal.wall_s_A_med.values / 60, gal.wall_s_B_med.values / 60
    ax.scatter(x, y, s=34, color=BLUE, edgecolor='white', lw=0.5, zorder=3)
    hi = np.nanmax(np.r_[x, y, 1]) * 1.1
    g = np.array([0, hi])
    ax.plot(g, g, color=INK, lw=1, label='equal')
    ax.plot(g, 2 * g, color=RED, lw=1, ls='--', label='twice')
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_xlabel(f'median wall time per fit, {nl_txt[0]} (minutes)')
    ax.set_ylabel(f'median wall time per fit, {nl_txt[1]} (minutes)')
    ax.set_title('One point per galaxy (median over its seeds)', fontsize=9.5)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    ax = axs[1]
    allv = fits.wall_s.values[np.isfinite(fits.wall_s.values)] / 60
    edges = np.linspace(0, allv.max() * 1.02, 31) if allv.size else 10
    for lab, col, t in ((nl_txt[0], BLUE, 'A'), (nl_txt[1], ORANGE, 'B')):
        v = fits[(fits['round'] == t) & (fits.status == 'ok')].wall_s.values / 60
        v = v[np.isfinite(v)]
        if v.size:
            ax.hist(v, bins=edges, color=col, histtype='step', lw=1.6, label=f'{lab}: median {np.median(v):.1f} min, N {v.size}')
    ax.set_xlabel('wall time per fit (minutes)')
    ax.set_ylabel('fits')
    ax.set_title('All fits', fontsize=9.5)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'rounds_cost.png'), dpi=100)
    plt.close(fig)


# ============================================================================ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    for r in ('1', '2'):
        g = ap.add_mutually_exclusive_group(required=True)
        g.add_argument(f'--round{r}', help=f'shard directory of round {r}')
        g.add_argument(f'--round{r}-folder', help=f'per-file results folder of round {r}')
    ap.add_argument('--sample', required=True, help='per-galaxy sample CSV (id, z_spec; optional field, snr_tot)')
    ap.add_argument('--out', required=True, help='output directory')
    ap.add_argument('--galaxies', default=None, help='CSV of the galaxies to compare (id [, field]); default: all with '
                                                     'every round-two seed ok')
    ap.add_argument('--tag', default='production', help='prior tag of the fits (default production)')
    ap.add_argument('--seeds1', default=None, help='round-one seeds, e.g. 0-9 (default: all found)')
    ap.add_argument('--seeds2', default=None, help='round-two seeds, e.g. 0-9 (default: all found)')
    ap.add_argument('--npool', type=int, default=3, help='round-one seeds per pool for configuration C (default 3)')
    ap.add_argument('--nboot', type=int, default=2000, help='bootstrap resamples over galaxies (default 2000)')
    ap.add_argument('--a', type=float, default=A_BRIGHT, help=f'noise-model a for the yardstick (default {A_BRIGHT})')
    ap.add_argument('--focus', default=FOCUS, help=f'galaxy id for section (e) (default {FOCUS})')
    args = ap.parse_args(argv)
    t0 = time.time()
    say = asn.Say()
    S = asn.load_sample(args.sample)
    uniq = not S.id.duplicated().any()
    S.index = S.id if uniq else (S.field.str.upper() + ' ' + S.id)

    def key_of(field, gid):
        k = str(gid) if uniq else f'{str(field).upper()} {gid}'
        return k if k in S.index else None

    src1, src2 = args.round1 or args.round1_folder, args.round2 or args.round2_folder
    seeds1, seeds2 = asn.parse_seeds(args.seeds1), asn.parse_seeds(args.seeds2)
    want = None
    if args.galaxies:
        L = pd.read_csv(args.galaxies, dtype={'id': str})
        L['id'] = L.id.str.strip()
        if 'field' not in L:
            L['field'] = '?'
        want = []
        for r in L.itertuples():
            k = key_of(r.field, r.id)
            if k is None:
                raise SystemExit(f'--galaxies: {r.field} {r.id} is not in the sample table')
            want.append(k)
    ids = None if want is None else {S.loc[k, 'id'] for k in want}
    F2 = read_round(args.round2, args.round2_folder, args.tag, ids)
    if seeds2 is not None:
        F2 = [f for f in F2 if f['seed'] in seeds2]
    exp2 = seeds2 if seeds2 is not None else sorted({f['seed'] for f in F2})
    if want is None:       # galaxies with every round-two seed ok
        have = {}
        for f in F2:
            k = key_of(f['field'], f['id'])
            if k is not None and f['status'] == 'ok' and f['z'] is not None:
                have.setdefault(k, set()).add(f['seed'])
        want = [k for k in S.index if have.get(k, set()) >= set(exp2)]
        ids = {S.loc[k, 'id'] for k in want}
    F1 = read_round(args.round1, args.round1_folder, args.tag, ids)
    if seeds1 is not None:
        F1 = [f for f in F1 if f['seed'] in seeds1]
    exp1 = seeds1 if seeds1 is not None else sorted({f['seed'] for f in F1})
    F1 = [f for f in F1 if key_of(f['field'], f['id']) in set(want)]
    F2 = [f for f in F2 if key_of(f['field'], f['id']) in set(want)]
    if not F1 or not F2:
        raise SystemExit('no fits found for the selected galaxies in one of the rounds')
    os.makedirs(args.out, exist_ok=True)

    # ---------------------------------------------------------------- (a)
    say(f'Seed-noise rounds compared (prior tag "{args.tag}"): round 1 {src1}, round 2 {src2}; sample {args.sample}'
        + (f'; galaxies {args.galaxies}' if args.galaxies else '') + '. Definitions: studies/analyze_seed_noise_rounds.py '
        'docstring and studies/seed_noise.py.')
    say('=' * 96)
    say('(a) What was read')
    say('=' * 96)
    if os.path.realpath(src1) == os.path.realpath(src2):
        say('  NOTE: round 1 and round 2 are read from the same place (a stand-in run, not two independent rounds).')
    nl1 = sec_a_round(say, '1 (A, C)', src1, bool(args.round1), F1, exp1, args.tag)
    nl2 = sec_a_round(say, '2 (B)', src2, bool(args.round2), F2, exp2, args.tag)
    G1, G2 = {}, {}
    for G, F in ((G1, F1), (G2, F2)):
        for f in F:
            if f['status'] == 'ok' and f['z'] is not None:
                G.setdefault(key_of(f['field'], f['id']), []).append(f)
        for k in G:
            G[k].sort(key=lambda r: r['seed'])
    use, skip, partial = [], [], []
    for k in want:
        a, b = G1.get(k, []), G2.get(k, [])
        m1, m2 = sorted(set(exp1) - {f['seed'] for f in a}), sorted(set(exp2) - {f['seed'] for f in b})
        if m1 or m2:
            partial.append(f'{S.loc[k, "field"]} {S.loc[k, "id"]}' + (f' (round 1 missing seeds {",".join(map(str, m1))})' if m1 else '')
                           + (f' (round 2 missing seeds {",".join(map(str, m2))})' if m2 else ''))
        if len(a) >= max(2, args.npool) and len(b) >= 2:
            use.append(k)
        else:
            skip.append(f'{S.loc[k, "field"]} {S.loc[k, "id"]} ({len(a)} / {len(b)} ok seeds)')
    say(f'\n  Galaxies selected: {len(want)}' + (' (--galaxies)' if args.galaxies else ' (all seeds of round 2 ok)')
        + f'; seeds expected: round 1 {len(exp1)} ({",".join(map(str, exp1))}), round 2 {len(exp2)} ({",".join(map(str, exp2))}).')
    if partial:
        say(f'  Galaxies missing some seeds (the ok seeds are used): ' + '; '.join(partial))
    if skip:
        say(f'  Left out (need >= {max(2, args.npool)} ok round-1 seeds and >= 2 ok round-2 seeds): ' + '; '.join(skip))
    say(f'  Used: {len(use)} galaxies. Configuration C: every {args.npool}-seed subset of the round-1 seeds of a galaxy '
        f'({math.comb(len(exp1), args.npool)} pools at {len(exp1)} seeds).')
    if not use:
        say.write(os.path.join(args.out, 'numbers.txt'))
        raise SystemExit('no galaxy has enough seeds in both rounds')
    lab = lambda nl: '/'.join(nl) if nl else '?'   # noqa: E731
    nl_txt = (f'round 1 (n_live {lab(sorted(k for k in nl1 if k != "n/a"))})',
              f'round 2 (n_live {lab(sorted(k for k in nl2 if k != "n/a"))})')

    # ---------------------------------------------------------------- per galaxy
    rows, ext, frows = [], {}, []
    for k in use:
        r = S.loc[k]
        g, e = galaxy_rounds(G1[k], G2[k], r.z_spec, args.npool, args.a)
        g.update(key=k, field=r.field if r.field not in ('?', '') else g['field'], snr_tot=r.snr_tot)
        rows.append(g)
        ext[k] = e
        C = e['C']
        for t, fits, W, z50, out in (('A', G1[k], C['WA'], e['z50A'], e['outA']), ('B', G2[k], C['WB'], e['z50B'], e['outB'])):
            for i, f in enumerate(fits):
                frows.append(dict(round=t, field=g['field'], id=g['id'], seed=f['seed'], status=f['status'], n_live=f['n_live'],
                                  weight=float(W[i, C['k']]), w_heaviest=float(W[i, C['sol'][0]]) if C['sol'] else np.nan,
                                  w_solutions=' '.join(f'{W[i, j]:.4f}' for j in C['sol']),
                                  preferred=(C['sol'].index(e['prefA' if t == 'A' else 'prefB'][i]) + 1),
                                  z50=float(z50[i]), outlier=out[i], logZ=f['logZ'], logZ_err=f['logZ_err'],
                                  unrepresented=sn.unrepresented(f), cpu=f.get('cpu'),
                                  **{c: f.get(c, np.nan) for c in sn.COST_KEYS}))
    gal = pd.DataFrame(rows).set_index('key', drop=False)
    fits = pd.DataFrame(frows)
    gal.to_csv(os.path.join(args.out, 'rounds_galaxies.csv'), index=False)
    fits.to_csv(os.path.join(args.out, 'rounds_fits.csv'), index=False)
    fb = gal[gal.fallback]
    if len(fb):
        say(f'  z_spec in no pooled solution (the heaviest pooled solution is followed instead; marked *): '
            + ', '.join(f'{r.field} {r.id} (z_spec {fnum(r.z_spec, ".2f")}, solutions at z {r.sol_z})' for r in fb.itertuples()) + '.')
    aff = gal[(gal.unrep_max_A > sn.DROP_MAX) | (gal.unrep_max_B > sn.DROP_MAX)]
    if len(aff):
        say(f'  Galaxies where a seed\'s stored draws leave out > 1% of the posterior (split biased; kept in, flagged): '
            + ', '.join(f'{r.field} {r.id}' for r in aff.itertuples()) + '.')

    # ---------------------------------------------------------------- (b)
    say('\n' + '=' * 96)
    say('(b) Per galaxy (sorted by std A): weight of the solution containing z_spec, common boundaries for both rounds')
    say('=' * 96)
    say(f'  A = round-1 single seeds, B = round-2 single seeds, C = pools of {args.npool} round-1 seeds. std C here is the '
        f'empirical one (ii) (all pools, finite-population corrected); it equals the model (i) std A/√{args.npool}. model = '
        f'{args.a:.2f}·√(p(1−p)) at the round-1 mean. pass = std <= 0.10 (y/n). flips = seeds (A, B) off the majority; C = '
        f'% of pools off it. far = seeds > 0.2/0.3/0.5 from the round median. shift = (mean B − mean A) / standard error.')
    hdr = (f'  {"field":6s} {"id":8s} {"z_spec":>6s} {"S/N":>5s} | {"mean A":>6s} {"mean B":>6s} | {"std A":>6s} {"std B":>6s} '
           f'{"std C":>6s} {"model":>6s} | {"B/A":>5s} {"C/A":>5s} | {"pass":>5s} | {"flips":>9s} | {"far A":>5s} {"far B":>5s} | '
           f'{"R A":>5s} {"R B":>5s} | {"shift":>5s}')
    say(hdr)
    for r in gal.sort_values('std_A', ascending=False).itertuples():
        pas = ''.join('y' if v else 'n' for v in (r.pass_A, r.pass_B, r.pass_C))
        say(f'  {r.field:6s} {r.id + ("*" if r.fallback else ""):8s} {fnum(r.z_spec, "6.2f")} {fnum(r.snr_tot, "5.0f")} | '
            f'{r.mean_A:6.3f} {r.mean_B:6.3f} | {fnum(r.std_A, "6.3f")} {fnum(r.std_B, "6.3f")} {fnum(r.std_C_emp, "6.3f")} '
            f'{r.model:6.3f} | {fnum(r.ratio_BA, "5.2f")} {fnum(r.ratio_CA, "5.2f")} | {pas:>5s} | '
            f'{r.flips_A:2d} {r.flips_B:2d} {fnum(100 * r.flip_frac_C, "3.0f")}% | '
            f'{_far(r, "A"):>5s} {_far(r, "B"):>5s} | {fnum(r.R_A, "5.2f")} {fnum(r.R_B, "5.2f")} | {fnum(r.shift, "+5.1f")}')

    # ---------------------------------------------------------------- (c)
    say('\n' + '=' * 96)
    say('(c) Summary over all galaxies')
    say('=' * 96)
    say(f'  If the seed noise scales as 1/√n_live, std B / std A = {NLIVE_SCALE:.2f} (n_live doubled); no change: 1. '
        f'C at 3x the round-1 cost: 1/√{args.npool} = {1 / math.sqrt(args.npool):.2f} by construction.')
    summ = {'all': summary(say, gal, args.nboot)}
    outlier_block(say, gal, ext, ('A', 'B'))

    # ---------------------------------------------------------------- (d)
    say('\n' + '=' * 96)
    say('(d) The same summary by z_spec bin (z_spec 7-9, 9-11, > 11)')
    say('=' * 96)
    for lab_, lo, hi in HI_BINS:
        D = gal[(gal.z_spec >= lo) & (gal.z_spec < hi)]
        say(f'\n  [z_spec {lab_}]' + ('' if len(D) else ' no galaxies in this bin.'))
        if len(D):
            say('  ' + ', '.join(f'{r.field} {r.id} (z_spec {r.z_spec:.2f})' for r in D.itertuples()))
            summ[lab_] = summary(say, D, args.nboot, indent='    ')

    # ---------------------------------------------------------------- (e)
    say('\n' + '=' * 96)
    say(f'(e) Focus galaxy {args.focus}: every pooled solution, per seed')
    say('=' * 96)
    fk = [k for k in gal.index if gal.loc[k, 'id'] == str(args.focus)]
    if not fk:
        say(f'  {args.focus} is not among the galaxies compared.')
    else:
        r = gal.loc[fk[0]]
        e = ext[fk[0]]
        C = e['C']
        P, sol = C['P'], C['sol']
        say(f'  {r.field} {r.id}, z_spec {fnum(r.z_spec, ".3f")}. Pooled solutions (A and B draws together): ' + '; '.join(
            f'{i + 1}: z {P["zmed"][k]:.2f} (draws {P["zlo"][k]:.2f}-{P["zhi"][k]:.2f}), pooled weight {P["w_pooled"][k]:.3f}'
            + (', contains z_spec' if k == C['kc'] else '') for i, k in enumerate(sol)) + '.')
        cols = ' '.join(f'{"z " + format(P["zmed"][k], ".2f"):>8s}' for k in sol)
        for t, fl, W, lz, le in (('A', G1[fk[0]], C['WA'], e['lzA'], e['leA']), ('B', G2[fk[0]], C['WB'], e['lzB'], e['leB'])):
            say(f'  {t} ({nl_txt[0 if t == "A" else 1]}): seed | weight per solution {cols} | log Z ± quoted error')
            for i, f in enumerate(fl):
                say(f'    seed {f["seed"]:2d} |                     ' + ' '.join(f'{W[i, k]:8.3f}' for k in sol)
                    + f' | {lz[i]:.3f} ± {le[i]:.3f}')
            say(f'    seeds with > 0.5 in each solution: ' + ', '.join(f'z {P["zmed"][k]:.2f}: {int((W[:, k] > 0.5).sum())}/{len(fl)}'
                                                                        for k in sol)
                + f'; log Z mean {lz.mean():.3f}, std {_std(lz):.3f} (quoted {le.mean():.3f}; R {_std(lz) / le.mean():.2f}).')
        WC = e['WC']
        if len(WC):
            say(f'  C ({len(WC)} pools of {args.npool} round-1 seeds): pools with > 0.5 in each solution: ' + ', '.join(
                f'z {P["zmed"][k]:.2f}: {int((WC[:, k] > 0.5).sum())}' for k in sol) + '.')
        plot_focus(args.out, r, e, nl_txt)

    # ---------------------------------------------------------------- (f)
    say('\n' + '=' * 96)
    say('(f) Cost per fit')
    say('=' * 96)
    ok = fits[fits.status == 'ok']
    say(f'  {"":24s} {"A median":>10s} {"A max":>10s} {"B median":>10s} {"B max":>10s} | {"B/A per galaxy: median":>22s} {"min-max":>13s}')
    for key, lab_, sc in (('wall_s', 'wall time (min)', 1 / 60), ('process_elapsed_s', 'process time (min)', 1 / 60),
                          ('iterations', 'iterations', 1), ('n_dead', 'dead points', 1),
                          ('peak_memory_mb', 'peak memory (MB)', 1)):
        va, vb = ok[ok['round'] == 'A'][key].values * sc, ok[ok['round'] == 'B'][key].values * sc
        rr = gal[f'{key}_ratio']
        cells = [np.nanmedian(va) if np.isfinite(va).any() else np.nan, np.nanmax(va) if np.isfinite(va).any() else np.nan,
                 np.nanmedian(vb) if np.isfinite(vb).any() else np.nan, np.nanmax(vb) if np.isfinite(vb).any() else np.nan]
        f = '10.0f' if key in ('iterations', 'n_dead', 'peak_memory_mb') else '10.1f'
        say(f'  {lab_:24s} ' + ' '.join(fnum(c, f) for c in cells) + f' | {fnum(rr.median(), "22.2f")} '
            f'{fnum(rr.min(), ".2f")}-{fnum(rr.max(), ".2f")}')
    tA = np.nansum(ok[ok['round'] == 'A'].process_elapsed_s.values) / 3600
    tB = np.nansum(ok[ok['round'] == 'B'].process_elapsed_s.values) / 3600
    say(f'  Total process time: A {tA:.1f} h over {int((ok["round"] == "A").sum())} fits, B {tB:.1f} h over '
        f'{int((ok["round"] == "B").sum())} fits. Per galaxy and result: one B fit costs the median B/A ratio above in A '
        f'fits; C costs {args.npool} A fits.')
    say('  CPU types (provenance.cpu_model): fits and median wall time per fit (min) per round:')
    for t in ('A', 'B'):
        d = ok[ok['round'] == t]
        say(f'    {t}: ' + '; '.join(f'{c} {len(q)} fits, {q.wall_s.median() / 60:.1f}' for c, q in
                                   sorted(d.groupby(d.cpu.fillna('unknown')), key=lambda kv: -len(kv[1]))) + '.')
    cp = ok.assign(cpu=ok.cpu.fillna('unknown'))
    both = [c for c in cp.cpu.unique() if ((cp.cpu == c) & (cp['round'] == 'A')).sum() >= 5
            and ((cp.cpu == c) & (cp['round'] == 'B')).sum() >= 5]
    if both:
        say('  Same CPU type in both rounds (>= 5 fits each): median wall time B / A = ' + '; '.join(
            f'{c} {cp[(cp.cpu == c) & (cp["round"] == "B")].wall_s.median() / cp[(cp.cpu == c) & (cp["round"] == "A")].wall_s.median():.2f}'
            for c in both) + ' (different galaxies on each type, so only indicative).')
    say('  (Different CPU types in A and B change the time ratio; iterations and dead points do not depend on the CPU.)')

    # ---------------------------------------------------------------- plots
    plot_std(args.out, gal, args.npool)
    plot_strips(args.out, gal, ext, nl_txt)
    plot_cost(args.out, gal, fits, nl_txt)
    say(f'\nFiles in {args.out}: numbers.txt, rounds_galaxies.csv, rounds_fits.csv; plots: rounds_std.png, rounds_strips.png, '
        + ('rounds_focus.png, ' if fk else '') + f'rounds_cost.png. Run time {time.time() - t0:.0f} s.')
    say.write(os.path.join(args.out, 'numbers.txt'))
    return gal, fits, summ


def _far(r, t):
    return '/'.join(str(int(getattr(r, _fk(x, t)))) for x in FAR)


if __name__ == '__main__':
    main()
