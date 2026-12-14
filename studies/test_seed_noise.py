"""Synthetic checks of seed_noise.py with known answers (no survey data; ~10 s).

    python studies/test_seed_noise.py        -> ends with RESULT: PASS or RESULT: FAIL (exit code 1)
    NSS_ASSESS_Z1=<private>/assess_z1.py python studies/test_seed_noise.py   -> also check 1's comparison

Runs from any working directory.

1. the copied solution finder gives identical (n_sol, weights) to the Z1 benchmark's
   assess_z1.solutions on synthetic unimodal / bimodal / trimodal draws (only if the environment
   variable NSS_ASSESS_Z1 names the private copy of assess_z1.py; if it is unset or the file is
   missing, that comparison is skipped with a message), and the segmentation (segments)
   reproduces solutions() on the same draws;
2. pooled-boundary weights on a two-mode toy with known per-seed shares;
3. the yardstick formulas;
4. seed-pair statistics on synthetic Gaussian noise recover the input sigma; the noise-model fit
   recovers a; normalised |dlogZ| has median 0.674 for honest errors; predict_seed_change;
5. clean / affected from the share the stored draws leave out: a fit that drops 30% but has it
   resampled in (weight_fraction_unrepresented 0) is clean; without that key (older fit) or with
   it at 0.3 it is affected; fit_record carries n_live and the cost keys.

The two-round comparison (analyze_seed_noise_rounds.py) is tested in test_analyze_seed_noise_rounds.py.
"""
import ast
import math
import os
import sys

import numpy as np

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import seed_noise as sn  # noqa: E402

FAILS = []
ASSESS = os.environ.get('NSS_ASSESS_Z1', '')  # private copy of assess_z1.py (optional)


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
cases = {'unimodal': toy(rng, [1.0], [2.0], width=0.03),
         'bimodal 70/30': toy(rng, [0.7, 0.3], [0.4, 3.0]),
         'bimodal 97/3': toy(rng, [0.97, 0.03], [6.7, 9.5]),
         'close peaks (merge)': toy(rng, [0.6, 0.4], [2.0, 2.2]),
         'trimodal': toy(rng, [0.5, 0.3, 0.2], [0.3, 2.5, 7.0]),
         'broad': 10 ** rng.uniform(0, 1, 4000) - 1}

# 1. copied finder against assess_z1.solutions
ref = None
if ASSESS and os.path.isfile(ASSESS):
    try:  # extract the function (its module imports private paths): exec only `solutions`
        src = open(ASSESS).read()
        node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == 'solutions')
        ns = dict(np=np, math=math, SOL_BIN=0.02, SOL_SEP=math.log10(1.15), SOL_DIP=0.5, SOL_WMIN=0.02)
        exec(compile(ast.Module(body=[node], type_ignores=[]), ASSESS, 'exec'), ns)
        ref = ns['solutions']
    except Exception as e:  # pragma: no cover
        print(f"skip: could not read assess_z1.solutions ({e!r})")
else:
    why = 'NSS_ASSESS_Z1 is not set' if not ASSESS else f'{ASSESS} not found'
    print(f"skip: {why}; set NSS_ASSESS_Z1=<path to assess_z1.py> to run the comparison with the Z1 "
          "solution finder")
for name, z in cases.items():
    n, s = sn.solutions(z)
    if ref is not None:
        n0, s0 = ref(z)
        check(f"finder == assess_z1 ({name})", n == n0 and s == s0, f"n_sol {n} vs {n0}")
    S = sn.segments(z)
    ws = sorted([float(w) for w in S['w'][S['counted']]], reverse=True)
    check(f"segments reproduce solutions ({name})", len(ws) == n and np.allclose(ws, [t[1] for t in s]),
          f"{np.round(ws, 4)}")
check("bimodal 70/30 has 2 solutions with 0.70 / 0.30", sn.solutions(cases['bimodal 70/30'])[0] == 2
      and np.allclose([t[1] for t in sn.solutions(cases['bimodal 70/30'])[1]], [0.7, 0.3], atol=1e-3))
check("close peaks merge to 1 solution", sn.solutions(cases['close peaks (merge)'])[0] == 1)

# 2. pooled boundaries: known per-seed shares
shares = [0.70, 0.55, 0.85, 0.62, 0.98]
F = [fit(toy(rng, [p, 1 - p], [1.0, 4.0]), i) for i, p in enumerate(shares)]
g, rows, P = sn.seedset(F, z_spec=1.02)
w_main = np.array([float(v) for v in rows[0]['w_seeds'].split()])
check("pooled: 2 solutions", g['n_sol'] == 2, f"{g['sol_z']}")
check("pooled: per-seed weights recovered", np.allclose(w_main, shares, atol=1e-4), f"{w_main}")
check("pooled: mean / std of the main solution", math.isclose(rows[0]['w_mean'], np.mean(shares), abs_tol=1e-4)
      and math.isclose(rows[0]['w_std'], np.std(shares, ddof=1), abs_tol=1e-4))
check("pooled: correct solution = the z 1 one, p_true ~ share", g['correct'] == 1
      and math.isclose(g['p_true_mean'], np.mean(shares), abs_tol=2e-3))
check("pooled: no flip (all prefer z 1)", g['n_flip'] == 0)
# a seed whose own finder sees one solution (98/2 -> 2% is counted; 99.5/0.5 is not) still gets
# its weight measured in the pooled solutions
F2 = F[:4] + [fit(toy(rng, [0.995, 0.005], [1.0, 4.0]), 9)]
g2, rows2, _ = sn.seedset(F2)
check("pooled: a seed with a sub-2% second mode is still measured",
      math.isclose(float(rows2[1]['w_seeds'].split()[-1]), 0.005, abs_tol=3e-4))
F3 = [fit(toy(rng, [p, 1 - p], [1.0, 4.0]), i) for i, p in enumerate([0.6, 0.4, 0.45, 0.55, 0.3])]
g3, _, _ = sn.seedset(F3)
check("flips: 3 of 5 seeds prefer z 4 -> majority z 4, 2 flips", g3['n_flip'] == 2 and g3['majority'] == 1,
      f"majority {g3['majority']} n_flip {g3['n_flip']}")

# 3. yardsticks
check("dp_quoted = p(1-p) sqrt2 err", math.isclose(float(sn.dp_quoted(0.3, 0.1)), 0.21 * math.sqrt(2) * 0.1))
check("dp_draws = sqrt(p(1-p)/4000)", math.isclose(float(sn.dp_draws(0.5)), math.sqrt(0.25 / 4000)))
check("std/dp_quoted in the solution row", math.isclose(rows[0]['std_over_quoted'],
      rows[0]['w_std'] / float(sn.dp_quoted(rows[0]['w_mean'], 0.1)), rel_tol=1e-9))

# 4. pairs on synthetic Gaussian noise: w_seed = p + N(0, sigma), sigma = a sqrt(p(1-p))
a_true = 0.25
dws, ps, lzn = [], [], []
for i in range(300):
    p = rng.uniform(0.1, 0.9)
    s = a_true * math.sqrt(p * (1 - p))
    wa, wb = np.clip(p + s * rng.standard_normal(2), 0.03, 0.97)
    err = rng.uniform(0.05, 0.2)
    la, lb = 100 + err * rng.standard_normal(2)
    r = sn.pair(fit(toy(rng, [wa, 1 - wa], [0.5, 3.0]), 0, la, err), fit(toy(rng, [wb, 1 - wb], [0.5, 3.0]), 1, lb, err))
    dws.append(r['dw_main'])
    ps.append(r['w1_mean'])
    lzn.append(r['lz_norm'])
dws, ps = np.array(dws), np.array(ps)
sig_in = a_true * np.sqrt(np.mean(ps * (1 - ps)))
sig_out = np.sqrt(np.mean(dws ** 2) / 2)
check("pair: RMS(dw)/sqrt2 recovers sigma (10%)", abs(sig_out / sig_in - 1) < 0.1, f"{sig_out:.4f} vs {sig_in:.4f}")
M = sn.fit_noise_model(ps, dws ** 2 / 2)
check("noise model: a recovered (10%)", abs(M['a'] / a_true - 1) < 0.1, f"a = {M['a']:.3f}")
check("noise model: sigma_w kinds finite", np.isfinite(sn.sigma_w(0.3, M)) and np.isfinite(sn.sigma_w(0.3, M, 'binned')))
check("|dlogZ|/sqrt(e0^2+e1^2): median 0.674 (10%)", abs(np.median(lzn) / 0.6745 - 1) < 0.1,
      f"{np.median(lzn):.3f}")
# predict_seed_change: 50/50 split with a large a -> flips about half the time; 99/1 with a
# tiny a -> never; z50 moves only when the split changes
z = toy(rng, [0.5, 0.5], [1.0, 4.0])
pr = sn.predict_seed_change(z, 1.0, dict(a=0.3), n_mc=2000, rng=3)
check("predict: 50/50 flips ~half", 0.35 < pr['flip'].mean() < 0.65, f"{pr['flip'].mean():.2f}")
z = toy(rng, [0.97, 0.03], [1.0, 4.0])
pr = sn.predict_seed_change(z, 1.0, dict(a=0.01), n_mc=500, rng=3)
check("predict: 97/3 with a tiny noise never flips or changes outlier status",
      (~pr['flip']).all() and np.all(pr['out'] == pr['out_0']))
check("cdf_gap: identical 0, disjoint 1", sn.cdf_gap(z, z) == 0.0 and sn.cdf_gap(z, z + 20) == 1.0)

# 5. dropped vs unrepresented: fit JSONs read through fit_record
def fit_json(seed, unrep=None):
    ps = dict(log10_weight_fraction_dropped_discards=math.log10(0.3))
    if unrep is not None:
        ps.update(weight_fraction_unrepresented=unrep, dropped_represented_by='resampled' if unrep == 0 else 'none')
    d = dict(id='2', catalog='x_uds_y.fits', status='ok', logZ=100.0, logZ_err=0.1, settings=dict(seed=seed),
             prior_start=ps)
    return sn.fit_record(d, dict(names=np.array(['zred']), draws=toy(rng, [0.7, 0.3], [1.0, 4.0])[:, None]))


R0 = [fit_json(s, 0.0) for s in range(3)]
check("R8 fit: dropped 0.3 kept, unrepresented 0, represented_by read",
      math.isclose(R0[0]['dropped'], 0.3) and R0[0]['unrepresented'] == 0.0 and R0[0]['represented_by'] == 'resampled')
g5, _, _ = sn.seedset(R0)
check("R8 fits (dropped resampled in): galaxy clean", g5['clean'] and g5['n_unrepresented'] == 0
      and math.isclose(g5['dropped_max'], 0.3) and g5['unrepresented_max'] == 0.0 and g5['n_dropped'] == 3)
check("R8 fits: pair clean", sn.pair(R0[0], R0[1])['clean'])
R1 = [fit_json(s) for s in range(3)]
check("older fit (no key): unrepresented = dropped, galaxy affected",
      math.isclose(R1[0]['unrepresented'], 0.3) and R1[0]['represented_by'] is None and not sn.seedset(R1)[0]['clean']
      and not sn.pair(R1[0], R1[1])['clean'])
R2 = [fit_json(s, 0.3) for s in range(3)]
check("unrepresented 0.3: galaxy affected", not sn.seedset(R2)[0]['clean'] and sn.seedset(R2)[0]['n_unrepresented'] == 3)
check("one unrepresented seed among clean ones: affected", not sn.seedset(R0[:2] + R2[:1])[0]['clean'])
check("fit_record carries n_live and cost keys (NaN when absent)",
      math.isnan(R0[0]['n_live']) and all(math.isnan(R0[0][k]) for k in sn.COST_KEYS)
      and sn.fit_record(dict(id='3', settings=dict(seed=0, n_live=2000), wall_s=12.5))['n_live'] == 2000
      and sn.fit_record(dict(id='3', wall_s=12.5))['wall_s'] == 12.5)

print("RESULT: " + ("PASS" if not FAILS else "FAIL"))
sys.exit(1 if FAILS else 0)
