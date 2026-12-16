"""Analysis of a seed-repeat run of the NSS fitter: the same galaxies fitted with several seeds
(e.g. 127 spec-z galaxies x seeds 0-9), to measure how much the split of posterior weight between
redshift solutions, log Z and the photo-z metrics move when only the seed changes, what predicts
that spread, and what it means for a whole spec-z benchmark. Public: no survey paths or galaxy
data live here; callers pass the results, the sample table and optional extra inputs.

    python studies/analyze_seed_noise.py --shards RESULTS/RUN/shards --sample sample.csv --out DIR \\
        [--tag production] [--seeds 0-9] [--z1-dir DIR] [--z1-catalog NPZ] [--refit-gaps CSV]
    (or --folder DIR for the per-file layout <DIR>/<ID>_<TAG>_seed<S>.json + _draws.npz)

Inputs
  --sample CSV   one row per galaxy: id, z_spec (needed); field, stratum (main / named /
                 control; default main), control_kind, snr_tot, mag444, zbin, nm_sol2_w
                 (the earlier single-seed fit's second-solution weight; used for the controls)
                 are optional; missing values (NaN) are allowed everywhere but id.
  --z1-dir DIR   earlier single-seed fits of the same galaxies (<ID>_<TAG>_seed0.json +
                 _draws.npz): this run's seed 0 is compared with them (reproducibility).
  --z1-catalog NPZ   the draws of a whole spec-z benchmark for the catalogue-level prediction:
                 arrays z (N, n_draw), z_spec (N), optional dropped (N; fits dropping > 1% are
                 also shown without), field, id.
  --refit-gaps CSV   refits under other priors compared with the re-weighted production fit
                 (columns id, prior, ks_ref [, field]): judged against each named galaxy's own
                 seed-pair gap distribution.

Definitions (solutions, pooled boundaries, correct solution, p_true, outlier, yardsticks, noise
model, CDF gap): seed_noise.py module docstring. Here, in addition:
  affected   a galaxy where the stored draws of any seed leave out > 1% of the posterior
             (prior_start.weight_fraction_unrepresented, or the dropped share 10 **
             prior_start.log10_weight_fraction_dropped_discards for fits written before the
             fitter represented the dropped discards in the stored draws); its stored split is
             biased and looks falsely stable, so it is reported separately and kept out of all
             main numbers. A seed that drops > 1% but has the dropped part resampled into its
             stored draws is not affected; the dropped share is still reported.
  flips      seeds whose heaviest pooled solution differs from the majority; pair flips = the
             fraction of the n(n-1)/2 seed pairs that prefer different solutions.
  separation |log10(1 + z1) - log10(1 + z2)| of the two heaviest pooled solutions.
  model      sigma_w(p) = a sqrt(p (1 - p)); a_ref (default 0.145, from 870 independent
             two-seed pairs of an earlier load test) gives the reference prediction; the model
             is also refitted here from the per-galaxy stds (clean galaxies, all strata).

Outputs in --out: numbers.txt (plain language, each number with its yardstick), galaxies.csv
(one row per galaxy), solutions.csv (one row per pooled solution), c_*.csv, d_*.csv, e_*.csv,
f_*.csv, g_*.csv, and PNGs (strips_*.png, c_predictors_*.png, d_catalogue.png, d_z1_prediction.png,
e_controls.png, f_named_verdicts.png, f_named_cdfs.png).
"""
import argparse
import glob
import json
import math
import os
import re
import sys
import time
import zlib
from collections import Counter

import numpy as np
import pandas as pd

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import seed_noise as sn  # noqa: E402
import photoz_metrics as pm  # noqa: E402

A_REF = 0.145
BLUE, ORANGE, AQUA, VIOLET, RED = sn.COLORS
GREY = '#888888'
INK = '#191919'


# ============================================================================ helpers
class Say:
    def __init__(self):
        self.L = []

    def __call__(self, t=''):
        print(t)
        self.L.append(t)

    def write(self, path):
        with open(path, 'w') as fh:
            fh.write('\n'.join(self.L) + '\n')


def pct(a, b):
    return f'{100 * a / b:.0f}%' if b else 'n/a'


def binom_err(k, n):
    if not n:
        return np.nan
    p = k / n
    return math.sqrt(p * (1 - p) / n)


def fnum(x, f='.3f'):
    if x is None or not np.isfinite(x):
        w = re.match(r'^(\d+)', f)
        return 'n/a'.rjust(int(w.group(1)) if w else 0)
    return format(x, f)


def parse_seeds(s):
    if not s:
        return None
    out = set()
    for part in s.split(','):
        if '-' in part:
            a, b = part.split('-')
            out.update(range(int(a), int(b) + 1))
        elif part.strip():
            out.add(int(part))
    return sorted(out)


def zbin_label(z):
    if not np.isfinite(z):
        return 'no z_spec'
    for lab, m in pm.bin_masks([z], pm.Z_BINS):
        if m[0]:
            return lab
    return '?'


def ref_model(a):
    return dict(a=a)


def spearman(x, y):
    from scipy import stats
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5:
        return np.nan, np.nan, int(m.sum())
    r = stats.spearmanr(x[m], y[m])
    return float(r.statistic if hasattr(r, 'statistic') else r[0]), float(r.pvalue if hasattr(r, 'pvalue') else r[1]), int(m.sum())


def ols(y, X, names):
    """OLS with an intercept; returns dict(coef, se, names, r2, n) or None if too few rows."""
    y = np.asarray(y, float)
    X = np.column_stack([np.asarray(c, float) for c in X])
    m = np.isfinite(y) & np.isfinite(X).all(1)
    n, k = int(m.sum()), X.shape[1] + 1
    if n < k + 3:
        return None
    A = np.column_stack([np.ones(n), X[m]])
    b, *_ = np.linalg.lstsq(A, y[m], rcond=None)
    res = y[m] - A @ b
    s2 = res @ res / (n - k)
    cov = s2 * np.linalg.inv(A.T @ A)
    ss = ((y[m] - y[m].mean()) ** 2).sum()
    return dict(coef=b, se=np.sqrt(np.diag(cov)), names=['intercept'] + list(names), n=n,
                r2=float(1 - (res @ res) / ss) if ss > 0 else np.nan, resid_sd=float(math.sqrt(s2)))


# ============================================================================ reading
def shard_states(sdir, tag):
    from minerva_nss.production_run import shards
    c, bad = Counter(), []
    for name in shards.list_shards(sdir):
        I = shards.read_index(shards.paths(sdir, name)[1])
        if I is None:
            continue
        for stem, e in I['fits'].items():
            m = sn.STEM_RE.match(stem)
            if not m or (tag and m.group(2) != tag):
                continue
            c[e.get('state')] += 1
            if e.get('state') != 'DONE':
                bad.append(f'{stem} ({e.get("state")}: {e.get("reason", "")})')
    return c, bad


def load_fits(args):
    if args.shards:
        F = sn.read_shards(args.shards, prior=args.tag, need_draws=False)
    else:
        F = sn.read_folder(args.folder, pattern=f'*_{args.tag}_seed*.json', need_draws=False)
    for f in F:
        if f['z'] is not None:
            f['z'] = np.asarray(f['z'], np.float64)
    return F


def load_sample(path):
    S = pd.read_csv(path, dtype={'id': str})
    if 'id' not in S or 'z_spec' not in S:
        raise SystemExit('--sample needs at least the columns id and z_spec')
    S['id'] = S.id.str.strip()
    for c, d in (('field', '?'), ('stratum', 'main'), ('control_kind', '')):
        if c not in S:
            S[c] = d
        S[c] = S[c].fillna(d).astype(str)
    for c in ('snr_tot', 'mag444', 'nm_sol2_w', 'z_spec'):
        if c not in S:
            S[c] = np.nan
        S[c] = pd.to_numeric(S[c], errors='coerce')
    S['z_spec'] = S.z_spec.where(S.z_spec > 0)
    if 'zbin' not in S:
        S['zbin'] = [zbin_label(z) for z in S.z_spec]
    S['zbin'] = S.zbin.fillna('no z_spec').astype(str)
    return S


# ============================================================================ per galaxy
def galaxy_set(fits, row, M_ref):
    """Seed-set numbers of one galaxy (seedset() plus the extras of this analysis)."""
    zs = row.z_spec
    g, rows, P = sn.seedset(fits, zs)
    W, sol = P['W'], P['sol']
    n = len(fits)
    kc = sn.correct_segment(P, zs)
    pref = [max(sol, key=lambda k: W[i, k]) if sol else -1 for i in range(n)]
    npair = n * (n - 1) // 2
    dis = sum(pref[i] != pref[j] for i in range(n) for j in range(i + 1, n))
    z50 = np.array([np.median(f['z']) for f in fits])
    out = np.array([sn.is_outlier(v, zs) for v in z50])
    pt = np.array([sn.p_true(f['z'], zs) for f in fits])
    x = np.log10(1 + P['zmed'])
    sep = float(abs(x[sol[0]] - x[sol[1]])) if len(sol) >= 2 else np.nan
    wmain = float(np.mean(W[:, sol[0]])) if sol else 1.0
    wsec = float(np.mean(W[:, sol[1]])) if len(sol) >= 2 else 0.0
    pc = g['w_correct']
    le = g['logZ_err_mean']
    g.update(stratum=row.stratum, control_kind=row.control_kind, zbin=row.zbin, snr_tot=row.snr_tot,
             mag444=row.mag444, nm_sol2_w=row.nm_sol2_w, affected=not g['clean'], sep=sep,
             ratio=wsec / wmain if wmain > 0 else np.nan,
             pair_flip_frac=dis / npair if npair else np.nan,
             w_correct_seeds=' '.join(f'{v:.4f}' for v in W[:, kc]) if kc is not None else '',
             p_true_seeds=' '.join(f'{v:.4f}' for v in pt), z50_seeds=' '.join(f'{v:.4f}' for v in z50),
             outlier_seeds=' '.join('' if not np.isfinite(v) else str(int(v)) for v in out),
             pref_seeds=' '.join(str(sol.index(k) + 1) if k in sol else '0' for k in pref),
             c_dp_quoted=float(sn.dp_quoted(pc, le)) if np.isfinite(pc) else np.nan,
             c_dp_draws=float(sn.dp_draws(pc)) if np.isfinite(pc) else np.nan,
             c_model=float(sn.sigma_w(pc, M_ref)) if np.isfinite(pc) else np.nan,
             m_model=float(sn.sigma_w(1 - g['w_minor'], M_ref)))
    g['c_pass'] = bool(g['w_correct_std'] <= sn.CRIT_STD) if np.isfinite(g['w_correct_std']) else None
    for k, d in (('c_std_over_quoted', 'c_dp_quoted'), ('c_std_over_draws', 'c_dp_draws'),
                 ('c_std_over_model', 'c_model')):
        g[k] = g['w_correct_std'] / g[d] if (np.isfinite(g['w_correct_std']) and g[d] > 0) else np.nan
    g['m_std_over_model'] = g['w_minor_std'] / g['m_model'] if g['m_model'] > 0 else np.nan
    for r in rows:
        r['model'] = float(sn.sigma_w(r['w_mean'], M_ref))
        r['std_over_model'] = r['w_std'] / r['model'] if r['model'] > 0 else np.nan
        r['affected'] = not g['clean']
        r['stratum'] = row.stratum
    extra = dict(P=P, z50=z50, out=out, pt=pt, pref=pref, kc=kc)
    return g, rows, extra


# ============================================================================ plots
def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    return plt


def _plain_log(ax, which='xy'):
    """Plain numbers (0.1, 1, 100) instead of 10^k labels on log axes; no minor-tick labels."""
    from matplotlib.ticker import FuncFormatter, NullFormatter
    fmt = FuncFormatter(lambda v, _: f'{v:g}')
    for a, sc in (('x', ax.get_xscale()), ('y', ax.get_yscale())):
        if a in which and sc == 'log':
            axis = ax.xaxis if a == 'x' else ax.yaxis
            axis.set_major_formatter(fmt)
            lo, hi = ax.get_xlim() if a == 'x' else ax.get_ylim()
            short = lo > 0 and hi / lo < 12          # less than about a decade: label the minor ticks too
            axis.set_minor_formatter(FuncFormatter(lambda v, _: f'{v:.2g}') if short else NullFormatter())


def _title(fig, text, width_in, top_in, fontsize=9):
    """Suptitle wrapped to the figure width; returns the rect top for tight_layout."""
    import textwrap
    lines = textwrap.wrap(text, max(40, int(width_in * 72 / (0.55 * fontsize))))
    fig.suptitle('\n'.join(lines), fontsize=fontsize)
    h = fig.get_figheight()
    return 1 - (len(lines) * fontsize * 1.35 / 72 + 0.15) / h


def strip_panel(ax, srows, gal, M_ref, rng):
    """Weights per seed of each pooled solution (z order): +-0.10 criterion (light), +-model
    sigma (mid grey), mean (black line)."""
    srows = sorted(srows, key=lambda r: r['z_sol'])
    for j, r in enumerate(srows):
        ws = np.array([float(v) for v in str(r['w_seeds']).split()])
        ax.add_patch(sn._rect(j - 0.38, r['w_mean'] - sn.CRIT_STD, 0.76, 2 * sn.CRIT_STD, '#e8e8e8'))
        s = float(sn.sigma_w(r['w_mean'], M_ref))
        ax.add_patch(sn._rect(j - 0.30, r['w_mean'] - s, 0.60, 2 * s, '#bdbdbd'))
        col = ORANGE if r['correct'] else BLUE
        ax.scatter(j + rng.uniform(-0.12, 0.12, ws.size), ws, s=16, color=col, edgecolor='white', lw=0.5, zorder=3)
        ax.plot([j - 0.38, j + 0.38], [r['w_mean']] * 2, color=INK, lw=1.1, zorder=4)
    ax.set_xticks(range(len(srows)))
    ax.set_xticklabels([f'z {r["z_sol"]:.2f}' + (' ✓' if r['correct'] else '') for r in srows], fontsize=7.5)
    ax.set_xlim(-0.6, max(len(srows), 1) - 0.4)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(axis='y', alpha=0.3)
    zt = f'z_spec {gal["z_spec"]:.2f}' if np.isfinite(gal['z_spec']) else 'no z_spec'
    tag = '' if gal['stratum'] == 'main' else f' [{gal["stratum"]}]'
    aff = '  AFFECTED' if gal['affected'] else ''
    ax.set_title(f'{gal["field"]} {gal["id"]}{tag}{aff}\n{zt}; flips {gal["n_flip"]}/{gal["n_seeds"]}; '
                 f'R {gal["R"]:.1f}', fontsize=8, color=RED if gal['affected'] else INK)


def plot_strips(out, gal, sol, M_ref, nseed_txt):
    plt = _plt()
    order = [z for z in list(dict.fromkeys(sorted(gal.zbin.unique(), key=_zkey)))]
    files = []
    for zb in order:
        g = gal[gal.zbin == zb].sort_values(['n_sol', 'w_minor'], ascending=[False, False])
        n = len(g)
        nc = max(4, min(6, n))
        nr = int(math.ceil(n / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(2.9 * nc, 2.35 * nr + 1.0), squeeze=False)
        rng = np.random.default_rng(0)
        for ax, r in zip(axs.ravel(), g.to_dict('records')):
            strip_panel(ax, sol[sol.id == r['id']].to_dict('records'), r, M_ref, rng)
        for ax in axs.ravel()[n:]:
            ax.axis('off')
        for ax in axs[:, 0]:
            ax.set_ylabel('solution weight')
        top = _title(fig, f'z_spec bin {zb}: weight of each pooled redshift solution, one point per seed ({nseed_txt}); '
                          f'orange = contains z_spec. Black: mean; light grey ±0.10 criterion; dark grey ±σ of the noise '
                          f'model ({M_ref["a"]:.3f}·√(p(1−p))). Red title = affected (stored draws of a seed leave out > 1%).', 2.9 * nc, 0)
        fig.tight_layout(rect=(0, 0, 1, top))
        fn = f'strips_{re.sub("[^0-9A-Za-z.]+", "_", zb).strip("_")}.png'
        fig.savefig(os.path.join(out, fn), dpi=95)
        plt.close(fig)
        files.append(fn)
    return files


def _zkey(lab):
    m = re.match(r'^[<>]?=?(\d+(\.\d+)?)', lab)
    if lab.startswith('<'):
        return -1.0
    return float(m.group(1)) if m else 1e9


# ============================================================================ sections
def sec_a(say, F, S, args, key_of, expected):
    say('=' * 96)
    say('(a) What was read')
    say('=' * 96)
    if args.shards:
        st, bad = shard_states(args.shards, args.tag)
        say(f'Shard index entries for prior "{args.tag}": ' + ', '.join(f'{k} {v}' for k, v in sorted(st.items()))
            + (f'. Not DONE: {"; ".join(bad[:10])}' + (' ...' if len(bad) > 10 else '') if bad else '.'))
    stc = Counter(f['status'] for f in F)
    nodraw = sum(f['z'] is None for f in F)
    say(f'Fits read: {len(F)}; status ' + ', '.join(f'{k} {v}' for k, v in sorted(stc.items()))
        + f'; without draws {nodraw}. Seeds expected per galaxy: {len(expected)} ({min(expected)}-{max(expected)}).')
    insample = [f for f in F if key_of(f) is not None]
    if len(insample) < len(F):
        say(f'  {len(F) - len(insample)} fits belong to galaxies not in the sample table and are ignored.')
    G = {}
    for f in insample:
        if f['status'] == 'ok' and f['z'] is not None:
            G.setdefault(key_of(f), []).append(f)
    for k in G:
        G[k].sort(key=lambda r: r['seed'])
    miss = []
    for r in S.itertuples():
        have = {f['seed'] for f in G.get(r.Index, [])}
        m = sorted(set(expected) - have)
        if m:
            miss.append((r, m))
    say(f'Galaxies in the sample: {len(S)}; with all {len(expected)} seeds ok: {len(S) - len(miss)}; missing some: '
        f'{len(miss)}' + (': ' + ', '.join(f'{r.field} {r.id} (seeds {",".join(map(str, m))})' for r, m in miss[:25])
                          + (' ...' if len(miss) > 25 else '') if miss else '.'))
    d = np.array([f['dropped'] for f in insample if f['status'] == 'ok'])
    u = np.array([sn.unrepresented(f) for f in insample if f['status'] == 'ok'])
    if d.size:
        big = d > sn.DROP_MAX
        say(f'Dropped posterior share (10**log10_weight_fraction_dropped_discards) over {d.size} ok fits: median '
            f'{np.median(d):.1e}, 90th pct {np.quantile(d, .9):.1e}, max {d.max():.2f}; > 1% in {int(big.sum())} '
            f'fits ({pct(big.sum(), d.size)}); of these, represented in the stored draws (resampled): '
            f'{int((big & (u <= sn.DROP_MAX)).sum())}; unrepresented > 1%: {int((big & (u > sn.DROP_MAX)).sum())}.')
    return G


def sec_b(say, gal, sol, M_ref):
    say('\n' + '=' * 96)
    say('(b) Per galaxy: weight of the solution containing z_spec across seeds (pooled boundaries), log Z, flips')
    say('=' * 96)
    aff = gal[gal.affected]
    say(f'Affected galaxies (the stored draws of some seed leave out > 1%; stored split biased, looks falsely stable; '
        f'kept out of every number below): {len(aff)}' + (': ' + ', '.join(
            f'{r.field} {r.id} [{r.stratum}] ({r.n_unrepresented}/{r.n_seeds} seeds, max dropped {100 * r.dropped_max:.0f}%)'
            for r in aff.itertuples()) if len(aff) else '.'))
    C = gal[~gal.affected]
    say(f'Clean galaxies: {len(C)} (' + ', '.join(f'{s} {int((C.stratum == s).sum())}' for s in ('main', 'named', 'control')) + ').')
    for lab, d in (('main', C[C.stratum == 'main']), ('named', C[C.stratum == 'named']),
                   ('control', C[C.stratum == 'control']), ('all clean', C)):
        if not len(d) or (lab == 'all clean' and C.stratum.nunique() == 1):
            continue
        c = d[np.isfinite(d.w_correct_std)]
        two = d[d.n_sol >= 2]
        say(f'\n  [{lab}] {len(d)} galaxies; pooled solutions: 1: {int((d.n_sol == 1).sum())}, 2: {int((d.n_sol == 2).sum())}, '
            f'>=3: {int((d.n_sol >= 3).sum())}; z_spec in a solution: {len(c)}.')
        if len(c):
            s = c.w_correct_std
            say(f'    std across seeds of the correct-solution weight: median {s.median():.3f}, 90th pct {s.quantile(.9):.3f}, '
                f'max {s.max():.3f}; criterion std <= 0.10 met by {int((s <= 0.10).sum())} of {len(c)} '
                f'({pct((s <= 0.10).sum(), len(c))}).')
            cc = c[c.n_sol >= 2]
            if len(cc):
                say(f'    of these, two-or-more-solution galaxies ({len(cc)}): std median {cc.w_correct_std.median():.3f}; in units of the '
                    f'quoted-logZ yardstick dp_quoted median {cc.c_std_over_quoted.median():.1f}x, of the 4000-draw floor '
                    f'{cc.c_std_over_draws.median():.1f}x, of the noise model ({M_ref["a"]:.3f}·√(p(1−p))) '
                    f'{cc.c_std_over_model.median():.2f}x (16-84th pct {cc.c_std_over_model.quantile(.16):.2f}-'
                    f'{cc.c_std_over_model.quantile(.84):.2f}).')
            pt = c.p_true_std
            say(f'    p_true (draws within 0.15 of z_spec): std across seeds median {pt.median():.3f}, max {pt.max():.3f}.')
        if len(two):
            say(f'    minor weight (outside the main solution) of two+-solution galaxies: std median '
                f'{two.w_minor_std.median():.3f}, max {two.w_minor_std.max():.3f}; observed / model median '
                f'{two.m_std_over_model.median():.2f}.')
        fl = d[d.n_flip > 0]
        say(f'    preferred-solution flips: {len(fl)} of {len(d)} galaxies have at least one seed off the majority; seed pairs '
            f'that disagree: {100 * d.pair_flip_frac.mean():.1f}% of all pairs (mean over galaxies).')
        R = d.R
        say(f'    log Z: R = std(log Z) / mean quoted error, median {R.median():.2f} (honest error: 1; 16-84th pct '
            f'{R.quantile(.16):.2f}-{R.quantile(.84):.2f}); std(log Z) median {d.logZ_std.median():.3f} vs quoted '
            f'{d.logZ_err_mean.median():.3f} nats.')
        z = d[np.isfinite(d.z_spec)]
        mixed = z[(z.n_outlier > 0) & (z.n_outlier < z.n_seeds)]
        say(f'    outlier (|dz|/(1+z) > 0.15) across seeds: always {int((z.n_outlier == z.n_seeds).sum())}, never '
            f'{int((z.n_outlier == 0).sum())}, in some seeds only {len(mixed)}'
            + (': ' + ', '.join(f'{r.id} ({r.n_outlier}/{r.n_seeds})' for r in mixed.itertuples()) if len(mixed) else '') + '.')
    bad = C[(C.w_correct_std > 0.10) | (C.n_flip > 0)].sort_values('w_correct_std', ascending=False)
    if len(bad):
        say('\n  Clean galaxies failing the 0.10 criterion or flipping (galaxy: correct-solution mean ± std, model σ, flips, R):')
        for r in bad.itertuples():
            say(f'    {r.field} {r.id} [{r.stratum}] z_spec {fnum(r.z_spec, ".2f")}: {fnum(r.w_correct)} ± {fnum(r.w_correct_std)} '
                f'(model {fnum(r.c_model)}), flips {r.n_flip}/{r.n_seeds}, R {r.R:.2f}')
    if len(aff):
        say(f'\n  Affected galaxies, for reference only: std of the correct-solution weight median '
            f'{aff.w_correct_std.median():.3f}; R median {aff.R.median():.2f}.')


PRED = (('w_minor', 'mean minor weight'), ('sep', 'separation of the two main solutions, dex in 1+z'),
        ('snr_tot', 'total S/N'), ('z_spec', 'z_spec'))


def sec_c(say, gal, out, M_ref):
    say('\n' + '=' * 96)
    say('(c) What predicts the spread (clean galaxies with two or more pooled solutions; R: all clean galaxies)')
    say('=' * 96)
    C = gal[~gal.affected].copy()
    T = C[C.n_sol >= 2].copy()
    ys = (('w_correct_std', 'std of the correct-solution weight', T),
          ('w_minor_std', 'std of the minor weight', T),
          ('c_std_over_model', 'correct-solution std / model σ', T),
          ('R', 'log Z R', C))
    xs = (('w_minor', 'mean minor weight'), ('ratio', 'weight ratio second / main'), ('sep', 'separation'),
          ('snr_tot', 'total S/N'), ('z_spec', 'z_spec'))
    rows = []
    say('  Spearman rank correlation rho (p value, N); |rho| near 0 = no ordering:')
    say(f'  {"":38s} ' + ' '.join(f'{lab:>22s}' for _, lab in xs))
    for yk, ylab, D in ys:
        cells = []
        for xk, xlab in xs:
            rho, p, n = spearman(D[xk], D[yk])
            rows.append(dict(y=yk, x=xk, rho=rho, p=p, N=n))
            cells.append(f'{fnum(rho, "+.2f")} ({fnum(p, ".1g")},{n:3d})')
        say(f'  {ylab:38s} ' + ' '.join(f'{c:>22s}' for c in cells))
    pd.DataFrame(rows).to_csv(os.path.join(out, 'c_correlations.csv'), index=False)
    say('  (several tests on ~100 galaxies: a single p ~ 0.01-0.05 is weak evidence; the predictors are correlated '
        'with each other, e.g. S/N with z.)')
    regs = []
    for yk, pk, lab in (('w_correct_std', 'w_correct', 'correct-solution weight'), ('w_minor_std', None, 'minor weight')):
        p = T[pk].values if pk else 1 - T.w_minor.values
        y = np.log(T[yk].values / np.sqrt(np.clip(p * (1 - p), 1e-12, None)))
        y[~(T[yk].values > 0)] = np.nan
        r = ols(y, [np.log10(T.snr_tot.values), T.sep.values, T.z_spec.values], ['log10 S/N', 'separation', 'z_spec'])
        if r is None:
            say(f'  Regression of log(std / √(p(1−p))) for the {lab}: too few galaxies with all predictors (S/N, separation, z_spec).')
            continue
        say(f'  Regression (descriptive only; N {r["n"]}) of ln(std / √(p(1−p))), {lab}: ' + '; '.join(
            f'{nm} {c:+.3f} ± {s:.3f}' for nm, c, s in zip(r['names'], r['coef'], r['se']))
            + f'; R² {r["r2"]:.2f}; residual scatter {r["resid_sd"]:.2f} (a factor {math.exp(r["resid_sd"]):.1f}). '
            f'The intercept is ln a at log S/N = 0, separation 0, z 0; ln {M_ref["a"]:.3f} = {math.log(M_ref["a"]):.2f}.')
        for nm, c, s in zip(r['names'], r['coef'], r['se']):
            regs.append(dict(y=yk, term=nm, coef=c, se=s, N=r['n'], r2=r['r2']))
    pd.DataFrame(regs).to_csv(os.path.join(out, 'c_regression.csv'), index=False)
    plot_predictors(out, T, C, M_ref)


def plot_predictors(out, T, C, M_ref):
    plt = _plt()
    for fn, ycols, ylab, D, ref in (
            ('c_predictors_weight.png', (('c_std_over_model', 'correct-solution weight', ORANGE, 'o'),
                                         ('m_std_over_model', 'minor weight', BLUE, 's')),
             f'observed std across seeds / noise-model σ ({M_ref["a"]:.3f}·√(p(1−p)))', T, 1.0),
            ('c_predictors_logZ_R.png', (('R', 'log Z R', VIOLET, 'o'),), 'R = std(log Z) / mean quoted log Z error', C, 1.0)):
        fig, axs = plt.subplots(2, 2, figsize=(11, 8.5))
        for ax, (xk, xl) in zip(axs.ravel(), PRED):
            for yk, lab, col, mk in ycols:
                x, y = D[xk].values.astype(float), D[yk].values.astype(float)
                if xk == 'w_minor':
                    x = np.clip(x, 1e-3, None)
                y = np.clip(y, 0.02, None)
                rho, p, n = spearman(x, y)
                ax.scatter(x, y, s=34, color=col, marker=mk, edgecolor='white', lw=0.5, alpha=0.85,
                           label=f'{lab}: ρ {fnum(rho, "+.2f")}, p {fnum(p, ".2g")}, N {n}')
            ax.axhline(ref, color=INK, lw=1, ls='--')
            xv = D[xk].values.astype(float)
            if not (np.isfinite(xv) & (xv > 0)).any():
                ax.text(0.5, 0.5, f'no {xl} values', transform=ax.transAxes, ha='center', color=GREY)
            elif xk in ('w_minor', 'snr_tot'):
                ax.set_xscale('log')
            ax.set_yscale('log')
            _plain_log(ax)
            ax.set_xlabel(xl + (' (< 1e-3 at 1e-3)' if xk == 'w_minor' else ''))
            ax.set_ylabel(ylab, fontsize=8)
            ax.legend(fontsize=7.5, loc='upper left')
            ax.grid(alpha=0.25)
        fig.suptitle('What predicts the seed spread? Clean galaxies' + (' with two or more pooled solutions'
                                                                         if 'weight' in fn else '') +
                     '. Dashed: ' + ('the noise model (ratio 1)' if 'weight' in fn else 'an honest quoted error (R = 1)')
                     + '. Values < 0.02 plotted at 0.02.', fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(os.path.join(out, fn), dpi=100)
        plt.close(fig)


def per_seed_metrics(zs, Z50, nboot):
    """[(bin label, seed index, metrics dict)] incl. 'all'."""
    rows = []
    for lab, m in pm.bin_masks(zs, pm.Z_BINS) + [('all', np.ones(len(zs), bool))]:
        for s in range(Z50.shape[1]):
            mm = pm.metrics(zs[m], Z50[m, s], nboot=nboot if m.sum() > 1 else 0)
            rows.append(dict(zbin=lab, seed_i=s, **{k: mm[k] for k in ('N', 'n_out', 'f_out', 'f_out_err', 'nmad', 'nmad_err')}))
    return pd.DataFrame(rows)


def sec_d(say, gal, ext, out, args, M_ref, seeds):
    say('\n' + '=' * 96)
    say('(d) Catalogue-level effect: outlier fraction and sigma_NMAD per seed (main stratum, clean, all seeds present)')
    say('=' * 96)
    D = gal[(gal.stratum == 'main') & np.isfinite(gal.z_spec)]
    full = D[D.n_seeds == len(seeds)]
    clean = full[~full.affected]
    say(f'  Main stratum with z_spec: {len(D)}; with all {len(seeds)} seeds: {len(full)}; of these affected: '
        f'{int(full.affected.sum())} (left out); used: {len(clean)}. NOTE: the main sample was selected to have two '
        f'solutions, so its outlier rate is NOT the catalogue\'s; what matters is the seed-to-seed spread.')
    if len(clean) < 2:
        say('  Too few galaxies.')
        return None
    zs = clean.z_spec.values
    Z50 = np.array([ext[i]['z50'] for i in clean.index])
    T = per_seed_metrics(zs, Z50, args.nboot)
    T.to_csv(os.path.join(out, 'd_per_seed.csv'), index=False)
    say(f'  {"z bin":7s} {"N":>4s} {"f_out min-max":>14s} {"std":>6s} {"binom err":>9s} {"std/err":>7s} | '
        f'{"NMAD min-max":>15s} {"std":>7s} {"boot err":>8s} {"std/err":>7s} | {"mixed":>5s}')
    summ = []
    outl = np.array([ext[i]['out'] for i in clean.index])
    mixed_all = (outl.sum(1) > 0) & (outl.sum(1) < outl.shape[1])
    for lab, m in pm.bin_masks(zs, pm.Z_BINS) + [('all', np.ones(len(zs), bool))]:
        t = T[T.zbin == lab]
        n = int(t.N.iloc[0])
        if n == 0:
            say(f'  {lab:7s} {0:4d}   (no galaxies)')
            summ.append(dict(zbin=lab, N=0))
            continue
        fo, fe, nm, ne = t.f_out.values, t.f_out_err.values, t.nmad.values, t.nmad_err.values
        mx = int(mixed_all[m].sum())
        r = dict(zbin=lab, N=n, fout_min=fo.min(), fout_max=fo.max(), fout_mean=fo.mean(), fout_std=fo.std(ddof=1),
                 fout_err=np.nanmean(fe), nmad_min=np.nanmin(nm) if np.isfinite(nm).any() else np.nan,
                 nmad_max=np.nanmax(nm) if np.isfinite(nm).any() else np.nan, nmad_mean=np.nanmean(nm) if np.isfinite(nm).any() else np.nan,
                 nmad_std=np.nanstd(nm, ddof=1) if np.isfinite(nm).sum() > 1 else np.nan,
                 nmad_err=np.nanmean(ne) if np.isfinite(ne).any() else np.nan, n_mixed=mx)
        summ.append(r)
        say(f'  {lab:7s} {n:4d} {100 * r["fout_min"]:5.1f}-{100 * r["fout_max"]:5.1f}% {100 * r["fout_std"]:5.1f}% '
            f'{100 * r["fout_err"]:8.1f}% {fnum(r["fout_std"] / r["fout_err"] if r["fout_err"] > 0 else np.nan, "7.2f")} | '
            f'{fnum(r["nmad_min"], ".4f")}-{fnum(r["nmad_max"], ".4f")} {fnum(r["nmad_std"], "7.4f")} {fnum(r["nmad_err"], "8.4f")} '
            f'{fnum(r["nmad_std"] / r["nmad_err"] if r["nmad_err"] and r["nmad_err"] > 0 else np.nan, "7.2f")} | {mx:5d}')
    S = pd.DataFrame(summ)
    S.to_csv(os.path.join(out, 'd_by_zbin.csv'), index=False)
    say(f'  (std = spread of the {len(seeds)} per-seed values; binom err = sqrt(p(1-p)/N), the sampling error of the '
        f'outlier fraction; boot err = bootstrap error of NMAD; std/err < 1: the seed changes less than the sample size '
        f'already allows. mixed = galaxies that are outliers in some seeds but not all.)')
    say(f'  Galaxies that are outliers in some seeds but not all: {int(mixed_all.sum())} of {len(clean)} '
        f'({pct(mixed_all.sum(), len(clean))}).')
    affm = full[full.affected]
    if len(affm):
        ao = [ext[i]['out'] for i in affm.index]
        say(f'  Affected main galaxies (not used above): {len(affm)}; outliers in some seeds but not all: '
            f'{sum(0 < np.nansum(o) < len(o) for o in ao)}.')
    plot_catalogue(out, T, S, len(seeds))
    return clean


def plot_catalogue(out, T, S, nseed):
    plt = _plt()
    labs = [lab for lab, _ in pm.bin_masks([0.0], pm.Z_BINS)] + ['all']
    fig, axs = plt.subplots(2, 1, figsize=(12, 8.5), sharex=True)
    rng = np.random.default_rng(1)
    for ax, col, ecol, lab, scale in ((axs[0], 'f_out', 'f_out_err', 'outlier fraction (%)', 100),
                                      (axs[1], 'nmad', 'nmad_err', 'σ_NMAD', 1)):
        for i, zb in enumerate(labs):
            t = T[T.zbin == zb]
            if not len(t) or t.N.iloc[0] == 0:
                ax.text(i, 0, 'N 0', ha='center', fontsize=7.5, color=GREY)
                continue
            v = scale * t[col].values
            ax.scatter(i + rng.uniform(-0.15, 0.15, v.size), v, s=18, color=BLUE, edgecolor='white', lw=0.5, zorder=3)
            mu = np.nanmean(v) if np.isfinite(v).any() else np.nan
            e = scale * np.nanmean(t[ecol].values) if np.isfinite(t[ecol].values).any() else np.nan
            if np.isfinite(mu):
                ax.errorbar(i + 0.3, mu, yerr=e if np.isfinite(e) else None, color=INK, capsize=4, lw=1.3, marker='_', ms=10)
            if col == 'f_out':
                ax.text(i, -6, f'N {int(t.N.iloc[0])}', ha='center', fontsize=7.5, color='#555555')
        ax.set_ylabel(lab)
        ax.grid(axis='y', alpha=0.3)
    axs[0].set_ylim(-9, max(10, axs[0].get_ylim()[1]))
    axs[1].set_xticks(range(len(labs)))
    axs[1].set_xticklabels(labs, rotation=30)
    axs[1].set_xlabel('z_spec bin')
    axs[0].set_title(f'Main stratum (selected to have two solutions; not the catalogue rate): one dot per seed ({nseed} seeds).\n'
                     f'Black bar: mean over seeds ± binomial error (top) / bootstrap error (bottom)', fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'd_catalogue.png'), dpi=100)
    plt.close(fig)


def predict_check(say, clean, ext, Mnew):
    """In-sample check: expected outlier-status changes and flips per seed pair predicted from each
    galaxy's first seed vs observed (mean over all seed pairs)."""
    po, pf, oo, of = [], [], [], []
    for i, r in clean.iterrows():
        e = ext[i]
        z0 = e['fits'][0]['z']
        pr = sn.predict_seed_change(z0, r.z_spec, Mnew, kind='binned', n_mc=400, rng=zlib.crc32(str(r.id).encode()))
        po.append(np.mean(pr['out'] != pr['out_0']))
        pf.append(pr['flip'].mean())
        n, k = len(e['out']), np.nansum(e['out'])
        oo.append(k * (n - k) / (n * (n - 1) / 2))
        of.append(r.pair_flip_frac)
    say(f'  In-sample check of the refitted model (binned) on the {len(clean)} galaxies above, per seed pair: expected '
        f'outlier-status changes {np.sum(po):.1f} (observed {np.sum(oo):.1f}, mean over all pairs); expected preferred-solution '
        f'flips {np.sum(pf):.1f} (observed {np.sum(of):.1f}). The model was fitted to these galaxies\' weights, not to '
        f'their outlier changes, but this is not an independent test.')


def sec_d_z1(say, gal, ext, clean, out, args, M_ref):
    C = gal[~gal.affected]
    Mnew = sn.fit_noise_model(1 - C.w_minor.values, C.w_minor_std.values ** 2)
    Cm = C[C.stratum == 'main']
    Mmain = sn.fit_noise_model(1 - Cm.w_minor.values, Cm.w_minor_std.values ** 2) if len(Cm) else dict(a=np.nan)
    say(f'\n  Noise model refitted from the per-galaxy stds (clean galaxies, all strata, N {len(C)}): a = {Mnew["a"]:.3f} '
        f'(main stratum alone {Mmain["a"]:.3f}; reference {M_ref["a"]:.3f} from independent seed pairs). Binned RMS '
        f'(minor share bin: value, N): ' + ', '.join(
            f'{lo:g}-{hi:g}: {fnum(r, ".3f")} ({n})' for lo, hi, r, n in zip(Mnew['edges'][:-1], Mnew['edges'][1:], Mnew['rms'], Mnew['n'])))
    if clean is not None and len(clean):
        predict_check(say, clean, ext, Mnew)
    if not args.z1_catalog:
        say('  (No --z1-catalog given: the benchmark-level prediction is skipped.)')
        return Mnew
    d = np.load(args.z1_catalog, allow_pickle=False)
    Z = d['z']
    zsv = np.asarray(d['z_spec'], float)
    drop = np.asarray(d['dropped'], float) if 'dropped' in d.files else np.zeros(len(zsv))
    N = len(zsv)
    ok = np.isfinite(zsv) & (zsv > 0)
    if not ok.all():
        say(f'  {int((~ok).sum())} benchmark galaxies without z_spec left out.')
    t0 = time.time()
    models = (('ref a', M_ref, 'a'), ('new a', Mnew, 'a'), ('new binned', Mnew, 'binned'))
    preds = {}
    for name, M, kind in models:
        z50 = np.full((N, args.n_mc), np.nan)
        z50_0 = np.full(N, np.nan)
        och = np.zeros(N)
        flip = np.zeros(N)
        for i in np.where(ok)[0]:
            r = sn.predict_seed_change(np.asarray(Z[i], float), zsv[i], M, kind=kind, n_mc=args.n_mc, rng=i)
            z50[i], z50_0[i] = r['z50'], r['z50_0']
            och[i] = np.mean(r['out'] != r['out_0'])
            flip[i] = r['flip'].mean()
        preds[name] = (z50, z50_0, och, flip)
    say(f'\n  Benchmark-level prediction: {int(ok.sum())} galaxies of --z1-catalog, each one fit; another seed is simulated '
        f'by moving every minor segment\'s weight by N(0, √2 σ_w) ({args.n_mc} draws per galaxy; {time.time() - t0:.0f} s). '
        f'Expected seed-to-seed change (RMS over the simulated seeds) against the sampling errors:')
    say(f'  {"sample":9s} {"z bin":7s} {"N":>5s} {"f_out":>6s} {"binom":>6s} | {"Δf_out rms: ref a":>17s} {"new a":>6s} '
        f'{"binned":>6s} | {"NMAD":>6s} {"boot":>6s} | {"ΔNMAD rms: ref a":>16s} {"new a":>7s} {"binned":>7s} | {"exp. out changes":>16s}')
    rows = []
    for samp, msk in (('drop<=1%', ok & (drop <= sn.DROP_MAX)), ('all', ok)):
        for lab, m in pm.bin_masks(np.where(ok, zsv, -1), pm.Z_BINS) + [('all', ok)]:
            mm = m & msk
            n = int(mm.sum())
            if samp == 'all' and lab != 'all':
                continue
            if n == 0:
                say(f'  {samp:9s} {lab:7s} {0:5d}')
                rows.append(dict(sample=samp, zbin=lab, N=0))
                continue
            base = preds['ref a'][1]
            m0 = pm.metrics(zsv[mm], base[mm], nboot=args.nboot if n > 1 else 0)
            r = dict(sample=samp, zbin=lab, N=n, f_out=m0['f_out'], f_out_err=m0['f_out_err'], nmad=m0['nmad'],
                     nmad_err=m0['nmad_err'])
            for name in preds:
                z50 = preds[name][0]
                fo = np.empty(args.n_mc)
                nm = np.empty(args.n_mc)
                for k in range(args.n_mc):
                    mk = pm.metrics(zsv[mm], z50[mm, k], nboot=0)
                    fo[k], nm[k] = mk['f_out'], mk['nmad']
                r[f'dfout_rms[{name}]'] = float(np.sqrt(np.mean((fo - m0['f_out']) ** 2)))
                r[f'dnmad_rms[{name}]'] = float(np.sqrt(np.nanmean((nm - m0['nmad']) ** 2)))
                r[f'exp_out_changes[{name}]'] = float(preds[name][2][mm].sum())
                r[f'exp_flips[{name}]'] = float(preds[name][3][mm].sum())
            rows.append(r)
            say(f'  {samp:9s} {lab:7s} {n:5d} {100 * r["f_out"]:5.1f}% {100 * r["f_out_err"]:5.2f}% | '
                + ' '.join(f'{100 * r[f"dfout_rms[{k}]"]:{w}.2f}%' for k, w in (('ref a', 16), ('new a', 5), ('new binned', 5)))
                + f' | {fnum(r["nmad"], "6.4f")} {fnum(r["nmad_err"], "6.4f")} | '
                + ' '.join(f'{r[f"dnmad_rms[{k}]"]:{w}.5f}' for k, w in (('ref a', 16), ('new a', 7), ('new binned', 7)))
                + f' | {r["exp_out_changes[new binned]"]:16.1f}')
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(out, 'd_z1_predicted_seed_change.csv'), index=False)
    say('  (f_out and NMAD here are those of the single benchmark fit; binom / boot = their sampling errors, the yardstick '
        'the seed change is compared with. "ref a" repeats the earlier prediction with the reference model.)')
    plot_z1_pred(out, R)
    return Mnew


def plot_z1_pred(out, R):
    plt = _plt()
    d = R[(R['sample'] == 'drop<=1%') & (R.N > 0)].reset_index(drop=True)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(d))
    for ax, pre, err, lab, sc in ((axs[0], 'dfout_rms', 'f_out_err', 'outlier fraction (percentage points)', 100),
                                  (axs[1], 'dnmad_rms', 'nmad_err', 'σ_NMAD', 1)):
        ax.plot(x, sc * d[err], color=INK, marker='_', ms=14, lw=0, mew=2, label='sampling error (binomial / bootstrap)')
        for name, col, mk in (('ref a', GREY, 'o'), ('new a', BLUE, 's'), ('new binned', ORANGE, 'D')):
            ax.scatter(x, np.clip(sc * d[f'{pre}[{name}]'], 1e-5 * sc, None), color=col, marker=mk, s=30,
                       edgecolor='white', lw=0.5, zorder=3, label=f'expected seed change (RMS), model {name}')
        ax.set_yscale('log')
        _plain_log(ax)
        ax.set_xticks(x)
        ax.set_xticklabels([f'{z}\nN {n}' for z, n in zip(d.zbin, d.N)], fontsize=7.5)
        ax.set_ylabel(lab)
        ax.grid(axis='y', alpha=0.3)
        ax.legend(fontsize=7.5)
    axs[0].set_title('Benchmark (fits dropping ≤ 1%): expected change of the outlier fraction with another seed', fontsize=9.5)
    axs[1].set_title('… and of σ_NMAD (zero changes plotted at the floor)', fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'd_z1_prediction.png'), dpi=100)
    plt.close(fig)


def sec_e(say, gal, ext, out):
    say('\n' + '=' * 96)
    say('(e) Controls: does a seed find a second solution the earlier single-seed fit did not have?')
    say('=' * 96)
    D = gal[gal.stratum == 'control']
    if not len(D):
        say('  No control galaxies in the sample.')
        return
    rows = []
    for i, r in D.iterrows():
        e = ext[i]
        w2 = np.array([(s[1][1] if n > 1 else 0.0) for n, s in (sn.solutions(f['z']) for f in e['fits'])])
        P = e['P']
        wm = 1 - P['W'][:, P['sol'][0]] if P['sol'] else np.zeros(len(e['fits']))
        rows.append(dict(field=r.field, id=r.id, control_kind=r.control_kind or 'unspecified', z_spec=r.z_spec,
                         z1_sol2_w=r.nm_sol2_w, affected=r.affected, n_seeds=len(w2), n_gt5=int((w2 > 0.05).sum()),
                         n_gt20=int((w2 > 0.20).sum()), w2_max=w2.max(), w2_seeds=' '.join(f'{v:.4f}' for v in w2),
                         minor_max=wm.max(), minor_mean=wm.mean(), n_sol_pooled=r.n_sol, n_outlier=r.n_outlier))
    E = pd.DataFrame(rows)
    E.to_csv(os.path.join(out, 'e_controls.csv'), index=False)
    say('  Per seed, the single-fit solution finder: weight of the second solution (0 if none). Z1 = the earlier '
        'single-seed fit of the same galaxy.')
    for kind, d in E.groupby('control_kind'):
        for lab, dd in (('clean', d[~d.affected]), ('affected', d[d.affected])):
            if not len(dd):
                continue
            ns = int(dd.n_seeds.sum())
            say(f'  {kind} ({lab}, {len(dd)} galaxies, {ns} fits): second solution > 5% in {int(dd.n_gt5.sum())} fits '
                f'({pct(dd.n_gt5.sum(), ns)} ± {100 * binom_err(dd.n_gt5.sum(), ns):.0f}%; '
                f'{int((dd.n_gt5 > 0).sum())} galaxies), > 20% in {int(dd.n_gt20.sum())} fits ({int((dd.n_gt20 > 0).sum())} '
                f'galaxies). Z1 second-solution weight: ' + ', '.join(
                    f'{fnum(v, ".3f") if np.isfinite(v) else "none"}' for v in dd.z1_sol2_w) + '.')
    say('  Per control galaxy: max over seeds of the minor weight (pooled boundaries) and of the second-solution weight '
        '(single-fit finder), vs Z1:')
    for r in E.itertuples():
        say(f'    {r.field} {r.id} [{r.control_kind}{", AFFECTED" if r.affected else ""}] z_spec {fnum(r.z_spec, ".2f")}: '
            f'minor max {r.minor_max:.3f} (mean {r.minor_mean:.3f}), second max {r.w2_max:.3f}; Z1 {fnum(r.z1_sol2_w) if np.isfinite(r.z1_sol2_w) else "none"}; '
            f'outlier in {r.n_outlier}/{r.n_seeds} seeds')
    plot_controls(out, E)


def plot_controls(out, E):
    plt = _plt()
    E = E.sort_values(['control_kind', 'z1_sol2_w']).reset_index(drop=True)
    fig, ax = plt.subplots(1, 1, figsize=(max(7, 0.45 * len(E) + 3), 4.8))
    rng = np.random.default_rng(2)
    floor = 1e-3
    for i, r in E.iterrows():
        w = np.array([float(v) for v in r.w2_seeds.split()])
        ax.scatter(i + rng.uniform(-0.15, 0.15, w.size), np.clip(w, floor, None), s=16,
                   color=ORANGE if r.affected else BLUE, edgecolor='white', lw=0.4, zorder=3)
        z1 = r.z1_sol2_w if np.isfinite(r.z1_sol2_w) else 0.0
        ax.scatter(i, max(z1, floor), marker='*', s=110, color=INK, zorder=4)
    for y, t in ((0.05, '5%'), (0.20, '20%')):
        ax.axhline(y, color=RED, ls=':', lw=1)
        ax.text(-0.45, y * 1.08, t, color=RED, fontsize=8, ha='left')
    ax.scatter([], [], s=16, color=BLUE, label='one seed (clean galaxy)')
    ax.scatter([], [], s=16, color=ORANGE, label='one seed (affected galaxy)')
    ax.scatter([], [], marker='*', s=110, color=INK, label='earlier single-seed fit (Z1)')
    ax.set_yscale('log')
    _plain_log(ax)
    ax.set_ylim(floor * 0.8, 1)
    ax.set_xticks(range(len(E)))
    ax.set_xticklabels([f'{r.id}\n{r.control_kind}' for r in E.itertuples()], rotation=60, fontsize=7)
    ax.set_ylabel(f'second-solution weight (none: plotted at {floor:g})')
    ax.set_title('Controls: second solution per seed vs the earlier single-seed fit')
    ax.legend(fontsize=8, loc='upper left')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'e_controls.png'), dpi=100)
    plt.close(fig)


def sec_f(say, gal, ext, out, args):
    say('\n' + '=' * 96)
    say('(f) Named galaxies: production\'s own seed spread and the gaps between prior refits')
    say('=' * 96)
    D = gal[gal.stratum == 'named']
    if not len(D):
        say('  No named galaxies in the sample.')
        return
    R4 = None
    if args.refit_gaps:
        R4 = pd.read_csv(args.refit_gaps, dtype={'id': str})
        R4 = R4[np.isfinite(pd.to_numeric(R4.ks_ref, errors='coerce'))]
    rows, vrows, gaps_all = [], [], {}
    for i, r in D.iterrows():
        fits = ext[i]['fits']
        n = len(fits)
        gaps = np.array([sn.cdf_gap(fits[a]['z'], fits[b]['z']) for a in range(n) for b in range(a + 1, n)])
        gaps_all[i] = gaps
        cdfs = np.array([_cdf(f['z']) for f in fits])
        band = float((cdfs.max(0) - cdfs.min(0)).max())
        z50 = ext[i]['z50']
        rows.append(dict(field=r.field, id=r.id, z_spec=r.z_spec, affected=r.affected, n_seeds=n, cdf_band_max=band,
                         gap_median=float(np.median(gaps)), gap_max=float(gaps.max()), gap_q90=float(np.quantile(gaps, .9)),
                         z50_mean=float(z50.mean()), z50_std=float(z50.std(ddof=1)), z50_min=float(z50.min()),
                         z50_max=float(z50.max()), w_correct=r.w_correct, w_correct_std=r.w_correct_std,
                         n_outlier=r.n_outlier))
        if R4 is not None:
            q = R4[R4.id == r.id]
            if 'field' in R4 and r.field != '?':
                q = q[q.field.astype(str).str.upper() == r.field.upper()]
            for t in q.itertuples():
                pc = 100 * float((gaps < t.ks_ref).mean())
                vrows.append(dict(field=r.field, id=r.id, prior=t.prior, ks_ref=t.ks_ref, pct_in_seed_pairs=pc,
                                  seed_gap_max=gaps.max(), affected=r.affected,
                                  verdict='within seed noise' if t.ks_ref <= gaps.max() else 'beyond seed noise'))
    N = pd.DataFrame(rows)
    N.to_csv(os.path.join(out, 'f_named.csv'), index=False)
    V = pd.DataFrame(vrows)
    if len(V):
        V.to_csv(os.path.join(out, 'f_named_verdicts.csv'), index=False)
    say(f'  Seed spread per named galaxy ({int(N.n_seeds.median())} seeds): z-CDF band = largest spread of the seed CDFs '
        f'(max over x of max-min); seed-pair gap = largest CDF difference of one pair (all pairs); z50 mean ± std (min-max).')
    for r in N.itertuples():
        v = V[V.id == r.id] if len(V) else V
        tail = ''
        if len(v):
            nb = int((v.verdict == 'beyond seed noise').sum())
            tail = (f'; refit gaps: {len(v) - nb} of {len(v)} priors within seed noise' +
                    (', beyond: ' + ', '.join(f'{t.prior} {t.ks_ref:.3f}' for t in v[v.verdict == 'beyond seed noise'].itertuples())
                     if nb else ''))
        elif R4 is not None:
            tail = '; no refit gaps for this galaxy'
        say(f'    {r.field} {r.id}{" AFFECTED" if r.affected else ""} z_spec {fnum(r.z_spec, ".2f")}: CDF band {r.cdf_band_max:.3f}; '
            f'pair gap median {r.gap_median:.3f}, 90th {r.gap_q90:.3f}, max {r.gap_max:.3f}; z50 {r.z50_mean:.2f} ± '
            f'{r.z50_std:.2f} ({r.z50_min:.2f}-{r.z50_max:.2f}); correct weight {fnum(r.w_correct)} ± {fnum(r.w_correct_std)}{tail}')
    if len(V):
        c = V[~V.affected]
        say(f'  Verdicts (clean galaxies): {int((c.verdict == "within seed noise").sum())} of {len(c)} (galaxy, prior) refit '
            f'gaps lie within the galaxy\'s own seed-pair gap range ("within seed noise": gap <= the largest of its seed-pair '
            f'gaps), {int((c.verdict == "beyond seed noise").sum())} beyond; in {c[c.verdict == "beyond seed noise"].id.nunique()} '
            f'galaxies.' + (f' Affected named galaxies (biased split, verdicts unreliable): {V[V.affected].id.nunique()}.'
                            if V.affected.any() else ''))
        say('  Caveats: the refits were compared with RE-WEIGHTED production (two seeds pooled), so a gap beyond seed noise '
            'can also be a limit of the re-weighting (few production draws where the new prior puts its weight); a refit vs '
            'a two-seed pool is expected to differ by less than two single seeds do (~√(3/4) of a pair gap), so this '
            'comparison leans towards "within". The seed pairs of one galaxy share seeds and are not independent.')
    elif args.refit_gaps:
        say('  None of the named galaxies is in --refit-gaps.')
    plot_named(out, D, ext, N, V, gaps_all)


def _cdf(z, grid=sn.GRID):
    x = np.sort(np.log10(1 + np.asarray(z, float)))
    return np.interp(grid, x, np.arange(1, x.size + 1) / x.size, left=0, right=1)


def plot_named(out, D, ext, N, V, gaps_all):
    plt = _plt()
    idx = list(D.index)
    fig, ax = plt.subplots(1, 1, figsize=(max(8, 0.7 * len(idx) + 3), 5))
    rng = np.random.default_rng(3)
    for j, i in enumerate(idx):
        g = gaps_all[i]
        ax.scatter(j + rng.uniform(-0.18, 0.18, g.size), g, s=9, color=GREY, alpha=0.7, lw=0, zorder=2)
        if len(V):
            v = V[V.id == D.loc[i, 'id']]
            for t in v.itertuples():
                within = t.verdict == 'within seed noise'
                ax.scatter(j + 0.3, t.ks_ref, marker='o' if within else '^', s=34, color=BLUE if within else ORANGE,
                           edgecolor=INK, lw=0.5, zorder=4)
    ax.scatter([], [], s=9, color=GREY, label='production seed pairs (all pairs of its seeds)')
    ax.scatter([], [], marker='o', s=34, color=BLUE, edgecolor=INK, label='refit gap, within seed noise')
    ax.scatter([], [], marker='^', s=34, color=ORANGE, edgecolor=INK, label='refit gap, beyond seed noise')
    ax.set_xticks(range(len(idx)))
    ax.set_xticklabels([f'{D.loc[i, "field"]}\n{D.loc[i, "id"]}' + ('\nAFFECTED' if D.loc[i, 'affected'] else '') for i in idx],
                       fontsize=7.5)
    ax.set_ylabel('largest z-CDF difference (gap)')
    ax.set_title('Named galaxies: refit gaps (vs re-weighted production) against production\'s own seed-pair gaps',
                 fontsize=9.5)
    ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'f_named_verdicts.png'), dpi=100)
    plt.close(fig)
    nc = min(5, len(idx))
    nr = int(math.ceil(len(idx) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(3.2 * nc, 2.6 * nr + 0.6), squeeze=False)
    xg = sn.GRID
    for ax, i in zip(axs.ravel(), idx):
        fits = ext[i]['fits']
        for f in fits:
            ax.plot(xg, _cdf(f['z']), color=BLUE, lw=0.8, alpha=0.7)
        zs = D.loc[i, 'z_spec']
        if np.isfinite(zs):
            ax.axvline(np.log10(1 + zs), color=RED, lw=1, ls='--')
        x = np.concatenate([np.log10(1 + f['z']) for f in fits])
        lo, hi = np.quantile(x, [0.002, 0.998])
        if np.isfinite(zs):
            lo, hi = min(lo, np.log10(1 + zs)), max(hi, np.log10(1 + zs))
        ax.set_xlim(lo - 0.05, hi + 0.05)
        ax.set_title(f'{D.loc[i, "field"]} {D.loc[i, "id"]}' + (' AFFECTED' if D.loc[i, 'affected'] else ''), fontsize=8.5)
        ax.set_xlabel('log10(1 + z)', fontsize=8)
        ax.grid(alpha=0.25)
    for ax in axs.ravel()[len(idx):]:
        ax.axis('off')
    fig.suptitle('Named galaxies: z-CDF of each seed (blue); dashed red = z_spec', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(out, 'f_named_cdfs.png'), dpi=100)
    plt.close(fig)


def sec_g(say, gal, ext, out, args):
    if not args.z1_dir:
        return
    say('\n' + '=' * 96)
    say('(g) Reproducibility: this run\'s seed 0 vs the earlier seed-0 fit of the same galaxy (--z1-dir; same seed, prior '
        'and settings, older code)')
    say('=' * 96)
    rows, nofit = [], []
    for i, r in gal.iterrows():
        f0 = [f for f in ext[i]['fits'] if f['seed'] == 0]
        if not f0:
            continue
        f0 = f0[0]
        cand = sorted(glob.glob(os.path.join(args.z1_dir, f'{r.id}_*_seed0.json')))
        rec = None
        for c in cand:
            dn = c[:-5] + '_draws.npz'
            if not os.path.exists(dn):
                continue
            with open(c) as fh:
                d = json.load(fh)
            q = sn.fit_record(d, dn, os.path.basename(c)[:-5])
            if r.field in ('?', q['field']) or q['field'] == '?':
                rec = q
                break
        if rec is None or rec['z'] is None:
            nofit.append(f'{r.field} {r.id}')
            continue
        za, zb = np.asarray(f0['z'], float), np.asarray(rec['z'], float)
        qa, qb = np.percentile(za, [16, 50, 84]), np.percentile(zb, [16, 50, 84])
        width = qb[2] - qb[0]
        sh = (qa - qb) / width if width > 0 else np.full(3, np.nan)
        dlz = f0['logZ'] - rec['logZ']
        rows.append(dict(field=r.field, id=r.id, stratum=r.stratum, logZ_run=f0['logZ'], logZ_z1=rec['logZ'], dlogZ=dlz,
                         logZ_err_z1=rec['logZ_err'], z50_run=qa[1], z50_z1=qb[1], width_16_84=width,
                         z50_shift_halfwidths=(qa[1] - qb[1]) / (width / 2) if width > 0 else np.nan,
                         p16_shift=sh[0], p50_shift=sh[1], p84_shift=sh[2], max_pct_shift=float(np.nanmax(np.abs(sh))),
                         dropped_run=f0['dropped'], dropped_z1=rec['dropped'], status_z1=rec['status'],
                         same=bool(abs(dlz) <= 0.01 and np.nanmax(np.abs(sh)) <= 0.01)))
    if not rows:
        say(f'  No earlier fits found for any galaxy with seed 0 ({len(nofit)} looked for).')
        return
    Gt = pd.DataFrame(rows)
    Gt.to_csv(os.path.join(out, 'g_reproducibility.csv'), index=False)
    a = Gt.dlogZ.abs()
    say(f'  {len(Gt)} galaxies with both (no earlier fit for {len(nofit)}' + (f': {", ".join(nofit[:10])}' if nofit else '') + ').')
    say(f'  Meaningfully the same (|dlogZ| <= 0.01 nats AND 16/50/84th percentiles within 1% of the posterior 16-84 width): '
        f'{int(Gt.same.sum())} of {len(Gt)}. |dlogZ| <= 0.01: {int((a <= 0.01).sum())}; median |dlogZ| {a.median():.3f} '
        f'(earlier quoted logZ_err median {Gt.logZ_err_z1.median():.3f}); percentiles within 1%: '
        f'{int((Gt.max_pct_shift <= 0.01).sum())}; median largest percentile shift {Gt.max_pct_shift.median():.3f} of the width; '
        f'z50 shift median {Gt.z50_shift_halfwidths.abs().median():.3f} half-widths.')
    rest = Gt[~Gt.same].sort_values('max_pct_shift', ascending=False)
    if len(rest):
        say('  The rest (galaxy: dlogZ nats, largest percentile shift in widths, z50 shift in half-widths): ' + ', '.join(
            f'{r.id} ({r.dlogZ:+.3f}, {r.max_pct_shift:.3f}, {r.z50_shift_halfwidths:+.2f})' for r in rest.itertuples()) + '.')
    say('  (Different results here do not fail anything: older code; a seed reproduces only if every random draw is made '
        'in the same order.)')


# ============================================================================ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--shards', help='shard directory of the run')
    src.add_argument('--folder', help='per-file results folder (<ID>_<TAG>_seed<S>.json + _draws.npz)')
    ap.add_argument('--sample', required=True, help='per-galaxy sample CSV (id, z_spec; optional field, stratum, ...)')
    ap.add_argument('--out', required=True, help='output directory')
    ap.add_argument('--tag', default='production', help='prior tag of the fits (default production)')
    ap.add_argument('--seeds', default=None, help='use only these seeds, e.g. 0-9 or 0,2,5 (default: all found)')
    ap.add_argument('--z1-dir', default=None, help='earlier seed-0 fits of the same galaxies (reproducibility)')
    ap.add_argument('--z1-catalog', default=None, help='npz with the draws of a spec-z benchmark (prediction)')
    ap.add_argument('--refit-gaps', default=None, help='CSV of refit gaps (id, prior, ks_ref[, field]) for named galaxies')
    ap.add_argument('--a-ref', type=float, default=A_REF, help=f'reference noise-model a (default {A_REF})')
    ap.add_argument('--n-mc', type=int, default=100, help='simulated seeds per benchmark galaxy (default 100)')
    ap.add_argument('--nboot', type=int, default=200, help='bootstrap resamples for NMAD errors (default 200)')
    args = ap.parse_args(argv)
    t0 = time.time()
    say = Say()
    M_ref = ref_model(args.a_ref)
    S = load_sample(args.sample)
    uniq = not S.id.duplicated().any()
    S.index = S.id if uniq else (S.field.str.upper() + ' ' + S.id)
    keys = set(S.index)

    def key_of(f):
        k = f['id'] if uniq else f'{f["field"].upper()} {f["id"]}'
        return k if k in keys else None

    F = load_fits(args)
    seeds = parse_seeds(args.seeds)
    if seeds is not None:
        F = [f for f in F if f['seed'] in seeds]
    expected = seeds if seeds is not None else sorted({f['seed'] for f in F})
    if not F:
        raise SystemExit('no fits found')
    os.makedirs(args.out, exist_ok=True)
    for f in F:   # field consistency (sample vs the fit's catalogue)
        k = key_of(f)
        if k is not None and S.loc[k, 'field'] not in ('?', '') and f['field'] != '?' and S.loc[k, 'field'].upper() != f['field']:
            say(f'WARNING: {f["id"]} seed {f["seed"]}: sample field {S.loc[k, "field"]} but fit catalogue field {f["field"]}')
    src = args.shards or args.folder
    say(f'Seed-noise analysis of {src} (prior tag "{args.tag}"); sample {args.sample}. Definitions: studies/seed_noise.py and '
        f'studies/analyze_seed_noise.py docstrings. Reference noise model σ_w = {M_ref["a"]:.3f}·√(p(1−p)).')
    G = sec_a(say, F, S, args, key_of, expected)
    gal, sol, ext = [], [], {}
    few = []
    for k, r in S.iterrows():
        fits = G.get(k, [])
        if len(fits) < 2:
            few.append(f'{r.field} {r.id} ({len(fits)})')
            continue
        g, rows, e = galaxy_set(fits, r, M_ref)
        g['key'] = k
        e['fits'] = fits
        gal.append(g)
        sol.extend(rows)
        ext[k] = e
    if few:
        say(f'Galaxies with fewer than 2 ok seeds (no seed-set numbers): {len(few)}: {", ".join(few[:20])}')
    gal = pd.DataFrame(gal).set_index('key', drop=False)
    sol = pd.DataFrame(sol)
    gal.to_csv(os.path.join(args.out, 'galaxies.csv'), index=False)
    sol.to_csv(os.path.join(args.out, 'solutions.csv'), index=False)
    sec_b(say, gal, sol, M_ref)
    sec_c(say, gal, args.out, M_ref)
    clean = sec_d(say, gal, ext, args.out, args, M_ref, expected)
    sec_d_z1(say, gal, ext, clean, args.out, args, M_ref)
    sec_e(say, gal, ext, args.out)
    sec_f(say, gal, ext, args.out, args)
    sec_g(say, gal, ext, args.out, args)
    ns = gal.n_seeds
    files = plot_strips(args.out, gal, sol, M_ref, f'{ns.min()}' + (f'-{ns.max()}' if ns.max() != ns.min() else '') + ' seeds')
    say(f'\nFiles in {args.out}: numbers.txt, galaxies.csv, solutions.csv, c_*.csv, d_*.csv, e_*.csv, f_*.csv, g_*.csv; '
        f'plots: {", ".join(files)}, c_predictors_weight.png, c_predictors_logZ_R.png, d_catalogue.png'
        + (', d_z1_prediction.png' if args.z1_catalog else '') + ', e_controls.png, f_named_verdicts.png, f_named_cdfs.png '
        f'(those with data). Run time {time.time() - t0:.0f} s.')
    say.write(os.path.join(args.out, 'numbers.txt'))


if __name__ == '__main__':
    main()
