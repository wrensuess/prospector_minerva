"""Seed-to-seed noise of NSS fits: how much the split of posterior weight between redshift
solutions, and log Z, move when only the random seed changes. Public and reusable: no survey
paths or galaxy data live here; callers pass folders, shard directories and z_spec values.

    from seed_noise import read_folder, read_shards, group_by_galaxy, seedset, seedset_tables
    fits = read_shards('<RESULTS>/<RUN>/shards', prior='production')   # or read_folder(dir)
    G = group_by_galaxy(fits)                                          # id -> [fit, ...] by seed
    gal, sol = seedset_tables(G, zspec={'1113001': 1.4723, ...})       # pandas DataFrames

Works for any number of seeds >= 2 per galaxy (seed pairs, 5 seeds, 20 seeds, ...).

Definitions
-----------
Inputs per fit: the fit JSON (logZ, logZ_err, prior_start.log10_weight_fraction_dropped_discards,
prior_start.weight_fraction_unrepresented and dropped_represented_by where present, status,
settings.seed, settings.n_live, catalog, provenance.cpu_model, and the cost keys COST_KEYS) and its _draws.npz
(the stored posterior, read with posterior_store.load_draws: older fits' 4000 equal-weight draws
exactly as stored, a weighted store as equal-weight draws resampled from it; we use zred and
logmass).

  logZ, logZ_err  JSON logZ is the mean over 100 Monte Carlo draws of the nested-sampling volume
           shrinkage (incl. the Beta-distributed hand-over volume from the 1e6-draw prior start
           and the discard-phase evidence); logZ_err is their std. logZ_err therefore covers only
           the volume-shrinkage noise of an ideal sampler, not imperfect MCMC mixing.
  dropped  10 ** prior_start.log10_weight_fraction_dropped_discards: the posterior weight of the
           prior-start draws that were not kept as points (recorded and reported as is).
  unrepresented  the share of the posterior the stored draws leave out:
           prior_start.weight_fraction_unrepresented where the fit has it (0 when the fitter
           resampled the dropped discards into the stored draws; represented_by says how), else
           the dropped share (fits written before the fitter represented the dropped discards,
           whose stored draws come from the kept points only). Where unrepresented > 1%
           (DROP_MAX) the stored split between solutions is biased. Seed-set numbers are "clean"
           only if every seed of the galaxy has unrepresented <= 1%; otherwise the galaxy is
           "affected" and reported separately.
  solutions  (single fit) copied unchanged from benchmark/v45/assess_z1.py `solutions` (Z1
           benchmark, 2026-11): histogram of x = log10(1 + z) in 0.02 dex bins, 1-2-1 smoothed;
           adjacent peaks stay separate only if >= log10(1.15) dex apart AND the smoothed
           histogram between them dips to <= 0.5 of the lower peak, else the lower peak is merged
           (repeated until stable). A solution's draws lie between the valleys on either side
           (a valley bin goes to the left solution); weight = fraction of draws; z = their median.
           Solutions with weight < 2% are not counted. n_sol = number counted.
  pooled solutions  the same algorithm run on the POOLED draws of all seeds of one galaxy gives
           fixed boundaries (valleys) per galaxy; every seed's weight in each pooled solution is
           then the fraction of ITS draws between those boundaries. This is how seed scatter is
           measured (the boundaries must not move with the seed). Pooled segments under 2% are
           not solutions; their weight is reported as w_other.
  correct solution  the pooled solution whose segment contains z_spec (and whose pooled draws
           reach to within dz/(1+z) = 0.15 of it); none if z_spec is missing or in no solution.
  p_true   fraction of a fit's draws with |z - z_spec| / (1 + z_spec) < 0.15.
  z50      median of a fit's draws; outlier = |z50 - z_spec| / (1 + z_spec) > 0.15
           (photoz_metrics.OUTLIER_CUT); sigma_NMAD from photoz_metrics.metrics.
  preferred solution  of a seed = its heaviest pooled solution; majority = the most common
           preferred solution (ties: the heaviest pooled solution); n_flip = number of seeds
           whose preferred solution differs from the majority. For a pair, flip = the two seeds
           prefer different solutions.
  minor weight  w_minor = 1 - weight of the galaxy's heaviest pooled solution (all weight
           outside the main solution, incl. segments under 2%), mean over seeds.

Yardsticks for the weight p of a solution (there is no quoted error on it):
  (i)   plan acceptance criterion: std of the weight across seeds <= 0.10 (CRIT_STD)
  (ii)  what the quoted log Z error implies: if each solution's evidence carried an independent
        error like the fit's logZ_err, p = Z1 / (Z1 + Z2) moves by
        dp_quoted = p (1 - p) sqrt(2) logZ_err          (logZ_err: mean over the seeds)
  (iii) the draw-counting floor of 4000 equal-weight draws: sqrt(p (1 - p) / 4000)
For log Z:
  R = std of logZ across seeds / mean quoted logZ_err (1 for an honest error)
  per seed pair: |dlogZ| / sqrt(err0^2 + err1^2), which is |N(0,1)| (median 0.674) for an
  honest error.
For seed pairs: with two seeds, sigma_single ~ |dw| / sqrt(2) in an RMS sense.

Seed-pair CDF gap (as in the noise check of the 57-galaxy prior refits): the largest difference between the
two redshift CDFs in log10(1+z), on a grid 0..log10(21) of 2001 points.

Noise model: sigma_w(p) for the weight of a solution of share p, fitted from seed repeats:
  sigma = a sqrt(p (1 - p))  (a from the ratio of sums of dw^2/2 to p(1-p)), plus the binned RMS
  in bins of the minor share min(p, 1-p). predict_seed_change() uses it to perturb a single fit's
  solution weights as another seed would (difference of two seeds: sqrt(2) sigma) and recomputes
  z50, the preferred solution and outlier status.
"""
import glob
import json
import math
import os
import re

import numpy as np

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from minerva_nss.products import posterior_store

try:  # same folder (studies/)
    import photoz_metrics as pm
except ImportError:  # pragma: no cover
    pm = None

# --------------------------------------------------------------------------- constants
OUTLIER_CUT = 0.15 if pm is None else pm.OUTLIER_CUT
SOL_BIN, SOL_SEP, SOL_DIP, SOL_WMIN = 0.02, math.log10(1 + OUTLIER_CUT), 0.5, 0.02
DROP_MAX = 0.01
CRIT_STD = 0.10
NDRAW = 4000
GRID = np.linspace(0, np.log10(21), 2001)
FIELDS = {'uds': 'UDS', 'cosmos': 'COSMOS', 'egs': 'EGS'}
STEM_RE = re.compile(r'^(\d+)_(.+)_seed(\d+)$')
MINOR_BINS = ((0.0, 0.05), (0.05, 0.2), (0.2, 1.0))
# per-fit cost, copied from the fit JSON's top level (NaN where a fit lacks the key)
COST_KEYS = ('wall_s', 'process_elapsed_s', 'iterations', 'n_dead', 'peak_memory_mb')


# --------------------------------------------------------------------------- readers
def _field_of(catalog):
    base = os.path.basename(str(catalog or '')).lower()
    for k, v in FIELDS.items():
        if f'_{k}_' in base or base.startswith(f'{k}_') or f'_{k}.' in base:
            return v
    return '?'


def fit_record(d, npz=None, stem=None):
    """One fit as a plain dict from its parsed JSON `d` and (optional) _draws.npz: anything
    posterior_store.load_draws reads (a path, bytes, a loaded npz or dict, a PosteriorDraws).
    z / logm are equal-weight draws (PosteriorDraws.equal_weight_draws: an older file's rows as
    stored)."""
    ps = d.get('prior_start') if isinstance(d.get('prior_start'), dict) else {}
    v = ps.get('log10_weight_fraction_dropped_discards')
    dropped = 0.0 if v is None else float(10 ** v)
    u = ps.get('weight_fraction_unrepresented')   # newer fits only; older: all dropped weight is missing
    unrep = float(u) if isinstance(u, (int, float)) and not isinstance(u, bool) and np.isfinite(u) else dropped
    rb = ps.get('dropped_represented_by')
    tag = d.get('tag') or ''
    prior, seed = (tag.rsplit('_seed', 1) + [None])[:2] if '_seed' in tag else (None, None)
    if stem:
        m = STEM_RE.match(stem)
        if m:
            prior, seed = m.group(2), m.group(3)
    s = (d.get('settings') or {}).get('seed')
    seed = int(s if s is not None else (seed if seed is not None else -1))
    zsp = (d.get('photometry') or {}).get('z_spec')
    status = d.get('status')
    if status is None:   # older files (as make_catalog.fit_status / assess_z1)
        status = 'timed_out' if d.get('timed_out') else ('ok' if np.isfinite(_num(d.get('logZ'))) else 'nonfinite')
    rec = dict(id=str(d.get('id')), field=_field_of(d.get('catalog')), prior=prior, seed=seed,
               status=status, logZ=_num(d.get('logZ')), logZ_err=_num(d.get('logZ_err')),
               log10_dropped=_num(v), dropped=dropped, unrepresented=unrep,
               represented_by=None if rb is None else str(rb),
               z_spec_json=_num(zsp), z=None, logm=None,
               n_live=_num((d.get('settings') or {}).get('n_live')),
               cpu=(d.get('provenance') or {}).get('cpu_model') if isinstance(d.get('provenance'), dict) else None)
    rec.update({k: _num(d.get(k)) for k in COST_KEYS})
    if npz is not None:
        P = posterior_store.load_draws(npz)
        D = P.equal_weight_draws()
        rec['z'] = np.asarray(D[:, P.index('zred')], float)
        if P.has('logmass'):
            rec['logm'] = np.asarray(D[:, P.index('logmass')], float)
    return rec


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def read_folder(folder, pattern='*_seed*.json', recursive=False, need_draws=True):
    """Fits from per-file layout: <folder>/<ID>_<PRIOR>_seed<S>.json + _draws.npz.
    Fits without a _draws.npz are skipped when need_draws (counted in the returned list's
    attribute-free way: the caller can compare with the number of JSONs)."""
    pat = os.path.join(folder, '**', pattern) if recursive else os.path.join(folder, pattern)
    out = []
    for f in sorted(glob.glob(pat, recursive=recursive)):
        stem = os.path.basename(f)[:-5]
        if not STEM_RE.match(stem):
            continue
        dn = f[:-5] + '_draws.npz'
        has = os.path.exists(dn)
        if need_draws and not has:
            continue
        with open(f) as fh:
            d = json.load(fh)
        out.append(fit_record(d, dn if has else None, stem))
    return out


def read_shards(sdir, prior=None, ids=None, need_draws=True, verify=False):
    """Fits from nss shards (shards.py layout) without unpacking: reads each fit's .json and
    _draws.npz members in place via the shard index. prior / ids (iterable of str) filter."""
    from minerva_nss.production_run import shards
    ids = None if ids is None else {str(i) for i in ids}
    out = []
    for name in shards.list_shards(sdir):
        tar, idx = shards.paths(sdir, name)
        I = shards.read_index(idx)
        if I is None:
            continue
        with open(tar, 'rb') as fh:
            for stem, e in sorted(I['fits'].items()):
                if e.get('state') != 'DONE':
                    continue
                m = STEM_RE.match(stem)
                if not m or (prior is not None and m.group(2) != prior) or (ids is not None and m.group(1) not in ids):
                    continue
                mm = e.get('m', {})
                if '.json' not in mm or (need_draws and '_draws.npz' not in mm):
                    continue
                d = json.loads(shards.read_member(tar, mm['.json'], verify=verify, fh=fh))
                npz = None
                if '_draws.npz' in mm:
                    npz = shards.read_member(tar, mm['_draws.npz'], verify=verify, fh=fh)
                out.append(fit_record(d, npz, stem))
    return out


def group_by_galaxy(fits, status_ok=True):
    """{id: [fit, ...] sorted by seed}; only status 'ok' fits with draws if status_ok."""
    G = {}
    for f in fits:
        if status_ok and (f['status'] != 'ok' or f['z'] is None):
            continue
        G.setdefault(f['id'], []).append(f)
    for k in G:
        G[k].sort(key=lambda r: r['seed'])
    return G


# --------------------------------------------------------------------------- solutions
def solutions(z):
    """(n_sol, [(z_median, weight), ...] sorted by weight desc).
    Copied unchanged from benchmark/v45/assess_z1.py (Z1 benchmark) so numbers are comparable;
    see the module docstring."""
    z = np.asarray(z, float)
    z = z[np.isfinite(z)]
    if z.size == 0:
        return 0, []
    x = np.log10(1 + z)
    lo = math.floor(x.min() / SOL_BIN) * SOL_BIN
    nb = int(math.ceil((x.max() - lo) / SOL_BIN)) + 1
    idx = np.clip(((x - lo) / SOL_BIN).astype(int), 0, nb - 1)
    h = np.bincount(idx, minlength=nb).astype(float)
    hp = np.r_[0.0, h, 0.0]
    hs = 0.25 * hp[:-2] + 0.5 * hp[1:-1] + 0.25 * hp[2:]
    e = np.r_[-1.0, hs, -1.0]
    peaks = [i for i in range(nb) if e[i + 1] > e[i] and e[i + 1] >= e[i + 2]]
    if not peaks:
        peaks = [int(np.argmax(hs))]
    changed = True
    while changed and len(peaks) > 1:
        changed = False
        for a, b in zip(peaks[:-1], peaks[1:]):
            v = a + int(np.argmin(hs[a:b + 1]))
            sep = (b - a) * SOL_BIN >= SOL_SEP
            dip = hs[v] <= SOL_DIP * min(hs[a], hs[b])
            if not (sep and dip):
                peaks.remove(a if hs[a] < hs[b] else b)
                changed = True
                break
    cuts = [a + int(np.argmin(hs[a:b + 1])) for a, b in zip(peaks[:-1], peaks[1:])]
    seg = np.searchsorted(np.array(cuts), idx, side='left')  # valley bin goes left
    sols = []
    for k in range(len(peaks)):
        m = seg == k
        w = m.sum() / z.size
        if w >= SOL_WMIN:
            sols.append((float(np.median(z[m])), float(w)))
    sols.sort(key=lambda t: -t[1])
    return len(sols), sols


def segments(z):
    """The same algorithm as solutions(), returning the segmentation itself:
    dict(bounds = valley boundaries in x = log10(1+z) (a draw with x < bounds[k] lies in segment
    <= k), label = segment index of each finite draw, w = weight per segment, zmed = median z per
    segment, counted = bool per segment (weight >= 2%)). Segments are ordered in z.
    On the same draws, the counted segments reproduce solutions() exactly."""
    z = np.asarray(z, float)
    z = z[np.isfinite(z)]
    if z.size == 0:
        return dict(bounds=np.array([]), label=np.array([], int), w=np.array([]), zmed=np.array([]),
                    counted=np.array([], bool))
    x = np.log10(1 + z)
    lo = math.floor(x.min() / SOL_BIN) * SOL_BIN
    nb = int(math.ceil((x.max() - lo) / SOL_BIN)) + 1
    idx = np.clip(((x - lo) / SOL_BIN).astype(int), 0, nb - 1)
    h = np.bincount(idx, minlength=nb).astype(float)
    hp = np.r_[0.0, h, 0.0]
    hs = 0.25 * hp[:-2] + 0.5 * hp[1:-1] + 0.25 * hp[2:]
    e = np.r_[-1.0, hs, -1.0]
    peaks = [i for i in range(nb) if e[i + 1] > e[i] and e[i + 1] >= e[i + 2]]
    if not peaks:
        peaks = [int(np.argmax(hs))]
    changed = True
    while changed and len(peaks) > 1:
        changed = False
        for a, b in zip(peaks[:-1], peaks[1:]):
            v = a + int(np.argmin(hs[a:b + 1]))
            if not ((b - a) * SOL_BIN >= SOL_SEP and hs[v] <= SOL_DIP * min(hs[a], hs[b])):
                peaks.remove(a if hs[a] < hs[b] else b)
                changed = True
                break
    cuts = np.array([a + int(np.argmin(hs[a:b + 1])) for a, b in zip(peaks[:-1], peaks[1:])], int)
    label = np.searchsorted(cuts, idx, side='left')
    K = len(peaks)
    w = np.bincount(label, minlength=K) / z.size
    zmed = np.array([np.median(z[label == k]) if (label == k).any() else np.nan for k in range(K)])
    bounds = lo + (cuts + 1) * SOL_BIN      # x < bound  <=>  idx <= cut  (bin index is floor)
    return dict(bounds=bounds, label=label, w=w, zmed=zmed, counted=w >= SOL_WMIN, x=x, z=z)


def assign(z, bounds):
    """Segment index of each draw for fixed boundaries in x = log10(1+z) (NaN draws: -1)."""
    z = np.asarray(z, float)
    out = np.full(z.shape, -1, int)
    ok = np.isfinite(z)
    out[ok] = np.searchsorted(np.asarray(bounds), np.log10(1 + z[ok]), side='right')
    return out


def pooled_solutions(z_list):
    """Solution boundaries from the POOLED draws of several fits of one galaxy, then each fit's
    weight in each pooled segment. Returns dict(bounds, zmed (pooled), w_pooled, counted,
    sol = indices of counted segments sorted by pooled weight (desc), W = (n_fit, n_seg) weights,
    zlo/zhi = z range of each pooled segment's draws)."""
    zz = [np.asarray(z, float)[np.isfinite(z)] for z in z_list]
    S = segments(np.concatenate(zz))
    K = len(S['w'])
    W = np.zeros((len(zz), K))
    for i, z in enumerate(zz):
        lab = assign(z, S['bounds'])
        W[i] = np.bincount(lab, minlength=K)[:K] / max(z.size, 1)
    zlo = np.array([S['z'][S['label'] == k].min() if (S['label'] == k).any() else np.nan for k in range(K)])
    zhi = np.array([S['z'][S['label'] == k].max() if (S['label'] == k).any() else np.nan for k in range(K)])
    sol = [k for k in np.argsort(-S['w'], kind='stable') if S['counted'][k]]
    return dict(bounds=S['bounds'], zmed=S['zmed'], w_pooled=S['w'], counted=S['counted'], sol=sol, W=W,
                zlo=zlo, zhi=zhi)


def correct_segment(P, z_spec):
    """Index of the pooled solution containing z_spec (its draws reach within dz/(1+z) = 0.15),
    or None (no z_spec, or z_spec in no counted solution)."""
    if z_spec is None or not np.isfinite(z_spec) or z_spec <= 0:
        return None
    k = int(assign([z_spec], P['bounds'])[0])
    if k not in P['sol']:
        return None
    lo = (1 + P['zlo'][k]) / (1 + OUTLIER_CUT) - 1
    hi = (1 + P['zhi'][k]) * (1 + OUTLIER_CUT) - 1
    return k if lo <= z_spec <= hi else None


# --------------------------------------------------------------------------- yardsticks
def dp_quoted(p, logz_err):
    """Share change implied by the quoted log Z error: p (1 - p) sqrt(2) logZ_err."""
    p = np.asarray(p, float)
    return p * (1 - p) * math.sqrt(2) * np.asarray(logz_err, float)


def dp_draws(p, n=NDRAW):
    """Draw-counting floor: sqrt(p (1 - p) / n)."""
    p = np.asarray(p, float)
    return np.sqrt(p * (1 - p) / n)


def p_true(z, z_spec):
    z = np.asarray(z, float)
    if z_spec is None or not np.isfinite(z_spec) or z_spec <= 0:
        return np.nan
    return float(np.mean(np.abs(z - z_spec) / (1 + z_spec) < OUTLIER_CUT))


def is_outlier(z50, z_spec):
    if z_spec is None or not np.isfinite(z_spec) or z_spec <= 0:
        return np.nan
    return float(abs(z50 - z_spec) / (1 + z_spec) > OUTLIER_CUT)


def cdf_gap(za, zb, wa=None, wb=None, grid=GRID):
    """Largest |CDF_a - CDF_b| of two (weighted) z samples, in x = log10(1+z)."""
    def c(z, w):
        x = np.log10(1 + np.asarray(z, float))
        w = np.ones_like(x) if w is None else np.asarray(w, float)
        o = np.argsort(x)
        cc = np.cumsum(w[o]) / w.sum()
        return np.interp(grid, x[o], cc, left=0, right=1)
    return float(np.max(np.abs(c(za, wa) - c(zb, wb))))


def logz_pair_norm(l0, e0, l1, e1):
    """|dlogZ| / sqrt(e0^2 + e1^2)."""
    return abs(l0 - l1) / math.sqrt(e0 ** 2 + e1 ** 2)


# --------------------------------------------------------------------------- seed sets
def unrepresented(f):
    """Posterior share the fit's stored draws leave out (records built by hand may lack the key)."""
    return f.get('unrepresented', f['dropped'])


def seedset(fits, z_spec=None, drop_max=DROP_MAX):
    """Per-galaxy seed-set analysis (any number of seeds >= 1; std needs >= 2).
    Returns (galaxy dict, [solution dict, ...] in pooled-weight order, P = pooled_solutions)."""
    zl = [f['z'] for f in fits]
    P = pooled_solutions(zl)
    W = P['W']
    n = len(fits)
    seeds = [f['seed'] for f in fits]
    lz = np.array([f['logZ'] for f in fits])
    le = np.array([f['logZ_err'] for f in fits])
    drop = np.array([f['dropped'] for f in fits])
    unrep = np.array([unrepresented(f) for f in fits])
    zs = z_spec if (z_spec is not None and np.isfinite(z_spec) and z_spec > 0) else np.nan
    sol = P['sol']
    kc = correct_segment(P, zs)
    pref = [max(sol, key=lambda k: W[i, k]) if sol else -1 for i in range(n)]
    cnt = {k: pref.count(k) for k in set(pref)}
    top = max(cnt.values())
    tied = [k for k in cnt if cnt[k] == top]
    major = sol[0] if (sol and sol[0] in tied) else (min(tied, key=lambda k: sol.index(k) if k in sol else 99))
    z50 = np.array([np.median(f['z']) for f in fits])
    pt = np.array([p_true(f['z'], zs) for f in fits])
    out = np.array([is_outlier(v, zs) for v in z50])
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    lzn = np.array([logz_pair_norm(lz[i], le[i], lz[j], le[j]) for i, j in pairs]) if pairs else np.array([])
    w1 = W[:, sol[0]] if sol else np.ones(n)
    g = dict(id=fits[0]['id'], field=fits[0]['field'], prior=fits[0]['prior'], n_seeds=n,
             seeds=' '.join(map(str, seeds)), z_spec=zs, n_sol=len(sol),
             sol_z=' '.join(f'{P["zmed"][k]:.3f}' for k in sol),
             sol_w=' '.join(f'{P["w_pooled"][k]:.3f}' for k in sol),
             w_minor=float(np.mean(1 - w1)), w_minor_std=float(np.std(1 - w1, ddof=1)) if n > 1 else np.nan,
             w_second=float(np.mean(W[:, sol[1]])) if len(sol) > 1 else 0.0,
             w_second_std=float(np.std(W[:, sol[1]], ddof=1)) if (len(sol) > 1 and n > 1) else np.nan,
             correct=(sol.index(kc) + 1) if kc is not None else 0,
             w_correct=float(np.mean(W[:, kc])) if kc is not None else np.nan,
             w_correct_std=float(np.std(W[:, kc], ddof=1)) if (kc is not None and n > 1) else np.nan,
             majority=(sol.index(major) + 1) if major in sol else 0,
             n_flip=int(sum(p != major for p in pref)),
             logZ_mean=float(np.mean(lz)), logZ_std=float(np.std(lz, ddof=1)) if n > 1 else np.nan,
             logZ_err_mean=float(np.mean(le)),
             R=float(np.std(lz, ddof=1) / np.mean(le)) if n > 1 else np.nan,
             lz_pair_med=float(np.median(lzn)) if lzn.size else np.nan,
             p_true_mean=float(np.nanmean(pt)) if np.isfinite(pt).any() else np.nan,
             p_true_std=float(np.nanstd(pt, ddof=1)) if (n > 1 and np.isfinite(pt).any()) else np.nan,
             z50_mean=float(np.mean(z50)), z50_std=float(np.std(z50, ddof=1)) if n > 1 else np.nan,
             n_outlier=int(np.nansum(out)) if np.isfinite(zs) else -1,
             dropped_max=float(drop.max()), n_dropped=int((drop > drop_max).sum()),
             dropped_seeds=' '.join(f'{v:.2e}' for v in drop),
             unrepresented_max=float(unrep.max()), n_unrepresented=int((unrep > drop_max).sum()),
             logZ_seeds=' '.join(f'{v:.4f}' for v in lz), logZ_err_seeds=' '.join(f'{v:.4f}' for v in le),
             clean=bool((unrep <= drop_max).all()))
    rows = []
    for r, k in enumerate(sol):
        p = float(np.mean(W[:, k]))
        s = float(np.std(W[:, k], ddof=1)) if n > 1 else np.nan
        dq = float(dp_quoted(p, np.mean(le)))
        dd = float(dp_draws(p))
        rows.append(dict(id=g['id'], field=g['field'], prior=g['prior'], rank=r + 1, z_sol=float(P['zmed'][k]),
                         zlo=float(P['zlo'][k]), zhi=float(P['zhi'][k]), correct=(k == kc), w_mean=p, w_std=s,
                         w_min=float(W[:, k].min()), w_max=float(W[:, k].max()),
                         crit=CRIT_STD, pass_crit=bool(s <= CRIT_STD) if np.isfinite(s) else None,
                         dp_quoted=dq, dp_draws=dd, std_over_quoted=s / dq if dq > 0 else np.nan,
                         std_over_draws=s / dd if dd > 0 else np.nan,
                         n_pref=int(sum(pp == k for pp in pref)), clean=g['clean'],
                         w_seeds=' '.join(f'{v:.4f}' for v in W[:, k])))
    return g, rows, P


def seedset_tables(G, zspec=None, min_seeds=2):
    """(galaxy DataFrame, solution DataFrame) over {id: [fits]}; zspec: {id: z_spec}."""
    import pandas as pd
    gal, sol = [], []
    for gid, fits in G.items():
        if len(fits) < min_seeds:
            continue
        g, rows, _ = seedset(fits, (zspec or {}).get(gid, np.nan))
        gal.append(g)
        sol.extend(rows)
    return pd.DataFrame(gal), pd.DataFrame(sol)


# --------------------------------------------------------------------------- seed pairs
def pair(fa, fb, z_spec=None, drop_max=DROP_MAX):
    """Metrics of one seed pair of one galaxy (pooled boundaries from the two fits)."""
    g, rows, P = seedset([fa, fb], z_spec, drop_max)
    W = P['W']
    sol = P['sol']
    zs = g['z_spec']
    kc = correct_segment(P, zs)
    k1 = sol[0] if sol else None
    pa = max(sol, key=lambda k: W[0, k]) if sol else -1
    pb = max(sol, key=lambda k: W[1, k]) if sol else -1
    za, zb = np.median(fa['z']), np.median(fb['z'])
    return dict(id=g['id'], field=g['field'], seed_a=fa['seed'], seed_b=fb['seed'], z_spec=zs,
                n_sol=g['n_sol'], n_sol_a=solutions(fa['z'])[0], n_sol_b=solutions(fb['z'])[0],
                w_minor=g['w_minor'], w1_mean=float(np.mean(W[:, k1])) if k1 is not None else 1.0,
                dw_main=float(W[0, k1] - W[1, k1]) if k1 is not None else 0.0,
                w_correct=float(np.mean(W[:, kc])) if kc is not None else np.nan,
                dw_correct=float(W[0, kc] - W[1, kc]) if kc is not None else np.nan,
                p_true_a=p_true(fa['z'], zs), p_true_b=p_true(fb['z'], zs),
                dp_true=p_true(fa['z'], zs) - p_true(fb['z'], zs),
                flip=bool(pa != pb), z50_a=float(za), z50_b=float(zb),
                out_a=is_outlier(za, zs), out_b=is_outlier(zb, zs),
                logZ_a=fa['logZ'], logZ_b=fb['logZ'], err_a=fa['logZ_err'], err_b=fb['logZ_err'],
                lz_norm=logz_pair_norm(fa['logZ'], fa['logZ_err'], fb['logZ'], fb['logZ_err']),
                cdf_gap=cdf_gap(fa['z'], fb['z']),
                dropped_a=fa['dropped'], dropped_b=fb['dropped'],
                unrepresented_a=unrepresented(fa), unrepresented_b=unrepresented(fb),
                clean=bool(max(unrepresented(fa), unrepresented(fb)) <= drop_max))


def minor_bin(w_minor, bins=MINOR_BINS):
    for i, (lo, hi) in enumerate(bins):
        if lo <= w_minor < hi or (i == len(bins) - 1 and w_minor >= lo):
            return i
    return len(bins) - 1


# --------------------------------------------------------------------------- noise model
RMS_EDGES = (0.0, 0.005, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5)


def fit_noise_model(p, sigma2, edges=RMS_EDGES):
    """Noise model of a solution's weight from per-galaxy variance estimates.
    p: mean share of the solution; sigma2: estimate of the single-seed variance of its weight
    (dw^2 / 2 for a seed pair; the sample variance across seeds for a seed set).
    Returns dict(a = sqrt(sum sigma2 / sum p(1-p)) for sigma = a sqrt(p(1-p)),
    q_mid, rms, n per bin of the minor share q = min(p, 1-p))."""
    p = np.asarray(p, float)
    s2 = np.asarray(sigma2, float)
    ok = np.isfinite(p) & np.isfinite(s2)
    p, s2 = p[ok], s2[ok]
    v = p * (1 - p)
    a = float(np.sqrt(s2.sum() / v.sum())) if v.sum() > 0 else np.nan
    q = np.minimum(p, 1 - p)
    mids, rms, ns = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (q >= lo) & (q < hi if hi < 0.5 else q <= hi)
        mids.append(float(np.median(q[m])) if m.any() else 0.5 * (lo + hi))
        rms.append(float(np.sqrt(np.mean(s2[m]))) if m.any() else np.nan)
        ns.append(int(m.sum()))
    return dict(a=a, edges=tuple(edges), q_mid=np.array(mids), rms=np.array(rms), n=np.array(ns))


def sigma_w(p, model, kind='a'):
    """Single-seed std of a solution's weight at share p under a fitted model
    (kind 'a': a sqrt(p(1-p)); kind 'binned': the binned RMS, interpolated in q = min(p,1-p),
    zero at q = 0)."""
    p = np.asarray(p, float)
    if kind == 'a':
        return model['a'] * np.sqrt(np.clip(p * (1 - p), 0, None))
    q = np.minimum(p, 1 - p)
    ok = np.isfinite(model['rms']) & (model['n'] > 0)
    xq = np.r_[0.0, model['q_mid'][ok]]
    yq = np.r_[0.0, model['rms'][ok]]
    return np.interp(q, xq, yq)


def predict_seed_change(z, z_spec, model, kind='a', n_mc=200, rng=None):
    """What another seed would do to one fit, under the noise model: the weight of every
    segment but the heaviest moves by N(0, sqrt(2) sigma_w(w)) (the difference of two seeds),
    clipped to [0, 1]; the heaviest takes the rest (renormalised if negative). Within a segment
    the draws keep their shape. Returns dict(z50 (n_mc,), out (n_mc,) or NaN, flip (n_mc,) bool:
    the heaviest counted solution changes, z50_0, out_0)."""
    rng = np.random.default_rng(rng)
    S = segments(z)
    zz = np.sort(S['z'])
    z50_0 = float(np.median(S['z']))
    out0 = is_outlier(z50_0, z_spec)
    K = len(S['w'])
    if K == 1:
        return dict(z50=np.full(n_mc, z50_0), out=np.full(n_mc, out0), flip=np.zeros(n_mc, bool),
                    z50_0=z50_0, out_0=out0)
    w = S['w']
    big = int(np.argmax(w))
    Wn = np.tile(w, (n_mc, 1))
    for k in range(K):
        if k == big:
            continue
        Wn[:, k] = np.clip(w[k] + math.sqrt(2) * sigma_w(w[k], model, kind) * rng.standard_normal(n_mc), 0, 1)
    rest = 1 - (Wn.sum(1) - Wn[:, big])
    Wn[:, big] = np.clip(rest, 0, None)
    Wn /= Wn.sum(1, keepdims=True)
    # z50: the segment where the cumulative weight crosses 0.5, then the quantile inside it
    lab_sorted = assign(zz, S['bounds'])
    cum = np.cumsum(Wn, 1)
    k50 = (cum < 0.5).sum(1)
    k50 = np.minimum(k50, K - 1)
    before = np.where(k50 > 0, cum[np.arange(n_mc), np.maximum(k50 - 1, 0)], 0.0)
    z50 = np.empty(n_mc)
    for k in np.unique(k50):
        m = k50 == k
        zk = zz[lab_sorted == k]
        if zk.size == 0:
            z50[m] = z50_0
            continue
        q = np.clip((0.5 - before[m]) / np.maximum(Wn[m, k], 1e-12), 0, 1)
        z50[m] = np.quantile(zk, q)
    counted = S['counted']
    cw = np.where(counted[None, :], Wn, -1)
    flip = np.argmax(cw, 1) != int(np.argmax(np.where(counted, w, -1)))
    out = np.array([is_outlier(v, z_spec) for v in z50]) if np.isfinite(z_spec if z_spec is not None else np.nan) \
        else np.full(n_mc, np.nan)
    return dict(z50=z50, out=out, flip=flip, z50_0=z50_0, out_0=out0)


# --------------------------------------------------------------------------- plotting helpers
COLORS = ('#257de0', '#f47230', '#00b894', '#6a4ce2', '#ec4647')   # fixed categorical order
GREY = '#888888'


def plot_strip(ax, sol_rows, title=None, seed_jitter=0.12):
    """One panel: the weight of each pooled solution per seed (points), the mean, the +-0.10
    criterion band and the +-dp_quoted band around the mean. sol_rows: the seedset() solution
    dicts (or DataFrame rows) of one galaxy."""
    rows = list(sol_rows.to_dict('records')) if hasattr(sol_rows, 'to_dict') else list(sol_rows)
    rng = np.random.default_rng(0)
    for j, r in enumerate(rows):
        x0 = j
        ws = np.array([float(v) for v in str(r['w_seeds']).split()])
        c = COLORS[j % len(COLORS)]
        ax.add_patch(_rect(x0 - 0.38, r['w_mean'] - CRIT_STD, 0.76, 2 * CRIT_STD, '#e6e6e6'))
        ax.add_patch(_rect(x0 - 0.30, r['w_mean'] - r['dp_quoted'], 0.60, 2 * r['dp_quoted'], '#bdbdbd'))
        ax.scatter(x0 + rng.uniform(-seed_jitter, seed_jitter, ws.size), ws, s=22, color=c,
                   edgecolor='white', linewidth=0.6, zorder=3)
        ax.plot([x0 - 0.38, x0 + 0.38], [r['w_mean']] * 2, color='#191919', lw=1.2, zorder=4)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([f'z≈{r["z_sol"]:.2f}' + (' ✓' if r.get('correct') else '') for r in rows])
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(axis='y', alpha=0.3)
    if title:
        ax.set_title(title, fontsize=10)


def _rect(x, y, w, h, color):
    from matplotlib.patches import Rectangle
    return Rectangle((x, y), w, h, color=color, zorder=1, lw=0)
