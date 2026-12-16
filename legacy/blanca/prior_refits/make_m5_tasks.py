"""Builder of the M5 (prior choice) task lists for Blanca: stage 2, stage 3, their MIRI fits and the 57-galaxy
Prospector-beta check. Task lines are CATALOG ID PRIOR SEED (blanca/tasklist_layout.sbatch); PRIOR names a file in
minerva_nss/prior_files/.

    python legacy/blanca/prior_refits/make_m5_tasks.py stage2     [--private DIR] [--out FILE]
    python legacy/blanca/prior_refits/make_m5_tasks.py stage3     [--private DIR] [--minerva DIR] [--out FILE]
    python legacy/blanca/prior_refits/make_m5_tasks.py miri       [--catalogs DIR] [--tasks DIR] [--out FILE]
    python legacy/blanca/prior_refits/make_m5_tasks.py refit57-pb [--out FILE]

Locations (no absolute paths here): the private folder comes from --private or $NSS_PRIVATE (the folder holding
benchmark/v45/); the MINERVA survey folder from --minerva or $MINERVA_SURVEYS (the folder holding UDS/, COSMOS/,
EGS/). Task lists go next to this script by default.

stage2 (Wren approved 2026-12-08): the Z1 benchmark's validation rules (clean, >= 2 ACS and >= 6 medium bands,
cov_ok == 1) give
  core   the tuning half: every ranking number comes from these;
  check  the confirmation half's spec-z >= 7 and faint (F444W > 26) spec-z < 1: the two vetoes only.
  Lines: 5 priors x all at seed 0; 5 priors x every z >= 7 at seed 1; production seed 1 on 1,000 random core
  galaxies at z < 7 (the seed-noise yardstick). Highest spec-z first, so the vetoes come back first.
  Inputs: benchmark/v45/{benchmark_sample.csv, coverage.csv}. Private output: m5/stage2_seed1_random1000.csv.

stage3 (Wren approved 2026-12-08, same submission as stage 2): a random use_phot = 1 sample without spec-z, to
  measure how far each prior moves faint, low-mass galaxies. Parent: every use_phot = 1 source of the three
  catalogues minus every benchmark galaxy. 50 at random per cell of F444W (< 24, 24-26, 26-27, 27-28, 28-29,
  > 29) x eazy z_phot (0-1, 1-2, 2-4, 4-7, >= 7), all of a cell if fewer; 100 with no positive F444W flux; 50
  where eazy failed (z_phot < 0). weight = sources in the stratum / drawn. Lines: 5 priors at seed 0;
  production seed 1 on 10 per stratum. Highest eazy z first.
  Private outputs (benchmark/v45/m5/stage3/): stage3_set.csv and minerva_{uds,cosmos,egs}_stage3.fits
  (catalogue rows, all columns, values unchanged and checked; Wren: catalogues and copies are never changed).
  Copy the three FITS files into the repository root before make_bundle.sh. No MIRI in the stage-2 and stage-3 lines: the fits
  leave MIRI out unless the band set is bb_mb_miri, and their arrays never use it (the miri list below does).

miri: one extra fit, prior tophat at seed 0, for every galaxy of the stage-2 and stage-3 lists that has at least
  one usable MIRI band. These lines are run as their own Blanca array with EXTRA="--no-full-npz --band-set bb_mb_miri"
  (the MIRI switch is per array). Usable means exactly what the fitter's reader (read_photometry.read_fits with band
  set bb_mb_miri) keeps: a MIRI band with an f_<band> column whose flux is finite, whose error
  max(e_<band>, e_<band>_ap) is > 0, whose flag_mophongo_<band> is 0, and that is not strongly negative
  (flux < 0 and flux + 5 x error < 0). A MIRI flux column without its flag_mophongo_ column is refused, as the
  reader does. Galaxies: the distinct (catalogue, id) of m5_stage2_tasks.txt in order of first appearance, then
  those of m5_stage3_tasks.txt. Inputs: those two lists (from --tasks, default next to this script) and the
  catalogues they name (from --catalogs, default the repository root, where the fits read them).
  Output: m5_miri_tasks.txt.

refit57-pb: the 57-galaxy refit list (m5_refit57_tasks.txt), production seed 0 lines, with the prior swapped to
  prospector_beta.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CATS = os.path.join(os.environ["NSS_PRIVATE"], "catalogs") if os.environ.get("NSS_PRIVATE") else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")   # the private minerva_*.fits subsets: $NSS_PRIVATE/catalogs on the Mac, the top of nss_test/ in a Blanca bundle
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "blanca", "runs", "benchmark"))   # make_benchmark_sample.py
import make_benchmark_sample as MB  # noqa: E402  (band lists and the reader's valid-flux rule)

PRIORS = ['production', 'leja20_flat_below_1e9', 'leja20_flat_below_knee', 'leja20_counts', 'tophat']
SEED = 20261208

# catalogue and eazy zout, relative to the MINERVA survey folder (as make_benchmark_sample.CATS)
CATS = {
    'UDS': ('UDS/catalogs/n3.0_m3.1_v1.2.1/MINERVA-UDS_n3.0_m3.1_v1.2.1_ACS+WEBB_Kf444w_SUPER_CATALOG_mophongo.fits',
            'UDS/catalogs/n3.0_m3.1_v1.2.1/MINERVA-UDS_n3.0_m3.1_v1.2.1_ACS+WEBB_Kf444w_SUPER_CATALOG_wMIRI.eazypy.zout.fits'),
    'COSMOS': ('COSMOS/catalogs/n3.0_m3.0_v1.0.1/MINERVA-COSMOS_n3.0_m3.0_v1.0.1_ACS+WEBB_Kf444w_SUPER_CATALOG_mophongo.fits',
               'COSMOS/catalogs/n3.0_v1.1/MINERVA-COSMOS_n3.0_m3.0_v1.0.1_ACS+WEBB_Kf444w_SUPER_CATALOG_wMIRI.eazypy.zout.fits'),
    'EGS': ('EGS/catalogs/n2.0_m2.1_v1.3.1/MINERVA-EGS_n2.0_m2.1_v1.3.1_ACS+WEBB_Kf444w_SUPER_CATALOG_mophongo.fits',
            'EGS/catalogs/n2.0_v1.3/MINERVA-EGS_n2.0_m2.1_v1.3.1_ACS+WEBB_Kf444w_SUPER_CATALOG_wMIRI.eazypy.zout.fits'),
}

# stage 3 strata
MAGE = [-np.inf, 24, 26, 27, 28, 29, np.inf]
MAGL = ['< 24', '24–26', '26–27', '27–28', '28–29', '> 29']
ZE = [0, 1, 2, 4, 7, np.inf]
ZL = ['0–1', '1–2', '2–4', '4–7', '≥ 7']
NO_F444W, EAZY_FAILED = 'other: no F444W flux', 'other: eazy failed'
N_CELL, N_NO_F444W, N_SEED1 = 50, 100, 10


def location(arg, env, what):
    p = arg or os.environ.get(env)
    if not p:
        raise SystemExit(f'give --{what} or set ${env}')
    return p


def lines(cat, ids, prior, seed):
    return [f'{c} {i} {prior} {seed}' for c, i in zip(cat, ids)]


def write_lines(path, L):
    if len(set(L)) != len(L):
        raise SystemExit(f'{path}: duplicate task lines')
    with open(path, 'w') as f:
        f.write('\n'.join(L) + '\n')
    print(f'{path}: {len(L)} tasks')


# ---------------------------------------------------------------- stage 2
def stage2_set(bench):
    """core (tuning half) + check (confirmation half, vetoes only), rows of benchmark_sample.csv."""
    S = pd.read_csv(f'{bench}/benchmark_sample.csv', dtype={'id': str})
    C = pd.read_csv(f'{bench}/coverage.csv', dtype={'id': str})
    S = S.merge(C[['id', 'cov_ok']], on='id', how='left', validate='1:1')
    assert (S.use_phot == 1).all() and not S.duplicated('dja_file').any()
    V = S[(S.clean == True) & (S.cov_ok == 1)]  # noqa: E712
    core = V[V.half == 'tune'].assign(role='core')
    conf = V[V.half == 'confirm']
    chk = conf[(conf.z_spec >= 7) | ((conf.mag444 > 26) & (conf.z_spec < 1))].assign(role='check')
    return pd.concat([core, chk], ignore_index=True)


def stage2_lines(T, seed=SEED):
    T = T.sort_values('z_spec', ascending=False)
    hi = T[T.z_spec >= 7]
    lo = T[(T.role == 'core') & (T.z_spec < 7)]
    rng = np.random.default_rng(seed)
    noise = lo.iloc[np.sort(rng.choice(len(lo), min(1000, len(lo)), replace=False))]
    L = []
    for p in PRIORS:
        L += lines(T.catalog_file, T.id, p, 0)
    for p in PRIORS:
        L += lines(hi.catalog_file, hi.id, p, 1)
    L += lines(noise.catalog_file, noise.id, 'production', 1)
    return L, noise


def stage2(a):
    priv = location(a.private, 'NSS_PRIVATE', 'private')
    bench = f'{priv}/benchmark/v45'
    T = stage2_set(bench)
    L, noise = stage2_lines(T)
    os.makedirs(f'{bench}/m5', exist_ok=True)
    noise[['field', 'id']].to_csv(f'{bench}/m5/stage2_seed1_random1000.csv', index=False)
    write_lines(a.out or f'{HERE}/m5_stage2_tasks.txt', L)


# ---------------------------------------------------------------- stage 3
def snr_tot(d, names):
    """quadrature sum of f/e over the valid broad and medium bands (MIRI not counted)."""
    snr2 = np.zeros(len(d))
    for b in MB.BB + MB.MB:
        if 'f_' + b not in names:
            continue
        fb, eb = np.asarray(d['f_' + b], float), np.asarray(d['e_' + b], float)
        v = MB.valid_flux(fb, eb)
        with np.errstate(divide='ignore', invalid='ignore'):
            snr2 += np.where(v, (fb / np.where(v, eb, 1)) ** 2, 0)
    return np.sqrt(snr2)


def parent(minerva):
    """every use_phot = 1 source: F444W mag, total S/N, eazy z_phot and log mass."""
    from astropy.io import fits
    rows = []
    for fld, (cat, zout) in CATS.items():
        d = fits.open(f'{minerva}/{cat}', memmap=True)[1].data
        z = fits.open(f'{minerva}/{zout}', memmap=True)[1].data
        ids = np.asarray(d['id']).astype(np.int64)
        if not np.array_equal(np.asarray(z['id']).astype(np.int64), ids):
            raise SystemExit(f'{fld}: eazy zout not row-matched to the catalogue')
        up = np.asarray(d['use_phot']).astype(int) == 1
        f444 = np.asarray(d['f_f444w'], float)
        ms = np.asarray(z['mass'], float)
        with np.errstate(divide='ignore', invalid='ignore'):
            mag = np.where(f444 > 0, 28.9 - 2.5 * np.log10(f444), np.nan)
            lm = np.where(ms > 0, np.log10(ms), np.nan)
        rows.append(pd.DataFrame(dict(field=fld, id=ids[up].astype(str), mag=mag[up],
                                      snr=snr_tot(d, set(d.columns.names))[up],
                                      z_eazy=np.asarray(z['z_phot'], float)[up], logm_eazy=lm[up])))
    return pd.concat(rows, ignore_index=True)


def strata(P, exclude):
    """drop the excluded (field, id) pairs; label each source's stratum."""
    P = P[[k not in exclude for k in zip(P.field, P.id)]].copy()
    ok = np.isfinite(P.mag) & (P.z_eazy >= 0)
    mb = pd.cut(P.mag, MAGE, labels=MAGL).astype(str)
    zb = pd.cut(P.z_eazy, ZE, right=False, labels=ZL).astype(str)
    P['stratum'] = np.where(ok, 'F444W ' + mb + ' | z ' + zb, np.where(np.isfinite(P.mag), EAZY_FAILED, NO_F444W))
    return P


def draw(P, seed=SEED):
    rng = np.random.default_rng(seed)
    out = []
    for s, g in P.groupby('stratum', sort=True):
        n = N_NO_F444W if s == NO_F444W else N_CELL
        take = g if len(g) <= n else g.iloc[np.sort(rng.choice(len(g), n, replace=False))]
        take = take.assign(weight=len(g) / len(take), n_stratum=len(g))
        take['seed1'] = False
        k = min(N_SEED1, len(take))
        take.iloc[np.sort(rng.choice(len(take), k, replace=False)), take.columns.get_loc('seed1')] = True
        out.append(take)
    return pd.concat(out, ignore_index=True)


def stage3_lines(T):
    T = T.assign(zo=-T.z_eazy.fillna(-1)).sort_values(['zo', 'field', 'id'])
    L = []
    for p in PRIORS:
        L += lines(T.catalog_file, T.id, p, 0)
    s1 = T[T.seed1]
    return L + lines(s1.catalog_file, s1.id, 'production', 1)


def write_subset(src, ids, path, note):
    """the catalogue rows of `ids`, all columns, values unchanged (checked column by column)."""
    from astropy.io import fits
    hdul = fits.open(src, memmap=True)
    hdu = hdul[1]
    cid = np.asarray(hdu.data['id']).astype(np.int64)
    want = np.sort(np.asarray(ids, np.int64))
    pos = {v: i for i, v in enumerate(cid)}
    rows = np.array([pos[v] for v in want], dtype=np.int64)
    if not (np.asarray(hdu.data['use_phot'])[rows].astype(int) == 1).all():
        raise SystemExit(f'{path}: a source with use_phot != 1')
    data = hdu.data[rows]
    sub = fits.BinTableHDU(data=data, header=hdu.header)
    sub.header['HISTORY'] = f'{note} ({len(rows)} rows) of {os.path.basename(src)}; values unchanged'
    fits.HDUList([fits.PrimaryHDU(header=hdul[0].header), sub]).writeto(path, overwrite=True)
    a = fits.open(path)[1].data
    if a.columns.names != hdu.columns.names:
        raise SystemExit(f'{path}: columns differ from the catalogue')
    for c in hdu.columns.names:
        x, y = np.asarray(a[c]), np.asarray(data[c])
        if not (np.array_equal(x, y) or (x.dtype.kind == 'f' and np.array_equal(x, y, equal_nan=True))):
            raise SystemExit(f'{path}: column {c} differs from the catalogue')


def stage3(a):
    priv = location(a.private, 'NSS_PRIVATE', 'private')
    minerva = location(a.minerva, 'MINERVA_SURVEYS', 'minerva')
    bench = f'{priv}/benchmark/v45'
    out = f'{bench}/m5/stage3'
    os.makedirs(out, exist_ok=True)
    S = pd.read_csv(f'{bench}/benchmark_sample.csv', dtype={'id': str})
    P = strata(parent(minerva), set(zip(S.field, S.id)))
    T = draw(P)
    T['catalog_file'] = T.field.map({f: f'minerva_{f.lower()}_stage3.fits' for f in CATS})
    for fld, (cat, _) in CATS.items():
        write_subset(f'{minerva}/{cat}', T[T.field == fld].id, f'{out}/minerva_{fld.lower()}_stage3.fits',
                     'M5 stage-3 random photometric subset (make_m5_tasks.py)')
    T[['field', 'id', 'stratum', 'weight', 'n_stratum', 'mag', 'snr', 'z_eazy', 'logm_eazy', 'seed1',
       'catalog_file']].to_csv(f'{out}/stage3_set.csv', index=False)
    print(f'{out}: {len(T)} galaxies from {len(P)} use_phot = 1 sources without spec-z')
    write_lines(a.out or f'{HERE}/m5_stage3_tasks.txt', stage3_lines(T))


# ---------------------------------------------------------------- miri
# the fitter's MIRI bands (read_photometry.MIRI_BANDS; all of them are emulator bands)
MIRI_BANDS = ('f560w', 'f770w', 'f1000w', 'f1130w', 'f1280w', 'f1500w', 'f1800w', 'f2100w', 'f2550w')


def n_miri_usable(d, names, path=''):
    """per row, the number of MIRI bands the fitter's reader keeps with band set bb_mb_miri (see the docstring).
    The reader's flux-units factor is left out: it does not change which bands are kept."""
    n = np.zeros(len(d), int)
    for b in MIRI_BANDS:
        if 'f_' + b not in names:
            continue
        if 'e_' + b not in names:
            raise SystemExit(f'{path}: MIRI flux column f_{b} has no error column e_{b}')
        if 'flag_mophongo_' + b not in names:
            raise SystemExit(f'{path}: MIRI band {b} has no flag_mophongo_{b}; MIRI is fitted only from the '
                             'mophongo SUPER catalogues')
        f = np.asarray(d['f_' + b], float)
        e = np.asarray(d['e_' + b], float)
        if f'e_{b}_ap' in names:
            e = np.fmax(e, np.asarray(d[f'e_{b}_ap'], float))
        flag = np.asarray(d['flag_mophongo_' + b], float)
        with np.errstate(invalid='ignore'):
            n += MB.valid_flux(f, e) & np.isfinite(flag) & (flag == 0)
    return n


def norm_id(v):
    """catalogue or task-list id as the reader matches it (1234, 1234.0 and '1234' are the same)."""
    try:
        f = float(v)
        if f.is_integer():
            return str(int(f))
    except (TypeError, ValueError):
        pass
    return str(v).strip()


def task_galaxies(path):
    """the distinct (catalogue, id) of a task list, in order of first appearance."""
    with open(path) as f:
        return list(dict.fromkeys(tuple(ln.split()[:2]) for ln in f if ln.strip()))


def miri_counts(galaxies, catalogs):
    """{(catalogue, id): number of usable MIRI bands} for the given galaxies; catalogues read from `catalogs`."""
    from astropy.io import fits
    out = {}
    for cat in dict.fromkeys(c for c, _ in galaxies):
        path = f'{catalogs}/{cat}'
        with fits.open(path, memmap=True) as hdul:
            d = hdul[1].data
            n = n_miri_usable(d, set(hdul[1].columns.names), path)
            row = {norm_id(v): k for k, v in enumerate(d['id'])}
        for c, i in galaxies:
            if c == cat:
                if norm_id(i) not in row:
                    raise SystemExit(f'{path}: id {i} not found')
                out[(c, i)] = int(n[row[norm_id(i)]])
    return out


def miri_lines(task_lists, catalogs):
    """tophat seed-0 lines for the galaxies of each task list (in turn) with >= 1 usable MIRI band."""
    L = []
    for path in task_lists:
        G = task_galaxies(path)
        n = miri_counts(G, catalogs)
        keep = [g for g in G if n[g] > 0]
        per = ', '.join(f'{c} {sum(g[0] == c for g in keep)} of {sum(g[0] == c for g in G)}'
                        for c in sorted({g[0] for g in G}))
        print(f'{os.path.basename(path)}: {len(keep)} of {len(G)} galaxies with MIRI ({per})')
        L += [f'{c} {i} tophat 0' for c, i in keep]
    return L


def miri(a):
    tasks = a.tasks or HERE
    L = miri_lines([f'{tasks}/m5_stage2_tasks.txt', f'{tasks}/m5_stage3_tasks.txt'], a.catalogs or CATS)
    write_lines(a.out or f'{HERE}/m5_miri_tasks.txt', L)


# ---------------------------------------------------------------- refit57-pb
def refit57_pb_lines(src_lines):
    out = []
    for ln in src_lines:
        c, i, p, s = ln.split()
        if p == 'production' and s == '0':
            out.append(f'{c} {i} prospector_beta 0')
    return out


def refit57_pb(a):
    with open(f'{HERE}/m5_refit57_tasks.txt') as f:
        L = refit57_pb_lines(f.read().split('\n')[:-1])
    write_lines(a.out or f'{HERE}/m5_refit57_pb_tasks.txt', L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('what', choices=['stage2', 'stage3', 'miri', 'refit57-pb'])
    ap.add_argument('--private', help='private folder holding benchmark/v45/ (default $NSS_PRIVATE)')
    ap.add_argument('--minerva', help='MINERVA survey folder holding UDS/ COSMOS/ EGS/ (default $MINERVA_SURVEYS)')
    ap.add_argument('--catalogs', help='folder holding the catalogues the task lists name (miri; default $NSS_PRIVATE/catalogs)')
    ap.add_argument('--tasks', help='folder holding m5_stage2_tasks.txt and m5_stage3_tasks.txt (miri; '
                    'default next to this script)')
    ap.add_argument('--out', help='task list to write (default next to this script)')
    a = ap.parse_args(argv)
    {'stage2': stage2, 'stage3': stage3, 'miri': miri, 'refit57-pb': refit57_pb}[a.what](a)


if __name__ == '__main__':
    main()
