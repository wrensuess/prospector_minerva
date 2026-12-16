"""Tests of legacy/blanca/prior_refits/make_m5_tasks.py, the builder of the M5 stage-2, stage-3, miri and refit57-pb task lists.

 1. stage 2: every galaxy under all 5 priors at seed 0, every z >= 7 under all 5 at seed 1, production seed 1
    on 1,000 core galaxies at z < 7 only; highest z first; no duplicate line; the same draw every time;
 2. stage 3 strata and draw: excluded (spec-z) sources never drawn; each stratum gives min(size, 50) (100 for
    no F444W flux); weights add up to the stratum's size; seed 1 on min(10, drawn) per stratum; the draw is
    repeatable; stage-3 lines have 5 priors at seed 0 plus production seed 1, highest eazy z first;
 3. the total S/N against a hand sum (invalid bands and MIRI not counted);
 4. write_subset: rows copied with every value unchanged (NaN included), ids sorted, refuses use_phot != 1;
 5. refit57-pb: production seed-0 lines with the prior swapped, nothing else;
 6. locations: no --private and no $NSS_PRIVATE stops with a message;
 7. the usable-MIRI rule on a small made-up catalogue, one row per case: flag != 0, flag NaN, flux NaN, error
    0 but aperture error > 0 (kept), strongly negative flux (masked), mildly negative flux (kept), the aperture
    error saving a negative flux, no MIRI at all; a MIRI flux column without its flag column is refused;
 8. miri lines from two tiny task lists: galaxies of the stage-2 list in order of first appearance, then the
    stage-3 list's; only those with MIRI; one tophat seed-0 line each; an id missing from its catalogue and a
    galaxy in both lists are refused;
 9. only when efsps_photfit can be imported ($EFSPS_PARENT, the folder holding it, is put on the path): on the
    made-up catalogue, the builder's count of usable MIRI bands per galaxy equals the number of MIRI bands the
    fitter's reader (read_photometry.read_fits, band set bb_mb_miri) returns with an error; otherwise SKIP;
10. rebuilding gives the committed task lists byte for byte: m5_miri_tasks.txt when the stage-2 and stage-3
    catalogues sit in $NSS_PRIVATE/catalogs (~20 s); m5_stage2_tasks.txt, m5_stage3_tasks.txt and m5_refit57_pb_tasks.txt only
    when $NSS_PRIVATE and $MINERVA_SURVEYS are set (private data, ~30 s); otherwise SKIP.

    python legacy/blanca/prior_refits/test_make_m5_tasks.py
    EFSPS_PARENT=... NSS_PRIVATE=... MINERVA_SURVEYS=... python legacy/blanca/prior_refits/test_make_m5_tasks.py     (every section)
Ends RESULT: PASS or RESULT: FAIL.
"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CATS = os.path.join(os.environ["NSS_PRIVATE"], "catalogs") if os.environ.get("NSS_PRIVATE") else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")   # the private minerva_*.fits subsets: $NSS_PRIVATE/catalogs on the Mac, the top of nss_test/ in a Blanca bundle
import make_m5_tasks as M  # noqa: E402

FAIL = []


def check(name, ok, detail=''):
    print(f'  {"ok  " if ok else "FAIL"} {name}' + (f'  ({detail})' if detail else ''))
    if not ok:
        FAIL.append(name)


def t_stage2():
    print('1. stage 2')
    rng = np.random.default_rng(1)
    n_core, n_chk = 3000, 60
    z = np.concatenate([rng.uniform(0, 12, n_core), rng.uniform(7, 12, n_chk)])
    T = pd.DataFrame(dict(id=[str(100000 + i) for i in range(n_core + n_chk)], z_spec=z,
                          role=['core'] * n_core + ['check'] * n_chk,
                          catalog_file=rng.choice(['minerva_uds_benchmark.fits', 'minerva_egs_benchmark.fits'],
                                                  n_core + n_chk)))
    L, noise = M.stage2_lines(T)
    L2, _ = M.stage2_lines(T)
    hi = (T.z_spec >= 7).sum()
    check('length = 5 x all + 5 x z>=7 + 1000', len(L) == 5 * len(T) + 5 * hi + 1000, len(L))
    check('no duplicate line', len(set(L)) == len(L))
    check('repeatable', L == L2)
    zmap = dict(zip(T.id, T.z_spec))
    s0 = [ln.split() for ln in L if ln.endswith(' 0')]
    for p in M.PRIORS:
        ids = [x[1] for x in s0 if x[2] == p]
        check(f'{p} seed 0: every galaxy once, highest z first',
              sorted(ids) == sorted(T.id) and all(np.diff([zmap[i] for i in ids]) <= 0))
        s1 = {x[1] for x in (ln.split() for ln in L) if x[2] == p and x[3] == '1'}
        want = set(T.id[T.z_spec >= 7])
        if p == 'production':
            extra = s1 - want
            check('production seed 1: every z>=7 plus 1000 core z<7',
                  want <= s1 and len(extra) == 1000
                  and all(zmap[i] < 7 for i in extra) and set(T.role[T.id.isin(extra)]) == {'core'})
        else:
            check(f'{p} seed 1: exactly the z>=7 galaxies', s1 == want)
    check('noise frame matches the lines', set(noise.id) <= {x[1] for x in (ln.split() for ln in L)})


def fake_parent(rng, n=20000):
    mag = rng.uniform(20, 31, n)
    mag[rng.random(n) < 0.08] = np.nan               # no positive F444W
    z = rng.uniform(0, 9, n)
    z[rng.random(n) < 0.03] = -1.0                    # eazy failed
    return pd.DataFrame(dict(field=rng.choice(['UDS', 'COSMOS', 'EGS'], n), id=[str(i) for i in range(n)],
                             mag=mag, snr=rng.lognormal(3, 1, n), z_eazy=z, logm_eazy=rng.uniform(6, 11, n)))


def t_stage3():
    print('2. stage 3 strata, draw and lines')
    rng = np.random.default_rng(2)
    P0 = fake_parent(rng)
    small = (P0.mag < 24) & (P0.z_eazy >= 7)
    keep = np.flatnonzero(small)[-7:]                 # leave a 7-source stratum (ids past the excluded 500)
    P0 = P0[~small | P0.index.isin(keep)].reset_index(drop=True)
    excl = set(zip(P0.field[:500], P0.id[:500]))
    P = M.strata(P0, excl)
    check('excluded sources removed', len(P) == len(P0) - 500 and not (set(zip(P.field, P.id)) & excl))
    check('no F444W -> its stratum', (P.stratum[~np.isfinite(P.mag)] == M.NO_F444W).all())
    check('eazy failed with F444W -> its stratum',
          (P.stratum[np.isfinite(P.mag) & (P.z_eazy < 0)] == M.EAZY_FAILED).all())
    T = M.draw(P)
    T2 = M.draw(P)
    check('draw repeatable', T.id.tolist() == T2.id.tolist() and T.seed1.tolist() == T2.seed1.tolist())
    ok_n = ok_w = ok_s = True
    for s, g in P.groupby('stratum'):
        t = T[T.stratum == s]
        cap = M.N_NO_F444W if s == M.NO_F444W else M.N_CELL
        ok_n &= len(t) == min(len(g), cap) and set(t.id) <= set(g.id) and not t.id.duplicated().any()
        ok_w &= np.isclose(t.weight.sum(), len(g))
        ok_s &= t.seed1.sum() == min(M.N_SEED1, len(t))
    check('per stratum min(size, cap) drawn, from the stratum', ok_n)
    check('weights add up to each stratum size', ok_w)
    check('seed 1 on min(10, drawn) per stratum', ok_s)
    t = T[T.stratum == 'F444W < 24 | z ≥ 7']
    check('a 7-source stratum is taken whole, weight 1', len(t) == 7 and np.allclose(t.weight, 1))
    T['catalog_file'] = 'minerva_' + T.field.str.lower() + '_stage3.fits'
    L = M.stage3_lines(T)
    check('stage-3 length = 5 x drawn + seed 1', len(L) == 5 * len(T) + T.seed1.sum(), len(L))
    check('no duplicate line', len(set(L)) == len(L))
    zmap = dict(zip(T.id, T.z_eazy))
    ids = [ln.split()[1] for ln in L if ln.split()[2] == 'tophat']
    check('highest eazy z first', all(np.diff([zmap[i] for i in ids]) <= 0))
    check('seed 1 only under production',
          {tuple(ln.split()[2:]) for ln in L if ln.endswith(' 1')} == {('production', '1')})


def t_snr():
    print('3. total S/N')
    names = {'f_f444w', 'e_f444w', 'f_f150w', 'e_f150w', 'f_f770w', 'e_f770w', 'f_f335m', 'e_f335m'}
    d = {'f_f444w': np.array([10., 10.]), 'e_f444w': np.array([1., 1.]),
         'f_f150w': np.array([6., -20.]), 'e_f150w': np.array([2., 1.]),      # second: f + 5e < 0, invalid
         'f_f335m': np.array([np.nan, 8.]), 'e_f335m': np.array([1., 2.]),    # first: NaN flux, invalid
         'f_f770w': np.array([100., 100.]), 'e_f770w': np.array([1., 1.])}    # MIRI, never counted

    class D(dict):
        def __len__(self):
            return 2
    got = M.snr_tot(D(d), names)
    want = np.array([np.hypot(10, 3), np.hypot(10, 4)])
    check('S/N = quadrature sum over valid BB+MB, no MIRI', np.allclose(got, want), f'{got} vs {want}')


def t_subset():
    print('4. write_subset')
    from astropy.io import fits
    with tempfile.TemporaryDirectory() as tmp:
        ids = np.array([5, 3, 9, 1, 7])
        cols = [fits.Column('id', 'K', array=ids), fits.Column('use_phot', 'I', array=[1, 1, 0, 1, 1]),
                fits.Column('f_f444w', 'D', array=[1.5, np.nan, 2.0, -3.0, 4.25]),
                fits.Column('name', '6A', array=['a', 'bb', 'c', 'dd', 'e'])]
        src = f'{tmp}/cat.fits'
        fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols)]).writeto(src)
        out = f'{tmp}/sub.fits'
        M.write_subset(src, ['7', '3', '1'], out, 'test subset')
        a = fits.open(out)[1].data
        check('ids sorted, rows right', a['id'].tolist() == [1, 3, 7])
        check('values unchanged (NaN kept)', np.array_equal(a['f_f444w'], [-3.0, np.nan, 4.25], equal_nan=True)
              and a['name'].tolist() == ['dd', 'bb', 'e'])
        try:
            M.write_subset(src, ['9'], f'{tmp}/bad.fits', 'test')
            check('use_phot != 1 refused', False)
        except SystemExit:
            check('use_phot != 1 refused', True)


def t_refit57():
    print('5. refit57-pb')
    src = ['a.fits 1 production 0', 'a.fits 1 production 1', 'b.fits 2 tophat 0', 'b.fits 3 production 0']
    check('prior swapped on production seed 0 only',
          M.refit57_pb_lines(src) == ['a.fits 1 prospector_beta 0', 'b.fits 3 prospector_beta 0'])


def t_location():
    print('6. locations')
    old = os.environ.pop('NSS_PRIVATE', None)
    try:
        M.location(None, 'NSS_PRIVATE', 'private')
        check('missing location stops', False)
    except SystemExit:
        check('missing location stops', True)
    finally:
        if old is not None:
            os.environ['NSS_PRIVATE'] = old
    check('argument wins', M.location('/x', 'NSS_PRIVATE', 'private') == '/x')


# made-up MIRI catalogue: (id, {band: (flux, error, aperture error, flag)}, usable MIRI bands)
# f560w has no aperture-error column; f444w is not MIRI and never counts
UNIT = '10**1 nJy'
MIRI_ROWS = [
    (1, {'f770w': (10., 1., 1., 0), 'f1800w': (10., 1., 1., 1)}, 1),               # flag != 0
    (2, {'f770w': (10., 1., 1., np.nan), 'f1800w': (np.nan, 1., 1., 0)}, 0),        # flag NaN; flux NaN
    (3, {'f770w': (10., 0., 2., 0), 'f1800w': (-20., 1., 1., 0)}, 1),               # e = 0, e_ap > 0; f + 5e < 0
    (4, {'f770w': (-3., 1., 1., 0), 'f1800w': (5., 1., np.nan, 0)}, 2),             # mildly negative; e_ap NaN
    (5, {'f770w': (-20., 1., 5., 0), 'f560w': (4., 2., None, 0)}, 2),               # e_ap saves it; no _ap column
    (6, {'f770w': (10., 0., np.nan, 0), 'f560w': (4., -1., None, 0)}, 0),           # no usable error
    (7, {}, 0),                                                                     # no MIRI flux at all
]


def miri_catalogue(path, drop_flag=None):
    from astropy.io import fits
    ids = [r[0] for r in MIRI_ROWS]
    blank = (np.nan, np.nan, np.nan, np.nan)
    cols = [fits.Column('id', 'K', array=ids),
            fits.Column('f_f444w', 'D', unit=UNIT, array=[1e4] * len(ids)),
            fits.Column('e_f444w', 'D', unit=UNIT, array=[1.] * len(ids))]
    for b in ('f560w', 'f770w', 'f1800w'):
        v = np.array([[np.nan if x is None else x for x in r[1].get(b, blank)] for r in MIRI_ROWS], float)
        cols += [fits.Column('f_' + b, 'D', unit=UNIT, array=v[:, 0]),
                 fits.Column('e_' + b, 'D', unit=UNIT, array=v[:, 1])]
        if b != 'f560w':
            cols.append(fits.Column(f'e_{b}_ap', 'D', unit=UNIT, array=v[:, 2]))
        if b != drop_flag:
            cols.append(fits.Column('flag_mophongo_' + b, 'D', array=v[:, 3]))
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols)]).writeto(path)


def t_miri_rule():
    print('7. usable-MIRI rule')
    from astropy.io import fits
    with tempfile.TemporaryDirectory() as tmp:
        miri_catalogue(f'{tmp}/cat.fits')
        h = fits.open(f'{tmp}/cat.fits')[1]
        got = M.n_miri_usable(h.data, set(h.columns.names))
        want = np.array([r[2] for r in MIRI_ROWS])
        check('usable MIRI bands per row', np.array_equal(got, want), f'{got.tolist()} vs {want.tolist()}')
        miri_catalogue(f'{tmp}/noflag.fits', drop_flag='f1800w')
        h = fits.open(f'{tmp}/noflag.fits')[1]
        try:
            M.n_miri_usable(h.data, set(h.columns.names))
            check('MIRI band without flag_mophongo_ refused', False)
        except SystemExit:
            check('MIRI band without flag_mophongo_ refused', True)


def t_miri_lines():
    print('8. miri lines')
    with tempfile.TemporaryDirectory() as tmp:
        miri_catalogue(f'{tmp}/a.fits')
        miri_catalogue(f'{tmp}/b.fits')
        with open(f'{tmp}/m5_stage2_tasks.txt', 'w') as f:
            f.write('a.fits 4 production 0\na.fits 2 production 0\na.fits 1 production 0\n'
                    'a.fits 4 tophat 0\na.fits 3 tophat 1\na.fits 5 production 0\n')
        with open(f'{tmp}/m5_stage3_tasks.txt', 'w') as f:
            f.write('b.fits 7 production 0\nb.fits 5 production 0\nb.fits 1 production 0\nb.fits 5 tophat 0\n')
        M.main(['miri', '--catalogs', tmp, '--tasks', tmp, '--out', f'{tmp}/miri.txt'])
        got = open(f'{tmp}/miri.txt').read()
        want = 'a.fits 4 tophat 0\na.fits 1 tophat 0\na.fits 3 tophat 0\na.fits 5 tophat 0\n' \
               'b.fits 5 tophat 0\nb.fits 1 tophat 0\n'
        check('stage 2 then stage 3, first-appearance order, MIRI galaxies only, tophat 0', got == want,
              got.replace('\n', '; '))
        with open(f'{tmp}/m5_stage3_tasks.txt', 'a') as f:
            f.write('b.fits 99 production 0\n')
        try:
            M.main(['miri', '--catalogs', tmp, '--tasks', tmp, '--out', f'{tmp}/miri2.txt'])
            check('id missing from its catalogue refused', False)
        except SystemExit:
            check('id missing from its catalogue refused', True)
        with open(f'{tmp}/m5_stage3_tasks.txt', 'w') as f:
            f.write('a.fits 1 production 0\n')
        try:
            M.main(['miri', '--catalogs', tmp, '--tasks', tmp, '--out', f'{tmp}/miri3.txt'])
            check('a galaxy in both lists refused (duplicate line)', False)
        except SystemExit:
            check('a galaxy in both lists refused (duplicate line)', True)


def t_miri_reader():
    print('9. usable-MIRI rule = the fitter\'s reader')
    if os.environ.get('EFSPS_PARENT'):
        sys.path.insert(0, os.environ['EFSPS_PARENT'])
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    try:
        from minerva_nss.fit import read_photometry as P
    except ImportError as e:
        print(f'  SKIP (efsps_photfit not importable: {e}; set $EFSPS_PARENT to the folder holding it)')
        return
    with tempfile.TemporaryDirectory() as tmp:
        miri_catalogue(f'{tmp}/cat.fits')
        ids = [str(r[0]) for r in MIRI_ROWS]
        ph = P.read_fits(f"{tmp}/cat.fits", ids, verbose=False, band_set="bb_mb_miri")
        reader = [sum(1 for b, e in zip(p.bands, p.err) if b.split('_', 1)[-1] in P.MIRI_BANDS and np.isfinite(e))
                  for p in ph]
        from astropy.io import fits
        h = fits.open(f'{tmp}/cat.fits')[1]
        ours = M.n_miri_usable(h.data, set(h.columns.names)).tolist()
        check('per-galaxy usable MIRI bands: builder = reader', ours == reader, f'{ours} vs {reader}')
        check('the MIRI band lists agree', set(M.MIRI_BANDS) == set(P.MIRI_BANDS))


def t_reproduce():
    print('10. rebuild = committed task lists')
    with tempfile.TemporaryDirectory() as tmp:
        cats = [f'{CATS}/minerva_{f}_{s}.fits' for f in ('uds', 'cosmos', 'egs') for s in ('benchmark', 'stage3')]
        if all(os.path.exists(c) for c in cats):
            M.main(['miri', '--out', f'{tmp}/m5_miri_tasks.txt'])
            same = open(f'{tmp}/m5_miri_tasks.txt').read() == open(f'{HERE}/m5_miri_tasks.txt').read()
            check('m5_miri_tasks.txt identical', same)
        else:
            print('  SKIP m5_miri_tasks.txt (the stage-2 and stage-3 catalogues are not in $NSS_PRIVATE/catalogs)')
    if not (os.environ.get('NSS_PRIVATE') and os.environ.get('MINERVA_SURVEYS')):
        print('  SKIP stage2, stage3, refit57-pb (set $NSS_PRIVATE and $MINERVA_SURVEYS to run)')
        return
    import shutil
    with tempfile.TemporaryDirectory() as tmp:
        priv = f'{tmp}/priv/benchmark/v45'          # private outputs go to a copy, never the real folder
        os.makedirs(priv)
        for f in ('benchmark_sample.csv', 'coverage.csv'):
            shutil.copy(f'{os.environ["NSS_PRIVATE"]}/benchmark/v45/{f}', priv)
        for what, name in (('stage2', 'm5_stage2_tasks.txt'), ('refit57-pb', 'm5_refit57_pb_tasks.txt'),
                           ('stage3', 'm5_stage3_tasks.txt')):
            M.main([what, '--private', f'{tmp}/priv', '--out', f'{tmp}/{name}'])
            same = open(f'{tmp}/{name}').read() == open(f'{HERE}/{name}').read()
            check(f'{name} identical', same)


if __name__ == '__main__':
    for t in (t_stage2, t_stage3, t_snr, t_subset, t_refit57, t_location, t_miri_rule, t_miri_lines,
              t_miri_reader, t_reproduce):
        t()
    print('RESULT: ' + ('FAIL ' + ', '.join(FAIL) if FAIL else 'PASS'))
    sys.exit(1 if FAIL else 0)
