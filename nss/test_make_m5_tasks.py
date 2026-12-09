"""Tests of blanca/make_m5_tasks.py, the builder of the M5 stage-2, stage-3 and refit57-pb task lists.

 1. stage 2: every galaxy under all 5 priors at seed 0, every z >= 7 under all 5 at seed 1, production seed 1
    on 1,000 core galaxies at z < 7 only; highest z first; no duplicate line; the same draw every time;
 2. stage 3 strata and draw: excluded (spec-z) sources never drawn; each stratum gives min(size, 50) (100 for
    no F444W flux); weights add up to the stratum's size; seed 1 on min(10, drawn) per stratum; the draw is
    repeatable; stage-3 lines have 5 priors at seed 0 plus production seed 1, highest eazy z first;
 3. the total S/N against a hand sum (invalid bands and MIRI not counted);
 4. write_subset: rows copied with every value unchanged (NaN included), ids sorted, refuses use_phot != 1;
 5. refit57-pb: production seed-0 lines with the prior swapped, nothing else;
 6. locations: no --private and no $NSS_PRIVATE stops with a message;
 7. only when $NSS_PRIVATE and $MINERVA_SURVEYS are set (private data): rebuilding gives the committed
    blanca/m5_stage2_tasks.txt, m5_stage3_tasks.txt and m5_refit57_pb_tasks.txt byte for byte (~30 s);
    otherwise SKIP.

    python test_make_m5_tasks.py
Ends RESULT: PASS or RESULT: FAIL.
"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'blanca'))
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


def t_reproduce():
    print('7. rebuild = committed task lists')
    if not (os.environ.get('NSS_PRIVATE') and os.environ.get('MINERVA_SURVEYS')):
        print('  SKIP (set $NSS_PRIVATE and $MINERVA_SURVEYS to run)')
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
            same = open(f'{tmp}/{name}').read() == open(f'{HERE}/blanca/{name}').read()
            check(f'{name} identical', same)


if __name__ == '__main__':
    for t in (t_stage2, t_stage3, t_snr, t_subset, t_refit57, t_location, t_reproduce):
        t()
    print('RESULT: ' + ('FAIL ' + ', '.join(FAIL) if FAIL else 'PASS'))
    sys.exit(1 if FAIL else 0)
