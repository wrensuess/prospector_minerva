"""Synthetic checks of close_pairs.py with known answers (no survey data, no fits; ~1-2 min).

    python test_close_pairs.py   -> ends with RESULT: PASS or RESULT: FAIL (exit code 1)

Runs from any working directory. The synthetic sky: a square field with a masked hole, unclustered
galaxies plus groups (members share a true redshift and sit within ~6 arcsec of each other), a known
photo-z error (core Gaussian + a known fraction of outliers with redshifts drawn at random).

1. geometry: tangent-plane separations; footprint area; unmasked annulus area inside and at a hole;
2. background: with no clustering the expected pair count matches the observed one (control annulus,
   the default; ring, tiles, global); with a depth gradient all but one global density stay unbiased;
3. models: the pair-model convolution and the member metrics (nmad, f_out) against Monte Carlo;
4. recovery: phot-phot (same population, the sqrt 2), phot-spec (no sqrt 2), faint targets with a
   known bright-partner model, under a depth gradient, and with stratified target weights;
   the number of physical pairs against the true count;
   each within its bootstrap error (the outlier fraction is limited by the random pairs' noise;
   it comes from counts, member_out_from_pairs);
   a partner model fitted to the partners' own errors (fit_member);
5. an attractor cusp: leaving out |dz| < xmin brings the core width back towards the truth;
6. a paired difference between two redshift assignments of the same targets recovers an injected
   change in outlier fraction, with a smaller error than two independent fits would give;
7. inputs: posterior draws (identical draws = the point estimate; noisy draws widen the core as
   expected); partners whose redshifts follow each assignment (phot-phot under two priors); the
   table-level field_counts from ra, dec equals pair_counts on the tangent plane; the ring background
   (the alternative to the control annulus) also recovers the errors.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import close_pairs as cp  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        FAILS.append(name)


L = 1500.0                      # field side, arcsec
HOLE = (500.0, 900.0, 90.0)     # masked circle x, y, r


def in_mask(x, y):
    return ((x >= 0) & (x < L) & (y >= 0) & (y < L)
            & (np.hypot(x - HOLE[0], y - HOLE[1]) >= HOLE[2]))


def sky(seed, n_bg=30000, n_grp=3000, mean_sat=3.0, gradient=0.0):
    """positions, true z, group id (-1 = field). gradient g: density ~ 1 + g (x/L - 1/2)."""
    rng = np.random.default_rng(seed)

    def xs(n):
        if gradient == 0:
            return rng.uniform(0, L, n)
        u = rng.uniform(0, 1, 4 * n)      # rejection sampling of the linear density
        a = rng.uniform(0, 1 + gradient / 2, 4 * n) < 1 + gradient * (u - 0.5)
        return u[a][:n] * L

    def zs(n):
        return np.clip(rng.gamma(2.2, 0.9, n), 0.05, 9)

    x = [xs(n_bg)]
    y = [rng.uniform(0, L, n_bg)]
    z = [zs(n_bg)]
    g = [np.full(n_bg, -1)]
    cx, cy, cz = xs(n_grp), rng.uniform(0, L, n_grp), zs(n_grp)
    nm = 1 + rng.poisson(mean_sat, n_grp)
    gi = np.repeat(np.arange(n_grp), nm)
    x.append(cx[gi] + rng.normal(0, 6.0, gi.size))
    y.append(cy[gi] + rng.normal(0, 6.0, gi.size))
    z.append(cz[gi] + rng.normal(0, 0.0005, gi.size) * (1 + cz[gi]))
    g.append(gi)
    x, y, z, g = (np.concatenate(a) for a in (x, y, z, g))
    k = in_mask(x, y)
    return x[k], y[k], z[k], g[k]


def photoz(z, sigma, f_out, rng, zmax=8.0):
    """z_phot: core Gaussian in (1 + z); a fraction f_out drawn uniformly in 0-zmax. Returns z_phot, e."""
    zp = z + rng.normal(0, sigma, z.size) * (1 + z)
    o = rng.random(z.size) < f_out
    zp[o] = rng.uniform(0, zmax, o.sum())
    zp = np.clip(zp, 0.0, None)
    return zp, (zp - z) / (1 + z)


def true_phys(x, y, g, t, p, rmin=2.5, rmax=15.0):
    it, jp, _ = cp.find_pairs(x[t], y[t], x[p], y[p], rmin, rmax, t_key=t, p_key=p)
    return int(np.sum((g[t][it] >= 0) & (g[t][it] == g[p][jp])))


def footprint(x, y):
    return cp.Footprint(x, y, pix=2.0, smooth=10.0)


def blocks(x, y, size=150.0):
    return (x // size).astype(int) * 1000 + (y // size).astype(int)


# ---------------------------------------------------------------- 1. geometry
ra0, dec0 = 150.1, 52.8
ra = np.array([ra0, ra0 + 10 / 3600 / np.cos(np.radians(dec0)), ra0])
dec = np.array([dec0, dec0, dec0 + 10 / 3600])
tx, ty = cp.tangent_plane(ra, dec, ra0, dec0)
check('tangent plane: 10 arcsec in ra and dec', np.allclose(np.hypot(tx[1:], ty[1:]), 10, rtol=1e-4),
      f'{np.hypot(tx[1:], ty[1:])}')

rng0 = np.random.default_rng(0)
x, y, z, g = sky(1)
fp = footprint(x, y)
area_true = L * L - np.pi * HOLE[2] ** 2
check('footprint area within 2%', abs(fp.area / area_true - 1) < 0.02, f'{fp.area / area_true:.4f}')
a_in = fp.annulus_area(np.array([300.0]), np.array([300.0]), 2.5, 15.0)[0]
a_exact = np.pi * (15 ** 2 - 2.5 ** 2)
check('annulus area inside the field within 3%', abs(a_in / a_exact - 1) < 0.03, f'{a_in / a_exact:.4f}')
# the annulus convolution on an exact mask, at the hole edge, against Monte Carlo
pix = 1.0
gx, gy = np.meshgrid(np.arange(0, L, pix) + pix / 2, np.arange(0, L, pix) + pix / 2, indexing='ij')
fpx = cp.Footprint(mask=in_mask(gx, gy), origin=(0.0, 0.0), pix=pix)
px, py = HOLE[0] + HOLE[2] + 3.0, HOLE[1]
rr, th = np.sqrt(rng0.uniform(2.5 ** 2, 15 ** 2, 200000)), rng0.uniform(0, 2 * np.pi, 200000)
mc = in_mask(px + rr * np.cos(th), py + rr * np.sin(th)).mean() * a_exact
a_edge = fpx.annulus_area(np.array([px]), np.array([py]), 2.5, 15.0)[0]
check('annulus area at a hole edge (exact mask) within 3% of Monte Carlo', abs(a_edge / mc - 1) < 0.03,
      f'{a_edge / a_exact:.3f} vs {mc / a_exact:.3f} of the full annulus')

# ---------------------------------------------------------------- 2. randoms
rng = np.random.default_rng(2)
for grad in (0.0, 1.4):
    xu, yu, zu, gu = sky(3, n_bg=40000, n_grp=0, gradient=grad)
    fpu = footprint(xu, yu)
    t = np.arange(len(xu))
    zt = zu
    res = {}
    for mode in ('global', 'tile', 'ring', 'control'):
        pc = cp.pair_counts(fpu, xu, yu, zt, xu, yu, zu, t_key=t, p_key=t, mode=mode, seed=4)
        res[mode] = pc['n_pairs'] / pc['n_random']
    if grad == 0:
        check('no clustering, uniform: pairs / background = 1 (global, tiles, ring, control) within 1.5%',
              all(abs(v - 1) < 0.015 for v in res.values()), str({k: round(v, 4) for k, v in res.items()}))
    else:
        check('no clustering, depth gradient: control, ring and tiles unbiased within 1.5%, global biased by > 8%',
              all(abs(res[k] - 1) < 0.015 for k in ('tile', 'ring', 'control')) and res['global'] - 1 > 0.08,
              str({k: round(v, 4) for k, v in res.items()}))

# ---------------------------------------------------------------- 3. models
m = cp.member_model(0.03, 0.12, 0.8)
e1 = np.where(rng.random(400000) < 0.12, rng.normal(0, 0.8, 400000), rng.normal(0, 0.03, 400000))
e2 = np.where(rng.random(400000) < 0.12, rng.normal(0, 0.8, 400000), rng.normal(0, 0.03, 400000))
h, _ = np.histogram(np.clip(np.abs(e1 - e2), 0, cp.EDGES[-1] - 1e-9), cp.EDGES)
P = cp.folded_bin_probs(cp.convolve(m, m), cp.EDGES)
chi2 = np.sum((h - 400000 * P) ** 2 / np.maximum(400000 * P, 1))
check('pair model (convolution) matches Monte Carlo', chi2 / len(P) < 2.0, f'chi2/bin {chi2 / len(P):.2f}')
mm = cp.model_metrics(m)
check('member metrics match Monte Carlo (nmad 2%, f_out 0.005)',
      abs(mm['nmad'] / cp.nmad(e1) - 1) < 0.02 and abs(mm['f_out'] - cp.outlier_frac(e1)) < 0.005,
      f"nmad {mm['nmad']:.4f} vs {cp.nmad(e1):.4f}, f_out {mm['f_out']:.4f} vs {cp.outlier_frac(e1):.4f}")
check('pair-level outlier conversion inverts (1-f)^2 for a narrow core',
      abs(cp.member_out_from_pairs(0.9 ** 2, 0.001, 'same') - 0.1) < 1e-6
      and abs(cp.member_out_from_pairs(0.9, 0.05, 'spec') - 0.1) < 1e-9)


# ---------------------------------------------------------------- 4. recovery
NB = 30   # bootstrap resamples per case


def recover(name, pc, kw, sig, e_true, n_true):
    """full fit within max(8%, 3 bootstrap sigma) of the true core sigma, the true f_out within
    3 bootstrap sigma + 0.01, the physical pair count within 3 sigma + 5%."""
    b = cp.bootstrap([pc], [kw], nboot=NB, seed=21)[0]
    f, er = b['fit'], b['err']
    f_true = cp.outlier_frac(e_true)
    ok = (abs(f['sigma'] - sig) < max(0.08 * sig, 3 * er['sigma'])
          and abs(f['f_out'] - f_true) < 3 * er['f_out'] + 0.01
          and abs(f['n_phys'] - n_true) < 3 * er['n_phys'] + 0.05 * n_true)
    check(name, ok, f"sigma {f['sigma']:.4f} +- {er['sigma']:.4f} (true {sig}), f_out {f['f_out']:.3f} +- "
                    f"{er['f_out']:.3f} (true {f_true:.3f}), n_phys {f['n_phys']:.0f} +- {er['n_phys']:.0f} "
                    f"(true {n_true})")
    return b


# a more strongly clustered sky than in 1-2: more physical pairs per random pair
x, y, z, g = sky(1, n_bg=20000, n_grp=5000, mean_sat=3.0)
fp = footprint(x, y)
t = np.arange(len(x))
cells = blocks(x, y)
SIG, FO = 0.03, 0.10
zph, e = photoz(z, SIG, FO, rng)
pc = cp.pair_counts(fp, x, y, zph, x, y, zph, t_key=t, p_key=t, cells=cells, seed=5)
b_pp = recover('phot-phot, same population (sqrt 2)', pc, dict(partner='same'), SIG, e, true_phys(x, y, g, t, t))
fit_bad = cp.fit_pairs(pc['D'].sum(0), pc['R'].sum(0), partner='spec')
check('treating phot-phot as phot-spec inflates sigma by about sqrt 2', 1.25 < fit_bad['sigma'] / SIG < 1.6,
      f"{fit_bad['sigma'] / SIG:.3f}")

# phot-spec: a third of the galaxies have exact redshifts and are the partners
p = np.nonzero(rng.random(len(x)) < 0.33)[0]
pc_s = cp.pair_counts(fp, x, y, zph, x[p], y[p], z[p], t_key=t, p_key=p, denom='partner', cells=cells, seed=6)
recover('phot-spec (no sqrt 2)', pc_s, dict(partner='spec'), SIG, e, true_phys(x, y, g, t, p))

# faint targets (sigma 0.06, 25% outliers) against bright partners whose model is fitted to their own
# (spec-z-like) errors
faint = rng.random(len(x)) < 0.5
tf, pb = np.nonzero(faint)[0], np.nonzero(~faint)[0]
zf, ef = photoz(z[tf], 0.06, 0.25, rng)
zb, eb = photoz(z[pb], 0.02, 0.04, rng)
pm = cp.fit_member(eb)
check('fit_member recovers a directly measured error model', abs(pm['sigma'] / 0.02 - 1) < 0.05
      and abs(pm['f_out'] - cp.outlier_frac(eb)) < 0.005, f"sigma {pm['sigma']:.4f}, f_out {pm['f_out']:.3f}")
pc_f = cp.pair_counts(fp, x[tf], y[tf], zf, x[pb], y[pb], zb, t_key=tf, p_key=pb, cells=cells[tf], seed=7)
recover('faint targets vs bright partners with a known model', pc_f, dict(partner=pm['partner']), 0.06, ef,
        true_phys(x, y, g, tf, pb))

# depth gradient with clustering (control annulus, the default)
xg, yg, zg, gg = sky(8, n_bg=20000, n_grp=5000, gradient=1.4)
fpg = footprint(xg, yg)
zgp, eg = photoz(zg, SIG, FO, rng)
tg = np.arange(len(xg))
pc_g = cp.pair_counts(fpg, xg, yg, zgp, xg, yg, zgp, t_key=tg, p_key=tg, cells=blocks(xg, yg), seed=9)
recover('phot-phot under a depth gradient (control annulus)', pc_g, dict(partner='same'), SIG, eg,
        true_phys(xg, yg, gg, tg, tg))

# stratified target weights: keep 30% of the z > 1.5 galaxies, weight 1/0.3; partners are everyone
keep = (z < 1.5) | (rng.random(len(x)) < 0.3)
tw = np.nonzero(keep)[0]
w = np.where(z[tw] < 1.5, 1.0, 1 / 0.3)
pc_w = cp.pair_counts(fp, x[tw], y[tw], zph[tw], x, y, zph, t_key=tw, p_key=t, wt=w, cells=cells[tw], seed=10)
b_w = cp.bootstrap([pc_w], [dict(partner='same')], nboot=NB, seed=22)[0]
fw, fa = b_w['fit'], b_pp['fit']
check('weighted stratified targets: same answer as all targets (within 3 bootstrap sigma)',
      abs(fw['sigma'] - fa['sigma']) < 3 * b_w['err']['sigma'] + 0.002
      and abs(fw['f_out'] - fa['f_out']) < 3 * b_w['err']['f_out'] + 0.01,
      f"sigma {fw['sigma']:.4f} vs {fa['sigma']:.4f}, f_out {fw['f_out']:.3f} +- {b_w['err']['f_out']:.3f} "
      f"vs {fa['f_out']:.3f}")

# ---------------------------------------------------------------- 5. attractor cusp
za = zph.copy()
for zat in (1.0, 2.0, 3.0):                      # 90% of galaxies within 0.4 of an attractor snap onto it
    snap = (np.abs(za - zat) < 0.4) & (rng.random(len(za)) < 0.9)
    za[snap] = zat + rng.normal(0, 0.0005, snap.sum())
ea = (za - z) / (1 + z)
pc_a = cp.pair_counts(fp, x, y, za, x, y, za, t_key=t, p_key=t, seed=11)
fa0 = cp.fit_pairs(pc_a['D'].sum(0), pc_a['R'].sum(0))
fa1 = cp.fit_pairs(pc_a['D'].sum(0), pc_a['R'].sum(0), xmin=0.01)
check('attractor cusp: the full fit is too narrow; leaving out |dz| < 0.01 comes closer to the true nmad',
      fa0['nmad'] < 0.85 * cp.nmad(ea) and abs(fa1['nmad'] / cp.nmad(ea) - 1) < abs(fa0['nmad'] / cp.nmad(ea) - 1),
      f"nmad {fa0['nmad']:.4f} -> {fa1['nmad']:.4f} (true {cp.nmad(ea):.4f})")

# ---------------------------------------------------------------- 6. paired difference
zB = zph.copy()
extra = rng.random(len(zB)) < 0.10                                # B: 10% more outliers
zB[extra] = rng.uniform(0, 8, extra.sum())
eB = (zB - z) / (1 + z)
# the targets' redshifts change (A vs B); the partners keep A, as trusted partners keep theirs
pm_a = cp.fit_member(e)
pcAB = cp.pair_counts(fp, x, y, np.vstack([zph, zB]), x, y, zph, t_key=t, p_key=t, cells=cells, seed=12)
bA, bB = cp.bootstrap([pcAB], [dict(partner=pm_a['partner'])], nboot=NB, seed=13)
d_true = cp.outlier_frac(eB) - cp.outlier_frac(e)
d = bB['fit']['f_out'] - bA['fit']['f_out']
d_err = np.std(bB['boot']['f_out'] - bA['boot']['f_out'])
indep = np.hypot(bA['err']['f_out'], bB['err']['f_out'])
check('paired difference recovers the injected change (3 sigma)', abs(d - d_true) < 3 * d_err + 0.01,
      f'delta f_out {d:.3f} +- {d_err:.3f} (true {d_true:.3f})')
check('paired error smaller than independent errors', d_err < indep, f'{d_err:.4f} < {indep:.4f}')

# ---------------------------------------------------------------- 7. inputs
sub = rng.random(len(x)) < 0.25                     # a quarter of the sky as targets, everyone as partners
ts = np.nonzero(sub)[0]
pc_pt = cp.pair_counts(fp, x[ts], y[ts], zph[ts], x, y, zph, t_key=ts, p_key=t)
K = 6
pc_d1 = cp.pair_counts(fp, x[ts], y[ts], np.repeat(zph[ts, None], K, 1), x, y, np.repeat(zph[:, None], K, 1),
                       t_key=ts, p_key=t, draws=True)
check('draws: identical draws give the point-estimate histograms',
      np.allclose(pc_pt['D'], pc_d1['D']) and np.allclose(pc_pt['R'], pc_d1['R']))
SD = 0.02                                           # draws scattered by 0.02 (1 + z) about the point estimate
zd_t = zph[ts, None] + rng.normal(0, SD, (len(ts), K)) * (1 + zph[ts, None])
zd_p = zph[:, None] + rng.normal(0, SD, (len(x), K)) * (1 + zph[:, None])
pc_d2 = cp.pair_counts(fp, x[ts], y[ts], zd_t, x, y, zd_p, t_key=ts, p_key=t, draws=True)
f_d2 = cp.fit_pairs(pc_d2['D'].sum(0), pc_d2['R'].sum(0))
check('draws: scattered draws widen the core to sqrt(sigma^2 + sd^2)',
      abs(f_d2['sigma'] / np.hypot(SIG, SD) - 1) < 0.1, f"{f_d2['sigma']:.4f} vs {np.hypot(SIG, SD):.4f}")
pc_2 = cp.pair_counts(fp, x, y, np.vstack([zph, zB]), x, y, np.vstack([zph, zB]), t_key=t, p_key=t, cells=cells)
fa, fb = (cp.fit_pairs(pc_2['D'][a].sum(0), pc_2['R'][a].sum(0)) for a in (0, 1))
check('phot-phot under two assignments (partners follow): the second has more outliers, per galaxy as injected',
      abs((fb['f_out'] - fa['f_out']) - d_true) < 0.04, f"delta f_out {fb['f_out'] - fa['f_out']:.3f} (true {d_true:.3f})")
# field_counts from ra, dec on a sky built around (ra0, dec0)
ra0, dec0 = 34.4, -5.2
dec_s = dec0 + y / 3600.0
ra_s = ra0 + x / 3600.0 / np.cos(np.radians(dec_s))
pc_t = cp.field_counts(ra_s, dec_s, zph, zph, sub, np.ones(len(x), bool), ids=t, fp_kw=dict(smooth=10.0))
f_t, f_p = cp.fit_pairs(pc_t['D'].sum(0), pc_t['R'].sum(0)), cp.fit_pairs(pc_pt['D'].sum(0), pc_pt['R'].sum(0))
check('field_counts from ra, dec agrees with pair_counts (pairs within 0.5%, sigma and f_out)',
      abs(pc_t['n_pairs'] / pc_pt['n_pairs'] - 1) < 0.005 and abs(f_t['sigma'] / f_p['sigma'] - 1) < 0.03
      and abs(f_t['f_out'] - f_p['f_out']) < 0.02,
      f"pairs {pc_t['n_pairs']:.0f} vs {pc_pt['n_pairs']:.0f}; f_out {f_t['f_out']:.3f} vs {f_p['f_out']:.3f}")
pc_r = cp.pair_counts(fp, x, y, zph, x, y, zph, t_key=t, p_key=t, cells=cells, mode='ring', seed=5)
recover('ring background (the alternative) recovers the errors too', pc_r, dict(partner='same'), SIG, e,
        true_phys(x, y, g, t, t))

print('RESULT: PASS' if not FAILS else f'RESULT: FAIL ({len(FAILS)}: {", ".join(FAILS)})')
sys.exit(1 if FAILS else 0)
