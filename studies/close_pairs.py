"""Close-pair photo-z test (Quadri & Williams 2010, arXiv:0910.2704): photo-z errors without spec-zs.

Galaxies that are close on the sky are often physically associated, so they share a redshift. The
redshift differences of close pairs are therefore a mix of two parts. The physical pairs (true dz ~ 0)
carry the photo-z errors of both members. The chance projections are unclustered, and their part is
predicted from the galaxies' positions and redshifts and subtracted. What remains measures the error
distribution, convolved over the two members.

Generic: positions (arcsec on a tangent plane), redshifts and weights come in as arrays. No survey
paths or galaxy data live here.

Definitions
  pairs       ordered (target, partner) pairs with rmin <= separation < rmax (default 2.5-15 arcsec, as
              QW10). A target that is also a partner is never paired with itself (t_key / p_key). When
              targets and partners are the same population, a pair is counted from both ends, as QW10
              count it.
  dz          (z_t - z_p) / (1 + (z_t + z_p) / 2)   denom='mean'    (QW10; photometric partner)
              (z_t - z_p) / (1 + z_p)                denom='partner' (spec-z partner: the usual dz)
              The fit uses |dz| on EDGES (the last bin is open-ended).
  background  the chance pairs are estimated from the targets' own pairs in a control annulus
              (default 20-40 arcsec), each weighted by the ratio of unmasked areas (inner / control)
              around its target. Depth, the local N(z) and large-scale structure cancel, and no absolute
              partner density is needed (a 1% error in one would bias the faint-end outlier fraction by
              tens of per cent, because physical pairs are only a few per cent of close pairs there).
              Physical pairs at 20-40 arcsec are subtracted too; they have the same dz shape, so the
              errors are unaffected and only n_phys drops. Alternatives (mode='ring' / 'tile' / 'global'):
              an expected count = partner density x unmasked annulus area, with random partners from the
              target's tile for the dz shape. Areas come from a Footprint (pixel mask convolved with the
              annulus).
  per galaxy  error e = (z_phot - z_true) / (1 + z_true) is modelled as a core Gaussian (sigma)
              plus a wide Gaussian (s_wide, weight f_wide) for outliers. The pair dz is e_t - e_p,
              so the pair model is the convolution of the two members' models:
                partner='same'   the same population: (1-f)^2 N(sqrt2 sigma) + 2f(1-f) N(sqrt(sigma^2+s^2))
                                 + f^2 N(sqrt2 s)  (QW10's double Gaussian, i.e. their sqrt(2))
                partner='spec'   exact redshift: (1-f) N(sigma) + f N(s), so no sqrt(2)
                partner=(sigma_p, f_wide_p, f_out_p)  a photometric partner whose errors are known
                                 (e.g. bright galaxies, from their spec-zs: fit_member);
                                 its outlier width is tied to the target's, because a width measured
                                 as (z - z_spec)/(1 + z_spec) is not a width in pair dz
                partner=[(w, s), ...]  a fully fixed partner model
              The core width comes from a binned Poisson fit, data = random + n x pair model, over
              |dz| >= xmin (xmin > 0 leaves out a narrow attractor cusp at dz = 0: quote the wing).
  metrics     photoz_metrics conventions: f_out = P(|e| > 0.15), nmad = 1.4826 x median |e|.
              f_out comes from counts, not the wide Gaussian: n_phys = sum(D - R), pair agreement
              pair_in = excess within |dz| < 0.15 / n_phys, turned into the per-galaxy fraction by
              member_out_from_pairs (sqrt for the same population, none for spec, the partner's own
              rate divided out for a known partner). nmad is that of the member model with this f_out.
  errors      bootstrap over cells (sky blocks, or single targets for a sparse sample): the data and
              random histograms are kept per cell and resampled together. Several redshift
              assignments of the same targets (e.g. two priors) share the resampling, so their
              difference gets a paired error.

What it cannot see: a bias shared by both members (a shift of every galaxy), and failures that are
correlated within a pair (two similar neighbours sent to the same wrong redshift, or eazy
"attractors"; both cancel in dz). Phot-spec pairs, and faint targets against well-measured bright
partners, do not share those failures. It measures the galaxies that live in physical pairs, which
are not a random subset of a magnitude bin.

Input: a table of galaxies from any source (catalogue photo-zs, NSS fits, fits re-weighted to another
prior): positions, a redshift point estimate per galaxy, several assignments of them (priors) or
posterior draws, and an optional per-galaxy weight. Plus every source of the field for the footprint.

Which pairs (what this test found on MINERVA):
  - faint targets against bright partners whose photo-zs the spec-zs show to be good (F444W < 24):
    pairs at different true redshifts show no excess there, and the partner's redshift does not
    come from the prior being tested. The recommended design; targets need not be contiguous.
    It ranks redshift estimates, it does not give their absolute outlier fractions: as a fraction,
    failures injected into real faint targets come back at about half their size (unbiased under a
    null). Attractors do not matter here, because the partner's redshift is not from the tested
    estimator.
  - partners chosen at the redshift to be tested (e.g. galaxies at z > 5 on which two independent
    estimators agree): the excess of close pairs is set by positions alone, so it is the same for
    every estimate of the targets; only where the companions land in dz changes. The excess within
    |dz| < cut around fixed partners, compared between estimates on the same pairs, counts how many
    of the partners' faint companions each estimate keeps at the right redshift. Read it as a count
    (paired), not as a fraction: the total excess has a large clustering variance.
  - phot-phot pairs within a magnitude bin: pairs at different true redshifts are over-represented by
    ~1% at 2.5-15 arcsec, which is comparable to the physical pairs at the faint end; and two faint
    neighbours pushed by a prior to the same wrong redshift look like agreement.
  - phot-spec pairs: spec-z targeting makes pairs at different true redshifts ~15% over-represented
    at 2.5-15 arcsec, so they do not work with the MINERVA spec-z compilation.

Library use (see test_close_pairs.py for worked synthetic cases):
    import close_pairs as cp
    pcs = [cp.field_counts(T.ra, T.dec, T.z, T.z, faint, bright, ra_all=C.ra, dec_all=C.dec, ids=T.id,
                           wt=T.w, cell_offset=k * 10**9, denom='partner') for k, (T, C) in enumerate(fields)]
    pm = cp.fit_member((z_bright - z_spec) / (1 + z_spec))           # the bright partners' own errors
    res = cp.bootstrap([cp.stack(pcs)], [dict(partner=pm['partner'])], nboot=200)
"""
import numpy as np
from scipy import ndimage, optimize, signal, special
from scipy.spatial import cKDTree

OUTLIER_CUT = 0.15
NMAD_K = 1.4826
EDGES = np.round(np.concatenate([np.arange(0, 0.2, 0.005), np.arange(0.2, 0.6, 0.02),
                                 np.arange(0.6, 2.5001, 0.1)]), 6)
SPEC = [(1.0, 0.0)]


# ---------------------------------------------------------------- geometry

def tangent_plane(ra, dec, ra0=None, dec0=None):
    """Gnomonic projection of ra, dec (deg) about (ra0, dec0) (default: the medians); returns x, y in arcsec."""
    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    ra0 = np.median(ra) if ra0 is None else ra0
    dec0 = np.median(dec) if dec0 is None else dec0
    a, d, a0, d0 = np.radians(ra), np.radians(dec), np.radians(ra0), np.radians(dec0)
    cosc = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
    x = np.cos(d) * np.sin(a - a0) / cosc
    y = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / cosc
    return np.degrees(x) * 3600.0, np.degrees(y) * 3600.0


class Footprint:
    """Pixel mask of where sources can be found.

    Built from source positions (a dense sample, e.g. every catalogue source): counts on a pix grid,
    smoothed by a Gaussian of `smooth` arcsec; a pixel is in the footprint where the smoothed density
    is above `frac` x the median density seen by the sources. Holes much smaller than `smooth` fill
    in; `smooth` should hold several sources (~10) at the sample's density. Or pass `mask` (bool image) with `origin` and `pix` directly.
    """

    def __init__(self, x=None, y=None, pix=2.0, smooth=4.0, frac=0.25, pad=30.0, mask=None, origin=None):
        self.pix = float(pix)
        if mask is not None:
            self.mask = np.asarray(mask, bool)
            self.x0, self.y0 = origin
        else:
            x, y = np.asarray(x, float), np.asarray(y, float)
            self.x0, self.y0 = x.min() - pad, y.min() - pad
            nx = int(np.ceil((x.max() + pad - self.x0) / pix))
            ny = int(np.ceil((y.max() + pad - self.y0) / pix))
            c, _, _ = np.histogram2d(x, y, bins=(nx, ny), range=((self.x0, self.x0 + nx * pix),
                                                                (self.y0, self.y0 + ny * pix)))
            sm = ndimage.gaussian_filter(c, smooth / pix)
            self.mask = np.zeros(sm.shape, bool)
            ix, iy = self._pix(x, y)
            self.mask = sm > frac * np.median(sm[ix, iy])
        self._conv = {}

    def _pix(self, x, y):
        ix = np.clip(((np.asarray(x) - self.x0) / self.pix).astype(int), 0, self.mask.shape[0] - 1)
        iy = np.clip(((np.asarray(y) - self.y0) / self.pix).astype(int), 0, self.mask.shape[1] - 1)
        return ix, iy

    @property
    def area(self):
        """unmasked area, arcsec^2"""
        return self.mask.sum() * self.pix ** 2

    def inside(self, x, y):
        ix, iy = self._pix(x, y)
        ok = ((np.asarray(x) >= self.x0) & (np.asarray(y) >= self.y0)
              & (np.asarray(x) < self.x0 + self.mask.shape[0] * self.pix)
              & (np.asarray(y) < self.y0 + self.mask.shape[1] * self.pix))
        return ok & self.mask[ix, iy]

    def _kernel(self, r1, r2, oversample=8):
        """annulus r1 <= r < r2 on the pixel grid (fraction of each pixel inside, total = exact area / pix^2)"""
        h = int(np.ceil(r2 / self.pix)) + 1
        n = 2 * h + 1
        g = ((np.arange(n * oversample) + 0.5) / oversample - (h + 0.5)) * self.pix
        gx, gy = np.meshgrid(g, g, indexing='ij')
        rr = np.hypot(gx, gy)
        k = ((rr >= r1) & (rr < r2)).astype(float).reshape(n, oversample, n, oversample).mean((1, 3))
        return k * np.pi * (r2 ** 2 - r1 ** 2) / (k.sum() * self.pix ** 2)

    def count_image(self, x, y, w=None):
        """sources (or weights) per footprint pixel"""
        nx, ny = self.mask.shape
        c, _, _ = np.histogram2d(x, y, bins=(nx, ny), weights=w,
                                 range=((self.x0, self.x0 + nx * self.pix), (self.y0, self.y0 + ny * self.pix)))
        return c

    def ring_sum(self, img, x, y, r1, r2, key=None):
        """sum of image img over the annulus r1 <= r < r2 around each point (pixel-level accuracy);
        key caches the convolution."""
        ck = None if key is None else (key, float(r1), float(r2))
        if ck is None or ck not in self._conv:
            c = signal.fftconvolve(img, self._kernel(r1, r2), mode='same')
            if ck is None:
                ix, iy = self._pix(x, y)
                return np.clip(c[ix, iy], 0, None)
            self._conv[ck] = c
        ix, iy = self._pix(x, y)
        return np.clip(self._conv[ck][ix, iy], 0, None)

    def annulus_area(self, x, y, r1, r2):
        """unmasked area (arcsec^2) of the annulus r1 <= r < r2 around each point (pixel-level accuracy)."""
        return self.ring_sum(self.mask.astype(float), x, y, r1, r2, key='mask') * self.pix ** 2

    def tile_ids(self, x, y, tile):
        nt = int(np.ceil(self.mask.shape[1] * self.pix / tile))
        tx = ((np.asarray(x) - self.x0) // tile).astype(int)
        ty = ((np.asarray(y) - self.y0) // tile).astype(int)
        return tx * nt + ty

    def tile_area(self, tile):
        """dict-like array: unmasked area of each tile id (arcsec^2)"""
        ix, iy = np.nonzero(self.mask)
        tid = self.tile_ids(self.x0 + (ix + 0.5) * self.pix, self.y0 + (iy + 0.5) * self.pix, tile)
        return np.bincount(tid) * self.pix ** 2


def find_pairs(xt, yt, xp, yp, rmin, rmax, t_key=None, p_key=None, chunk=50000):
    """ordered (target, partner) pairs with rmin <= sep < rmax; returns it, jp, sep.

    t_key / p_key (same kind of value, e.g. catalogue ids): pairs of an object with itself are left out.
    """
    tp = cKDTree(np.column_stack([xp, yp]))
    XT = np.column_stack([xt, yt])
    I, J, S = [], [], []
    for s in range(0, len(XT), chunk):
        m = cKDTree(XT[s:s + chunk]).sparse_distance_matrix(tp, rmax, output_type='ndarray')
        k = (m['v'] >= rmin) & (m['v'] < rmax)
        I.append(m['i'][k] + s)
        J.append(m['j'][k])
        S.append(m['v'][k])
    it, jp, sep = (np.concatenate(a) if a else np.zeros(0) for a in (I, J, S))
    it, jp = it.astype(np.int64), jp.astype(np.int64)
    if t_key is not None and p_key is not None:
        k = np.asarray(t_key)[it] != np.asarray(p_key)[jp]
        it, jp, sep = it[k], jp[k], sep[k]
    return it, jp, sep


def random_partners(fp, xt, yt, xp, yp, rmin, rmax, mode='ring', ring=(30.0, 120.0), tile=180.0, n_draw=20,
                    rng=None, min_frac=0.25):
    """the unclustered expectation for each target: n_r (expected partner count in the annulus) and
    n_draw random partner indices per target (the random dz shape), as arrays it, jp, w (= n_r / n_draw).

    The partner density that sets n_r:
      mode 'ring'   (default) partners per unmasked area in a ring around the target (ring = (30, 120)
                    arcsec): follows depth changes on arcminute scales and leaves out the target and its
                    own close (clustered) neighbours, which would bias the expectation high;
      mode 'tile'   partners per unmasked area in the target's tile (includes the target's own clustered
                    neighbours: biased high by about the clustering within a tile);
      mode 'global' one density for the footprint.
    Where the ring or tile is less than min_frac unmasked, the footprint-wide density is used.
    The random partners (the dz shape) come from the target's tile (all partners for 'global').
    """
    rng = np.random.default_rng(rng)
    xt, yt, xp, yp = (np.asarray(a, float) for a in (xt, yt, xp, yp))
    A = fp.annulus_area(xt, yt, rmin, rmax)
    nt = len(xt)
    dens_g = len(xp) / fp.area
    jp_g = rng.integers(0, len(xp), size=(nt, n_draw))
    if mode == 'global':
        dens = np.full(nt, dens_g)
        jp = jp_g
    elif mode in ('tile', 'ring'):
        ta = fp.tile_area(tile)
        tid_p = fp.tile_ids(xp, yp, tile)
        tid_t = fp.tile_ids(xt, yt, tile)
        n = max(ta.size, tid_p.max() + 1, tid_t.max() + 1)
        ta = np.concatenate([ta, np.zeros(n - ta.size)])
        cnt = np.bincount(tid_p, minlength=n).astype(float)
        good = (ta >= min_frac * tile ** 2) & (cnt > 0)
        order = np.argsort(tid_p, kind='stable')
        start = np.searchsorted(tid_p[order], np.arange(n))
        u = rng.random((nt, n_draw))
        jp_t = order[np.clip(start[tid_t][:, None] + (u * cnt[tid_t][:, None]).astype(int), 0, len(xp) - 1)]
        jp = np.where(good[tid_t][:, None], jp_t, jp_g)
        if mode == 'tile':
            with np.errstate(divide='ignore', invalid='ignore'):
                dens_t = np.where(good, cnt / np.where(ta > 0, ta, 1), dens_g)
            dens = dens_t[tid_t]
        else:
            r1, r2 = ring
            ar = fp.annulus_area(xt, yt, r1, r2)
            cr = fp.ring_sum(fp.count_image(xp, yp), xt, yt, r1, r2)
            okr = ar >= min_frac * np.pi * (r2 ** 2 - r1 ** 2)
            dens = np.where(okr, cr / np.where(okr, ar, 1), dens_g)
    else:
        raise ValueError(mode)
    n_r = dens * A
    it = np.repeat(np.arange(nt), n_draw)
    return dict(n_r=n_r, it=it, jp=jp.ravel(), w=np.repeat(n_r / n_draw, n_draw))


def pair_dz(zt, zp, denom='mean'):
    zt, zp = np.asarray(zt, float), np.asarray(zp, float)
    if denom == 'mean':
        return (zt - zp) / (1 + 0.5 * (zt + zp))
    if denom == 'partner':
        return (zt - zp) / (1 + zp)
    raise ValueError(denom)


def _hist_cells(adz, cell, w, edges, ncell):
    nb = len(edges) - 1
    b = np.clip(np.searchsorted(edges, adz, side='right') - 1, 0, nb - 1)
    ok = np.isfinite(adz) & np.isfinite(w)
    return np.bincount(cell[ok] * nb + b[ok], weights=w[ok], minlength=ncell * nb).reshape(ncell, nb)


def _as_z(z, n, draws):
    """redshifts as (n_assign, n, K): points (n,) or (n_assign, n); draws (n, K) or (n_assign, n, K)"""
    z = np.asarray(z, float)
    if draws:
        return z[None] if z.ndim == 2 else z
    return (z[None] if z.ndim == 1 else z)[..., None]


def background_pairs(fp, xt, yt, xp, yp, rmin, rmax, t_key=None, p_key=None, mode='control', control=(20.0, 40.0),
                     ring=(30.0, 120.0), tile=180.0, n_draw=20, seed=0):
    """the chance-pair expectation as weighted (target, partner) pairs: it, jp, w.

    mode 'control' (default): the targets' own pairs in a control annulus (20-40 arcsec), each weighted by
      (unmasked area of the inner annulus) / (unmasked area of the control annulus) around its target.
      Depth, the local N(z) and large-scale structure cancel, and nothing depends on an absolute partner
      density. Physical pairs in the control annulus are subtracted too; they have the same dz shape, so
      the error estimates are unaffected and only n_phys is lowered.
    mode 'ring' / 'tile' / 'global': an expected count from a partner density (random_partners), with
      random partners from the target's tile for the dz shape.
    """
    if mode == 'control':
        ic, jc, _ = find_pairs(xt, yt, xp, yp, control[0], control[1], t_key, p_key)
        a_in = fp.annulus_area(xt, yt, rmin, rmax)
        a_c = fp.annulus_area(xt, yt, *control)
        sc = np.where(a_c > 0, a_in / np.where(a_c > 0, a_c, 1), 0.0)
        return ic, jc, sc[ic]
    rnd = random_partners(fp, xt, yt, xp, yp, rmin, rmax, mode=mode, ring=ring, tile=tile, n_draw=n_draw, rng=seed)
    if t_key is not None and p_key is not None:   # a random draw of the target itself: redraw (rare)
        same = np.asarray(t_key)[rnd['it']] == np.asarray(p_key)[rnd['jp']]
        if same.any():
            rnd['jp'][same] = np.random.default_rng(seed + 1).integers(0, len(xp), same.sum())
    return rnd['it'], rnd['jp'], rnd['w']


def pair_counts(fp, xt, yt, zt, xp, yp, zp, rmin=2.5, rmax=15.0, t_key=None, p_key=None, wt=None,
                cells=None, edges=EDGES, denom='mean', draws=False, mode='control', control=(20.0, 40.0),
                ring=(30.0, 120.0), tile=180.0, n_draw=20, seed=0):
    """data and background |dz| histograms per bootstrap cell.

    Redshifts, targets zt and partners zp:
      points: (n,) or (n_assign, n) for several assignments of the same galaxies (e.g. priors); zp may
              stay (n,) when only the targets change (trusted partners), or follow zt as (n_assign, n)
              (phot-phot pairs under each prior);
      draws:  draws=True and (n, K) or (n_assign, n, K): each pair adds K values of dz (draw k of the
              target against draw k of the partner), weight 1/K each.
    A pair drops out where either z is not finite. wt: per-target weight (e.g. a catalogue weight of
    a stratified sample). cells: integer cell per target for the bootstrap (default: each target).
    Background: background_pairs (default the 20-40 arcsec control annulus).
    Returns dict D, R with shape (n_assign, n_cell, n_bin) (n_assign axis dropped for a single
    assignment), edges, n_pairs, n_random (background pairs), it, jp (the data pairs).
    """
    nt, npp = len(xt), len(xp)
    Z, ZP = _as_z(zt, nt, draws), _as_z(zp, npp, draws)
    na = Z.shape[0]
    if ZP.shape[0] not in (1, na):
        raise ValueError('zp must have one assignment or as many as zt')
    wt = np.ones(nt) if wt is None else np.asarray(wt, float)
    cells = np.arange(nt) if cells is None else np.asarray(cells)
    _, cells = np.unique(cells, return_inverse=True)
    ncell = cells.max() + 1 if nt else 0
    it, jp, _ = find_pairs(xt, yt, xp, yp, rmin, rmax, t_key, p_key)
    ib, jb, wb = background_pairs(fp, xt, yt, xp, yp, rmin, rmax, t_key, p_key, mode=mode, control=control,
                                  ring=ring, tile=tile, n_draw=n_draw, seed=seed)

    def hist(i, j, w, z, zq):
        K = z.shape[1]
        H = np.zeros((ncell, len(edges) - 1))
        for k in range(K):
            dz = pair_dz(z[i, k], zq[j, min(k, zq.shape[1] - 1)], denom)
            ok = np.isfinite(dz)
            H += _hist_cells(np.abs(dz[ok]), cells[i[ok]], w[ok], edges, ncell) / K
        return H

    D, R = [], []
    for a in range(na):
        z, zq = Z[a], ZP[min(a, ZP.shape[0] - 1)]
        D.append(hist(it, jp, wt[it], z, zq))
        R.append(hist(ib, jb, wb * wt[ib], z, zq))
    out = dict(D=np.array(D), R=np.array(R), edges=np.asarray(edges), it=it, jp=jp,
               n_pairs=np.array([d.sum() for d in D]), n_random=np.array([r.sum() for r in R]))
    if na == 1:
        out['D'], out['R'] = out['D'][0], out['R'][0]
        out['n_pairs'], out['n_random'] = out['n_pairs'][0], out['n_random'][0]
    return out


def blocks(x, y, size=120.0, offset=0):
    """bootstrap cells: square sky blocks of `size` arcsec (offset keeps several fields' cells apart)"""
    return offset + (np.asarray(x) // size).astype(np.int64) * 100000 + (np.asarray(y) // size).astype(np.int64)


def field_counts(ra, dec, zt, zp, targets, partners, ra_all=None, dec_all=None, ids=None, wt=None, block=120.0,
                 cell_offset=0, footprint=None, fp_kw=None, **kw):
    """pair_counts for one field from a single table of galaxies (any source: a catalogue, NSS fits, fits
    re-weighted to another prior).

    ra, dec (deg): every galaxy of the table; zt / zp: redshifts over the table for targets / partners in
    the pair_counts shapes (points, assignments or draws), indexed by table row on the galaxy axis;
    targets, partners: boolean masks or row indices; ids: unique per row (default the row number), so a
    galaxy is never its own partner; wt: per-row target weight; ra_all, dec_all: every source of the
    field, for the footprint (default the table; a sparse table needs the full catalogue here);
    footprint: a Footprint built on the same tangent plane (overrides ra_all); fp_kw: Footprint keywords
    (smooth should hold ~10 sources at the density of ra_all). Returns the pair_counts
    dict with 'cells' (block ids of the targets) and the tangent-plane centre 'radec0'.
    """
    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    ra_f = ra if ra_all is None else np.asarray(ra_all, float)
    dec_f = dec if dec_all is None else np.asarray(dec_all, float)
    ra0, dec0 = np.median(ra_f), np.median(dec_f)
    x, y = tangent_plane(ra, dec, ra0, dec0)
    fp = footprint if footprint is not None else Footprint(*tangent_plane(ra_f, dec_f, ra0, dec0), **(fp_kw or {}))
    n = len(ra)
    t = np.nonzero(targets)[0] if np.asarray(targets).dtype == bool else np.asarray(targets)
    p = np.nonzero(partners)[0] if np.asarray(partners).dtype == bool else np.asarray(partners)
    ids = np.arange(n) if ids is None else np.asarray(ids)
    take = lambda z, r: np.asarray(z, float)[..., r] if not kw.get('draws') else np.take(np.asarray(z, float), r,  # noqa: E731
                                                                                         axis=-2)
    cells = blocks(x[t], y[t], block, cell_offset)
    pc = pair_counts(fp, x[t], y[t], take(zt, t), x[p], y[p], take(zp, p), t_key=ids[t], p_key=ids[p],
                     wt=None if wt is None else np.asarray(wt, float)[t], cells=cells, **kw)
    pc['cells'], pc['radec0'] = np.unique(cells), (ra0, dec0)
    return pc


def stack(pcs):
    """combine pair_counts of several fields (distinct cells) into one D, R for fit_pairs / bootstrap"""
    pcs = [p for p in pcs if p is not None]
    ax = pcs[0]['D'].ndim - 2
    return dict(D=np.concatenate([p['D'] for p in pcs], axis=ax), R=np.concatenate([p['R'] for p in pcs], axis=ax),
                edges=pcs[0]['edges'], n_pairs=sum(p['n_pairs'] for p in pcs),
                n_random=sum(p['n_random'] for p in pcs))


# ---------------------------------------------------------------- models

def member_model(sigma, f_wide, s_wide):
    """per-galaxy error model [(weight, sigma), ...]"""
    return [(1.0 - f_wide, sigma), (f_wide, s_wide)]


def convolve(a, b):
    """model of e_a - e_b for independent members a, b (each a list of (weight, sigma))"""
    return [(wa * wb, float(np.hypot(sa, sb))) for wa, sa in a for wb, sb in b]


def folded_bin_probs(comps, edges):
    """P(|x| in each bin) for a symmetric Gaussian mixture; the last bin is open-ended."""
    hi = np.asarray(edges[1:], float).copy()
    hi[-1] = np.inf
    lo = np.asarray(edges[:-1], float)
    p = np.zeros(len(lo))
    for w, s in comps:
        if s <= 0:
            p[0] += w
        else:
            p += w * (special.erf(hi / (s * np.sqrt(2))) - special.erf(lo / (s * np.sqrt(2))))
    return p


def model_metrics(comps, cut=OUTLIER_CUT):
    """f_out = P(|e| > cut), nmad = 1.4826 x median |e| of a symmetric mixture"""
    W = sum(w for w, _ in comps)

    def cdf_abs(m):
        return sum(w * (special.erf(m / (s * np.sqrt(2))) if s > 0 else 1.0) for w, s in comps) / W

    f_out = 1.0 - cdf_abs(cut)
    med = optimize.brentq(lambda m: cdf_abs(m) - 0.5, 1e-8, 50.0)
    return dict(f_out=float(f_out), nmad=float(NMAD_K * med))


def _pair_model(theta, partner):
    sigma, f, s = theta
    m = member_model(sigma, f, s)
    if isinstance(partner, str):
        if partner == 'same':
            return convolve(m, m)
        if partner == 'spec':
            return convolve(m, SPEC)
        raise ValueError(partner)
    if isinstance(partner, tuple):                  # (sigma_p, f_p, ...): outlier width tied to the target's
        return convolve(m, member_model(partner[0], partner[1], s))
    return convolve(m, partner)


def _p_in(s, cut=OUTLIER_CUT):
    """P(|N(0, s)| <= cut)"""
    return 1.0 if s <= 0 else float(special.erf(cut / (s * np.sqrt(2))))


def member_out_from_pairs(pair_in, sigma, partner='same', cut=OUTLIER_CUT):
    """per-galaxy outlier fraction P(|e| > cut) from the pair-level agreement pair_in = P(|dz| <= cut).

    A pair agrees when both members are in their cores and the two cores' sum stays within the cut:
      spec     pair_in = g                           (g = 1 - f_out of the target)
      same     pair_in = g^2 x lam,  lam = p(sqrt2 sigma) / p(sigma)^2
      (sigma_p, f_wide_p, f_out_p)
               pair_in = g (1 - f_out_p) x lam,  lam = p(hypot(sigma, sigma_p)) / (p(sigma) p(sigma_p))
    with p(s) = P(|N(0, s)| <= cut): lam corrects for two in-core errors adding up beyond the cut.
    Two outliers that land close to each other are not counted (rare, except correlated failures).
    """
    if not np.isfinite(pair_in):
        return np.nan
    if isinstance(partner, str) and partner == 'spec':
        g = pair_in
    elif isinstance(partner, str) and partner == 'same':
        lam = _p_in(np.sqrt(2) * sigma) / _p_in(sigma) ** 2
        g = np.sqrt(max(pair_in, 0) / lam)
    else:
        if isinstance(partner, tuple):
            sp, fop = partner[0], partner[2]
        else:
            sp, fop = partner[0][1], model_metrics(partner)['f_out']
        lam = _p_in(np.hypot(sigma, sp)) / (_p_in(sigma) * _p_in(sp))
        g = pair_in / (lam * (1 - fop))
    return float(np.clip(1 - g, 0, 1))


def _f_wide_for(f_out, sigma, s):
    """f_wide of member_model(sigma, f_wide, s) whose P(|e| > cut) is f_out"""
    lo = model_metrics(member_model(sigma, 0.0, s))['f_out']
    hi = model_metrics(member_model(sigma, 1.0, s))['f_out']
    if f_out <= lo:
        return 0.0
    if f_out >= hi:
        return 1.0
    return optimize.brentq(lambda f: model_metrics(member_model(sigma, f, s))['f_out'] - f_out, 0.0, 1.0)


def fit_pairs(D, R, edges=EDGES, partner='same', xmin=0.0, cut=OUTLIER_CUT, sigma_bounds=(0.003, 0.25),
              s_bounds=(0.25, 3.0), f_bounds=(0.0, 0.95), starts=None):
    """the per-galaxy error distribution from |dz| histograms D (data), R (random), 1-D, summed over cells.

    Two steps:
    1. model fit (for the core width): data = random + n x pair model, binned Poisson likelihood, bins
       with lower edge < xmin left out (an attractor cusp). Gives sigma (the core) and s_wide.
    2. counts (for the outliers): n_phys = sum(D - R) and the pair-level agreement
       pair_in = sum over |dz| < cut of (D - R) / n_phys, both model-free; member_out_from_pairs turns
       pair_in into the per-galaxy f_out = P(|e| > cut). A single wide Gaussian does not follow the
       real outlier shape under many random pairs, and its fitted weight comes out biased low, so
       the outlier fraction is taken from the counts.
    nmad: of the member model (sigma, f_wide, s_wide) with f_wide set so that its P(|e| > cut) = f_out.
    Also returned: the step-1 values f_wide_fit, f_out_fit, n_phys_fit, nmad_fit (for comparison).
    """
    D, R, edges = np.asarray(D, float), np.asarray(R, float), np.asarray(edges, float)
    lo = edges[:-1]
    use = lo >= xmin - 1e-12
    Du, Ru = D[use], R[use]
    n_ex = D.sum() - R.sum()
    scale = max(n_ex, 0.05 * D.sum(), 1.0)

    def nll(p):
        n, sg, f, s = p
        P = folded_bin_probs(_pair_model((sg, f, s), partner), edges)[use]
        m = np.clip(Ru + n * scale * P, 1e-12, None)
        return float(np.sum(m - Du * np.log(m)))

    bounds = [(0.0, 3.0 * D.sum() / scale + 1), sigma_bounds, f_bounds, s_bounds]
    if starts is None:
        starts = [(1.0, sg, f, s) for sg in (0.01, 0.03, 0.08) for f in (0.05, 0.3) for s in (0.5, 1.2)]
    best = None
    for x0 in starts:
        x0 = [np.clip(v, lo_, hi_) for v, (lo_, hi_) in zip(x0, bounds)]
        r = optimize.minimize(nll, x0, method='L-BFGS-B', bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    n, sg, f, s = best.x
    met_fit = model_metrics(member_model(sg, f, s), cut)
    E = D - R
    k_in = lo < cut - 1e-12
    pair_in = E[k_in].sum() / n_ex if n_ex > 0 else np.nan
    f_out = member_out_from_pairs(pair_in, sg, partner, cut)
    if np.isfinite(f_out):
        fw = _f_wide_for(f_out, sg, s)
        nm = model_metrics(member_model(sg, fw, s), cut)['nmad']
    else:
        fw, nm = np.nan, np.nan
    return dict(sigma=float(sg), s_wide=float(s), f_wide=float(fw), n_phys=float(n_ex), pair_in=float(pair_in),
                f_out=float(f_out), nmad=float(nm),
                f_wide_fit=float(f), f_out_fit=met_fit['f_out'], nmad_fit=met_fit['nmad'],
                n_phys_fit=float(n * scale), n_pairs=float(D.sum()), n_random=float(R.sum()),
                nll=float(best.fun), converged=bool(best.success),
                partner=partner if isinstance(partner, (str, tuple)) else 'model', xmin=float(xmin),
                theta=(float(n), float(sg), float(f), float(s)))


def fit_member(dz, edges=EDGES, w=None, **kw):
    """the member model of directly measured errors dz (e.g. photo-z vs spec-z of bright partners).

    Returns the fit dict plus 'partner' = (sigma, f_wide, f_out) to pass to fit_pairs as a known
    partner (its outlier width is then tied to the target's), and 'model' ([(w, s), ...]). f_out is
    the measured fraction with |dz| > OUTLIER_CUT.
    """
    dz = np.asarray(dz, float)
    ok = np.isfinite(dz)
    h, _ = np.histogram(np.clip(np.abs(dz[ok]), 0, edges[-1] - 1e-9), edges,
                        weights=None if w is None else np.asarray(w, float)[ok])
    f = fit_pairs(h.astype(float), np.zeros(len(h)), edges, partner='spec', **kw)
    f['model'] = member_model(f['sigma'], f['f_wide'], f['s_wide'])
    f['partner'] = (f['sigma'], f['f_wide'], f['f_out'])
    return f


# ---------------------------------------------------------------- errors

KEYS = ('sigma', 'f_wide', 's_wide', 'n_phys', 'nmad', 'f_out', 'pair_in', 'f_out_fit', 'nmad_fit')


def bootstrap(counts, fit_kws, nboot=200, seed=1, assign=None):
    """bootstrap over cells, shared by every entry.

    counts: list of pair_counts outputs (or dicts with D, R of shape (n_cell, n_bin) or
    (n_assign, n_cell, n_bin)) that share the same cells (same targets); fit_kws: one dict of
    fit_pairs keywords per entry. assign: for entries with an n_assign axis, which assignments to fit
    (default all). Returns a list (per entry, per assignment) of dicts: 'fit' (the full-sample fit),
    'boot' (dict key -> array of nboot values) and 'err' (their standard deviations).
    """
    rng = np.random.default_rng(seed)
    jobs = []
    for c, kw in zip(counts, fit_kws):
        D, R = np.asarray(c['D']), np.asarray(c['R'])
        if D.ndim == 2:
            D, R = D[None], R[None]
        for a in (range(D.shape[0]) if assign is None else assign):
            jobs.append((D[a], R[a], kw, c.get('edges', EDGES)))
    ncell = jobs[0][0].shape[0]
    assert all(j[0].shape[0] == ncell for j in jobs), 'entries must share cells'
    out = [dict(fit=fit_pairs(D.sum(0), R.sum(0), edges, **kw), boot={k: [] for k in KEYS})
           for D, R, kw, edges in jobs]
    for _ in range(nboot):
        m = np.bincount(rng.integers(0, ncell, ncell), minlength=ncell).astype(float)
        for o, (D, R, kw, edges) in zip(out, jobs):
            # each resample starts from the full-sample fit (its n rescaled to the resample's excess) and from
            # the default grid: the core + wide likelihood has separate minima (a narrow core, or a core
            # swallowed by the wide part), and a resample started only near one of them can stick there
            n0, sg0, f0, s0 = o['fit']['theta']
            starts = [(1.0, sg0, f0, s0)] + [(1.0, sg, f, s) for sg in (0.01, 0.03, 0.08) for f in (0.05, 0.3)
                                             for s in (0.5, 1.2)]
            f = fit_pairs(m @ D, m @ R, edges, **{'starts': starts, **kw})
            for k in KEYS:
                o['boot'][k].append(f[k])
    for o in out:
        o['boot'] = {k: np.array(v) for k, v in o['boot'].items()}
        o['err'] = {k: float(np.nanstd(v)) for k, v in o['boot'].items()}
    return out


def nmad(dz):
    dz = np.asarray(dz, float)
    dz = dz[np.isfinite(dz)]
    return float(NMAD_K * np.median(np.abs(dz - np.median(dz))))


def outlier_frac(dz, cut=OUTLIER_CUT):
    dz = np.asarray(dz, float)
    return float(np.mean(~np.isfinite(dz) | (np.abs(dz) > cut)))
