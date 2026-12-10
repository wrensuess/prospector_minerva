"""The parts of a prior file (fit_config.py, priors/*.toml) that efsps-photfit does not have, in
NumPy, and the step that puts them on a built efsps FitModel.

efsps-photfit is used unmodified. build_model.build(phot, priors=...) builds the FitModel from the
prior file's efsps table (efsps's own uniform / log-uniform / truncated-normal / fixed rows and
its joint redshift-mass-SFH rows), then calls apply_nss_priors(model, cfg) for everything below.
The JAX prior transform (jax_prior_transform.py) reads the same objects, so the NumPy versions
here are also the reference the JAX code is tested against.

Sections:
  mass functions       the stellar mass functions a prior file can name, their flat_below
                       breaks, and dV/dz
  mass-prior tables    p(log M | z) as a table of curves on the mass grid, so a draw needs no
                       mass-function evaluation (TabulatedMassPrior and its two variants)
  redshift priors      z uniform, and z proportional to the number of galaxies (galaxy_counts)
  1-D kinds            log_flat_gauss_tail and log_truncnormal, on log10 of the parameter
  A_V cap              a soft ceiling on dust2 at low stellar mass
  applying             apply_nss_priors: puts all of this on a FitModel

Every number of a fit's prior lives in its prior file; this module holds no presets.
"""
import os
import sys

import numpy as np
from scipy.special import erf, ndtr, ndtri

sys.path.insert(0, os.environ.get("EFSPS_PARENT", "/Users/wren/Projects/MINERVA/efsps-photfit"))
from efsps_photfit import priors as P                                          # noqa: E402


# =================================================================== mass functions
# A prior file's logmass = { prior = "mass_function", mass_function = ..., flat_below = ... }.
#
#   leja20              Leja+20 double Schechter (efsps priors.mass_function, const_phi True),
#                       its z held at 0.2 below z 0.2 and at 3 above z 3
#   leja20_tacchella18  Leja+20 to z 3, blended into Tacchella+18 over z 3-4, Tacchella+18 at
#                       z 4-12, held at 12 above (const_phi False), as efsps has it
#   cosmos2020          COSMOS2020 (Weaver+23, Table C.1, total sample, likelihood medians):
#                       log10 phi = log10[ln10 exp(-10^x) 10^x (Phi1 10^(alpha1 x) +
#                       Phi2 10^(alpha2 x)) 1e-3], x = log M - log M*, per redshift bin;
#                       log10 phi is linear in z between bin centres, held at the first
#                       centre (z 0.35) below and the last (z 7) above
#
# flat_below = B: phi_used(M, z) = phi(max(log M, B(z)), z), i.e. the mass function above B and
# flat in log M below it. B is a log10 mass, or
#   "knee"          the characteristic mass log M*(z)
#   "completeness"  the mass-completeness limit of the data the mass function was fitted to:
#                   Leja+20 Table 1 (the deeper of COSMOS-2015 and 3D-HST; linear between
#                   nodes, held outside); COSMOS2020 Weaver+23 eq. 3,
#                   M_lim = log10(-3.23e7 (1+z) + 7.83e7 (1+z)^2), z clipped to [0.2, 7.5]
# leja20_tacchella18 has no breaks (fit_config refuses flat_below with it).

LN10 = np.log(10.0)
MASS_FUNCTIONS = ("leja20", "leja20_tacchella18", "cosmos2020")
FLAT_BELOW_WORDS = ("knee", "completeness")
#: the named breaks each mass function defines
BREAKS = {"leja20": FLAT_BELOW_WORDS, "cosmos2020": FLAT_BELOW_WORDS, "leja20_tacchella18": ()}

#: Leja+20 Table 1: redshift nodes and mass-completeness limits (log M)
LEJA20_COMPLETENESS = (np.array([0.175, 0.65, 1.0, 1.5, 2.1, 3.0]),
                       np.array([8.58, 8.72, 9.07, 9.63, 9.79, 10.15]))

#: COSMOS2020, Weaver+23 Table C.1: z_lo, z_hi, log M*, alpha1, Phi1, alpha2, Phi2 (Phi in
#: 1e-3 Mpc^-3 dex^-1); a single Schechter has Phi2 = 0
C20 = np.array([
    [0.2, 0.5, 10.89, -1.42, 0.73, -0.46, 1.09],
    [0.5, 0.8, 10.96, -1.39, 0.66, -0.61, 0.83],
    [0.8, 1.1, 11.02, -1.32, 0.84, -0.63, 0.66],
    [1.1, 1.5, 11.00, -1.33, 0.72, -0.51, 0.34],
    [1.5, 2.0, 10.86, -1.48, 0.29, -0.43, 0.64],
    [2.0, 2.5, 10.78, -1.46, 0.27, 0.07, 0.27],
    [2.5, 3.0, 10.97, -1.46, 0.24, 0.0, 0.0],
    [3.0, 3.5, 10.83, -1.46, 0.21, 0.0, 0.0],
    [3.5, 4.5, 10.46, -1.46, 0.20, 0.0, 0.0],
    [4.5, 5.5, 10.30, -1.46, 0.14, 0.0, 0.0],
    [5.5, 6.5, 10.14, -1.46, 0.06, 0.0, 0.0],
    [6.5, 7.5, 10.18, -1.46, 0.03, 0.0, 0.0]])
C20_ZC = np.round(0.5 * (C20[:, 0] + C20[:, 1]), 10)            # bin centres, 0.35 ... 7.0
C20_ZLIM = (0.2, 7.5)                                           # z range of eq. 3


def _zweights(zn, z):
    """Index j and weight t of linear interpolation between nodes zn, held outside."""
    zc = np.clip(z, zn[0], zn[-1])
    j = np.clip(np.searchsorted(zn, zc, side="right") - 1, 0, len(zn) - 2)
    return j, (zc - zn[j]) / (zn[j + 1] - zn[j])


def _c20_bin_log10phi(i, m):
    """log10 phi [Mpc^-3 dex^-1] of COSMOS2020 bin i (int array, broadcast with m) at log M m."""
    ms, a1, p1, a2, p2 = (C20[i, k] for k in range(2, 7))
    x = m - ms
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        return np.log10(LN10 * np.exp(-10 ** x) * 10 ** x * 1e-3
                        * (p1 * 10 ** (a1 * x) + p2 * 10 ** (a2 * x)))


def cosmos2020_log10phi(z, m):
    """log10 phi of COSMOS2020 on broadcast (z, m)."""
    z, m = np.broadcast_arrays(np.asarray(z, float), np.asarray(m, float))
    j, t = _zweights(C20_ZC, z)
    return (1.0 - t) * _c20_bin_log10phi(j, m) + t * _c20_bin_log10phi(j + 1, m)


def cosmos2020_knee(z):
    return np.interp(z, C20_ZC, C20[:, 2])


def cosmos2020_completeness(z):
    zz = 1.0 + np.clip(np.asarray(z, float), *C20_ZLIM)
    return np.log10(-3.23e7 * zz + 7.83e7 * zz ** 2)


def leja20_knee(z):
    return P.parameter_at_z0(P.PARS["logmstar"], np.clip(np.asarray(z, float), 0.2, 3.0))


def leja20_completeness(z):
    return np.interp(z, *LEJA20_COMPLETENESS)


def break_mass(mass_function, flat_below, z):
    """log10 M below which the prior is flat, at z (array), or None for no flat_below."""
    if flat_below is None:
        return None
    z = np.asarray(z, float)
    if isinstance(flat_below, str):
        if flat_below not in BREAKS[mass_function]:
            raise ValueError(f"mass function {mass_function!r} defines no {flat_below!r}")
        f = {("leja20", "knee"): leja20_knee, ("leja20", "completeness"): leja20_completeness,
             ("cosmos2020", "knee"): cosmos2020_knee,
             ("cosmos2020", "completeness"): cosmos2020_completeness}[(mass_function, flat_below)]
        return f(z)
    return np.full(z.shape, float(flat_below))


def phi(mass_function, z, m, flat_below=None):
    """phi_used(log M, z) per Mpc^3 per dex (the mass function's own amplitude) on broadcast
    (z, m); with flat_below, phi(max(log M, B(z)), z)."""
    z, m = np.broadcast_arrays(np.asarray(z, float), np.asarray(m, float))
    b = break_mass(mass_function, flat_below, z)
    me = m if b is None else np.maximum(m, b)
    if mass_function in ("leja20", "leja20_tacchella18"):
        return P.mass_function(z, me, mass_function == "leja20", (-np.inf, np.inf))
    if mass_function == "cosmos2020":
        return 10.0 ** cosmos2020_log10phi(z, me)
    raise ValueError(f"unknown mass function {mass_function!r}")


def z_range(mass_function, flat_below):
    """(z_lo, z_hi, kinks): phi_used(., z) changes with z only on [z_lo, z_hi] (held outside),
    and is smooth in z between the kinks."""
    if mass_function == "leja20":
        lo, hi, kinks = 0.2, 3.0, [0.2, 1.6, 3.0]
        if flat_below == "completeness":
            zt = LEJA20_COMPLETENESS[0]
            lo, hi, kinks = min(lo, zt[0]), max(hi, zt[-1]), kinks + list(zt)
        return lo, hi, np.unique(np.round(kinks, 10))
    if mass_function == "cosmos2020":
        lo, hi = float(C20_ZC[0]), float(C20_ZC[-1])
        kinks = list(C20_ZC)
        if flat_below == "completeness":
            lo, hi, kinks = min(lo, C20_ZLIM[0]), max(hi, C20_ZLIM[1]), kinks + list(C20_ZLIM)
        return lo, hi, np.unique(np.round(kinks, 10))
    raise ValueError(f"no z range for mass function {mass_function!r}")


def dvdz(z):
    """Comoving volume per unit z per steradian [Mpc^3], WMAP9."""
    from astropy.cosmology import WMAP9
    z = np.asarray(z, float)
    return WMAP9.differential_comoving_volume(np.maximum(z, 1e-6)).value


# =================================================================== mass-prior tables
# The mass prior p(log M | z) of efsps (priors.mass_function) depends on z in a simple way:
#   z <= 0.2        Leja+20 with z clamped to 0.2: one fixed curve
#   0.2 < z <= 3    Leja+20, parameters quadratic in z: varies smoothly
#   3 < z < 4       cos^2 blend of two fixed curves, Leja+20(z=3) and Tacchella+18(z=4)
#   4 <= z < 12     cos^2 blend of two fixed curves, Tacchella+18 at floor(z) and floor(z)+1
#   z >= 12         Tacchella+18(z=12): one fixed curve
# (const_phi True: Leja+20 at every z, clamped to [0.2, 3].)
# So at every z the prior is w_a x row_a + w_b x row_b of a table of curves on the mass grid.
# Above z 3 (and below 0.2) the rows are the fixed curves and the weights are efsps's own cos^2
# weights, the same prior to rounding. For 0.2 < z <= 3 the rows are the normalised prior at z
# nodes dz_low apart, interpolated linearly in z: the one approximation (at dz_low 0.01 the KS
# distance to the exact prior is <= 2e-7 and masses at the same u move by <= 4.4e-6 dex).
# Each row's CDF is computed once (trapezoid, as efsps does), so a draw combines two stored CDF
# rows, finds the cell and solves efsps's per-cell quadratic (inverse_cdf_piecewise_linear).

Z_LOW_CLAMP, Z_LEJA_MAX = 0.2, 3.0          # efsps's low_z_mass_func clamps z to [0.2, 3]


class TabulatedMassPrior:
    """efsps's MassPrior as a table (see above); a drop-in for it in FitModel.prior_transform.

        mp = TabulatedMassPrior.from_mass_prior(model.mprior)   # or use_tabulated_mass_prior(model)
        mp.ppf(u, z)        # jax_prior_transform.JaxPriorTransform uses the same tables
        mp.log_pdf(m, z)    # ln of the density ppf inverts
    """

    def __init__(self, lo, hi, const_phi=False, n_grid=551, dz_low=0.01):
        self.lo, self.hi, self.const_phi = float(lo), float(hi), bool(const_phi)
        self.grid = np.linspace(self.lo, self.hi, int(n_grid))
        self.h = np.diff(self.grid)
        self.dz_low = float(dz_low)
        n_nodes = int(round((Z_LEJA_MAX - Z_LOW_CLAMP) / self.dz_low)) + 1
        self.z_nodes = np.linspace(Z_LOW_CLAMP, Z_LEJA_MAX, n_nodes)
        bounds = (self.lo, self.hi)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            # rows 0 .. n_nodes-1: the exact prior at each node, normalised
            low = P.mass_function(self.z_nodes[:, None], self.grid[None, :], self.const_phi, bounds)
            low = low / self._cum(low)[:, -1:]
            rows = [low]
            if not self.const_phi:
                m = 10 ** self.grid
                inside = (self.grid >= self.lo) & (self.grid <= self.hi)
                # row n_nodes: Leja+20 at z = 3 (the low end of the 3-4 blend), unnormalised as
                # priors.mass_function uses it; rows n_nodes+1 ..: Tacchella+18 at z = 4 .. 12
                l3 = P.low_z_mass_func(3.0, self.grid)
                t18 = np.stack([P._t18_at_integer(k, m) for k in range(4, 13)])
                rows += [np.where(inside, l3, 0.0)[None, :], np.where(inside, t18, 0.0)]
        self.pdf_table = np.concatenate(rows)                       # (n_rows, n_grid)
        self.cum_table = self._cum(self.pdf_table)                  # (n_rows, n_grid)
        self.n_nodes = n_nodes
        self.row_l3 = n_nodes
        self.row_t18_4 = n_nodes + 1                                # T18 at k: row_t18_4 + k - 4

    @classmethod
    def from_mass_prior(cls, mp, dz_low=0.01):
        return cls(mp.lo, mp.hi, mp.const_phi, mp.grid.size, dz_low)

    def _cum(self, pdf):
        area = 0.5 * (pdf[..., 1:] + pdf[..., :-1]) * self.h
        return np.concatenate([np.zeros(pdf.shape[:-1] + (1,)), np.cumsum(area, axis=-1)], axis=-1)

    def rows_and_weights(self, z):
        """(N,) z -> row_a, row_b (int), w_a, w_b: the prior at z is w_a*row_a + w_b*row_b."""
        z = np.atleast_1d(np.asarray(z, dtype=float))
        # 0.2 < z <= 3 (and the clamped ends): linear between nodes
        zc = np.clip(z, Z_LOW_CLAMP, Z_LEJA_MAX)
        j = np.clip(np.searchsorted(self.z_nodes, zc, side="right") - 1, 0, self.n_nodes - 2)
        t = (zc - self.z_nodes[j]) / (self.z_nodes[j + 1] - self.z_nodes[j])
        ra, rb, wa, wb = j, j + 1, 1.0 - t, t
        if self.const_phi:
            return ra, rb, wa, wb
        # 3 < z < 4: Leja(3) x w0 + T18(4) x w1, the weights of priors.mass_function
        b0, b1 = P.cos_weight(z, 3.0, 4.0)
        # z >= 4: T18(k) x v0 + T18(k+1) x v1; T18(4) at z <= 4, T18(12) at z >= 12
        k = np.clip(np.floor(z).astype(int), 4, 11)
        v0, v1 = P.cos_weight(z, k, k + 1)
        hk = self.row_t18_4 + k - 4
        hk = np.where(z >= 12.0, self.row_t18_4 + 8, hk)
        v0 = np.where(z >= 12.0, 1.0, v0)
        v1 = np.where(z >= 12.0, 0.0, v1)
        blend = (z > 3.0) & (z < 4.0)
        high = z >= 4.0
        ra = np.where(blend, self.row_l3, np.where(high, hk, ra))
        rb = np.where(blend, self.row_t18_4, np.where(high, hk + 1, rb))
        wa = np.where(blend, b0, np.where(high, v0, wa))
        wb = np.where(blend, b1, np.where(high, v1, wb))
        rb = np.minimum(rb, self.pdf_table.shape[0] - 1)            # z >= 12: weight 0 anyway
        return ra, rb, wa, wb

    def pdf_rows(self, z):
        """(N,) z -> (N, n_grid) the (unnormalised) prior density on the mass grid."""
        ra, rb, wa, wb = self.rows_and_weights(z)
        return wa[:, None] * self.pdf_table[ra] + wb[:, None] * self.pdf_table[rb]

    def log_pdf(self, logm, z):
        """ln p(logM | z) of the table, broadcast: the piecewise-linear density that ppf inverts
        (and the JAX transform and the mass-integrated likelihood evaluate), -inf outside
        [lo, hi]."""
        logm, z = np.broadcast_arrays(np.asarray(logm, float), np.asarray(z, float))
        shp = logm.shape
        logm, z = logm.ravel(), z.ravel()
        ra, rb, wa, wb = self.rows_and_weights(z)
        i = np.clip(np.searchsorted(self.grid, logm, side="right") - 1, 0, self.grid.size - 2)
        f = (logm - self.grid[i]) / self.h[i]
        T = self.pdf_table
        val = (wa * ((1.0 - f) * T[ra, i] + f * T[ra, i + 1])
               + wb * ((1.0 - f) * T[rb, i] + f * T[rb, i + 1]))
        norm = wa * self.cum_table[ra, -1] + wb * self.cum_table[rb, -1]
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.log(val) - np.log(norm)
        return np.where((logm >= self.lo) & (logm <= self.hi), out, -np.inf).reshape(shp)

    def ppf(self, u, z):
        """Inverse CDF, the same per-cell solution as efsps's inverse_cdf_piecewise_linear."""
        u = np.atleast_1d(np.asarray(u, dtype=float))
        z = np.broadcast_to(np.atleast_1d(np.asarray(z, dtype=float)), u.shape)
        ra, rb, wa, wb = self.rows_and_weights(z)
        cum = wa[:, None] * self.cum_table[ra] + wb[:, None] * self.cum_table[rb]
        target = u * cum[:, -1]
        h, x = self.h, self.grid
        i = np.clip((cum[:, 1:] <= target[:, None]).sum(axis=1), 0, h.size - 1)
        r = np.arange(u.size)
        p0 = wa * self.pdf_table[ra, i] + wb * self.pdf_table[rb, i]
        p1 = wa * self.pdf_table[ra, i + 1] + wb * self.pdf_table[rb, i + 1]
        c0 = cum[r, i]
        rem = np.clip(target - c0, 0.0, None)
        s = (p1 - p0) / h[i]
        disc = np.clip(p0 * p0 + 2.0 * s * rem, 0.0, None)
        denom = p0 + np.sqrt(disc)
        with np.errstate(invalid="ignore", divide="ignore"):
            tt = np.where(denom > 0, 2.0 * rem / denom, 0.0)
        return np.clip(x[i] + np.clip(tt, 0.0, h[i]), x[0], x[-1])


class TopHatMassPrior(TabulatedMassPrior):
    """logmass = { prior = "uniform", bounds = [lo, hi] }: flat in log10 M on [lo, hi] at every z.

    Laid out as the const_phi table with two z nodes (0.2 and 3) whose two rows are the same
    constant, so every user of the table works unchanged. The density is constant, so the table
    is exact and the inverse CDF is lo + u (hi - lo) up to rounding."""

    def __init__(self, lo, hi, n_grid):
        self.lo, self.hi, self.const_phi = float(lo), float(hi), True
        if not self.lo < self.hi:
            raise ValueError(f"empty mass range [{lo}, {hi}]")
        self.grid = np.linspace(self.lo, self.hi, int(n_grid))
        self.h = np.diff(self.grid)
        self.dz_low = None
        self.z_nodes = np.array([Z_LOW_CLAMP, Z_LEJA_MAX])
        self.n_nodes = 2
        self.pdf_table = np.ones((2, self.grid.size))               # unnormalised, as the others
        self.cum_table = self._cum(self.pdf_table)


class ShapedMassPrior(TabulatedMassPrior):
    """The mass-function priors efsps does not have (mass_function "cosmos2020", or any
    flat_below): p(logM | z) = phi_used(logM, z) normalised over [lo, hi] at each z.

    Laid out as the const_phi table: one row per z node, the normalised density on the mass
    grid, linear in z between nodes and held outside the first and last node. The nodes are
    every multiple of dz inside the z range where phi_used changes (z_range), plus that range's
    ends and its kinks, so the table is exact at the nodes."""

    def __init__(self, lo, hi, n_grid, mass_function, flat_below=None, dz=0.01):
        self.lo, self.hi, self.const_phi = float(lo), float(hi), True
        if not self.lo < self.hi:
            raise ValueError(f"empty mass range [{lo}, {hi}]")
        self.mass_function, self.flat_below = mass_function, flat_below
        self.grid = np.linspace(self.lo, self.hi, int(n_grid))
        self.h = np.diff(self.grid)
        self.dz_low = float(dz)
        za, zb, kinks = z_range(mass_function, flat_below)
        k0, k1 = int(np.ceil(za / dz - 1e-9)), int(np.floor(zb / dz + 1e-9))
        grid_z = np.round(np.arange(k0, k1 + 1) * dz, 10)
        self.z_nodes = np.unique(np.concatenate([[za, zb], grid_z, kinks]))
        self.z_nodes = self.z_nodes[(self.z_nodes >= za) & (self.z_nodes <= zb)]
        self.n_nodes = self.z_nodes.size
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            rows = phi(mass_function, self.z_nodes[:, None], self.grid[None, :], flat_below)
        if not np.all(np.isfinite(rows)) or np.any(rows < 0):
            raise ValueError(f"{mass_function} (flat_below {flat_below}): non-finite or negative "
                             "density on the mass grid")
        rows = rows / self._cum(rows)[:, -1:]
        if not np.all(np.isfinite(rows)):
            raise ValueError(f"{mass_function} (flat_below {flat_below}): the density vanishes "
                             f"on [{lo}, {hi}] at some z")
        self.pdf_table = rows
        self.cum_table = self._cum(rows)

    def rows_and_weights(self, z):
        """(N,) z -> row_a, row_b, w_a, w_b: linear between the two nodes around the clamped z."""
        z = np.atleast_1d(np.asarray(z, dtype=float))
        zc = np.clip(z, self.z_nodes[0], self.z_nodes[-1])
        j = np.clip(np.searchsorted(self.z_nodes, zc, side="right") - 1, 0, self.n_nodes - 2)
        t = (zc - self.z_nodes[j]) / (self.z_nodes[j + 1] - self.z_nodes[j])
        return j, j + 1, 1.0 - t, t


def mass_prior_for(lo, hi, n_grid, mass_function, flat_below=None):
    """The table for a mass-function prior efsps does not have (cosmos2020, or any flat_below),
    else None (efsps's own MassPrior, tabulated later by use_tabulated_mass_prior)."""
    if mass_function == "cosmos2020" or flat_below is not None:
        return ShapedMassPrior(lo, hi, n_grid, mass_function, flat_below)
    return None


def use_tabulated_mass_prior(model, dz_low=0.01):
    """Switch a FitModel's mass prior to the table (prior_transform then uses it); a mass prior
    that is already a table is kept. Returns the model."""
    if hasattr(model.mprior, "cum_table"):
        return model
    model.mprior = TabulatedMassPrior.from_mass_prior(model.mprior, dz_low)
    return model


# =================================================================== redshift priors
# Both classes have the interface of efsps's RedshiftPrior: a density linear between nodes
# (z_nodes, pdf_nodes), which jax_prior_transform.JaxPriorTransform and ppf invert exactly.

class UniformRedshiftPrior:
    """zred = { prior = "uniform" }: z uniform on [lo, hi], as two nodes of a constant density
    (inverse CDF exactly lo + u (hi - lo))."""

    def __init__(self, lo, hi):
        self.lo, self.hi = float(lo), float(hi)
        if not self.lo < self.hi:
            raise ValueError(f"empty redshift range [{lo}, {hi}]")
        self.z_nodes = np.array([self.lo, self.hi])
        self.pdf_nodes = np.full(2, 1.0 / (self.hi - self.lo))

    def pdf(self, z):
        z = np.asarray(z, dtype=float)
        return np.where((z >= self.lo) & (z <= self.hi), self.pdf_nodes[0], 0.0)

    def ppf(self, u):
        return P.inverse_cdf_piecewise_linear(u, self.z_nodes, self.pdf_nodes)


#: galaxy_counts: p(z) on every multiple of this step (and the range's ends)
COUNTS_DZ = 0.01
_COUNTS_CACHE = {}
#: galaxy_counts: the mass integral's trapezoid step is the mass grid's / this (0.001 dex on a
#: 0.01 dex grid: < 1e-6 relative error, also across flat_below's kink)
COUNTS_MASS_REFINE = 10


def galaxy_counts_density(z, mass_function, flat_below, m_lo, m_hi, n_grid):
    """Unnormalised p(z) of zred "galaxy_counts" at z (array): dV/dz(z) x the integral of
    phi_used(log M, z) over the logmass bounds (the logmass prior's mass function with its
    flat_below, at its own amplitude), by trapezoid on the mass grid refined COUNTS_MASS_REFINE
    times."""
    z = np.atleast_1d(np.asarray(z, float))
    grid = np.linspace(float(m_lo), float(m_hi), (int(n_grid) - 1) * COUNTS_MASS_REFINE + 1)
    h = np.diff(grid)
    n = np.empty(z.size)
    for a in range(0, z.size, 100):                 # 100 redshifts at a time (memory)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            ph = phi(mass_function, z[a:a + 100, None], grid[None, :], flat_below)
        n[a:a + 100] = np.sum(0.5 * (ph[:, 1:] + ph[:, :-1]) * h, axis=1)
    return dvdz(z) * n


class GalaxyCountsRedshiftPrior:
    """zred = { prior = "galaxy_counts" }: p(z) proportional to the number of galaxies per unit z
    in the logmass range (galaxy_counts_density), zero outside [lo, hi]. The nodes are every
    multiple of COUNTS_DZ inside (lo, hi), where the density is exact, plus lo and hi, where it
    is interpolated between the multiples around them; so a narrower z window has exactly the
    same density, renormalised."""

    def __init__(self, lo, hi, mass_function, flat_below, m_lo, m_hi, n_grid):
        self.lo, self.hi = float(lo), float(hi)
        if not self.lo < self.hi:
            raise ValueError(f"empty redshift range [{lo}, {hi}]")
        self.spec = (mass_function, flat_below, float(m_lo), float(m_hi), int(n_grid))
        k0 = int(np.floor(self.lo / COUNTS_DZ + 1e-9))
        k1 = int(np.ceil(self.hi / COUNTS_DZ - 1e-9))
        key = self.spec + (k0, k1)
        if key not in _COUNTS_CACHE:
            zk = np.round(np.arange(k0, k1 + 1) * COUNTS_DZ, 10)
            _COUNTS_CACHE[key] = (zk, galaxy_counts_density(zk, *self.spec))
        zk, pk = _COUNTS_CACHE[key]
        inner = (zk > self.lo) & (zk < self.hi)
        self.z_nodes = np.concatenate([[self.lo], zk[inner], [self.hi]])
        p = np.interp(self.z_nodes, zk, pk)
        p[1:-1] = pk[inner]
        if not (np.all(np.isfinite(p)) and np.all(p >= 0) and p.max() > 0):
            raise ValueError(f"galaxy_counts: no galaxies on [{lo}, {hi}] for {self.spec}")
        self.pdf_nodes = p / np.sum(0.5 * (p[1:] + p[:-1]) * np.diff(self.z_nodes))

    def pdf(self, z):
        return np.interp(z, self.z_nodes, self.pdf_nodes, left=0.0, right=0.0)

    def ppf(self, u):
        return P.inverse_cdf_piecewise_linear(u, self.z_nodes, self.pdf_nodes)

    def mass_between(self, a, b):
        """The prior probability of z in [a, b] (exact for the piecewise-linear density)."""
        a, b = max(float(a), self.lo), min(float(b), self.hi)
        if not a < b:
            return 0.0
        inner = (self.z_nodes > a) & (self.z_nodes < b)
        zz = np.concatenate([[a], self.z_nodes[inner], [b]])
        pp = np.interp(zz, self.z_nodes, self.pdf_nodes)
        return float(np.sum(0.5 * (pp[1:] + pp[:-1]) * np.diff(zz)))


# =================================================================== 1-D kinds
# The prior file's names -> the names here (and in model.nss_prior_overrides):
#   log_flat_gauss_tail -> "logflat_gausstail": on x = log10(value) over [a, b] (log10 of the
#       parameter's final bounds), flat for x <= x0 and exp(-(x - x0)^2 / (2 sig^2)) above,
#       normalised over [a, b]. Production's fagn prior (x0 = -1, sig = 0.25: P(fagn > 0.1)
#       = 7.26%, P(fagn > 0.32) = 0.3%). A half-Gaussian in linear fagn would, sampled in log
#       space, favour AGN.
#   log_truncnormal -> "logtruncnormal": a truncated normal in log10 of the value, args
#       (mu, sig) in log10 units.

def _masses(a, b, x0, sig):
    """Prior mass of the flat part, of the tail, and their sum (the normalisation)."""
    m_flat = x0 - a
    m_tail = sig * np.sqrt(np.pi / 2.0) * erf((b - x0) / (sig * np.sqrt(2.0)))
    return m_flat, m_tail, m_flat + m_tail


def logflat_gausstail_ppf_np(u, a, b, x0, sig):
    """Inverse CDF in x = log10(value).

    The tail is written in complement form: with R = (1-u)*norm the prior mass above x
    (1-u is exact for u > 0.5, and the tail starts near u = 0.93),
        x = x0 - sig * ndtri(ndtr(-(b-x0)/sig) + R/(sig*sqrt(2 pi))).
    Every quantity stays small near u = 1, so rounding is not amplified there (an erfinv form
    loses ~1e-9 dex near u = 1, enough for JAX and scipy to disagree)."""
    if not (a <= x0 <= b) or b <= a or sig <= 0:
        raise ValueError("need a <= x0 <= b, a < b and sig > 0")
    u = np.asarray(u, dtype=float)
    m_flat, m_tail, norm = _masses(a, b, x0, sig)
    p_top = float(ndtr(-(b - x0) / sig))
    x_flat = a + u * norm
    above = np.clip((1.0 - u) * norm, 0.0, m_tail)
    x_tail = x0 - sig * ndtri(p_top + above / (sig * np.sqrt(2.0 * np.pi)))
    return np.clip(np.where(u <= m_flat / norm, x_flat, x_tail), a, b)


def logflat_gausstail_logpdf_np(x, a, b, x0, sig):
    """log density in x = log10(value), normalised over [a, b]."""
    x = np.asarray(x, dtype=float)
    _, _, norm = _masses(a, b, x0, sig)
    lp = np.where(x <= x0, 0.0, -0.5 * ((x - x0) / sig) ** 2) - np.log(norm)
    return np.where((x >= a) & (x <= b), lp, -np.inf)


def _truncnorm_ppf_np(u, mu, sig, lo, hi):
    """efsps priors.truncnorm_ppf, the same operations (jax_prior_transform.truncnorm_ppf
    mirrors it)."""
    a, b = ndtr((lo - mu) / sig), ndtr((hi - mu) / sig)
    return np.clip(mu + sig * ndtri(a + u * (b - a)), lo, hi)


def ppf_value_np(kind, args, u, lo, hi):
    """Parameter value (linear units) of a 1-D kind above; lo, hi are the model's bounds."""
    if kind == "logflat_gausstail":
        return 10.0 ** logflat_gausstail_ppf_np(u, np.log10(lo), np.log10(hi), *args)
    if kind == "logtruncnormal":
        return np.clip(10.0 ** _truncnorm_ppf_np(u, args[0], args[1], np.log10(lo),
                                                 np.log10(hi)), lo, hi)
    raise ValueError(f"unknown NSS prior kind {kind!r}")


# =================================================================== A_V cap
# A soft ceiling on dust2 at low stellar mass, against fits that put a high-redshift galaxy at
# z ~ 0.2 as a very dusty dwarf (log M ~ 6-8 with dust2 far above any real galaxy of that mass).
# Below the cap the prior is the flat dust2 prior; above it, a Gaussian penalty:
#
#     ln w(dust2; M) = 0                                   dust2 <= d_max(M)
#                    = -(dust2 - d_max)^2 / (2 s^2)        dust2 >  d_max
#     d_max(M) = interp(M, mass_nodes, dust2_max)          (linear between nodes, flat outside)
#
# M = log10 formed mass (efsps logmass). The prior file gives the cap in A_V (mag), av_max and
# width; dust2 (the diffuse tau_V) = A_V / AV_PER_DUST2, and fit_config.PriorConfig.dust_cap()
# hands the cap over in dust2 units as {"mass_nodes", "dust2_max", "dust2_width"}.
#
# The joint prior is pi'(theta) = pi(theta) w(theta) / C with one global constant C = E_pi[w],
# not renormalised per M, so solutions below the cap keep their relative prior weight. In NSS,
# w enters the likelihood (inside the mass integral, since it depends on mass), so prior draws
# are unchanged and the reported log Z is ln C + the evidence under pi'. ln C is the same for
# every galaxy.

#: A_V [mag] = AV_PER_DUST2 x dust2 (a code constant, recorded with every fit)
AV_PER_DUST2 = 1.086
#: the keys of a cap in dust2 units (fit_config.PriorConfig.dust_cap)
CAP_KEYS = ("mass_nodes", "dust2_max", "dust2_width")


def check_cap(cap):
    """Refuse a malformed cap (dust2 units); returns it with float tuples."""
    if set(cap) != set(CAP_KEYS):
        raise ValueError(f"dust cap must give exactly {list(CAP_KEYS)}, got {sorted(cap)}")
    nodes = tuple(float(v) for v in cap["mass_nodes"])
    dmax = tuple(float(v) for v in cap["dust2_max"])
    if len(nodes) < 2 or len(nodes) != len(dmax) or any(b <= a for a, b in zip(nodes[:-1], nodes[1:])):
        raise ValueError(f"dust cap: need >= 2 strictly increasing mass_nodes, one dust2_max each; "
                         f"got {nodes}, {dmax}")
    if not float(cap["dust2_width"]) > 0:
        raise ValueError("dust cap: dust2_width must be > 0")
    return {"mass_nodes": nodes, "dust2_max": dmax, "dust2_width": float(cap["dust2_width"])}


def ceiling_np(M, cap):
    return np.interp(np.asarray(M, float), cap["mass_nodes"], cap["dust2_max"])


def lnw_np(dust2, M, cap):
    x = np.asarray(dust2, float) - ceiling_np(M, cap)
    return np.where(x > 0, -0.5 * (x / cap["dust2_width"]) ** 2, 0.0)


def ceiling_jax(M, cap):
    import jax.numpy as jnp
    return jnp.interp(M, jnp.array(cap["mass_nodes"]), jnp.array(cap["dust2_max"]))


def lnw_jax(dust2, M, cap):
    import jax.numpy as jnp
    x = dust2 - ceiling_jax(M, cap)
    return jnp.where(x > 0, -0.5 * (x / cap["dust2_width"]) ** 2, 0.0)


# =================================================================== applying to a model
def check_model(model, cfg):
    """Refuse a model that was not built from this prior's table and nzsfh."""
    want = {r.name: r for r in cfg.efsps_table()}
    for name, r in model.rows.items():
        w = want.get(name)
        if w is None or (r.status, r.kind, r.bounds, tuple(r.args), r.value) \
                != (w.status, w.kind, w.bounds, tuple(w.args), w.value):
            raise RuntimeError(f"{name}: the model's row {r} is not the prior's {w}; build "
                               "the model with build_model.build(phot, priors=cfg)")
    if dict(model.nzsfh) != cfg.nzsfh():
        raise RuntimeError(f"the model's nzsfh {model.nzsfh} is not the prior's {cfg.nzsfh()}")


def apply_nss_priors(model, cfg):
    """Put the parts of a prior (fit_config.PriorConfig) that efsps lacks on a FitModel built
    from the same prior's table (build_model.build does both), in place; returns the model.

    - 1-D kinds: recorded in model.nss_prior_overrides {name: (kind, args)} (read by the JAX
      transform), and patched into the NumPy reference transform model._prior_transform_block,
      so the JAX-vs-NumPy tests check them too. The model has a positive log-uniform placeholder
      row for each.
    - logmass: "uniform" -> TopHatMassPrior; a mass function efsps does not have (cosmos2020, or
      any flat_below) -> ShapedMassPrior; leja20 / leja20_tacchella18 keep efsps's MassPrior,
      tabulated later by use_tabulated_mass_prior.
    - zred (if free): "uniform" -> UniformRedshiftPrior; "galaxy_counts" ->
      GalaxyCountsRedshiftPrior; "number_density" keeps efsps's own n(z). A fixed zred is a
      fixed row of the table.
    The zred and logmass entries of nss_prior_overrides are a record only: their transforms
    come from model.zprior and model.mprior. Also sets model.nss_prior_config and
    model.nss_prior_sha256.

    Call it before use_tabulated_mass_prior and before the JAX transform or likelihoods are
    built from the model. A second call with the same prior does nothing; another prior is
    refused (the patched NumPy transform would be stale)."""
    prev = getattr(model, "nss_prior_sha256", None)
    if prev is not None:
        if prev != cfg.sha256:
            raise RuntimeError("NSS prior overrides already applied from a different prior")
        return model
    if hasattr(model.mprior, "cum_table"):
        raise RuntimeError("apply_nss_priors must come before use_tabulated_mass_prior")
    check_model(model, cfg)
    tophat = cfg.mass_kind == "uniform"
    cp = cfg.const_phi

    # 1-D kinds on the model's final (emulator-clipped) bounds
    over = {}
    for name, (kind, args) in cfg.nss_kinds().items():
        if name not in model.col:
            continue
        lo, hi = model.bounds[name]
        if model.rows[name].kind != "loguniform" or lo <= 0:
            raise ValueError(f"{name}: NSS prior {kind} expects its positive log-uniform "
                             "placeholder row")
        over[name] = (kind, tuple(float(a) for a in args))

    # the mass prior
    m_lo, m_hi = (float(v) for v in model.bounds["logmass"])
    mp = model.mprior
    if (mp.lo, mp.hi, mp.grid.size, mp.const_phi) != (m_lo, m_hi, cfg.mass_grid_points, cp):
        raise RuntimeError("the model's mass prior does not match the prior")
    if tophat:
        model.mprior = TopHatMassPrior(m_lo, m_hi, cfg.mass_grid_points)
        over["logmass"] = ("tophat", (m_lo, m_hi))
    else:
        mf, fb = cfg.mass_function, cfg.flat_below
        shaped = mass_prior_for(m_lo, m_hi, cfg.mass_grid_points, mf, fb)
        if shaped is not None:
            model.mprior = shaped
        tag = "" if fb is None else "_flat_below_" + (fb if isinstance(fb, str) else f"{fb:g}")
        over["logmass"] = ("mass_function_" + mf + tag, (m_lo, m_hi))

    # the redshift prior
    if "zred" in model.col:
        zlo, zhi = model.bounds["zred"]
        if cfg.z_kind == "uniform":
            model.zprior = UniformRedshiftPrior(zlo, zhi)
        elif cfg.z_kind == "number_density":
            if tophat or not isinstance(model.zprior, P.RedshiftPrior) or \
                    cfg.mass_function not in ("leja20", "leja20_tacchella18"):
                raise RuntimeError("number_density needs efsps's RedshiftPrior and a Leja+20 mass function")
        elif cfg.z_kind == "galaxy_counts":
            if tophat:
                raise RuntimeError("galaxy_counts needs the mass function")
            model.zprior = GalaxyCountsRedshiftPrior(zlo, zhi, cfg.mass_function, cfg.flat_below,
                                                     m_lo, m_hi, cfg.mass_grid_points)
        else:
            raise RuntimeError(f"zred is free but its prior is {cfg.z_kind!r}")
        over["zred"] = (cfg.z_kind if cfg.z_kind in ("uniform", "galaxy_counts") else
                        "number_density_" + ("l20" if cp else "l20t18"), (zlo, zhi))

    model.nss_prior_overrides = over
    model.nss_prior_config = cfg
    model.nss_prior_sha256 = cfg.sha256
    one_d = {k: v for k, v in over.items() if k not in ("zred", "logmass")}
    if one_d:
        orig = model._prior_transform_block

        def _block(u):
            th = orig(u)
            u2 = np.atleast_2d(np.asarray(u, float))
            for name, (kind, args) in one_d.items():
                c = model.col[name]
                lo, hi = model.bounds[name]
                th[:, c] = ppf_value_np(kind, args, u2[:, c], lo, hi)
            return th

        model._prior_transform_block = _block
    return model
