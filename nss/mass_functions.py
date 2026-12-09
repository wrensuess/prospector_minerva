"""The stellar mass functions a prior file's logmass = { prior = "mass_function", ... } can name,
with their absolute amplitude (number of galaxies per Mpc^3 per dex), the masses below which
`flat_below` makes them flat, and dV/dz. Plain numpy; the fit uses them only through tables
(tabulated_mass_prior.ShapedMassPrior for p(log M | z), nss_priors.GalaxyCountsRedshiftPrior
for p(z)), built once per model.

Mass functions (mass_function = ...):
  leja20              Leja+20 double Schechter (efsps_photfit.priors.mass_function, const_phi
                      True): its z held at 0.2 below z 0.2 and at 3 above z 3
  leja20_tacchella18  Leja+20 to z 3, blended into Tacchella+18 over z 3-4, Tacchella+18 at
                      z 4-12, held at 12 above (const_phi False), as efsps has it
  cosmos2020          COSMOS2020 (Weaver+23, Table C.1, total sample, likelihood medians):
                      log10 phi = log10[ln10 exp(-10^x) 10^x (Phi1 10^(alpha1 x) + Phi2 10^(alpha2 x))
                      1e-3], x = log M - log M*, per redshift bin; log10 phi evaluated at the bin
                      centres and linear in z between them, held at the first centre (z 0.35)
                      below and the last (z 7) above
flat_below = B: phi_used(M, z) = phi(max(log M, B(z)), z): the mass function above B, flat in
log M below it, at the value at B. B is a number (log10 M), or
  "knee"          the characteristic mass log M*(z): Leja+20's (z held at 0.2 / 3); COSMOS2020's
                  linear in z between bin centres, held outside
  "completeness"  the mass-completeness limit of the data each mass function was fitted to:
                  Leja+20 Table 1, the deeper of COSMOS-2015 / 3D-HST at each z (nodes z 0.175,
                  0.65, 1.0, 1.5, 2.1, 3.0; linear between, held outside); COSMOS2020 Weaver+23
                  eq. 3, M_lim = log10(-3.23e7 (1+z) + 7.83e7 (1+z)^2), z clipped to [0.2, 7.5]
leja20_tacchella18 takes no flat_below (fit_config refuses it).

These are the same densities as prior_candidates.py (leja20 shapes; its "volume" p(z)) and the
M5 analysis' COSMOS2020 (checked in test_mass_prior_kinds.py and, for COSMOS2020, once against
the analysis code).
"""
import numpy as np

from efsps_photfit import priors as P

LN10 = np.log(10.0)
MASS_FUNCTIONS = ("leja20", "leja20_tacchella18", "cosmos2020")
FLAT_BELOW_WORDS = ("knee", "completeness")
#: which mass functions define which named breaks
BREAKS = {"leja20": FLAT_BELOW_WORDS, "cosmos2020": FLAT_BELOW_WORDS, "leja20_tacchella18": ()}

# Leja+20 Table 1: mass-completeness limits (log M), the deeper of COSMOS-2015 and 3D-HST
LEJA20_COMPLETENESS = (np.array([0.175, 0.65, 1.0, 1.5, 2.1, 3.0]),
                       np.array([8.58, 8.72, 9.07, 9.63, 9.79, 10.15]))

# COSMOS2020, Weaver+23 Table C.1 (total sample, likelihood medians): z_lo, z_hi, log M*,
# alpha1, Phi1, alpha2, Phi2 (Phi in 1e-3 Mpc^-3 dex^-1); a single Schechter has Phi2 = 0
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
    (z, m); flat_below: phi(max(log M, B(z)), z)."""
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
    """Comoving volume per unit z per steradian [Mpc^3], WMAP9 (as prior_candidates.dvdz)."""
    from astropy.cosmology import WMAP9
    z = np.asarray(z, float)
    return WMAP9.differential_comoving_volume(np.maximum(z, 1e-6)).value
