"""The candidate redshift and mass priors compared for the choice of the production prior, as plain
densities. This is the reference the analysis scripts (Part A plots, Part B re-weighting) and
the prior-file tests use; it holds no photometry and fits nothing.

Every candidate is a joint prior on (z, log M) written as
    p(z, log M) = p(z) x p(log M | z),     p(log M | z) normalised to 1 over [M_LO, M_HI] at each z.
Everything else in the fit's prior (metallicity, SFH, dust with its A_V cap, ...) is unchanged.

Mass-function pieces (efsps_photfit.priors, vendored from Prospector-beta):
  leja20      Leja+20 double Schechter, its z held at 0.2 below z = 0.2 and at 3 above z = 3
  leja20_t18  Leja+20 to z = 3, blended into Tacchella+18 over 3-4, Tacchella+18 at 4-12
Shapes of p(log M | z):
  "leja20", "leja20_t18"   the mass function itself
  "flat"                   flat in log M
  "cutoff"                 exp(-M / M*(z)), M* of Leja+20 (z held at 0.2 / 3): flat below M*,
                           the same exponential cut-off above
  ("hybrid", B)            Leja+20 above the break B, flat below it at the value at B; B is a
                           number (log M) or "completeness" (Leja+20's own mass-completeness
                           limit at z, below which Leja+20 is an extrapolation)
Redshift priors p(z):
  "uniform"                flat in z on the fit's range
  "nz_l20", "nz_l20t18"    Prospector-beta's tabulated number-density prior (Wang+23 eq. 2,
                           the files prospector ships, as the fit's zred "number_density" uses
                           them: table nodes inside the range, linear between, zero outside)
  "nz_recomputed"          the same recipe recomputed with the candidate's own mass function:
                           N(z) ∝ ∫_{M_c(z)} phi(M, z) dlogM x dV/dz with Wang+23's M_c(z)
                           (reconstructed from their table, see MC_Z) and phi the candidate's
                           mass function at Leja+20's own amplitude
  "volume"                 ∫_{M_LO}^{M_HI} phi(M, z) dlogM x dV/dz: the number of galaxies in the
                           universe per unit z down to the fit's mass floor (no completeness cut)
"""
import numpy as np

from efsps_photfit import priors as P

M_LO, M_HI = 6.0, 12.5
Z_LO, Z_HI = 0.001, 15.0

# Leja+20 Table 1: mass-completeness limits (log M) of the data the mass function is fitted to.
# COSMOS-2015 at 0.175, 0.5, 0.8; 3D-HST at 0.65, 1.0, 1.5, 2.1, 3.0.
COMPL_COSMOS = (np.array([0.175, 0.5, 0.8]), np.array([8.58, 9.13, 9.55]))
COMPL_3DHST = (np.array([0.65, 1.0, 1.5, 2.1, 3.0]), np.array([8.72, 9.07, 9.63, 9.79, 10.15]))
# "Measured down to": the deeper of the two surveys at each z, linear between table entries,
# held outside 0.175-3. Below z = 0.65 only COSMOS-2015 has a limit in the table, so the
# default ("deepest") joins 8.58 at z 0.175 straight to 3D-HST's 8.72 at 0.65, as if 3D-HST
# reached that deep below 0.65; "cosmos_below_0.65" uses COSMOS-2015's own 9.13 at z 0.5
# instead (the two differ by <= 0.35 dex, only at z 0.2-0.65).
COMPL_DEEPEST = (np.array([0.175, 0.65, 1.0, 1.5, 2.1, 3.0]),
                 np.array([8.58, 8.72, 9.07, 9.63, 9.79, 10.15]))
COMPL_COSMOS_LOWZ = (np.array([0.175, 0.5, 0.65, 1.0, 1.5, 2.1, 3.0]),
                     np.array([8.58, 9.13, 8.72, 9.07, 9.63, 9.79, 10.15]))

# Wang+23's completeness mass M_c(z) inside N(z): not given as numbers in the paper (taken from
# their mock as the mass above which 90% of the galaxies at each z lie). Reconstructed here from
# prospector's pdf_of_z_l20.txt: at z > 3 the mass function is fixed, so the table divided by
# dV/dz (WMAP9) fixes M_c(z) up to one overall constant, set where the two shipped tables agree
# (m5 notes). Smooth, 10^6.7 at z ~ 0 rising to 10^7.3-7.6.
MC_Z = (np.array([0.0, 0.4, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0]),
        np.array([6.73, 6.80, 6.93, 7.07, 7.20, 7.34, 7.36, 7.21, 7.09, 7.39, 7.58]))


def completeness(z, which="deepest"):
    zt, mt = COMPL_DEEPEST if which == "deepest" else COMPL_COSMOS_LOWZ
    return np.interp(z, zt, mt)


def mstar(z):
    """Leja+20's characteristic mass log M*(z), z held at 0.2 / 3."""
    return P.parameter_at_z0(P.PARS['logmstar'], np.clip(z, 0.2, 3.0))


def ln_shape(shape, z, m):
    """Unnormalised ln phi per dex on broadcast (z, m); the mass function's own amplitude for
    the mass-function shapes (needed by "nz_recomputed" and "volume")."""
    z, m = np.broadcast_arrays(np.asarray(z, float), np.asarray(m, float))
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        if shape == "leja20":
            return np.log(P.mass_function(z, m, True, (-np.inf, np.inf)))
        if shape == "leja20_t18":
            return np.log(P.mass_function(z, m, False, (-np.inf, np.inf)))
        if shape == "flat":
            return np.zeros(z.shape)
        if shape == "cutoff":
            return -10 ** (m - mstar(z))
        if isinstance(shape, tuple) and shape[0] == "hybrid":
            b = shape[1]
            if b == "knee":
                br = mstar(z)
            elif str(b).startswith("completeness"):
                br = completeness(z, b.split(':')[1] if ':' in str(b) else "deepest")
            else:
                br = float(b)
            return np.log(P.mass_function(z, np.maximum(m, br), True, (-np.inf, np.inf)))
    raise ValueError(shape)


# ------------------------------------------------------------------ tables on a (z, m) grid
ZT = np.round(np.arange(0.0, 15.5 + 1e-9, 0.01), 10)
MG = np.round(np.arange(M_LO, M_HI + 1e-9, 0.01), 10)


def ln_pm_table(shape):
    """ln p(log M | z) on ZT x MG, normalised to 1 over [M_LO, M_HI] at every z (trapezoid)."""
    t = ln_shape(shape, ZT[:, None], MG[None, :])
    nrm = np.trapezoid(np.exp(t - t.max(1, keepdims=True)), MG, axis=1)
    return t - t.max(1, keepdims=True) - np.log(nrm)[:, None]


def dvdz(z):
    from astropy.cosmology import WMAP9                 # the cosmology of Wang+23's tables
    z = np.asarray(z, float)
    return WMAP9.differential_comoving_volume(np.maximum(z, 1e-6)).value


def _count_above(shape, z, mlo):
    """∫_{mlo(z)}^{M_HI} phi dlogM on the fine grid (z array)."""
    mm = np.linspace(4.0, M_HI, 1701)
    z = np.atleast_1d(np.asarray(z, float))
    lo = np.broadcast_to(np.asarray(mlo, float), z.shape)
    ph = np.exp(ln_shape(shape, z[:, None], mm[None, :]))
    ph = np.where(mm[None, :] >= lo[:, None], ph, 0.0)
    return np.trapezoid(ph, mm, axis=1)


def p_z(kind, z, shape=None):
    """Unnormalised p(z) (z array). kind: uniform | nz_l20 | nz_l20t18 | nz_recomputed | volume.
    shape: the candidate's mass-function shape (for nz_recomputed and volume)."""
    z = np.asarray(z, float)
    inside = (z >= Z_LO) & (z <= Z_HI)
    if kind == "uniform":
        return np.where(inside, 1.0, 0.0)
    if kind in ("nz_l20", "nz_l20t18"):
        rp = P.RedshiftPrior(Z_LO, Z_HI, const_phi=(kind == "nz_l20"))
        return rp.pdf(z)
    if kind == "nz_recomputed":
        base = p_z("nz_l20", z)
        mc = np.interp(z, *MC_Z)
        num = _count_above(shape, z, mc)
        den = _count_above("leja20", z, mc)
        return base * num / den
    if kind == "volume":
        return np.where(inside, _count_above(shape, z, M_LO) * dvdz(z), 0.0)
    raise ValueError(kind)


# ------------------------------------------------------------------ the candidates
# key: (label, p(z) kind, p(log M | z) shape, short description)
CANDIDATES = {
    "production": ("production", "uniform", "leja20",
                   "uniform z; Leja+20 at each z, normalised at each z"),
    "pb_l20": ("Prospector-β", "nz_l20", "leja20",
               "N(z) x Leja+20 (held at z = 3): Wang+23's default"),
    "pb_t18": ("Prospector-β, T18", "nz_l20t18", "leja20_t18",
               "N(z) x Leja+20 → Tacchella+18 at z 4-12: Wang+23's other option"),
    "flat": ("flat log M", "uniform", "flat", "uniform z; flat in log M on 6-12.5"),
    "nz_hybC_tab": ("N(z) table + hybrid", "nz_l20", ("hybrid", "completeness"),
                    "Prospector-β's N(z) table kept; Leja+20 above its completeness limit, flat below"),
    "nz_hybC_rec": ("N(z) recomputed + hybrid", "nz_recomputed", ("hybrid", "completeness"),
                    "N(z) recomputed from the flattened mass function; Leja+20 above completeness, flat below"),
    "cutoff": ("cut-off only", "uniform", "cutoff", "uniform z; flat below M*, Leja+20's exponential cut-off"),
    "hybC": ("hybrid at completeness", "uniform", ("hybrid", "completeness"),
             "uniform z; Leja+20 above its completeness limit, flat below"),
    "hyb8": ("hybrid at 10^8", "uniform", ("hybrid", 8.0), "uniform z; Leja+20 above 10^8, flat below"),
    "hyb9": ("hybrid at 10^9", "uniform", ("hybrid", 9.0), "uniform z; Leja+20 above 10^9, flat below"),
    "volume": ("φ·dV/dz, no cut", "volume", "leja20",
               "galaxies per unit z and log M in the universe down to 10^6 (Leja+20 held at z = 3), no completeness cut"),
}
# sensitivity check only (not a separate candidate): the completeness curve with COSMOS-2015's
# own limits below z = 0.65
EXTRA = {"hybC_cosmos": ("hybrid, COSMOS limits below z 0.65", "uniform", ("hybrid", "completeness:cosmos"),
                         "as hybC, completeness from COSMOS-2015 alone below z = 0.65"),
         "hybK": ("Leja+20 flat below its knee", "uniform", ("hybrid", "knee"),
                  "uniform z; Leja+20 above its characteristic mass M*(z), flat below (cut-off only, as a mass function)")}


def tables(key):
    """(ln p(z) on ZT, ln p(log M | z) on ZT x MG) for a candidate; p(z) normalised over ZT."""
    lab, zk, shape, _ = {**CANDIDATES, **EXTRA}[key]
    pz = p_z(zk, ZT, shape)
    with np.errstate(divide='ignore'):
        lpz = np.log(pz) - np.log(np.trapezoid(pz, ZT))
    return lpz, ln_pm_table(shape)


def lookup(lpz, lpm, z, m):
    """ln p(z) + ln p(log M | z) at points (bilinear in the tables; -inf outside the box)."""
    z = np.asarray(z, float)
    m = np.asarray(m, float)
    fz = np.clip(z / 0.01, 0, ZT.size - 1.000001)
    iz = fz.astype(int)
    a = fz - iz
    fm = np.clip((m - M_LO) / 0.01, 0, MG.size - 1.000001)
    im = fm.astype(int)
    b = fm - im
    lm = ((1 - a) * (1 - b) * lpm[iz, im] + a * (1 - b) * lpm[iz + 1, im] + (1 - a) * b * lpm[iz, im + 1]
          + a * b * lpm[iz + 1, im + 1])
    with np.errstate(divide='ignore'):
        pz = np.exp(lpz)
        lz = np.log((1 - a) * pz[iz] + a * pz[iz + 1])
    ok = (m >= M_LO) & (m <= M_HI) & (z >= Z_LO) & (z <= Z_HI)
    return np.where(ok, lz + lm, -np.inf)
