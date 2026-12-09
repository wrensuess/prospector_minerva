"""NSS-side prior machinery: applies a prior file (fit_config.py, priors/*.toml) to a built
efsps-photfit FitModel. efsps-photfit is Joel's repo and stays unmodified (commit 6d5ab6d).

Every NUMBER of a fit's prior lives in its prior file (priors/production.toml for production);
this module holds no presets. nss_efsps.build(phot, priors=...) does, in order:
  1. efsps's table from the file through efsps's own config.apply_overrides (every row:
     uniform / log-uniform / truncated-normal / fixed / the nzsfh joint rows), clipped to the
     emulator's range by efsps's resolve, and FitModel(..., nzsfh=cfg.nzsfh()) with the file's
     const_phi, mass grid and SFH Student-t settings;
  2. apply_nss_priors(model, cfg): the NSS-only 1-D kinds and the z prior choice.

`apply_nss_priors` records the NSS-only kinds in `model.nss_prior_overrides` (read by
jax_prior.JaxPriorTransform and so by mass_marginal.MassMarginal) and patches the numpy
reference transform `model._prior_transform_block`, so the JAX-vs-numpy numerics tests
check them too.

NSS-only kinds (the file's names -> the names here)
  log_flat_gauss_tail -> "logflat_gausstail": on x = log10(value) over [a, b] = log10 of the
      parameter's final bounds, flat for x <= x0 and exp(-(x - x0)^2 / (2 sig^2)) above,
      normalised over [a, b]. Production's fagn prior (Wren, 2026-11-11; named "flat1_s025" in
      fit JSONs made before prior files; the same prior as
      `FastFlatGaussTail(-5, log10 3, -1, 0.25)` in the prospector code): x0 = -1, sig = 0.25, P(fagn > 0.1) = 7.26%, P(fagn > 0.32) = 0.3%. Never use
      a half-Gaussian in LINEAR fagn: sampled in log space it favours AGN (HANDOFF.md section
      6.4).
  log_truncnormal -> "logtruncnormal": a truncated normal in log10 of the value, args (mu, sig)
      in log10 units (production's duste_gamma, 2026-11-13).
Chained mass prior (logmass): "mass_function" = efsps's MassPrior, built by FitModel from the
table's bounds and nzsfh (const_phi True for "leja20", False for "leja20_tacchella18"; grid step
fit_config.MASS_GRID_STEP); "uniform" = the top-hat, flat in log10 M on logmass's bounds at
every z, as a constant table (tabulated_mass_prior.TopHatMassPrior) set
here, so the model's mass prior is already tabulated (use_tabulated_mass_prior keeps it;
nss_jax.py refuses --mass-prior exact with it). mass_function "cosmos2020", or any flat_below,
is a shape efsps does not have: a table of the normalised density at z nodes
(tabulated_mass_prior.ShapedMassPrior, from mass_functions.phi) is set here, as for the
top-hat.
Chained z prior (zred): "uniform" = z uniform over the model's z bounds (production PhiSFH
draws z from FastUniform and never uses its n(z) table; Wren, 2026-11-13); "number_density" =
efsps's n(z) (pdf_of_z_l20 if const_phi, else pdf_of_z_l20t18), which FitModel builds itself;
"galaxy_counts" = dV/dz x the integral of the logmass prior's mass function (with its
flat_below, at its own amplitude) over the logmass bounds, WMAP9, tabulated every 0.01 in z
and linear between (GalaxyCountsRedshiftPrior);
a fixed zred (a value, or the galaxy's catalogue value resolved before building) is a fixed
row of the table.
"""
import numpy as np
from scipy.special import erf, ndtr, ndtri


class UniformRedshiftPrior:
    """z uniform on [lo, hi], with the interface of efsps priors.RedshiftPrior (z_nodes and
    pdf_nodes, which jax_prior.JaxPriorTransform inverts): a constant density on two nodes,
    whose piecewise-linear inverse CDF is exactly lo + u (hi - lo)."""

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
        from efsps_photfit.priors import inverse_cdf_piecewise_linear
        return inverse_cdf_piecewise_linear(u, self.z_nodes, self.pdf_nodes)


#: galaxy_counts: p(z) on every multiple of this step (and the range's ends)
COUNTS_DZ = 0.01
_COUNTS_CACHE = {}


#: galaxy_counts: the mass integral's trapezoid step is the mass grid's / this (0.001 dex at
#: production's 0.01: < 1e-6 relative error, also across flat_below's kink)
COUNTS_MASS_REFINE = 10


def galaxy_counts_density(z, mass_function, flat_below, m_lo, m_hi, n_grid):
    """Unnormalised p(z) of zred "galaxy_counts" at z (array): dV/dz(z) x the integral of
    phi_used(log M, z) over the logmass bounds (mass_functions.phi, the logmass prior's mass
    function with its flat_below and its own amplitude), by trapezoid on the mass prior's grid
    refined COUNTS_MASS_REFINE times."""
    import mass_functions as MF
    z = np.atleast_1d(np.asarray(z, float))
    grid = np.linspace(float(m_lo), float(m_hi), (int(n_grid) - 1) * COUNTS_MASS_REFINE + 1)
    h = np.diff(grid)
    n = np.empty(z.size)
    for a in range(0, z.size, 100):                 # 100 redshifts at a time (memory)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            ph = MF.phi(mass_function, z[a:a + 100, None], grid[None, :], flat_below)
        n[a:a + 100] = np.sum(0.5 * (ph[:, 1:] + ph[:, :-1]) * h, axis=1)
    return MF.dvdz(z) * n


class GalaxyCountsRedshiftPrior:
    """zred = { prior = "galaxy_counts" }: p(z) proportional to the number of galaxies per unit z
    in the logmass range, dV/dz x integral of phi_used dlogM (galaxy_counts_density), zero
    outside [lo, hi]. The interface of UniformRedshiftPrior / efsps's RedshiftPrior: the density
    is linear between nodes (z_nodes, pdf_nodes, normalised over [lo, hi]), which
    jax_prior.JaxPriorTransform and ppf invert exactly. The nodes are every multiple of COUNTS_DZ
    inside (lo, hi), where the density is exact, plus lo and hi, where it is the linear
    interpolation between the multiples around them, so a narrower z window has exactly the
    same density, renormalised (fit_config.window_prior_mass)."""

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
        from efsps_photfit.priors import inverse_cdf_piecewise_linear
        return inverse_cdf_piecewise_linear(u, self.z_nodes, self.pdf_nodes)

    def mass_between(self, a, b):
        """The prior probability of z in [a, b] (exact for the piecewise-linear density)."""
        a, b = max(float(a), self.lo), min(float(b), self.hi)
        if not a < b:
            return 0.0
        inner = (self.z_nodes > a) & (self.z_nodes < b)
        zz = np.concatenate([[a], self.z_nodes[inner], [b]])
        pp = np.interp(zz, self.z_nodes, self.pdf_nodes)
        return float(np.sum(0.5 * (pp[1:] + pp[:-1]) * np.diff(zz)))


# ------------------------------------------------------------------ flat + Gaussian tail
def _masses(a, b, x0, sig):
    m_flat = x0 - a
    m_tail = sig * np.sqrt(np.pi / 2.0) * erf((b - x0) / (sig * np.sqrt(2.0)))
    return m_flat, m_tail, m_flat + m_tail


def logflat_gausstail_ppf_np(u, a, b, x0, sig):
    """Inverse CDF in x = log10(value).

    The same function as FastFlatGaussTail.unit_transform (agrees to ~1e-9 dex;
    test_nss_priors.py), written in complement form for the tail: with R = (1-u)*norm the
    prior mass above x (1-u is exact for u > 0.5, and the tail starts at u = 0.93),
        x = x0 - sig * ndtri(ndtr(-(b-x0)/sig) + R/(sig*sqrt(2 pi))).
    Every quantity stays small near u = 1, so rounding is not amplified there (the
    erfinv form loses ~1e-9 dex at u ~ 1, enough for JAX and scipy to disagree)."""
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


def logflat_gausstail_ppf_jax(u, a, b, x0, sig):
    """JAX version of logflat_gausstail_ppf_np (a, b, x0, sig are Python floats)."""
    import jax.numpy as jnp
    from jax.scipy.special import ndtri as jndtri
    m_flat, m_tail, norm = _masses(a, b, x0, sig)
    p_top = float(ndtr(-(b - x0) / sig))
    x_flat = a + u * norm
    above = jnp.clip((1.0 - u) * norm, 0.0, m_tail)
    x_tail = x0 - sig * jndtri(p_top + above / (sig * np.sqrt(2.0 * np.pi)))
    return jnp.clip(jnp.where(u <= m_flat / norm, x_flat, x_tail), a, b)


# ------------------------------------------------------------------ applying to a model
def _truncnorm_ppf_np(u, mu, sig, lo, hi):
    """efsps priors.truncnorm_ppf, the same operations (jax_prior.truncnorm_ppf mirrors it)."""
    a, b = ndtr((lo - mu) / sig), ndtr((hi - mu) / sig)
    return np.clip(mu + sig * ndtri(a + u * (b - a)), lo, hi)


def ppf_value_np(kind, args, u, lo, hi):
    """Parameter value (linear units) for an override kind; lo, hi are the model bounds."""
    if kind == "logflat_gausstail":
        return 10.0 ** logflat_gausstail_ppf_np(u, np.log10(lo), np.log10(hi), *args)
    if kind == "truncnormal":
        return _truncnorm_ppf_np(u, args[0], args[1], lo, hi)
    if kind == "logtruncnormal":
        return np.clip(10.0 ** _truncnorm_ppf_np(u, args[0], args[1], np.log10(lo),
                                                 np.log10(hi)), lo, hi)
    raise ValueError(f"unknown NSS prior kind {kind!r}")


def ppf_value_jax(kind, args, u, lo, hi):
    if kind == "logflat_gausstail":
        return 10.0 ** logflat_gausstail_ppf_jax(u, float(np.log10(lo)), float(np.log10(hi)),
                                                 *args)
    if kind == "logtruncnormal":
        import jax.numpy as jnp
        from jax_prior import truncnorm_ppf
        return jnp.clip(10.0 ** truncnorm_ppf(u, args[0], args[1], float(np.log10(lo)),
                                              float(np.log10(hi))), lo, hi)
    raise ValueError(f"unknown NSS prior kind {kind!r}")


def check_model(model, cfg):
    """Refuse a model that was not built from this prior's table and nzsfh."""
    want = {r.name: r for r in cfg.efsps_table()}
    for name, r in model.rows.items():
        w = want.get(name)
        if w is None or (r.status, r.kind, r.bounds, tuple(r.args), r.value) \
                != (w.status, w.kind, w.bounds, tuple(w.args), w.value):
            raise RuntimeError(f"{name}: the model's row {r} is not the prior's {w}; build "
                               "the model with nss_efsps.build(phot, priors=cfg)")
    if dict(model.nzsfh) != cfg.nzsfh():
        raise RuntimeError(f"the model's nzsfh {model.nzsfh} is not the prior's {cfg.nzsfh()}")


def apply_nss_priors(model, cfg):
    """Apply the NSS-side part of a prior (fit_config.PriorConfig) to a FitModel built from the
    same prior's table (nss_efsps.build does both), in place; returns the model.

    Must be called before use_tabulated_mass_prior and before JaxPriorTransform / JaxLogLike /
    MassMarginal are built from the model. Calling it twice with the same prior is a no-op;
    another prior after the first is refused (the patched numpy transform would be stale).

    model.nss_prior_overrides: {name: (kind, args)} for every free parameter with an NSS-only
    prior (read by jax_prior.JaxPriorTransform), plus zred and logmass entries that are
    provenance only (their transforms come from model.zprior and model.mprior).
    model.nss_prior_config, model.nss_prior_sha256: the prior."""
    from efsps_photfit import priors as P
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

    # 1-D NSS-only priors on the model's final (emulator-clipped) bounds
    over = {}
    for name, (kind, args) in cfg.nss_kinds().items():
        if name not in model.col:
            continue
        lo, hi = model.bounds[name]
        if model.rows[name].kind != "loguniform" or lo <= 0:
            raise ValueError(f"{name}: NSS prior {kind} expects its positive log-uniform "
                             "placeholder row")
        over[name] = (kind, tuple(float(a) for a in args))

    # chained mass prior: efsps's MassPrior from the table and nzsfh, or the top-hat table
    m_lo, m_hi = (float(v) for v in model.bounds["logmass"])
    mp = model.mprior
    if (mp.lo, mp.hi, mp.grid.size, mp.const_phi) != (m_lo, m_hi, cfg.mass_grid_points, cp):
        raise RuntimeError("the model's mass prior does not match the prior")
    if tophat:
        from tabulated_mass_prior import TopHatMassPrior
        model.mprior = TopHatMassPrior(m_lo, m_hi, cfg.mass_grid_points)
        over["logmass"] = ("tophat", (m_lo, m_hi))
    else:
        from tabulated_mass_prior import mass_prior_for
        mf, fb = cfg.mass_function, cfg.flat_below
        shaped = mass_prior_for(m_lo, m_hi, cfg.mass_grid_points, mf, fb)
        if shaped is not None:              # cosmos2020, or flat_below: a table built here
            model.mprior = shaped
        tag = "" if fb is None else "_flat_below_" + (fb if isinstance(fb, str) else f"{fb:g}")
        over["logmass"] = ("mass_function_" + mf + tag, (m_lo, m_hi))
    # chained z prior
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
