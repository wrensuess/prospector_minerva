"""The parts of a prior file (read_prior_file.py, prior_files/*.toml) that efsps-photfit does not
have, in NumPy, and the step that puts them on a built efsps FitModel.

efsps-photfit is used unmodified. build_model.build(phot, priors=...) builds the FitModel from the
prior file's efsps table (efsps's own uniform / log-uniform / truncated-normal / fixed rows and
its joint redshift-mass-SFH rows), then calls apply_nss_priors(model, cfg) for everything below
and for the mass and redshift priors of mass_and_redshift_priors.py. The JAX prior transform
(jax_prior_transform.py) reads the same objects, so the NumPy versions here are also the
reference the JAX code is tested against.

Sections:
  1-D kinds            log_flat_gauss_tail and log_truncnormal, on log10 of the parameter
  A_V cap              a soft ceiling on dust2 at low stellar mass
  applying             apply_nss_priors: puts all of this on a FitModel

Every number of a fit's prior lives in its prior file; this module holds no presets.
"""
import numpy as np
from scipy.special import erf, ndtr, ndtri

from minerva_nss.utils import add_efsps_to_path   # noqa: E402
add_efsps_to_path()
from efsps_photfit import priors as P                                          # noqa: E402
from minerva_nss.priors.mass_and_redshift_priors import (   # noqa: E402
    GalaxyCountsRedshiftPrior, TopHatMassPrior, UniformRedshiftPrior, mass_prior_for)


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
# width; dust2 (the diffuse tau_V) = A_V / AV_PER_DUST2, and read_prior_file.PriorConfig.dust_cap()
# hands the cap over in dust2 units as {"mass_nodes", "dust2_max", "dust2_width"}.
#
# The joint prior is pi'(theta) = pi(theta) w(theta) / C with one global constant C = E_pi[w],
# not renormalised per M, so solutions below the cap keep their relative prior weight. In NSS,
# w enters the likelihood (inside the mass integral, since it depends on mass), so prior draws
# are unchanged and the reported log Z is ln C + the evidence under pi'. ln C is the same for
# every galaxy.

#: A_V [mag] = AV_PER_DUST2 x dust2 (a code constant, recorded with every fit)
AV_PER_DUST2 = 1.086
#: the keys of a cap in dust2 units (read_prior_file.PriorConfig.dust_cap)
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
    """Put the parts of a prior (read_prior_file.PriorConfig) that efsps lacks on a FitModel built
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
