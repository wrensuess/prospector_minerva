"""Apply a new prior file to finished fits by importance re-weighting their stored posteriors.
A products tool: it reads fits, it does not fit; the fitter never imports it.

    python -m minerva_nss.products.reweight RESULTS --prior minerva_nss/prior_files/priors_NEW.toml
        [--from-prior TAG] [--out-csv T.csv] [--refit-list REFIT.txt] [--write-weights DIR]
        [--min-ess-frac F] [--min-ess N] [--max-khat K]

RESULTS is a folder of fits (<id>_<tag>.json with the stored posterior in <id>_<tag>_post.h5, or
in <id>_<tag>_draws.npz for fits without one and fits before format 4, as run_fits.py writes
them) or a shard folder (shards.py; read in place). Output: one CSV row per fit and a refit
list in the job scripts' format (CATALOG ID PRIOR SEED, the catalogue's file name, PRIOR the new
prior file's name), for the fits whose re-weighting cannot be trusted.

How
---
Each fit's posterior is p_old(theta) ~ L(theta) pi_old(theta). Under the new prior it is
L pi_new = p_old x r, r = pi_new / pi_old, so each stored point's weight is multiplied by r
(computed in the physical parameters, theta as stored), and
    new log Z = old log Z + log sum_i v_i r_i          (v: the stored weights, normalised).
pi_old is the prior stored in the fit's JSON (read_prior_file.prior_file_for_fit), pi_new the file.
Only the prior's pieces that differ between the two are evaluated; identical pieces cancel
exactly and are never computed. The pieces:
  redshift   p(z): uniform, number_density (efsps's n(z)) or galaxy_counts, on the final
             (emulator-clipped) bounds: the same objects the fitter samples from
             (mass_and_redshift_priors.UniformRedshiftPrior / GalaxyCountsRedshiftPrior, efsps RedshiftPrior).
  mass       p(log M | z), normalised over the logmass bounds at each z: the tabulated
             density the fitter used (mass_and_redshift_priors: TabulatedMassPrior for leja20 /
             leja20_tacchella18, ShapedMassPrior for cosmos2020 or flat_below, TopHatMassPrior
             for the top-hat), evaluated at each point's drawn log M. The fit integrates mass out
             of the likelihood and draws one log M per sample from its conditional posterior,
             so (theta, log M) is a draw of the joint posterior and the ratio at the drawn mass
             is exact on average (it only adds noise, which shows in the ESS).
  A_V cap    exp(lnw_new - lnw_old), apply_priors.lnw_np(dust2, log M, cap), unnormalised: the
             fitter's log Z includes the cap's constant ln C (apply_priors.py), so the new log Z
             follows the same convention.
  others     uniform, log_uniform, truncnormal, log_truncnormal, log_flat_gauss_tail as
             densities in the stored (physical) value on the final bounds.
Refused (the fit goes to the refit list, with the reason): a parameter free in one and fixed in
the other, a fixed value that differs, new bounds not inside the fit's (outside the fit's
support nothing can be re-weighted), redshift fixed / catalogue vs free (a catalogue redshift is
accepted only for the same catalogue column), a changed metallicity (mass_metallicity) or SFH
(sfh_continuity) prior, a fit without a stored prior or made with another emulator, a fit with
the exact (non-tabulated) mass prior, any kind not listed above.

Per fit: Kish ESS of the stored weights (ess_store) and of the new weights (ess), and their
ratio ess_frac; PSIS k-hat (generalized Pareto fit to the largest M = min(N/5, 3 sqrt N)
weights, Zhang & Stephens 2009 as in Vehtari et al. 2024; -inf when the largest weights are all
equal, i.e. bounded); z and log M 16/50/84; the redshift solutions with their new weights;
P(z >= 9); delta log Z and the new log Z; the refit flag.

When to trust it (the refit flag)
---------------------------------
Refit if ess_frac = ESS after / ESS before < --min-ess-frac (default 0.5), if refused, or if the
fit's status is not ok. Why 0.5: re-weighted fits compared with direct fits under the target
prior (thousands of galaxies, five mass/redshift priors) agree as well as two seeds of the same
fit do at ess_frac >= 0.5 (redshift solution shares, z percentiles, log M, outlier status);
below 0.5 log M differs about twice as much and z50 shifts grow. ess_frac is the same for the
store and for plain equal-weight draws (the store's ESS before re-weighting is about N), so the
rule does not depend on N or beta. k-hat is reported but off as a trigger by default: once
ess_frac >= 0.5, fits with k-hat > 0.7 matched their direct fits as well as the rest.
--min-ess (an absolute floor, default 0) and --max-khat (default off) are there for stricter
uses.

Library use (e.g. from a study script):
    from minerva_nss.products.reweight import reweight_draws, summarise
    w, info = reweight_draws(posterior_store.load_draws(path), old_cfg, new_cfg)  # or Refused
    summarise(draws, w)
    reweight_with_log_ratio(draws, lr)       # any other ln(pi_new / pi_old) per point
"""
import argparse
import csv
import glob
import json
import math
import os

import numpy as np

from minerva_nss.priors import read_prior_file as FC
from minerva_nss.products import posterior_store as PS
from minerva_nss.priors.apply_priors import lnw_np
from minerva_nss.utils import kish_ess, parse_stem, prior_name as prior_name_of

#: refit if ESS after / ESS before re-weighting is below this (why 0.5: module docstring)
MIN_ESS_FRAC = 0.5
#: optional absolute floor on the new weights' Kish ESS (0: none)
MIN_ESS = 0.0
#: optional k-hat trigger (inf: off; Vehtari et al. call k-hat > 0.7 unreliable, but it adds
#: nothing once ESS after / before >= MIN_ESS_FRAC; module docstring)
MAX_KHAT = math.inf
Z_HIGH = 9.0              # the table reports P(z >= Z_HIGH)
SIMPLE_KINDS = ("uniform", "log_uniform", "truncnormal", "log_truncnormal", "log_flat_gauss_tail")


class Refused(Exception):
    """This fit cannot be re-weighted to the new prior (the message says why): refit it."""


# ------------------------------------------------------------------ comparing two priors
def _close(a, b):
    a, b = np.atleast_1d(np.asarray(a, float)), np.atleast_1d(np.asarray(b, float))
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=1e-12, atol=1e-12))


def _simple_spec(cfg, name):
    p = cfg.params[name]
    return (p.prior, tuple(float(v) for v in cfg.final_bounds(name)), tuple(float(v) for v in p.arg_values()))


def _mass_spec(cfg):
    lo, hi = cfg.final_bounds("logmass")
    return (cfg.mass_kind, cfg.mass_function, cfg.flat_below, float(lo), float(hi),
            cfg.mass_grid_points)


def _z_spec(cfg):
    """(kind, lo, hi, what the density depends on) of a free zred."""
    lo, hi = (float(v) for v in cfg.final_bounds("zred"))
    k = cfg.z_kind
    if k == "number_density":
        return (k, lo, hi, cfg.const_phi)
    if k == "galaxy_counts":
        return (k, lo, hi) + _mass_spec(cfg)[1:]
    return (k, lo, hi)


def _support(name, old_b, new_b):
    if new_b[0] < old_b[0] - 1e-12 or new_b[1] > old_b[1] + 1e-12:
        raise Refused(f"{name}: the new bounds [{new_b[0]:g}, {new_b[1]:g}] are not inside the "
                      f"fit's [{old_b[0]:g}, {old_b[1]:g}] (outside the fit's support nothing "
                      "can be re-weighted)")


def plan(old, new):
    """The prior pieces that differ between the fit's prior `old` and `new` (PriorFiles), as a
    list of names ("zred", "logmass", "av_cap" or a parameter); Refused if the change cannot be
    re-weighted."""
    comps = []
    for sec, names in FC.SECTIONS.items():
        for name in names:
            if name in ("av_cap", "zred", "logmass"):
                continue
            po, pn = old.params[name], new.params[name]
            if po.status != pn.status:
                raise Refused(f"{name}: {po.status} in the fit, {pn.status} in the new prior")
            if po.status == "fixed":
                if not _close(po.value, pn.value):
                    raise Refused(f"{name}: fixed at {po.value:g} in the fit, {pn.value:g} in "
                                  "the new prior (the model changes, not the prior)")
                continue
            if name in ("logzsol", "logsfr_ratios"):
                if old.content[sec][name] != new.content[sec][name]:
                    raise Refused(f"{name}: its {pn.prior} prior changed (not supported)")
                continue
            so, sn = _simple_spec(old, name), _simple_spec(new, name)
            if so == sn:
                continue
            if pn.prior not in SIMPLE_KINDS:
                raise Refused(f"{name}: prior kind {pn.prior!r} not supported")
            _support(name, so[1], sn[1])
            comps.append(name)
    # redshift
    zo, zn = old.params["zred"], new.params["zred"]
    if new.z_kind == "catalog":
        src = old.zred_from or {}
        if src.get("column") != zn.column:
            raise Refused(f"zred: from catalogue column {zn.column!r} in the new prior; the fit's "
                          + (f"came from column {src['column']!r}" if src else
                             f"was {old.z_kind}"))
    elif (zo.status == "free") != (zn.status == "free"):
        raise Refused(f"zred: {old.z_kind} in the fit, {new.z_kind} in the new prior")
    elif zo.status != "free":
        if not _close(zo.value, zn.value):
            raise Refused(f"zred: fixed at {zo.value:g} in the fit, {zn.value:g} in the new prior")
    else:
        so, sn = _z_spec(old), _z_spec(new)
        if so != sn:
            if new.z_kind not in ("uniform", "number_density", "galaxy_counts"):
                raise Refused(f"zred: prior kind {new.z_kind!r} not supported")
            _support("zred", so[1:3], sn[1:3])
            comps.append("zred")
    # mass
    mo, mn = _mass_spec(old), _mass_spec(new)
    if mo != mn:
        _support("logmass", mo[3:5], mn[3:5])
        comps.append("logmass")
    # A_V cap
    if old.dust_cap() != new.dust_cap():
        comps.append("av_cap")
    return comps


# ------------------------------------------------------------------ densities
_CACHE = {}               # prior objects by spec, each built once per process


def _cached(key, make):
    if key not in _CACHE:
        _CACHE[key] = make()
    return _CACHE[key]


def mass_prior(cfg):
    """The tabulated p(log M | z) the fitter builds for this prior (build_model.build, then
    mass_and_redshift_priors.use_tabulated_mass_prior, as run_fits.py does), cached per prior spec:
    log_pdf(logm, z) is normalised over the bounds."""
    from minerva_nss.priors.mass_and_redshift_priors import TabulatedMassPrior, TopHatMassPrior, mass_prior_for
    spec = _mass_spec(cfg)
    kind, mf, fb, lo, hi, n = spec

    def make():
        if kind == "uniform":
            return TopHatMassPrior(lo, hi, n)
        shaped = mass_prior_for(lo, hi, n, mf, fb)
        return shaped if shaped is not None else TabulatedMassPrior(lo, hi, FC.CONST_PHI[mf], n,
                                                                    dz_low=0.01)
    return _cached(("mass",) + spec, make)


def z_prior(cfg):
    """The redshift prior object the fitter samples a free zred from (its .pdf)."""
    spec = _z_spec(cfg)
    kind, lo, hi = spec[:3]

    def make():
        if kind == "uniform":
            from minerva_nss.priors.mass_and_redshift_priors import UniformRedshiftPrior
            return UniformRedshiftPrior(lo, hi)
        if kind == "number_density":
            from efsps_photfit.priors import RedshiftPrior
            return RedshiftPrior(lo, hi, const_phi=cfg.const_phi)
        if kind == "galaxy_counts":
            from minerva_nss.priors.mass_and_redshift_priors import GalaxyCountsRedshiftPrior
            m_lo, m_hi = cfg.final_bounds("logmass")
            return GalaxyCountsRedshiftPrior(lo, hi, cfg.mass_function, cfg.flat_below, m_lo, m_hi,
                                             cfg.mass_grid_points)
        raise Refused(f"zred: prior kind {kind!r} not supported")
    return _cached(("z",) + spec, make)


def _log(x):
    with np.errstate(divide="ignore"):
        return np.log(x)


def log_density_simple(kind, args, lo, hi, x):
    """ln p(x) of a 1-D prior kind on [lo, hi], as a density in the stored value x (log kinds
    include the Jacobian 1 / (x ln 10)); -inf outside."""
    from scipy.special import ndtr
    x = np.asarray(x, float)
    inside = (x >= lo) & (x <= hi)
    with np.errstate(divide="ignore", invalid="ignore"):
        if kind == "uniform":
            lp = np.full(x.shape, -math.log(hi - lo))
        elif kind == "log_uniform":
            lp = -np.log(x) - math.log(math.log(hi / lo))
        elif kind == "truncnormal":
            mu, s = args
            lp = (-0.5 * ((x - mu) / s) ** 2 - math.log(s * math.sqrt(2 * math.pi))
                  - math.log(ndtr((hi - mu) / s) - ndtr((lo - mu) / s)))
        elif kind == "log_truncnormal":
            mu, s = args
            a, b = math.log10(lo), math.log10(hi)
            y = np.log10(x)
            lp = (-0.5 * ((y - mu) / s) ** 2 - math.log(s * math.sqrt(2 * math.pi))
                  - math.log(ndtr((b - mu) / s) - ndtr((a - mu) / s)) - np.log(x * math.log(10)))
        elif kind == "log_flat_gauss_tail":
            from minerva_nss.priors.apply_priors import logflat_gausstail_logpdf_np
            x0, s = args
            a, b = math.log10(lo), math.log10(hi)
            y = np.clip(np.log10(x), a, b)
            lp = logflat_gausstail_logpdf_np(y, a, b, x0, s) - np.log(x * math.log(10))
        else:
            raise Refused(f"prior kind {kind!r} not supported")
    return np.where(inside, lp, -np.inf)


def _snap(x, lo, hi):
    """Values a rounding step outside [lo, hi] (16-bit storage, float32 draws) moved onto it."""
    tol = 1e-6 * max(hi - lo, abs(hi), abs(lo))
    x = np.asarray(x, float)
    return np.where((x < lo) & (x >= lo - tol), lo, np.where((x > hi) & (x <= hi + tol), hi, x))


def _z_and_mass(draws, cfg):
    m = np.asarray(draws.column("logmass"), float)
    if draws.has("zred"):
        z = np.asarray(draws.column("zred"), float)
    else:
        z = np.full(m.size, float(cfg.params["zred"].value))
    return z, m


def log_prior_piece(cfg, piece, draws):
    """ln of one prior piece of cfg at every stored point (the pieces of plan())."""
    z, m = _z_and_mass(draws, cfg)
    if piece == "zred":
        lo, hi = cfg.final_bounds("zred")
        return _log(z_prior(cfg).pdf(_snap(z, lo, hi)))
    if piece == "logmass":
        lo, hi = cfg.final_bounds("logmass")
        return mass_prior(cfg).log_pdf(_snap(m, lo, hi), z)
    if piece == "av_cap":
        cap = cfg.dust_cap()
        if cap is None:
            return np.zeros(m.size)
        return lnw_np(np.asarray(draws.column("dust2"), float), m, cap)
    kind, (lo, hi), args = _simple_spec(cfg, piece)
    return log_density_simple(kind, args, lo, hi, _snap(draws.column(piece), lo, hi))


def log_ratio(draws, old, new, pieces=None):
    """ln(pi_new / pi_old) at every stored point, over the pieces that differ; and the number of
    points outside the old prior (density 0 there: they get ratio 0; should be none)."""
    pieces = plan(old, new) if pieces is None else pieces
    lr = np.zeros(len(draws))
    bad_old = np.zeros(len(draws), bool)
    for piece in pieces:
        lo_, ln_ = log_prior_piece(old, piece, draws), log_prior_piece(new, piece, draws)
        bad_old |= ~np.isfinite(lo_)
        with np.errstate(invalid="ignore"):
            lr += ln_ - lo_
    lr[bad_old | ~np.isfinite(lr)] = -np.inf
    return lr, int(bad_old.sum())


# ------------------------------------------------------------------ PSIS k-hat
def _gpdfit(x):
    """Generalized Pareto fit (Zhang & Stephens 2009, with the weak prior on k of Vehtari et al.)
    to positive exceedances x sorted ascending -> (k, sigma)."""
    prior_bs, prior_k = 3, 10
    n = x.size
    m_est = 30 + int(n ** 0.5)
    b = 1 - np.sqrt(m_est / (np.arange(1, m_est + 1, dtype=float) - 0.5))
    b /= prior_bs * x[int(n / 4 + 0.5) - 1]
    b += 1 / x[-1]
    k = np.log1p(-b[:, None] * x).mean(axis=1)
    len_scale = n * (np.log(-(b / k)) - k - 1)
    wts = 1 / np.exp(len_scale - len_scale[:, None]).sum(axis=1)
    real = wts >= 10 * np.finfo(float).eps
    wts, b = wts[real], b[real]
    wts /= wts.sum()
    b_post = np.sum(b * wts)
    k_post = np.log1p(-b_post * x).mean()
    sigma = -k_post / b_post
    k_post = (n * k_post + prior_k * 0.5) / (n + prior_k)
    return float(k_post), float(sigma)


def psis_khat(logw):
    """Pareto k-hat of importance weights (given as logs; -inf entries left out): the
    generalized Pareto shape of the largest M = ceil(min(N/5, 3 sqrt N)) weights above the
    (M+1)-th largest. > 0.7: the weighted estimates are unreliable. -inf when the largest
    weights are all equal (bounded weights: no tail); inf when fewer than 5 points."""
    lw = np.asarray(logw, float)
    lw = lw[np.isfinite(lw)]
    n = lw.size
    if n < 5:
        return float("inf")
    M = int(math.ceil(min(0.2 * n, 3 * math.sqrt(n))))
    x = np.sort(lw - lw.max())
    cut = max(x[-M - 1] if M + 1 <= n else x[0], math.log(np.finfo(float).tiny))
    tail = x[x > cut]
    if tail.size == 0:
        return float("-inf")
    if tail.size <= 4:
        return float("inf")
    ex = np.exp(tail) - math.exp(cut)
    return _gpdfit(np.sort(ex))[0]


# ------------------------------------------------------------------ the library entry points
def _logsumexp(a):
    a = np.asarray(a, float)
    m = np.max(a) if a.size else -np.inf
    if not np.isfinite(m):
        return -np.inf
    return float(m + np.log(np.sum(np.exp(a - m))))


def reweight_draws(draws, old_cfg, new_cfg):
    """A fit's stored posterior (posterior_store.PosteriorDraws) re-weighted from its prior
    old_cfg to new_cfg (read_prior_file.PriorFiles) -> (new weights, normalised; info dict:
    pieces, n_points, ess_store, ess, khat, dlogZ, n_zero (points the new prior excludes),
    n_outside_old). Raises Refused if the change cannot be re-weighted."""
    pieces = plan(old_cfg, new_cfg)
    if pieces:
        lr, n_out = log_ratio(draws, old_cfg, new_cfg, pieces)
    else:
        lr, n_out = None, 0
    w, info = reweight_with_log_ratio(draws, lr)
    info.update(pieces=pieces, n_outside_old=n_out)
    return w, info


def reweight_with_log_ratio(draws, lr=None):
    """The stored weights v times exp(lr) (lr: ln pi_new / pi_old per point; None: no change)
    -> (new normalised weights, info: n_points, ess_store, ess, khat, dlogZ = ln sum v r,
    n_zero)."""
    with np.errstate(divide="ignore"):
        logv = np.log(draws.weights)
    lw = logv if lr is None else logv + np.asarray(lr, float)
    dlogz = _logsumexp(lw)
    if lr is None:                                # no change: the stored weights as they are
        w = draws.weights.copy()
    elif np.isfinite(dlogz):
        w = np.exp(lw - dlogz)
        w /= w.sum()
    else:
        w = np.zeros(len(draws))
    info = {"n_points": len(draws), "ess_store": draws.ess(),
            "ess": kish_ess(w), "khat": psis_khat(lw),
            "dlogZ": dlogz, "n_zero": 0 if lr is None else int(np.sum(~np.isfinite(lr)))}
    return w, info


def summarise(draws, weights=None):
    """The numbers the table reports for a weighted posterior: ess, z and log M 16/50/84,
    redshift solutions (n_sol, [(z, weight), ...]), P(z >= 9)."""
    d = draws if weights is None else draws.with_weights(weights)
    out = {"ess": d.ess()}
    if d.weights.sum() <= 0:
        return out
    if d.has("zred"):
        out["z16"], out["z50"], out["z84"] = d.percentiles("zred")
        out["n_sol"], out["solutions"] = d.solutions()
        out["p_z_ge_9"] = d.prob("zred", Z_HIGH)
    if d.has("logmass"):
        out["logm16"], out["logm50"], out["logm84"] = d.percentiles("logmass")
    return out


# ------------------------------------------------------------------ fits on disk / in shards
def iter_fits(src, from_prior=None):
    """(stem, summary dict, stored-posterior source or None) for every fit in a folder of fits or
    a shard folder (shards.read_fits, read in place). The source is the _draws.npz if there is
    one, else the _post.h5 (format 4 holds the store). Fits with bad input are left out in both:
    a refit would end the same way. from_prior: only stems <id>_<from_prior>[_<band set>]_seed<S>."""
    from minerva_nss.production_run import shards
    # verify: a damaged copy is left out, or replaced by its intact previous entry
    fits, problems, _ = shards.read_fits(src, verify=True) if os.path.isdir(src) else ({}, [], 0)
    for name, why in problems:
        print(f"WARNING shard {name}: {why}", flush=True)
    if fits or problems:
        for stem, (e, name) in sorted(fits.items()):
            if e.get("state") != "DONE" or not _want(stem, from_prior):
                continue
            mm = e.get("m", {})
            if ".json" not in mm:
                continue
            tar = shards.paths(src, name)[0]
            try:
                js = json.loads(shards.read_member(tar, mm[".json"]))
                suf = next((s for s in ("_draws.npz", "_post.h5") if s in mm), None)
                dr = shards.read_member(tar, mm[suf]) if suf else None
            except shards.ShardError as err:
                print(f"WARNING {stem}: {err}; left out", flush=True)
                continue
            yield stem, js, dr
        return
    for f in sorted(glob.glob(os.path.join(src, "*.json"))):
        stem = os.path.basename(f)[:-5]
        if not _want(stem, from_prior):
            continue
        with open(f) as fh:
            try:
                js = json.load(fh)
            except json.JSONDecodeError:
                continue
        if not isinstance(js, dict) or "status" not in js or js["status"] == "bad_input":
            continue                     # bad input: nothing to re-weight or refit (as in shards)
        dn = next((f[:-5] + s for s in ("_draws.npz", "_post.h5") if os.path.exists(f[:-5] + s)),
                  None)
        yield stem, js, dn


def _want(stem, from_prior):
    p = parse_stem(stem)
    return p is not None and (from_prior is None or p[1] == from_prior)


def check_fit(summary, old_cfg):
    """Refuse fits whose prior cannot be evaluated as stored."""
    mp = summary.get("mass_prior", "tabulated")
    if mp != "tabulated":
        raise Refused(f"fitted with the {mp} mass prior (only the tabulated one is evaluated here)")
    fb = ((summary.get("prior") or {}).get("final_bounds") or {})
    for n, b in fb.items():
        if n in old_cfg.params and old_cfg.params[n].status == "free" and n != "logsfr_ratios":
            if not _close(b, old_cfg.final_bounds(n)):
                raise Refused(f"{n}: the fit's final bounds {b} differ from its stored prior's "
                              f"{list(old_cfg.final_bounds(n))} with this emulator")


COLUMNS = ("stem", "id", "seed", "status", "prior_old", "prior_new", "refit", "reason",
           "store_format", "n_points", "n_source", "ess_store", "ess", "ess_frac", "khat", "pieces",
           "z16", "z50", "z84", "logm16", "logm50", "logm84", "n_sol", "solutions", "p_z_ge_9",
           "z50_old", "p_z_ge_9_old", "logZ_old", "dlogZ", "logZ_new")


def reweight_fit(stem, summary, draws_src, new_cfg, min_ess_frac=MIN_ESS_FRAC, min_ess=MIN_ESS,
                 max_khat=MAX_KHAT):
    """One fit -> (table row dict, new weights or None)."""
    p = parse_stem(stem)
    row = {k: "" for k in COLUMNS}
    row.update(stem=stem, id=str(summary.get("id", p[0] if p else "")),
               seed=(summary.get("settings") or {}).get("seed", p[2] if p else ""),
               status=summary.get("status"), prior_old=p[1] if p else "",
               prior_new=prior_name(new_cfg), logZ_old=summary.get("logZ"))
    w = None
    try:
        if summary.get("status") != "ok":
            raise Refused(f"fit status {summary.get('status')}")
        if draws_src is None:
            raise Refused("no stored posterior (_post.h5 or _draws.npz)")
        try:
            old_cfg = FC.prior_file_for_fit(summary, what=stem)
        except FC.PriorFileError as e:
            raise Refused(f"the fit's prior: {e}") from None
        check_fit(summary, old_cfg)
        try:
            draws = PS.load_draws(draws_src)
        except ValueError as e:              # e.g. a format-3 _post.h5 without its _draws.npz
            raise Refused(str(e)) from None
        w, info = reweight_draws(draws, old_cfg, new_cfg)
        old = summarise(draws)
        new = summarise(draws, w)
        row.update(store_format=draws.format, n_points=info["n_points"], n_source=draws.n_source,
                   ess_store=info["ess_store"], ess=info["ess"], khat=info["khat"],
                   ess_frac=info["ess"] / info["ess_store"] if info["ess_store"] > 0 else 0.0,
                   pieces="+".join(info["pieces"]) or "none", dlogZ=info["dlogZ"],
                   z50_old=old.get("z50", ""), p_z_ge_9_old=old.get("p_z_ge_9", ""))
        if summary.get("logZ") is not None:
            row["logZ_new"] = float(summary["logZ"]) + info["dlogZ"]
        for k in ("z16", "z50", "z84", "logm16", "logm50", "logm84", "n_sol", "p_z_ge_9"):
            row[k] = new.get(k, "")
        if "solutions" in new:
            row["solutions"] = ";".join(f"{z:.4f}:{p:.4f}" for z, p in new["solutions"])
        why = []
        if not row["ess_frac"] >= min_ess_frac:
            why.append(f"ESS after / before {row['ess_frac']:.2f} < {min_ess_frac:g}")
        if min_ess > 0 and not info["ess"] >= min_ess:
            why.append(f"ESS {info['ess']:.0f} < {min_ess:g}")
        if info["khat"] > max_khat:
            why.append(f"k-hat {info['khat']:.2f} > {max_khat:g}")
        row["refit"] = bool(why)
        row["reason"] = "; ".join(why)
    except Refused as e:
        row["refit"], row["reason"] = True, f"refused: {e}"
        w = None
    return row, w


def prior_name(cfg):
    return prior_name_of(cfg.path) if cfg.path else "stored_prior"


def refit_line(summary, new_cfg):
    """CATALOG ID PRIOR SEED, as in blanca/runs/*/*_tasks.txt."""
    seed = (summary.get("settings") or {}).get("seed")
    return f"{os.path.basename(str(summary.get('catalog')))} {summary.get('id')} {prior_name(new_cfg)} {seed}"


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.6g}"
    return v


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", help="a folder of fits (<id>_<tag>.json + _post.h5 or _draws.npz) or a "
                    "shard folder")
    ap.add_argument("--prior", required=True, help="the new prior file (prior_files/priors_<name>.toml)")
    ap.add_argument("--from-prior", default=None,
                    help="only fits of this prior tag (stems <id>_<TAG>[_<BANDSET>]_seed<S>)")
    ap.add_argument("--out-csv", default=None, help="the table (default reweight_<new prior>.csv "
                                                    "in the current folder)")
    ap.add_argument("--refit-list", default=None, help="the refit task list (default "
                                                       "refit_<new prior>.txt next to the table)")
    ap.add_argument("--write-weights", default=None, metavar="DIR",
                    help="also write DIR/<stem>_<new prior>_weights.npz: the new log weights")
    ap.add_argument("--min-ess-frac", type=float, default=MIN_ESS_FRAC,
                    help=f"refit if ESS after / ESS before re-weighting is below this (default "
                         f"{MIN_ESS_FRAC:g}: below it, re-weighted fits differ from direct fits "
                         f"more than two seeds do)")
    ap.add_argument("--min-ess", type=float, default=MIN_ESS,
                    help="also refit below this Kish ESS of the new weights (default 0: off)")
    ap.add_argument("--max-khat", type=float, default=MAX_KHAT,
                    help="also refit above this PSIS k-hat (default: off; 0.7 is the usual cut)")
    a = ap.parse_args(argv)
    try:
        new_cfg = FC.load(a.prior)
    except FC.PriorFileError as e:
        raise SystemExit(f"REFUSED prior file: {e}")
    name = prior_name(new_cfg)
    out_csv = a.out_csv or f"reweight_{name}.csv"
    refit = a.refit_list or os.path.join(os.path.dirname(os.path.abspath(out_csv)), f"refit_{name}.txt")
    if a.write_weights:
        os.makedirs(a.write_weights, exist_ok=True)
    rows, lines = [], []
    for stem, js, dsrc in iter_fits(a.results, a.from_prior):
        row, w = reweight_fit(stem, js, dsrc, new_cfg, a.min_ess_frac, a.min_ess, a.max_khat)
        rows.append(row)
        if row["refit"]:
            lines.append(refit_line(js, new_cfg))
        if a.write_weights and w is not None:
            with np.errstate(divide="ignore"):
                np.savez_compressed(os.path.join(a.write_weights, f"{stem}_{name}_weights.npz"),
                                    logw=np.log(w).astype(np.float32), prior=name,
                                    prior_sha256=new_cfg.sha256)
    with open(out_csv, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=COLUMNS)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: _fmt(v) for k, v in r.items()})
    with open(refit, "w") as fh:
        fh.write("".join(x + "\n" for x in lines))
    n_ref = sum(bool(r["refit"]) for r in rows)
    n_refused = sum(str(r["reason"]).startswith("refused") for r in rows)
    print(f"{len(rows)} fits re-weighted to {name}: {len(rows) - n_ref} trusted, {n_ref} to refit "
          f"({n_refused} refused) -> {out_csv}, {refit}")
    return rows


if __name__ == "__main__":
    main()
