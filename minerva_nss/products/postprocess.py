"""Per-galaxy postprocessing of an NSS fit, run at the end of the fit (run_fits.py) while the
model is in memory. Writes ONE file, <id>_<tag>_post.h5, with the products the dynesty +
Parrot pipeline made in three files (postprocess_parrot.py: perc, unw, spec), and with the
same definitions wherever the model allows. make_catalog.py gathers these files into
the collected HDF5 files and the FITS catalogue.

What is computed, and from what
  - Percentiles (0.1, 2.3, 15.9, 50, 84.1, 97.7, 99.9; postprocess_parrot.percents) from
    the FULL weighted NSS posterior, not a resample, with utils.weighted_percentiles (efsps-
    photfit's convention: midpoint CDF, linear interpolation). The fit summary uses the same
    function, so the 50th matches its median exactly.
  - Every sample has all 26 parameters, logmass included: with mass integrated out of the
    likelihood, run_fits draws one logmass per sample from its posterior given the other 25
    (MassMarginal.sample_logmass).
  - loglike: the photometric log-likelihood of each sample AT ITS OWN MASS, i.e.
    efsps-photfit's FitModel.loglike(theta) (observed error + 5% floor + emulator error).
    The fit's own logl is the likelihood with mass integrated out (and the dust prior
    factor), which is not the likelihood of a draw. No priors are included.
  - Best fit: the sample with the largest loglike (the dynesty pipeline's chain_ml was the
    last, i.e. highest-likelihood, dynesty sample). chi2 at it uses the same variance as
    the likelihood (the dynesty pipeline clipped errors at 5% instead).
  - SFH (efsps-photfit sfh.py; 10 bins, Planck18): formed mass per bin, SFR averaged over
    the last 10, 30 and 100 Myr (exact overlap of the step SFH with [0, T]; the dynesty
    pipeline averaged a 2 Myr grid), formed-mass-weighted age (Gyr, bin midpoints, as
    postprocess_parrot.get_mwa), surviving stellar mass (efsps-photfit survival.py, with the
    Chabrier table SURV_TABLE: the emulator's training library is Chabrier)
    and sSFR = SFR / surviving mass (1/yr, as postprocess_parrot).
  - SFH(t) percentiles on postprocess_parrot's grid: 100 points log-spaced from 10 yr to
    the oldest bin edge of any sample (agebins_max = log10 of that, in yr), SFR of the bin
    containing t, 0 at and beyond the sample's oldest edge (postprocess_parrot set the last
    grid point to 0 and NaN -> 0 before taking percentiles; same result).
  - Cumulative formed-mass history on the same grid (in place of postprocess_parrot's
    mformed_t, the formed mass of the bin containing t): the mass formed before each
    lookback time t, exact from the step SFH, in Msun and as a fraction of the sample's
    total formed mass. Not surviving mass.
  - Model photometry (observed bands, magnified, maggies) for every sample, from the fit's
    own network, and its weighted percentiles.
  - The stored posterior (posterior_store.py: 2,000 weighted rows of the fit's samples, made by
    run_fits.py) goes into the file, with each row's surviving mass, mwa, SFRs and loglike.
  - K = 1000 equal-weight draws: rows of the stored posterior (systematic resampling,
    posterior_store.PosteriorDraws.equal_weight_rows, seeded by the fit seed); the file keeps
    their row numbers only. posterior_store.read_draws gives them with every parameter and the
    derived quantities; per-bin SFRs and bin edges follow from them (sfh_bins_from_chains).
  - NOT HERE: spectra and rest-frame colours. They need E-FSPS SpecModel with the stellar
    library and are added afterwards by generate_spectra.py, a separate restartable pass.
    Until then the file says so in attrs["spectra"], and in the catalogue those columns are
    NaN for the galaxy (make_catalog.py lists it in missing_spectra.txt).

Output layout (<id>_<tag>_post.h5, FORMAT_VERSION 4, HDF5 1.10 file format; percentile axis
last):
  attrs: id, tag, ra, dec, z_spec, z_catalog, mu, logZ, logZ_err, ess, n_samples,
         n_samples_dropped, percents, spectra, format_version, products_from ("full
         posterior", or "stored posterior" for a file regenerated from it), created_utc,
         surviving_mass_table
  percentiles/<param>     (7,) f4  each of the 26 free parameters (efsps names), plus
                                    log_fagn, log_agn_tau, log_duste_gamma (log10 of the
                                    linear parameters), total_mass (= logmass, formed)
  percentiles/stellar_mass (7,) f4  log10 surviving mass
  percentiles/mwa          (7,) f4  Gyr
  percentiles/sfr, ssfr    (3, 7) f4  rows 10, 30, 100 Myr; Msun/yr and 1/yr
  percentiles/sfh          (100, 7) f4  Msun/yr on sfh_grid
  percentiles/mformed_cum  (100, 7) f4  Msun formed before each sfh_grid lookback time
  percentiles/mformed_cum_frac (100, 7) f4  the same as a fraction of the total formed mass
  sfh_grid (100,) lookback yr; attrs agebins_max (log10 yr)
  model_flux_percentiles (nb, 7) f4 maggies
  posterior/  the stored posterior (posterior_store.write_store_h5; read it with
              posterior_store.load_draws): q (2000, 26) uint16 with lo, hi, log_scale; logl,
              logw f4; derived_q (2000, 5) uint16 with derived_lo, derived_hi,
              derived_log_scale (stellar_mass, mwa, sfr_10myr, sfr_30myr, sfr_100myr);
              loglike f4; attrs format, names, beta, n_source, seed, logZ, logZ_err, decode
  draws/rows (K,) uint16  the stored posterior's rows of the K equal-weight draws, sorted
  bestfit: theta (26,), attrs param names, loglike, chi2, nbands, zred;
           model_flux (nb,), stellar_mass, mwa, sfr (3,), ssfr (3,)
  obs: bands (nb,) strings, flux, err (maggies; NaN = not used), valid (nb,) int8, attrs mu
  fit: attrs summary_json (the fit's summary, without its percentiles),
       provenance (JSON: the fit's provenance, provenance.py; a fresh one if the summary has
       none), postprocess_provenance (JSON: of the process that wrote this file)
Files of FORMAT_VERSION 3 (before the stored posterior moved in) had float64 percentiles and
1,000 draws with every column in draws/; posterior_store.read_draws reads both.

    from minerva_nss.products.postprocess import postprocess
    postprocess(model, phot, theta, w, summary, out_path, seed, store)

Standalone, from a fit's full sample file (<id>_<tag>.npz, run_fits.py without --no-full-npz):
    python -m minerva_nss.products.postprocess --catalog CAT --id ID --npz RUN/ID_TAG.npz [--json RUN/ID_TAG.json]
The model is rebuilt with the prior stored in the fit's json (read_prior_file.prior_file_for_fit); a
fit made before prior files existed stores none and needs --priors FILE. The stored posterior is
built again from the samples, as the fit built it (same seed: the same rows).

Regenerated from the stored posterior alone (no catalogue, no full sample file), e.g. after a
definition here changed:
    python -m minerva_nss.products.postprocess --regenerate RUN/ID_TAG_post.h5 [--out NEW_post.h5]
Every product is recomputed from the 2,000 weighted rows of the file's own posterior, with the
model rebuilt from the prior and photometry stored in the file; attrs products_from says
"stored posterior". The posterior, the draws' rows and so the spectra stay the same. The
percentiles then come from 2,000 rows instead of the fit's full posterior: on 7 fits across z
the 16th/50th/84th move by a median 0.6-0.9% of their 16-84 width (at most 13%), the 2.3rd and
97.7th by up to ~70%.
"""
import argparse
import json
import os
import time
from datetime import datetime, timezone

import numpy as np

from minerva_nss.utils import add_efsps_to_path   # noqa: E402
add_efsps_to_path()
from efsps_photfit.sfh import agebins_batch, mass_fractions   # noqa: E402
from efsps_photfit.survival import SurvivingFraction           # noqa: E402
from minerva_nss import provenance as prov                                  # noqa: E402
from minerva_nss.products import posterior_store                           # noqa: E402
from minerva_nss.products.posterior_store import LOG_OF                    # noqa: E402
from minerva_nss.utils import DATA_DIR, WEIGHT_KEEP, store_log_columns, weighted_percentiles   # noqa: E402

FORMAT_VERSION = 4              # raise on a layout/definition change: pipeline_status redoes others
#: Surviving-mass table: Chabrier (make_inputs/build_survival_table.py), because the stellar library
#: the w256 emulator was trained on is Chabrier (imf_type 1). efsps-photfit's own table is Kroupa,
#: which gives 0.003-0.017 dex more surviving mass.
SURV_TABLE = os.path.join(DATA_DIR, "surviving_fraction_mist_chabrier.npz")
PERCENTS = np.array([0.1, 2.3, 15.9, 50, 84.1, 97.7, 99.9])     # postprocess_parrot.percents
N_DRAWS = 1000                                                 # postprocess_parrot.nsamp
SFR_TIMES_YR = np.array([1e7, 3e7, 1e8])                        # 10, 30, 100 Myr
SFH_TBINS = 100                                                # postprocess_parrot tbins
CHUNK = 5000              # rows per block: bounds memory, changes no number (~1-2 s per fit either way)
#: the draws' random stream: numpy Generator seeded from (fit seed, this offset)
DRAWS_SEED_OFFSET = 20261113
FROM_FULL, FROM_STORE = "full posterior", "stored posterior"     # attrs products_from
#: HDF5 1.10 file format: smaller object headers than the oldest one; any HDF5 since 2017 reads it
LIBVER = ("v110", "v110")
SPECTRA_STATUS = "not computed yet: generate_spectra.py adds the spectra and rest-frame colours"

_SURV = None


def surviving_fraction():
    global _SURV
    if _SURV is None:
        _SURV = SurvivingFraction(SURV_TABLE)
    return _SURV


# ------------------------------------------------------------------ derived quantities
def sfh_quantities(values, n):
    """Per sample: SFH bin edges, per-bin SFR, SFRs over SFR_TIMES_YR, mwa, surviving mass.
    values = FitModel.values(theta) (fixed parameters broadcast)."""
    z = np.broadcast_to(np.asarray(values["zred"], float), (n,))
    lm = np.broadcast_to(np.asarray(values["logmass"], float), (n,))
    lz = np.broadcast_to(np.asarray(values["logzsol"], float), (n,))
    ratios = np.stack([np.broadcast_to(np.asarray(values[f"logsfr_ratios_{i}"], float), (n,))
                       for i in range(1, 10)], axis=1)
    ab = agebins_batch(z)
    t0, t1 = 10.0 ** ab[..., 0], 10.0 ** ab[..., 1]
    dt = t1 - t0
    frac = mass_fractions(ratios, dt)
    mass_bins = frac * (10.0 ** lm)[:, None]
    sfr_bins = mass_bins / dt
    sfr = np.stack([(sfr_bins * np.clip(np.minimum(t1, T) - t0, 0.0, None)).sum(axis=1) / T
                    for T in SFR_TIMES_YR], axis=1)
    mwa = (frac * 0.5 * (t0 + t1)).sum(axis=1) / 1e9
    ms = surviving_fraction().surviving_mass(mass_bins, lz, t0, t1)
    return dict(t0=t0, t1=t1, agebins=ab, sfr_bins=sfr_bins, sfr=sfr, mwa=mwa,
                stellar_mass=np.log10(ms), ssfr=sfr / ms[:, None])


def sfh_bins_from_chains(chains, labels):
    """Per-bin SFRs and bin edges of collected draws (chains_<prior>.h5), which store zred,
    total_mass (formed) and logsfr_ratios_1-9 but not the bins themselves.
    chains (..., n_col), labels (n_col,) str or bytes -> (sfr_bins (..., 10) Msun/yr,
    agebins (..., 10, 2) log10 lookback yr), as draws/sfr_bins and draws/agebins in the
    per-galaxy files (same arithmetic; float32 inputs, so equal to ~1e-6 relative)."""
    labels = [x.decode() if isinstance(x, bytes) else str(x) for x in labels]
    c = np.asarray(chains, float)
    shape = c.shape[:-1]
    c = c.reshape(-1, c.shape[-1])
    z, lm = c[:, labels.index("zred")], c[:, labels.index("total_mass")]
    ratios = np.stack([c[:, labels.index(f"logsfr_ratios_{i}")] for i in range(1, 10)], axis=1)
    ab = agebins_batch(z)
    dt = 10.0 ** ab[..., 1] - 10.0 ** ab[..., 0]
    sfr_bins = mass_fractions(ratios, dt) * (10.0 ** lm)[:, None] / dt
    return sfr_bins.reshape(shape + (10,)), ab.reshape(shape + (10, 2))


def mass_formed_on_grid(t0, t1, sfr_bins, grid):
    """Cumulative formed mass: the mass formed BEFORE each lookback time t (i.e. already in
    place at t), exactly, from the step SFH: sum_k SFR_k x max(0, t1_k - max(t, t0_k)).
    Equals the total formed mass at t <= t0 of the youngest bin, 0 at and beyond the
    oldest edge. (N bins) x (G grid) -> (N, G) Msun."""
    out = np.zeros((t0.shape[0], grid.size))
    for k in range(t0.shape[1]):
        out += sfr_bins[:, k:k + 1] * np.clip(
            t1[:, k:k + 1] - np.maximum(grid[None, :], t0[:, k:k + 1]), 0.0, None)
    return out


def sfh_on_grid(t0, t1, sfr_bins, grid):
    """SFR of the bin containing each lookback time in grid; 0 at and beyond the oldest
    edge (postprocess_parrot.stepInterp, with its NaN -> 0; its last grid point, set to 0
    there, is the oldest edge of any sample, so it is 0 here too)."""
    out = np.zeros((t0.shape[0], grid.size))
    for k in range(t0.shape[1]):
        inside = (grid[None, :] >= t0[:, k:k + 1]) & (grid[None, :] < t1[:, k:k + 1])
        out = np.where(inside, sfr_bins[:, k:k + 1], out)
    return out


def model_photometry(model, theta):
    """Model fluxes (magnified maggies, all bands) and FitModel.loglike, from one network
    pass, in blocks. loglike is computed exactly as efsps_photfit.model.FitModel.loglike."""
    fm, ll = [], []
    v = model.valid
    for i in range(0, theta.shape[0], CHUNK):
        f_mod, sig, _ = model.model_fluxes(theta[i:i + CHUNK])
        var = model._var_obs[None, :] + sig[:, v] ** 2
        r2 = (model._fv[None, :] - f_mod[:, v]) ** 2 / var
        ll.append(-0.5 * np.sum(r2 + np.log(2.0 * np.pi * var), axis=1))
        fm.append(f_mod)
    return np.concatenate(fm), np.concatenate(ll)


def chi2_at(model, theta_row):
    f_mod, sig, _ = model.model_fluxes(theta_row[None, :])
    v = model.valid
    var = model._var_obs + sig[0, v] ** 2
    return float(np.sum((model._fv - f_mod[0, v]) ** 2 / var))


def _meta_float(meta, key):
    try:
        v = float(meta.get(key, np.nan))
    except (TypeError, ValueError):
        return np.nan
    return v


# ------------------------------------------------------------------ computing the products
def kept_samples(model, theta, w):
    """The samples with weight above WEIGHT_KEEP x the largest, their normalised weights, the
    keep mask and their rows in the fit's sample list."""
    theta = np.asarray(theta, float)
    w = np.asarray(w, float)
    if theta.shape[0] != w.size or theta.shape[1] != model.n_dim:
        raise ValueError(f"theta {theta.shape} and w {w.shape} do not match the model "
                         f"({model.n_dim} free parameters).")
    keep = w > WEIGHT_KEEP * w.max()
    idx_kept = np.flatnonzero(keep)
    return theta[keep], w[keep] / w[keep].sum(), keep, idx_kept


def derived_quantities(model, theta):
    """sfh_quantities of every sample, in blocks: the surviving-mass lookup is
    (25 Z x rows x 10 bins)."""
    n = theta.shape[0]
    parts = []
    for a in range(0, n, CHUNK):
        b = min(a + CHUNK, n)
        parts.append(sfh_quantities(model.values(theta[a:b]), b - a))
    return {k: np.concatenate([p_[k] for p_ in parts]) for k in parts[0]}


def parameter_percentiles(model, theta, w, q):
    """Weighted percentiles of every free parameter, the log10 of the linear ones, total_mass,
    stellar_mass, mwa, sfr and ssfr (3, 7), and zred for a fixed-redshift fit."""
    perc = {}
    for i, name in enumerate(model.free):
        perc[name] = weighted_percentiles(theta[:, i], w, PERCENTS)
    for lname, lin in LOG_OF.items():
        if lin in model.col:
            perc[lname] = weighted_percentiles(np.log10(theta[:, model.col[lin]]), w, PERCENTS)
    perc["total_mass"] = perc["logmass"]
    perc["stellar_mass"] = weighted_percentiles(q["stellar_mass"], w, PERCENTS)
    perc["mwa"] = weighted_percentiles(q["mwa"], w, PERCENTS)
    perc["sfr"] = weighted_percentiles(q["sfr"], w, PERCENTS)
    perc["ssfr"] = weighted_percentiles(q["ssfr"], w, PERCENTS)
    if "zred" not in model.col:
        perc["zred"] = np.full(PERCENTS.size, float(model.fixed["zred"]))
    return perc


def sfh_grid_percentiles(q, w):
    """SFH(t) and the formed mass before t on postprocess_parrot's grid (SFH_TBINS points
    log-spaced from 10 yr to the oldest bin edge of any sample): the grid, agebins_max and
    the percentiles of sfh, mformed_cum and mformed_cum_frac (SFH_TBINS, 7)."""
    agebins_max = float(np.log10(q["t1"].max()))
    grid = np.logspace(1.0, agebins_max, SFH_TBINS)
    grid[-1] = q["t1"].max()                                   # exactly the oldest edge
    sfh_perc = np.empty((SFH_TBINS, PERCENTS.size))
    mf_perc = np.empty((SFH_TBINS, PERCENTS.size))
    mfrac_perc = np.empty((SFH_TBINS, PERCENTS.size))
    m_tot = (q["sfr_bins"] * (q["t1"] - q["t0"])).sum(axis=1)  # formed mass of each sample
    for a in range(0, SFH_TBINS, 25):                          # columns in blocks: memory
        b = min(a + 25, SFH_TBINS)
        sfh_perc[a:b] = weighted_percentiles(
            sfh_on_grid(q["t0"], q["t1"], q["sfr_bins"], grid[a:b]), w, PERCENTS)
        mf = mass_formed_on_grid(q["t0"], q["t1"], q["sfr_bins"], grid[a:b])
        mf_perc[a:b] = weighted_percentiles(mf, w, PERCENTS)
        mfrac_perc[a:b] = weighted_percentiles(mf / m_tot[:, None], w, PERCENTS)
    return grid, agebins_max, {"sfh": sfh_perc, "mformed_cum": mf_perc,
                               "mformed_cum_frac": mfrac_perc}


def store_products(model, store, seed, n_draws=N_DRAWS):
    """The stored posterior's part of the file: the store, each row's derived quantities and
    loglike (from its quantised values, so a file regenerated from the store gets the same
    numbers), and the rows of the n_draws equal-weight draws."""
    d = posterior_store.load_draws(dict(store))
    if list(d.names) != list(model.free):
        raise ValueError(f"stored posterior columns {d.names} differ from the model's {model.free}")
    q = derived_quantities(model, d.values)
    _, loglike = model_photometry(model, d.values)
    derived = {"stellar_mass": q["stellar_mass"], "mwa": q["mwa"],
               **{k: q["sfr"][:, i] for i, k in enumerate(posterior_store.SFR_KEYS)}}
    rows = d.equal_weight_rows(n_draws, seed=[int(seed), DRAWS_SEED_OFFSET])
    if len(d) > np.iinfo(np.uint16).max + 1:
        raise ValueError(f"{len(d)} stored rows: draws/rows (uint16) holds at most 65,536")
    return dict(store=store, derived=derived, loglike=loglike, rows=rows)


def compute_products(model, theta, w):
    """Every product of the weighted posterior, as a dict for write_post."""
    theta, w, keep, idx_kept = kept_samples(model, theta, w)
    q = derived_quantities(model, theta)
    f_mod, loglike = model_photometry(model, theta)
    perc = parameter_percentiles(model, theta, w, q)
    grid, agebins_max, sfh_perc = sfh_grid_percentiles(q, w)
    perc.update(sfh_perc)
    # best fit: the sample with the largest likelihood at its own mass
    ib = int(np.argmax(loglike))
    best = theta[ib]
    return dict(theta=theta, w=w, n=theta.shape[0], n_dropped=int(keep.size - theta.shape[0]),
                idx_kept=idx_kept, q=q, f_mod=f_mod, loglike=loglike, perc=perc,
                grid=grid, agebins_max=agebins_max,
                flux_perc=weighted_percentiles(f_mod, w, PERCENTS),          # (nb, 7)
                ib=ib, best=best, chi2=chi2_at(model, best),
                zred_best=float(np.broadcast_to(np.asarray(model.values(best)["zred"], float),
                                                (1,))[0]))


# ------------------------------------------------------------------ writing the file
def fit_records(phot, summary):
    """The fit's summary (without its percentiles, with this code's version), the fit's
    provenance (a fresh one if it has none) and this process's provenance."""
    s = {k: v for k, v in summary.items() if k != "percentiles"}
    s["postprocess_code"] = prov.code_version()
    pp_prov = prov.provenance(catalog=(phot.meta or {}).get("source"),
                              emulator=summary.get("emulator"))
    return s, summary.get("provenance") or pp_prov, pp_prov


def _write_attrs(f, pr, phot, summary, products_from):
    meta = phot.meta or {}
    zs = _meta_float(meta, "z_spec")
    f.attrs.update({
        "id": str(phot.id), "tag": str(summary.get("tag", "")),
        "ra": _meta_float(meta, "ra"), "dec": _meta_float(meta, "dec"),
        "z_spec": zs if (np.isfinite(zs) and zs > 0) else np.nan,
        "z_catalog": np.nan if phot.z_catalog is None else float(phot.z_catalog),
        "mu": float(phot.mu),
        "logZ": float(summary.get("logZ", np.nan)),
        "logZ_err": float(summary.get("logZ_err", np.nan)),
        "ess": float(1.0 / np.sum(pr["w"] ** 2)), "n_samples": pr["n"],
        "n_samples_dropped": pr["n_dropped"],
        "percents": PERCENTS, "spectra": SPECTRA_STATUS,
        "format_version": FORMAT_VERSION, "products_from": products_from,
        "surviving_mass_table": json.dumps({"file": os.path.basename(SURV_TABLE),
                                            **json.loads(str(np.load(SURV_TABLE)["meta"]))}),
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})


def _write_percentiles(f, pr):
    g = f.create_group("percentiles")
    for k, v in pr["perc"].items():
        g.create_dataset(k, data=np.asarray(v, np.float32))
    f.create_dataset("sfh_grid", data=pr["grid"])
    f["sfh_grid"].attrs["agebins_max"] = pr["agebins_max"]
    f["sfh_grid"].attrs["units"] = "lookback time, yr"
    f.create_dataset("model_flux_percentiles", data=np.asarray(pr["flux_perc"], np.float32))


def _write_posterior(f, sp, summary):
    posterior_store.write_store_h5(f.create_group(posterior_store.H5_GROUP), sp["store"],
                                   logZ=summary.get("logZ"), logZ_err=summary.get("logZ_err"),
                                   derived=sp["derived"], loglike=sp["loglike"])


def _write_draws(f, sp, seed):
    d = f.create_group("draws")
    d.create_dataset("rows", data=sp["rows"].astype(np.uint16), compression="gzip", shuffle=True)
    d.attrs["meaning"] = (f"{sp['rows'].size} equal-weight draws: rows of posterior/ (sorted; a row "
                          "can repeat), picked by systematic resampling of its weights "
                          f"(posterior_store.PosteriorDraws.equal_weight_rows, seed [{int(seed)}, "
                          f"{DRAWS_SEED_OFFSET}]). posterior_store.read_draws gives their values.")


def _write_bestfit(f, pr, model):
    ib, q = pr["ib"], pr["q"]
    b = f.create_group("bestfit")
    b.create_dataset("theta", data=pr["best"])
    b.attrs["names"] = json.dumps(list(model.free))
    b.attrs.update({"loglike": float(pr["loglike"][ib]), "chi2": pr["chi2"],
                    "nbands": int(model.valid.sum()), "zred": pr["zred_best"]})
    b.create_dataset("model_flux", data=pr["f_mod"][ib])
    for k in ("stellar_mass", "mwa"):
        b.attrs[k] = float(q[k][ib])
    b.create_dataset("sfr", data=q["sfr"][ib])
    b.create_dataset("ssfr", data=q["ssfr"][ib])


def _write_obs(f, model, phot):
    import h5py
    o = f.create_group("obs")
    o.create_dataset("bands", data=np.array(phot.bands, dtype=h5py.string_dtype()))
    o.create_dataset("flux", data=np.where(model.valid, phot.flux, np.nan))
    o.create_dataset("err", data=np.where(model.valid, phot.err, np.nan))
    o.create_dataset("valid", data=model.valid.astype(np.int8))
    o.attrs["mu"] = float(phot.mu)
    o.attrs["units"] = "maggies (observed, i.e. magnified); model fluxes include mu"


def _write_fit_records(f, records):
    s, fit_prov, pp_prov = records
    fg = f.create_group("fit")
    fg.attrs["summary_json"] = json.dumps(s, default=str)
    fg.attrs["provenance"] = json.dumps(prov.finite_or_none(fit_prov), default=str)
    fg.attrs["postprocess_provenance"] = json.dumps(prov.finite_or_none(pp_prov), default=str)


def write_post(out_path, pr, sp, model, phot, summary, records, seed, products_from=FROM_FULL):
    """Write the products (pr: compute_products, sp: store_products) to out_path atomically: a
    temporary file, fsync, then rename; never leaves a partial file. Returns the write, fsync
    and rename times (s) and the stored posterior's bytes in the file."""
    import h5py
    tmp = f"{out_path}.tmp.{os.getpid()}"
    written = False
    t_write = time.time()
    try:
        with h5py.File(tmp, "w", libver=LIBVER) as f:
            _write_attrs(f, pr, phot, summary, products_from)
            _write_percentiles(f, pr)
            _write_posterior(f, sp, summary)
            _write_draws(f, sp, seed)
            _write_bestfit(f, pr, model)
            _write_obs(f, model, phot)
            _write_fit_records(f, records)
            store_bytes = posterior_store.storage_bytes(f[posterior_store.H5_GROUP])
        t_fsync = time.time()
        prov.fsync_path(tmp)                                    # on disk before it becomes real
        t_replace = time.time()
        os.replace(tmp, out_path)
        written = True
    finally:
        if not written and os.path.exists(tmp):
            os.remove(tmp)
    return {"write_s": t_fsync - t_write, "fsync_s": t_replace - t_fsync,
            "replace_s": time.time() - t_replace, "store_bytes": store_bytes}


# ------------------------------------------------------------------ main entry
def postprocess(model, phot, theta, w, summary, out_path, seed, store, n_draws=N_DRAWS,
                products_from=FROM_FULL):
    """Compute every product from the weighted posterior (theta (N, n_dim) with model.free
    columns, w (N,) weights), put the stored posterior `store` (posterior_store.build_store,
    from the same samples) in the file with its draws, and write out_path atomically. Returns
    a small dict of timings and headline numbers."""
    t_start = time.time()
    pr = compute_products(model, theta, w)
    sp = store_products(model, store, seed, n_draws)
    records = fit_records(phot, summary)
    compute_s = time.time() - t_start
    times = write_post(out_path, pr, sp, model, phot, summary, records, seed, products_from)
    return {"postprocess_s": time.time() - t_start, "compute_s": compute_s, **times,
            "n_samples": pr["n"], "bestfit_loglike": float(pr["loglike"][pr["ib"]]),
            "chi2_bestfit": pr["chi2"], "file": os.path.basename(out_path)}


#: WFC3/UVIS columns (MINERVA's "u" names) that the photometry reader of fits made before band
#: sets did not read
UVIS_UNREAD_BEFORE_BAND_SETS = ("f275wu", "f336wu")


def fit_bands(catalog, photometry):
    """(band set, bands) to read a fit's photometry as the fit read it, from its json's
    "photometry" block: its band set (bands None: all of them); for a json from before band sets,
    bb_mb_miri or bb_mb by its include_miri, with exactly the bands the reader of then read (the
    band set's bands of the catalogue less the UVIS "u" columns), masked ones included."""
    if photometry.get("band_set"):
        return photometry["band_set"], None
    from minerva_nss.fit.read_photometry import catalog_filters
    band_set = "bb_mb_miri" if photometry.get("include_miri") else "bb_mb"
    return band_set, [f["emulator_band"] for f in catalog_filters(catalog, band_set)[0]
                      if f["column"] not in UVIS_UNREAD_BEFORE_BAND_SETS]


# ------------------------------------------------------------------ regeneration from the file
#: what generate_spectra.py added, carried over to a regenerated file whose draws are the same
SPECTRA_PARTS = ("spectra", "draws/rest_mags")


def photometry_from_file(f):
    """The fitted photometry as efsps_photfit.catalog.Photometry, from a _post.h5's obs and attrs
    (bands the fit did not use are NaN there, as in the fit's model)."""
    from efsps_photfit.catalog import Photometry
    a, o = f.attrs, f["obs"]
    bands = [x.decode() if isinstance(x, bytes) else str(x) for x in o["bands"][()]]
    zc = float(a["z_catalog"])
    return Photometry(str(a["id"]), bands, o["flux"][()].astype(float), o["err"][()].astype(float),
                      float(o.attrs["mu"]), None if not np.isfinite(zc) else zc,
                      {"ra": float(a["ra"]), "dec": float(a["dec"]), "z_spec": float(a["z_spec"])})


def regenerate(path, out=None, priors=None, draws=None):
    """Rewrite a _post.h5 (format 4) from its own stored posterior, photometry and prior: every
    product recomputed by this code (products_from "stored posterior"); the posterior is copied
    as it is, and the spectra are kept when the draws' rows come out the same (they do unless
    N_DRAWS or the draws' rule changed). A format-3 file stores its posterior in _draws.npz:
    pass that file (format weighted_store_v1) as draws. out: default path itself, replaced
    atomically. Returns postprocess's dict."""
    import h5py
    from minerva_nss.fit.build_model import build
    from minerva_nss.priors import read_prior_file
    with h5py.File(path, "r") as f:
        summary = json.loads(f["fit"].attrs["summary_json"])
        summary["provenance"] = json.loads(f["fit"].attrs["provenance"])
        phot = photometry_from_file(f)
        if draws is None:
            if posterior_store.H5_GROUP not in f:
                raise ValueError(f"{path}: no stored posterior in the file (format "
                                 f"{f.attrs.get('format_version')}); pass its _draws.npz")
            store = posterior_store.store_arrays_h5(f[posterior_store.H5_GROUP])
        else:
            with np.load(draws) as z:
                store = {k: z[k] for k in z.files}
            if str(np.asarray(store.get("format", "")).item() or "") != posterior_store.FORMAT:
                raise ValueError(f"{draws}: not a stored posterior of format {posterior_store.FORMAT}")
        old_rows = f["draws/rows"][()] if "draws/rows" in f else None
    cfg = read_prior_file.prior_file_for_fit(summary, priors, what=path)
    model = build(phot, priors=cfg)
    d = posterior_store.load_draws(dict(store))
    seed = int(store["seed"])
    out = out or path
    tmp_out = f"{out}.regen.{os.getpid()}"
    try:
        r = postprocess(model, phot, d.values, d.weights, summary, tmp_out, seed,
                        {k: v for k, v in store.items() if k not in ("logZ", "logZ_err")},
                        products_from=FROM_STORE)
        with h5py.File(tmp_out, "r+", libver=LIBVER) as g:
            same = old_rows is not None and np.array_equal(g["draws/rows"][()], old_rows)
            if same:
                with h5py.File(path, "r") as f:
                    for k in SPECTRA_PARTS:
                        if k in f:
                            f.copy(f[k], g[os.path.dirname(k) or "/"], name=os.path.basename(k))
                    for k in f["percentiles"]:
                        if k.startswith("rest_"):
                            f.copy(f[f"percentiles/{k}"], g["percentiles"], name=k)
                    g.attrs["spectra"] = f.attrs["spectra"]
            r["spectra_kept"] = bool(same)
        prov.fsync_path(tmp_out)
        os.replace(tmp_out, out)
    finally:
        if os.path.exists(tmp_out):
            os.remove(tmp_out)
    r["file"] = os.path.basename(out)
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--regenerate", metavar="POST_H5", default=None,
                   help="rewrite this _post.h5 from its own stored posterior (no catalogue or "
                        "sample file needed); --out for a new file, --draws for a format-3 file")
    p.add_argument("--draws", default=None, help="--regenerate of a format-3 file: its _draws.npz")
    p.add_argument("--catalog")
    p.add_argument("--id")
    p.add_argument("--npz", help="the fit's full sample file <id>_<tag>.npz")
    p.add_argument("--json", default=None, help="the fit's summary <id>_<tag>.json "
                   "(default: next to the npz)")
    p.add_argument("--out", default=None, help="output file (default <npz stem>_post.h5)")
    p.add_argument("--priors", default=None, metavar="FILE",
                   help="prior file to rebuild the model with. Default: the prior stored in the "
                        "fit's json (\"prior\", with the redshift it used); needed only for fits "
                        "made before prior files existed, which store none (their own "
                        "settings.fix_z / z_window are applied); given with a stored prior, it must "
                        "match it or the file it came from")
    p.add_argument("--include-miri", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.include_miri:
        raise SystemExit("REFUSED: --include-miri is no longer an option: the band set comes from "
                         "the fit's json (use --band-set bb_mb_miri when fitting)")
    if args.regenerate:
        r = regenerate(args.regenerate, args.out, args.priors, args.draws)
        print(f"regenerated from the stored posterior in {r['postprocess_s']:.1f} s -> {r['file']}; "
              f"spectra {'kept' if r['spectra_kept'] else 'NOT kept (draws changed): rerun generate_spectra.py --redo'}")
        return
    if not (args.catalog and args.id and args.npz):
        p.error("--catalog, --id and --npz are needed (or --regenerate)")
    from minerva_nss.fit.read_photometry import read_photometry
    from minerva_nss.fit.build_model import build
    stem = args.npz[:-4] if args.npz.endswith(".npz") else args.npz
    js = args.json or stem + ".json"
    summary = json.load(open(js)) if os.path.exists(js) else {"tag": os.path.basename(stem)}
    if summary.get("status", "ok") != "ok":            # run_fits.STATUSES; a json without one is ok
        raise SystemExit(f"{js}: fit status {summary['status']}; only status ok fits are "
                         "postprocessed (the posterior of the others is incomplete)")
    used = summary.get("bands_used")
    band_set, bands = fit_bands(args.catalog, summary.get("photometry") or {})
    phot = read_photometry(args.catalog, [args.id], band_set=band_set, bands=bands)[0]
    if used is not None and [b for b, ok in zip(phot.bands, phot.valid) if ok] != list(used):
        raise SystemExit(f"{args.catalog} {args.id}: bands {phot.bands} differ from the fit's "
                         f"bands_used {used}")
    from minerva_nss.priors import read_prior_file
    try:                                   # the fit's own prior, never a default
        cfg = read_prior_file.prior_file_for_fit(summary, args.priors, what=js, catalog=args.catalog,
                                        gid=args.id)
    except read_prior_file.PriorFileError as e:
        raise SystemExit(f"REFUSED: {e}")
    print(f"[{phot.id}] rebuilding the model with the fit's {cfg.summary_line()}", flush=True)
    model = build(phot, priors=cfg)
    d = np.load(args.npz, allow_pickle=False)
    if list(d["names"]) != list(model.free):
        raise SystemExit(f"{args.npz}: parameters {list(d['names'])} differ from the model's "
                         f"{model.free}")
    seed = int((summary.get("settings") or {}).get("seed", 0))
    out = args.out or stem + "_post.h5"
    di = summary.get("draws") or {}                          # the store as the fit built it
    store = posterior_store.build_store(
        d["theta"], d["w"], d["logl"], model.free, di.get("n", posterior_store.DEFAULT_N),
        di.get("beta", posterior_store.DEFAULT_BETA), seed,
        log_columns=store_log_columns(cfg, model.free))
    r = postprocess(model, phot, d["theta"], d["w"], summary, out, seed, store)
    print(f"[{phot.id}] postprocessed {r['n_samples']} samples in {r['postprocess_s']:.1f} s "
          f"(compute {r['compute_s']:.2f} s, write {r['write_s']:.2f} s, fsync {r['fsync_s']:.2f} s, "
          f"rename {r['replace_s']:.3f} s) -> {out}; best-fit chi2 {r['chi2_bestfit']:.1f}")
    # a rerun after the fit's own postprocessing failed: record it in the fit's json (atomically),
    # so reports stop counting it as a postprocessing error
    if os.path.exists(js) and "logZ" in summary:
        prev = summary.get("postprocess")
        summary["postprocess"] = dict(r, rerun_standalone=True,
                                      **({"rerun_after": prev} if prev else {}))
        prov.write_json_atomic(js, summary)                    # tmp + fsync + replace, no NaN


if __name__ == "__main__":
    main()
