"""Validation study for PRODUCTION_PLAN P1 (the stored weighted posterior and re-weighting to
another prior). A study, not a products tool: it reads finished fits, it does not fit. Public
and reusable: no survey paths or galaxy data live here; folders come by argument and every
output goes to --out.

    python studies/p1_reweight_study.py macfits FITS --catalogs CATDIR --prior-dir PRIORS --out OUT
                                [--priors production,tophat] [--n-seeds 30] [--jobs J]
    python studies/p1_reweight_study.py stage2 RESULTS --prior-dir PRIORS --out OUT [--set SET.csv]
                                [--catalogs CATDIR] [--priors production,...] [--exclude ...]
                                [--seed-ref production,...] [--min-ess-frac 0.5]
                                [--zbin-from auto|spec|photo] [--photoz-prior production]
                                [--weight-col weight] [--macfits-rows CSV] [--jobs J]

macfits: choose the store's N and beta
--------------------------------------
FITS holds fits made with the full weighted samples: <id>_<prior>_seed0.json, the full
<id>_<prior>_seed0.npz (u, theta, logl, w, names) and the old 4,000-draw _draws.npz. For every
galaxy and each direction (source prior -> target prior):
  REF   the source fit's full weighted samples re-weighted to the target (reweight.reweight_draws)
  OWN   the target prior's own fit, full weighted samples
  store N in {1000, 2000, 3000, 4000} x beta in {1, 0.7, 0.5}, n_seeds store seeds each:
        posterior_store.build_store from the source's full samples (log columns as run_fits.py),
        re-weighted to the target, compared with REF (the cost of thinning); also the store
        against its own source fit with no re-weighting (its precision under the fit's prior)
  old   4,000 draws WITH repeats in proportion to w (as the fitter wrote them before the store,
        float32), the same comparisons
  REF vs OWN: does re-weighting work at all, in seed-noise units; REF's ESS and k-hat.
Outputs: macfits_rows.csv (one row per galaxy, direction, configuration and comparison: RMS over
store seeds of each quantity, median ESS and k-hat, bytes), macfits_summary.txt (per
configuration the median and the worst over galaxy-directions; the REF-vs-OWN table),
macfits_thinning.png and macfits_ref_vs_own.png.

stage2: check the rule for "re-weight or refit"
-----------------------------------------------
RESULTS is a shard folder (shards.py, read in place) or a plain folder of fits (<id>_<prior>_
seed<S>.json + _draws.npz). For every galaxy and every ordered pair (A, B) of the priors, A's
seed-0 posterior is re-weighted to B (B from PRIORS/priors_<B>.toml, or for the finished prior-choice runs
the file RUN_PRIOR_FILES names, whichever is the prior B's fits stored; A's prior is the one stored
in its JSON) and compared with B's own seed-0 fit. Seed pairs: seed 1 vs seed 0 of each --seed-ref
prior (the same comparison with no re-weighting). Per row also ESS after (ess) and before (ess_a)
re-weighting and their ratio ess_frac (1 for seed pairs), k-hat, refused, the log Z check, z_spec,
z bin, the photo-z bin (zbin_photo: z50 of the --photoz-prior seed-0 fit), S/N (set column snr_tot
or snr, or --catalogs), the galaxy's weight (set column --weight-col, else 1), mag444, half and
outlier status. Then the analysis (below). Outputs: stage2_rows.csv (+ .parquet if pyarrow is
there), stage2_summary.txt, stage2_matched_vs_seed.png, stage2_refit_share.png and, with
--macfits-rows, store_vs_draws_essfrac.png.

The comparison of two weighted posteriors A and B of one galaxy (compare())
---------------------------------------------------------------------------
  solutions  common to both: seed_noise.pooled_solutions (the seed-noise study's definition of
             solutions across seeds) on equal-weight systematic resamples of A and B (4,000 each;
             an equal-weight posterior is used as it is), which fixes the valleys between
             solutions; each posterior's share of every pooled segment is then its WEIGHTED sum
             there (no resampling noise in the shares).
  max_dshare        max over segments of |share_A - share_B|.
  max_dshare_sig    max over segments of |share_A - share_B| / sigma_seed(p), p the mean share,
                    sigma_seed = a sqrt(max(p (1 - p), 0.01)), a = 0.12 at total S/N < 50 and
                    0.28 at S/N >= 50 (STATUS 3.2). Two independent seeds differ by sqrt(2) sigma
                    in an RMS sense, so ~1.4 is what seed noise alone gives.
  dz16/50/84_1pz    (z_q,A - z_q,B) / (1 + z50_B)
  dz16/50/84_w      (z_q,A - z_q,B) / (z84_B - z16_B)   (width floored at 0.001 (1 + z50_B))
  dlogm50           log M50_A - log M50_B (dex)
  pref_differs      the heaviest pooled segment differs between A and B.
Percentiles are posterior_store.weighted_quantiles (the fit summary's interpolation).

Analysis (stage2)
-----------------
The rule (reweight.MIN_ESS_FRAC): re-weight if f = ESS after / ESS before re-weighting >= the
--min-ess-frac (default 0.5), else refit; refused pairs (a fit not ok, a prior that cannot be
re-weighted) are refits. A rule on the absolute ESS turned out confounded with which galaxies
have a low ESS, so the re-weighted rows are compared with seed pairs OF THE SAME GALAXIES. Per row: the largest change of a solution's share (percentage
points), |z50 shift| / (B's z84 - z16), |log M50 shift| (dex) and whether the outlier status
changes (z_spec rows); per set of rows their 90th percentiles (+- bootstrap standard errors), the
% of rows whose share changes by more than 15 points and the % whose outlier status changes.
f bins: F_BINS. Rows: re-weighted, not refused, galaxy not in --exclude (a sampler that misses
a narrow solution in some seeds is not re-weighting's fault); seed pairs likewise.
  A  matched: each re-weighted row A -> B against the seed pair of B of the same galaxy, per f
     bin; "within seed": each 90th percentile at most the seed pairs' plus 2 standard errors in
     quadrature.
  B  all re-weighted rows per f bin, against all seed pairs; the same on multi-solution rows.
  C  k-hat <= 0.7 vs > 0.7 among the rows with f >= the threshold.
  D  the weighted refit share per ordered pair and z bin (z_spec, or photo-z with --zbin-from).
  E  with z_spec: photo-z statistics of B's own fits and of the combined product (A re-weighted
     to B where trusted, B's own fit where not).
  F  the log Z check on trusted rows vs seed pairs.
  G  with --macfits-rows: f of the store (N 2000, beta 0.7) vs f of the old 4,000 draws.
"""
import argparse
import contextlib
import csv
import glob
import io
import json
import math
import os
import re
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from minerva_nss.priors import read_prior_file as FC     # noqa: E402
from minerva_nss.products import posterior_store as PS   # noqa: E402
from minerva_nss.products import reweight as RW          # noqa: E402
from minerva_nss.utils import prior_file_name            # noqa: E402
import seed_noise as SN                                  # noqa: E402

#: seed noise of a solution's share p: a sqrt(p (1 - p)) (STATUS 3.2)
A_LOW, A_HIGH, SNR_SPLIT = 0.12, 0.28, 50.0
#: floor on p (1 - p) in the seed sigma (a solution of share ~0 or ~1 still moves a little)
PQ_FLOOR = 0.01
#: quoted log Z error scale (STATUS 3.2 decision): x 1.5, x 2.5 at S/N >= 50
LOGZ_ERR_SCALE_LOW, LOGZ_ERR_SCALE_HIGH = 1.5, 2.5
N_RESAMPLE = 4000
OUTLIER_CUT = SN.OUTLIER_CUT
Z_BINS = ((0.0, 0.5), (0.5, 1.0), (1.0, 2.5), (2.5, 4.0), (4.0, 5.5), (5.5, 7.0), (7.0, 9.0),
          (9.0, 11.0), (11.0, math.inf))
STORE_NS = (1000, 2000, 3000, 4000)
STORE_BETAS = (1.0, 0.7, 0.5)
OLD_N = 4000
OLD_SEED_OFFSET = 777
DEFAULT_PRIORS_STAGE2 = ("production", "leja20_flat_below_1e9", "leja20_flat_below_knee",
                         "leja20_counts", "tophat")
#: galaxies where a seed misses a narrow solution (STATUS 3.4, the seed-noise study)
DEFAULT_EXCLUDE = "COSMOS:2187194,EGS:3428557,EGS:3285197,COSMOS:2182782"
QUANTS = ("max_dshare", "max_dshare_sig", "dz16_1pz", "dz50_1pz", "dz84_1pz", "dz16_w", "dz50_w",
          "dz84_w", "dlogm50")
STEM_RE = re.compile(r"^(.+?)_(.+)_seed(-?\d+)$")
COLORS = SN.COLORS
GREY = SN.GREY


# ============================================================== the common comparison
def seed_a(snr):
    """a of the seed-noise model for a total S/N (NaN S/N: NaN)."""
    if snr is None or not np.isfinite(snr):
        return np.nan
    return A_HIGH if snr >= SNR_SPLIT else A_LOW


def seed_sigma(p, a):
    """a sqrt(max(p (1 - p), PQ_FLOOR))."""
    p = np.asarray(p, float)
    return a * np.sqrt(np.maximum(p * (1 - p), PQ_FLOOR))


def logz_err_scale(snr):
    return LOGZ_ERR_SCALE_HIGH if (snr is not None and np.isfinite(snr) and snr >= SNR_SPLIT) \
        else LOGZ_ERR_SCALE_LOW


class Post:
    """A weighted posterior of one galaxy for the comparison: z, logm, normalised w."""

    def __init__(self, z, logm, w=None):
        self.z = np.asarray(z, float)
        self.logm = None if logm is None else np.asarray(logm, float)
        w = np.full(self.z.size, 1.0) if w is None else np.asarray(w, float)
        self.w = w / w.sum()

    @classmethod
    def of(cls, draws, weights=None):
        """From a posterior_store.PosteriorDraws (its own weights, or `weights`)."""
        w = draws.weights if weights is None else weights
        return cls(draws.column("zred"), draws.column("logmass") if draws.has("logmass") else None, w)

    @property
    def equal(self):
        return bool(np.all(self.w == self.w[0]))

    def resample(self, n=N_RESAMPLE, seed=0):
        """Equal-weight z draws (systematic resampling); an equal-weight posterior as it is."""
        if self.equal:
            return self.z
        rng = np.random.default_rng(seed)
        c = np.cumsum(self.w)
        c /= c[-1]
        k = np.minimum(np.searchsorted(c, (rng.uniform() + np.arange(n)) / n, side="right"),
                       self.z.size - 1)
        return self.z[k]


def shares(post, bounds, K):
    """Weighted share of each of K pooled segments (fixed valleys `bounds` in log10(1+z))."""
    lab = SN.assign(post.z, bounds)
    ok = lab >= 0
    return np.bincount(lab[ok], weights=post.w[ok], minlength=K)[:K]


def compare(A, B, snr):
    """Compare weighted posteriors A and B (Post) of one galaxy: the module doc's quantities,
    as a dict (plus n_seg, share_main_a/b, z50_a/b, logm50_a/b)."""
    P = SN.pooled_solutions([A.resample(), B.resample()])
    K = len(P["w_pooled"])
    pa, pb = shares(A, P["bounds"], K), shares(B, P["bounds"], K)
    d = np.abs(pa - pb)
    sig = seed_sigma(0.5 * (pa + pb), seed_a(snr))
    qa = PS.weighted_quantiles(A.z, A.w)
    qb = PS.weighted_quantiles(B.z, B.w)
    width = max(qb[2] - qb[0], 1e-3 * (1 + qb[1]))
    out = dict(n_seg=int(len(P["sol"])), max_dshare=float(d.max()),
               max_dshare_sig=float(np.max(d / sig)) if np.isfinite(sig).all() else np.nan,
               pref_differs=bool(int(np.argmax(pa)) != int(np.argmax(pb))),
               share_main_a=float(pa.max()), share_main_b=float(pb.max()),
               z16_a=qa[0], z50_a=qa[1], z84_a=qa[2], z16_b=qb[0], z50_b=qb[1], z84_b=qb[2])
    for i, q in enumerate(("16", "50", "84")):
        out[f"dz{q}_1pz"] = (qa[i] - qb[i]) / (1 + qb[1])
        out[f"dz{q}_w"] = (qa[i] - qb[i]) / width
    if A.logm is not None and B.logm is not None:
        ma = PS.weighted_quantiles(A.logm, A.w, (0.5,))[0]
        mb = PS.weighted_quantiles(B.logm, B.w, (0.5,))[0]
        out.update(logm50_a=ma, logm50_b=mb, dlogm50=ma - mb)
    else:
        out.update(logm50_a=np.nan, logm50_b=np.nan, dlogm50=np.nan)
    return out


def zbin_of(z):
    if z is None or not np.isfinite(z) or z <= 0:
        return ""
    for lo, hi in Z_BINS:
        if lo <= z < hi:
            return zbin_label(lo, hi)
    return ""


def zbin_label(lo, hi):
    return f"<{hi:g}" if lo == 0 else (f">{lo:g}" if not np.isfinite(hi) else f"{lo:g}-{hi:g}")


ZBIN_LABELS = [zbin_label(lo, hi) for lo, hi in Z_BINS]


# ============================================================== shared readers
_CFG = {}


def fit_prior(js, what):
    """The prior stored with a fit (read_prior_file.prior_file_for_fit), cached by its record; checked
    with reweight.check_fit."""
    rec = js.get("prior")
    key = (json.dumps(rec, sort_keys=True, default=str), ((js.get("emulator") or {}).get("md5")))
    if key not in _CFG:
        _CFG[key] = FC.prior_file_for_fit(js, what=what)
    cfg = _CFG[key]
    RW.check_fit(js, cfg)
    return cfg


_FILE_CFG = {}


#: the finished prior-choice runs (legacy/blanca/prior_refits) name their priors as they were
#: then; the file that holds each of those priors now, where it differs from the name
RUN_PRIOR_FILES = {"production": "prod_20261116", "leja20_flat_below_1e9": "production"}


def _load(path):
    if path not in _FILE_CFG:
        _FILE_CFG[path] = FC.load(path)
    return _FILE_CFG[path]


def has_prior_file(prior_dir, name):
    return any(os.path.exists(os.path.join(prior_dir, prior_file_name(n)))
               for n in (name, RUN_PRIOR_FILES.get(name, name)))


def prior_file(prior_dir, name, fit_cfg=None):
    """The prior file of a prior name: priors_<name>.toml; for a name of the finished prior-choice
    runs, RUN_PRIOR_FILES[name] instead when priors_<name>.toml is missing or is not the prior the name's
    fits stored (fit_cfg), and the other is."""
    path = os.path.join(prior_dir, prior_file_name(name))
    alt = os.path.join(prior_dir, prior_file_name(RUN_PRIOR_FILES.get(name, name)))
    if alt != path and (not os.path.exists(path) or (
            fit_cfg is not None and not same_prior(_load(path), fit_cfg)
            and os.path.exists(alt) and same_prior(_load(alt), fit_cfg))):
        path = alt
    return _load(path)


def same_prior(file_cfg, fit_cfg):
    return file_cfg.sha256 in (fit_cfg.sha256, fit_cfg.file_sha256)


def log_columns(cfg, names):
    """The columns run_fits.py quantises in log10: free parameters with a log-scaled prior."""
    return [n for n in names if n in cfg.params and cfg.params[n].status == "free"
            and cfg.params[n].prior in FC.LOG_KINDS]


def total_snr(catalog, ids):
    """{id: total S/N} = sqrt(sum over used bands of (flux / err)^2), read_photometry.read_photometry
    (MIRI excluded, as the fits). Missing ids: NaN."""
    from minerva_nss.fit.read_photometry import read_photometry
    out = {str(i): np.nan for i in ids}
    if not ids or not os.path.exists(catalog):
        return out
    from efsps_photfit.catalog import CatalogRefusal
    want = list(dict.fromkeys(str(i) for i in ids))
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            phot = read_photometry(catalog, want)
        except CatalogRefusal:
            phot = []
            for i in want:
                try:
                    phot += read_photometry(catalog, [i])
                except CatalogRefusal:
                    pass
    for p in phot:
        v = p.valid
        out[str(p.id)] = float(np.sqrt(np.sum((np.asarray(p.flux)[v] / np.asarray(p.err)[v]) ** 2)))
    return out


def snr_table(cat_dir, gal_catalog):
    """{galaxy key: S/N} from {key: (catalogue file name, id)}, each catalogue read once."""
    by = {}
    for key, (cat, gid) in gal_catalog.items():
        by.setdefault(os.path.basename(str(cat)), []).append((key, gid))
    out = {}
    for cat, lst in sorted(by.items()):
        path = os.path.join(cat_dir, cat) if cat_dir else ""
        s = total_snr(path, [g for _, g in lst]) if path and os.path.exists(path) else {}
        if not s:
            print(f"  S/N: catalogue {cat} not found in {cat_dir}; S/N NaN for {len(lst)} galaxies")
        for key, gid in lst:
            out[key] = s.get(str(gid), np.nan)
    return out


def _f(v, nd=4):
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (float, np.floating)):
        return "" if np.isnan(v) else f"{float(v):.{nd}g}"
    return v


def write_rows(path, rows, cols=None):
    cols = cols or list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow({k: _f(r.get(k, ""), 6) for k in cols})
    return cols


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12,
                         "legend.fontsize": 10, "xtick.labelsize": 11, "ytick.labelsize": 11})
    return plt


def _npz_bytes(arrays):
    b = io.BytesIO()
    np.savez_compressed(b, **arrays)
    return b.getbuffer().nbytes


# ============================================================== macfits
def full_samples(npz_path):
    """A fit's full weighted samples (the .npz run_fits.py writes) as a PosteriorDraws."""
    with np.load(npz_path) as z:
        return PS.PosteriorDraws(z["names"], np.asarray(z["theta"], float), np.asarray(z["w"], float),
                                 np.asarray(z["logl"], float), fmt="full_samples", n_source=int(z["w"].size))


def old_draws(full, n, seed):
    """n equal-weight draws with repeats in proportion to w, float32 (the pre-store format)."""
    rng = np.random.default_rng([int(seed), OLD_SEED_OFFSET])
    pick = rng.choice(len(full), n, p=full.weights)
    return PS.PosteriorDraws(full.names, full.values[pick].astype(np.float32))


def _rms(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x ** 2))) if x.size else np.nan


def _agg(base, comps, extra):
    """Aggregate per-seed comparison dicts: RMS of each quantity, flip rate; plus extra lists."""
    r = dict(base)
    r["n_seeds"] = len(comps)
    for q in QUANTS:
        r[q] = _rms([c[q] for c in comps])
    r["pref_flip_rate"] = float(np.mean([c["pref_differs"] for c in comps])) if comps else np.nan
    for k, v in extra.items():
        v = np.asarray(v, float)
        r[k] = float(np.nanmedian(v)) if v.size and np.isfinite(v).any() else np.nan
    return r


def macfits_galaxy(task):
    """All rows of one galaxy (a worker)."""
    gid, fits, priors, prior_dir, snr, n_seeds = task
    warnings.simplefilter("ignore")
    rows = []
    t0 = time.time()
    js, full, cfg_fit, post = {}, {}, {}, {}
    for p in priors:
        with open(fits[p]["json"]) as fh:
            js[p] = json.load(fh)
        full[p] = full_samples(fits[p]["npz"])
        cfg_fit[p] = fit_prior(js[p], f"{gid}_{p}")
        post[p] = Post.of(full[p])
    field = SN._field_of(js[priors[0]].get("catalog"))
    zspec = SN._num((js[priors[0]].get("photometry") or {}).get("z_spec"))
    base0 = dict(field=field, id=gid, snr=snr, a_seed=seed_a(snr), z_spec=zspec)
    stores_done = set()
    for src in priors:
        for tgt in priors:
            if tgt == src:
                continue
            tcfg = prior_file(prior_dir, tgt, cfg_fit[tgt]) if prior_dir else cfg_fit[tgt]
            if not same_prior(tcfg, cfg_fit[tgt]):
                warnings.warn(f"{gid}: prior file {tgt} differs from the prior its own fit used")
            w_ref, info = RW.reweight_draws(full[src], cfg_fit[src], tcfg)
            REF = Post.of(full[src], w_ref)
            base = dict(base0, source=src, target=tgt, n_sol_ref=PS.weighted_solutions(REF.z, REF.w)[0])
            c = compare(REF, post[tgt], snr)
            lz_s, lz_t = SN._num(js[src].get("logZ")), SN._num(js[tgt].get("logZ"))
            e_s, e_t = SN._num(js[src].get("logZ_err")), SN._num(js[tgt].get("logZ_err"))
            resid = info["dlogZ"] - (lz_t - lz_s)
            r = dict(base, comparison="ref_vs_own", config="full", N=len(full[src]), beta=np.nan,
                     n_seeds=1, **{q: c[q] for q in QUANTS}, pref_flip_rate=float(c["pref_differs"]),
                     ess=info["ess"], khat=info["khat"], ess_store=info["ess_store"], bytes=np.nan,
                     z50_ref=c["z50_a"], z50_own=c["z50_b"], share_main_ref=c["share_main_a"],
                     share_main_own=c["share_main_b"], dlogZ_rw=info["dlogZ"], dlogZ_fit=lz_t - lz_s,
                     dlogZ_resid=resid,
                     dlogZ_resid_norm=resid / (math.hypot(e_s, e_t) * logz_err_scale(snr)))
            rows.append(r)
            # thinned stores of the source's full samples
            lc = log_columns(cfg_fit[src], full[src].names)
            configs = [(f"store_N{n}_b{b:g}", n, b) for n in STORE_NS for b in STORE_BETAS] + \
                      [(f"old_N{OLD_N}", OLD_N, None)]
            for name, n, beta in configs:
                c_rw, c_src, ess, khat, ess_store, nbytes = [], [], [], [], [], []
                for s in range(n_seeds):
                    if beta is None:
                        S = old_draws(full[src], n, s)
                        if s < 3:
                            nbytes.append(_npz_bytes({"draws": S.values, "names": np.array(S.names),
                                                      "logZ": np.asarray(0.0), "logZ_err": np.asarray(0.0)}))
                    else:
                        st = PS.build_store(full[src].values, full[src].weights, full[src].logl,
                                            full[src].names, n, beta, s, log_columns=lc)
                        if s < 3:
                            nbytes.append(_npz_bytes(dict(st, logZ=np.asarray(0.0), logZ_err=np.asarray(0.0))))
                        S = PS.load_draws(st)
                    ess_store.append(S.ess())
                    w, inf = RW.reweight_draws(S, cfg_fit[src], tcfg)
                    c_rw.append(compare(Post.of(S, w), REF, snr))
                    ess.append(inf["ess"])
                    khat.append(inf["khat"])
                    if (src, name) not in stores_done:
                        c_src.append(compare(Post.of(S), post[src], snr))
                kind = dict(N=n, beta=np.nan if beta is None else beta, config=name)
                rows.append(_agg(dict(base, comparison="thinned_rw_vs_ref", **kind), c_rw,
                                 dict(ess=ess, khat=khat, ess_store=ess_store, bytes=nbytes)))
                if c_src:
                    stores_done.add((src, name))
                    rows.append(_agg(dict(base0, source=src, target=src, comparison="thinned_vs_source",
                                          n_sol_ref=PS.weighted_solutions(post[src].z, post[src].w)[0],
                                          **kind), c_src, dict(ess=ess_store, ess_store=ess_store,
                                                               bytes=nbytes)))
    print(f"  {field} {gid}: S/N {snr:.0f}, {len(rows)} rows, {time.time() - t0:.0f} s", flush=True)
    return rows


MAC_COLS = ("field", "id", "snr", "a_seed", "z_spec", "source", "target", "n_sol_ref", "comparison", "config",
            "N", "beta", "n_seeds", "bytes") + QUANTS + (
    "pref_flip_rate", "ess", "khat", "ess_store", "z50_ref", "z50_own", "share_main_ref",
    "share_main_own", "dlogZ_rw", "dlogZ_fit", "dlogZ_resid", "dlogZ_resid_norm")


def find_mac_fits(folder, priors):
    """{id: {prior: {json, npz}}} for ids with the full samples of every prior at seed 0."""
    out = {}
    for f in sorted(glob.glob(os.path.join(folder, "*_seed0.json"))):
        m = STEM_RE.match(os.path.basename(f)[:-5])
        if not m or m.group(2) not in priors:
            continue
        npz = f[:-5] + ".npz"
        if os.path.exists(npz):
            out.setdefault(m.group(1), {})[m.group(2)] = {"json": f, "npz": npz}
    return {g: v for g, v in out.items() if all(p in v for p in priors)}


def _map(fn, tasks, jobs):
    if jobs <= 1:
        return [fn(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        return list(ex.map(fn, tasks))


def mac_summary(rows):
    """The summary table text and the numbers the plots' titles use."""
    L = []
    say = L.append
    say("P1 macfits: thinning the full weighted samples to a store, re-weighted to the other prior")
    say("All quantities are RMS over store seeds per galaxy-direction; 'med' = median, 'worst' = "
        "maximum over galaxy-directions.")
    say("max|dshare|/sig: largest change of a solution's share in seed-noise sigmas "
        "(two independent seeds give ~1.4 RMS); 'multi': median over the galaxy-directions whose "
        "reference has >= 2 redshift solutions (on one-solution galaxies the share cannot move); "
        "dz50/w: z50 change over the reference's 16-84 width; flip: share of store seeds whose "
        "preferred solution differs.\n")
    n_multi = len({(r["field"], r["id"], r["source"], r["target"]) for r in rows
                   if r["comparison"] == "thinned_rw_vs_ref" and r["n_sol_ref"] >= 2})
    n_all = len({(r["field"], r["id"], r["source"], r["target"]) for r in rows
                 if r["comparison"] == "thinned_rw_vs_ref"})
    gkey = lambda r: (r["field"], r["id"], r["source"], r["target"])               # noqa: E731
    ref_ok = {gkey(r) for r in rows if r["comparison"] == "ref_vs_own"
              and r["ess"] >= RW.MIN_ESS_FRAC * r["ess_store"]}
    say(f"{n_all} galaxy-directions, {n_multi} with >= 2 solutions in the reference; {len(ref_ok)} that "
        f"the full sample itself can re-weight (REF's ESS after / before re-weighting >= {RW.MIN_ESS_FRAC:g}); "
        f"'worst*': the worst of those.\n")
    best = {}
    for comp, title in (("thinned_rw_vs_ref", "Store re-weighted to the target vs the full sample "
                                               "re-weighted (REF): the cost of thinning"),
                        ("thinned_vs_source", "Store vs its own source fit, no re-weighting: "
                                              "precision under the fit's own prior")):
        say(title)
        hdr = (f"{'config':<18}{'kB':>6}  {'max|dsh|/sig':>13} {'multi':>6} {'worst':>6} {'worst*':>6}  {'max|dsh|':>8} "
               f"{'worst':>6}  {'dz50/w':>7} {'worst':>6}  {'dz50/(1+z)':>10} {'worst':>7}  "
               f"{'dlogM':>6} {'worst':>6}  {'flip':>5} {'worst':>5}  {'ESS':>6} {'k-hat':>6}")
        say(hdr)
        cfgs = list(dict.fromkeys(r["config"] for r in rows if r["comparison"] == comp))
        for c in cfgs:
            R = [r for r in rows if r["comparison"] == comp and r["config"] == c]

            def mw(k):
                v = np.abs(np.array([r[k] for r in R], float))
                return np.nanmedian(v), np.nanmax(v)
            kb = np.nanmedian([r["bytes"] for r in R]) / 1e3
            multi = np.nanmedian([abs(r["max_dshare_sig"]) for r in R if r["n_sol_ref"] >= 2] or [np.nan])
            w_ok = np.nanmax([abs(r["max_dshare_sig"]) for r in R
                              if comp != "thinned_rw_vs_ref" or gkey(r) in ref_ok] or [np.nan])
            s = [mw(k) for k in ("max_dshare_sig", "max_dshare", "dz50_w", "dz50_1pz", "dlogm50",
                                 "pref_flip_rate")]
            ess = np.nanmedian([r["ess"] for r in R])
            kh = np.nanmedian([r.get("khat", np.nan) for r in R]) if comp == "thinned_rw_vs_ref" else np.nan
            say(f"{c:<18}{kb:>6.0f}  {s[0][0]:>13.3f} {multi:>6.3f} {s[0][1]:>6.3f} {w_ok:>6.3f}  {s[1][0]:>8.4f} {s[1][1]:>6.4f}  "
                f"{s[2][0]:>7.3f} {s[2][1]:>6.3f}  {s[3][0]:>10.5f} {s[3][1]:>7.5f}  {s[4][0]:>6.4f} "
                f"{s[4][1]:>6.4f}  {s[5][0]:>5.2f} {s[5][1]:>5.2f}  {ess:>6.0f} {kh:>6.2f}")
            if comp == "thinned_rw_vs_ref":
                best[c] = dict(kb=kb, worst_sig=s[0][1], med_sig=s[0][0], multi_sig=multi, worst_w=s[2][1],
                               worst_ok=w_ok)
        say("")
    say("REF (full sample re-weighted) vs OWN (the target prior's own fit), per galaxy-direction")
    say(f"{'galaxy':<16}{'S/N':>6} {'direction':<24}{'max|dsh|':>9}{'/sig':>7}{'dz50/w':>8}"
        f"{'dz50/(1+z)':>11}{'dlogM':>8}{'pref':>6}{'ESS':>8}{'k-hat':>7}{'dlogZ res/err':>14}")
    R = [r for r in rows if r["comparison"] == "ref_vs_own"]
    for r in R:
        say(f"{r['field'] + ' ' + str(r['id']):<16}{r['snr']:>6.0f} {r['source'] + ' -> ' + r['target']:<24}"
            f"{r['max_dshare']:>9.3f}{r['max_dshare_sig']:>7.2f}{r['dz50_w']:>8.2f}{r['dz50_1pz']:>11.4f}"
            f"{r['dlogm50']:>8.3f}{('yes' if r['pref_flip_rate'] else 'no'):>6}{r['ess']:>8.0f}"
            f"{r['khat']:>7.2f}{r['dlogZ_resid_norm']:>14.2f}")
    sig = np.array([r["max_dshare_sig"] for r in R], float)
    n_ok = int(np.sum(sig <= 2 * math.sqrt(2)))
    say(f"\nREF vs OWN: median max|dshare|/sig {np.nanmedian(sig):.2f}, {n_ok} of {len(R)} "
        f"galaxy-directions within 2 x sqrt(2) sigma (twice what two seeds give in RMS).")
    # recommendation: cheapest store whose WORST thinning error < 0.5 sigma
    ok = [(v["kb"], c) for c, v in best.items() if c.startswith("store") and v["worst_sig"] < 0.5]
    rec = min(ok)[1] if ok else None
    if rec:
        say(f"Cheapest store with thinning error below half the seed noise in every galaxy-direction "
            f"(worst RMS max|dshare|/sig < 0.5): {rec} ({best[rec]['kb']:.0f} kB; median over "
            f"multi-solution galaxy-directions {best[rec]['multi_sig']:.2f}, worst {best[rec]['worst_sig']:.2f}).")
    else:
        say("No store configuration keeps the thinning error below half the seed noise in every "
            "galaxy-direction.")
    ok2 = [(v["kb"], c) for c, v in best.items() if c.startswith("store") and v["worst_ok"] < 0.5]
    rec2 = min(ok2)[1] if ok2 else None
    if rec2:
        say(f"The same over the galaxy-directions the full sample can re-weight: {rec2} "
            f"({best[rec2]['kb']:.0f} kB; worst {best[rec2]['worst_ok']:.2f}).")
    old = [c for c in best if c.startswith("old")]
    if old:
        o = best[old[0]]
        say(f"Old 4,000 equal-weight draws: {o['kb']:.0f} kB, median over multi-solution galaxy-directions "
            f"{o['multi_sig']:.2f}, worst {o['worst_sig']:.2f} ({o['worst_ok']:.2f} where the full sample can "
            "re-weight).")
    return "\n".join(L) + "\n", dict(best=best, rec=rec, n_ok=n_ok, n_dir=len(R))


def mac_plots(rows, out, info):
    plt = _plt()
    T = [r for r in rows if r["comparison"] == "thinned_rw_vs_ref"]
    gd = sorted({(r["field"], r["id"], r["source"], r["target"]) for r in T})
    multi = {g for g in gd if any(r["n_sol_ref"] >= 2 for r in T
                                  if (r["field"], r["id"], r["source"], r["target"]) == g)}
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2))
    panels = ((axes[0], "max_dshare_sig", "largest change of a solution's share\n"
                                          "(seed-noise sigmas, RMS over store seeds)", multi),
              (axes[1], "dz50_w", "|change of z50| / 16-84 width\n(RMS over store seeds)", set(gd)))
    for ax, key, lab, med_set in panels:
        for j, b in enumerate(STORE_BETAS):
            col = COLORS[j]
            allx, ally = [], []
            for g in gd:
                R = sorted([r for r in T if (r["field"], r["id"], r["source"], r["target"]) == g
                            and r["beta"] == b], key=lambda r: r["N"])
                x = [r["bytes"] / 1e3 for r in R]
                y = [abs(r[key]) for r in R]
                ax.plot(x, y, color=col, lw=0.7, alpha=0.35)
                if g in med_set:
                    allx.append(x)
                    ally.append(y)
            if not allx:
                continue
            mx = np.nanmedian(np.array(allx, float), axis=0)
            my = np.nanmedian(np.array(ally, float), axis=0)
            ax.plot(mx, my, color=col, lw=2.5, marker="o", ms=7, label=f"store, beta = {b:g}")
            if j == 0:
                for n, xx, yy in zip(STORE_NS, mx, my):
                    ax.annotate(f"N={n}", (xx, yy), textcoords="offset points", xytext=(4, 6),
                                fontsize=9, color="0.3")
        O = [r for r in T if str(r["config"]).startswith("old")]
        ax.scatter([r["bytes"] / 1e3 for r in O], [abs(r[key]) for r in O], marker="x", s=30,
                   color="0.4", lw=1, label="old 4,000 draws (each galaxy-direction)")
        Om = [r for r in O if (r["field"], r["id"], r["source"], r["target"]) in med_set]
        if Om:
            ax.scatter([np.nanmedian([r["bytes"] / 1e3 for r in Om])],
                       [np.nanmedian([abs(r[key]) for r in Om])],
                       marker="*", s=220, color="k", zorder=5, label="old 4,000 draws, median")
        if key == "max_dshare_sig":
            ax.axhline(0.5, color=GREY, ls="--", lw=1)
            ax.text(ax.get_xlim()[0], 0.5, " half the seed noise", va="bottom", fontsize=9, color="0.35")
            ax.set_ylim(bottom=0)
            ax.set_title(f"bold: median over the {len(multi)} galaxy-directions with >= 2 solutions",
                         fontsize=11)
        else:
            ax.set_yscale("log")
            ax.set_title(f"bold: median over all {len(gd)} galaxy-directions", fontsize=11)
        ax.set_xlabel("stored file size (kB)")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.25)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=10, frameon=False)
    rec = info["rec"]
    t = ("Cost of thinning: store re-weighted to the other prior vs the full sample re-weighted "
         "(thin lines: each galaxy-direction)\n"
         + (f"Smallest store below half the seed noise in every galaxy-direction: {rec} "
            f"({info['best'][rec]['kb']:.0f} kB)" if rec else
            "No store stays below half the seed noise in every galaxy-direction"))
    fig.suptitle(t, fontsize=13)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(os.path.join(out, "macfits_thinning.png"), dpi=130)
    plt.close(fig)
    # REF vs OWN
    R = [r for r in rows if r["comparison"] == "ref_vs_own"]
    R.sort(key=lambda r: (r["snr"], r["id"], r["source"]))
    fig, axes = plt.subplots(1, 2, figsize=(14, max(5, 0.32 * len(R) + 1.8)), sharey=True)
    y = np.arange(len(R))
    labs = [f"{r['field']} {r['id']} ({r['source']}->{r['target']}, S/N {r['snr']:.0f})" for r in R]
    for ax, key, lab in ((axes[0], "max_dshare_sig", "largest change of a solution's share (seed-noise sigmas)"),
                         (axes[1], "dz50_w", "|change of z50| / 16-84 width")):
        v = np.array([abs(r[key]) for r in R], float)
        if key == "max_dshare_sig":
            ax.axvspan(0, math.sqrt(2), color=COLORS[0], alpha=0.12, label="RMS difference of two seeds")
        ax.hlines(y, 0, v, color="0.6", lw=1)
        ax.scatter(v, y, s=60, color=[COLORS[1] if r["pref_flip_rate"] else COLORS[0] for r in R], zorder=3)
        ax.set_xlabel(lab)
        ax.grid(alpha=0.25, axis="x")
        if key == "max_dshare_sig":
            for yy, r, vv in zip(y, R, v):
                ax.annotate(f"ESS {r['ess']:.0f}, k {r['khat']:.2f}", (vv, yy), textcoords="offset points",
                            xytext=(6, -4), fontsize=8.5, color="0.3")
            ax.legend(loc="lower right")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labs, fontsize=9)
    fig.suptitle(f"Full sample re-weighted vs the other prior's own fit: {info['n_ok']} of {info['n_dir']} "
                 f"galaxy-directions within 2 x sqrt(2) seed sigmas\n(orange: preferred solution differs; "
                 f"text: ESS and k-hat of the re-weighted full sample)", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "macfits_ref_vs_own.png"), dpi=130)
    plt.close(fig)


def run_macfits(a):
    t0 = time.time()
    priors = [p.strip() for p in a.priors.split(",")]
    if len(priors) < 2:
        raise SystemExit("need at least two priors")
    gals = find_mac_fits(a.fits, priors)
    if not gals:
        raise SystemExit(f"no galaxies in {a.fits} with full samples (.npz) for all of {priors}")
    os.makedirs(a.out, exist_ok=True)
    cats = {}
    for gid, f in gals.items():
        with open(f[priors[0]]["json"]) as fh:
            cats[gid] = (json.load(fh).get("catalog"), gid)
    snr = snr_table(a.catalogs, cats) if a.catalogs else {g: np.nan for g in gals}
    if a.snr_csv:
        with open(a.snr_csv) as fh:
            tab = {str(r["id"]): SN._num(r.get("snr_tot")) for r in csv.DictReader(fh)}
        snr = {g: (snr[g] if np.isfinite(snr[g]) else tab.get(g, np.nan)) for g in gals}
    print(f"macfits: {len(gals)} galaxies x {len(priors) * (len(priors) - 1)} directions, "
          f"{len(STORE_NS) * len(STORE_BETAS) + 1} configurations x {a.n_seeds} seeds; {a.jobs} jobs")
    tasks = [(g, gals[g], priors, a.prior_dir, snr[g], a.n_seeds) for g in sorted(gals)]
    rows = [r for rr in _map(macfits_galaxy, tasks, a.jobs) for r in rr]
    write_rows(os.path.join(a.out, "macfits_rows.csv"), rows, list(MAC_COLS))
    text, info = mac_summary(rows)
    with open(os.path.join(a.out, "macfits_summary.txt"), "w") as fh:
        fh.write(text)
    print(text)
    mac_plots(rows, a.out, info)
    print(f"-> {a.out}: macfits_rows.csv, macfits_summary.txt, macfits_thinning.png, "
          f"macfits_ref_vs_own.png ({time.time() - t0:.0f} s)")
    return rows


# ============================================================== stage2: reading the fits
def _slim(js):
    """The parts of a fit JSON the study needs (the prior record kept whole)."""
    ph = js.get("photometry") or {}
    return {"status": js.get("status"), "id": str(js.get("id")), "catalog": js.get("catalog"),
            "logZ": js.get("logZ"), "logZ_err": js.get("logZ_err"),
            "settings": {"seed": (js.get("settings") or {}).get("seed")},
            "mass_prior": js.get("mass_prior", "tabulated"), "emulator": js.get("emulator"),
            "prior": js.get("prior"), "photometry": {"z_spec": ph.get("z_spec")}}


def index_fits(src, priors):
    """{(field, id): {(prior, seed): (slim json, draws location)}} for a shard folder (read in
    place) or a plain folder of fits. Location: ("file", path) or ("shard", tar, member)."""
    from minerva_nss.production_run import shards
    out = {}
    n_json = 0

    def add(stem, js, loc):
        m = STEM_RE.match(stem)
        if not m or m.group(2) not in priors or loc is None:
            return
        sl = _slim(js)
        key = (SN._field_of(sl["catalog"]), m.group(1))
        out.setdefault(key, {})[(m.group(2), int(m.group(3)))] = (sl, loc)

    names = shards.list_shards(src)
    if names:
        for name in names:
            tar, idx = shards.paths(src, name)
            I = shards.read_index(idx)
            if I is None:
                continue
            with open(tar, "rb") as fh:
                for stem, e in sorted(I["fits"].items()):
                    m = STEM_RE.match(stem)
                    if e.get("state") != "DONE" or not m or m.group(2) not in priors:
                        continue
                    mm = e.get("m", {})
                    if ".json" not in mm:
                        continue
                    js = json.loads(shards.read_member(tar, mm[".json"], fh=fh))
                    n_json += 1
                    add(stem, js, ("shard", tar, mm["_draws.npz"]) if "_draws.npz" in mm else None)
    else:
        for f in sorted(glob.glob(os.path.join(src, "*_seed*.json"))):
            stem = os.path.basename(f)[:-5]
            dn = f[:-5] + "_draws.npz"
            try:
                with open(f) as fh:
                    js = json.load(fh)
            except (json.JSONDecodeError, OSError):
                continue
            if not isinstance(js, dict) or "status" not in js:
                continue
            n_json += 1
            add(stem, js, ("file", dn) if os.path.exists(dn) else None)
    return out, n_json


def read_draws(loc):
    if loc[0] == "file":
        return PS.load_draws(loc[1])
    from minerva_nss.production_run import shards
    return PS.load_draws(shards.read_member(loc[1], loc[2]))


def read_set(path):
    """{(FIELD, id): row dict} from the stage-2 set CSV (field,id,z_spec,mag444,half,role,...)."""
    out = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            out[(str(r["field"]).upper(), str(r["id"]))] = r
    return out


def parse_exclude(s):
    out = set()
    for t in (s or "").split(","):
        t = t.strip()
        if t:
            f, _, i = t.partition(":")
            out.add((f.upper(), i) if i else ("*", f))
    return out


def is_excluded(key, excl):
    return (key[0].upper(), key[1]) in excl or ("*", key[1]) in excl


def stage2_galaxy(task):
    """All rows of one galaxy (a worker)."""
    key, fits, priors, prior_dir, info, seed_ref = task
    warnings.simplefilter("ignore")
    rows = []
    snr, zspec = info["snr"], info["z_spec"]
    base = dict(field=key[0], id=key[1], z_spec=zspec, zbin=zbin_of(zspec), snr=snr,
                snr_class=("" if not np.isfinite(snr) else (">=50" if snr >= SNR_SPLIT else "<50")),
                mag444=info.get("mag444", np.nan), half=info.get("half", ""), role=info.get("role", ""),
                excluded=info["excluded"], weight=info.get("weight", 1.0))
    cache = {}

    def get(p, s):
        if (p, s) not in cache:
            sl, loc = fits[(p, s)]
            d = read_draws(loc) if sl.get("status") == "ok" else None
            cache[(p, s)] = d
        return cache[(p, s)]

    def finish(r, c, sa, sb, dlz_rw):
        r.update({q: c[q] for q in QUANTS})
        r.update(pref_differs=c["pref_differs"], n_seg=c["n_seg"], z50_a=c["z50_a"], z50_b=c["z50_b"],
                 logm50_a=c["logm50_a"], logm50_b=c["logm50_b"], share_main_a=c["share_main_a"],
                 share_main_b=c["share_main_b"])
        la, lb = SN._num(sa.get("logZ")), SN._num(sb.get("logZ"))
        ea, eb = SN._num(sa.get("logZ_err")), SN._num(sb.get("logZ_err"))
        r.update(logZ_a=la, logZ_b=lb, dlogZ_rw=dlz_rw, dlogZ_fit=lb - la,
                 dlogZ_resid=dlz_rw - (lb - la),
                 dlogZ_resid_norm=(dlz_rw - (lb - la)) / (math.hypot(ea, eb) * logz_err_scale(snr)))
        oa, ob = SN.is_outlier(c["z50_a"], zspec), SN.is_outlier(c["z50_b"], zspec)
        r.update(outlier_rw=oa, outlier_own=ob,
                 outlier_either=np.nan if np.isnan(oa) else float(bool(oa) or bool(ob)),
                 outlier_differs=np.nan if np.isnan(oa) else float(oa != ob))
        return r

    for pa in priors:
        for pb in priors:
            if pa == pb or (pa, 0) not in fits or (pb, 0) not in fits:
                continue
            sa, sb = fits[(pa, 0)][0], fits[(pb, 0)][0]
            r = dict(base, kind="reweight", prior_a=pa, seed_a=0, prior_b=pb, seed_b=0,
                     status_a=sa.get("status"), status_b=sb.get("status"), refused=False, reason="")
            try:
                if sa.get("status") != "ok" or sb.get("status") != "ok":
                    raise RW.Refused(f"fit status {sa.get('status')} / {sb.get('status')}")
                A, B = get(pa, 0), get(pb, 0)
                try:
                    cfg_a = fit_prior(sa, f"{key[1]}_{pa}")
                    cfg_b_fit = fit_prior(sb, f"{key[1]}_{pb}")
                except FC.PriorFileError as e:
                    raise RW.Refused(f"stored prior: {e}") from None
                tcfg = prior_file(prior_dir, pb, cfg_b_fit)
                r["prior_file_matches_b"] = same_prior(tcfg, cfg_b_fit)
                w, inf = RW.reweight_draws(A, cfg_a, tcfg)
                r.update(ess=inf["ess"], khat=inf["khat"], n_zero=inf["n_zero"], ess_a=inf["ess_store"],
                         pieces="+".join(inf["pieces"]) or "none", n_points=inf["n_points"])
                if not np.sum(w) > 0:
                    raise RW.Refused("the new prior gives every point weight 0")
                rows.append(finish(r, compare(Post.of(A, w), Post.of(B), snr), sa, sb, inf["dlogZ"]))
            except RW.Refused as e:
                r.update(refused=True, reason=str(e))
                rows.append(r)
    for p in seed_ref:
        if (p, 0) in fits and (p, 1) in fits:
            sa, sb = fits[(p, 1)][0], fits[(p, 0)][0]
            if sa.get("status") != "ok" or sb.get("status") != "ok":
                continue
            A, B = get(p, 1), get(p, 0)
            r = dict(base, kind="seed_ref", prior_a=p, seed_a=1, prior_b=p, seed_b=0, status_a="ok",
                     status_b="ok", refused=False, reason="", ess=A.ess(), khat=np.nan, n_zero=0,
                     ess_a=A.ess(), pieces="none", n_points=len(A))
            rows.append(finish(r, compare(Post.of(A), Post.of(B), snr), sa, sb, 0.0))
    return rows


STAGE2_COLS = ("field", "id", "kind", "prior_a", "seed_a", "prior_b", "seed_b", "status_a", "status_b",
               "refused", "reason", "excluded", "z_spec", "zbin", "zbin_photo", "snr", "snr_class", "mag444",
               "half", "role", "weight", "ess", "khat", "n_zero", "ess_a", "ess_frac", "n_points", "pieces",
               "prior_file_matches_b") \
    + QUANTS + ("pref_differs", "n_seg", "z50_a", "z50_b", "logm50_a", "logm50_b", "share_main_a",
                "share_main_b", "outlier_rw", "outlier_own", "outlier_either", "outlier_differs",
                "logZ_a", "logZ_b", "dlogZ_rw", "dlogZ_fit", "dlogZ_resid", "dlogZ_resid_norm")


# ============================================================== stage2: analysis
#: bins of the ESS fraction f = ESS after / ESS before re-weighting (f above 1 counts in the top bin)
F_BINS = (0.0, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 1.0001)
FBIN_LABELS = [f"{lo:g}-{min(hi, 1.0):g}" for lo, hi in zip(F_BINS[:-1], F_BINS[1:])]
#: a share change above this many percentage points counts as large
BIG_SHARE_PTS = 15.0
#: Vehtari et al.'s k-hat limit, for the k-hat check (section C)
KHAT_LIMIT = 0.7
#: bootstrap resamples for the standard errors of the 90th percentiles
N_BOOT = 500
#: re-weighted "within seed noise": its 90th percentile at most the seed pairs' plus this many
#: of the two bootstrap standard errors added in quadrature
TOL_ERR = 2.0
#: the three per-row quantities whose 90th percentiles are compared, and how they are written
P90_KEYS = ("share", "dz", "dm")
P90_TEXT = {"share": "share change (points)", "dz": "|dz50| / (z84 - z16)", "dm": "|dlogM| (dex)"}


def _arr(rows, k):
    return np.array([SN._num(r.get(k)) for r in rows], float)


def add_derived(rows, photoz_prior="production"):
    """Add the analysis columns in place: ess_frac = ess / ess_a (ESS after / before re-weighting;
    1 for seed pairs) and zbin_photo, the z bin of the galaxy's z50 under photoz_prior's own seed-0
    fit (the B side of any row whose target is that prior at seed 0; "" if there is none)."""
    z50 = {}
    for r in rows:
        if r["kind"] == "reweight":
            e, e0 = SN._num(r.get("ess")), SN._num(r.get("ess_a"))
            r["ess_frac"] = e / e0 if e0 > 0 else np.nan
        else:
            r["ess_frac"] = 1.0
        # z50_a of a re-weighted row is A re-weighted, not A's own fit: only the B side is an own fit
        if r.get("prior_b") == photoz_prior and r.get("seed_b") == 0:
            v = SN._num(r.get("z50_b"))
            if np.isfinite(v):
                z50.setdefault((r["field"], r["id"]), v)
    for r in rows:
        r["zbin_photo"] = zbin_of(z50.get((r["field"], r["id"]), np.nan))
    return rows


def is_trusted(r, frac):
    """A re-weighted row can stand in for the target's own fit: not refused (a fit that is not
    ok is refused) and ESS after / before >= frac."""
    return (not r["refused"]) and SN._num(r.get("ess_frac")) >= frac


def fbin_index(f):
    """Index into F_BINS of each ESS fraction (bins [lo, hi); f above 1 in the top bin; NaN or
    negative: -1)."""
    f = np.asarray(f, float)
    i = np.searchsorted(F_BINS, np.minimum(np.nan_to_num(f, nan=-1.0), F_BINS[-1] - 1e-9), side="right") - 1
    return np.where(np.isfinite(f) & (f >= 0), i, -1)


def row_quants(rows):
    """The per-row quantities: share = largest change of a solution's share in percentage points,
    dz = |z50 shift| / (B's z84 - z16), dm = |log M50 shift| (dex), odiff = outlier status
    differs (0/1; NaN without z_spec)."""
    return dict(share=100 * _arr(rows, "max_dshare"), dz=np.abs(_arr(rows, "dz50_w")),
                dm=np.abs(_arr(rows, "dlogm50")), odiff=_arr(rows, "outlier_differs"))


def _p90(x, nboot, rng):
    """90th percentile of the finite x and its bootstrap standard error (NaN if nboot = 0)."""
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan, np.nan
    v = float(np.percentile(x, 90))
    if nboot <= 0 or x.size < 2:
        return v, np.nan
    b = []
    step = max(1, int(2e7 // x.size))                       # resamples per chunk (memory)
    for i in range(0, nboot, step):
        k = min(step, nboot - i)
        b.append(np.percentile(x[rng.integers(0, x.size, (k, x.size))], 90, axis=1))
    return v, float(np.std(np.concatenate(b)))


def quant_stats(q, mask=None, nboot=0, seed=0):
    """Numbers of one set of rows (q from row_quants, restricted to mask): n, the 90th percentiles
    of share, dz and dm with bootstrap standard errors (nboot > 0), big = % of rows whose share
    changes by more than BIG_SHARE_PTS points, odiff = % whose outlier status changes (rows with
    z_spec only; n_spec of them)."""
    if mask is not None:
        q = {k: v[mask] for k, v in q.items()}
    rng = np.random.default_rng(seed)
    out = dict(n=int(q["share"].size))
    for k in P90_KEYS:
        out[k], out[k + "_err"] = _p90(q[k], nboot, rng)
    s = q["share"][np.isfinite(q["share"])]
    out["big"] = float(100 * np.mean(s > BIG_SHARE_PTS)) if s.size else np.nan
    o = q["odiff"][np.isfinite(q["odiff"])]
    out["odiff"] = float(100 * o.mean()) if o.size else np.nan
    out["n_spec"] = int(o.size)
    return out


def within_seed(rw, sd, tol=TOL_ERR):
    """Each of the three 90th percentiles of the re-weighted rows at most the seed pairs' plus tol
    times the two standard errors in quadrature (None where nothing to compare or a set too small
    for a standard error)."""
    ok = []
    for k in P90_KEYS:
        a, b = rw.get(k, np.nan), sd.get(k, np.nan)
        if not (np.isfinite(a) and np.isfinite(b)):
            continue
        ea, eb = rw.get(k + "_err", np.nan), sd.get(k + "_err", np.nan)
        if not (np.isfinite(ea) and np.isfinite(eb)):
            return None
        ok.append(a <= b + tol * math.hypot(ea, eb))
    return all(ok) if ok else None


def matched_pairs(rows):
    """[(re-weighted row, seed row)]: each re-weighted row A -> B (not refused, galaxy not
    excluded) with the seed pair of the TARGET prior B of the same galaxy (B's seed 1 vs seed 0),
    where there is one."""
    seed = {(r["field"], r["id"], r["prior_b"]): r for r in rows
            if r["kind"] == "seed_ref" and not r["excluded"]}
    out = []
    for r in rows:
        if r["kind"] == "reweight" and not r["refused"] and not r["excluded"]:
            s = seed.get((r["field"], r["id"], r["prior_b"]))
            if s is not None:
                out.append((r, s))
    return out


def fbin_table(R, S=None, nboot=0, seed=0):
    """Per F bin of the rows R (by their ess_frac): dict(lo, hi, label, rw = quant_stats of R and,
    if S is given (S[i] the seed row matched to R[i]), seed = quant_stats of S, ok =
    within_seed)."""
    qr = row_quants(R)
    qs = row_quants(S) if S is not None else None
    ib = fbin_index(_arr(R, "ess_frac"))
    out = []
    for j, (lo, hi) in enumerate(zip(F_BINS[:-1], F_BINS[1:])):
        m = ib == j
        b = dict(lo=lo, hi=hi, label=FBIN_LABELS[j], rw=quant_stats(qr, m, nboot, seed + j))
        if qs is not None:
            b["seed"] = quant_stats(qs, m, nboot, seed + 100 + j)
            b["ok"] = within_seed(b["rw"], b["seed"]) if b["rw"]["n"] else None
        out.append(b)
    return out


def refit_share(rows, frac, zkey="zbin", priors=None):
    """Weighted share (%) of re-weighted rows that need a refit (not trusted, refused ones
    included) per ordered pair (A, B) and z bin (row column zkey): {(A, B, z): (%, rows)} with z in
    ZBIN_LABELS + ["all"]; ("all pairs", "", z) pools the pairs. Weights: the row column weight."""
    RWR = [r for r in rows if r["kind"] == "reweight"]
    priors = priors or list(dict.fromkeys([r["prior_a"] for r in RWR] + [r["prior_b"] for r in RWR]))
    groups = [(pa, pb) for pa in priors for pb in priors if pa != pb] + [("all pairs", "")]
    out = {}
    for pa, pb in groups:
        R = RWR if pa == "all pairs" else [r for r in RWR if r["prior_a"] == pa and r["prior_b"] == pb]
        for z in ZBIN_LABELS + ["all"]:
            Z = R if z == "all" else [r for r in R if r.get(zkey) == z]
            w = _arr(Z, "weight")
            w = np.where(np.isfinite(w), w, 1.0)
            refit = np.array([not is_trusted(r, frac) for r in Z], float)
            out[(pa, pb, z)] = (float(100 * np.sum(w * refit) / np.sum(w)) if Z and np.sum(w) > 0 else np.nan,
                                len(Z))
    return out


def macfits_essfrac(path, old="old_N4000", store="store_N2000_b0.7"):
    """From a macfits_rows.csv: per (field, id, source, target) the ESS fraction (ess / ess_store)
    of the store re-weighted to the target (comparison thinned_rw_vs_ref) for the old draws and for
    one store configuration -> (keys, f_old, f_store), galaxy-directions with both only."""
    by = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if r["comparison"] != "thinned_rw_vs_ref" or r["config"] not in (old, store):
                continue
            e, e0 = SN._num(r["ess"]), SN._num(r["ess_store"])
            by.setdefault((r["field"], r["id"], r["source"], r["target"]), {})[r["config"]] = \
                e / e0 if e0 > 0 else np.nan
    keys = sorted(k for k, v in by.items() if old in v and store in v)
    return keys, np.array([by[k][old] for k in keys], float), np.array([by[k][store] for k in keys], float)


def _cell(v, nd=1):
    return f"{v:.{nd}f}" if np.isfinite(v) else "-"


def _pm(v, e, nd):
    return f"{v:.{nd}f}" + (f"+-{e:.{nd}f}" if np.isfinite(e) else "") if np.isfinite(v) else "-"


def _stat_cols(s, errs=True):
    """One set's numbers as table cells (see _STAT_HDR)."""
    return (f"{s['n']:>7}  {(_pm(s['share'], s['share_err'], 1) if errs else _cell(s['share'])):>12}"
            f"{_cell(s['big']):>9}  {(_pm(s['dz'], s['dz_err'], 2) if errs else _cell(s['dz'], 2)):>12}"
            f"  {(_pm(s['dm'], s['dm_err'], 3) if errs else _cell(s['dm'], 3)):>14}"
            f"{_cell(s['odiff']):>10}")


_STAT_HDR = (f"{'rows':>7}  {'share p90':>12}{'>15pts %':>9}  {'|dz50|/w p90':>12}  {'|dlogM| p90':>14}"
             f"{'outl.chg%':>10}")


def stage2_analysis(rows, a):
    """The analysis (module doc, sections A-F, G with --macfits-rows) -> (text, info for the plots)."""
    L = []
    say = L.append
    frac = a.min_ess_frac
    excl = sorted({(r["field"], r["id"]) for r in rows if r["excluded"]})
    RWR = [r for r in rows if r["kind"] == "reweight"]
    SR = [r for r in rows if r["kind"] == "seed_ref"]
    gals = {(r["field"], r["id"]) for r in rows}
    say("P1 stage 2: when can a fit be re-weighted to another prior instead of refitted?")
    say(f"{len(gals)} galaxies; {len(RWR)} re-weighted pairs ({sum(bool(r['refused']) for r in RWR)} "
        f"refused); {len(SR)} seed pairs ({', '.join(a.seed_ref)} seed 1 vs seed 0).")
    say(f"Left out (--exclude): {', '.join(f'{f} {i}' for f, i in excl) or 'none'}.")
    mism = [r for r in RWR if r.get("prior_file_matches_b") is False]
    if mism:
        say(f"WARNING: in {len(mism)} pairs the prior file differs from the prior B's own fit used.")
    say(f"Criterion: f = ESS after / ESS before re-weighting; trusted (re-weight) if f >= {frac:g}, "
        "else refit.")
    say("Per row: share change = largest change of a solution's share (percentage points); |dz50|/w = "
        "z50 shift as a fraction of B's z84 - z16; |dlogM| = log M50 shift (dex); outl.chg% = % of rows "
        f"whose outlier status (|z50 - z_spec| / (1 + z_spec) > {OUTLIER_CUT:g}) changes (z_spec rows "
        f"only). p90 = 90th percentile +- bootstrap standard error ({N_BOOT} resamples).")
    use = [r for r in RWR if not r["refused"] and not r["excluded"]]
    sr_use = [r for r in SR if not r["excluded"]]
    # A. matched
    M = matched_pairs(rows)
    MR, MS = [m[0] for m in M], [m[1] for m in M]
    tabA = fbin_table(MR, MS, N_BOOT) if M else []
    say("\nA. Re-weighted A -> B against the seed pair of the target B, same galaxies (matched), per f bin")
    say(f"   {len(M)} of {len(use)} re-weighted rows matched: {len({(r['field'], r['id']) for r in MR})} "
        f"galaxies, {len({(r['field'], r['id'], r['prior_b']) for r in MR})} galaxy-targets "
        f"(targets with seed pairs: {', '.join(a.seed_ref)}).")
    say(f"   {'f bin':<10}{'who':<9}" + _STAT_HDR + "  within seed?")
    for b in tabA:
        if not b["rw"]["n"]:
            continue
        say(f"   {b['label']:<10}{'re-wt':<9}" + _stat_cols(b["rw"]))
        say(f"   {'':<10}{'seed':<9}" + _stat_cols(b["seed"]) + "  "
            + {True: "yes", False: "NO", None: "-"}[b["ok"]])
    hiA = loA = None
    if M:
        f_m = _arr(MR, "ess_frac")
        qr, qs = row_quants(MR), row_quants(MS)
        hiA = (quant_stats(qr, f_m >= frac, N_BOOT, 7), quant_stats(qs, f_m >= frac, N_BOOT, 8))
        loA = (quant_stats(qr, f_m < frac, N_BOOT, 9), quant_stats(qs, f_m < frac, N_BOOT, 10))
        for lab, (sr_, ss_) in ((f"f >= {frac:g}", hiA), (f"f < {frac:g}", loA)):
            say(f"   {lab:<10}{'re-wt':<9}" + _stat_cols(sr_))
            say(f"   {'':<10}{'seed':<9}" + _stat_cols(ss_) + "  "
                + {True: "yes", False: "NO", None: "-"}[within_seed(sr_, ss_) if sr_["n"] else None])
    say(f"   ('within seed?': each p90 of the re-weighted rows at most the seed pairs' plus {TOL_ERR:g} "
        "times the two standard errors in quadrature)")
    # B. all rows
    say("\nB. All re-weighted rows (not matched), per f bin; the seed pairs over all seed rows")
    for name, sel in (("all rows", lambda r: True), ("multi-solution rows (n_seg > 1)",
                                                      lambda r: SN._num(r.get("n_seg")) > 1)):
        R = [r for r in use if sel(r)]
        S = [r for r in sr_use if sel(r)]
        say(f"   {name}:")
        say(f"   {'f bin':<19}" + _STAT_HDR)
        for b in fbin_table(R):
            if b["rw"]["n"]:
                say(f"   {b['label']:<19}" + _stat_cols(b["rw"], errs=False))
        if S:
            say(f"   {'seed pairs':<19}" + _stat_cols(quant_stats(row_quants(S)), errs=False))
    # C. k-hat
    say(f"\nC. k-hat check among rows with f >= {frac:g} (matched seed pairs where there are some)")
    say(f"   {'k-hat':<10}{'who':<9}" + _STAT_HDR)
    for lab, sel in ((f"<= {KHAT_LIMIT:g}", lambda k: k <= KHAT_LIMIT), (f"> {KHAT_LIMIT:g}", lambda k: k > KHAT_LIMIT)):
        R = [r for r in use if SN._num(r.get("ess_frac")) >= frac and sel(SN._num(r.get("khat")))]
        Mk = [(r, s) for r, s in M if SN._num(r.get("ess_frac")) >= frac and sel(SN._num(r.get("khat")))]
        say(f"   {lab:<10}{'re-wt':<9}" + _stat_cols(quant_stats(row_quants(R), nboot=N_BOOT, seed=21)))
        if Mk:
            say(f"   {'':<10}{'matched':<9}" + _stat_cols(quant_stats(row_quants([m[0] for m in Mk]),
                                                                       nboot=N_BOOT, seed=22)))
            say(f"   {'':<10}{'seed':<9}" + _stat_cols(quant_stats(row_quants([m[1] for m in Mk]),
                                                                    nboot=N_BOOT, seed=23)))
    # D. refit share
    has_spec = any(np.isfinite(SN._num(r.get("z_spec"))) and SN._num(r.get("z_spec")) > 0 for r in rows)
    zfrom = a.zbin_from if a.zbin_from != "auto" else ("spec" if has_spec else "photo")
    zkey = "zbin" if zfrom == "spec" else "zbin_photo"
    zname = "z_spec" if zfrom == "spec" else f"photo-z (z50 of the {a.photoz_prior} fit)"
    share = refit_share(rows, frac, zkey, a.priors)
    wtxt = (f"weighted by the set's '{a.weight_col}' column" if any(SN._num(r.get("weight")) != 1.0 for r in RWR)
            else "unweighted (all weights 1)")
    say(f"\nD. Refit share (%) per ordered pair A -> B and {zname} bin: f < {frac:g} or refused; {wtxt}")
    groups = [(pa, pb) for pa in a.priors for pb in a.priors if pa != pb] + [("all pairs", "")]
    say(f"   {'A -> B':<48}" + "".join(f"{z:>8}" for z in ZBIN_LABELS) + f"{'all':>8}")
    for pa, pb in groups:
        if share[(pa, pb, "all")][1] == 0:
            continue
        say(f"   {(pa + ' -> ' + pb) if pb else pa:<48}"
            + "".join(f"{_cell(share[(pa, pb, z)][0]):>8}" for z in ZBIN_LABELS + ["all"]))
    gz = {}
    for r in RWR:
        gz.setdefault(r.get(zkey, ""), set()).add((r["field"], r["id"]))
    say("   galaxies per bin: " + ", ".join(f"{z} {len(gz.get(z, ()))}" for z in ZBIN_LABELS)
        + (f", no bin {len(gz[''])}" if gz.get("") else ""))
    for r in RWR:
        r["trusted"] = is_trusted(r, frac)
    # E. photo-z
    if has_spec:
        say("\nE. Photo-z (z50 vs z_spec) per z_spec bin: B's own fits vs the combined product (A "
            "re-weighted to B where trusted, B's own fit where not)")
        say("   cell: outlier % / NMAD x 100, outliers k / galaxies N")
        import photoz_metrics as PM
        for pb in a.priors:
            own = {}
            for r in RWR:
                zs = SN._num(r.get("z_spec"))
                if r["prior_b"] == pb and np.isfinite(SN._num(r.get("z50_b"))) and np.isfinite(zs) and zs > 0:
                    own[(r["field"], r["id"])] = (zs, r["z50_b"], zbin_of(zs))
            if not own:
                continue

            def cells(zz):
                out = []
                for z in ZBIN_LABELS + ["all"]:
                    v = [(zs, ze) for zs, ze, zb in zz.values() if z == "all" or zb == z]
                    if not v:
                        out.append("-")
                        continue
                    m = PM.metrics(np.array([x[0] for x in v]), np.array([x[1] for x in v]), nboot=0)
                    out.append(f"{100 * m['f_out']:.1f}/{100 * m['nmad']:.2f} {m['n_out']}/{m['N']}")
                return out
            lines = [("own fits", cells(own))]
            for pa in a.priors:
                if pa == pb:
                    continue
                comb = dict(own)
                n_rw = 0
                for r in RWR:
                    k = (r["field"], r["id"])
                    if r["prior_a"] == pa and r["prior_b"] == pb and r["trusted"] and k in comb:
                        comb[k] = (comb[k][0], r["z50_a"], comb[k][2])
                        n_rw += 1
                lines.append((f"{pa} ({n_rw} rw)", cells(comb)))
            wd = max(len(c) for _, cc in lines for c in cc) + 2
            wl = max(len(n) for n, _ in lines) + 2
            say(f"   target {pb}:")
            say(f"     {'source':<{wl}}" + "".join(f"{z:>{wd}}" for z in ZBIN_LABELS + ["all"]))
            for n, cc in lines:
                say(f"     {n:<{wl}}" + "".join(f"{c:>{wd}}" for c in cc))
    # F. log Z check
    v = _arr([r for r in use if r["trusted"]], "dlogZ_resid_norm")
    s = _arr(sr_use, "dlogZ_resid_norm")
    if v.size:
        say(f"\nF. log Z check, trusted rows: (re-weighted log Z - own log Z) / (quoted errors x 1.5, x 2.5 at "
            f"S/N >= 50): median |.| {np.nanmedian(np.abs(v)):.2f}, 90th percentile {np.nanpercentile(np.abs(v), 90):.2f}"
            + (f"; seed pairs: {np.nanmedian(np.abs(s)):.2f}, {np.nanpercentile(np.abs(s), 90):.2f}" if s.size else "")
            + " (0.67 and 1.64 for honest errors).")
    # G. store vs old draws (macfits)
    mac = None
    if a.macfits_rows:
        mac = macfits_essfrac(a.macfits_rows)
        keys, fo, fs = mac
        if keys:
            ok = np.isfinite(fo) & np.isfinite(fs) & (fo > 0)
            flip = int(np.sum(ok & ((fo >= frac) != (fs >= frac))))
            say(f"\nG. ESS after / before re-weighting, store (N 2000, beta 0.7) vs the old 4,000 draws "
                f"({os.path.basename(a.macfits_rows)}, {len(keys)} galaxy-directions): median ratio store / old "
                f"{np.median(fs[ok] / fo[ok]):.2f}; on opposite sides of {frac:g} in {flip}.")
    return "\n".join(L) + "\n", dict(tabA=tabA, hiA=hiA, loA=loA, share=share, groups=groups, zname=zname,
                                     frac=frac, mac=mac, n_match=len(M))


def _conclusion(info):
    """The plain-words conclusion of the matched comparison (for the plot's title)."""
    frac, hi, tab = info["frac"], info["hiA"], info["tabA"]
    if not hi or not hi[0]["n"]:
        return f"no matched rows with ESS after / before >= {frac:g}"
    ok = within_seed(*hi)
    below = [b for b in tab if b["hi"] <= frac + 1e-9 and b["rw"]["n"] and b["ok"] is not None]
    nb = sum(not b["ok"] for b in below)
    t = (f"at ESS after / before >= {frac:g} re-weighting differs from the target's own fit "
         + ("no more than its two seeds do" if ok else "MORE than its two seeds do"))
    if below:
        t += f"; below {frac:g}, {nb} of {len(below)} bins differ more"
    return t


def stage2_plots(info, a, out):
    plt = _plt()
    files = []
    frac = info["frac"]
    # 1. matched re-weighted vs seed pairs per f bin
    tab = [b for b in info["tabA"] if b["rw"]["n"]]
    if tab:
        fig, axes = plt.subplots(1, 3, figsize=(18, 5.8))
        x = np.array([0.5 * (b["lo"] + min(b["hi"], 1.0)) for b in tab])
        labs = {"share": "90th percentile of the share change\n(percentage points)",
                "dz": "90th percentile of |z50 shift| / (z84 - z16)",
                "dm": "90th percentile of |log M50 shift| (dex)"}
        for ax, k in zip(axes, P90_KEYS):
            for who, col, off, name in (("rw", COLORS[0], -0.007, "re-weighted A -> B vs B's own fit"),
                                        ("seed", COLORS[1], 0.007, "B's seed 1 vs seed 0, same galaxies")):
                y = np.array([b[who][k] for b in tab], float)
                e = np.array([b[who][k + "_err"] for b in tab], float)
                ax.errorbar(x + off, y, e, color=col, marker="o", ms=6, lw=1.8, capsize=3, label=name)
            ax.axvline(frac, color="k", lw=1, ls="-.", label=f"threshold {frac:g}")
            for xx, b in zip(x, tab):
                ax.annotate(f"{b['rw']['n']}", (xx, 1), xycoords=("data", "axes fraction"), xytext=(0, -12),
                            textcoords="offset points", ha="center", fontsize=8, color="0.35")
            ax.set_xlim(0, 1)
            ax.set_ylim(bottom=0)
            ax.set_xlabel("ESS after / ESS before re-weighting")
            ax.set_ylabel(labs[k])
            ax.grid(alpha=0.25)
        axes[0].legend(loc="center right", fontsize=9)
        fig.suptitle(f"Matched re-weighted vs seed pairs ({info['n_match']} rows; numbers: rows per bin; "
                     f"bars: bootstrap standard errors)\n{_conclusion(info)}", fontsize=13)
        fig.tight_layout()
        p = os.path.join(out, "stage2_matched_vs_seed.png")
        fig.savefig(p, dpi=130)
        plt.close(fig)
        files.append(p)
    # 2. refit share per pair and z bin
    groups = [g for g in info["groups"] if info["share"][(g[0], g[1], "all")][1] > 0]
    if groups:
        zl = ZBIN_LABELS + ["all"]
        Mx = np.array([[info["share"][(pa, pb, z)][0] for z in zl] for pa, pb in groups], float)
        fig, ax = plt.subplots(figsize=(13, 0.42 * len(groups) + 2.4))
        vmax = max(np.nanmax(Mx) if np.isfinite(Mx).any() else 1.0, 1.0)
        im = ax.imshow(Mx, vmin=0, vmax=vmax, cmap="Oranges", aspect="auto")
        for i in range(Mx.shape[0]):
            for j in range(Mx.shape[1]):
                if np.isfinite(Mx[i, j]):
                    ax.text(j, i, f"{Mx[i, j]:.1f}", ha="center", va="center", fontsize=9,
                            color="white" if Mx[i, j] > 0.6 * vmax else "black")
        ax.set_xticks(range(len(zl)))
        ax.set_xticklabels(zl)
        ax.set_yticks(range(len(groups)))
        ax.set_yticklabels([f"{pa} -> {pb}" if pb else pa for pa, pb in groups], fontsize=9)
        ax.set_xlabel(f"{info['zname']} bin")
        fig.colorbar(im, ax=ax, label="refit share (%)")
        allv = Mx[[i for i, g in enumerate(groups) if g[1]], -1]
        ax.set_title(f"Refits needed (ESS after / before < {frac:g}): {np.nanmin(allv):.1f}-{np.nanmax(allv):.1f}% "
                     f"of fits overall, depending on the prior change")
        fig.tight_layout()
        p = os.path.join(out, "stage2_refit_share.png")
        fig.savefig(p, dpi=130)
        plt.close(fig)
        files.append(p)
    # 3. store vs old draws (macfits)
    if info["mac"] and info["mac"][0]:
        keys, fo, fs = info["mac"]
        ok = np.isfinite(fo) & np.isfinite(fs) & (fo > 0)
        fig, ax = plt.subplots(figsize=(6.6, 6.4))
        ax.plot([0, 1.05], [0, 1.05], color=GREY, lw=1, label="1:1")
        ax.axvline(frac, color="k", lw=1, ls="-.")
        ax.axhline(frac, color="k", lw=1, ls="-.", label=f"threshold {frac:g}")
        ax.scatter(fo[ok], fs[ok], s=28, color=COLORS[0], alpha=0.7, lw=0, label="galaxy-direction")
        ax.set_xlim(0, 1.05)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("ESS after / before, old 4,000 draws")
        ax.set_ylabel("ESS after / before, store (N 2000, beta 0.7)")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left", fontsize=9)
        ax.set_title(f"Store vs old draws: median ratio {np.median(fs[ok] / fo[ok]):.2f} "
                     f"({int(ok.sum())} galaxy-directions)", fontsize=12)
        fig.tight_layout()
        p = os.path.join(out, "store_vs_draws_essfrac.png")
        fig.savefig(p, dpi=130)
        plt.close(fig)
        files.append(p)
    return files


def run_stage2(a):
    t0 = time.time()
    a.priors = [p.strip() for p in a.priors.split(",")]
    a.seed_ref = [p.strip() for p in a.seed_ref.split(",") if p.strip()]
    for p in a.priors:
        if not has_prior_file(a.prior_dir, p):
            raise SystemExit(f"no prior file {prior_file_name(p)} in {a.prior_dir}")
    os.makedirs(a.out, exist_ok=True)
    idx, n_json = index_fits(a.results, set(a.priors))
    print(f"stage2: {n_json} fit summaries read, {len(idx)} galaxies ({time.time() - t0:.0f} s)")
    sset = read_set(a.set) if a.set else None
    excl = parse_exclude(a.exclude)
    infos, cats = {}, {}
    for key, fits in idx.items():
        sl = next(iter(fits.values()))[0]
        srow = (sset or {}).get((key[0].upper(), key[1]))
        if sset is not None and srow is None:
            continue
        # with a set, its values (NaN where it has no such column); without, z_spec from the JSON
        zs = SN._num(srow.get("z_spec")) if srow else SN._num((sl.get("photometry") or {}).get("z_spec"))
        snr = SN._num(srow.get("snr_tot", srow.get("snr"))) if srow else np.nan
        w = SN._num(srow.get(a.weight_col)) if srow else np.nan
        infos[key] = dict(z_spec=zs, mag444=SN._num(srow.get("mag444")) if srow else np.nan,
                          half=(srow or {}).get("half", ""), role=(srow or {}).get("role", ""),
                          excluded=is_excluded(key, excl), snr=snr,
                          weight=w if np.isfinite(w) else 1.0)
        cats[key] = ((srow or {}).get("catalog_file") or sl.get("catalog"), key[1])
    if sset is not None:
        print(f"  {len(infos)} of them in the set {os.path.basename(a.set)} ({len(sset)} rows)")
    if a.catalogs:
        snr = snr_table(a.catalogs, cats)
        for k in infos:
            infos[k]["snr"] = snr.get(k, np.nan)
    elif not any(np.isfinite(v["snr"]) for v in infos.values()):
        print("  no --catalogs and no snr_tot or snr column in the set: S/N unknown (seed sigma NaN)")
    tasks = [(k, idx[k], a.priors, a.prior_dir, infos[k], a.seed_ref) for k in sorted(infos)]
    rows = []
    done = 0
    t1 = time.time()
    if a.jobs > 1:
        with ProcessPoolExecutor(max_workers=a.jobs) as ex:
            for rr in ex.map(stage2_galaxy, tasks, chunksize=8):
                rows += rr
                done += 1
                if done % 500 == 0:
                    print(f"  {done}/{len(tasks)} galaxies ({time.time() - t1:.0f} s)", flush=True)
    else:
        for t in tasks:
            rows += stage2_galaxy(t)
    print(f"  {len(rows)} rows from {len(tasks)} galaxies ({time.time() - t1:.0f} s)")
    add_derived(rows, a.photoz_prior)
    cols = write_rows(os.path.join(a.out, "stage2_rows.csv"), rows, list(STAGE2_COLS))
    try:
        import pandas as pd
        df = pd.DataFrame([{k: r.get(k, None) for k in cols} for r in rows])
        for c in ("reason", "pieces", "half", "role", "zbin", "zbin_photo", "snr_class", "status_a", "status_b"):
            if c in df:
                df[c] = df[c].astype(str)
        df.to_parquet(os.path.join(a.out, "stage2_rows.parquet"), index=False)
    except Exception as e:                                   # pyarrow missing etc.: CSV only
        print(f"  (no parquet: {e.__class__.__name__})")
    text, info = stage2_analysis(rows, a)
    with open(os.path.join(a.out, "stage2_summary.txt"), "w") as fh:
        fh.write(text)
    print(text)
    files = stage2_plots(info, a, a.out)
    print(f"-> {a.out}: stage2_rows.csv, stage2_summary.txt, " + ", ".join(os.path.basename(f) for f in files)
          + f" ({time.time() - t0:.0f} s)")
    return rows, info


# ============================================================== command line
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("macfits", help="choose the store's N and beta from fits with full samples")
    m.add_argument("fits", help="folder of fits with the full .npz (<id>_<prior>_seed0.json/.npz)")
    m.add_argument("--priors", default="production,tophat", help="comma-separated prior tags")
    m.add_argument("--catalogs", default=None, help="folder of the catalogues (for the total S/N)")
    m.add_argument("--snr-csv", default=None, help="a CSV with id, snr_tot (e.g. the benchmark sample): "
                                                   "S/N where no catalogue gives it")
    m.add_argument("--prior-dir", default=None, help="folder of the prior files (default: each "
                                                     "target fit's stored prior)")
    m.add_argument("--n-seeds", type=int, default=30, help="store seeds per configuration")
    m.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    m.add_argument("--out", required=True)
    s = sub.add_parser("stage2", help="check the ESS-fraction rule for re-weight or refit on fits under "
                                      "several priors")
    s.add_argument("results", help="shard folder (<run>/shards) or a plain folder of fits")
    s.add_argument("--prior-dir", required=True, help="folder of the prior files priors_<prior>.toml")
    s.add_argument("--priors", default=",".join(DEFAULT_PRIORS_STAGE2))
    s.add_argument("--seed-ref", default="production", help="priors whose seed 1 vs seed 0 is the reference")
    s.add_argument("--set", default=None, help="the set CSV (field,id and any of z_spec,mag444,half,role,"
                                               "catalog_file,snr_tot or snr,weight); default: every galaxy, "
                                               "z_spec from the JSONs")
    s.add_argument("--catalogs", default=None, help="folder of the catalogues (for the total S/N; "
                                                    "without it, the set's snr_tot or snr column)")
    s.add_argument("--exclude", default=DEFAULT_EXCLUDE, help="FIELD:ID,... left out of the comparisons "
                                                              "(default: the four missed-solution galaxies)")
    s.add_argument("--min-ess-frac", type=float, default=RW.MIN_ESS_FRAC,
                   help="refit if ESS after / ESS before re-weighting is below this (default: reweight.py's "
                        f"{RW.MIN_ESS_FRAC:g})")
    s.add_argument("--zbin-from", choices=("auto", "spec", "photo"), default="auto",
                   help="z bins of the refit table: z_spec, or the --photoz-prior fit's z50 (auto: z_spec "
                        "if any row has one)")
    s.add_argument("--photoz-prior", default="production", help="prior whose seed-0 z50 gives the photo-z bin")
    s.add_argument("--weight-col", default="weight", help="set column with each galaxy's weight in the "
                                                          "refit share (1 if absent)")
    s.add_argument("--macfits-rows", default=None, help="a macfits_rows.csv: also compare the ESS fraction "
                                                        "of the store with the old draws")
    s.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "macfits":
        return run_macfits(a)
    return run_stage2(a)


if __name__ == "__main__":
    main()
