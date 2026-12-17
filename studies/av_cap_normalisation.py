"""The A_V cap normalised at each stellar mass ("option b") against the cap as fits apply it
("option a"), measured by re-weighting finished fits. A study, not a products tool: it reads
fits, it does not fit, and the fit code is not changed. Public and reusable: no survey paths or
galaxy data live here; folders and tables come by argument and every output goes to --out.

    python studies/av_cap_normalisation.py prior   --prior PRIOR.toml --out OUT
    python studies/av_cap_normalisation.py specz   SOURCE [SOURCE ...] --set SET.csv --prior PRIOR.toml
                                [--via OLD.toml] [--classes CLASSES.csv] [--more-fits FOLDER]
                                [--assume-prior FILE] [--jobs J] --out OUT
    python studies/av_cap_normalisation.py catalog SOURCE [SOURCE ...] --set SET.csv --prior PRIOR.toml
                                [--via OLD.toml] [--assume-prior FILE] [--jobs J] --out OUT
    (run from the repository root with PYTHONPATH=. and EFSPS_PARENT set)

Expected run time (Intel Mac, 16 cores, --jobs 8, fits on a local disk): prior ~2 s; specz on
~4,400 galaxies (~10,300 fits of 4,000-point stores, plus a plain folder for the classes) ~20 s;
catalog on ~1,600 galaxies (~3,500 fits) ~10 s. Single-threaded about 5x longer.

The cap and the two options
---------------------------
A prior file's av_cap multiplies the dust2 prior (uniform on [lo, hi], the final bounds) by
    w(d; M) = 1 for d <= d_max(M),   exp(-(d - d_max(M))^2 / (2 s^2)) above
(apply_priors.ceiling_np / lnw_np; d_max and s in dust2 units from PriorFile.dust_cap()). At
stellar mass M the fraction of the dust2 prior that survives the cap is
    N(M) = (1 / (hi - lo)) int_lo^hi w(d; M) dd
         = [d + s sqrt(pi/2) erf((hi - d) / (sqrt(2) s)) - lo] / (hi - lo),   d = min(d_max(M), hi).
(a) what fits do: w with one global constant. The effective prior on log M at redshift z is the
    file's p(log M | z) x N(M) / C(z), C(z) = int p(log M | z) N(M) dlog M.
(b) the cap normalised at each mass: w(d; M) / N(M). The prior on log M is the file's.
(b) differs from (a) by a pure re-weight: every posterior point gets a factor 1 / N(log M).

Routes from a finished fit (the fit chosen by the prior sha256 stored in its JSON, never by
its name; a fit without a stored prior only with --assume-prior, and the row says so):
  direct  a fit under --prior:  ln r_a = 0,  ln r_b = -ln N(log M)
  via     a fit under --via:    ln r_a = reweight.log_ratio(draws, via, prior) (the pieces that
          differ; a cap that is the same in both cancels),  ln r_b = ln r_a - ln N(log M)
Weights: reweight.reweight_with_log_ratio; f = ESS after / ESS before (Kish). A re-weighting is
trusted when f >= reweight.MIN_ESS_FRAC (0.5). Per galaxy and seed, (a) is the direct fit's
stored posterior (the via fit re-weighted if there is no direct fit and its f_a >= 0.5); (b) the
direct fit if f_b >= 0.5, else the via fit if its f_b >= 0.5, else the galaxy "needs a refit"
and is left out of every (a)-vs-(b) number (counted).

Per fit (one CSV row per galaxy x fit): f_a, f_b, k-hat; z16/50/84 and log M 50 under (a) and
(b) (utils.weighted_quantiles, the fit summary's interpolation); P(z >= 9), P(z > 7), P(z < 1),
P(z < 1 and log M < 8); with a spec-z the share within |z - z_spec| / (1 + z_spec) < 0.15
(p_true); z50 and log M 50 under the fit's own prior from its stored draws (z50_fit) and from
its JSON summary (z50_json).

prior
-----
N(M) at log M 6 to 12.5 analytic and by numerical integration over dust2 (must agree to 1e-4);
p(log M | z) of the file (reweight.mass_prior(cfg).log_pdf) and the effective (a) one at z
0.5, 3, 8, 12; C(z) over the redshift range and ln of its average over the z prior; the prior
mass below 10^9 under the file and under (a). Outputs prior_summary.txt, prior_N.csv,
prior_mass.csv, prior_Cz.csv.

specz
-----
SOURCE: shard folders (shards.py, read in place) or plain folders of fits (<id>_<tag>_seed<S>
.json + _draws.npz). SET: field,id,z_spec,mag444,role (role 'core': the outlier and sigma_NMAD
numbers; every row: the counts). Outlier: |dz| > 0.15, dz = (z50 - z_spec) / (1 + z_spec);
sigma_NMAD = 1.48 median(|dz - median dz|) (photoz_metrics). Seed 0 is the main comparison;
seed 1 where it exists gives the yardstick (the same comparisons between two seeds). Tables:
trust (f), outlier % and sigma_NMAD by z_spec bin for (a) from the JSON z50, (a) and (b) from
draw medians; real z >= 9 found, wrong photo-z >= 9 picks, faint (F444W > 26) z < 1 missed;
fixed / broken (a) -> (b) by z bin and F444W bin; the seed yardstick; mean share at the true z;
route agreement. --classes (class,field,id,z_spec,mag444): a table galaxy by galaxy grouped by
class; class galaxies with no fit in the SOURCEs are looked for in --more-fits (a plain
folder), and listed as "no stored fit" if not found there either. Outputs specz_summary.txt,
specz_fits.csv, specz_galaxies.csv, specz_bins.csv, specz_flips.csv, specz_classes.csv.

catalog
-------
SET: field,id,weight,mag,z_eazy (catalogue galaxies without spec-z, weighted to the
catalogue). Weighted numbers: % of galaxies whose z50 moves by > 0.15 (1 + z50_a) from (a) to
(b), up and down, by F444W bin; shares with z50 > 7, > 9, < 0.5, < 1; mean P(z > 7);
disagreement with eazy (z_eazy > 0 and finite) by > 0.15 (1 + z_eazy); median log M shift at
unchanged z in log M bins; yardstick: seed 1 vs seed 0 where it exists. Outputs
catalog_summary.txt, catalog_fits.csv, catalog_galaxies.csv, catalog_mag.csv.

Plots: studies/plot_av_cap_normalisation.py (from these CSVs). Tests:
studies/test_av_cap_normalisation.py.
"""
import argparse
import csv
import glob
import json
import math
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.special import erf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minerva_nss.priors import read_prior_file as FC          # noqa: E402
from minerva_nss.priors.apply_priors import ceiling_np, lnw_np  # noqa: E402
from minerva_nss.products import posterior_store as PS        # noqa: E402
from minerva_nss.products import reweight as RW               # noqa: E402
from minerva_nss.utils import parse_stem, weighted_quantiles  # noqa: E402
import photoz_metrics as PM                                   # noqa: E402
import seed_noise as SN                                       # noqa: E402

OUTLIER_CUT = PM.OUTLIER_CUT
MIN_ESS_FRAC = RW.MIN_ESS_FRAC
#: z_spec bins of the tables (left-closed); 7-9, 9-11 and > 11 always separate
Z_BINS = ((0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.5), (2.5, 4.0), (4.0, 5.5), (5.5, 7.0),
          (7.0, 9.0), (9.0, 11.0), (11.0, math.inf))
SPEC_MAG_BINS = tuple(PM.MAG_BINS)
CATALOG_MAG_BINS = ((-math.inf, 24.0), (24.0, 26.0), (26.0, 27.0), (27.0, 28.0), (28.0, 29.0),
                    (29.0, math.inf))
LOGM_BINS = ((6.0, 8.0), (8.0, 9.0), (9.0, math.inf))
#: the per-fit probabilities: name -> (z range, log M upper limit)
Z_HIGH, Z_VERY_HIGH, Z_LOW, LOGM_DWARF, FAINT_MAG = 7.0, 9.0, 1.0, 8.0, 26.0
#: prior part: the log M grid of the N(M) table, the redshifts of the p(log M | z) table
N_TABLE_LOGM = np.round(np.arange(6.0, 12.5001, 0.25), 4)
PM_TABLE_Z = (0.5, 3.0, 8.0, 12.0)
N_NUMERIC_POINTS = 400001
N_AGREE = 1e-4
OPTS = ("a", "b")
STATS = ("z16", "z50", "z84", "logm50", "p_z_ge_9", "p_z_gt_7", "p_z_lt_1", "p_lowz_dwarf",
         "p_true")


# ============================================================== the cap's surviving fraction
def _dust2_prior(cfg):
    p = cfg.params["dust2"]
    if p.status != "free" or p.prior != "uniform":
        raise ValueError(f"dust2 must be free with a uniform prior (got {p.status} {p.prior})")
    return (float(v) for v in cfg.final_bounds("dust2"))


def cap_survival(logm, cfg):
    """N(M): the fraction of cfg's dust2 prior that survives its A_V cap at log M (closed form;
    1 everywhere without a cap)."""
    m = np.asarray(logm, float)
    cap = cfg.dust_cap()
    if cap is None:
        return np.ones(m.shape)
    lo, hi = _dust2_prior(cfg)
    s = cap["dust2_width"]
    d = np.minimum(ceiling_np(m, cap), hi)
    d = np.maximum(d, lo)
    return (d - lo + s * math.sqrt(math.pi / 2) * erf((hi - d) / (math.sqrt(2) * s))) / (hi - lo)


def cap_survival_numeric(logm, cfg, n=N_NUMERIC_POINTS):
    """N(M) by the trapezoid rule over dust2 on n points (the check of cap_survival)."""
    cap = cfg.dust_cap()
    m = np.atleast_1d(np.asarray(logm, float))
    if cap is None:
        return np.ones(m.shape)
    lo, hi = _dust2_prior(cfg)
    dd = np.linspace(lo, hi, n)
    return np.array([np.trapezoid(np.exp(lnw_np(dd, np.full(n, x), cap)), dd) / (hi - lo)
                     for x in m])


def log_ratios(draws, fit_cfg, target_cfg):
    """(ln r_a, ln r_b, pieces) at every stored point of a fit made under fit_cfg: r_a takes it
    to target_cfg as fits apply it (option a; None when fit_cfg is target_cfg: no change),
    r_b to target_cfg with its cap normalised at each mass (option b). Raises
    reweight.Refused if the change cannot be re-weighted."""
    m = np.asarray(draws.column("logmass"), float)
    if fit_cfg.sha256 == target_cfg.sha256:
        lr_a, pieces = None, []
    else:
        pieces = RW.plan(fit_cfg, target_cfg)
        lr_a = RW.log_ratio(draws, fit_cfg, target_cfg, pieces)[0] if pieces else None
    lr_b = (0.0 if lr_a is None else lr_a) - np.log(cap_survival(m, target_cfg))
    return lr_a, lr_b, pieces


# ============================================================== one fit
def posterior_stats(draws, w, z_spec=None):
    """The numbers of one weighted posterior (STATS)."""
    z = np.asarray(draws.column("zred"), float)
    m = np.asarray(draws.column("logmass"), float)
    out = {}
    out["z16"], out["z50"], out["z84"] = weighted_quantiles(z, w, (0.16, 0.5, 0.84))
    out["logm50"] = weighted_quantiles(m, w, (0.5,))[0]
    out["p_z_ge_9"] = float(w[z >= Z_VERY_HIGH].sum())
    out["p_z_gt_7"] = float(w[z > Z_HIGH].sum())
    out["p_z_lt_1"] = float(w[z < Z_LOW].sum())
    out["p_lowz_dwarf"] = float(w[(z < Z_LOW) & (m < LOGM_DWARF)].sum())
    if z_spec is not None and np.isfinite(z_spec):
        out["p_true"] = float(w[np.abs(z - z_spec) / (1 + z_spec) < OUTLIER_CUT].sum())
    else:
        out["p_true"] = np.nan
    return out


def fit_row(draws, fit_cfg, target_cfg, z_spec=None):
    """f, k-hat and STATS under (a) and (b) for one fit's stored posterior, plus z50 / log M 50
    under the fit's own prior from the draws."""
    lr_a, lr_b, pieces = log_ratios(draws, fit_cfg, target_cfg)
    row = {"pieces": "+".join(pieces) or "none", "n_points": len(draws),
           "store_format": draws.format, "ess_store": draws.ess()}
    own = posterior_stats(draws, draws.weights)
    row["z50_fit"], row["logm50_fit"] = own["z50"], own["logm50"]
    for k, lr in (("a", lr_a), ("b", lr_b)):
        with np.errstate(all="ignore"):      # k-hat's Pareto fit on bounded weights
            w, info = RW.reweight_with_log_ratio(draws, lr)
        row[f"f_{k}"] = info["ess"] / info["ess_store"] if info["ess_store"] > 0 else 0.0
        row[f"khat_{k}"] = info["khat"]
        for s, v in posterior_stats(draws, w, z_spec).items():
            row[f"{s}_{k}"] = v
    return row


# ============================================================== reading the fits
_CFG = {}


def _cfg(path):
    if path not in _CFG:
        _CFG[path] = FC.load(path)
    return _CFG[path]


def _json_pct(js, name, i):
    p = (js.get("percentiles") or {}).get(name)
    try:
        return float(p[i])
    except (TypeError, IndexError, ValueError):
        return np.nan


def _one_fit(stem, js, get_draws, ctx, source):
    """A fit -> (row or None, skip reason or None)."""
    p = parse_stem(stem)
    if p is None or js.get("status") != "ok":
        return None, f"status {js.get('status')}"
    field = SN._field_of(js.get("catalog"))
    key = (field, str(js.get("id", p[0])))
    if key not in ctx["want"]:
        return None, None
    target = _cfg(ctx["prior"])
    assumed = js.get("prior") is None
    if assumed and not ctx.get("assume"):
        return None, "no stored prior (give --assume-prior)"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit_cfg = FC.prior_file_for_fit(js, priors=_cfg(ctx["assume"]) if assumed else None,
                                        what=stem)
    except FC.PriorFileError as e:
        return None, f"prior: {e}"
    if fit_cfg.sha256 == target.sha256:
        route = "direct"
    elif ctx.get("via") and fit_cfg.sha256 == _cfg(ctx["via"]).sha256:
        route = "via"
    else:
        return None, f"other prior sha256 {fit_cfg.sha256[:8]}"
    draws = get_draws()
    if draws is None:
        return None, "no _draws.npz"
    seed = (js.get("settings") or {}).get("seed", p[2])
    z_spec = ctx["want"][key]
    row = {"field": key[0], "id": key[1], "stem": stem, "source": source, "seed": int(seed),
           "route": route, "prior_tag": p[1], "prior_sha8": fit_cfg.sha256[:8],
           "assumed_prior": os.path.basename(ctx["assume"]) if assumed else "",
           "z_spec": z_spec, "z50_json": _json_pct(js, "zred", 1),
           "logm50_json": _json_pct(js, "logmass", 1)}
    try:
        row.update(fit_row(draws, fit_cfg, target, z_spec))
    except RW.Refused as e:
        return None, f"refused: {e}"
    return row, None


def read_task(task):
    """One shard or one list of plain-folder fits -> (rows, {skip reason: count})."""
    kind, src, what, ctx = task
    rows, skipped = [], {}

    def note(why):
        if why:
            skipped[why] = skipped.get(why, 0) + 1
    if kind == "shard":
        from minerva_nss.production_run import shards
        tar, idx = shards.paths(src, what)
        index = shards.read_index(idx)
        if index is None:
            return rows, {"unreadable shard index": 1}
        with open(tar, "rb") as fh:
            for stem, e in sorted(index["fits"].items()):
                p = parse_stem(stem)
                mm = e.get("m", {})
                if e.get("state") != "DONE" or p is None or ".json" not in mm:
                    continue
                if p[0] not in ctx["want_ids"]:
                    continue
                js = json.loads(shards.read_member(tar, mm[".json"], fh=fh))
                get = ((lambda r=mm["_draws.npz"]: PS.load_draws(shards.read_member(tar, r, fh=fh)))
                       if "_draws.npz" in mm else (lambda: None))
                row, why = _one_fit(stem, js, get, ctx, os.path.basename(os.path.dirname(
                    os.path.abspath(src))) or src)
                note(why)
                if row:
                    rows.append(row)
    else:
        for f in what:
            stem = os.path.basename(f)[:-5]
            try:
                with open(f) as fh:
                    js = json.load(fh)
            except (OSError, json.JSONDecodeError):
                note("unreadable json")
                continue
            if not isinstance(js, dict) or "status" not in js:
                continue
            dn = f[:-5] + "_draws.npz"
            row, why = _one_fit(stem, js, (lambda d=dn: PS.load_draws(d) if os.path.exists(d) else None),
                                ctx, os.path.basename(os.path.abspath(src)))
            note(why)
            if row:
                rows.append(row)
    return rows, skipped


def make_tasks(src, ctx, ids=None, chunk=200):
    """Reading tasks of one SOURCE (shards one by one; plain-folder JSONs in chunks), only the
    fits whose id is in ids (default: every wanted id)."""
    from minerva_nss.production_run import shards
    ids = ctx["want_ids"] if ids is None else ids
    names = shards.list_shards(src) if os.path.isdir(src) else []
    if names:
        return [("shard", src, n, ctx) for n in names]
    files = []
    for f in sorted(glob.glob(os.path.join(src, "*_seed*.json"))):
        p = parse_stem(os.path.basename(f)[:-5])
        if p is not None and p[0] in ids:
            files.append(f)
    return [("files", src, files[i:i + chunk], ctx) for i in range(0, len(files), chunk)]


def run_tasks(tasks, jobs):
    rows, skipped = [], {}
    if jobs <= 1:
        res = map(read_task, tasks)
    else:
        ex = ProcessPoolExecutor(max_workers=jobs)
        res = ex.map(read_task, tasks)
    for r, s in res:
        rows.extend(r)
        for k, v in s.items():
            skipped[k] = skipped.get(k, 0) + v
    if jobs > 1:
        ex.shutdown()
    return rows, skipped


def read_fits(sources, ctx, jobs, ids=None):
    tasks = [t for s in sources for t in make_tasks(s, ctx, ids)]
    return run_tasks(tasks, jobs)


# ============================================================== per-galaxy choice
def index_rows(rows):
    """{(field, id): {(route, seed): row}} (the first row of a duplicate kept; duplicates
    counted)."""
    out, dup = {}, 0
    for r in rows:
        d = out.setdefault((r["field"], r["id"]), {})
        k = (r["route"], r["seed"])
        if k in d:
            dup += 1
            continue
        d[k] = r
    return out, dup


def choose(fits, seed=0, frac=MIN_ESS_FRAC):
    """One galaxy's (a) and (b) at one seed from its fits {(route, seed): row} -> dict with
    route_a, route_b ("" if none), refit (bool), and STATS + f + z50_json under a and b; None if
    the galaxy has no fit at this seed."""
    d, v = fits.get(("direct", seed)), fits.get(("via", seed))
    if d is None and v is None:
        return None
    out = {"has_direct": d is not None, "has_via": v is not None,
           "f_b_direct": d["f_b"] if d else np.nan, "f_b_via": v["f_b"] if v else np.nan,
           "f_a_via": v["f_a"] if v else np.nan}
    ra = d if d is not None else (v if v["f_a"] >= frac else None)
    if d is not None and d["f_b"] >= frac:
        rb = d
    elif v is not None and v["f_b"] >= frac:
        rb = v
    else:
        rb = None
    out["route_a"] = ra["route"] if ra else ""
    out["route_b"] = rb["route"] if rb else ""
    out["refit"] = ra is None or rb is None
    for k, r in (("a", ra), ("b", rb)):
        for s in STATS + ("f",):
            out[f"{s}_{k}"] = r[f"{s}_{k}"] if r else np.nan
    out["z50_json_a"] = ra["z50_json"] if ra else np.nan
    out["stem_a"], out["stem_b"] = (ra["stem"] if ra else ""), (rb["stem"] if rb else "")
    return out


# ============================================================== small helpers
def read_csv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def write_rows(path, rows, cols=None):
    cols = cols or list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def outlier(z, zs):
    z, zs = np.asarray(z, float), np.asarray(zs, float)
    return ~(np.isfinite(z) & (z > 0)) | (np.abs(z - zs) / (1 + zs) > OUTLIER_CUT)


def out_nmad(z, zs, mask):
    """(outlier %, sigma_NMAD, n) over mask (photoz_metrics' definitions)."""
    z, zs = np.asarray(z, float)[mask], np.asarray(zs, float)[mask]
    if z.size == 0:
        return np.nan, np.nan, 0
    m = PM.metrics(zs, z, nboot=0)
    return 100 * m["f_out"], m["nmad"], int(z.size)


def bin_label(lo, hi):
    return f"> {lo:g}" if not np.isfinite(hi) else (f"< {hi:g}" if not np.isfinite(lo) else f"{lo:g}-{hi:g}")


def in_bin(x, lo, hi):
    x = np.asarray(x, float)
    return (x >= lo) & (x < hi)


def pctl(x, qs=(0, 1, 5, 10, 50)):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return " ".join(f"p{q}={np.percentile(x, q):.3f}" for q in qs) if x.size else "none"


def _f(v, nd=3):
    return "  nan" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"


class Out:
    """Lines printed and kept for the summary file."""

    def __init__(self):
        self.lines = []

    def __call__(self, s=""):
        print(s, flush=True)
        self.lines.append(s)

    def save(self, path):
        with open(path, "w") as fh:
            fh.write("\n".join(self.lines) + "\n")


def describe_inputs(out, a, rows, skipped, dup, target, via):
    out(f"prior (target): {a.prior}  sha256 {target.sha256[:16]}")
    if via is not None:
        out(f"via prior:      {a.via}  sha256 {via.sha256[:16]}")
    if a.assume_prior:
        out(f"assumed prior for fits without a stored prior: {a.assume_prior}")
    out(f"sources: {', '.join(a.sources)}")
    cnt = {}
    for r in rows:
        k = (r["route"], r["seed"], r["prior_sha8"], r["assumed_prior"] or "stored")
        cnt[k] = cnt.get(k, 0) + 1
    out("fits used (route, seed, prior sha256, prior record): count")
    for k in sorted(cnt):
        out(f"  {k[0]:6s} seed {k[1]}  {k[2]}  {k[3]:22s} {cnt[k]}")
    if skipped:
        out("fits of wanted galaxies not used: " + "; ".join(f"{k}: {v}" for k, v in sorted(skipped.items())))
    if dup:
        out(f"duplicate fits (same galaxy, route, seed) ignored: {dup}")


def galaxy_table(keys, fits_by_key, seed=0):
    return {k: choose(fits_by_key[k], seed) for k in keys if k in fits_by_key
            and choose(fits_by_key[k], seed) is not None}


def _arr(G, keys, col):
    return np.array([G[k][col] if k in G else np.nan for k in keys], float)


# ============================================================== prior
def run_prior(a):
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    cfg = FC.load(a.prior)
    out = Out()
    out(f"prior {a.prior}  sha256 {cfg.sha256[:16]}")
    cap = cfg.dust_cap()
    lo, hi = _dust2_prior(cfg)
    out(f"dust2 uniform on [{lo:g}, {hi:g}]; cap (dust2 units): {cap}")
    na, nn = cap_survival(N_TABLE_LOGM, cfg), cap_survival_numeric(N_TABLE_LOGM, cfg)
    diff = float(np.max(np.abs(na - nn)))
    out("\nN(M): the fraction of the dust2 prior that survives the cap")
    out(" log M   analytic   numerical   1/N")
    for m, x, y in zip(N_TABLE_LOGM, na, nn):
        out(f" {m:5.2f}   {x:.6f}   {y:.6f}   {1 / x:7.4f}")
    out(f"max |analytic - numerical| = {diff:.2e}  ({'agree' if diff < N_AGREE else 'DISAGREE'} "
        f"to {N_AGREE:g})")
    write_rows(os.path.join(a.out, "prior_N.csv"),
               [dict(logm=float(m), N_analytic=float(x), N_numeric=float(y))
                for m, x, y in zip(N_TABLE_LOGM, na, nn)])
    mlo, mhi = cfg.final_bounds("logmass")
    mg = np.linspace(mlo, mhi, int(round((mhi - mlo) / 0.005)) + 1)
    Ng = cap_survival(mg, cfg)
    mp = RW.mass_prior(cfg)
    below = mg <= 9.0

    def at_z(z):
        p = np.exp(mp.log_pdf(mg, np.full(mg.size, z)))
        C = np.trapezoid(p * Ng, mg)
        return p, C
    rows = []
    out("\np(log M | z): the file's and the effective one of (a) = file x N(M) / C(z)")
    show = np.arange(6.0, 12.51, 0.5)
    out(" z      C(z)    " + " ".join(f"{m:>11.1f}" for m in show))
    for z in PM_TABLE_Z:
        p, C = at_z(z)
        pe = p * Ng / C
        for m, x, y in zip(mg, p, pe):
            rows.append(dict(z=z, logm=float(m), p_file=float(x), p_a=float(y)))
        i = np.searchsorted(mg, show - 1e-9)
        out(f" {z:4.1f} {C:.4f}  file " + " ".join(f"{p[j]:.4e}" for j in i))
        out(f" {'':12s}  (a)  " + " ".join(f"{pe[j]:.4e}" for j in i))
    write_rows(os.path.join(a.out, "prior_mass.csv"), rows)
    zlo, zhi = cfg.final_bounds("zred")
    zz = np.linspace(zlo, zhi, 1501)
    pz = np.asarray(RW.z_prior(cfg).pdf(zz), float)
    Cz, Pf, Pa = [], [], []
    for z in zz:
        p, C = at_z(z)
        Cz.append(C)
        Pf.append(np.trapezoid(p[below], mg[below]))
        Pa.append(np.trapezoid((p * Ng)[below], mg[below]) / C)
    Cz, Pf, Pa = np.array(Cz), np.array(Pf), np.array(Pa)
    wz = pz / np.trapezoid(pz, zz)
    Cbar = float(np.trapezoid(wz * Cz, zz))
    Pf_bar = float(np.trapezoid(wz * Pf, zz))
    Pa_bar = float(np.trapezoid(wz * Cz * Pa, zz) / Cbar)
    write_rows(os.path.join(a.out, "prior_Cz.csv"),
               [dict(z=float(z), C=float(c), P_below_1e9_file=float(f), P_below_1e9_a=float(e))
                for z, c, f, e in zip(zz, Cz, Pf, Pa)])
    out("\nC(z) = int p(log M | z) N(M) dlog M over the redshift range")
    out(f"  min {Cz.min():.4f} (z {zz[Cz.argmin()]:.2f})  max {Cz.max():.4f} (z {zz[Cz.argmax()]:.2f}); "
        f"average over the z prior {Cbar:.4f}, ln {math.log(Cbar):.4f}")
    out("\nprior mass below 10^9 (log M <= 9): file | (a)")
    for z in (0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 15.0):
        j = int(np.argmin(np.abs(zz - z)))
        out(f"  z {zz[j]:5.2f}  C {Cz[j]:.4f}   {Pf[j]:.4f} | {Pa[j]:.4f}")
    out(f"  over the z prior: file {Pf_bar:.4f} | (a) {Pa_bar:.4f}")
    out(f"\n({time.time() - t0:.0f} s)")
    out.save(os.path.join(a.out, "prior_summary.txt"))
    return dict(N_diff=diff, Cbar=Cbar, Cmin=float(Cz.min()), Cmax=float(Cz.max()),
                P_below_file=Pf_bar, P_below_a=Pa_bar)


# ============================================================== specz
def _ctx(a, want):
    return {"want": want, "want_ids": {k[1] for k in want}, "prior": os.path.abspath(a.prior),
            "via": os.path.abspath(a.via) if a.via else None,
            "assume": os.path.abspath(a.assume_prior) if a.assume_prior else None}


def _flip_counts(o_from, o_to, mask):
    return int((o_from & ~o_to & mask).sum()), int((~o_from & o_to & mask).sum())


def run_specz(a):
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    target = FC.load(a.prior)
    via = FC.load(a.via) if a.via else None
    S = {}
    for r in read_csv(a.set):
        S[(str(r["field"]).upper(), str(r["id"]))] = r
    C = {}
    if a.classes:
        for r in read_csv(a.classes):
            C[(str(r["field"]).upper(), str(r["id"]))] = r
    want = {k: _num(r.get("z_spec")) for k, r in {**C, **S}.items()}
    ctx = _ctx(a, want)
    rows, skipped = read_fits(a.sources, ctx, a.jobs)
    print(f"read {len(rows)} fits ({time.time() - t0:.0f} s)", flush=True)
    if a.more_fits and C:
        have = {(r["field"], r["id"]) for r in rows}
        miss = {k for k in C if k not in have}
        r2, s2 = read_fits([a.more_fits], ctx, a.jobs, ids={k[1] for k in miss})
        r2 = [r for r in r2 if (r["field"], r["id"]) in miss]
        rows += r2
        for k, v in s2.items():
            skipped[k] = skipped.get(k, 0) + v
        print(f"read {len(r2)} more fits for class galaxies ({time.time() - t0:.0f} s)", flush=True)
    rows.sort(key=lambda r: (r["field"], r["id"], r["route"], r["seed"], r["source"]))
    write_rows(os.path.join(a.out, "specz_fits.csv"), rows)
    F, dup = index_rows(rows)
    out = Out()
    out("A_V cap normalised at each mass (b) against the cap as fitted (a): spec-z set")
    describe_inputs(out, a, rows, skipped, dup, target, via)
    info = specz_analysis(out, a, S, F, rows) if S else {}
    if C:
        info["classes"] = classes_table(out, a, C, F)
    out(f"\n({time.time() - t0:.0f} s)")
    out.save(os.path.join(a.out, "specz_summary.txt"))
    return rows, info


def specz_analysis(out, a, S, F, rows):
    keys = list(S)
    zs = np.array([_num(S[k]["z_spec"]) for k in keys])
    mag = np.array([_num(S[k].get("mag444")) for k in keys])
    core = np.array([S[k].get("role", "core") == "core" for k in keys])
    G0 = galaxy_table(keys, F, 0)
    G1 = galaxy_table(keys, F, 1)
    has = np.array([k in G0 for k in keys])
    refit = np.array([G0[k]["refit"] if k in G0 else True for k in keys])
    ok = has & ~refit
    zj, za, zb = (_arr(G0, keys, c) for c in ("z50_json_a", "z50_a", "z50_b"))
    oj, oa, ob = outlier(zj, zs), outlier(za, zs), outlier(zb, zs)
    info = {}
    # --- trust
    out("\n1. Trust: f = ESS after / ESS before re-weighting (trusted at >= "
        f"{MIN_ESS_FRAC:g})")
    out(f"galaxies in the set {len(keys)} (core {core.sum()}); with a seed-0 fit {has.sum()}; "
        f"without {(~has).sum()}")
    for route in ("direct", "via"):
        for seed in (0, 1):
            rr = [r for r in rows if r["route"] == route and r["seed"] == seed and (r["field"], r["id"]) in S]
            if not rr:
                continue
            fa, fb = np.array([r["f_a"] for r in rr]), np.array([r["f_b"] for r in rr])
            out(f"  {route:6s} seed {seed}: {len(rr)} fits; f_a {pctl(fa)}; below 0.5: {(fa < MIN_ESS_FRAC).sum()}")
            out(f"  {'':6s}        {'':>{len(str(len(rr)))}} f_b {pctl(fb)}; below 0.5: {(fb < MIN_ESS_FRAC).sum()}; "
                f"min {fb.min():.3f}")
    rb = np.array([G0[k]["route_b"] if k in G0 else "" for k in keys])
    out(f"(b) taken from the direct fit: {(rb == 'direct').sum()}, from the via fit: {(rb == 'via').sum()}; "
        f"needs a refit (both routes below 0.5, or no usable fit): {(has & refit).sum()} "
        f"(core {(has & refit & core).sum()}, z_spec >= 7: {(has & refit & (zs >= 7)).sum()}, "
        f"z_spec >= 9: {(has & refit & (zs >= 9)).sum()}); they are left out of every number below")
    fb0 = _arr(G0, keys, "f_b_direct")
    info.update(n_fb_below=int((fb0 < MIN_ESS_FRAC).sum()), min_fb=float(np.nanmin(fb0)),
                n_refit=int((has & refit).sum()))
    # --- bins
    out(f"\n2. Core ({(core & ok).sum()} galaxies): outlier % (|dz| > {OUTLIER_CUT:g}) and sigma_NMAD by z_spec bin")
    out("   (a json: the direct fit's JSON z50; (a), (b): weighted medians of the stored draws)")
    out(f" {'z_spec':>8s} {'n':>5s} | {'out% a json':>11s} {'(a)':>6s} {'(b)':>6s} | "
        f"{'NMAD a json':>11s} {'(a)':>7s} {'(b)':>7s} | fixed broken")
    brows = []
    for lo, hi in ((0.0, math.inf),) + Z_BINS:
        m = core & ok & in_bin(zs, lo, hi)
        rj, ra, rb_ = out_nmad(zj, zs, m), out_nmad(za, zs, m), out_nmad(zb, zs, m)
        fx, br = _flip_counts(oa, ob, m)
        lab = "all" if not np.isfinite(hi) and lo == 0 else bin_label(lo, hi)
        out(f" {lab:>8s} {ra[2]:5d} | {_f(rj[0], 2):>11s} {_f(ra[0], 2):>6s} {_f(rb_[0], 2):>6s} | "
            f"{_f(rj[1], 4):>11s} {_f(ra[1], 4):>7s} {_f(rb_[1], 4):>7s} | {fx:5d} {br:6d}")
        brows.append(dict(bin=lab, z_lo=lo, z_hi=hi, n=ra[2], out_json=rj[0], out_a=ra[0], out_b=rb_[0],
                          nmad_json=rj[1], nmad_a=ra[1], nmad_b=rb_[1], fixed=fx, broken=br))
    allc = out_nmad(zj, zs, core & has)
    out(f" the direct fits' JSON z50 on every core galaxy with a fit (nothing left out): "
        f"{allc[0]:.2f}% / {allc[1]:.4f} (n {allc[2]})")
    info["bins"] = brows
    info["json_all_core"] = allc
    # --- counts on all
    out(f"\n3. Counts on every galaxy of the set ({ok.sum()} with a trusted (a) and (b))")
    r9 = (zs >= 9) & ok
    fa_ = (mag > FAINT_MAG) & (zs < 1) & ok
    out(f" {'':10s} real z>=9 found | wrong photo-z>=9 picks (outlier / all z50>=9) | "
        f"faint (F444W>{FAINT_MAG:g}) z<1 missed")
    cnt = {}
    for nm, z, o in (("(a) json", zj, oj), ("(a)", za, oa), ("(b)", zb, ob)):
        s9 = (z >= 9) & ok
        cnt[nm] = dict(found9=int((~o & r9).sum()), n9=int(r9.sum()), wrong9=int((o & s9).sum()),
                       picks9=int(s9.sum()), faint_missed=int((o & fa_).sum()), n_faint=int(fa_.sum()))
        c = cnt[nm]
        out(f" {nm:10s} {c['found9']:5d} / {c['n9']:<8d} | {c['wrong9']:5d} / {c['picks9']:<34d} | "
            f"{c['faint_missed']:4d} / {c['n_faint']}")
    info["counts"] = cnt
    # --- fixed / broken
    fx, br = _flip_counts(oa, ob, core & ok)
    out(f"\n4. Outlier status (a) -> (b) on the core: fixed {fx}, broken {br} "
        f"(fixed - broken = {fx - br})")
    frows = []
    out("   by z_spec bin:  " + "  ".join(f"{bin_label(lo, hi)}: {'+'.join(map(str, _flip_counts(oa, ob, core & ok & in_bin(zs, lo, hi))))}"
                                      for lo, hi in Z_BINS) + "   (fixed+broken)")
    out("   by F444W bin:   " + "  ".join(f"{bin_label(lo, hi)}: {'+'.join(map(str, _flip_counts(oa, ob, core & ok & in_bin(mag, lo, hi))))}"
                                      for lo, hi in SPEC_MAG_BINS))
    for what, x, bins in (("z_spec", zs, Z_BINS), ("F444W", mag, SPEC_MAG_BINS)):
        for lo, hi in bins:
            f_, b_ = _flip_counts(oa, ob, core & ok & in_bin(x, lo, hi))
            frows.append(dict(by=what, bin=bin_label(lo, hi), lo=lo, hi=hi, fixed=f_, broken=b_,
                              n=int((core & ok & in_bin(x, lo, hi)).sum())))
    write_rows(os.path.join(a.out, "specz_flips.csv"), frows)
    br_m = core & ok & ~oa & ob
    if br_m.any():
        out(f"   broken: median z_spec {np.median(zs[br_m]):.2f}, median z50 (a) {np.median(za[br_m]):.2f} -> "
            f"(b) {np.median(zb[br_m]):.2f}; (b) below (a) for {(zb[br_m] < za[br_m]).sum()} of {br_m.sum()}; "
            f"median log M50 (b) {np.nanmedian(_arr(G0, keys, 'logm50_b')[br_m]):.2f}; "
            f"median F444W {np.nanmedian(mag[br_m]):.2f}")
    info.update(fixed=fx, broken=br)
    # --- yardstick
    out("\n5. Yardstick: the same comparisons between seed 1 and seed 0")
    k1 = [k for k in keys if k in G1 and G1[k]["route_a"] == "direct" and k in G0
          and G0[k]["route_a"] == "direct"]
    k1 = set(k1)
    m1 = np.array([k in k1 for k in keys]) & ok
    if m1.any():
        ok1 = np.array([(k in G1 and not G1[k]["refit"]) for k in keys])
        m1 &= ok1
        za1, zb1 = _arr(G1, keys, "z50_a"), _arr(G1, keys, "z50_b")
        oa1, ob1 = outlier(za1, zs), outlier(zb1, zs)
        out(f" direct fits with seed 1 too: {m1.sum()} galaxies (z_spec {np.nanmin(zs[m1]):.2f}-{np.nanmax(zs[m1]):.2f})")
        out(f" {'':22s} outlier status changes | fixed broken | real z>=9 found | wrong z>=9 picks")
        for nm, o_from, o_to, z_from, z_to in (("(a) seed 0 -> seed 1", oa, oa1, za, za1),
                                                ("(b) seed 0 -> seed 1", ob, ob1, zb, zb1),
                                                ("(a) -> (b), seed 0", oa, ob, za, zb),
                                                ("(a) -> (b), seed 1", oa1, ob1, za1, zb1)):
            f_, b_ = _flip_counts(o_from, o_to, m1)
            w9 = lambda z, o: f"{int((o & (z >= 9) & m1).sum())}/{int(((z >= 9) & m1).sum())}"  # noqa: E731
            out(f" {nm:22s} {int((o_from != o_to)[m1].sum()):22d} | {f_:5d} {b_:6d} | "
                f"{int((~o_from & r9 & m1).sum()):3d} -> {int((~o_to & r9 & m1).sum()):3d} of {int((r9 & m1).sum())} | "
                f"{w9(z_from, o_from)} -> {w9(z_to, o_to)}")
        out(f" {'z_spec':>8s} {'n':>4s} | out% (a)s0 (a)s1 (b)s0 (b)s1 | NMAD (a)s0 (a)s1 (b)s0 (b)s1")
        for lo, hi in Z_BINS[-3:]:
            m = m1 & in_bin(zs, lo, hi)
            v = [out_nmad(z, zs, m) for z in (za, za1, zb, zb1)]
            out(f" {bin_label(lo, hi):>8s} {m.sum():4d} | " + " ".join(f"{_f(x[0], 1):>6s}" for x in v)
                + "  | " + " ".join(f"{_f(x[1], 4):>7s}" for x in v))
        info["yard_direct"] = dict(n=int(m1.sum()), flips_a=int((oa != oa1)[m1].sum()),
                                   flips_b=int((ob != ob1)[m1].sum()), flips_ab=int((oa != ob)[m1].sum()))
    kv = [k for k in keys if k in G1 and G1[k]["route_a"] == "via" and k in G0]
    if kv:
        kv = set(kv)
        mv = np.array([k in kv for k in keys])
        v0 = np.array([F[k].get(("via", 0), {}).get("z50_a", np.nan) if k in F else np.nan for k in keys])
        v1 = np.array([F[k].get(("via", 1), {}).get("z50_a", np.nan) if k in F else np.nan for k in keys])
        f0 = np.array([F[k].get(("via", 0), {}).get("z50_fit", np.nan) if k in F else np.nan for k in keys])
        f1 = np.array([F[k].get(("via", 1), {}).get("z50_fit", np.nan) if k in F else np.nan for k in keys])
        mv &= np.isfinite(v0) & np.isfinite(v1)
        for nm, z0_, z1_ in (("own prior (draw medians)", f0, f1), ("re-weighted to (a)", v0, v1)):
            o0, o1 = outlier(z0_, zs), outlier(z1_, zs)
            fl = int((o0 != o1)[mv & core].sum())
            ncore = int((mv & core).sum())
            scaled = fl * (core & ok).sum() / max(ncore, 1)
            out(f" via fits with seed 1 ({mv.sum()} galaxies, core {ncore}), {nm}: outlier status changes "
                f"seed 0 -> 1 on the core {fl}; scaled to the {(core & ok).sum()} core galaxies {scaled:.0f}, "
                f"so 2 sigma on fixed - broken ~ 2 sqrt({scaled:.0f}) = {2 * math.sqrt(scaled):.1f}")
        info["yard_via"] = dict(n=int(mv.sum()))
    # --- share at the true z
    out("\n6. Mean share of the posterior at the true z (|z - z_spec| < 0.15 (1 + z_spec)), every galaxy of the set")
    pa, pb = _arr(G0, keys, "p_true_a"), _arr(G0, keys, "p_true_b")
    pa1, pb1 = _arr(G1, keys, "p_true_a"), _arr(G1, keys, "p_true_b")
    d1 = np.array([k in G1 and G1[k]["route_a"] == "direct" and not G1[k]["refit"] for k in keys])
    va = np.array([F[k].get(("via", 0), {}).get("p_true_a", np.nan) if k in F else np.nan for k in keys])
    vb = np.array([F[k].get(("via", 0), {}).get("p_true_b", np.nan) if k in F else np.nan for k in keys])
    vok = np.array([(F[k].get(("via", 0), {}).get("f_b", 0) >= MIN_ESS_FRAC) if k in F else False for k in keys])
    out(f" {'z_spec':>8s} {'n':>5s} (a)s0 (b)s0 | seed-1 set: {'n':>4s} (a)s0 (a)s1 (b)s0 (b)s1 | via s0: {'n':>5s} (a) (b)")
    srows = []
    for lo, hi in Z_BINS:
        m = ok & in_bin(zs, lo, hi)
        m1_ = m & d1
        mv_ = in_bin(zs, lo, hi) & vok
        s1 = (f"{m1_.sum():4d} {np.nanmean(pa[m1_]):.3f} {np.nanmean(pa1[m1_]):.3f} "
              f"{np.nanmean(pb[m1_]):.3f} {np.nanmean(pb1[m1_]):.3f}") if m1_.any() else f"{0:4d}" + " " * 24
        out(f" {bin_label(lo, hi):>8s} {m.sum():5d} {np.nanmean(pa[m]):.3f} {np.nanmean(pb[m]):.3f} | "
            f"            {s1} |         {mv_.sum():5d} {np.nanmean(va[mv_]):.3f} {np.nanmean(vb[mv_]):.3f}")
        srows.append(dict(bin=bin_label(lo, hi), z_lo=lo, z_hi=hi, n=int(m.sum()),
                          share_a=float(np.nanmean(pa[m])), share_b=float(np.nanmean(pb[m])),
                          n_seed1=int(m1_.sum()),
                          share_a_s1=float(np.nanmean(pa1[m1_])) if m1_.any() else np.nan,
                          share_b_s1=float(np.nanmean(pb1[m1_])) if m1_.any() else np.nan,
                          share_a_s0_on_s1=float(np.nanmean(pa[m1_])) if m1_.any() else np.nan,
                          share_b_s0_on_s1=float(np.nanmean(pb[m1_])) if m1_.any() else np.nan,
                          n_via=int(mv_.sum()), share_a_via=float(np.nanmean(va[mv_])) if mv_.any() else np.nan,
                          share_b_via=float(np.nanmean(vb[mv_])) if mv_.any() else np.nan))
    hi7 = ok & (zs >= 7)
    d = pb - pa
    if hi7.any():
        out(f" z_spec >= 7: change (b) - (a) median {np.median(d[hi7]):+.4f}, 5th pct {np.percentile(d[hi7], 5):+.3f}, "
            f"min {d[hi7].min():+.3f}; drops > 0.05: {(d[hi7] < -0.05).sum()} of {hi7.sum()}")
    # --- route agreement
    out("\n7. Route agreement at seed 0 (outlier status from the direct fit vs from the via fit)")
    d0 = {k: F[k].get(("direct", 0)) for k in keys if k in F}
    v0r = {k: F[k].get(("via", 0)) for k in keys if k in F}
    both = [k for k in keys if d0.get(k) and v0r.get(k)]
    for opt in OPTS:
        sel = [k for k in both if v0r[k][f"f_{opt}"] >= MIN_ESS_FRAC and d0[k][f"f_{opt}"] >= MIN_ESS_FRAC]
        if not sel:
            continue
        z_s = np.array([S[k]["z_spec"] for k in sel], float)
        o1 = outlier([d0[k][f"z50_{opt}"] for k in sel], z_s)
        o2 = outlier([v0r[k][f"z50_{opt}"] for k in sel], z_s)
        dz = np.abs(np.array([d0[k][f"z50_{opt}"] - v0r[k][f"z50_{opt}"] for k in sel]) /
                    (1 + np.array([d0[k][f"z50_{opt}"] for k in sel])))
        out(f" ({opt}) {len(sel)} galaxies with both routes trusted: outlier status differs for {int((o1 != o2).sum())}; "
            f"outliers direct {o1.sum()}, via {o2.sum()}; |dz50| / (1 + z50) median {np.median(dz):.4f}, "
            f"> 0.15 for {(dz > OUTLIER_CUT).sum()}")
        info[f"route_agree_{opt}"] = (len(sel), int((o1 != o2).sum()))
    # --- per-galaxy CSV
    grows = []
    for i, k in enumerate(keys):
        g = G0.get(k)
        r = dict(field=k[0], id=k[1], z_spec=zs[i], mag444=mag[i], core=bool(core[i]), has_fit=bool(has[i]),
                 refit=bool(refit[i]))
        if g:
            r.update({c: g[c] for c in ("route_a", "route_b", "z50_json_a", "f_b_direct", "f_b_via", "f_a_via")})
            r.update({f"{s}_{o}": g[f"{s}_{o}"] for s in STATS + ("f",) for o in OPTS})
        g1 = G1.get(k)
        if g1:
            r.update(route_a_s1=g1["route_a"], z50_a_s1=g1["z50_a"], z50_b_s1=g1["z50_b"],
                     p_true_a_s1=g1["p_true_a"], p_true_b_s1=g1["p_true_b"])
        grows.append(r)
    write_rows(os.path.join(a.out, "specz_galaxies.csv"), grows)
    for b_, s_ in zip(brows[1:], srows):
        b_.update({k: v for k, v in s_.items() if k.startswith("share") or k.startswith("n_")})
    write_rows(os.path.join(a.out, "specz_bins.csv"), brows)
    return info


def classes_table(out, a, C, F):
    """One table, galaxy by galaxy grouped by class: every fit of the galaxy, its seed-0 choice
    first."""
    out("\n8. Classes: galaxy by galaxy (share at the true z, P(z<1), P(z<1 and log M<8), z50, "
        "log M50 under (a) -> (b); f_b)")
    order = list(dict.fromkeys(r["cls"] for r in C.values()))
    rows, none = [], []
    out(f" {'field':6s} {'id':>9s} {'z_spec':>6s} {'F444W':>5s} {'fit':22s} {'p_true a->b':>13s} "
        f"{'P(z<1) a->b':>13s} {'P(lowz dwarf)':>13s} {'z50 a->b':>13s} {'logM50 a->b':>13s} {'f_b':>5s}")
    summ = {}
    for cls in order:
        out(f" -- {cls}")
        ks = [k for k, r in C.items() if r["cls"] == cls]
        deltas = []
        for k in ks:
            r0 = C[k]
            fits = F.get(k, {})
            if not fits:
                none.append(k)
                out(f" {k[0]:6s} {k[1]:>9s} {_num(r0['z_spec']):6.3f} {_num(r0.get('mag444')):5.2f} no stored fit")
                rows.append(dict(cls=cls, field=k[0], id=k[1], z_spec=_num(r0["z_spec"]),
                                 mag444=_num(r0.get("mag444")), fit="none", primary=True))
                continue
            g = choose(fits, 0)
            prim = g["stem_b"] if g and not g["refit"] else ""
            order_f = sorted(fits.values(), key=lambda r: (r["stem"] != prim, r["seed"], r["route"] != "direct"))
            head = (k[0], k[1], f"{_num(r0['z_spec']):6.3f}", f"{_num(r0.get('mag444')):5.2f}")
            for i, r in enumerate(order_f):
                lab = f"{r['route']} s{r['seed']} {r['prior_sha8']}" + (" assumed" if r["assumed_prior"] else "")
                is_prim = r["stem"] == prim
                h = head if i == 0 else ("", "", "", "")
                out(f" {h[0]:6s} {h[1]:>9s} {h[2]:>6s} {h[3]:>5s} "
                    f"{('*' if is_prim else ' ') + lab:22s} "
                    f"{r['p_true_a']:5.3f}->{r['p_true_b']:5.3f}  {r['p_z_lt_1_a']:5.3f}->{r['p_z_lt_1_b']:5.3f}  "
                    f"{r['p_lowz_dwarf_a']:5.3f}->{r['p_lowz_dwarf_b']:5.3f}  {r['z50_a']:5.2f}->{r['z50_b']:5.2f}  "
                    f"{r['logm50_a']:5.2f}->{r['logm50_b']:5.2f}  {r['f_b']:5.3f}")
                rows.append(dict(cls=cls, field=k[0], id=k[1], z_spec=_num(r0["z_spec"]),
                                 mag444=_num(r0.get("mag444")), fit=lab, primary=is_prim, stem=r["stem"],
                                 **{f"{s}_{o}": r[f"{s}_{o}"] for s in STATS + ("f",) for o in OPTS}))
                if is_prim:
                    deltas.append(r["p_true_b"] - r["p_true_a"])
        if deltas:
            dd = np.array(deltas)
            pa = np.array([x["p_true_a"] for x in rows if x["cls"] == cls and x.get("primary") and "p_true_a" in x])
            pb = np.array([x["p_true_b"] for x in rows if x["cls"] == cls and x.get("primary") and "p_true_b" in x])
            out(f"    {cls}: {len(dd)} with a fit (* = the seed-0 choice); mean share at the true z "
                f"{pa.mean():.3f} -> {pb.mean():.3f}; change min {dd.min():+.3f} max {dd.max():+.3f}")
            summ[cls] = dict(n=len(dd), mean_a=float(pa.mean()), mean_b=float(pb.mean()),
                             dmin=float(dd.min()), dmax=float(dd.max()))
    out(f" no stored fit: {len(none)}" + (f" ({', '.join(f'{f}:{i}' for f, i in none)})" if none else ""))
    write_rows(os.path.join(a.out, "specz_classes.csv"), rows)
    return dict(per_class=summ, no_fit=none)


# ============================================================== catalog
def run_catalog(a):
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    target = FC.load(a.prior)
    via = FC.load(a.via) if a.via else None
    S = {(str(r["field"]).upper(), str(r["id"])): r for r in read_csv(a.set)}
    ctx = _ctx(a, {k: np.nan for k in S})
    rows, skipped = read_fits(a.sources, ctx, a.jobs)
    print(f"read {len(rows)} fits ({time.time() - t0:.0f} s)", flush=True)
    rows.sort(key=lambda r: (r["field"], r["id"], r["route"], r["seed"], r["source"]))
    write_rows(os.path.join(a.out, "catalog_fits.csv"), rows)
    F, dup = index_rows(rows)
    out = Out()
    out("A_V cap normalised at each mass (b) against the cap as fitted (a): catalogue galaxies")
    describe_inputs(out, a, rows, skipped, dup, target, via)
    keys = list(S)
    G0 = galaxy_table(keys, F, 0)
    W = np.array([_num(S[k].get(a.weight_col, 1.0)) for k in keys])
    mag = np.array([_num(S[k].get(a.mag_col)) for k in keys])
    ze = np.array([_num(S[k].get(a.eazy_col)) for k in keys])
    has = np.array([k in G0 for k in keys])
    refit = np.array([G0[k]["refit"] if k in G0 else True for k in keys])
    ok = has & ~refit
    za, zb = _arr(G0, keys, "z50_a"), _arr(G0, keys, "z50_b")
    ma, mb = _arr(G0, keys, "logm50_a"), _arr(G0, keys, "logm50_b")
    info = {}

    def wp(m, base=ok):
        return 100 * float((W * (m & base)).sum() / (W * base).sum()) if (W * base).sum() > 0 else np.nan
    out("\n1. Trust")
    out(f"galaxies {len(keys)}; with a seed-0 fit {has.sum()}")
    for route in ("direct", "via"):
        for seed in (0, 1):
            rr = [r for r in rows if r["route"] == route and r["seed"] == seed]
            if rr:
                fb = np.array([r["f_b"] for r in rr])
                fa = np.array([r["f_a"] for r in rr])
                out(f"  {route:6s} seed {seed}: {len(rr)} fits; f_a {pctl(fa)} (below 0.5: {(fa < MIN_ESS_FRAC).sum()}); "
                    f"f_b {pctl(fb)} (below 0.5: {(fb < MIN_ESS_FRAC).sum()}; min {fb.min():.3f})")
    rb = np.array([G0[k]["route_b"] if k in G0 else "" for k in keys])
    fbd = _arr(G0, keys, "f_b_direct")
    out(f"(b) from the direct fit {(rb == 'direct').sum()}, from the via fit {(rb == 'via').sum()}; needs a refit "
        f"{(has & refit).sum()} (weighted {wp(has & refit, has):.2f}%), left out below")
    info.update(n_fb_below=int((fbd < MIN_ESS_FRAC).sum()), min_fb=float(np.nanmin(fbd)),
                n_refit=int((has & refit).sum()))
    mv = np.abs(zb - za) / (1 + za) > OUTLIER_CUT
    up, down = mv & (zb > za), mv & (zb < za)
    out(f"\n2. z50 moved by > {OUTLIER_CUT:g} (1 + z50_a) from (a) to (b) ({ok.sum()} galaxies, weighted)")
    out(f" all: {wp(mv):.2f}% (up {wp(up):.2f}%, down {wp(down):.2f}%); unweighted {100 * mv[ok].mean():.2f}% "
        f"({int((mv & ok).sum())} galaxies: {int((up & ok).sum())} up, {int((down & ok).sum())} down)")
    mrows = []
    for lo, hi in CATALOG_MAG_BINS:
        m = ok & in_bin(mag, lo, hi)
        out(f" F444W {bin_label(lo, hi):>6s}: n {m.sum():4d}  moved {wp(mv, m):5.2f}% (up {wp(up, m):5.2f}%, "
            f"down {wp(down, m):5.2f}%)")
        mrows.append(dict(bin=bin_label(lo, hi), lo=lo, hi=hi, n=int(m.sum()), moved=wp(mv, m), up=wp(up, m),
                          down=wp(down, m)))
    write_rows(os.path.join(a.out, "catalog_mag.csv"), mrows)
    info.update(moved=wp(mv), up=wp(up), down=wp(down))
    out("\n3. Weighted shares (a) -> (b)")
    pa7, pb7 = _arr(G0, keys, "p_z_gt_7_a"), _arr(G0, keys, "p_z_gt_7_b")
    for nm, fn in (("z50 > 7", lambda z: z > 7), ("z50 > 9", lambda z: z > 9), ("z50 < 0.5", lambda z: z < 0.5),
                   ("z50 < 1", lambda z: z < 1)):
        out(f" {nm:10s} {wp(fn(za)):6.2f}% -> {wp(fn(zb)):6.2f}%")
        info[nm] = (wp(fn(za)), wp(fn(zb)))
    Wn = W * ok / (W * ok).sum()
    out(f" mean P(z > 7) {100 * np.nansum(Wn * pa7):.2f}% -> {100 * np.nansum(Wn * pb7):.2f}%")
    ge = np.isfinite(ze) & (ze > 0)
    for nm, z in (("(a)", za), ("(b)", zb)):
        dis = np.abs(z - ze) > OUTLIER_CUT * (1 + ze)
        out(f" {nm} disagrees with eazy by > {OUTLIER_CUT:g} (1 + z_eazy): {wp(dis & ge, ok & ge):.2f}% "
            f"(of {(ok & ge).sum()} with an eazy z)")
        info[f"eazy_{nm}"] = wp(dis & ge, ok & ge)
    out("\n4. log M50 shift (b) - (a) at unchanged z (not moved), by log M50 (a) (median, unweighted; weighted)")
    dm = mb - ma
    for lo, hi in LOGM_BINS:
        s = ok & ~mv & in_bin(ma, lo, hi)
        if s.any():
            wmed = PM.wquantile(dm[s], W[s], 0.5)
            out(f" log M {bin_label(lo, hi):>6s}: {np.median(dm[s]):+.3f} dex; weighted {wmed:+.3f} (n {s.sum()})")
            info[f"dlogm_{lo:g}"] = float(np.median(dm[s]))
    out("\n5. Yardstick: seed 1 vs seed 0 (z50 moved by > 0.15 (1 + z50 seed 0))")
    for route in ("direct", "via"):
        ks = [k for k in keys if k in F and (route, 0) in F[k] and (route, 1) in F[k]]
        if not ks:
            continue
        ks = set(ks)
        m = np.array([k in ks for k in keys])
        for nm, col in (("own prior (draw medians)", "z50_fit"), ("own prior (JSON z50)", "z50_json"),
                        ("(a)", "z50_a"), ("(b)", "z50_b")):
            z0 = np.array([F[k][(route, 0)][col] if m[i] else np.nan for i, k in enumerate(keys)])
            z1 = np.array([F[k][(route, 1)][col] if m[i] else np.nan for i, k in enumerate(keys)])
            mvs = np.abs(z1 - z0) / (1 + z0) > OUTLIER_CUT
            out(f" {route} fits, {m.sum()} galaxies, {nm:26s}: moved {int((mvs & m).sum())} "
                f"({100 * (mvs & m).sum() / m.sum():.2f}% unweighted, {wp(mvs, m):.2f}% weighted)")
        z0a = np.array([F[k][(route, 0)]["z50_a"] if m[i] else np.nan for i, k in enumerate(keys)])
        z0b = np.array([F[k][(route, 0)]["z50_b"] if m[i] else np.nan for i, k in enumerate(keys)])
        mab = np.abs(z0b - z0a) / (1 + z0a) > OUTLIER_CUT
        out(f" {route} fits, the same {m.sum()} galaxies, (a) -> (b) at seed 0: moved {int((mab & m).sum())} "
            f"({wp(mab, m):.2f}% weighted)")
    grows = []
    for i, k in enumerate(keys):
        g = G0.get(k)
        r = dict(field=k[0], id=k[1], weight=W[i], mag=mag[i], z_eazy=ze[i], has_fit=bool(has[i]),
                 refit=bool(refit[i]), moved=bool(mv[i] and ok[i]))
        if g:
            r.update({c: g[c] for c in ("route_a", "route_b", "z50_json_a", "f_b_direct", "f_b_via")})
            r.update({f"{s}_{o}": g[f"{s}_{o}"] for s in STATS + ("f",) for o in OPTS if s != "p_true"})
        grows.append(r)
    write_rows(os.path.join(a.out, "catalog_galaxies.csv"), grows)
    out(f"\n({time.time() - t0:.0f} s)")
    out.save(os.path.join(a.out, "catalog_summary.txt"))
    return rows, info


# ============================================================== command line
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prior", help="N(M), p(log M | z) of the file and of (a), C(z)")
    p.add_argument("--prior", required=True, help="the prior file (prior_files/priors_<name>.toml)")
    p.add_argument("--out", required=True)
    for nm, hl in (("specz", "a spec-z set (and a table of classes)"), ("catalog", "a weighted catalogue set")):
        p = sub.add_parser(nm, help=hl)
        p.add_argument("sources", nargs="+", help="shard folders or plain folders of fits")
        p.add_argument("--set", required=True, help="the set CSV (field, id, ...)")
        p.add_argument("--prior", required=True, help="the target prior file; fits under it are 'direct'")
        p.add_argument("--via", default=None, help="a second prior file; fits under it are re-weighted to "
                                                   "--prior ('via')")
        p.add_argument("--assume-prior", default=None, metavar="FILE",
                       help="the prior of fits whose JSON stores none (only those; the rows say so)")
        p.add_argument("--jobs", type=int, default=1)
        p.add_argument("--out", required=True)
        if nm == "specz":
            p.add_argument("--classes", default=None, help="CSV of galaxies by class (cls, field, id, "
                                                           "z_spec, mag444)")
            p.add_argument("--more-fits", default=None, metavar="FOLDER",
                           help="a plain folder searched for class galaxies with no fit in the sources")
        else:
            p.add_argument("--weight-col", default="weight")
            p.add_argument("--mag-col", default="mag")
            p.add_argument("--eazy-col", default="z_eazy")
    a = ap.parse_args(argv)
    if a.cmd == "prior":
        return run_prior(a)
    if a.cmd == "specz":
        return run_specz(a)
    return run_catalog(a)


if __name__ == "__main__":
    main()
