"""Run NSS fits of galaxy photometry: one galaxy, or a worker fitting a queue of galaxies.

One galaxy comes from the command line (--catalog, --id); a worker (--worker) fits queue items
one after another in one process. A fit (fit_one) builds the model (build_model.build), samples
it with nested slice sampling (sampler.py: the prior start, the update of --strategy, the
dropped discards' resampling) on the pure-JAX likelihood (likelihood.JaxLogLike, or
mass_integrated_likelihood.MassMarginal with the mass integrated out), and writes a summary JSON
<out>/<id>_<tag>.json plus, as asked, all weighted samples (.npz) and the postprocessed products
(_post.h5, which holds the stored posterior; without a _post.h5 the stored posterior goes to
_draws.npz). The summary reports wall time, and compile time separately, and the fit's
diagnostics (_diagnostics: the insertion-rank test, the slice-chain summary and the
redshift-solution table of the stored posterior).

Compile once per process (fit_engine.py): the photometry is an argument of every compiled
function, and an engine per (band list, prior, settings) holds them, so a process fitting many
galaxies compiles once. With --mass-coord marginal, the prior start's network outputs are reused
by later galaxies on the same engine and seed.

Bands: --band-set bb, bb_mb (default) or bb_mb_miri (read_photometry.py); MIRI only with
bb_mb_miri. Output names carry the band set: one galaxy writes <out>/<id>_<tag>_<band set>, or
<out>/<id>_<prefix>_<band set>_seed<S> for a --tag <prefix>_seed<S>; a worker writes
<id>_<PRIOR>_<band set>_seed<S> (utils.fit_stem).

A run config (--config-used FILE, production_run/run_config.py) defines the band set, the
sampler and product settings and the seed; the fit takes them from it and refuses, before any
work, an option given otherwise, a catalogue not in the config or with other band columns, a
prior file that hashes otherwise, another seed, and other code, libraries, emulator or network
precision. A galaxy with use_phot != 1 is bad input. The fit JSON records the config's sha256
and run ("config_used").

Worker mode (--worker; the job scripts' fit lines, contract in blanca/README.md): fits queue items
`Q/<ID>_<PRIOR>_<BANDSET>_seed<SEED>` (one line `CATALOG ID PRIOR SEED OUTDIR`; the band set is
the worker's) until --max-fits fits have started or the queue is empty; each fit as
`run_fits.py --catalog CATALOG --id ID --seed SEED --priors minerva_nss/prior_files/priors_PRIOR.toml
--out OUTDIR <the worker's per-fit options>` would run it, its files named by the item, with its
own log OUTDIR/<stem>.log, its rc in PD/<stem>.rc and its _post.h5 queued for spectra
(--spec-queue). An item whose name is not the fit's name is refused (rc 1). See worker_main.
"""
import argparse
import os
import re
import sys
import time
import traceback

_T_PROCESS0 = time.time()        # for the summary's process_elapsed_s (from the imports on)

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax

jax.config.update("jax_enable_x64", True)

from minerva_nss.fit.build_model import build
from minerva_nss.priors import read_prior_file
from efsps_photfit import config as C
from efsps_photfit.catalog import CatalogRefusal, _norm_id
from minerva_nss.fit.read_photometry import DEFAULT_BAND_SET, REPEATED_ID, read_photometry
from minerva_nss.priors.mass_and_redshift_priors import use_tabulated_mass_prior
from minerva_nss.provenance import provenance, write_json_atomic
from minerva_nss.utils import (BAND_SET_NAMES, WEIGHT_KEEP, fit_tag, kish_ess, prior_file_name,
                               prior_name, split_band_set, store_log_columns, weighted_quantiles,
                               write_atomic)
from minerva_nss.products import posterior_store
from minerva_nss.fit import fit_engine
from minerva_nss.fit.async_update import STRATEGIES
from minerva_nss.fit.fit_engine import ENGINES, EMULATORS, COMPILES, PeakMemory
from minerva_nss.fit.sampler import RESAMPLE_DROPPED, run_nss_jax

#: Fit status in the summary JSON ("status"). Only "ok" is a finished fit whose posterior is
#: complete; pipeline_status.py treats "bad_input" as final (never retried) and anything
#: other than "ok" as not done; make_catalog.py writes non-"ok" fits as masked rows.
#:   ok         terminated normally, logZ / logZ_err / ESS finite, ESS > 0
#:   timed_out  stopped by --max-seconds (the summary's timed_out is true)
#:   capped     stopped by --max-iterations
#:   nonfinite  the termination criterion became NaN (e.g. every live point has
#:              log L = -inf), or logZ, logZ_err or ESS is not finite, or ESS = 0
#:   bad_input  deterministic input failure (id not in the catalogue, no usable band);
#:              written by fit_one with no fit and no logZ
STATUSES = ("ok", "timed_out", "capped", "nonfinite", "bad_input")

#: FitModel's message when no band of the object is usable (efsps_photfit/model.py)
NO_VALID_PHOTOMETRY = "no valid photometry for this object."

#: per-fit options that a queue item gives, refused with --worker
ITEM_OPTIONS = ("catalog", "id", "out", "tag", "seed", "priors")


# ------------------------------------------------------------------ refusals and bad input
def _per_object_refusal(e):
    """True for the CatalogRefusals about this one object (id absent or on several rows, no
    valid magnification), which no retry can fix; False for refusals of the whole catalogue
    (missing error column, wrong unit, unknown file type), which must fail loudly instead."""
    m = str(e)
    return (m.endswith("not found.") or m.endswith(REPEATED_ID)
            or "has no valid magnification" in m or "has invalid mu=" in m)


def write_bad_input(args, reason, t_fit0=None, elapsed_from="process start (imports included)",
                    cfg=None):
    """<out>/<id>_<tag>.json = {"status": "bad_input", "reason", "id", "tag", "catalog",
    "config_used", "photometry": {"band_set"}, "prior" (file and hashes, given cfg),
    "provenance"}, with no logZ; fit_one returns it (exit code 0)."""
    t_fit0 = _T_PROCESS0 if t_fit0 is None else t_fit0
    os.makedirs(args.out, exist_ok=True)
    gid = _norm_id(args.id)
    out = {"status": "bad_input", "reason": reason, "id": gid, "tag": args.tag,
           "catalog": os.path.abspath(args.catalog), "config_used": _config_used_record(args),
           "photometry": {"band_set": _band_set(args)},
           "provenance": provenance(catalog=args.catalog, emulator={"path": read_prior_file.EMULATOR}),
           "process_elapsed_s": time.time() - t_fit0, "process_elapsed_from": elapsed_from}
    if cfg is not None:
        out["prior"] = {"file": cfg.path, "sha256": cfg.sha256, "file_sha256": cfg.file_sha256}
    path = os.path.join(args.out, f"{gid}_{args.tag}.json")
    write_json_atomic(path, out)
    print(f"[{gid}] BAD INPUT (not retried): {reason} -> {path}", flush=True)
    return out


def _band_set(args):
    return getattr(args, "band_set", None) or DEFAULT_BAND_SET


def _config_used_record(args):
    """{"sha256", "run"} of the run config the fit is made under, or None."""
    conf = getattr(args, "config_data", None)
    return None if conf is None else {"sha256": conf["sha256"], "run": conf["defines"]["run"]}


def _refuse_exact_mass_prior(cfg, mass_prior):
    """--mass-prior exact evaluates the mass function per call; refused (SystemExit) for a prior
    whose mass prior is a table already (the top hat), or one that the exact path would not
    evaluate as written (a tabulated mass function such as cosmos2020, or a flat_below floor):
    it would silently run the table and record "exact". getattr: such priors' config fields
    may not exist in this version of read_prior_file."""
    if mass_prior != "exact":
        return
    if cfg.mass_kind == "uniform":
        raise SystemExit(f"REFUSED: {cfg.label()} has the top-hat mass prior (logmass prior "
                         "\"uniform\"), a table that is already exact "
                         "(mass_and_redshift_priors.TopHatMassPrior): use --mass-prior tabulated "
                         "(the default)")
    mf, fb = getattr(cfg, "mass_function", None), getattr(cfg, "flat_below", None)
    if mf == "cosmos2020" or fb is not None:
        what = " and ".join(([f"mass_function {mf!r}"] if mf == "cosmos2020" else [])
                            + ([f"flat_below {fb!r}"] if fb is not None else []))
        raise SystemExit(f"REFUSED: {cfg.label()} has a tabulated mass prior ({what}), which "
                         "--mass-prior exact does not evaluate: use --mass-prior tabulated "
                         "(the default)")


# ------------------------------------------------------------------ summary
def _summary_head(model, res, phot, args, tag):
    """The summary entries that need no usable posterior weights."""
    w = res["w"]
    with np.errstate(invalid="ignore", divide="ignore"):    # NaN only for "nonfinite" runs
        ess = kish_ess(w)
        logz, logz_err = float(np.mean(res["logz_draws"])), float(np.std(res["logz_draws"]))
    return {
        "id": phot.id, "tag": tag, "n_dim": model.n_dim, "n_bands_used": int(model.valid.sum()),
        "z_catalog": phot.z_catalog, "mu": phot.mu,
        "settings": {"n_live": args.n_live, "num_delete": args.num_delete,
                     "num_inner_steps": args.num_inner_steps, "seed": args.seed,
                     "termination": args.termination},
        "logZ": logz, "logZ_err": logz_err,
        "max_logL": float(res["logl"].max()),
        "chi2_at_max": None,
        "ess": float(ess), "n_dead": int(len(w)), "iterations": res["iterations"],
        "wall_s": res["wall_s"], "timed_out": res["timed_out"],
    }


def summarise(model, res, phot, args, tag):
    """-> (summary dict, theta of every sample). A run with status "nonfinite" (no usable
    weights) gets the entries that need no weights, empty percentiles and
    theta None."""
    if res.get("status") == "nonfinite":
        out = _summary_head(model, res, phot, args, tag)
        out["percentiles"] = {}
        return out, None
    # sampling coordinates other than the standard cube (--mass-coord marginal)
    # come with their own 26-d theta, including a posterior draw of logmass per sample
    theta = res["theta"] if "theta" in res else model.prior_transform(res["u"])
    w = res["w"]
    keep = w > WEIGHT_KEEP * w.max()
    names = model.free
    out = _summary_head(model, res, phot, args, tag)
    out["percentiles"] = {n: weighted_quantiles(theta[keep, i], w[keep]) for i, n in enumerate(names)}
    best = theta[np.argmax(res["logl"])]
    fm, sig_emu, _ = model.model_fluxes(best[None, :])
    v = model.valid
    var = model._var_obs + sig_emu[0, v] ** 2
    out["chi2_at_max"] = float(np.sum((model._fv - fm[0, v]) ** 2 / var))
    if "zred" in model.col:
        z = theta[:, model.col["zred"]]
        edges = np.array([0.0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 10, 12, 15.1])
        frac = np.array([w[(z >= a) & (z < b)].sum() for a, b in zip(edges[:-1], edges[1:])])
        out["z_weight_by_bin"] = {f"{a:g}-{b:g}": float(f) for a, b, f in
                                  zip(edges[:-1], edges[1:], frac) if f > 1e-4}
        out["z_at_max_logL"] = float(best[model.col["zred"]])
    return out, theta


# ------------------------------------------------------------------ one fit
class _BadInput(Exception):
    """This galaxy's deterministic input failure: fit_one records it as status bad_input."""


def _check_options(args):
    """Settle the per-fit defaults, read the prior file and refuse (SystemExit) a prior file or
    option combination that cannot run: setup errors, not this galaxy's, so they fail loudly
    before any work. -> the prior configuration (read_prior_file)."""
    args.n_prior_start = int(args.n_prior_start)
    if args.num_inner_steps is None:
        args.num_inner_steps = default_inner_steps(args.mass_coord)
    try:
        cfg = read_prior_file.as_prior_file(args.priors)
    except read_prior_file.PriorFileError as e:
        raise SystemExit(f"REFUSED prior file: {e}")
    if cfg.dust_cap() is not None and args.mass_coord != "marginal":
        raise SystemExit(f"REFUSED: {cfg.label()} sets av_cap, which lives in the mass integral: "
                         f"it needs --mass-coord marginal, not {args.mass_coord} (or a prior file "
                         "with av_cap = \"none\")")
    _refuse_exact_mass_prior(cfg, args.mass_prior)
    if args.resample_dropped < 0:
        raise SystemExit(f"REFUSED: --resample-dropped {args.resample_dropped}: must be >= 0")
    if args.mass_coord == "marginal" and args.mass_prior != "tabulated":
        raise SystemExit("REFUSED: --mass-coord marginal needs --mass-prior tabulated")
    if args.save_draws <= 0 and not args.no_postprocess:
        raise SystemExit("REFUSED: --save-draws 0: the _post.h5 holds the stored posterior "
                         "(add --no-postprocess for no stored posterior)")
    if getattr(args, "config_data", None) is not None:
        _check_config_fit(args, cfg)
    return cfg


def default_inner_steps(mass_coord):
    """Slice steps per new point when --num-inner-steps is not given."""
    return 32 if mass_coord == "marginal" else 130


_CATALOG_CHECKED = {}


def _check_config_fit(args, cfg):
    """Refuse (SystemExit) this fit under the run config: its catalogue not in the config or
    with other band columns or size (checked once per catalogue and process), its prior not the
    config's (name and file hash), its seed not the seed rule's."""
    from minerva_nss.production_run import run_config as RC
    conf = args.config_data
    key = (conf["sha256"], os.path.realpath(args.catalog))
    if key not in _CATALOG_CHECKED:
        _CATALOG_CHECKED[key] = RC.check_catalog(conf, args.catalog)
    reasons = list(_CATALOG_CHECKED[key])
    name = prior_name(args.priors or read_prior_file.DEFAULT_PRIORS)
    r = RC.check_prior(conf, name, cfg.file_sha256)
    if r:
        reasons.append(r)
    if args.seed != conf["defines"]["seed"]["seed"]:
        reasons.append(f"seed {args.seed}, the seed rule's {conf['defines']['seed']['seed']}")
    if reasons:
        raise SystemExit(f"REFUSED (config {args.config_used}): " + "; ".join(reasons))


def _selected(args, phot):
    """Reason the galaxy is outside the config's selection (use_phot != 1), or None."""
    from minerva_nss.production_run import run_config as RC
    entry = RC.find_catalog(args.config_data, args.catalog)
    sel = entry["selection"]
    v = (phot.meta or {}).get(sel["column"])
    if v is None or v != sel["equals"]:
        return (f"{args.catalog}: object {phot.id}: {sel['column']} = {v}, outside the run's "
                f"selection ({sel['column']} == {sel['equals']}): not fitted")
    return None


def _read_inputs(args, cfg):
    """This galaxy's photometry, its prior (the catalogue redshift filled in where the prior file
    asks for it) and its model. Raises _BadInput for this galaxy's deterministic input failures
    (recorded once as status bad_input, exit code 0, so job scripts judge by the file and
    pipeline_status.py never retries it); anything else propagates (non-zero exit, no json).
    -> (phot, cfg, model)."""
    try:
        phot = read_photometry(args.catalog, [args.id], band_set=_band_set(args))[0]
    except CatalogRefusal as e:
        if not _per_object_refusal(e):
            raise                      # the catalogue itself is unreadable: not this galaxy's
        raise _BadInput(str(e))
    if getattr(args, "config_data", None) is not None:
        why = _selected(args, phot)
        if why:
            raise _BadInput(why)
    try:                               # zred from the catalogue: this galaxy's value, or bad_input
        cfg = cfg.resolve_redshift(args.catalog, phot.id)
    except read_prior_file.BadRedshift as e:
        raise _BadInput(str(e))
    try:
        # the emulator of this band list, if this process has loaded it (build_model.build checks it)
        model = build(phot, priors=cfg, emu=EMULATORS.get(phot.bands))
        EMULATORS.put(model.emu)
    except ValueError as e:
        if str(e) != NO_VALID_PHOTOMETRY:
            raise
        raise _BadInput(f"{args.catalog}: object {phot.id}: {e}")
    if args.mass_prior == "tabulated":
        use_tabulated_mass_prior(model)
    return phot, cfg, model


def _report_start(args, phot, cfg, model):
    """The log's lines on what is about to be fitted, and how."""
    print(f"[{phot.id}] JAX model: {model.n_dim} free params, {int(model.valid.sum())} bands, "
          f"n_live={args.n_live}, num_delete={args.num_delete}, "
          f"num_inner_steps={args.num_inner_steps}, seed={args.seed}, mass prior {args.mass_prior}, "
          f"prior start {args.n_prior_start} (dropped discards resampled to "
          f"{args.resample_dropped}), mass coordinate {args.mass_coord}, "
          f"emulator {C.net_for_md5(model.emu.md5)} ({model.emu.md5})",
          flush=True)
    print(f"[{phot.id}] {cfg.summary_line()}", flush=True)


def _sample(args, model, engines):
    """The NSS run (sampler.run_nss_jax) at the options' settings."""
    return run_nss_jax(model, args.n_live, args.num_delete, args.num_inner_steps, args.seed,
                       args.termination, args.max_seconds, n_prior_start=args.n_prior_start,
                       strategy=args.strategy,
                       keep_discards=args.keep_discards, mass_coord=args.mass_coord,
                       max_iterations=args.max_iterations, engines=engines,
                       resample_dropped=args.resample_dropped)


def _fit_summary(args, cfg, model, phot, res):
    """The fit's summary: its status first, then summarise's entries, the settings and what the
    fit ran with (likelihood, engine, prior, catalogue, emulator, photometry).
    -> (summary, theta of every sample or None)."""
    summary, theta = summarise(model, res, phot, args, args.tag)
    status = res["status"]
    if status != "nonfinite" and not (np.isfinite(summary["logZ"]) and np.isfinite(summary["logZ_err"])
                                      and np.isfinite(summary["ess"]) and summary["ess"] > 0):
        status = "nonfinite"
    summary = {"status": status, **summary}
    summary["settings"]["n_prior_start"] = args.n_prior_start
    summary["settings"]["max_iterations"] = args.max_iterations
    summary["settings"]["strategy"] = args.strategy
    summary["settings"]["max_seconds"] = args.max_seconds
    summary["settings"]["keep_discards"] = args.keep_discards
    summary["settings"]["resample_dropped"] = args.resample_dropped
    if "prior_start" in res:
        summary["prior_start"] = res["prior_start"]
    summary["likelihood"] = ("pure JAX (likelihood.JaxLogLike)" if args.mass_coord == "cdf" else
                             "pure JAX, mass integrated out (mass_integrated_likelihood.MassMarginal); "
                             "logl/max_logL are the mass-marginal L', logZ is the same evidence")
    summary["mass_coord"] = args.mass_coord
    summary["compile_s"] = res["compile_s"]
    summary["engine"] = res["engine"]
    summary["mass_prior"] = args.mass_prior
    summary["malloc_tuning"] = fit_engine.MALLOC_TUNING
    summary["xla_flags"] = os.environ.get("XLA_FLAGS", "")
    # the whole prior: file, sha256, canonical content (what rebuilds use), final bounds
    summary["prior"] = cfg.record(model)
    summary["catalog"] = os.path.abspath(args.catalog)
    summary["emulator"] = {"file": os.path.basename(model.emu.path), "md5": model.emu.md5,
                           "net": C.net_for_md5(model.emu.md5)}
    summary["emu_dtype"] = res["emu_dtype"]
    summary["provenance"] = provenance(catalog=args.catalog, emulator=summary["emulator"])
    summary["config_used"] = _config_used_record(args)
    summary["photometry"] = {k: phot.meta.get(k) for k in ("band_set", "dropped_bands",
                                                         "left_out_by_band_set",
                                                         "masked_negative", "mu_source",
                                                         "z_spec", "excluded_miri",
                                                         "miri_rule")}
    summary["bands_used"] = [b for b, ok in zip(phot.bands, phot.valid) if ok]
    return summary, theta


def _save_full_npz(stem, model, res, theta):
    """<stem>.npz: every weighted sample (u, theta, log L, w), the log Z draws and the names."""
    np.savez_compressed(stem + ".npz", u=res["u"], theta=theta, logl=res["logl"], w=res["w"],
                        logz_draws=res["logz_draws"], names=np.array(model.free))


def _write_samples(args, cfg, model, phot, res, theta, summary, stem):
    """<stem>.npz (with --full-npz, the default), and the stored posterior built (--save-draws; it is
    written by _postprocess_fit into the _post.h5, else by _write_store). Nothing for a fit with
    no usable weights (theta None). -> the stored posterior (posterior_store.build_store) or None."""
    if args.full_npz and theta is not None:
        _save_full_npz(stem, model, res, theta)
    if args.save_draws <= 0 or theta is None:
        return None
    # the stored posterior (posterior_store.py), from the same samples and weights, with its
    # own random stream: nothing the fit writes otherwise depends on it
    return posterior_store.build_store(theta, res["w"], res["logl"], model.free,
                                       args.save_draws, args.draws_beta, args.seed,
                                       log_columns=store_log_columns(cfg, model.free))


def _write_store(args, phot, store, summary, stem):
    """The stored posterior's description for the summary (None without one), after writing it
    to <stem>_draws.npz if it did not go into the _post.h5."""
    if store is None:
        return None
    pp = summary.get("postprocess") or {}
    if "store_bytes" in pp:
        info = posterior_store.describe(store, pp["store_bytes"])
        info["file"] = "_post.h5"
    else:
        nbytes = posterior_store.write_store(stem + "_draws.npz", store, logZ=summary["logZ"],
                                             logZ_err=summary["logZ_err"])
        info = posterior_store.describe(store, nbytes)
        info["file"] = "_draws.npz"
    print(f"[{phot.id}] stored posterior in {info['file']}: {info['n']} of {info['n_source']} "
          f"samples, beta {args.draws_beta:g}, own ESS {info['ess_own']:.0f}, "
          f"{info['bytes'] / 1e3:.0f} kB", flush=True)
    return info


def _postprocess_fit(args, model, phot, res, theta, summary, stem, store):
    """<stem>_post.h5 (postprocess.py, with the stored posterior `store` in it) unless
    --no-postprocess, only for status ok (a timed-out, capped or non-finite posterior is
    incomplete); the outcome goes to summary["postprocess"].
    A failure is recorded there, not raised, and keeps the full .npz so postprocess.py can be
    rerun on it."""
    status = summary["status"]
    if args.no_postprocess:
        return
    if status != "ok":
        summary["postprocess"] = {"skipped": f"fit status {status}: the posterior is incomplete"}
        print(f"[{phot.id}] status {status}: postprocessing skipped", flush=True)
        return
    from minerva_nss.products.postprocess import postprocess
    try:
        summary["postprocess"] = postprocess(model, phot, theta, res["w"], summary,
                                             stem + "_post.h5", args.seed, store)
        pp = summary["postprocess"]
        print(f"[{phot.id}] postprocessed in {pp['postprocess_s']:.1f} s (compute "
              f"{pp['compute_s']:.2f} s, write {pp['write_s']:.2f} s, fsync {pp['fsync_s']:.2f} s, "
              f"rename {pp['replace_s']:.3f} s) -> {pp['file']}", flush=True)
    except Exception as e:
        tb = traceback.format_exc()
        print(f"[{phot.id}] POSTPROCESSING FAILED: {e!r}\n{tb}", flush=True)
        summary["postprocess"] = {"error": repr(e), "traceback": tb}
        if not args.full_npz:
            _save_full_npz(stem, model, res, theta)
            summary["postprocess"]["full_npz_saved_for_rerun"] = True


def _diagnostics(res, store, gid):
    """The summary's "diagnostics": the run's sampling diagnostics (sampler.sampling_diagnostics:
    the insertion-rank test and the slice-chain summary) and "redshift_solutions", the
    redshift-solution table of the stored posterior (posterior_store.solution_table: each
    solution's range, weight, weighted median z, best log L and rows; None without a stored
    posterior or with the redshift fixed). Written after postprocessing: the _post.h5 does not
    hold them."""
    out = dict(res.get("diagnostics") or {})
    t0 = time.time()
    sols = None
    if store is not None and "zred" in [str(n) for n in store["names"]]:
        tab = posterior_store.load_draws(store).solution_table()
        sols = {"from": "the stored posterior (posterior_store.solution_table)",
                "n_solutions": len(tab["solutions"]),
                "solutions": [{"z_lo": round(r["z_lo"], 4), "z_hi": round(r["z_hi"], 4),
                               "weight": round(r["weight"], 4),
                               "z_median": round(r["z_median"], 4),
                               "best_logl": None if r["best_logl"] is None
                               else round(r["best_logl"], 2),
                               "n_rows": r["n_rows"]} for r in tab["solutions"]],
                "weight_unlisted": round(tab["weight_unlisted"], 4),
                "seconds": round(time.time() - t0, 4)}
    out["redshift_solutions"] = sols
    ins = (out.get("insertion") or {}).get("run")
    sl = (out.get("slice") or {}).get("run")
    if ins and sl:
        print(f"[{gid}] diagnostics: insertion ranks KS p {ins['p_value']}, mean rank "
              f"{ins['mean_rank']}; slice memory {sl['memory']}, shrinks per step "
              f"{sl['shrinks_per_step']['mean']}; "
              + ("no redshift-solution table" if sols is None else
                 "redshift solutions " + ", ".join(f"z {r['z_median']:.2f} ({r['weight']:.2f})"
                                                   for r in sols["solutions"])), flush=True)
    return out


def _record_costs(summary, args, c_fit0, t_fit0, elapsed_from, peak):
    """The fit's XLA compiles (from COMPILES snapshot c_fit0 on), elapsed time and peak memory,
    into the summary."""
    c_fit1 = COMPILES.snapshot()          # every XLA compile of this fit, build to here
    summary["engine"]["xla_compiles_this_fit"] = c_fit1[0] - c_fit0[0]
    summary["engine"]["xla_compile_s_this_fit"] = c_fit1[1] - c_fit0[1]
    summary["engine"]["xla_compiles_process"] = c_fit1[0]
    summary["engine"]["xla_compile_s_process"] = c_fit1[1]
    summary["process_elapsed_s"] = time.time() - t_fit0
    summary["process_elapsed_from"] = elapsed_from
    if peak is not None:
        summary["peak_memory_mb"], summary["peak_memory_how"] = peak.peak_mb()
    if getattr(args, "worker", False):
        # a worker runs many fits: the process's lifetime RSS peak is not this fit's. Linux:
        # VmHWM after the per-fit reset (= peak_memory_mb); macOS: none (RSS keeps freed pages)
        per_fit = (peak is not None and sys.platform.startswith("linux")
                   and "reset per fit" in (summary.get("peak_memory_how") or ""))
        summary["peak_rss_mb"] = summary["peak_memory_mb"] if per_fit else None
        summary["peak_rss_how"] = ("worker mode: VmHWM this fit (reset at its start)" if per_fit
                                   else "worker mode: no per-fit RSS peak on this system "
                                        "(see peak_memory_mb)")
    else:
        summary["peak_rss_mb"] = fit_engine.peak_rss_mb()
        summary["peak_rss_how"] = ("ru_maxrss: peak resident set of this one-fit process"
                                   + (" (macOS: overstates, freed pages stay counted)"
                                      if sys.platform == "darwin" else ""))


def _write_json(stem, summary, gid):
    """<stem>.json, atomically (tmp + fsync + replace): job scripts take a valid json as "this
    fit is finished", so a fit killed while writing it must not leave a truncated one behind.
    Non-finite numbers are written as null (JSON has no NaN)."""
    t_json = time.time()
    write_json_atomic(stem + ".json", summary)
    print(f"[{gid}] json written in {time.time() - t_json:.3f} s (with fsync)", flush=True)


def _report_done(gid, s):
    """The log's closing lines: status, evidence, fit quality, cost and the engine."""
    def num(x, fmt):
        return "n/a" if x is None or not np.isfinite(x) else format(x, fmt)

    print(f"[{gid}] done, status {s['status']}: logZ {num(s['logZ'], '.2f')} +- "
          f"{num(s['logZ_err'], '.2f')}, max logL {num(s['max_logL'], '.2f')} (chi2 "
          f"{num(s['chi2_at_max'], '.1f')}), ESS {num(s['ess'], '.0f')}, "
          f"{s['iterations']} iterations, wall {s['wall_s']:.0f} s + compile "
          f"{s['compile_s']:.0f} s")
    if "z_weight_by_bin" in s:
        print(f"[{gid}] z weight by bin: {s['z_weight_by_bin']}; z at max logL "
              f"{s['z_at_max_logL']:.3f}")
    e = s["engine"]
    print(f"[{gid}] engine {'reused' if e['reused'] else 'new'}, prior-draw cache "
          f"{e['prior_draw_cache']}, {e['xla_compiles_this_fit']} XLA compiles this fit "
          f"({e['xla_compiles_process']} in the process)", flush=True)


def fit_one(args, t_fit0, elapsed_from, peak=None, engines=None):
    """One galaxy's fit, exactly as the one-galaxy command line runs it (args: the parsed
    options with --catalog/--id/--out/--tag/--seed/--priors set). Writes <out>/<id>_<tag>.json
    (and .npz, _post.h5 or _draws.npz as asked) and returns the summary written (None if
    nothing was written). Raises (SystemExit for refusals) on anything that is not this
    galaxy's deterministic input failure. t_fit0: the time process_elapsed_s counts from
    (elapsed_from says which); peak: a started PeakMemory for this fit's peak memory."""
    c_fit0 = COMPILES.snapshot()
    cfg = _check_options(args)
    try:
        phot, cfg, model = _read_inputs(args, cfg)
    except _BadInput as e:
        return write_bad_input(args, str(e), t_fit0, elapsed_from, cfg=cfg)
    _report_start(args, phot, cfg, model)
    res = _sample(args, model, engines)
    summary, theta = _fit_summary(args, cfg, model, phot, res)
    os.makedirs(args.out, exist_ok=True)
    stem = os.path.join(args.out, f"{phot.id}_{args.tag}")
    store = _write_samples(args, cfg, model, phot, res, theta, summary, stem)
    # postprocessing before the json: job scripts take the json as "this fit is finished"
    _postprocess_fit(args, model, phot, res, theta, summary, stem, store)
    draws_info = _write_store(args, phot, store, summary, stem)
    if draws_info is not None:            # after postprocessing, so _post.h5's copy of the
        summary["draws"] = draws_info     # summary has no "draws" entry
    summary["diagnostics"] = _diagnostics(res, store, phot.id)
    _record_costs(summary, args, c_fit0, t_fit0, elapsed_from, peak)
    _write_json(stem, summary, phot.id)
    _report_done(phot.id, summary)
    return summary


# ------------------------------------------------------------------ worker mode
def _affinity_line():
    """The job script's AFF line: the CPUs this process may run on and how many physical cores
    they are."""
    if not hasattr(os, "sched_getaffinity"):
        return f"affinity: not available on this system ({sys.platform})"
    a = sorted(os.sched_getaffinity(0))
    try:
        c = {open(f"/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list").read().strip()
             for i in a}
        return f"affinity {a} = {len(c)} physical core(s)"
    except OSError as e:
        return f"affinity {a} = ? physical core(s) ({e})"


def _read_item(path):
    """CATALOG ID PRIOR SEED OUTDIR of a queue file, or None if it is gone or malformed."""
    try:
        with open(path) as fh:
            f = fh.read().split()
    except OSError:
        return None
    if len(f) != 5:
        return None
    return f


def _claim(q, current):
    """Claim the next queue item: rename Q/STEM to Q/.taken/STEM (a rename failing because the
    item is gone means another worker took it; any other failure raises, see _rename_claim).
    Items with the CATALOG and PRIOR of `current` (the worker's engine) first, by name; then
    any, by name. -> (stem, fields or None if malformed) or None (queue empty)."""
    taken = os.path.join(q, ".taken")
    os.makedirs(taken, exist_ok=True)
    while True:
        names = sorted(n for n in os.listdir(q) if not n.startswith("."))
        if not names:
            return None
        items = [(n, _read_item(os.path.join(q, n))) for n in names]
        if current is not None:
            items = ([it for it in items if it[1] and (it[1][0], it[1][2]) == current]
                     + [it for it in items if not (it[1] and (it[1][0], it[1][2]) == current)])
        for n, f in items:
            try:
                _rename_claim(q, n, taken)
            except FileNotFoundError:
                if not os.path.exists(os.path.join(q, n)):
                    continue                 # the item is gone: another worker took it
                raise
            if f is None:                    # read before the rename failed: read the claimed copy
                f = _read_item(os.path.join(taken, n))
            return n, f
        # every rename failed: the queue changed under us; look again


def _rename_claim(q, n, taken):
    """os.rename(Q/n, Q/.taken/n). Only the item's own disappearance (ENOENT, the item gone)
    means another worker took it; anything else (Q/.taken missing, EACCES, ...) is not
    retried in a loop: Q/.taken is recreated once and the rename tried again, then it raises
    (the worker exits non-zero instead of spinning)."""
    src, dst = os.path.join(q, n), os.path.join(taken, n)
    try:
        os.rename(src, dst)
        return
    except FileNotFoundError:
        if not os.path.exists(src):
            raise                            # the item is gone (another worker): the caller skips it
        err = sys.exc_info()[1]
    except OSError as e:
        err = e
    print(f"[worker] claiming {n}: {err!r}; recreating {taken} and trying once more", flush=True)
    os.makedirs(taken, exist_ok=True)
    try:
        os.rename(src, dst)
    except FileNotFoundError as e:
        if not os.path.exists(src):
            raise                            # taken meanwhile
        raise OSError(f"cannot claim {src}: {e!r} (after recreating {taken})") from e


class _FdRedirect:
    """fd-level redirect of stdout and stderr (C-level output included) to a file."""

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        sys.stdout.flush()
        sys.stderr.flush()
        self.fh = open(self.path, "w")
        try:
            self.saved = os.dup(1), os.dup(2)
        except OSError:
            self.fh.close()
            raise
        os.dup2(self.fh.fileno(), 1)
        os.dup2(self.fh.fileno(), 2)
        return self

    def __exit__(self, *exc):
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            os.dup2(self.saved[0], 1)
            os.dup2(self.saved[1], 2)
            os.close(self.saved[0])
            os.close(self.saved[1])
            self.fh.close()
        return False


def worker_main(args):
    """--worker: claim queue items one at a time and fit each in this process (contract:
    the job script blanca/tasklist_layout.sbatch). Per item STEM = <ID>_<PRIOR>_<BANDSET>_seed<SEED>
    (utils.fit_stem, the worker's band set; an item named otherwise is refused, rc 1):
    after a successful claim, STEM is appended to PD/NAME.claimed. Past --latest-start the item
    is skipped (empty PD/STEM.skip, not counted towards --max-fits). Otherwise stdout and stderr
    go to OUTDIR/STEM.log (the affinity line, the fit's own output, then the peak-memory line),
    the fit runs as the one-galaxy command line would (fit_one), rc = 0 for a fit that ended
    normally (any status, bad_input included), 1 for an exception, a SystemExit's non-zero int
    code otherwise 1; the worker goes on. Then: with --spec-queue, rc 0, a non-empty json and a
    _post.h5, the _post.h5 path is queued (QS/.STEM then renamed to QS/STEM; a failure there is
    logged and leaves rc 0); a fit log that cannot be opened is rc 1; if rc != 0, a 2 s
    pause; PD/STEM.rc written atomically; one line to the worker's own stdout. Exit 0 after
    --max-fits fits have started or when the queue is empty."""
    q, pd, name = args.queue, args.pass_dir, args.worker_id
    os.makedirs(pd, exist_ok=True)
    claimed_path = os.path.join(pd, f"{name}.claimed")
    n_started, current, t_w0 = 0, None, time.time()
    print(f"[worker {name}] queue {q}, pass dir {pd}, at most {args.max_fits} fits"
          + (f", latest start {args.latest_start:.0f}" if args.latest_start is not None else "")
          + f"; {_affinity_line()}", flush=True)
    while n_started < args.max_fits:
        got = _claim(q, current)
        if got is None:
            print(f"[worker {name}] queue empty", flush=True)
            break
        stem, fields = got
        with open(claimed_path, "a") as fh:
            fh.write(stem + "\n")
            fh.flush()
        if args.latest_start is not None and time.time() > args.latest_start:
            open(os.path.join(pd, f"{stem}.skip"), "w").close()
            print(f"[worker {name}] {stem} skipped (past --latest-start)", flush=True)
            continue
        n_started += 1
        rc, info = _run_item(args, stem, fields)
        if fields is not None:
            current = (fields[0], fields[2])
        if (rc == 0 and args.spec_queue and fields is not None):
            _queue_spectra(args.spec_queue, stem, fields[4], info)
        if rc != 0:
            time.sleep(2)
        write_atomic(os.path.join(pd, f"{stem}.rc"), f"{rc}\n", fsync=False)
        pk = info.get("peak_mb")
        print(f"[worker {name}] {stem} rc {rc} status {info.get('status', '-')} "
              f"{info.get('seconds', 0.0):.0f} s, engine {info.get('engine', '-')}, prior-draw cache "
              f"{info.get('cache', '-')}, XLA compiles {info.get('compiles', '-')}, peak "
              f"{'n/a' if pk is None else f'{pk:.0f}'} MB" + (", spectra queued" if info.get("spectra") else "")
              + (f"; {info['error']}" if info.get("error") else ""), flush=True)
    print(f"[worker {name}] done: {n_started} fit(s) started in {time.time() - t_w0:.0f} s; "
          f"{ENGINES.n_built} engine(s) built, {COMPILES.count} XLA compiles "
          f"({COMPILES.seconds:.1f} s) in the process", flush=True)
    return 0


def _queue_spectra(qs, stem, out, info):
    """After a fit with rc 0: if OUT/STEM.json is non-empty and OUT/STEM_post.h5 exists, queue
    the _post.h5 path (QS/.STEM, renamed to QS/STEM). A failure here is printed (traceback) to
    the worker's log and noted in info; it never changes the fit's rc."""
    js, post = os.path.join(out, f"{stem}.json"), os.path.join(out, f"{stem}_post.h5")
    try:
        if os.path.exists(js) and os.path.getsize(js) > 0 and os.path.exists(post):
            os.makedirs(qs, exist_ok=True)
            tmp = os.path.join(qs, "." + stem)
            with open(tmp, "w") as fh:
                fh.write(post + "\n")
            os.rename(tmp, os.path.join(qs, stem))
            info["spectra"] = "queued"
    except Exception as e:                     # noqa: BLE001
        traceback.print_exc()
        sys.stderr.flush()
        info["error"] = f"spectra queue entry not written: {e!r}"[:200]


def _run_item(args, stem, fields):
    """One claimed item: its log, its fit (fit_one) and its rc. -> (rc, info for the log line)."""
    t0 = time.time()
    c0 = COMPILES.count
    info = {}
    if fields is None:
        info["error"] = "queue item missing or malformed (want: CATALOG ID PRIOR SEED OUTDIR)"
        return 1, info
    catalog, gid, prior, seed, outdir = fields
    try:                                       # the fit's log: failing to open it is this
        os.makedirs(outdir, exist_ok=True)     # fit's rc 1 (traceback to the worker's log)
        red = _FdRedirect(os.path.join(outdir, f"{stem}.log"))
        red.__enter__()
    except OSError as e:
        traceback.print_exc()
        sys.stderr.flush()
        info["error"] = f"cannot open the fit's log: {e!r}"
        info["seconds"] = time.time() - t0
        return 1, info
    rc = 0
    pm = PeakMemory()
    try:
        print(_affinity_line(), flush=True)
        try:
            fa = argparse.Namespace(**vars(args))
            fa.catalog, fa.id, fa.priors, fa.out = catalog, gid, f"minerva_nss/prior_files/{prior_file_name(prior)}", outdir
            fa.tag, fa.seed = fit_tag(prior, seed, _band_set(args)), int(seed)   # files <id>_<tag>
            if f"{gid}_{fa.tag}" != stem:
                raise SystemExit(f"REFUSED: queue item {stem} is not named as its fit's files "
                                 f"({gid}_{fa.tag}, band set {_band_set(args)})")
            fit_engine.default_allocations()     # memory only: undo the last fit's mmap rule
            pm.start()
            summary = fit_one(fa, t_fit0=t0, elapsed_from="this fit's start (worker mode)",
                              peak=pm)
            if summary is not None:
                info["status"] = summary.get("status")
                e = summary.get("engine") or {}
                if e:
                    info["engine"] = "reused" if e.get("reused") else "new"
                    info["cache"] = e.get("prior_draw_cache")
        except SystemExit as e:
            code = e.code
            rc = code if isinstance(code, int) and code != 0 else 1
            if not isinstance(code, int) and code is not None:
                print(code, file=sys.stderr, flush=True)
            traceback.print_exc()
            info["error"] = f"SystemExit({code!r})"
        except Exception as e:                     # noqa: BLE001 (a fit's failure never stops the worker)
            traceback.print_exc()
            rc = 1
            info["error"] = repr(e)[:200]
        finally:
            mb, how = pm.peak_mb()
            info["peak_mb"] = mb
            print(f"[worker] peak memory this fit: {'n/a' if mb is None else f'{mb:.0f}'} MB ({how})",
                  flush=True)
    finally:
        red.__exit__(None, None, None)
    info["seconds"] = time.time() - t0
    info["compiles"] = COMPILES.count - c0
    return rc, info


# ------------------------------------------------------------------ command line
def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    # --catalog/--id are required, and --catalog/--id/--out/--tag/--seed/--priors are refused with
    # --worker (each queue item gives them); their defaults are applied in main
    p.add_argument("--catalog", default=None, help="the catalogue (required)")
    p.add_argument("--id", default=None, help="the galaxy's id (required)")
    p.add_argument("--out", default=None, help="output folder (default results)")
    p.add_argument("--tag", default=None,
                   help="output name tag, with the band set added (one_galaxy_tag): default jax "
                        "-> <id>_jax_<band set>; with --config-used, <prior>_seed<S> -> "
                        "<id>_<prior>_<band set>_seed<S> as the run's workers name it")
    # defaults: the production settings
    p.add_argument("--n-live", type=int, default=1000)
    p.add_argument("--num-delete", type=int, default=100)
    p.add_argument("--strategy", choices=list(STRATEGIES), default="async",
                   help="the slice chains' update strategy. async (default): chains do not wait "
                        "for each other; the same new points as blackjax (same slice algorithm and "
                        "random numbers) with about 2.5x fewer likelihood evaluations. blackjax: "
                        "blackjax's own update (chains in lockstep), the reference; XLA may round "
                        "the likelihood differently from async in the last bits")
    p.add_argument("--num-inner-steps", type=int, default=None,
                   help="slice steps per new point. Default 32 with --mass-coord marginal "
                        "(robust in 20-seed tests of 16-78 steps on 21 galaxies), 130 with "
                        "--mass-coord cdf")
    p.add_argument("--seed", type=int, default=None, help="random seed (default 0)")
    p.add_argument("--termination", type=float, default=-3.0)
    p.add_argument("--max-seconds", type=float, default=5400.0,
                   help="stop sampling after this many seconds (prior start not counted); the "
                        "fit gets status timed_out and no postprocessing. Default 5400 (90 min; "
                        "production fits take ~6-9 min on one core)")
    p.add_argument("--max-iterations", type=int, default=5000,
                   help="stop after this many NSS iterations; the fit gets status capped and no "
                        "postprocessing. Default 5000 (production fits take ~60-400)")
    p.add_argument("--mass-prior", choices=["exact", "tabulated"], default="tabulated",
                   help="tabulated (default): mass_and_redshift_priors.py, no mass function per call; "
                        "exact: the mass function evaluated per call")
    p.add_argument("--n-prior-start", type=float, default=1e6,
                   help="start from the best n_live of this many prior draws (see sampler.py). "
                        "Default 1e6; 0 (or any value <= n_live) gives the standard start")
    p.add_argument("--keep-discards", type=int, default=10000,
                   help="the best this many discarded prior draws keep their positions for the "
                        "posterior (the rest are the 'dropped' discards; see --resample-dropped)")
    p.add_argument("--resample-dropped", type=int, default=RESAMPLE_DROPPED, metavar="M",
                   help="represent the dropped discards (the prior-start draws outside the best "
                        "n_live + --keep-discards) in the posterior by M draws from them with "
                        "probability proportional to weight, each carrying 1/M of their weight "
                        "(all of them, each with its own weight, if there are no more than M). "
                        f"Default {RESAMPLE_DROPPED}. 0: leave them out (logZ and the "
                        "sampling are the same either way; their weight share is then missing "
                        "from the posterior, recorded as prior_start.weight_fraction_unrepresented "
                        "and warned about above 1%%)")
    p.add_argument("--mass-coord", choices=["cdf", "marginal"], default="marginal",
                   help="marginal (default): integrate mass out of the likelihood "
                        "(mass_integrated_likelihood.py; needs --mass-prior tabulated); cdf: "
                        "sample logmass through its prior inverse CDF")
    p.add_argument("--priors", default=None, metavar="FILE",
                   help="the prior file (read_prior_file.py): every parameter's prior, the redshift "
                        "(free, fixed, or each galaxy's catalogue value), the chained mass / "
                        "metallicity / SFH priors and the A_V cap. Default "
                        "minerva_nss/prior_files/priors_production.toml. The fit JSON stores the prior "
                        "used and its sha256 (\"prior\")")
    p.add_argument("--full-npz", dest="full_npz", action="store_true", default=True,
                   help="write <id>_<tag>.npz, all weighted samples (~14 MB; the default). With "
                        "--no-full-npz, the last one given wins")
    p.add_argument("--no-full-npz", dest="full_npz", action="store_false",
                   help="don't write <id>_<tag>.npz; use with --save-draws for large runs where "
                        "only the draws are copied back")
    p.add_argument("--save-draws", type=int, default=posterior_store.DEFAULT_N,
                   help="the stored posterior (posterior_store.py): this many of the fit's "
                        "weighted samples, kept without repeats with chance proportional to "
                        "weight^--draws-beta, each with its weight; in the _post.h5, or in "
                        "<id>_<tag>_draws.npz without one; read it with posterior_store.load_draws "
                        "(0 = none, only with --no-postprocess). Default 2000")
    # 0.7 with --save-draws 2000 in the job scripts: re-weighting between two mass priors on 29
    # galaxies, thinning then moves a redshift solution's share by a median 1 percentage point,
    # at ~118 kB a fit
    p.add_argument("--draws-beta", type=float, default=0.7,
                   help="--save-draws: keep each sample with chance proportional to its weight to "
                        "this power (1: in proportion to the posterior; < 1 keeps low-weight "
                        "tails more often, for re-weighting to other priors). Default 0.7")
    p.add_argument("--no-postprocess", action="store_true",
                   help="don't write <id>_<tag>_post.h5 (postprocess.py: percentiles, SFH, "
                        "stellar mass, SFRs, model photometry, the stored posterior and its 1000 "
                        "draws); the stored posterior then goes to <id>_<tag>_draws.npz")
    p.add_argument("--band-set", choices=BAND_SET_NAMES, default=DEFAULT_BAND_SET,
                   help="the bands fitted (read_photometry.py): bb (HST and JWST wide bands), "
                        "bb_mb (and the JWST medium bands; default) or bb_mb_miri (and MIRI: MIRI "
                        "is fitted only with this band set). In the output names")
    p.add_argument("--include-miri", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--config-used", default=None, metavar="FILE",
                   help="the run config (production_run/run_config.py): band set, sampler and "
                        "product settings and seed come from it; options that differ, and a "
                        "catalogue, prior file, code or environment other than its own, are "
                        "refused before any work")
    w = p.add_argument_group("worker mode (fit queue items until --max-fits or the queue is empty; "
                             "see worker_main)")
    w.add_argument("--worker", action="store_true",
                   help="fit queue items (files Q/<ID>_<PRIOR>_<BANDSET>_seed<SEED>, one line "
                        "CATALOG ID PRIOR SEED OUTDIR) in this one process, compiling once")
    w.add_argument("--queue", default=None, metavar="Q", help="the queue folder")
    w.add_argument("--pass-dir", default=None, metavar="PD",
                   help="folder of the rc, skip and claimed files")
    w.add_argument("--worker-id", default=None, metavar="NAME",
                   help="this worker's name (PD/NAME.claimed)")
    w.add_argument("--max-fits", type=int, default=10,
                   help="stop after this many fits have started (skips not counted); default 10")
    w.add_argument("--latest-start", type=float, default=None, metavar="EPOCH",
                   help="claims after this time (seconds since 1970) are skipped (PD/STEM.skip)")
    w.add_argument("--spec-queue", default=None, metavar="QS",
                   help="queue each finished fit's _post.h5 for spectra here")
    return p


#: run_fits options whose value a run config sets: dest -> (section, key) of the config
CONFIG_OPTIONS = {
    **{k: ("sampler", k) for k in ("n_live", "num_delete", "num_inner_steps", "strategy",
                                   "termination", "n_prior_start", "keep_discards",
                                   "resample_dropped", "mass_coord", "mass_prior",
                                   "max_iterations", "max_seconds")},
    "save_draws": ("products", "save_draws"), "draws_beta": ("products", "draws_beta"),
    "full_npz": ("products", "full_npz"), "no_postprocess": ("products", "postprocess"),
}


def given_options(argv):
    """The destinations of the options given on the command line argv (not defaulted)."""
    q = build_parser()
    for a in q._actions:
        a.default = argparse.SUPPRESS
    return set(vars(q.parse_args(argv)))


def apply_config_used(args, given):
    """Load the run config of --config-used into args.config_data and take the band set, the
    sampler and product settings and (one galaxy) the seed from it. SystemExit, one line, before
    any work: an unreadable or edited config; an option in `given` (destinations given on the
    command line) whose value differs from the config's; --spec-queue when the config makes
    no spectra; another postprocessing format; this process's code, libraries, emulator or
    network precision; a prior file whose content changed."""
    from minerva_nss.production_run import run_config as RC
    from minerva_nss.production_run.pipeline_status import FORMAT_VERSION
    try:
        conf = RC.load(args.config_used)
    except RC.ConfigError as e:
        raise SystemExit(f"REFUSED config: {e}")
    d = conf["defines"]
    reasons = []

    def take(dest, want):
        got = getattr(args, dest)
        if dest == "n_prior_start":
            got = int(got)
        if dest in given and got != want:
            reasons.append(f"--{dest.replace('_', '-')} {getattr(args, dest)!r} differs from the "
                           f"config's {want!r}")
        setattr(args, dest, want)

    for dest, (section, key) in CONFIG_OPTIONS.items():
        v = d[section][key]
        take(dest, (not v) if dest == "no_postprocess" else v)
    take("band_set", d["band_set"]["name"])
    if not args.worker:
        take("seed", d["seed"]["seed"])
    if args.spec_queue and not d["products"]["spectra"]:
        reasons.append("--spec-queue given, but the config's products make no spectra")
    if d["products"]["post_h5_format"] != FORMAT_VERSION:
        reasons.append(f"postprocess.py writes format {FORMAT_VERSION}, the config's "
                       f"{d['products']['post_h5_format']}")
    reasons += RC.check_environment(conf, e_fsps=False) + RC.check_prior_files(conf)
    if reasons:
        raise SystemExit(f"REFUSED (config {args.config_used}): " + "; ".join(reasons))
    for n in RC.config_notes(conf):
        print(f"[config] note: {n}", flush=True)
    args.config_data = conf


def one_galaxy_tag(tag, band_set):
    """The output tag of one galaxy with a band set: <prefix>_<band set>_seed<S> for a tag
    <prefix>_seed<S>, else <tag>_<band set>. A tag already ending in a band set's name is
    refused (ValueError)."""
    m = re.match(r"^(.+)_seed(-?\d+)$", tag)
    if m:
        return fit_tag(m.group(1), m.group(2), band_set)
    if split_band_set(tag)[1] is not None:
        raise ValueError(f"--tag {tag!r} ends in a band set's name; the band set is added to the "
                         "name (--band-set)")
    return f"{tag}_{band_set}"


def main(argv=None):
    p = build_parser()
    argv = sys.argv[1:] if argv is None else list(argv)
    args = p.parse_args(argv)
    if args.include_miri:
        raise SystemExit("REFUSED: --include-miri is no longer an option: use --band-set bb_mb_miri")
    args.config_data = None
    if args.worker:
        given = [o for o in ITEM_OPTIONS if getattr(args, o) is not None]
        if given:
            p.error("with --worker, " + ", ".join("--" + o for o in given) + " come from each "
                    "queue item and must not be given")
        missing = [o for o in ("queue", "pass_dir", "worker_id") if getattr(args, o) is None]
        if missing:
            p.error("--worker needs " + ", ".join("--" + o.replace("_", "-") for o in missing))
        if args.config_used:
            apply_config_used(args, given_options(argv))
        return worker_main(args)
    if args.catalog is None or args.id is None:
        p.error("the following arguments are required: "
                + ", ".join(o for o, v in (("--catalog", args.catalog), ("--id", args.id)) if v is None))
    args.out = "results" if args.out is None else args.out
    if args.config_used:
        apply_config_used(args, given_options(argv))
    args.seed = 0 if args.seed is None else args.seed
    if args.tag is None and args.config_used:      # the name a worker of the run gives the fit
        args.tag = fit_tag(prior_name(args.priors or read_prior_file.DEFAULT_PRIORS), args.seed,
                           args.band_set)
    else:
        try:
            args.tag = one_galaxy_tag("jax" if args.tag is None else args.tag, args.band_set)
        except ValueError as e:
            p.error(str(e))
    pm = PeakMemory()
    pm.start()
    fit_one(args, t_fit0=_T_PROCESS0, elapsed_from="process start (imports included)", peak=pm)


if __name__ == "__main__":
    sys.exit(main())
