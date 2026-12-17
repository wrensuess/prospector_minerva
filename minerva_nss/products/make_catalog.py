"""Gather every per-galaxy postprocessing file (<id>_<tag>_post.h5, postprocess.py) into
the collected HDF5 files and the FITS SPS catalogue. One script, one read of each file:
it does the job of the dynesty pipeline's save_perc.py, save_sfh.py, save_chain.py (+ split
runs and combine_chain.py), save_spec.py and save_final_catalog.py.

Outputs in --out (dataset names follow the dynesty pipeline's files wherever the quantity
exists). Together with the catalogue they hold everything to plot a galaxy (spectrum, photometry,
SFH, p(z)), readable with h5py alone (examples/plot_galaxy.py). Rows are the fitted galaxies in id
order (objid); quant_ and sfh_ hold every row, chains_ and spec_ come in parts of --part-size
(30,000) galaxies, part k holding rows k x part-size onwards (attrs part, n_parts, first_row; the
catalogue's and quant_'s "part" says which part holds a galaxy), so that part k of both is
downloaded together:
  quant_<prior>.h5   objid; part; (n, 7) percentiles: zred, total_mass, stellar_mass, met, mwa,
                     sfr10/30/100, ssfr10/30/100, dust2, dust_index, dust1_fraction,
                     log_fagn, log_agn_tau, gas_logz, duste_qpah, duste_umin, log_duste_gamma,
                     and the E-FSPS parameters the dynesty model lacks (logsfr_ratios_1-9,
                     gas_logu, gas_logn, delta_*); zred_ml, zred_spec (-99 = none),
                     logZ, logZ_err, ess; ok (row filled); fit_status (int8, codes in
                     attrs fit_status_codes) and timed_out (int8) for EVERY fit found;
                     rest_UVJugi, rest_gz, rest_NUVrJ (+ _colors, _map) from generate_spectra.py
  sfh_<prior>.h5     objid, percentiles (fractions), agebins_max (log10 yr),
                     sfh (n, 7, 100) Msun/yr on logspace(1, agebins_max, 100) yr;
                     mformed_cum (n, 7, 100) Msun formed before each lookback time and
                     mformed_cum_frac (n, 7, 100) as a fraction of the total formed mass.
                     The draws' per-bin SFRs and bin edges are NOT stored here: they follow
                     exactly from chains' zred, total_mass and logsfr_ratios_1-9
                     (postprocess.sfh_bins_from_chains; ~47 KB per galaxy saved).
  chains_<prior>_part<NNN>.h5   objid, theta_labels, chains (n, 1000, n_col) float32: 1,000
                     equal-weight draws of each galaxy as plain numbers (p(z) is the histogram
                     of the zred column): the dynesty 20 columns (zred ... log_duste_gamma), then
                     logsfr_ratios_1-9, gas_logu, gas_logn, delta_*, loglike (likelihood of the
                     draw at its own mass); from the per-galaxy files' draws
                     (posterior_store.read_draws)
  spec_<prior>_part<NNN>.h5     objid, bands (sedpy filter names), chi2 (best fit, the fit's own
                     variance), nbands, zred (best fit), obsmag / obsmag_unc (observed maggies,
                     NaN = not fitted), modmag_map (best-fit model maggies), modmag_perc (n, nb, 7);
                     wavspec (observed-frame A, the spectra's grid: utils.spectrum_wavelength),
                     and from generate_spectra.py modspec_map (n, n_bin) (best-fit spectrum,
                     observed f_nu in maggies per bin, at the best fit's z) and modspec_perc
                     (n, n_bin, 3) (the 15.9, 50, 84.1th percentiles over the draws, each draw at
                     its own z; attrs percents). From fits before format 4: the library's
                     rest-frame grid, each spectrum per rest-frame pixel
  sps_catalog/<catalogue>_SPScatalog_<version>.fits   every catalogue row; the dynesty columns
                     (id, ra, dec, z_spec, z_ml, z/mtot/mstar/met/mwa/dust2/dust_index/
                     dust1_fraction/logfagn/sfr10/30/100/ssfr10/30/100 _16/_50/_84, chi2,
                     nbands) plus logZ, logZ_err, ess, timed_out, fit_status ("ok",
                     "timed_out", "capped", "nonfinite", "bad_input", "post_unusable",
                     "unknown"; "" = no fit found) and part (-1 = no fit found); rows without a
                     usable fit are masked. Rest-frame U V J u g i and UV/VJ/gi/ug columns come
                     from generate_spectra.py (masked for galaxies it has not reached yet).
  missing_spectra.txt lists galaxies without spectra: generate_spectra.py --list catches up (for fits
                     in shards, given as <shard>.tar:<member>, rerunning their array element does).
  failed_files.txt, duplicate_ids.txt   (only if there are any)
Unreadable files keep their row with ok = 0 and NaN data, and are listed in failed_files.txt;
they are masked in the FITS catalogue. A fit whose spectra are on another wavelength grid than
the run's is post_unusable.

Fit status (run_fits.STATUSES): every fit is found from its <id>_<tag>.json as well as its
_post.h5, so a fit with no _post.h5 (timed out, capped, non-finite, bad input, or
postprocessing failed) still gets its row, masked, with its status; never a silently
missing or silently good row. The status comes from the json ("status"), else from the
_post.h5's copy of the summary; a summary without a status field counts as "ok" if it has
logZ and timed_out is false. "post_unusable": the fit says ok but its _post.h5 is
missing, unreadable or not in the common layout (failed_files.txt says which).
Where the fits are: --indir is searched for the per-galaxy files (<PRIOR>/<id>_<tag>_post.h5
and .json, the layout of runs not packed into shards) AND for shards (any
shards/<first>-<last>.tar with its .idx.json below --indir: the Blanca task-list jobs' one file
per array element, shards.py); shard members are read in place, crc32-checked, nothing is unpacked. The same fit
in a shard and as files counts once, from the shard; the same fit in two shards, from the one
packed last.
Provenance (provenance.py): the distinct nss commits, dirty flags, efsps-photfit commits,
emulator md5s, prior files, run manifests (sha256 and run name), band sets and library versions
of all fits, with counts, go into the HDF5 attrs ("provenance", JSON) and the FITS header; a run
whose fits disagree on the nss commit, emulator md5, prior file, manifest or band set is reported
with a WARNING.

    python -m minerva_nss.products.make_catalog --indir RESULTS --catalog PHOT.fits --out OUT [--workers 20]
"""
import argparse
import calendar
import fnmatch
import functools
import glob
import io
import json
import os
import re
import time
from collections import OrderedDict
from datetime import date
from multiprocessing import Pool
from types import SimpleNamespace

import h5py
import numpy as np

OLD_QUANT = OrderedDict([          # dynesty quant/chains name -> per-galaxy percentiles name
    ("zred", "zred"), ("total_mass", "logmass"), ("stellar_mass", "stellar_mass"),
    ("met", "logzsol"), ("mwa", "mwa"),
    ("sfr10", ("sfr", 0)), ("sfr30", ("sfr", 1)), ("sfr100", ("sfr", 2)),
    ("ssfr10", ("ssfr", 0)), ("ssfr30", ("ssfr", 1)), ("ssfr100", ("ssfr", 2)),
    ("dust2", "dust2"), ("dust_index", "dust_index"), ("dust1_fraction", "dust1_fraction"),
    ("log_fagn", "log_fagn"), ("log_agn_tau", "log_agn_tau"), ("gas_logz", "gas_logz"),
    ("duste_qpah", "duste_qpah"), ("duste_umin", "duste_umin"),
    ("log_duste_gamma", "log_duste_gamma")])
#: free parameters the OLD_QUANT entries already cover (by their per-galaxy name); every other
#: free parameter of the fits gets its own quant dataset, chains column and FITS columns, under its
#: efsps name, in the fits' order (production: logsfr_ratios_1-9, gas_logu, gas_logn, delta_*)
COVERED = {"zred", "logmass", "logzsol", "dust2", "dust_index", "dust1_fraction", "fagn", "agn_tau",
           "gas_logz", "duste_qpah", "duste_umin", "duste_gamma"}
LOG_OF = {"fagn": "log_fagn", "agn_tau": "log_agn_tau", "duste_gamma": "log_duste_gamma"}
#: OLD_QUANT entries that exist only when their parameter is free
QUANT_PARAM = {"dust2": "dust2", "dust_index": "dust_index", "dust1_fraction": "dust1_fraction",
               "log_fagn": "fagn", "log_agn_tau": "agn_tau", "gas_logz": "gas_logz",
               "duste_qpah": "duste_qpah", "duste_umin": "duste_umin", "log_duste_gamma": "duste_gamma"}

REST_BASE = ["rest_UVJugi", "rest_UVJugi_colors", "rest_gz", "rest_gz_colors",
             "rest_NUVrJ", "rest_NUVrJ_colors"]
REST_KEYS = REST_BASE + [k + "_map" for k in REST_BASE]     # generate_spectra.py; parrot names, shapes
BLOCK = 256                        # rows per write
PART_SIZE = 30000                  # galaxies per part of the chains_ and spec_ files (--part-size)
#: fit_status codes in quant_<prior>.h5 (attrs fit_status_codes); FITS fit_status has the names
FIT_STATUS = ["ok", "timed_out", "capped", "nonfinite", "bad_input", "post_unusable", "unknown"]
#: provenance entries collected over the run -> FITS header keywords
PROV_KEYS = OrderedDict([("nss_commit", "NSS_GIT"), ("nss_dirty", "NSS_DIRT"),
                         ("nss_source", "NSS_SRC"), ("efsps_commit", "EFSPS_GT"),
                         ("emulator_md5", "EMU_MD5"), ("prior_sha256", "PRIOR_SH"),
                         ("prior_file", "PRIORFIL"), ("manifest_sha256", "MANIFEST"),
                         ("run", "RUN"), ("band_set", "BANDSET"), ("v_python", "V_PYTHON"),
                         ("v_jax", "V_JAX"), ("v_jaxlib", "V_JAXLIB"), ("v_blackjax", "V_BLACKJ"),
                         ("v_numpy", "V_NUMPY"), ("v_scipy", "V_SCIPY"), ("v_h5py", "V_H5PY"),
                         ("v_astropy", "V_ASTROP")])


from minerva_nss.production_run import shards as SH   # noqa: E402
from minerva_nss.products.posterior_store import read_draws   # noqa: E402
from minerva_nss.utils import SPEC_PERCENTS, spectrum_wavelength   # noqa: E402


# a fit's file is a path, or a member of a shard: ("shard", tar path, [offset, size, crc32], name, mtime)
def src_name(src):
    return src if isinstance(src, str) else src[3]


def src_mtime(src):
    return os.path.getmtime(src) if isinstance(src, str) else src[4]


def src_bytes(src):
    """The bytes of a shard member (crc32 checked; raises if damaged)."""
    return SH.read_member(src[1], src[2])


def shard_sources(indir):
    """{stem path as the per-file layout would have it: (_post.h5 source or None, json source or None)}
    from every shard folder below indir (shards.read_fits: the newest copy of each fit; a
    damaged shard or fit is reported and left out)."""
    out = {}
    sdirs = sorted({os.path.dirname(p) for p in glob.glob(os.path.join(indir, "**", "shards", "*"),
                                                          recursive=True)})
    for sdir in sdirs:
        fits, problems, _ = SH.read_fits(sdir)
        for name, why in problems:
            print(f"WARNING shard {os.path.join(sdir, name)}: {why}", flush=True)
        for stem, (e, name) in fits.items():
            tarp = SH.paths(sdir, name)[0]
            t = e.get("packed_utc") or ""
            mt = calendar.timegm(time.strptime(t, "%Y-%m-%dT%H:%M:%SZ")) if t else 0.0
            pair = [None, None]
            for suf, k in (("_post.h5", 0), (".json", 1)):
                if suf in e["m"]:
                    pair[k] = ("shard", tarp, e["m"][suf], f"{name}.tar:{e['prior']}/{stem}{suf}", mt)
            out[os.path.join(os.path.dirname(sdir), e["prior"], stem)] = pair
    return out


def file_id(path):
    return int(re.match(r"(\d+)_", os.path.basename(src_name(path))).group(1))


def fit_status(summary):
    """Status of a fit from its summary (json or the _post.h5 copy). A summary without a status
    field: "ok" if it has logZ and did not time out."""
    st = summary.get("status")
    if st is not None:
        return st if st in FIT_STATUS else "unknown"
    if summary.get("timed_out"):
        return "timed_out"
    return "ok" if "logZ" in summary else "unknown"


def prov_brief(summary, prov):
    """The provenance entries the collected products report (PROV_KEYS), from a fit's
    provenance (provenance.py), or, for fits without one, from what the summary has."""
    p = prov or {}
    pc = summary.get("postprocess_code") or {}
    out = {"nss_commit": p.get("nss_commit") or pc.get("git") or "unknown",
           "nss_dirty": p.get("nss_dirty", pc.get("dirty")),
           "nss_source": p.get("nss_source") or ("git" if pc.get("git") else "unknown"),
           "efsps_commit": p.get("efsps_commit") or "unknown",
           "emulator_md5": p.get("emulator_md5") or (summary.get("emulator") or {}).get("md5")
           or "unknown",
           # the fit's prior FILE (run_fits.py --priors; read_prior_file.py): its hash, not that of
           # the per-galaxy prior used (a catalogue redshift differs per galaxy); fits made
           # before prior files existed store none
           "prior_sha256": ((summary.get("prior") or {}).get("file_sha256")
                            or (summary.get("prior") or {}).get("sha256") or "unknown"),
           "prior_file": os.path.basename((summary.get("prior") or {}).get("file") or "") or "unknown",
           # the run manifest the fit was made under (production_run/run_manifest.py), and its
           # band set; fits made without a manifest, or before band sets, record none
           "manifest_sha256": (summary.get("manifest") or {}).get("sha256") or "none",
           "run": (summary.get("manifest") or {}).get("run") or "none",
           "band_set": (summary.get("photometry") or {}).get("band_set") or "unknown"}
    for k, v in (p.get("versions") or {}).items():
        out[f"v_{k}"] = v
    return {k: str(v) for k, v in out.items()}


def read_entry(entry):
    """entry = (id, _post.h5 path or None, json path or None) -> read_one's dict (rows with
    data) or a dict without data; always with status, timed_out and prov."""
    gid, post, js = entry
    summ, jerr = None, None
    if js is not None:
        try:
            if isinstance(js, str):
                with open(js) as fh:
                    summ = json.load(fh)
            else:
                summ = json.loads(src_bytes(js))
        except Exception as e:
            jerr = f"{type(e).__name__}: {e}"
    status = fit_status(summ) if summ is not None else None
    if post is not None and status in (None, "ok"):
        r = read_one(post)
        if summ is None and "error" not in r:                   # no json: the copy in the h5
            summ = json.loads(r["summary"])
            status = fit_status(summ)
        prov = r.pop("provenance", None)
    else:
        r = {"path": src_name(js or post)}
        prov = None
    summ = summ or {}
    if status is None:
        status = "unknown"
        r.setdefault("error", jerr or "no readable json or _post.h5")
    elif status == "ok" and "error" in r:
        status = "post_unusable"
    elif status == "ok" and post is None:
        status = "post_unusable"
        r["error"] = "status ok but no _post.h5"
    r.update(id=gid, status=status, timed_out=bool(summ.get("timed_out", False)),
             prov=prov_brief(summ, summ.get("provenance") or prov))
    if status != "ok":
        r["no_data"] = True
    return r


def layout_of(free):
    """(quant names, chain columns) for fits with these free parameters (bestfit names)."""
    quant = [k for k in OLD_QUANT if k not in QUANT_PARAM or QUANT_PARAM[k] in free]
    extra = [n for n in free if n not in COVERED]
    chain = [("logzsol" if k == "met" else k) for k in quant] + extra + ["loglike"]
    return quant + extra, chain


def _pick(g, spec):
    if isinstance(spec, tuple):
        return g[spec[0]][spec[1]]
    return g[spec][()]


def read_one(path):
    """-> dict of everything one galaxy contributes, or {'error': ...}."""
    try:
        with h5py.File(path if isinstance(path, str) else io.BytesIO(src_bytes(path)), "r") as f:
            a = f.attrs
            pg, dg = f["percentiles"], read_draws(f)
            out = {"path": src_name(path), "id": int(a["id"]), "logZ": float(a["logZ"]),
                   "logZ_err": float(a["logZ_err"]), "ess": float(a["ess"]),
                   "spectra": str(a["spectra"])}
            free = json.loads(f["bestfit"].attrs["names"])
            qnames, chain_cols = layout_of(free)
            out["quant"] = {k: (_pick(pg, OLD_QUANT[k]) if k in OLD_QUANT else pg[k][()])
                            for k in qnames}
            out["chain_cols"] = chain_cols
            summ = json.loads(f["fit"].attrs["summary_json"])
            # fixed parameters (zred aside: a fixed-z run fixes it per galaxy) from the stored prior
            rec = summ.get("prior")
            out["fixed"] = None if rec is None else \
                {k: v for k, v in (rec.get("fixed") or {}).items() if k != "zred"}   # None: no stored prior
            out["rest"] = {k: pg[k][()] for k in REST_KEYS if k in pg}
            out["has_spectra"] = "spectra/bestfit" in f
            out["spec_best"] = f["spectra/bestfit"][()] if out["has_spectra"] else None
            if out["has_spectra"]:
                g = f["spectra"]
                # the grid: its sha1 (format 4), or the grid itself (format 3)
                out["wave_sha1"] = str(g.attrs["wavelength_sha1"]) if "wavelength_sha1" in g.attrs else None
                out["wave_rest"] = None if out["wave_sha1"] else g["wavelength_rest"][()]
                pcs = [round(float(x), 6) for x in g["percentiles"].attrs.get("percents", a["percents"])]
                miss = [x for x in SPEC_PERCENTS if round(float(x), 6) not in pcs]
                if miss:
                    raise ValueError(f"spectra/percentiles lack the percentiles {miss}")
                out["spec_perc"] = g["percentiles"][()][:, [pcs.index(round(float(x), 6)) for x in SPEC_PERCENTS]]
            out["agebins_max"] = float(f["sfh_grid"].attrs["agebins_max"])
            out["sfh"] = pg["sfh"][()].T                       # (7, 100), the dynesty sfh file's layout
            out["mformed_cum"] = pg["mformed_cum"][()].T
            out["mformed_cum_frac"] = pg["mformed_cum_frac"][()].T
            cols = [dg[OLD_QUANT[c][0]][:, OLD_QUANT[c][1]] if isinstance(OLD_QUANT.get(c), tuple)
                    else dg[c] for c in chain_cols]
            out["chains"] = np.stack(cols, axis=1).astype(np.float32)
            b = f["bestfit"]
            out.update(zred_ml=float(b.attrs["zred"]), chi2=float(b.attrs["chi2"]),
                       nbands=int(b.attrs["nbands"]), modmag_map=b["model_flux"][()],
                       modmag_perc=f["model_flux_percentiles"][()],
                       obsmag=f["obs/flux"][()], obsmag_unc=f["obs/err"][()],
                       bands=[x.decode() if isinstance(x, bytes) else str(x)
                              for x in f["obs/bands"][()]],
                       percents=a["percents"][()],
                       summary=f["fit"].attrs["summary_json"])
            if "provenance" in f["fit"].attrs:
                out["provenance"] = json.loads(f["fit"].attrs["provenance"])
        if out["id"] != file_id(path):
            raise ValueError(f"file name id {file_id(path)} != stored id {out['id']}")
        return out
    except Exception as e:                                     # recorded, never silent
        return {"path": src_name(path), "error": f"{type(e).__name__}: {e}"}


def percentile_columns(percents, want=(15.9, 50.0, 84.1)):
    """Where the 15.9th, 50th and 84.1th percentiles are in a file's percentile axis (the FITS
    catalogue's _16/_50/_84 columns); SystemExit if one is missing."""
    pc = [round(float(p), 6) for p in percents]
    missing = [w for w in want if w not in pc]
    if missing:
        raise SystemExit(f"the fits' percentiles {pc} lack {missing}: the catalogue's _16/_50/_84 "
                         "columns cannot be filled")
    return tuple(pc.index(w) for w in want)


def layout_key(r):
    """What every collected fit must share: bands, draw count, columns and percentiles (and the
    fixed values, checked separately: fits made before prior files do not record them)."""
    return (tuple(r["bands"]), r["chains"].shape, tuple(r["chain_cols"]),
            tuple(np.round(np.asarray(r["percents"], float), 6)))




# ---------------------------------------------------------------------------- finding the fits
def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--indir", required=True, help="searched recursively for --pattern")
    p.add_argument("--pattern", default="*_post.h5")
    p.add_argument("--json-pattern", default=None,
                   help="the fits' summary jsons (default: --pattern with _post.h5 -> .json); "
                        "a fit with a json but no _post.h5 gets a masked row with its status")
    p.add_argument("--catalog", required=True, help="the photometric catalogue the fits used")
    p.add_argument("--out", required=True)
    p.add_argument("--prior", default="nss", help="tag in the collected file names")
    p.add_argument("--sps-version", default="spsv2.0")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--part-size", type=int, default=PART_SIZE,
                   help="galaxies per part of the chains_ and spec_ files")
    return p.parse_args()


def json_pattern(pattern, json_pattern):
    """The summary jsons' file pattern: --json-pattern, else --pattern with _post.h5 -> .json."""
    return json_pattern or (pattern[:-len("_post.h5")] + ".json"
                            if pattern.endswith("_post.h5") else None)


def discover_fits(indir, pattern, jpat):
    """{stem: [_post.h5 source or None, json source or None]} for every fit under indir, as
    files or in shards (a fit in both counts from its shard), and the numbers of _post.h5 and
    json files found."""
    posts = glob.glob(os.path.join(indir, "**", pattern), recursive=True)
    jsons = glob.glob(os.path.join(indir, "**", jpat), recursive=True) if jpat else []
    # one fit = one stem (<id>_<tag>) with its _post.h5 and/or its json
    fits_by_stem = {}
    for f in posts:
        fits_by_stem.setdefault(f[:-len("_post.h5")] if f.endswith("_post.h5") else f, [None, None])[0] = f
    for f in jsons:
        if re.match(r"\d+_", os.path.basename(f)):
            fits_by_stem.setdefault(f[:-len(".json")], [None, None])[1] = f
    n_files = len(fits_by_stem)
    n_sh = 0
    for key, (post, js) in shard_sources(indir).items():
        b = os.path.basename(key)
        post = post if post and fnmatch.fnmatch(b + "_post.h5", pattern) else None
        js = js if js and jpat and fnmatch.fnmatch(b + ".json", jpat) else None
        if post or js:
            fits_by_stem[key] = [post, js]
            n_sh += 1
    if not fits_by_stem:
        raise SystemExit(f"no {pattern} or {jpat} under {indir} (as files or in shards)")
    print(f"{n_sh} fits in shards, {n_files} as files (a fit in both counted from its shard)", flush=True)
    return fits_by_stem, len(posts), len(jsons)


def newest_fit_per_id(fits_by_stem):
    """One fit per id, the most recently written (a rerun replaces an older fit): the entries
    (id, _post.h5 source, json source) sorted by id, their ids, and the skipped duplicates."""
    def newest(pj):
        return max(src_mtime(x) for x in pj if x is not None)

    entries = sorted(((file_id(next(x for x in pj if x)), pj[0], pj[1])
                      for pj in fits_by_stem.values()),
                     key=lambda e: (e[0], -newest(e[1:]), str(e[1:])))
    ids_all = np.array([e[0] for e in entries])
    first = np.r_[True, ids_all[1:] != ids_all[:-1]]
    dups = [src_name(e[1] or e[2]) for e, keep in zip(entries, first) if not keep]
    entries = [e for e, keep in zip(entries, first) if keep]
    return entries, ids_all[first], dups


def write_list(path, lines):
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------- the common layout
def spectra_reference(sample, entries):
    """A fit with spectra (generate_spectra.py), for the spectra datasets' shapes: from the
    sample, else the first later file that has them (found cheaply from the file); None if none."""
    spec_ref = next((r for r in sample if r["has_spectra"]), None)
    if spec_ref is None:
        for f in [e[1] for e in entries if e[1]][50:]:
            try:
                with h5py.File(f if isinstance(f, str) else io.BytesIO(src_bytes(f)), "r") as h:
                    if "spectra/bestfit" in h:
                        spec_ref = read_one(f)
                        break
            except (OSError, SH.ShardError, SH.ShardIOError):
                continue
    return spec_ref


@functools.lru_cache(maxsize=4)
def _grid(sha1):
    return spectrum_wavelength(sha1)


def grid_of(r):
    """The wavelength grid (A) of a fit's spectra: observed-frame bins from the data folder by
    its sha1 (format 4), or the rest-frame grid stored in the file (format 3)."""
    return _grid(r["wave_sha1"]) if r.get("wave_sha1") else np.asarray(r["wave_rest"], float)


def choose_reference(entries):
    """The layout every collected fit must share (bands, draw count, columns, percentiles): the
    most common among the first 50 readable ok fits, so one odd file at the start cannot reject
    the rest. Returns its fit (row), layout_key, shapes, quant and chain columns, the fixed
    parameters, the spectra reference and the rest-frame datasets present."""
    sample = [r for r in (read_entry(e) for e in [e for e in entries if e[1]][:50])
              if "error" not in r and not r.get("no_data")]
    if not sample:
        raise SystemExit("none of the first 50 _post.h5 files is a readable status-ok fit")
    keys = [layout_key(r) for r in sample]
    best = max(set(keys), key=keys.count)
    row = sample[keys.index(best)]
    K, ncol = row["chains"].shape
    nb, npc = row["modmag_perc"].shape
    spec = spectra_reference(sample, entries)
    return SimpleNamespace(
        row=row, key=layout_key(row), K=K, ncol=ncol, nb=nb, npc=npc,
        quant=list(row["quant"]),                  # quant datasets of this run, by name
        chain_cols=list(row["chain_cols"]),
        fixed=next((r["fixed"] for r in sample if r["fixed"] is not None), None),
        spec=spec, wave=None if spec is None else grid_of(spec),
        has_rest=[k for k in REST_KEYS if spec is not None and k in spec["rest"]])


# ---------------------------------------------------------------------------- the HDF5 files
class Parted:
    """One dataset of the parted files (chains_, spec_): part k holds rows bounds[k] of the run's
    row order. Written and read by row slices of the whole run, like one dataset."""

    def __init__(self, bounds, dsets):
        self.bounds, self.dsets = bounds, dsets
        self.shape = (bounds[-1][1],) + dsets[0].shape[1:]

    def __setitem__(self, sl, data):
        a, b = sl.start, sl.stop
        for (lo, hi), ds in zip(self.bounds, self.dsets):
            s, e = max(lo, a), min(hi, b)
            if s < e:
                ds[s - lo:e - lo] = data[s - a:e - a]

    def __getitem__(self, sl):
        if sl != slice(None):
            raise IndexError("a parted dataset reads whole")
        return np.concatenate([ds[:] for ds in self.dsets])


class CollectedFiles:
    """The collected HDF5 files: quant_ and sfh_<prior>.h5, and chains_ and spec_<prior>_part<NNN>.h5
    (part k: rows k x part_size to (k + 1) x part_size of the run's row order), their datasets
    created full size and NaN-filled, written a block of rows at a time."""

    def __init__(self, out, prior, indir, ids, ref, part_size=PART_SIZE):
        n = len(ids)
        self.n, self.K, self.ncol = n, ref.K, ref.ncol
        self.bounds = [(lo, min(n, lo + part_size)) for lo in range(0, max(n, 1), part_size)]
        self.part = np.repeat(np.arange(len(self.bounds), dtype=np.int16), [hi - lo for lo, hi in self.bounds])
        for old in glob.glob(os.path.join(out, f"chains_{prior}_part*.h5")) + \
                glob.glob(os.path.join(out, f"spec_{prior}_part*.h5")):
            os.remove(old)                         # parts of an earlier build (rebuilt in full)
        self.fq = h5py.File(os.path.join(out, f"quant_{prior}.h5"), "w")
        self.fs = h5py.File(os.path.join(out, f"sfh_{prior}.h5"), "w")
        self.fc = [h5py.File(os.path.join(out, f"chains_{prior}_part{k:03d}.h5"), "w")
                   for k in range(len(self.bounds))]
        self.fp = [h5py.File(os.path.join(out, f"spec_{prior}_part{k:03d}.h5"), "w")
                   for k in range(len(self.bounds))]
        self.files = [self.fq, self.fs] + self.fc + self.fp
        kw = dict(compression="gzip", shuffle=True)
        self._create_common(ids, ref, indir)
        self._create_quant(ref, kw)
        self._create_sfh(ref, kw)
        self._create_chains(ref, kw)
        self._create_spec(ref, kw)

    def _rows_of(self, h):
        """(lo, hi): the run's rows that file h holds."""
        for parts in (self.fc, self.fp):
            if h in parts:
                return self.bounds[parts.index(h)]
        return 0, self.n

    def _create_common(self, ids, ref, indir):
        for h in self.files:
            lo, hi = self._rows_of(h)
            h.create_dataset("objid", data=ids[lo:hi].astype(np.int64))
            h.create_dataset("ok", shape=(hi - lo,), dtype=np.int8)
            h.attrs["percents"] = ref.row["percents"]
            h.attrs["source_dir"] = os.path.abspath(indir)
            h.attrs["created"] = str(date.today())
            h.attrs["fixed_parameters"] = json.dumps(ref.fixed)   # from the fits' stored prior (null: none stored)
            if h is not self.fq and h is not self.fs:
                h.attrs.update(part=self._part_of(h), n_parts=len(self.bounds), first_row=lo)
        self.fq.create_dataset("part", data=self.part)
        self.fq["part"].attrs["meaning"] = "the part (chains_/spec_<prior>_part<NNN>.h5) holding the galaxy"

    def _part_of(self, h):
        return (self.fc.index(h) if h in self.fc else self.fp.index(h))

    def _parted(self, parts, name, shape, dtype, chunks=None, kw=None, fill=np.nan):
        ds = [h.create_dataset(name, shape=(hi - lo,) + shape, dtype=dtype, fillvalue=fill,
                               chunks=None if chunks is None else (min(max(hi - lo, 1), chunks[0]),) + chunks[1:],
                               **(kw or {}))
              for h, (lo, hi) in zip(parts, self.bounds)]
        return Parted(self.bounds, ds)

    def _create_quant(self, ref, kw):
        n, npc, fq = self.n, ref.npc, self.fq
        self.dq = {k: fq.create_dataset(k, shape=(n, npc), dtype=np.float32, fillvalue=np.nan,
                                        chunks=(min(n, 4096), npc), **kw)
                   for k in ref.quant}
        for k in ref.has_rest:
            self.dq[k] = fq.create_dataset(k, shape=(n,) + ref.spec["rest"][k].shape, dtype=np.float32,
                                           fillvalue=np.nan, **kw)
        self.sc = {k: fq.create_dataset(k, shape=(n,), dtype=np.float32, fillvalue=np.nan, **kw)
                   for k in ("zred_ml", "logZ", "logZ_err", "ess")}
        self.ds_status = fq.create_dataset("fit_status", shape=(n,), dtype=np.int8)
        self.ds_status.attrs["fit_status_codes"] = json.dumps({i: k for i, k in enumerate(FIT_STATUS)})
        self.ds_timed = fq.create_dataset("timed_out", shape=(n,), dtype=np.int8)

    def _create_sfh(self, ref, kw):
        n, fs, r = self.n, self.fs, ref.row
        fs.create_dataset("percentiles", data=r["percents"] / 100.0)
        self.ds_age = fs.create_dataset("agebins_max", shape=(n,), dtype=np.float32, fillvalue=np.nan)
        self.ds_sfh = fs.create_dataset("sfh", shape=(n,) + r["sfh"].shape, dtype=np.float32,
                                        fillvalue=np.nan, chunks=(min(n, 64),) + r["sfh"].shape, **kw)
        self.sfh_more = {k: fs.create_dataset(k, shape=(n,) + r[k].shape, dtype=np.float32,
                                              fillvalue=np.nan, chunks=(min(n, 64),) + r[k].shape, **kw)
                         for k in ("mformed_cum", "mformed_cum_frac")}

    def _create_chains(self, ref, kw):
        K, ncol = self.K, self.ncol
        for h in self.fc:
            h.create_dataset("theta_labels", data=np.array(ref.chain_cols, dtype="S"))
        self.ds_ch = self._parted(self.fc, "chains", (K, ncol), np.float32, (16, K, ncol), kw)

    def _create_spec(self, ref, kw):
        nb, npc, fp = ref.nb, ref.npc, self.fp
        for h in fp:
            h.create_dataset("bands", data=np.array(ref.row["bands"], dtype="S"))
        sp = {"chi2": self._parted(fp, "chi2", (), np.float32),
              "nbands": self._parted(fp, "nbands", (), np.int32, fill=0),
              "zred": self._parted(fp, "zred", (), np.float32)}
        for k in ("obsmag", "obsmag_unc", "modmag_map"):
            sp[k] = self._parted(fp, k, (nb,), np.float32, (4096, nb), kw)
        if ref.spec is not None:          # spectra: the grid once per part, the galaxies' spectra
            npix, nsp = ref.wave.size, len(SPEC_PERCENTS)
            obs = bool(ref.spec.get("wave_sha1"))  # format 4: observed-frame bins; 3: rest-frame pixels
            where = "per observed-frame bin (wavspec)" if obs else "per rest-frame pixel (wavspec)"
            for h in fp:
                h.create_dataset("wavspec", data=ref.wave.astype(np.float32), **kw)
                h["wavspec"].attrs["units"] = "observed-frame A" if obs else "rest-frame A"
            sp["modspec_map"] = self._parted(fp, "modspec_map", (npix,), np.float32, (64, npix), kw)
            sp["modspec_perc"] = self._parted(fp, "modspec_perc", (npix, nsp), np.float32, (8, npix, nsp), kw)
            for h in fp:
                h["modspec_map"].attrs["units"] = (f"observed f_nu, maggies (magnified), {where}: the "
                                                   "best fit, at its own z (spec_ zred)")
                h["modspec_perc"].attrs["units"] = (f"observed f_nu, maggies (magnified), {where}, each "
                                                    "draw at its own z; the percentiles in attrs percents; "
                                                    "rounded to <= 0.1%")
                h["modspec_perc"].attrs["percents"] = SPEC_PERCENTS
        sp["modmag_perc"] = self._parted(fp, "modmag_perc", (nb, npc), np.float32, (1024, nb, npc), kw)
        self.sp = sp

    def write_block(self, rows):
        """Write consecutive rows [(index, read_entry dict)]; rows without data stay NaN."""
        K, ncol = self.K, self.ncol
        dq, sc, sfh_more, sp = self.dq, self.sc, self.sfh_more, self.sp
        a, b = rows[0][0], rows[-1][0] + 1
        sl = slice(a, b)
        blk = {k: np.full((b - a,) + ds.shape[1:], np.nan, np.float32) for k, ds in dq.items()}
        sca = {k: np.full(b - a, np.nan, np.float32) for k in sc}
        age = np.full(b - a, np.nan, np.float32)
        sfh = np.full((b - a,) + self.ds_sfh.shape[1:], np.nan, np.float32)
        more = {k: np.full((b - a,) + ds.shape[1:], np.nan, np.float32) for k, ds in sfh_more.items()}
        ch = np.full((b - a, K, ncol), np.nan, np.float32)
        spb = {k: np.full((b - a,) + ds.shape[1:], np.nan if k != "nbands" else 0,
                          np.float32 if k != "nbands" else np.int32) for k, ds in sp.items()}
        for i, r in rows:
            j = i - a
            if "error" in r or r.get("no_data"):
                continue
            for k in dq:
                if k in r["quant"]:
                    blk[k][j] = r["quant"][k]
                elif k in r["rest"]:                           # NaN until generate_spectra.py has run
                    blk[k][j] = r["rest"][k]
            for k in sc:
                sca[k][j] = r[k]
            age[j] = r["agebins_max"]
            sfh[j] = r["sfh"]
            for k in more:
                more[k][j] = r[k]
            ch[j] = r["chains"]
            spb["chi2"][j], spb["nbands"][j], spb["zred"][j] = r["chi2"], r["nbands"], r["zred_ml"]
            for k in ("obsmag", "obsmag_unc", "modmag_map", "modmag_perc"):
                spb[k][j] = r[k]
            if "modspec_map" in spb and r["has_spectra"]:
                spb["modspec_map"][j] = r["spec_best"]
                spb["modspec_perc"][j] = r["spec_perc"]
        for k, ds in dq.items():
            ds[sl] = blk[k]
        for k, ds in sc.items():
            ds[sl] = sca[k]
        self.ds_age[sl], self.ds_sfh[sl], self.ds_ch[sl] = age, sfh, ch
        for k, ds in sfh_more.items():
            ds[sl] = more[k]
        for k, ds in sp.items():
            ds[sl] = spb[k]

    def write_status(self, tally, prov_counts):
        """Every fit's status and timed_out, the ok flags and the run's provenance counts."""
        self.ds_status[:] = tally.status
        self.ds_timed[:] = tally.timed
        for h in self.files:
            lo, hi = self._rows_of(h)
            h["ok"][:] = tally.ok[lo:hi]
            h.attrs["provenance"] = json.dumps(prov_counts)

    def close(self):
        for h in self.files:
            h.close()


# ---------------------------------------------------------------------------- reading every fit
def check_layout(r, ref, fixed):
    """r, or a post_unusable row if its bands, draw count, columns, percentiles or fixed values
    differ from the common layout."""
    if layout_key(r) != ref.key or (r["fixed"] is not None and r["fixed"] != fixed):
        r = dict(path=r["path"], status="post_unusable", timed_out=r["timed_out"],
                 prov=r["prov"], error="bands, draw count, free parameters or fixed values "
                 f"differ from the common layout ({len(r['bands'])} bands, {r['chains'].shape}, "
                 f"fixed {r['fixed']} vs {ref.nb}, {(ref.K, ref.ncol)}, fixed {fixed})")
    elif r["has_spectra"] and ref.wave is not None:
        w = grid_of(r)
        if w.shape != ref.wave.shape or not np.allclose(w, ref.wave, rtol=1e-6, atol=0):
            r = dict(path=r["path"], status="post_unusable", timed_out=r["timed_out"], prov=r["prov"],
                     error=f"spectra on another wavelength grid ({w.size} pixels) than the run's "
                     f"({ref.wave.size})")
    return r


def read_and_write(files, entries, ref, workers, t0):
    """Read every fit (in `workers` processes) and write it, a block of rows at a time. Returns
    the tally: per-row ok, status code and timed_out; provenance; failed files; fits without
    spectra; and the fixed parameters (from the first fit that stores them)."""
    n = len(entries)
    fixed = ref.fixed
    ok = np.zeros(n, np.int8)
    status = np.zeros(n, np.int8)
    timed = np.zeros(n, np.int8)
    provs = []
    failed, no_spec = [], []
    buf = []
    done = 0
    pool = Pool(workers) if workers > 1 else None
    it = pool.imap(read_entry, entries, chunksize=32) if pool else map(read_entry, entries)
    for i, r in enumerate(it):
        if "error" not in r and not r.get("no_data"):
            if fixed is None and r["fixed"] is not None:
                fixed = r["fixed"]                    # (only reached when no sampled fit had one)
            r = check_layout(r, ref, fixed)
        status[i] = FIT_STATUS.index(r["status"])
        timed[i] = int(r["timed_out"])
        provs.append(r["prov"])
        if "error" in r:
            failed.append(f"{r['path']}\t{r['error']}")
        elif not r.get("no_data"):
            ok[i] = 1
            if not r["has_spectra"]:
                no_spec.append(r["path"])
        buf.append((i, r))
        if len(buf) == BLOCK:
            files.write_block(buf)
            buf = []
            done += BLOCK
            if done % (BLOCK * 40) == 0:
                print(f"  {done}/{n} ({done / (time.time() - t0):.0f} files/s)", flush=True)
    if buf:
        files.write_block(buf)
    if pool:
        pool.close()
        pool.join()
    return SimpleNamespace(ok=ok, status=status, timed=timed, provs=provs, failed=failed,
                           no_spec=no_spec, fixed=fixed)


def provenance_counts(provs):
    """Provenance over the run: the distinct values of each PROV_KEYS entry with counts, most
    common first; a WARNING if the fits disagree on the code, emulator, prior file, manifest or
    band set."""
    prov_counts = OrderedDict()
    for k in PROV_KEYS:
        c = {}
        for pb in provs:
            v = pb.get(k, "unknown")
            c[v] = c.get(v, 0) + 1
        prov_counts[k] = dict(sorted(c.items(), key=lambda kv: -kv[1]))
    for k in ("nss_commit", "emulator_md5", "prior_sha256", "manifest_sha256", "band_set"):
        if len(prov_counts[k]) > 1:
            print(f"WARNING: the fits disagree on {k}: {prov_counts[k]}", flush=True)
    return prov_counts


# ---------------------------------------------------------------------------- the FITS catalogue
def read_catalogue(path):
    """The photometric catalogue's id, ra and dec (as a Table) and its z_spec (NaN if none)."""
    from astropy.io import fits
    from astropy.table import Table
    with fits.open(path, memmap=True) as hd:
        cd = hd[1].data
        cat = Table({"id": np.asarray(cd["id"]).astype(np.int64),
                     "ra": np.asarray(cd["ra"], float), "dec": np.asarray(cd["dec"], float)})
        zspec_cat = np.asarray(cd["z_spec"], float) if "z_spec" in cd.names else np.full(len(cat), np.nan)
    return cat, zspec_cat


def fits_column_names(quant):
    """(quant name, FITS column name, unit) of every free parameter's _16/_50/_84 columns: the
    dynesty names where they exist (dropped if the run fixes the parameter), then each other
    free parameter under its quant name."""
    from astropy import units as u
    names = [("zred", "z", None), ("total_mass", "mtot", "log Msol"),
             ("stellar_mass", "mstar", "log Msol"), ("met", "met", "log Zsol"),
             ("mwa", "mwa", u.Gyr), ("dust2", "dust2", None), ("dust_index", "dust_index", None),
             ("dust1_fraction", "dust1_fraction", None), ("log_fagn", "logfagn", None),
             ("sfr10", "sfr10", u.solMass / u.yr), ("sfr30", "sfr30", u.solMass / u.yr),
             ("sfr100", "sfr100", u.solMass / u.yr), ("ssfr10", "ssfr10", 1 / u.yr),
             ("ssfr30", "ssfr30", 1 / u.yr), ("ssfr100", "ssfr100", 1 / u.yr)]
    names = [nm for nm in names if nm[0] in quant]
    names += [(k, k, None) for k in quant if k not in OLD_QUANT]
    names += [(LOG_OF[p_], LOG_OF[p_], None) for p_ in ("agn_tau", "duste_gamma")
              if LOG_OF[p_] in quant and LOG_OF[p_] not in [nm[0] for nm in names]]
    names += [(k, k, None) for k in ("gas_logz", "duste_qpah", "duste_umin")
              if k in quant and k not in [nm[0] for nm in names]]
    return names


def add_fit_columns(cat, col, files, ref, zred_spec):
    """The fitted columns: z_spec, z_ml, the free parameters' and rest-frame colours'
    percentiles, chi2, nbands, logZ, logZ_err and ess."""
    from astropy import units as u
    fq, sp = files.fq, files.sp
    quant = {k: fq[k][:] for k in ref.quant}
    rest = {k: fq[k][:] for k in ref.has_rest}
    col("z_spec", zred_spec)                                   # as save_final_catalog: -99 = none
    col("z_ml", fq["zred_ml"][:])
    i16, i50, i84 = percentile_columns(ref.row["percents"])
    for key, short, unit in fits_column_names(quant):
        for suf, ii in (("16", i16), ("50", i50), ("84", i84)):
            col(f"{short}_{suf}", quant[key][:, ii], unit)
    if "rest_UVJugi" in rest:
        for t, nm in enumerate(["rest_U", "rest_V", "rest_J", "rest_u", "rest_g", "rest_i"]):
            for suf, ii in (("16", i16), ("50", i50), ("84", i84)):
                col(f"{nm}_{suf}", rest["rest_UVJugi"][:, t, ii], u.ABmag)
    if "rest_UVJugi_colors" in rest:
        for t, nm in enumerate(["UV", "VJ", "gi", "ug"]):
            for suf, ii in (("16", i16), ("50", i50), ("84", i84)):
                col(f"{nm}_{suf}", rest["rest_UVJugi_colors"][:, t, ii], u.ABmag)
    col("chi2", sp["chi2"][:].astype(float))
    col("nbands", sp["nbands"][:].astype(float))
    col("logZ", fq["logZ"][:].astype(float))
    col("logZ_err", fq["logZ_err"][:].astype(float))
    col("ess", fq["ess"][:].astype(float))


def add_status_columns(cat, rows, tally):
    """fit_status and timed_out for every fit found, also the masked ones; "" = no fit found."""
    from astropy.table import MaskedColumn
    have = rows >= 0
    st = np.full(len(cat), "", dtype="U13")
    st[rows[have]] = np.array(FIT_STATUS)[tally.status[have]]
    cat.add_column(st, name="fit_status")
    to = np.zeros(len(cat), np.int16)
    to[rows[have]] = tally.timed[have]
    m = np.ones(len(cat), bool)
    m[rows[have]] = False
    cat.add_column(MaskedColumn(data=to, name="timed_out", mask=m))


def fits_header(tally, prov_counts, n_status):
    """The catalogue's header: provenance (one value, or MIXED and a COMMENT card per value),
    the number with spectra, the fixed parameters and the status counts."""
    meta = OrderedDict()
    meta["AUTHOR"] = "Suess research group"
    meta["CREATED"] = str(date.today())
    meta["SPSCODE"] = "NSS + E-FSPS w256 emulator"
    comments = []
    for k, key in PROV_KEYS.items():
        vals = list(prov_counts[k])
        meta[key] = vals[0][:68] if len(vals) == 1 else f"MIXED ({len(vals)} values)"
        if len(vals) > 1:
            comments += [f"{k}: {v} ({c} fits)"[:72] for v, c in prov_counts[k].items()]
    meta["N_SPEC"] = int(tally.ok.sum()) - len(tally.no_spec)   # galaxies with spectra / rest colours
    if tally.fixed is not None:
        meta["NFIXED"] = len(tally.fixed)
        comments += [f"fixed parameter {k} = {v:g}" for k, v in sorted(tally.fixed.items())]
    comments.append("fit_status counts: " + ", ".join(f"{k} {v}" for k, v in n_status.items()))
    meta["comments"] = comments                          # FITS COMMENT cards
    return meta


def write_fits_catalogue(args, files, ids, ref, tally, prov_counts, n_status):
    """Every catalogue row with the fitted columns (masked where there is no usable fit) and
    the status columns; also stores zred_spec in quant_<prior>.h5. Returns the FITS path, the
    fitted ids not in the catalogue, the rows filled and the catalogue length."""
    import warnings
    from astropy.table import MaskedColumn
    from astropy import units as u
    # 'log Msol' / 'log Zsol' are not FITS units; astropy warns once per column (the dynesty
    # pipeline's save_final_catalog.py silenced all warnings for the same reason)
    warnings.filterwarnings("ignore", category=u.UnitsWarning)
    cat, zspec_cat = read_catalogue(args.catalog)
    row_of = {int(v): i for i, v in enumerate(cat["id"])}
    rows = np.array([row_of.get(int(v), -1) for v in ids])
    missing = ids[rows < 0]
    if missing.size:
        print(f"WARNING: {missing.size} fitted ids are not in {args.catalog}: {missing[:10]}")
    good = (rows >= 0) & (tally.ok == 1)
    src, dst = np.flatnonzero(good), rows[good]
    zsp = np.where(np.isfinite(zspec_cat) & (zspec_cat > 0), zspec_cat, -99.0)
    zred_spec = np.where(rows >= 0, zsp[np.maximum(rows, 0)], -99.0)   # per galaxy, -99 = none
    files.fq.create_dataset("zred_spec", data=zred_spec.astype(np.float32))

    def col(name, data, unit=None):
        arr = np.full(len(cat), np.nan)
        arr[dst] = data[src]
        m = np.ones(len(cat), bool)
        m[dst] = False
        cat.add_column(MaskedColumn(data=arr, name=name, mask=m, unit=unit))

    add_fit_columns(cat, col, files, ref, zred_spec)
    add_status_columns(cat, rows, tally)
    have = rows >= 0                                           # the part of every fit found
    pt = np.full(len(cat), -1, np.int16)
    pt[rows[have]] = files.part[have]
    cat.add_column(pt, name="part")                            # -1: no fit found
    cat.meta = fits_header(tally, prov_counts, n_status)
    os.makedirs(os.path.join(args.out, "sps_catalog"), exist_ok=True)
    base = os.path.basename(args.catalog)
    base = base[:-5] if base.endswith(".fits") else base
    fcat = os.path.join(args.out, "sps_catalog", f"{base}_SPScatalog_{args.sps_version}.fits")
    cat.write(fcat, format="fits", overwrite=True)
    return fcat, missing, int(good.sum()), len(cat)


def main():
    args = parse_args()
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    jpat = json_pattern(args.pattern, args.json_pattern)
    fits_by_stem, n_posts, n_jsons = discover_fits(args.indir, args.pattern, jpat)
    entries, ids, dups = newest_fit_per_id(fits_by_stem)
    n = len(entries)
    print(f"{n} galaxies ({len(dups)} duplicate fits skipped; {n_posts} _post.h5, "
          f"{n_jsons} json files) under {args.indir}", flush=True)
    if dups:
        write_list(os.path.join(args.out, "duplicate_ids.txt"), dups)

    ref = choose_reference(entries)
    files = CollectedFiles(args.out, args.prior, args.indir, ids, ref, args.part_size)
    tally = read_and_write(files, entries, ref, args.workers, t0)
    prov_counts = provenance_counts(tally.provs)
    files.write_status(tally, prov_counts)
    n_status = {k: int((tally.status == i).sum()) for i, k in enumerate(FIT_STATUS)
                if (tally.status == i).any()}
    fcat, missing, n_good, n_cat = write_fits_catalogue(args, files, ids, ref, tally, prov_counts,
                                                        n_status)
    files.close()

    if tally.failed:
        write_list(os.path.join(args.out, "failed_files.txt"), tally.failed)
    if tally.no_spec:                  # catch up with: generate_spectra.py --list missing_spectra.txt
        write_list(os.path.join(args.out, "missing_spectra.txt"), tally.no_spec)
    print(f"fit status: {n_status}", flush=True)
    print(f"done in {time.time() - t0:.1f} s: {int(tally.ok.sum())}/{n} galaxies; {len(tally.failed)} "
          f"failed files; {len(dups)} duplicates; {len(tally.no_spec)} without spectra "
          f"(missing_spectra.txt); {missing.size} ids not in the catalogue; "
          f"{n_good} rows filled of {n_cat} -> {fcat}", flush=True)


if __name__ == "__main__":
    main()
