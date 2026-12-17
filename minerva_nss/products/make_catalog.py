"""Gather one field's per-galaxy postprocessing files (<id>_<tag>_post.h5, postprocess.py) into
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
  failed_files.txt   every fit without a usable row, with the reason (only if there are any)
  refit_list.txt     the same fits as task-list lines CATALOG ID PRIOR SEED: a damaged, unreadable
                     or older-format _post.h5, one without its stored posterior, one whose json
                     and _post.h5 disagree, one made from another catalogue (only if any)
  duplicate_ids.txt  fits left out because a newer fit of the same id was chosen (only if any)
  other_fits.txt     fits under --indir left out: made under another config, in no task-list
                     line, or recording no catalogue (only if any)
Unusable files keep their row with ok = 0 and NaN data; they are masked in the FITS catalogue.
A fit whose spectra are on another wavelength grid than the run's is post_unusable.

Which fits: one field per build. Under a run config (--config-used, default
--indir/config_used.json, production_run/run_config.py) the field is --field or the config's
catalogue --catalog names (either may be left out if the config has one catalogue); the
catalogue file on disk must be the config's (sha256, size, rows, band columns) and so must the
task list. A fit is the field's if a task-list line names that catalogue with the fit's id, prior and seed, and it was
made under this config (its shard index entry or json; other_fits.txt lists the rest). Without
a config (runs made before run configs) --catalog is required and a fit is the field's if its
json records that catalogue (by file name). Either way the catalogue each fit's json records is
checked against the field's; ids are never used to guess a field.

Validation: every _post.h5 gets the status tool's full check (pipeline_status.py: format, groups,
the stored posterior's shapes, zero-filled or cut-short data, json and file in agreement): a
shard member after its crc32, in this process; a loose per-fit file, which has no crc32, in a
child process that is killed if HDF5 hangs on it. A file that fails gets a masked row, a line in
failed_files.txt and one in refit_list.txt. An older-format file (format 3) is refused the same
way unless --accept-old-format, which reads it as before.

Resuming: the rows (the fits found, in id order) and their parts are fixed before any file is
read. Each part's chains_ and spec_ files and its rows of quant_ and sfh_ (in the hidden staging
folder OUT/.build/) are written under temporary names and renamed when complete; then a record
of what went into the part (OUT/.build/partNNN.json: the build settings, the common layout and
every fit's place in its shard or file) is written. A build killed part-way and started again
skips every part whose record still matches and gives the same files as an uninterrupted
build; a rerun after new fits redoes only the parts whose fits changed (adding a fit moves the
rows after it, so the parts from it on). quant_, sfh_, the FITS catalogue and the lists are
written at the end, also under temporary names. --rebuild starts over. One builder per --out at
a time (a lock in OUT/.build/).

Fit status (run_fits.STATUSES): every fit is found from its <id>_<tag>.json as well as its
_post.h5, so a fit with no _post.h5 (timed out, capped, non-finite, bad input, or
postprocessing failed) still gets its row, masked, with its status; never a silently
missing or silently good row. The status comes from the json ("status"), else from the
_post.h5's copy of the summary; a summary without a status field counts as "ok" if it has
logZ and timed_out is false. "post_unusable": the fit says ok but its _post.h5 is
missing, unusable or not in the common layout, or it was made from another catalogue
(failed_files.txt says which).
Where the fits are: --indir is searched for the per-galaxy files (<PRIOR>/<id>_<tag>_post.h5
and .json, the layout of runs not packed into shards) AND for shards (any
shards/<first>-<last>.tar with its .idx.json below --indir: the Blanca task-list jobs' one file
per array element, shards.py); shard members are read in place, crc32-checked, nothing is
unpacked. The same fit in a shard and as files counts once, from the shard; the same fit in two
shards, from the one packed last.
Provenance (provenance.py): the distinct nss commits, dirty flags, efsps-photfit commits,
emulator md5s, prior files, run configs (sha256 and run name), band sets and library versions
of all fits, with counts, go into the HDF5 attrs ("provenance", JSON) and the FITS header; a run
whose fits disagree on the nss commit, emulator md5, prior file, config or band set is reported
with a WARNING.

    python -m minerva_nss.products.make_catalog --indir RES --field UDS --out OUT [--workers 20]
    python -m minerva_nss.products.make_catalog --indir RES --catalog PHOT.fits --out OUT
"""
import argparse
import calendar
import fnmatch
import functools
import glob
import hashlib
import io
import json
import os
import re
import sys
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
                         ("prior_file", "PRIORFIL"), ("config_sha256", "CONFIG"),
                         ("run", "RUN"), ("band_set", "BANDSET"), ("v_python", "V_PYTHON"),
                         ("v_jax", "V_JAX"), ("v_jaxlib", "V_JAXLIB"), ("v_blackjax", "V_BLACKJ"),
                         ("v_numpy", "V_NUMPY"), ("v_scipy", "V_SCIPY"), ("v_h5py", "V_H5PY"),
                         ("v_astropy", "V_ASTROP")])
#: the staging records' layout: a build with another value redoes every part
BUILD_FORMAT = 1
STAGE = ".build"                   # the staging folder inside --out
#: the lists a build writes (each only if it has lines; an earlier build's copy is removed)
LISTS = ("failed_files.txt", "refit_list.txt", "missing_spectra.txt", "duplicate_ids.txt",
         "other_fits.txt")
GZIP = dict(compression="gzip", shuffle=True)     # the release files
STAGE_KW = dict(compression="lzf", shuffle=True)  # the staging rows of quant_ and sfh_ (fast)

from minerva_nss.production_run import pipeline_status as PS   # noqa: E402
from minerva_nss.production_run import run_config as RC   # noqa: E402
from minerva_nss.production_run import shards as SH   # noqa: E402
from minerva_nss.products.posterior_store import read_draws   # noqa: E402
from minerva_nss.utils import SPEC_PERCENTS, parse_stem, spectrum_wavelength, write_atomic   # noqa: E402


# a fit's file is a path, or a member of a shard: ("shard", tar path, [offset, size, crc32], name, mtime)
def src_name(src):
    return src if isinstance(src, str) else src[3]


def src_mtime(src):
    return os.path.getmtime(src) if isinstance(src, str) else src[4]


def src_bytes(src):
    """The bytes of a shard member (crc32 checked; raises if damaged)."""
    return SH.read_member(src[1], src[2])


def src_ident(src, indir):
    """What identifies a fit's file for the staging records: a shard member's place and crc32, or
    a file's path, size and modification time (relative to indir)."""
    if src is None:
        return None
    if isinstance(src, str):
        st = os.stat(src)
        return [os.path.relpath(src, indir), st.st_size, st.st_mtime_ns]
    return [os.path.relpath(src[1], indir)] + list(src[2])


def shard_sources(indir):
    """{stem path as the per-file layout would have it: [_post.h5 source or None, json source or
    None, index entry]} from every shard folder below indir (shards.read_fits: the newest copy of
    each fit; a damaged shard or fit is reported and left out)."""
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
            srcs = [None, None, e]
            for suf, k in (("_post.h5", 0), (".json", 1)):
                if suf in e["m"]:
                    srcs[k] = ("shard", tarp, e["m"][suf], f"{name}.tar:{e['prior']}/{stem}{suf}", mt)
            out[os.path.join(os.path.dirname(sdir), e["prior"], stem)] = srcs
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
           # the run config the fit was made under (production_run/run_config.py), and its
           # band set; fits made without a config, or before band sets, record none
           "config_sha256": (summary.get("config_used") or {}).get("sha256") or "none",
           "run": (summary.get("config_used") or {}).get("run") or "none",
           "band_set": (summary.get("photometry") or {}).get("band_set") or "unknown"}
    for k, v in (p.get("versions") or {}).items():
        out[f"v_{k}"] = v
    return {k: str(v) for k, v in out.items()}


def read_json_src(src):
    """A fit's json (dict) from a file or shard member; raises if unreadable."""
    if isinstance(src, str):
        with open(src) as fh:
            return json.load(fh)
    return json.loads(src_bytes(src))


def read_entry(entry, opts):
    """entry = (id, _post.h5 source or None, json source or None, task-list line) -> read_one's
    dict (rows with data) or a dict without data; always with status, timed_out, prov and line.
    opts: cat_name (the field's catalogue file name), accept_old."""
    gid, post, js, line = entry
    summ, jerr = None, None
    if js is not None:
        try:
            summ = read_json_src(js)
            if not isinstance(summ, dict):
                summ, jerr = None, "json is not an object"
        except Exception as e:
            jerr = f"{type(e).__name__}: {e}"
    status = fit_status(summ) if summ is not None else None
    if post is not None and status in (None, "ok"):
        r = read_one(post, summ, opts)
        if summ is None and "error" not in r:                   # no json: the copy in the h5
            summ = json.loads(r["summary"])
            status = fit_status(summ)
        prov = r.pop("provenance", None)
    else:
        r = {"path": src_name(js or post)}
        prov = None
    summ = summ or {}
    made_from = summ.get("catalog")
    if made_from and os.path.basename(made_from) != opts.cat_name:
        r = {"path": r["path"], "error": f"made from catalogue {os.path.basename(made_from)}, not "
             f"{opts.cat_name}"}
        status = "post_unusable"
    if status is None:
        status = "unknown"
        r.setdefault("error", f"json unreadable ({jerr})" if jerr else "no readable json or _post.h5")
    elif status == "ok" and "error" in r:
        status = "post_unusable"
    elif status == "ok" and post is None:
        status = "post_unusable"
        r["error"] = "status ok but no _post.h5"
    r.update(id=gid, status=status, timed_out=bool(summ.get("timed_out", False)),
             prov=prov_brief(summ, summ.get("provenance") or prov), line=line)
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


def open_h5(src):
    """A fit's _post.h5 opened read-only: the file, or a shard member's bytes (crc32-checked)."""
    return h5py.File(src if isinstance(src, str) else io.BytesIO(src_bytes(src)), "r")


def check_post(f, summ, accept_old):
    """ValueError (the reason) unless the open _post.h5 passes the status tool's full check
    (format, groups, the stored posterior's shapes, zero-filled or cut-short data, agreement with
    the json summ). An older format passes only with accept_old."""
    try:
        PS._h5_checks(f, summ)
    except PS._OldFormat as e:
        if not accept_old:
            raise ValueError(f"older format ({e}): refit it")


def check_loose_file(path, summ, accept_old):
    """check_post for a per-fit file (no crc32 to vouch for its bytes): in a child process that is
    killed if HDF5 hangs on a damaged file (pipeline_status.post_info)."""
    st, det = PS.post_info(path, summ, waits=(0.0,))
    if st == "old_format" and not accept_old:
        raise ValueError(f"older format ({det}): refit it")
    if st not in ("post", "spectra", "old_format"):
        raise ValueError(det or "no _post.h5")


def read_one(path, summ, opts):
    """-> dict of everything one galaxy contributes, or {'error': ...}, after the full check of
    its _post.h5. summ: the fit's json (None if it has none), checked against the file."""
    try:
        if isinstance(path, str):
            check_loose_file(path, summ, opts.accept_old)
        with open_h5(path) as f:
            if not isinstance(path, str):
                check_post(f, summ, opts.accept_old)
            out = read_post(f, path)
        if out["id"] != file_id(path):
            raise ValueError(f"file name id {file_id(path)} != stored id {out['id']}")
        return out
    except Exception as e:                                     # recorded, never silent
        return {"path": src_name(path), "error": f"{type(e).__name__}: {e}"}


def read_post(f, path):
    """Everything one galaxy contributes, from its open (checked) _post.h5; path: its source."""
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
    return out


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


# ---------------------------------------------------------------------------- the command line
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--indir", required=True, help="searched recursively for the fits (shards and "
                   "per-fit files): a run folder RESULTS_ROOT/RUN")
    p.add_argument("--config-used", default=None, help="the run config (default: "
                   "--indir/config_used.json if there is one)")
    p.add_argument("--field", default=None, help="the field to build (a field of the config)")
    p.add_argument("--catalog", default=None, help="the photometric catalogue of the field: one "
                   "of the config's (default: the config's catalogue of --field), or, for a "
                   "run made without a config, required")
    p.add_argument("--base", default=None, help="the folder the config's catalogue and task-list "
                   "paths are relative to (default: the current folder; nss_test/ on Blanca)")
    p.add_argument("--pattern", default="*_post.h5")
    p.add_argument("--json-pattern", default=None,
                   help="the fits' summary jsons (default: --pattern with _post.h5 -> .json); "
                        "a fit with a json but no _post.h5 gets a masked row with its status")
    p.add_argument("--out", required=True)
    p.add_argument("--prior", default="nss", help="tag in the collected file names")
    p.add_argument("--sps-version", default="spsv2.0")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--part-size", type=int, default=PART_SIZE,
                   help="galaxies per part of the chains_ and spec_ files")
    p.add_argument("--accept-old-format", action="store_true",
                   help="read fits in the older per-fit format (3) instead of listing them for a "
                        "refit (for rebuilding catalogues of old runs)")
    p.add_argument("--rebuild", action="store_true", help="build every part again")
    return p.parse_args(argv)


def json_pattern(pattern, json_pattern):
    """The summary jsons' file pattern: --json-pattern, else --pattern with _post.h5 -> .json."""
    return json_pattern or (pattern[:-len("_post.h5")] + ".json"
                            if pattern.endswith("_post.h5") else None)


# ---------------------------------------------------------------------------- the field
def resolve_selection(args):
    """The field this build is for: its catalogue and, under a config, its task-list fits.
    SimpleNamespace(config (dict or None), field, catalog (the file read), label (its path as
    the task list writes it, or as given), cat_name (file name), cat_sha256, want ({(prior,
    stem): task-list line} under a config), other (the (prior, stem) of the config's other
    catalogues)). SystemExit if the field, catalogue or task list cannot be used."""
    conf_path = args.config_used
    if conf_path is None and os.path.exists(os.path.join(args.indir, PS.CONFIG_USED_NAME)):
        conf_path = os.path.join(args.indir, PS.CONFIG_USED_NAME)
    if conf_path is None:
        if not args.catalog:
            raise SystemExit(f"REFUSED: no config ({os.path.join(args.indir, PS.CONFIG_USED_NAME)} "
                             "does not exist and --config-used is not given): give "
                             "--config-used, or --catalog for a run made without one")
        if not os.path.exists(args.catalog):
            raise SystemExit(f"REFUSED: catalogue {args.catalog} not found")
        try:
            field = args.field or RC.field_of(args.catalog)
        except RC.ConfigError:
            field = os.path.basename(args.catalog)
        return SimpleNamespace(config=None, conf_path=None, field=field, catalog=args.catalog,
                               label=args.catalog, cat_name=os.path.basename(args.catalog),
                               cat_sha256=RC.file_sha256(args.catalog), want=None, other=None)
    try:
        man = RC.load(conf_path)
    except RC.ConfigError as e:
        raise SystemExit(f"REFUSED: {e}")
    d = man["defines"]
    cats = d["catalogs"]
    fields = [f"{c['field']} ({c['path']})" for c in cats]
    pick = None
    if args.catalog:
        pick = RC.find_catalog(man, args.catalog, args.base)
        if pick is None:
            raise SystemExit(f"REFUSED: catalogue {args.catalog} is not in the config {conf_path} "
                             f"(its catalogues: {fields})")
    if args.field:
        by_field = [c for c in cats if c["field"].upper() == args.field.upper()]
        if not by_field:
            raise SystemExit(f"REFUSED: the config {conf_path} has no field {args.field} (its "
                             f"catalogues: {fields})")
        if len(by_field) > 1:
            raise SystemExit(f"REFUSED: the config {conf_path} has {len(by_field)} catalogues of "
                             f"field {args.field}: give --catalog")
        if pick is not None and pick is not by_field[0]:
            raise SystemExit(f"REFUSED: --catalog {args.catalog} is the config's catalogue of "
                             f"field {pick['field']}, not {args.field}")
        pick = by_field[0]
    if pick is None:
        if len(cats) != 1:
            raise SystemExit(f"REFUSED: the config {conf_path} has several catalogues: give "
                             f"--field (one of {fields})")
        pick = cats[0]
    real = args.catalog if args.catalog and os.path.exists(args.catalog) \
        else RC.resolve(pick["path"], args.base)
    why = RC.check_catalog(man, real, deep=True, base=args.base)
    if why:
        raise SystemExit("REFUSED: " + "; ".join(why))
    tl = RC.resolve(d["tasklist"]["path"], args.base)
    why = RC.check_tasklist(man, tl)
    if why:
        raise SystemExit("REFUSED: " + "; ".join(why))
    want, other = {}, set()
    rows = RC.read_tasklist(tl)
    for r in rows:
        if r[0] != pick["path"]:
            other.add((r[2], RC.fit_stem_for(man, r[1], r[2], r[3])))
    for r in rows:
        if r[0] == pick["path"]:
            key = (r[2], RC.fit_stem_for(man, r[1], r[2], r[3]))
            if key in other or key in want:
                raise SystemExit(f"REFUSED: the task list names the fit {key[1]} more than once "
                                 "(two catalogues, or a repeated line): its files cannot be told apart")
            want[key] = " ".join(r)
    return SimpleNamespace(config=man, conf_path=conf_path, field=pick["field"], catalog=real,
                           label=pick["path"], cat_name=os.path.basename(pick["path"]),
                           cat_sha256=pick["sha256"], want=want, other=other)


# ---------------------------------------------------------------------------- finding the fits
def discover_fits(indir, pattern, jpat):
    """{stem path: [_post.h5 source or None, json source or None, shard index entry or None]} for
    every fit under indir, as files or in shards (a fit in both counts from its shard), and the
    numbers of _post.h5 and json files found."""
    posts = glob.glob(os.path.join(indir, "**", pattern), recursive=True)
    jsons = glob.glob(os.path.join(indir, "**", jpat), recursive=True) if jpat else []
    # one fit = one stem (<id>_<tag>) with its _post.h5 and/or its json
    fits_by_stem = {}
    for f in posts:
        fits_by_stem.setdefault(f[:-len("_post.h5")] if f.endswith("_post.h5") else f,
                                [None, None, None])[0] = f
    jsons = [f for f in jsons if re.match(r"\d+_", os.path.basename(f))]
    for f in jsons:
        fits_by_stem.setdefault(f[:-len(".json")], [None, None, None])[1] = f
    n_files = len(fits_by_stem)
    n_sh = 0
    for key, (post, js, e) in shard_sources(indir).items():
        b = os.path.basename(key)
        post = post if post and fnmatch.fnmatch(b + "_post.h5", pattern) else None
        js = js if js and jpat and fnmatch.fnmatch(b + ".json", jpat) else None
        if post or js:
            fits_by_stem[key] = [post, js, e]
            n_sh += 1
    if not fits_by_stem:
        raise SystemExit(f"no {pattern} or {jpat} under {indir} (as files or in shards)")
    print(f"{n_sh} fits in shards, {n_files} as files (a fit in both counted from its shard)", flush=True)
    return fits_by_stem, len(posts), len(jsons)


def _recorded_catalog(srcs):
    """The catalogue a fit records (its json, else its _post.h5's copy of the summary), or None."""
    post, js = srcs
    try:
        if js is not None:
            return read_json_src(js).get("catalog")
        with open_h5(post) as f:
            return json.loads(f["fit"].attrs["summary_json"]).get("catalog")
    except Exception:
        return None


def task_line(sel, key):
    """The refit list's line of a fit: its task-list line, or (no config) CATALOG ID PRIOR SEED
    from its name (CATALOG ID if the name has no prior and seed)."""
    stem = os.path.basename(key)
    if sel.want is not None:
        return sel.want[(os.path.basename(os.path.dirname(key)), stem)]
    p = parse_stem(stem)
    return f"{sel.label} {p[0]} {p[1]} {p[2]}" if p else f"{sel.label} {stem.split('_')[0]}"


def select_fits(fits_by_stem, sel, workers):
    """The field's fits: [(id, _post.h5 source, json source, task-list line)], and the other fits
    under --indir that were left out, [name<TAB>why] (the other field's fits only counted).
    Under a config, by task list and config record; without, by the catalogue each fit
    records."""
    chosen, left_out, n_other_field = [], [], 0
    keys = sorted(fits_by_stem)
    if sel.config is not None:
        for key in keys:
            post, js, e = fits_by_stem[key]
            k = (os.path.basename(os.path.dirname(key)), os.path.basename(key))
            name = src_name(post or js)
            if k in sel.other:
                n_other_field += 1
                continue
            if k not in sel.want:
                left_out.append(f"{name}\tin no task-list line of this config")
                continue
            rec = e
            if rec is None and js is not None:               # the per-file layout: its json
                try:
                    rec = read_json_src(js)
                except Exception:
                    rec = None                                # damaged: judged when read
            why = RC.check_fit_record(sel.config, rec) if isinstance(rec, dict) else None
            if why:
                left_out.append(f"{name}\t{why}")
                continue
            chosen.append(key)
    else:
        jobs = [tuple(fits_by_stem[k][:2]) for k in keys]
        if workers > 1:
            with Pool(workers) as pool:
                made = pool.map(_recorded_catalog, jobs, chunksize=64)
        else:
            made = list(map(_recorded_catalog, jobs))
        for key, cat in zip(keys, made):
            name = src_name(fits_by_stem[key][0] or fits_by_stem[key][1])
            if not cat:
                left_out.append(f"{name}\trecords no catalogue (json unreadable or from before "
                                "catalogues were recorded)")
            elif os.path.basename(cat) != sel.cat_name:
                n_other_field += 1
            else:
                chosen.append(key)
    sel_fits = [(file_id(fits_by_stem[k][0] or fits_by_stem[k][1]), fits_by_stem[k][0],
                 fits_by_stem[k][1], task_line(sel, k)) for k in chosen]
    return sel_fits, left_out, n_other_field


def newest_fit_per_id(fits):
    """One fit per id, the most recently written (a rerun replaces an older fit): the entries
    (id, _post.h5 source, json source, line) sorted by id, their ids, and the skipped duplicates."""
    def newest(pj):
        return max(src_mtime(x) for x in pj if x is not None)

    entries = sorted(fits, key=lambda e: (e[0], -newest(e[1:3]), str(e[1:3])))
    ids_all = np.array([e[0] for e in entries], dtype=np.int64)
    first = np.r_[True, ids_all[1:] != ids_all[:-1]]
    dups = [src_name(e[1] or e[2]) for e, keep in zip(entries, first) if not keep]
    entries = [e for e, keep in zip(entries, first) if keep]
    return entries, ids_all[first], dups


def write_list(path, lines):
    """The list at path, atomically; an earlier build's copy removed if there are no lines."""
    if lines:
        write_atomic(path, "\n".join(lines) + "\n")
    elif os.path.exists(path):
        os.remove(path)


# ---------------------------------------------------------------------------- the common layout
def spectra_reference(sample, entries, opts):
    """A fit with spectra (generate_spectra.py), for the spectra datasets' shapes: from the
    sample, else the first later file that has them (found cheaply from the file); None if none."""
    spec_ref = next((r for r in sample if r["has_spectra"]), None)
    if spec_ref is None:
        for e in [e for e in entries if e[1]][50:]:
            try:
                with open_h5(e[1]) as h:
                    has = "spectra/bestfit" in h
            except (OSError, SH.ShardError, SH.ShardIOError):
                continue
            if has:
                r = read_entry(e, opts)
                if "error" not in r and not r.get("no_data"):
                    spec_ref = r
                    break
    return spec_ref


@functools.lru_cache(maxsize=4)
def _grid(sha1):
    return spectrum_wavelength(sha1)


def grid_of(r):
    """The wavelength grid (A) of a fit's spectra: observed-frame bins from the data folder by
    its sha1 (format 4), or the rest-frame grid stored in the file (format 3)."""
    return _grid(r["wave_sha1"]) if r.get("wave_sha1") else np.asarray(r["wave_rest"], float)


def choose_reference(entries, opts):
    """The layout every collected fit must share (bands, draw count, columns, percentiles): the
    most common among the first 50 readable ok fits, so one odd file at the start cannot reject
    the rest. Returns its fit (row), layout_key, shapes, quant and chain columns, the fixed
    parameters, the spectra reference and the rest-frame datasets present."""
    sample = [r for r in (read_entry(e, opts) for e in [e for e in entries if e[1]][:50])
              if "error" not in r and not r.get("no_data")]
    if not sample:
        raise SystemExit("none of the first 50 _post.h5 files is a readable status-ok fit")
    keys = [layout_key(r) for r in sample]
    best = max(set(keys), key=keys.count)
    row = sample[keys.index(best)]
    K, ncol = row["chains"].shape
    nb, npc = row["modmag_perc"].shape
    spec = spectra_reference(sample, entries, opts)
    return SimpleNamespace(
        row=row, key=layout_key(row), K=K, ncol=ncol, nb=nb, npc=npc,
        quant=list(row["quant"]),                  # quant datasets of this run, by name
        chain_cols=list(row["chain_cols"]),
        fixed=next((r["fixed"] for r in sample if r["fixed"] is not None), None),
        spec=spec, wave=None if spec is None else grid_of(spec),
        has_rest=[k for k in REST_KEYS if spec is not None and k in spec["rest"]])


def layout_record(ref):
    """The common layout as plain JSON (part of every part's record)."""
    return {"bands": list(ref.key[0]), "chains": list(ref.key[1]), "chain_cols": list(ref.key[2]),
            "percents": list(ref.key[3]), "quant": ref.quant, "fixed": ref.fixed,
            "has_rest": ref.has_rest,
            "rest_shapes": {k: list(np.shape(ref.spec["rest"][k])) for k in ref.has_rest},
            "spectra": None if ref.spec is None else
            (ref.spec.get("wave_sha1") or hashlib.sha1(ref.wave.tobytes()).hexdigest())}


def _sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


# ---------------------------------------------------------------------------- the HDF5 files
def part_file(out, kind, prior, k):
    return os.path.join(out, f"{kind}_{prior}_part{k:03d}.h5")


def stage_file(stage, kind, k):
    return os.path.join(stage, f"{kind}_part{k:03d}.h5")


def commit(tmp, final):
    """Rename a complete temporary file into place: fsync it, rename, fsync the folder."""
    fd = os.open(tmp, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, final)
    fd = os.open(os.path.dirname(os.path.abspath(final)), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def tmp_name(path):
    return f"{path}.tmp.{os.getpid()}"


def common_attrs(h, ref, indir, created):
    h.attrs["percents"] = ref.row["percents"]
    h.attrs["source_dir"] = os.path.abspath(indir)
    h.attrs["created"] = created
    h.attrs["fixed_parameters"] = json.dumps(ref.fixed)   # from the fits' stored prior (null: none stored)


def create_quant(h, n, ref, kw):
    """quant_'s per-galaxy data datasets (n rows) in h: {name: dataset}."""
    npc = ref.npc
    d = {k: h.create_dataset(k, shape=(n, npc), dtype=np.float32, fillvalue=np.nan,
                             chunks=(min(n, 4096), npc), **kw)
         for k in ref.quant}
    for k in ref.has_rest:
        d[k] = h.create_dataset(k, shape=(n,) + ref.spec["rest"][k].shape, dtype=np.float32,
                                fillvalue=np.nan, **kw)
    for k in ("zred_ml", "logZ", "logZ_err", "ess"):
        d[k] = h.create_dataset(k, shape=(n,), dtype=np.float32, fillvalue=np.nan, **kw)
    return d


def create_sfh(h, n, ref, kw):
    """sfh_'s per-galaxy datasets (n rows) in h: {name: dataset}."""
    r = ref.row
    d = {"agebins_max": h.create_dataset("agebins_max", shape=(n,), dtype=np.float32,
                                         fillvalue=np.nan)}
    for k in ("sfh", "mformed_cum", "mformed_cum_frac"):
        d[k] = h.create_dataset(k, shape=(n,) + r[k].shape, dtype=np.float32, fillvalue=np.nan,
                                chunks=(min(n, 64),) + r[k].shape, **kw)
    return d


def create_chains(h, n, ref):
    h.create_dataset("theta_labels", data=np.array(ref.chain_cols, dtype="S"))
    return {"chains": h.create_dataset("chains", shape=(n, ref.K, ref.ncol), dtype=np.float32,
                                       fillvalue=np.nan, chunks=(min(max(n, 1), 16), ref.K, ref.ncol),
                                       **GZIP)}


def create_spec(h, n, ref):
    """spec_'s per-galaxy datasets (n rows) and its wavelength grid in h: {name: dataset}."""
    nb, npc = ref.nb, ref.npc

    def ds(name, shape, dtype, chunks=None, kw=None, fill=np.nan):
        return h.create_dataset(name, shape=(n,) + shape, dtype=dtype, fillvalue=fill,
                                chunks=None if chunks is None else (min(max(n, 1), chunks[0]),) + chunks[1:],
                                **(kw or {}))

    h.create_dataset("bands", data=np.array(ref.row["bands"], dtype="S"))
    sp = {"chi2": ds("chi2", (), np.float32), "nbands": ds("nbands", (), np.int32, fill=0),
          "zred": ds("zred", (), np.float32)}
    for k in ("obsmag", "obsmag_unc", "modmag_map"):
        sp[k] = ds(k, (nb,), np.float32, (4096, nb), GZIP)
    if ref.spec is not None:          # spectra: the grid once per part, the galaxies' spectra
        npix, nsp = ref.wave.size, len(SPEC_PERCENTS)
        obs = bool(ref.spec.get("wave_sha1"))  # format 4: observed-frame bins; 3: rest-frame pixels
        where = "per observed-frame bin (wavspec)" if obs else "per rest-frame pixel (wavspec)"
        h.create_dataset("wavspec", data=ref.wave.astype(np.float32), **GZIP)
        h["wavspec"].attrs["units"] = "observed-frame A" if obs else "rest-frame A"
        sp["modspec_map"] = ds("modspec_map", (npix,), np.float32, (64, npix), GZIP)
        sp["modspec_perc"] = ds("modspec_perc", (npix, nsp), np.float32, (8, npix, nsp), GZIP)
        h["modspec_map"].attrs["units"] = (f"observed f_nu, maggies (magnified), {where}: the "
                                           "best fit, at its own z (spec_ zred)")
        h["modspec_perc"].attrs["units"] = (f"observed f_nu, maggies (magnified), {where}, each "
                                            "draw at its own z; the percentiles in attrs percents; "
                                            "rounded to <= 0.1%")
        h["modspec_perc"].attrs["percents"] = SPEC_PERCENTS
    sp["modmag_perc"] = ds("modmag_perc", (nb, npc), np.float32, (1024, nb, npc), GZIP)
    return sp


class PartWriter:
    """Part k of the build, rows lo..hi of the run's row order: chains_ and spec_<prior>_partNNN.h5
    (release files) and the part's rows of quant_ and sfh_ (staging files), each written under a
    temporary name and renamed into place by commit()."""

    def __init__(self, out, stage, prior, k, bounds, ids, ref, indir, created):
        lo, hi = bounds[k]
        self.n, self.ref = hi - lo, ref
        self.final = {"chains": part_file(out, "chains", prior, k),
                      "spec": part_file(out, "spec", prior, k),
                      "quant": stage_file(stage, "quant", k), "sfh": stage_file(stage, "sfh", k)}
        self.tmp = {kind: tmp_name(p) for kind, p in self.final.items()}
        self.h = {kind: h5py.File(p, "w") for kind, p in self.tmp.items()}
        for kind in ("chains", "spec"):
            h = self.h[kind]
            h.create_dataset("objid", data=ids[lo:hi].astype(np.int64))
            h.create_dataset("ok", shape=(self.n,), dtype=np.int8)
            common_attrs(h, ref, indir, created)
            h.attrs.update(part=k, n_parts=len(bounds), first_row=lo)
        self.ch = create_chains(self.h["chains"], self.n, ref)
        self.sp = create_spec(self.h["spec"], self.n, ref)
        self.dq = create_quant(self.h["quant"], self.n, ref, STAGE_KW)
        self.ds = create_sfh(self.h["sfh"], self.n, ref, STAGE_KW)

    def write_block(self, rows):
        """Write consecutive rows [(index in the part, read_entry dict)]; rows without data stay NaN."""
        K, ncol = self.ref.K, self.ref.ncol
        a, b = rows[0][0], rows[-1][0] + 1
        sl = slice(a, b)
        blk = {k: np.full((b - a,) + ds.shape[1:], np.nan, np.float32) for k, ds in self.dq.items()}
        sfh = {k: np.full((b - a,) + ds.shape[1:], np.nan, np.float32) for k, ds in self.ds.items()}
        ch = np.full((b - a, K, ncol), np.nan, np.float32)
        spb = {k: np.full((b - a,) + ds.shape[1:], np.nan if k != "nbands" else 0,
                          np.float32 if k != "nbands" else np.int32) for k, ds in self.sp.items()}
        for i, r in rows:
            j = i - a
            if "error" in r or r.get("no_data"):
                continue
            for k in blk:
                if k in r["quant"]:
                    blk[k][j] = r["quant"][k]
                elif k in r["rest"]:                           # NaN until generate_spectra.py has run
                    blk[k][j] = r["rest"][k]
                elif k in ("zred_ml", "logZ", "logZ_err", "ess"):
                    blk[k][j] = r[k]
            for k in sfh:
                sfh[k][j] = r[k]
            ch[j] = r["chains"]
            spb["chi2"][j], spb["nbands"][j], spb["zred"][j] = r["chi2"], r["nbands"], r["zred_ml"]
            for k in ("obsmag", "obsmag_unc", "modmag_map", "modmag_perc"):
                spb[k][j] = r[k]
            if "modspec_map" in spb and r["has_spectra"]:
                spb["modspec_map"][j] = r["spec_best"]
                spb["modspec_perc"][j] = r["spec_perc"]
        for k, ds in self.dq.items():
            ds[sl] = blk[k]
        for k, ds in self.ds.items():
            ds[sl] = sfh[k]
        self.ch["chains"][sl] = ch
        for k, ds in self.sp.items():
            ds[sl] = spb[k]

    def commit(self, ok):
        """The part's ok flags, then every file closed and renamed into place."""
        for kind in ("chains", "spec"):
            self.h[kind]["ok"][:] = ok
        for kind, h in self.h.items():
            h.close()
        for kind in self.h:
            commit(self.tmp[kind], self.final[kind])

    def abort(self):
        for kind, h in self.h.items():
            try:
                h.close()
            except Exception:
                pass
            if os.path.exists(self.tmp[kind]):
                os.remove(self.tmp[kind])


# ---------------------------------------------------------------------------- reading every fit
def check_layout(r, ref):
    """r, or a post_unusable row if its bands, draw count, columns, percentiles or fixed values
    differ from the common layout (fixed values compared when both record them)."""
    if layout_key(r) != ref.key or (r["fixed"] is not None and ref.fixed is not None
                                     and r["fixed"] != ref.fixed):
        r = dict(path=r["path"], status="post_unusable", timed_out=r["timed_out"],
                 prov=r["prov"], line=r["line"], error="bands, draw count, free parameters or "
                 f"fixed values differ from the common layout ({len(r['bands'])} bands, "
                 f"{r['chains'].shape}, fixed {r['fixed']} vs {ref.nb}, {(ref.K, ref.ncol)}, "
                 f"fixed {ref.fixed})")
    elif r["has_spectra"] and ref.wave is not None:
        w = grid_of(r)
        if w.shape != ref.wave.shape or not np.allclose(w, ref.wave, rtol=1e-6, atol=0):
            r = dict(path=r["path"], status="post_unusable", timed_out=r["timed_out"], prov=r["prov"],
                     line=r["line"], error=f"spectra on another wavelength grid ({w.size} pixels) "
                     f"than the run's ({ref.wave.size})")
    return r


def count_prov(counts, pb):
    for k in PROV_KEYS:
        v = pb.get(k, "unknown")
        counts[k][v] = counts[k].get(v, 0) + 1


def build_part(k, entries, writer, ref, opts, pool):
    """Read the part's fits (in the pool's processes) and write them through the PartWriter, a
    block of rows at a time. Returns the part's tally (JSON-ready): per-row ok, status code and
    timed_out; provenance counts; failed files; refit lines; fits without spectra."""
    n = len(entries)
    ok, status, timed = [0] * n, [0] * n, [0] * n
    prov = OrderedDict((key, {}) for key in PROV_KEYS)
    failed, refit, no_spec = [], [], []
    buf = []
    fn = functools.partial(read_entry, opts=opts)
    it = pool.imap(fn, entries, chunksize=16) if pool else map(fn, entries)
    for i, r in enumerate(it):
        if "error" not in r and not r.get("no_data"):
            r = check_layout(r, ref)
        status[i] = FIT_STATUS.index(r["status"])
        timed[i] = int(r["timed_out"])
        count_prov(prov, r["prov"])
        if "error" in r:
            failed.append(f"{r['path']}\t{r['error']}")
            refit.append(r["line"])
        elif not r.get("no_data"):
            ok[i] = 1
            if not r["has_spectra"]:
                no_spec.append(r["path"])
        buf.append((i, r))
        if len(buf) == BLOCK:
            writer.write_block(buf)
            buf = []
    if buf:
        writer.write_block(buf)
    writer.commit(np.array(ok, np.int8))
    return {"ok": ok, "status": status, "timed": timed, "prov": prov, "failed": failed,
            "refit": refit, "no_spec": no_spec}


def part_done(stage, out, prior, k, key, n):
    """The tally of part k from its record if the record matches `key` and its four files open
    with n rows; else None."""
    try:
        with open(os.path.join(stage, f"part{k:03d}.json")) as fh:
            rec = json.load(fh)
        if rec.get("key") != key:
            return None
        for p in (part_file(out, "chains", prior, k), part_file(out, "spec", prior, k),
                  stage_file(stage, "quant", k), stage_file(stage, "sfh", k)):
            with h5py.File(p, "r") as h:
                first = next(iter(h.values()))
                if "objid" in h:
                    first = h["objid"]
                if first.shape[0] != n:
                    return None
        return rec["tally"]
    except (OSError, RuntimeError, ValueError, KeyError, StopIteration):
        return None


def build_parts(args, stage, entries, ids, bounds, ref, gkey, opts, created):
    """Every part: reused if its record matches, else read and written. Returns the tallies."""
    tallies, pool = [], None
    indir = args.indir
    t0 = time.time()
    n_read = 0
    try:
        for k, (lo, hi) in enumerate(bounds):
            part = entries[lo:hi]
            key = _sha({"build": gkey, "part": k, "rows": [lo, hi], "fits": [
                [e[0], src_ident(e[1], indir), src_ident(e[2], indir), e[3]] for e in part]})
            t = None if args.rebuild else part_done(stage, args.out, args.prior, k, key, hi - lo)
            if t is not None:
                print(f"  part {k}: rows {lo}-{hi - 1} unchanged, kept", flush=True)
                tallies.append(t)
                continue
            rec_path = os.path.join(stage, f"part{k:03d}.json")
            if os.path.exists(rec_path):
                os.remove(rec_path)                    # never vouches for files being rewritten
            if pool is None and args.workers > 1:
                pool = Pool(args.workers)
            t1 = time.time()
            writer = PartWriter(args.out, stage, args.prior, k, bounds, ids, ref, indir, created)
            try:
                t = build_part(k, part, writer, ref, opts, pool)
            except BaseException:
                writer.abort()
                raise
            write_atomic(rec_path, json.dumps({"key": key, "rows": [lo, hi], "tally": t}))
            n_read += hi - lo
            dt = time.time() - t1
            print(f"  part {k}: rows {lo}-{hi - 1} read and written in {dt:.1f} s "
                  f"({(hi - lo) / max(dt, 1e-9):.0f} fits/s; {n_read} fits read in "
                  f"{time.time() - t0:.0f} s)", flush=True)
            tallies.append(t)
    except BaseException:
        if pool:
            pool.terminate()                   # stop the workers at once, also when run in-process
        raise
    if pool:
        pool.close()
        pool.join()
    return tallies


def provenance_counts(tallies):
    """Provenance over the run: the distinct values of each PROV_KEYS entry with counts, most
    common first (ties in the order first met); a WARNING if the fits disagree on the code,
    emulator, prior file, config or band set."""
    prov_counts = OrderedDict()
    for k in PROV_KEYS:
        c = {}
        for t in tallies:
            for v, m in t["prov"][k].items():
                c[v] = c.get(v, 0) + m
        prov_counts[k] = dict(sorted(c.items(), key=lambda kv: -kv[1]))
    for k in ("nss_commit", "emulator_md5", "prior_sha256", "config_sha256", "band_set"):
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


def add_fit_columns(col, fq, ref, zred_spec, chi2, nbands):
    """The fitted columns: z_spec, z_ml, the free parameters' and rest-frame colours'
    percentiles, chi2, nbands, logZ, logZ_err and ess (fq: the quant_ file)."""
    from astropy import units as u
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
    col("chi2", chi2.astype(float))
    col("nbands", nbands.astype(float))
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


def fits_header(tally, prov_counts, n_status, created):
    """The catalogue's header: provenance (one value, or MIXED and a COMMENT card per value),
    the number with spectra, the fixed parameters and the status counts."""
    meta = OrderedDict()
    meta["AUTHOR"] = "Suess research group"
    meta["CREATED"] = created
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


def catalogue_rows(sel, ids):
    """The catalogue (Table of id, ra, dec), each fitted id's catalogue row (-1: not in it) and
    each fit's z_spec (-99: none)."""
    cat, zspec_cat = read_catalogue(sel.catalog)
    row_of = {int(v): i for i, v in enumerate(cat["id"])}
    rows = np.array([row_of.get(int(v), -1) for v in ids])
    zsp = np.where(np.isfinite(zspec_cat) & (zspec_cat > 0), zspec_cat, -99.0)
    zred_spec = np.where(rows >= 0, zsp[np.maximum(rows, 0)], -99.0)
    return cat, rows, zred_spec


def write_fits_catalogue(args, sel, cat, rows, fq, part, chi2, nbands, ref, tally, prov_counts,
                         n_status, zred_spec, created):
    """Every catalogue row with the fitted columns (masked where there is no usable fit) and the
    status columns, written under a temporary name and renamed. Returns the FITS path, the
    fitted ids not in the catalogue, the rows filled and the catalogue length."""
    import warnings
    from astropy.table import MaskedColumn
    from astropy import units as u
    # 'log Msol' / 'log Zsol' are not FITS units; astropy warns once per column (the dynesty
    # pipeline's save_final_catalog.py silenced all warnings for the same reason)
    warnings.filterwarnings("ignore", category=u.UnitsWarning)
    missing = tally.ids[rows < 0]
    if missing.size:
        print(f"WARNING: {missing.size} fitted ids are not in {sel.catalog}: {missing[:10]}")
    good = (rows >= 0) & (tally.ok == 1)
    src, dst = np.flatnonzero(good), rows[good]

    def col(name, data, unit=None):
        arr = np.full(len(cat), np.nan)
        arr[dst] = data[src]
        m = np.ones(len(cat), bool)
        m[dst] = False
        cat.add_column(MaskedColumn(data=arr, name=name, mask=m, unit=unit))

    add_fit_columns(col, fq, ref, zred_spec, chi2, nbands)
    add_status_columns(cat, rows, tally)
    have = rows >= 0                                           # the part of every fit found
    pt = np.full(len(cat), -1, np.int16)
    pt[rows[have]] = part[have]
    cat.add_column(pt, name="part")                            # -1: no fit found
    cat.meta = fits_header(tally, prov_counts, n_status, created)
    os.makedirs(os.path.join(args.out, "sps_catalog"), exist_ok=True)
    base = os.path.basename(sel.catalog)
    base = base[:-5] if base.endswith(".fits") else base
    fcat = os.path.join(args.out, "sps_catalog", f"{base}_SPScatalog_{args.sps_version}.fits")
    tmp = tmp_name(fcat)
    cat.write(tmp, format="fits", overwrite=True)
    commit(tmp, fcat)
    return fcat, missing, int(good.sum()), len(cat)


# ---------------------------------------------------------------------------- putting it together
def set_run_attrs(path, run_attrs):
    """The run-wide attrs of a part file (provenance over the whole run, creation date, the
    folder read), written only if they differ."""
    with h5py.File(path, "r") as h:
        same = all(h.attrs.get(k) == v for k, v in run_attrs.items())
    if not same:
        with h5py.File(path, "r+") as h:
            h.attrs.update(run_attrs)


def write_quant_sfh(args, stage, ids, bounds, ref, tally, prov_json, zred_spec, created):
    """quant_ and sfh_<prior>.h5: every row, from the parts' staging files, under temporary names,
    then renamed. Returns the quant_ path."""
    n = len(ids)
    paths = {"quant": os.path.join(args.out, f"quant_{args.prior}.h5"),
             "sfh": os.path.join(args.out, f"sfh_{args.prior}.h5")}
    tmp = {k: tmp_name(p) for k, p in paths.items()}
    part = np.repeat(np.arange(len(bounds), dtype=np.int16), [hi - lo for lo, hi in bounds])
    try:
        with h5py.File(tmp["quant"], "w") as fq, h5py.File(tmp["sfh"], "w") as fs:
            for h in (fq, fs):
                h.create_dataset("objid", data=ids.astype(np.int64))
                h.create_dataset("ok", data=tally.ok)
                common_attrs(h, ref, args.indir, created)
                h.attrs["provenance"] = prov_json
            fq.create_dataset("part", data=part)
            fq["part"].attrs["meaning"] = "the part (chains_/spec_<prior>_part<NNN>.h5) holding the galaxy"
            dq = create_quant(fq, n, ref, GZIP)
            fs.create_dataset("percentiles", data=ref.row["percents"] / 100.0)
            ds = create_sfh(fs, n, ref, GZIP)
            for k, (lo, hi) in enumerate(bounds):
                for kind, dsets in (("quant", dq), ("sfh", ds)):
                    with h5py.File(stage_file(stage, kind, k), "r") as s:
                        for name, d in dsets.items():
                            d[lo:hi] = s[name][()]
            st = fq.create_dataset("fit_status", data=tally.status)
            st.attrs["fit_status_codes"] = json.dumps({i: k for i, k in enumerate(FIT_STATUS)})
            fq.create_dataset("timed_out", data=tally.timed)
            fq.create_dataset("zred_spec", data=zred_spec.astype(np.float32))
        for k in paths:
            commit(tmp[k], paths[k])
    finally:
        for p in tmp.values():
            if os.path.exists(p):
                os.remove(p)
    return paths["quant"], part


def remove_stale(out, stage, prior, n_parts):
    """Part files (release and staging) beyond the build's last part, and temporary files a
    killed build left."""
    for kind in ("chains", "spec"):
        for p in glob.glob(os.path.join(out, f"{kind}_{prior}_part*.h5")):
            m = re.search(r"_part(\d+)\.h5$", p)
            if m and int(m.group(1)) >= n_parts:
                os.remove(p)
    for p in glob.glob(os.path.join(stage, "*_part*")) + glob.glob(os.path.join(stage, "part*.json")):
        m = re.search(r"part(\d+)\.(h5|json)$", p)
        if m and int(m.group(1)) >= n_parts:
            os.remove(p)


def remove_temporary(out, stage):
    """Temporary files of a killed build (<name>.tmp.<pid>)."""
    for d in (out, stage, os.path.join(out, "sps_catalog")):
        for p in glob.glob(os.path.join(d, "*.tmp.*")):
            os.remove(p)


def take_lock(stage):
    """One builder per --out: an exclusive lock on OUT/.build/lock, held while the returned file
    stays open (released when the process ends, also when it is killed). SystemExit if another
    builder holds it."""
    import fcntl
    fh = open(os.path.join(stage, "lock"), "w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"REFUSED: another make_catalog.py is writing {os.path.dirname(stage)}")
    except OSError as e:                       # a filesystem without locks: carry on, said once
        print(f"WARNING: cannot lock {stage}/lock ({e}); run one builder per --out", flush=True)
    return fh


def stamp_parts(args, stage, bounds, prov_json, created):
    """The run-wide attrs into every part's chains_ and spec_ file. Returns the parts whose file
    could not be opened or written (their records are removed, so that they are built again)."""
    bad = []
    for k in range(len(bounds)):
        try:
            for kind in ("chains", "spec"):
                set_run_attrs(part_file(args.out, kind, args.prior, k),
                              {"provenance": prov_json, "created": created,
                               "source_dir": os.path.abspath(args.indir)})
        except (OSError, RuntimeError, KeyError) as e:
            print(f"  part {k}: its file cannot be stamped ({type(e).__name__}: {e}); built again",
                  flush=True)
            rec = os.path.join(stage, f"part{k:03d}.json")
            if os.path.exists(rec):
                os.remove(rec)
            bad.append(k)
    return bad


def finalize(args, sel, stage, ids, bounds, ref, tallies, prov_counts, created, dups, left_out):
    """The run-wide files of the build: quant_ and sfh_, the FITS catalogue and the lists; parts
    and staging files no longer part of the build removed. Returns what main reports."""
    prov_json = json.dumps(prov_counts)
    tally = SimpleNamespace(
        ids=ids, ok=np.concatenate([np.array(t["ok"], np.int8) for t in tallies]),
        status=np.concatenate([np.array(t["status"], np.int8) for t in tallies]),
        timed=np.concatenate([np.array(t["timed"], np.int8) for t in tallies]),
        failed=sum((t["failed"] for t in tallies), []), refit=sum((t["refit"] for t in tallies), []),
        no_spec=sum((t["no_spec"] for t in tallies), []), fixed=ref.fixed)
    chi2, nbands = [], []
    for k in range(len(bounds)):
        with h5py.File(part_file(args.out, "spec", args.prior, k), "r") as h:
            chi2.append(h["chi2"][:])
            nbands.append(h["nbands"][:])
    cat, rows, zred_spec = catalogue_rows(sel, ids)
    fq_path, part = write_quant_sfh(args, stage, ids, bounds, ref, tally, prov_json, zred_spec, created)
    n_status = {k: int((tally.status == i).sum()) for i, k in enumerate(FIT_STATUS)
                if (tally.status == i).any()}
    with h5py.File(fq_path, "r") as fq:
        fcat, missing, n_good, n_cat = write_fits_catalogue(
            args, sel, cat, rows, fq, part, np.concatenate(chi2), np.concatenate(nbands), ref,
            tally, prov_counts, n_status, zred_spec, created)
    lists = dict(zip(LISTS, (tally.failed, tally.refit, tally.no_spec, dups, left_out)))
    for name, lines in lists.items():
        write_list(os.path.join(args.out, name), lines)
    remove_stale(args.out, stage, args.prior, len(bounds))
    write_atomic(os.path.join(stage, "done.json"), json.dumps(
        {"field": sel.field, "catalog": sel.label, "rows": len(ids), "parts": len(bounds),
         "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))
    return SimpleNamespace(tally=tally, n_status=n_status, fcat=fcat, missing=missing,
                           n_good=n_good, n_cat=n_cat)


def main(argv=None):
    """Build one field's release files. argv: the command-line options as a list (default:
    sys.argv). Returns 0 when the files are written; a refusal or failure prints its reason and
    returns 1; a bad option returns argparse's 2. Safe to call in-process: the lock and the
    worker processes are released before it returns."""
    try:
        args = parse_args(argv)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 2
    try:
        build(args)
    except SystemExit as e:
        if e.code in (None, 0):
            return 0
        print(e.code if isinstance(e.code, str) else f"make_catalog.py stopped ({e.code})",
              file=sys.stderr, flush=True)
        return e.code if isinstance(e.code, int) else 1
    return 0


def build(args):
    t0 = time.time()
    sel = resolve_selection(args)
    print(f"field {sel.field}: catalogue {sel.label}"
          + (f", config {sel.conf_path} (run {sel.config['defines']['run']}, "
             f"{len(sel.want)} task-list fits of this field)" if sel.config else
             ", no config: fits picked by the catalogue they record"), flush=True)
    os.makedirs(args.out, exist_ok=True)
    stage = os.path.join(args.out, STAGE)
    os.makedirs(stage, exist_ok=True)
    lock = take_lock(stage)
    try:
        build_locked(args, sel, stage, t0)
    finally:
        lock.close()                                           # releases the lock


def build_locked(args, sel, stage, t0):
    remove_temporary(args.out, stage)
    if os.path.exists(os.path.join(stage, "done.json")):
        os.remove(os.path.join(stage, "done.json"))
    jpat = json_pattern(args.pattern, args.json_pattern)
    fits_by_stem, n_posts, n_jsons = discover_fits(args.indir, args.pattern, jpat)
    fits, left_out, n_other = select_fits(fits_by_stem, sel, args.workers)
    if not fits:
        raise SystemExit(f"no fits of field {sel.field} (catalogue {sel.label}) under {args.indir}; "
                         f"{n_other} of other fields, {len(left_out)} left out")
    entries, ids, dups = newest_fit_per_id(fits)
    n = len(entries)
    print(f"{n} galaxies of field {sel.field} ({len(dups)} duplicate fits skipped; {n_other} fits "
          f"of other fields; {len(left_out)} other fits left out (other_fits.txt); {n_posts} "
          f"_post.h5, {n_jsons} json files as files) under {args.indir}", flush=True)
    opts = SimpleNamespace(cat_name=sel.cat_name, accept_old=args.accept_old_format)
    ref = choose_reference(entries, opts)
    bounds = [(lo, min(n, lo + args.part_size)) for lo in range(0, n, args.part_size)]
    gkey = {"build_format": BUILD_FORMAT, "field": sel.field, "catalog": sel.label,
            "catalog_sha256": sel.cat_sha256,
            "config": sel.config["sha256"] if sel.config else None,
            "prior": args.prior, "part_size": args.part_size, "accept_old": args.accept_old_format,
            "layout": layout_record(ref)}
    print(f"{len(bounds)} part(s) of up to {args.part_size} galaxies", flush=True)
    created = str(date.today())
    for attempt in range(3):
        tallies = build_parts(args, stage, entries, ids, bounds, ref, gkey, opts, created)
        prov_counts = provenance_counts(tallies)
        if not stamp_parts(args, stage, bounds, json.dumps(prov_counts), created):
            break
    else:
        raise SystemExit("part files could not be written three times: see the messages above")
    res = finalize(args, sel, stage, ids, bounds, ref, tallies, prov_counts, created, dups, left_out)
    t = res.tally
    print(f"fit status: {res.n_status}", flush=True)
    print(f"done in {time.time() - t0:.1f} s: {int(t.ok.sum())}/{n} galaxies; {len(t.failed)} "
          f"failed files ({len(t.refit)} in refit_list.txt); {len(dups)} duplicates; "
          f"{len(t.no_spec)} without spectra (missing_spectra.txt); {res.missing.size} ids not in "
          f"the catalogue; {res.n_good} rows filled of {res.n_cat} -> {res.fcat}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
