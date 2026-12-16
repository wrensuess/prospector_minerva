"""The run manifest: one small JSON that defines a run, so that every fit of the run is made
the same way and can be checked against it.

    python -m minerva_nss.production_run.run_manifest write --tasklist T --band-set bb_mb \\
        --results-root R --out M.json [--run NAME] [--base DIR] [sampler and product options]
    python -m minerva_nss.production_run.run_manifest write --spot-check-of M.json \\
        --tasklist-out T1 --out M1.json [--num-inner-steps N] [--base DIR]
    python -m minerva_nss.production_run.run_manifest check --manifest M.json [--base DIR] \
        [--results-root R]
    # the job script (blanca/tasklist_layout.sbatch):
    python -m minerva_nss.production_run.run_manifest settings --manifest M.json
    python -m minerva_nss.production_run.run_manifest check --job --manifest M.json \
        [--stamp FILE] [--worker-options="OPTIONS"] [--spectra 0|1]

check: the manifest against this machine (code, libraries, emulator, E-FSPS), its prior files,
task list, catalogues (sha256, size, rows, band columns) and selection, and the finished fits of
its run folder (RESULTS_ROOT/RUN, or --results-root R/RUN: shard index entries and per-file
jsons, as pipeline_status.py reads them; each must be made under this manifest). Ends RESULT:
PASS (exit 0) or RESULT: FAIL (exit 1).
settings: one value per line: run, results_root, task list path, band set, spectra (1 or 0),
sha256 (exit 2 if the manifest cannot be used).
check --job: the job's start check (seconds): code, libraries, emulator, E-FSPS (unless
--spectra 0), prior files, each catalogue's size, rows and band columns, its sha256 only if
--stamp FILE does not hold the manifest's sha256 yet (written once that passes: the deep check
once per run), and the fit workers' options (--worker-options: the job's per-fit options, EXTRA
included), which may not set what the manifest fixes otherwise (run_fits.apply_manifest). Ends
RESULT: PASS (exit 0) or RESULT: FAIL (exit 1).

Layout (manifest_format 1):
  manifest_format  1
  sha256           sha256 of `defines` as compact JSON with sorted keys: writing the same run
                   twice gives the same hash
  defines          what the run is:
    run, results_root          the run folder RESULTS_ROOT/RUN
    tasklist                   {path, sha256, lines}: lines CATALOG ID PRIOR SEED
    catalogs                   per catalogue of the task list: field, path (as the task list
                               writes it), sha256, size_bytes, rows, selection (use_phot == 1,
                               rows_selected), filters [{column, emulator_band, set}], dropped
                               {column: reason}, left_out_by_band_set [column]
    band_set                   {name, miri_rule}
    sampler                    run_fits.py's sampler settings and network_precision
                               (NSS_EMU_DTYPE)
    products                   save_draws, draws_beta, full_npz, postprocess, spectra,
                               post_h5_format (postprocess.py's FORMAT_VERSION)
    priors                     {name: {file, sha256, content}}; sha256 is the prior file's
                               content hash (read_prior_file: comments and layout do not change
                               it), the hash a fit JSON stores as prior.file_sha256
    seed                       {rule, seed, spot_check}: every galaxy at one seed; the spot
                               check is its own run (seed 1, the galaxies spot_check_ids picks)
                               with its own manifest
    spot_check_of              (spot-check manifests only) the main manifest's sha256
    code                       minerva_nss commit and dirty flag, efsps_photfit commit, e_fsps
                               commit (the checkout $EFSPS_SRC points at; null with e_fsps_note
                               if unknown)
    emulator, libraries        the emulator file and md5; Python and library versions
  written          {utc, host, command}: not hashed

Paths. Catalogue and task-list paths are stored as the task list and the job write them:
relative to the folder the job runs in (nss_test/ on Blanca), resolved against --base (default:
the current folder) when files are read. Prior files are minerva_nss/prior_files/<PRIOR>.toml,
relative to the folder holding the package (utils.ROOT_DIR).

Library use (run_fits.py --manifest, the status tool):
    man = load(path)                       # ManifestError if the format or the hash is wrong
    check_environment(man)                 # [reasons]: code, efsps-photfit, E-FSPS, emulator,
                                           # libraries, network precision
    check_catalog(man, path, deep=False)   # [reasons]: in the manifest, size, band columns,
                                           # rows; sha256 with deep=True
    check_prior_files(man)                 # [reasons]: a prior file's current hash differs
    check_tasklist(man, path)              # [reasons]: hash; each line's catalogue, prior, seed
    check_fit_record(man, record)          # reason or None: a fit JSON or a shard index entry
    fit_stem_for(man, id, prior, seed)     # the fit's base name under this manifest
"""
import argparse
import csv
import hashlib
import json
import os
import socket
import sys

from minerva_nss.provenance import code_version, file_md5, library_versions, utc_now, \
    write_json_atomic
from minerva_nss.utils import (BAND_SET_NAMES, EMULATOR_PATH, PRIOR_FILES_DIR, ROOT_DIR,
                               fit_stem, fit_tag, git_commit)

MANIFEST_FORMAT = 1
#: the galaxies a run fits: rows with use_phot == 1 (never use_phot = 0)
SELECTION = {"column": "use_phot", "equals": 1}
SEED_RULE = "the same seed for every galaxy of the run"
SPOT_CHECK_FRACTION = 0.01
SPOT_CHECK_SEED = 1
SPOT_CHECK_PICK = ("galaxies whose sha256('<field>:<id>'), read as a number in [0, 1), is below "
                   "{fraction:g}")
SPOT_CHECK_RUNS_AS = "its own run (run name <run>_seed1) with its own manifest naming this one"
#: run_fits.py's sampler settings, as its options' destinations, in the order the manifest lists
SAMPLER_KEYS = ("n_live", "num_delete", "num_inner_steps", "strategy", "termination",
                "n_prior_start", "keep_discards", "resample_dropped", "mass_coord", "mass_prior",
                "max_iterations", "max_seconds")
#: the network's floating-point precision (NSS_EMU_DTYPE; likelihood.EMU_DTYPES)
NETWORK_PRECISIONS = ("float64", "float32")
#: the products of a production run (the job script's per-fit options)
PRODUCT_DEFAULTS = {"save_draws": 2000, "draws_beta": 0.7, "full_npz": False,
                    "postprocess": True, "spectra": True}
#: the prior files, relative to ROOT_DIR, as the job script and the fit worker name them
PRIOR_FILES_REL = os.path.relpath(PRIOR_FILES_DIR, ROOT_DIR)
#: lines of a list printed per refusal kind
SHOW = 5


class ManifestError(Exception):
    """A manifest that cannot be used (format, hash), or a run that cannot get one."""


# ------------------------------------------------------------------ hashing and paths
def canonical_json(obj):
    """Compact JSON with sorted keys: what the manifest's hash is taken of."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def manifest_sha256(manifest):
    """sha256 of the manifest's `defines` (canonical JSON)."""
    return hashlib.sha256(canonical_json(manifest["defines"]).encode()).hexdigest()


def file_sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def resolve(path, base=None):
    """A path as a task list writes it, resolved against base (default: the current folder)."""
    return path if os.path.isabs(path) or base is None else os.path.join(base, path)


def prior_file(name):
    """The prior file of a task list's PRIOR, relative to ROOT_DIR."""
    return os.path.join(PRIOR_FILES_REL, name + ".toml")


def network_precision():
    """The network precision this process's fits run at (NSS_EMU_DTYPE, default float64)."""
    return os.environ.get("NSS_EMU_DTYPE") or "float64"


# ------------------------------------------------------------------ the parts of a manifest
def read_tasklist(path):
    """The task list's rows [CATALOG, ID, PRIOR, SEED] (pipeline_status.read_tasklist: checked,
    blank lines skipped); ManifestError for a malformed one."""
    from minerva_nss.production_run.pipeline_status import TaskListError, \
        read_tasklist as read
    try:
        return read(path)
    except (TaskListError, OSError) as e:
        raise ManifestError(f"task list {path}: {e}")


def field_of(path, fields=None):
    """The survey field of a catalogue: fields[path] if given, else from its file name
    (MINERVA-UDS_..., minerva_uds_...); ManifestError if neither says."""
    import re
    if fields and path in fields:
        return fields[path]
    m = re.match(r"minerva[-_]([a-z]+)", os.path.basename(path), re.I)
    if not m:
        raise ManifestError(f"{path}: no field in the file name (MINERVA-<FIELD>_...); give "
                            f"--field {path}=<FIELD>")
    return m.group(1).upper()


def _id_normaliser():
    """efsps-photfit's id normalisation (the photometry reader's)."""
    from minerva_nss.utils import add_efsps_to_path
    add_efsps_to_path()
    from efsps_photfit.catalog import _norm_id
    return _norm_id


def catalog_selection(path):
    """{id: use_phot value, or None if the catalogue has no use_phot column} of every row of a
    FITS or CSV catalogue (ids normalised as the photometry reader does), and the number of
    rows."""
    col = SELECTION["column"]
    norm = _id_normaliser()
    if path.lower().endswith(".csv"):
        with open(path, newline="") as fh:
            rows = list(csv.DictReader(fh))
        vals = [None if r.get(col) is None else float(r[col]) if r[col].strip() else float("nan")
                for r in rows]
        return dict(zip((norm(r["id"]) for r in rows), vals)), len(rows)
    import numpy as np
    from astropy.io import fits
    with fits.open(path, memmap=True) as hdul:
        d = hdul[1].data
        ids = [norm(i) for i in d["id"]]
        vals = (np.asarray(d[col], float).tolist() if col in d.names else [None] * len(ids))
        return dict(zip(ids, vals)), len(ids)


def catalog_entry(path, base, band_set, field):
    """The manifest's record of one catalogue (path as the task list writes it)."""
    from minerva_nss.fit.read_photometry import catalog_filters
    real = resolve(path, base)
    if not os.path.exists(real):
        raise ManifestError(f"catalogue {path} not found (looked for {real}; --base sets the "
                            "folder task-list paths are relative to)")
    filters, dropped, left_out = catalog_filters(real, band_set)
    sel, rows = catalog_selection(real)
    if any(v is None for v in sel.values()):
        raise ManifestError(f"catalogue {path} has no {SELECTION['column']} column: a run fits "
                            f"only rows with {SELECTION['column']} == {SELECTION['equals']}")
    return {"field": field, "path": path, "sha256": file_sha256(real),
            "size_bytes": os.path.getsize(real), "rows": rows,
            "selection": dict(SELECTION, rows_selected=sum(v == SELECTION["equals"]
                                                           for v in sel.values())),
            "filters": filters, "dropped": dropped, "left_out_by_band_set": left_out}, sel


def prior_entry(name):
    """{file, sha256, content} of a task list's PRIOR: sha256 is the content hash of the file
    (read_prior_file), which a fit JSON stores as prior.file_sha256."""
    from minerva_nss.priors import read_prior_file
    try:
        fit_tag(name, 0)                       # refuses a name ending in a band set's name
    except ValueError as e:
        raise ManifestError(str(e))
    rel = prior_file(name)
    path = os.path.join(ROOT_DIR, rel)
    if not os.path.exists(path):
        raise ManifestError(f"prior {name}: no file {rel}")
    try:
        cfg = read_prior_file.load(path)
    except read_prior_file.PriorConfigError as e:
        raise ManifestError(f"prior file {rel}: {e}")
    return {"file": rel, "sha256": cfg.sha256, "content": cfg.content}


def e_fsps_commit():
    """(commit, note) of the E-FSPS checkout $EFSPS_SRC points at (the spectra code); commit
    None, with the note saying why, if it is not known."""
    src = os.environ.get("EFSPS_SRC")
    if not src:
        return None, "EFSPS_SRC not set"
    c = git_commit(src)
    return (c, None) if c else (None, f"EFSPS_SRC ({src}) is not a git checkout")


_EMU = {}


def emulator_record():
    """{file, md5} of the emulator file the fits load (hashed once per process)."""
    if "rec" not in _EMU:
        _EMU["rec"] = {"file": os.path.basename(EMULATOR_PATH),
                       "md5": file_md5(EMULATOR_PATH) if os.path.exists(EMULATOR_PATH) else None}
    return dict(_EMU["rec"])


def code_record():
    cv = code_version()
    commit, note = e_fsps_commit()
    rec = {"minerva_nss": cv["git"], "minerva_nss_dirty": bool(cv["dirty"]) if cv["dirty"]
           is not None else None, "efsps_photfit": cv["efsps_commit"], "e_fsps": commit}
    if note:
        rec["e_fsps_note"] = note
    return rec, cv


def sampler_settings(overrides=None):
    """run_fits.py's sampler defaults with `overrides` ({dest: value}, None = default) and the
    network precision (overrides["network_precision"], default float64)."""
    from minerva_nss.fit import run_fits
    p = run_fits.build_parser()
    choices = {a.dest: a.choices for a in p._actions if a.choices}
    o = {k: v for k, v in (overrides or {}).items() if v is not None}
    unknown = set(o) - set(SAMPLER_KEYS) - {"network_precision"}
    if unknown:
        raise ManifestError(f"unknown sampler setting(s) {sorted(unknown)}")
    s = {}
    for k in SAMPLER_KEYS:
        v = o.get(k, p.get_default(k))
        if k in choices and v not in choices[k]:
            raise ManifestError(f"sampler setting {k} = {v!r}: one of {list(choices[k])}")
        s[k] = v
    if s["num_inner_steps"] is None:
        s["num_inner_steps"] = run_fits.default_inner_steps(s["mass_coord"])
    s["n_prior_start"] = int(s["n_prior_start"])
    s["network_precision"] = o.get("network_precision", "float64")
    if s["network_precision"] not in NETWORK_PRECISIONS:
        raise ManifestError(f"network precision {s['network_precision']!r}: one of "
                            f"{list(NETWORK_PRECISIONS)}")
    return s


def product_settings(overrides=None):
    """PRODUCT_DEFAULTS with `overrides` (None = default) and postprocess.py's FORMAT_VERSION."""
    from minerva_nss.production_run.pipeline_status import FORMAT_VERSION
    o = {k: v for k, v in (overrides or {}).items() if v is not None}
    unknown = set(o) - set(PRODUCT_DEFAULTS)
    if unknown:
        raise ManifestError(f"unknown product setting(s) {sorted(unknown)}")
    return dict(PRODUCT_DEFAULTS, **o, post_h5_format=FORMAT_VERSION)


# ------------------------------------------------------------------ the seed rule's spot check
def spot_check_value(field, gid):
    """sha256('<field>:<id>') read as a number in [0, 1)."""
    return int(hashlib.sha256(f"{field}:{gid}".encode()).hexdigest(), 16) / 2.0 ** 256


def spot_check_ids(field, ids, fraction=SPOT_CHECK_FRACTION):
    """The ids (in the given order) of the galaxies the spot check fits: spot_check_value below
    `fraction`. Depends only on field and id: not on row order or band set."""
    return [i for i in ids if spot_check_value(field, i) < fraction]


# ------------------------------------------------------------------ writing
def build_manifest(tasklist, band_set, results_root, run=None, base=None, sampler=None,
                   products=None, seed=0, fields=None, allow_dirty=False, spot_check_of=None,
                   command=None):
    """The manifest of a run (rules in the module docstring). tasklist: its path as the job
    names it (resolved against base); sampler/products: overrides of the defaults; seed: the
    seed rule's seed (every task-list line must have it); fields: {catalogue path: field} for
    names without one. Refuses (ManifestError) a dirty code tree unless allow_dirty, a line at
    another seed, a prior name ending in a band set's name, and ids not in their catalogue or
    with use_phot != 1."""
    if band_set not in BAND_SET_NAMES:
        raise ManifestError(f"unknown band set {band_set!r}: one of {', '.join(BAND_SET_NAMES)}")
    code, cv = code_record()
    if (cv["dirty"] or cv["dirty"] is None) and not allow_dirty:
        raise ManifestError("the code tree has local changes (or its version is unknown: "
                            f"{cv['git']}; changed: {(cv.get('modified') or [])[:SHOW]}): write the "
                            "manifest from a clean checkout (--allow-dirty is for tests)")
    tl_real = resolve(tasklist, base)
    rows = read_tasklist(tl_real)
    if not rows:
        raise ManifestError(f"task list {tasklist} has no lines")
    bad_seed = [" ".join(r) for r in rows if int(r[3]) != seed]
    if bad_seed:
        raise ManifestError(f"task list {tasklist}: {len(bad_seed)} line(s) at a seed other than "
                            f"the seed rule's {seed}: {bad_seed[:SHOW]}")
    priors = {name: prior_entry(name) for name in sorted({r[2] for r in rows})}
    catalogs = []
    for path in dict.fromkeys(r[0] for r in rows):          # task-list order, once each
        entry, sel = catalog_entry(path, base, band_set, field_of(path, fields))
        norm = _id_normaliser()
        ids = [(r[1], norm(r[1])) for r in rows if r[0] == path]
        absent = [i for i, n in ids if n not in sel]
        outside = [i for i, n in ids if n in sel and sel[n] != SELECTION["equals"]]
        if absent or outside:
            raise ManifestError(
                f"task list {tasklist}, catalogue {path}: "
                + (f"{len(absent)} id(s) not in the catalogue {absent[:SHOW]}; " if absent else "")
                + (f"{len(outside)} id(s) with {SELECTION['column']} != {SELECTION['equals']} "
                   f"{outside[:SHOW]} (never fitted)" if outside else ""))
        catalogs.append(entry)
    if run is None:
        fl = sorted({c["field"] for c in catalogs})
        if len(fl) != 1:
            raise ManifestError(f"the task list has catalogues of fields {fl}: give --run")
        run = f"{fl[0].lower()}_{band_set}"
    defines = {
        "run": run, "results_root": results_root,
        "tasklist": {"path": tasklist, "sha256": file_sha256(tl_real), "lines": len(rows)},
        "catalogs": catalogs,
        "band_set": {"name": band_set,
                     "miri_rule": _miri_rule() if band_set == "bb_mb_miri" else None},
        "sampler": sampler_settings(sampler),
        "products": product_settings(products),
        "priors": priors,
        "seed": {"rule": SEED_RULE, "seed": seed,
                 "spot_check": None if spot_check_of else {
                     "fraction": SPOT_CHECK_FRACTION, "seed": SPOT_CHECK_SEED,
                     "pick": SPOT_CHECK_PICK.format(fraction=SPOT_CHECK_FRACTION),
                     "runs_as": SPOT_CHECK_RUNS_AS}},
        "code": code, "emulator": emulator_record(), "libraries": library_versions(),
    }
    if spot_check_of:
        defines["spot_check_of"] = spot_check_of
    man = {"manifest_format": MANIFEST_FORMAT, "sha256": None, "defines": defines,
           "written": {"utc": utc_now(), "host": socket.gethostname(),
                       "command": command or "build_manifest"}}
    man["sha256"] = manifest_sha256(man)
    return man


def _miri_rule():
    from minerva_nss.fit.read_photometry import MIRI_RULE
    return MIRI_RULE


def spot_check_tasklist(main, base=None):
    """The spot check's task-list lines (CATALOG ID PRIOR SEED, the spot-check seed) of a main
    manifest: its task list's galaxies that spot_check_ids picks, in task-list order."""
    d = main["defines"]
    spot = d["seed"].get("spot_check")
    if not spot:
        raise ManifestError("this manifest has no spot check (it is one itself)")
    fields = {c["path"]: c["field"] for c in d["catalogs"]}
    rows = read_tasklist(resolve(d["tasklist"]["path"], base))
    return [f"{c} {i} {p} {spot['seed']}" for c, i, p, _ in rows
            if spot_check_value(fields[c], i) < spot["fraction"]]


def build_spot_check(main, tasklist_out, base=None, num_inner_steps=None, run=None,
                     allow_dirty=False, command=None):
    """Write the spot check's task list to tasklist_out (as the job names it, resolved against
    base) and return its manifest: the main manifest's settings at the spot-check seed (and
    num_inner_steps if given), run <run>_seed1, spot_check_of the main manifest's sha256."""
    from minerva_nss.utils import write_atomic
    d = main["defines"]
    lines = spot_check_tasklist(main, base)
    if not lines:
        raise ManifestError("the spot check picks no galaxy of this task list")
    write_atomic(resolve(tasklist_out, base), "\n".join(lines) + "\n")
    sampler = {k: d["sampler"][k] for k in SAMPLER_KEYS}
    sampler["network_precision"] = d["sampler"]["network_precision"]
    if num_inner_steps is not None:
        sampler["num_inner_steps"] = num_inner_steps
    products = {k: d["products"][k] for k in PRODUCT_DEFAULTS}
    spot = d["seed"]["spot_check"]
    return build_manifest(tasklist_out, d["band_set"]["name"], d["results_root"],
                          run=run or f"{d['run']}_seed{spot['seed']}", base=base,
                          sampler=sampler, products=products, seed=spot["seed"],
                          fields={c["path"]: c["field"] for c in d["catalogs"]},
                          allow_dirty=allow_dirty, spot_check_of=main["sha256"],
                          command=command)


def write_manifest(manifest, path):
    """The manifest as JSON, atomically."""
    write_json_atomic(path, manifest)


# ------------------------------------------------------------------ reading and checking
def load(path):
    """The manifest at path, verified: its format and its sha256 (of `defines`). Raises
    ManifestError."""
    try:
        with open(path) as fh:
            man = json.load(fh)
    except (OSError, json.JSONDecodeError) as e:
        raise ManifestError(f"{path}: cannot read the manifest: {e}")
    if not isinstance(man, dict) or man.get("manifest_format") != MANIFEST_FORMAT:
        raise ManifestError(f"{path}: not a manifest of format {MANIFEST_FORMAT} "
                            f"(manifest_format {man.get('manifest_format') if isinstance(man, dict) else None!r})")
    if not isinstance(man.get("defines"), dict):
        raise ManifestError(f"{path}: the manifest has no `defines`")
    h = manifest_sha256(man)
    if h != man.get("sha256"):
        raise ManifestError(f"{path}: `defines` hashes to {h}, not the recorded "
                            f"{man.get('sha256')}: the manifest was edited")
    return man


def manifest_notes(manifest):
    """Warnings that are not refusals: a manifest written from a tree with local changes."""
    c = manifest["defines"]["code"]
    out = []
    if c.get("minerva_nss_dirty"):
        out.append("the manifest was written from a code tree with local changes "
                   "(--allow-dirty): the code commit does not pin the code")
    if c.get("e_fsps") is None:
        out.append(f"the manifest records no E-FSPS commit ({c.get('e_fsps_note')})")
    return out


def check_environment(manifest, e_fsps=True):
    """[reasons] this process's code and environment differ from the manifest's: minerva_nss
    commit (and local changes, unless the manifest was written with them), efsps-photfit
    commit, E-FSPS commit (if e_fsps and the manifest records one), emulator md5, Python and
    library versions, network precision (NSS_EMU_DTYPE)."""
    d = manifest["defines"]
    c = d["code"]
    code, cv = code_record()
    out = []
    if code["minerva_nss"] != c["minerva_nss"]:
        out.append(f"code commit {code['minerva_nss']}, the manifest's {c['minerva_nss']}")
    if cv["dirty"] and not c.get("minerva_nss_dirty"):
        out.append(f"the code has local changes ({(cv.get('modified') or [])[:SHOW]}); the "
                   "manifest was written from a clean checkout")
    if code["efsps_photfit"] != c["efsps_photfit"]:
        out.append(f"efsps-photfit commit {code['efsps_photfit']}, the manifest's "
                   f"{c['efsps_photfit']}")
    if e_fsps and c.get("e_fsps") is not None and code["e_fsps"] != c["e_fsps"]:
        out.append(f"E-FSPS commit {code['e_fsps'] or code.get('e_fsps_note')}, the manifest's "
                   f"{c['e_fsps']}")
    emu = emulator_record()
    if emu != d["emulator"]:
        out.append(f"emulator {emu['file']} md5 {emu['md5']}, the manifest's "
                   f"{d['emulator']['file']} md5 {d['emulator']['md5']}")
    lib = library_versions()
    diff = {k: (lib.get(k), v) for k, v in d["libraries"].items() if lib.get(k) != v}
    diff.update({k: (v, None) for k, v in lib.items() if k not in d["libraries"]})
    if diff:
        out.append("library versions differ (this process, the manifest's): "
                   + ", ".join(f"{k} {a} vs {b}" for k, (a, b) in sorted(diff.items())))
    if network_precision() != d["sampler"]["network_precision"]:
        out.append(f"network precision {network_precision()} (NSS_EMU_DTYPE), the manifest's "
                   f"{d['sampler']['network_precision']}")
    return out


def find_catalog(manifest, path, base=None):
    """The manifest's entry of the catalogue at `path`, or None: its path as the task list
    writes it, the same file (entry path resolved against base, default the current folder),
    or else the only entry with the same file name and size."""
    cats = manifest["defines"]["catalogs"]
    for c in cats:
        if c["path"] == path:
            return c
    real = os.path.realpath(path)
    for c in cats:
        if os.path.realpath(resolve(c["path"], base or os.getcwd())) == real:
            return c
    try:
        size = os.path.getsize(path)
    except OSError:
        return None
    same = [c for c in cats if os.path.basename(c["path"]) == os.path.basename(path)
            and c["size_bytes"] == size]
    return same[0] if len(same) == 1 else None


def check_catalog(manifest, path, deep=False, base=None):
    """[reasons] the catalogue at `path` is not the manifest's: not in it, another size, other
    band columns (filters, dropped, left out) under the manifest's band set, other row count
    (FITS); with deep, another sha256 (~1 s per 500 MB)."""
    c = find_catalog(manifest, path, base)
    if c is None:
        return [f"catalogue {path} is not in the manifest (its catalogues: "
                f"{[x['path'] for x in manifest['defines']['catalogs']]})"]
    real = path if os.path.exists(path) else resolve(c["path"], base)
    if not os.path.exists(real):
        return [f"catalogue {path} not found"]
    out = []
    size = os.path.getsize(real)
    if size != c["size_bytes"]:
        out.append(f"catalogue {path}: {size} bytes, the manifest's {c['size_bytes']}")
    from minerva_nss.fit.read_photometry import catalog_filters
    try:
        filters, dropped, left_out = catalog_filters(real, manifest["defines"]["band_set"]["name"])
    except ValueError as e:
        return out + [f"catalogue {path}: {e}"]
    if (filters, dropped, left_out) != (c["filters"], c["dropped"], c["left_out_by_band_set"]):
        out.append(f"catalogue {path}: its band columns differ from the manifest's "
                   f"(fitted {[f['column'] for f in filters]} vs "
                   f"{[f['column'] for f in c['filters']]}; dropped {sorted(dropped)} vs "
                   f"{sorted(c['dropped'])}; left out {left_out} vs {c['left_out_by_band_set']})")
    if real.lower().endswith((".fits", ".fit", ".fits.gz")):
        from astropy.io import fits
        rows = int(fits.getheader(real, 1)["NAXIS2"])
        if rows != c["rows"]:
            out.append(f"catalogue {path}: {rows} rows, the manifest's {c['rows']}")
    if deep and not out:
        h = file_sha256(real)
        if h != c["sha256"]:
            out.append(f"catalogue {path}: sha256 {h}, the manifest's {c['sha256']}")
    return out


def check_prior(manifest, name, sha256):
    """Reason or None: the fit's prior `name` with content hash `sha256` (its file_sha256) is
    not the manifest's prior of that name."""
    p = manifest["defines"]["priors"].get(name)
    if p is None:
        return (f"prior {name} is not in the manifest (its priors: "
                f"{sorted(manifest['defines']['priors'])})")
    if sha256 != p["sha256"]:
        return (f"prior {name}: its file now hashes to {sha256}, the manifest's {p['sha256']} "
                "(the prior file was edited)")
    return None


def check_prior_files(manifest, root=ROOT_DIR):
    """[reasons] a prior file of the manifest (relative to root) is missing, unreadable or
    hashes differently from the manifest's copy."""
    from minerva_nss.priors import read_prior_file
    out = []
    for name, p in sorted(manifest["defines"]["priors"].items()):
        path = os.path.join(root, p["file"])
        if not os.path.exists(path):
            out.append(f"prior {name}: no file {p['file']}")
            continue
        try:
            h = read_prior_file.load(path).sha256
        except read_prior_file.PriorConfigError as e:
            out.append(f"prior file {p['file']}: {e}")
            continue
        r = check_prior(manifest, name, h)
        if r:
            out.append(r)
    return out


def check_tasklist(manifest, path=None, base=None):
    """[reasons] the task list at `path` (default: the manifest's, resolved against base) is
    not the manifest's: another sha256 or line count, or lines naming a catalogue or prior not
    in the manifest or a seed other than the seed rule's."""
    d = manifest["defines"]
    path = path or resolve(d["tasklist"]["path"], base)
    try:
        h = file_sha256(path)
        rows = read_tasklist(path)
    except (OSError, ManifestError) as e:
        return [f"task list {path}: {e}"]
    out = []
    if h != d["tasklist"]["sha256"]:
        out.append(f"task list {path}: sha256 {h}, the manifest's {d['tasklist']['sha256']}")
    if len(rows) != d["tasklist"]["lines"]:
        out.append(f"task list {path}: {len(rows)} lines, the manifest's {d['tasklist']['lines']}")
    cats = {c["path"] for c in d["catalogs"]}
    seed = d["seed"]["seed"]
    for what, bad in (("a catalogue not in the manifest", [r for r in rows if r[0] not in cats]),
                      ("a prior not in the manifest", [r for r in rows if r[2] not in d["priors"]]),
                      (f"a seed other than the seed rule's {seed}",
                       [r for r in rows if int(r[3]) != seed])):
        if bad:
            out.append(f"task list {path}: {len(bad)} line(s) with {what}: "
                       f"{[' '.join(r) for r in bad[:SHOW]]}")
    return out


def check_selection(manifest, path=None, base=None):
    """[reasons] a task-list id is not in its catalogue or has use_phot != 1 (reads the id and
    use_phot columns of every catalogue)."""
    d = manifest["defines"]
    rows = read_tasklist(path or resolve(d["tasklist"]["path"], base))
    out = []
    for c in d["catalogs"]:
        sel, _ = catalog_selection(resolve(c["path"], base))
        col, eq = c["selection"]["column"], c["selection"]["equals"]
        ids = [r[1] for r in rows if r[0] == c["path"]]
        norm = _id_normaliser()
        bad = [i for i in ids if sel.get(norm(i)) != eq]
        if bad:
            out.append(f"catalogue {c['path']}: {len(bad)} task-list id(s) not in it or with "
                       f"{col} != {eq}: {bad[:SHOW]}")
    return out


def check_fit_record(manifest, record):
    """Reason or None: a finished fit that is not this manifest's. record: a fit JSON summary
    ({"manifest": {"sha256", "run"}, "photometry": {"band_set"}, "prior": {"file_sha256"}}) or a
    shard index entry ({"manifest": sha256, "band_set", "prior_sha256"}; an entry from before
    these keys has no manifest). Refused: no manifest
    (made before manifests or without one), another manifest's sha256, another band set, a
    prior hash that is none of the manifest's priors (missing only for bad_input)."""
    m = record.get("manifest")
    sha = m.get("sha256") if isinstance(m, dict) else m
    if not sha:
        return "made without a manifest"
    if sha != manifest["sha256"]:
        run = m.get("run") if isinstance(m, dict) else None
        return (f"made under manifest {sha}" + (f" (run {run})" if run else "")
                + f", not this run's {manifest['sha256']}")
    want = manifest["defines"]["band_set"]["name"]
    band = record.get("band_set", (record.get("photometry") or {}).get("band_set"))
    if band != want:
        return f"band set {band}, the manifest's {want}"
    pr = record.get("prior")                   # a fit JSON's prior block; an index entry's prior name
    ph = record.get("prior_sha256", pr.get("file_sha256") if isinstance(pr, dict) else None)
    if ph is None:
        bad_input = record.get("status") == "bad_input" or record.get("state") == "BAD_INPUT"
        return None if bad_input else "records no prior hash"
    if ph not in {p["sha256"] for p in manifest["defines"]["priors"].values()}:
        return f"prior hash {ph} is none of the manifest's priors"
    return None


def check_fit_records(manifest, records):
    """[reasons] of check_fit_record over `records` ({name: record}): the run's finished fits,
    as the status tool reads them (fit JSONs or shard index entries)."""
    out = []
    for name, rec in records.items():
        r = check_fit_record(manifest, rec)
        if r:
            out.append(f"{name}: {r}")
    return out


def fit_stem_for(manifest, gid, prior, seed):
    """The base name of a fit's files under this manifest: <id>_<prior>_<band set>_seed<S>."""
    return fit_stem(gid, prior, seed, manifest["defines"]["band_set"]["name"])


# ------------------------------------------------------------------ command line
def _fields(items):
    out = {}
    for it in items or []:
        if "=" not in it:
            raise ManifestError(f"--field {it!r}: want CATALOG=FIELD")
        k, v = it.split("=", 1)
        out[k] = v
    return out


def cmd_write(a, argv):
    command = "python -m minerva_nss.production_run.run_manifest " + " ".join(argv)
    if a.spot_check_of:
        if not a.tasklist_out:
            raise ManifestError("--spot-check-of needs --tasklist-out")
        man = build_spot_check(load(a.spot_check_of), a.tasklist_out, base=a.base,
                               num_inner_steps=a.num_inner_steps, run=a.run,
                               allow_dirty=a.allow_dirty, command=command)
    else:
        missing = [o for o, v in (("--tasklist", a.tasklist), ("--results-root", a.results_root))
                   if v is None]
        if missing:
            raise ManifestError("write needs " + ", ".join(missing))
        sampler = {k: getattr(a, k) for k in SAMPLER_KEYS}
        sampler["network_precision"] = a.network_precision
        products = {"save_draws": a.save_draws, "draws_beta": a.draws_beta,
                    "full_npz": True if a.full_npz else None,
                    "postprocess": False if a.no_postprocess else None,
                    "spectra": False if a.no_spectra else None}
        man = build_manifest(a.tasklist, a.band_set, a.results_root, run=a.run, base=a.base,
                             sampler=sampler, products=products, seed=a.seed,
                             fields=_fields(a.field), allow_dirty=a.allow_dirty,
                             command=command)
    write_manifest(man, a.out)
    d = man["defines"]
    print(f"manifest {a.out}: run {d['run']}, band set {d['band_set']['name']}, seed "
          f"{d['seed']['seed']}, {d['tasklist']['lines']} fits, {len(d['catalogs'])} catalogue(s), "
          f"priors {sorted(d['priors'])}; sha256 {man['sha256']}")
    for n in manifest_notes(man):
        print(f"  note: {n}")
    return 0


def results_folder(manifest, results_root=None, base=None):
    """The run folder of a manifest: RESULTS_ROOT/RUN (results_root: another RESULTS_ROOT, e.g.
    a copy of the results elsewhere), resolved against base."""
    d = manifest["defines"]
    return os.path.join(resolve(results_root or d["results_root"], base), d["run"])


def run_fit_records(manifest, results_root=None, base=None):
    """({name: record}, [shard problems]) of the finished fits in the manifest's run folder
    (pipeline_status.fit_records), or (None, []) if there is no run folder."""
    from minerva_nss.production_run.pipeline_status import fit_records
    res = results_folder(manifest, results_root, base)
    if not os.path.isdir(res):
        return None, []
    return fit_records(res)


def cmd_check(a, fit_records=None):
    """The checks of a manifest against this machine, its files and the run's fit records;
    prints one line per check and RESULT: PASS or FAIL. fit_records: {name: fit JSON summary or
    shard index entry} of the run's finished fits; None: those of its run folder
    (run_fit_records), if it has one."""
    try:
        man = load(a.manifest)
    except ManifestError as e:
        print(f"  [FAIL] manifest: {e}\nRESULT: FAIL")
        return 1
    fails = []

    def report(name, reasons):
        print(f"  [{'FAIL' if reasons else 'PASS'}] {name}" + "".join(f"\n      {r}" for r in reasons))
        if reasons:
            fails.append(name)

    print(f"manifest {a.manifest}: run {man['defines']['run']}, sha256 {man['sha256']}")
    for n in manifest_notes(man):
        print(f"  note: {n}")
    report("code, libraries, emulator, network precision", check_environment(man))
    report("prior files", check_prior_files(man))
    report("task list", check_tasklist(man, a.tasklist, base=a.base))
    for c in man["defines"]["catalogs"]:
        report(f"catalogue {c['path']} (sha256, size, rows, band columns)",
               check_catalog(man, resolve(c["path"], a.base), deep=True, base=a.base))
    try:
        report("selection: every task-list id has use_phot = 1",
               check_selection(man, a.tasklist, base=a.base))
    except (OSError, ManifestError, KeyError) as e:
        report("selection: every task-list id has use_phot = 1", [repr(e)])
    problems = []
    if fit_records is None:
        fit_records, problems = run_fit_records(man, getattr(a, "results_root", None), a.base)
    if fit_records is None:
        print(f"  results: no run folder {results_folder(man, getattr(a, 'results_root', None), a.base)}"
              " (nothing fitted yet)")
    else:
        report(f"results: {len(fit_records)} finished fit(s) made under this manifest",
               check_fit_records(man, fit_records)
               + [f"shard {name}: {what}" for name, what in problems])
    print("RESULT: PASS" if not fails else "RESULT: FAIL " + ", ".join(fails))
    return 0 if not fails else 1


def cmd_settings(a):
    """What the job script takes from the manifest, one value per line (module docstring)."""
    try:
        man = load(a.manifest)
    except ManifestError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    d = man["defines"]
    print("\n".join([d["run"], d["results_root"], d["tasklist"]["path"], d["band_set"]["name"],
                     "1" if d["products"]["spectra"] else "0", man["sha256"]]))
    return 0


def worker_option_refusals(manifest_path, options, spectra):
    """[reasons] the fit workers, given `options` (the job's per-fit options as one string),
    would refuse to start under the manifest (run_fits.apply_manifest: an option the manifest
    fixes otherwise, among others), or options run_fits does not know."""
    import contextlib
    import io
    import shlex
    from minerva_nss.fit import run_fits
    argv = (["--worker", "--queue", "Q", "--pass-dir", "PD", "--worker-id", "check",
             "--manifest", manifest_path] + (["--spec-queue", "QS"] if spectra else [])
            + shlex.split(options or ""))
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            args = run_fits.build_parser().parse_args(argv)
            args.manifest_data = None
            run_fits.apply_manifest(args, run_fits.given_options(argv))
    except SystemExit as e:
        msg = e.code if isinstance(e.code, str) else err.getvalue().strip().splitlines()[-1:]
        return [f"the fit workers' options {options!r}: {msg}"]
    return []


def cmd_check_job(a):
    """The job's start check (module docstring); one line per check, then RESULT: PASS or
    FAIL."""
    from minerva_nss.utils import write_atomic
    try:
        man = load(a.manifest)
    except ManifestError as e:
        print(f"  [FAIL] manifest: {e}\nRESULT: FAIL")
        return 1
    fails = []

    def report(name, reasons):
        print(f"  [{'FAIL' if reasons else 'PASS'}] {name}" + "".join(f"\n      {r}" for r in reasons),
              flush=True)
        if reasons:
            fails.append(name)

    print(f"manifest {a.manifest}: run {man['defines']['run']}, band set "
          f"{man['defines']['band_set']['name']}, sha256 {man['sha256']}")
    for n in manifest_notes(man):
        print(f"  note: {n}")
    report("code, libraries, emulator, network precision" + (", E-FSPS" if a.spectra else ""),
           check_environment(man, e_fsps=bool(a.spectra)))
    report("prior files", check_prior_files(man))
    try:
        stamped = a.stamp is not None and open(a.stamp).read().strip() == man["sha256"]
    except OSError:
        stamped = False
    deep = not stamped
    cat_reasons = []
    for c in man["defines"]["catalogs"]:
        cat_reasons += check_catalog(man, resolve(c["path"], a.base), deep=deep, base=a.base)
    report("catalogues: size, rows, band columns" + (", sha256 (first check of this run)" if deep
                                                       else " (sha256 checked once already)"),
           cat_reasons)
    if deep and not cat_reasons and a.stamp:
        write_atomic(a.stamp, man["sha256"] + "\n", makedirs=True)
    if fails:
        print("  [----] the fit workers' options: not checked (the checks above failed)")
    else:
        report("the fit workers' options (EXTRA included) agree with the manifest",
               worker_option_refusals(a.manifest, a.worker_options, a.spectra))
    print("RESULT: PASS" if not fails else "RESULT: FAIL " + ", ".join(fails))
    return 0 if not fails else 1


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write", help="write a run's manifest (or its spot check's)")
    w.add_argument("--out", required=True, help="the manifest file to write")
    w.add_argument("--tasklist", default=None,
                   help="the task list (CATALOG ID PRIOR SEED), as the job names it")
    w.add_argument("--band-set", choices=BAND_SET_NAMES, default="bb_mb")
    w.add_argument("--results-root", default=None, help="RESULTS_ROOT of the job")
    w.add_argument("--run", default=None,
                   help="the run folder name (default <field>_<band set>; spot check <run>_seed1)")
    w.add_argument("--base", default=None,
                   help="the folder task-list and catalogue paths are relative to (the job's "
                        "nss_test/; default the current folder)")
    w.add_argument("--seed", type=int, default=0, help="the seed rule's seed (default 0)")
    w.add_argument("--field", action="append", metavar="CATALOG=FIELD",
                   help="the field of a catalogue whose file name has none (repeatable)")
    w.add_argument("--allow-dirty", action="store_true",
                   help="allow a code tree with local changes (tests only; recorded)")
    s = w.add_argument_group("sampler settings (default: run_fits.py's defaults)")
    for opt, typ in (("--n-live", int), ("--num-delete", int), ("--num-inner-steps", int),
                     ("--strategy", str), ("--termination", float), ("--n-prior-start", float),
                     ("--keep-discards", int), ("--resample-dropped", int), ("--mass-coord", str),
                     ("--mass-prior", str), ("--max-iterations", int), ("--max-seconds", float)):
        s.add_argument(opt, type=typ, default=None)
    s.add_argument("--network-precision", choices=NETWORK_PRECISIONS, default=None,
                   help="NSS_EMU_DTYPE of the fits (default float64)")
    q = w.add_argument_group("products (default: save_draws 2000, draws_beta 0.7, no full .npz, "
                             "postprocessing and spectra)")
    q.add_argument("--save-draws", type=int, default=None)
    q.add_argument("--draws-beta", type=float, default=None)
    q.add_argument("--full-npz", action="store_true")
    q.add_argument("--no-postprocess", action="store_true")
    q.add_argument("--no-spectra", action="store_true")
    k = w.add_argument_group("spot check")
    k.add_argument("--spot-check-of", default=None, metavar="MAIN_MANIFEST",
                   help="write the spot check of this run: its task list (--tasklist-out) and its "
                        "manifest (seed 1, run <run>_seed1)")
    k.add_argument("--tasklist-out", default=None, help="the spot check's task list to write")
    c = sub.add_parser("check", help="check a manifest against this machine, its files and its "
                                     "run folder's results")
    c.add_argument("--manifest", required=True)
    c.add_argument("--base", default=None,
                   help="the folder task-list and catalogue paths are relative to")
    c.add_argument("--tasklist", default=None,
                   help="the task list to check (default: the manifest's, under --base)")
    c.add_argument("--results-root", default=None,
                   help="where the run folder is (default: the manifest's results_root)")
    j = c.add_argument_group("the job's start check (blanca/tasklist_layout.sbatch)")
    j.add_argument("--job", action="store_true",
                   help="only the job's start check: environment, prior files, catalogues, the "
                        "fit workers' options")
    j.add_argument("--stamp", default=None,
                   help="--job: the run's stamp file; the catalogues' sha256 is checked only while "
                        "it does not hold the manifest's sha256, and it is written once that passes")
    j.add_argument("--worker-options", default="",
                   help="--job: the fit workers' per-fit options, as one string; give it as "
                        "--worker-options=\"...\", since the string starts with --")
    j.add_argument("--spectra", type=int, default=1,
                   help="--job: 1 if the job makes spectra (the E-FSPS commit is checked, the "
                        "workers queue spectra)")
    t = sub.add_parser("settings", help="the job script's values from a manifest, one per line")
    t.add_argument("--manifest", required=True)
    return p


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    a = build_parser().parse_args(argv)
    if a.cmd == "settings":
        return cmd_settings(a)
    if a.cmd == "check":
        return cmd_check_job(a) if a.job else cmd_check(a)
    try:
        return cmd_write(a, argv)
    except ManifestError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
