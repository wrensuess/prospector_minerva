"""Small helpers that several run files share. Standard library and numpy only (no JAX, no
efsps), so pipeline_status.py and shards.py can use them on a login node.

  PACKAGE_DIR, ROOT_DIR, DATA_DIR, PRIOR_FILES_DIR   where this package and its files are
  prior_file_name, prior_name       a prior's file name (priors_<name>.toml) from its name, and back
  EFSPS_PARENT, add_efsps_to_path   where efsps-photfit is, and making it importable
  weighted_percentiles, weighted_quantiles, kish_ess, WEIGHT_KEEP   posterior summaries
  store_log_columns                 the parameters the stored posterior quantises in log10
  wavelength_sha1, spectrum_wavelength   the spectra's wavelength grid: its key, and the grid from DATA_DIR
  SPEC_PERCENTS                     the spectra's percentiles over the draws
  write_atomic, retry               crash-safe writes and reads that tolerate a flaky filesystem
  git, git_commit                   commit look-up of a checkout
  BAND_SET_NAMES                    the band sets a fit can use (read_photometry.py defines them)
  EMULATOR_PATH                     the emulator file the fits load
  fit_tag, fit_stem, parse_stem     the <id>_<prior>_<band set>_seed<S> name of one fit's files
  unfinished_stems                  the fits of a running pass that have not ended
"""
import glob
import os
import re
import subprocess
import sys
import time

import numpy as np

# ------------------------------------------------------------------ this package
#: the package folder (minerva_nss/)
PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
#: the folder that holds the package: the repository, or nss_test/ of an unpacked Blanca bundle;
#: commands run from here
ROOT_DIR = os.path.dirname(PACKAGE_DIR)
#: the data files the run code reads (the UNCOVER test catalogue, the two .npz tables)
DATA_DIR = os.path.join(PACKAGE_DIR, "data")
#: the prior files (priors_<name>.toml)
PRIOR_FILES_DIR = os.path.join(PACKAGE_DIR, "prior_files")
#: the start of every prior file's name: the prior's name is the rest of the file name
PRIOR_FILE_PREFIX = "priors_"


def prior_file_name(name):
    """The file name of the prior `name` (a task list's PRIOR): priors_<name>.toml."""
    return f"{PRIOR_FILE_PREFIX}{name}.toml"


def prior_name(path):
    """The name of the prior in the file at `path`: the file name without .toml and without a
    leading priors_ (a file name without that start keeps it all)."""
    stem = os.path.basename(path)
    stem = stem[:-len(".toml")] if stem.endswith(".toml") else stem
    return stem[len(PRIOR_FILE_PREFIX):] if stem.startswith(PRIOR_FILE_PREFIX) else stem

# ------------------------------------------------------------------ efsps-photfit
#: the folder holding the efsps_photfit package (a clone of efsps-photfit)
EFSPS_PARENT = os.environ.get("EFSPS_PARENT", "/Users/wren/Projects/MINERVA/efsps-photfit")
#: the emulator file every fit loads (its md5 is recorded with each fit and in a run config)
EMULATOR_PATH = os.path.join(EFSPS_PARENT, "efsps_photfit/data/v4_n22000000_w256_d5_s0_parrot.npy")


def add_efsps_to_path():
    """Make efsps_photfit importable (EFSPS_PARENT first on sys.path)."""
    if EFSPS_PARENT not in sys.path:
        sys.path.insert(0, EFSPS_PARENT)


# ------------------------------------------------------------------ posterior summaries
#: samples with weight <= WEIGHT_KEEP x the largest weight are left out of a fit's summary
WEIGHT_KEEP = 1e-8


def weighted_percentiles(x, w, percents):
    """Weighted percentiles along axis 0, efsps-photfit's convention (fit.weighted_quantiles):
    the cumulative weight at each sorted point's midpoint, linear interpolation, held at the
    ends. Tied values are ordered by weight, largest first: the result depends only on the
    (value, weight) pairs, not on their order, and a value many samples share (e.g. SFR = 0
    beyond the oldest age bin) holds its percentiles up to nearly its whole weight.
    x (N,) -> (P,); x (N, M...) -> (M..., P). Non-finite values are left out per column; a
    column with none finite gives NaN."""
    x = np.asarray(x, float)
    one = x.ndim == 1
    x2 = x[:, None] if one else x.reshape(x.shape[0], -1)
    q = np.asarray(percents, float) / 100.0
    out = np.full((x2.shape[1], q.size), np.nan)
    w = np.asarray(w, float)
    for j in range(x2.shape[1]):
        col = x2[:, j]
        ok = np.isfinite(col)
        if not ok.any():
            continue
        o = np.lexsort((-w[ok], col[ok]))
        xs, ws = col[ok][o], w[ok][o]
        c = np.cumsum(ws)
        c = (c - 0.5 * ws) / c[-1]
        out[j] = np.interp(q, c, xs)
    if one:
        return out[0]
    return out.reshape(x.shape[1:] + (q.size,))


def weighted_quantiles(x, w, qs=(0.16, 0.5, 0.84)):
    """weighted_percentiles of a 1-D x, with qs as fractions; a list of floats."""
    return [float(v) for v in weighted_percentiles(np.ravel(x), np.ravel(w), np.asarray(qs) * 100.0)]


def kish_ess(w):
    """Kish's effective sample size (sum w)^2 / sum w^2; 0 for no positive weight."""
    w = np.asarray(w, float)
    s = w.sum()
    return float(s * s / np.sum(w * w)) if s > 0 else 0.0


#: the percentiles of the spectra over the draws (generate_spectra.py, make_catalog.py): 1 and 2 sigma
SPEC_PERCENTS = np.array([15.9, 50, 84.1])


def wavelength_sha1(wave):
    """sha1 of a spectrum wavelength grid (float64 bytes): the key of the grid's data files
    (restframe_filters_<grid>.npz, spectrum_wavelength_<grid>.npz) and of the per-galaxy
    files' attrs wavelength_sha1."""
    import hashlib
    return hashlib.sha1(np.ascontiguousarray(np.asarray(wave, float)).tobytes()).hexdigest()


def spectrum_wavelength(sha1):
    """The stored spectra's observed-frame wavelength grid (A, float64; bin centres) whose
    wavelength_sha1 is sha1, from DATA_DIR/spectrum_wavelength_*.npz
    (make_inputs/make_spectrum_wavelength.py)."""
    for c in sorted(glob.glob(os.path.join(DATA_DIR, "spectrum_wavelength_*.npz"))):
        d = np.load(c)
        if str(d["wave_sha1"]) == sha1:
            return np.asarray(d["wavelength"], float)
    raise FileNotFoundError(f"no spectrum_wavelength_*.npz in {DATA_DIR} for grid sha1 {sha1}; "
                            "make one with make_inputs/make_spectrum_wavelength.py")


def store_log_columns(cfg, free):
    """The free parameters whose prior is log-scaled (cfg: a read_prior_file.PriorFile): the
    stored posterior quantises them in log10 (run_fits.py, postprocess.py). Imports the prior
    module when called."""
    from minerva_nss.priors.read_prior_file import LOG_KINDS
    return [n for n in free if n in cfg.params and cfg.params[n].status == "free"
            and cfg.params[n].prior in LOG_KINDS]


# ------------------------------------------------------------------ files
def write_atomic(path, data, makedirs=False, fsync=True):
    """bytes or str -> path, crash-safe: a temporary file next to it (<path>.tmp.<pid>), fsync,
    then rename, so readers see the old file or the new one, never a partial one. fsync=False
    for scratch copies that need not survive a crash of the machine (node-local mirrors)."""
    if makedirs:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    try:
        with open(tmp, "wb" if isinstance(data, (bytes, bytearray, memoryview)) else "w") as fh:
            fh.write(data)
            if fsync:
                fh.flush()
                os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def retry(fn, waits):
    """fn(), tried again after each wait (s) in waits while it raises OSError (a transient error
    of a network filesystem); the last error is raised. FileNotFoundError is not retried: a
    missing file is an answer, not a failure."""
    err = None
    for w in (0.0,) + tuple(waits):
        if w:
            time.sleep(w)
        try:
            return fn()
        except FileNotFoundError:
            raise
        except OSError as e:
            err = e
    raise err


# ------------------------------------------------------------------ git
def git(path, *cmd):
    """stdout of `git -C path cmd`, or None if git fails (not a checkout, no git)."""
    try:
        r = subprocess.run(["git", "-C", path, *cmd], capture_output=True, text=True, timeout=20)
    except Exception:
        return None
    return r.stdout if r.returncode == 0 else None


def git_commit(path):
    """The commit checked out at path, or None if path is not a git checkout."""
    out = git(path, "rev-parse", "HEAD")
    return out.strip() if out else None


# ------------------------------------------------------------------ fit names
#: the band sets (read_photometry.BAND_SETS says which bands each fits), shortest first
BAND_SET_NAMES = ("bb", "bb_mb", "bb_mb_miri")
#: <id>_<prior tag>_seed<S>: the id has no "_" in it; the prior tag may, and ends in
#: _<band set> for a fit made with one
STEM_RE = re.compile(r"^(?P<id>[^_]+)_(?P<prior>.+)_seed(?P<seed>-?\d+)$")


def split_band_set(prior_tag):
    """(prior, band set) of the part of a fit's name between id and seed: a trailing
    _bb, _bb_mb or _bb_mb_miri is the band set; (prior_tag, None) if there is none."""
    for b in sorted(BAND_SET_NAMES, key=len, reverse=True):
        if prior_tag.endswith("_" + b) and len(prior_tag) > len(b) + 1:
            return prior_tag[:-len(b) - 1], b
    return prior_tag, None


def fit_tag(prior, seed, band_set=None):
    """The part of a fit's name after its id: <prior>_<band set>_seed<seed>, or
    <prior>_seed<seed> without a band set. A prior name ending in a band set's name is refused
    (ValueError): names would be ambiguous."""
    if split_band_set(prior)[1] is not None:
        raise ValueError(f"prior name {prior!r} ends in a band set's name "
                         f"({', '.join('_' + b for b in BAND_SET_NAMES)}): fit names would be "
                         "ambiguous; rename the prior file")
    if band_set is not None and band_set not in BAND_SET_NAMES:
        raise ValueError(f"unknown band set {band_set!r}: one of {', '.join(BAND_SET_NAMES)}")
    return f"{prior}_{band_set}_seed{seed}" if band_set else f"{prior}_seed{seed}"


def fit_stem(obj_id, prior, seed, band_set=None):
    """The base name of one fit's files: <id>_<prior>_<band set>_seed<seed>, or
    <id>_<prior>_seed<seed> without a band set (fits made before band sets). See fit_tag."""
    return f"{obj_id}_{fit_tag(prior, seed, band_set)}"


def parse_stem(stem):
    """(id, prior, seed, band set) of a fit's base name (band set None for a name without one),
    or None if it is not one."""
    m = STEM_RE.match(stem)
    if not m:
        return None
    prior, band_set = split_band_set(m.group("prior"))
    return m.group("id"), prior, int(m.group("seed")), band_set


# ------------------------------------------------------------------ a pass of the job script
def unfinished_stems(pass_dir, lists=("w.fit", "w.post")):
    """The fits named in a pass folder's task lists (w.fit, w.post: lines CATALOG ID PRIOR SEED
    BANDSET, or CATALOG ID PRIOR SEED for fits named without a band set) that have not ended:
    no <stem>.rc and no <stem>.skip in the pass folder. A missing list counts as empty."""
    out = set()
    for k in lists:
        try:
            with open(os.path.join(pass_dir, k)) as fh:
                rows = [line.split() for line in fh]
        except FileNotFoundError:
            continue
        for f in rows:
            if len(f) in (4, 5):
                s = fit_stem(f[1], f[2], f[3], f[4] if len(f) == 5 else None)
                if not (os.path.exists(os.path.join(pass_dir, s + ".rc")) or
                        os.path.exists(os.path.join(pass_dir, s + ".skip"))):
                    out.add(s)
    return out
