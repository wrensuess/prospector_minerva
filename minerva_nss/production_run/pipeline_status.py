"""Where each fit of a task list stands and what still has to run (task-list job restarts).

Run by blanca/tasklist_layout.sbatch before and after each stage, and by hand to check a run.
Each task-list line CATALOG ID PRIOR SEED (PRIOR names minerva_nss/prior_files/<PRIOR>.toml) is one fit, with stem
<PRIOR>/<ID>_<PRIOR>_<BANDSET>_seed<SEED> under a run manifest (BANDSET: the manifest's band set),
or <PRIOR>/<ID>_<PRIOR>_seed<SEED> for a run made before manifests, under RES =
<RESULTS_ROOT>/<RUN> (default <root>/results/<RUN>).

The run manifest (run_manifest.py): --manifest FILE; by hand without it, the run folder's own
RES/manifest.json if there is one (the job script copies it there), else none (an older run: the
names without a band set, and none of the refusals below). Under a manifest the run is refused
(exit 19, everything refused listed) if: the task list is not the manifest's (another sha256 or
line count, or a line naming a catalogue or prior the manifest does not have, or another seed than
its seed rule's); a prior file's content now hashes differently from the manifest's copy; the run
folder holds another manifest; or a finished fit (an index entry or a json on disk, under its own
name, another band set's name or a name without a band set) was made under another manifest or
none, or with another prior hash or band set: state OTHER_MANIFEST. In a job (--local) the task
list and prior files are checked by --prepare (the element's start); the job script stops the
element (exit 9) on exit 19.

Where results are. Each array element packs its finished fits into one shard (shards.py),
RES/shards/<first>-<last>.tar plus its index <first>-<last>.idx.json; a packed fit is DONE,
BAD_INPUT, or SPEC (packed before its spectra) from its index entry alone. A fit in no shard is
judged from its files in RES/<PRIOR>/ (the layout of runs written without shards). By hand, every
shard index is read (--verify also reads every member and checks its crc32); a fit finished on a
node's local disk but not packed yet shows as FIT. In a job (--local DIR, the element's node-local
folder) the per-fit files are under DIR/res/<PRIOR>/, and only --prepare (job start: repair the
shard, copy its index, note fits finished elsewhere) and --pack (append finished fits to the shard)
touch the shared filesystem. Failure counts are in RES/.state/<stem>.json, so they survive
requeues (mirrored in DIR/state/ in a job).

States, from the files alone (nothing a killed process could leave half written is trusted):
  FIT       no fitted json (missing, truncated, unreadable, or "status" timed_out / capped /
            nonfinite), or a fitted json with neither a valid _post.h5 nor a readable full .npz:
            (re)run the fit (run_fits.py postprocesses at its end and writes the json LAST).
  POST      fitted json, no valid _post.h5, a readable full .npz (run_fits.py keeps it when its
            own postprocessing fails): rerun postprocess.py on it.
  SPEC      fitted json and valid _post.h5, spectra wanted but missing (generate_spectra.py).
  DONE      everything there.
  BAD_INPUT json "status": "bad_input" (nothing to fit: id not in the catalogue, no usable band).
            Final: never retried, never a failure. Delete the json to retry it.
  GAVE_UP   the stage already failed --max-fails times.
  PACK      job mode only: finished on local disk, not in the shard yet.
  OTHER_MANIFEST  under a manifest: finished, but made under another manifest or none (see above).
            Never counted done and never refitted: a run's results all come from one manifest;
            start a new RUN, or delete those results.
A json is fitted if it has "status": "ok" and a "logZ", or no "status", a "logZ" and no
"timed_out": true.

A _post.h5 is valid if it has postprocess.py's FORMAT_VERSION (an older one is redone), every
object can be visited and every dataset's last element read, datasets that cannot end in zero do
not (a truncated or zero-filled file can still open), shapes agree with each other and with the
fit summary stored in it, and its logZ is the json's (else json and _post.h5 come from different
fits). Spectra are done when its "spectra" attribute starts with generate_spectra.DONE and the
spectra datasets pass the same checks. An unreadable file is read again a few times, then counted
as damaged. Each look inside runs in a forked child killed after H5_TIMEOUT s, because a damaged
file can make the HDF5 library hang or crash.

Failures (--record-failures, after each pass). A fit or postprocessing rerun is charged only on
evidence that it ended without its output: its exit-code file <rc-dir>/<stem>.rc exists and it is
still undone, or its json says timed_out / capped / nonfinite. The .rc is written when the fit
ends by its worker (run_fits.py --worker), or by the worker's job line if the worker died; for a
postprocessing rerun, by its task line. No .rc means killed with the job (preemption, requeue,
mpirun's death) or never taken from the fit queue <rc-dir>/fitq: never a failure. A spectra galaxy
is charged only if its process ended (list.rc) after starting it (list.started, written by
generate_spectra.py --progress) and it has no spectra. Circuit breaker, exit 12 with nothing
recorded and the logs' first error lines printed: among the fits (galaxies) that ended in this
pass and had not failed before, at least --breaker-min and at least --breaker-frac failed; or
every fit worker (<rc-dir>/workers, <name>.rc, <name>.claimed) or spectra process that ended
failed before starting any fit (galaxy). Then the node or the setup is at fault, not the galaxies.

Read-only by default. --clean (job script only, between passes, holding the element's lock) also
removes temporary files of killed processes, keeps the log of a fit about to be redone as
.log.prev<k>, and removes the json, _post.h5, .npz and _draws.npz of every fit to be refitted (and
the invalid _post.h5 of a postprocessing rerun), so a fit killed later cannot leave an old json
next to a new _post.h5.

    # what the job script runs before each stage; writes PREFIX.fit / PREFIX.post (task-list
    # lines) or PREFIX.spec.<k> (lists of _post.h5 paths, NSPEC chunks)
    python -m minerva_nss.production_run.pipeline_status --root R --run RUN --tasklist T --first 1 --last 200 --write PREFIX --stage fits --clean
    python -m minerva_nss.production_run.pipeline_status ... --write PREFIX --stage spectra --nspec 10 --clean
    # after a pass: judge what was scheduled (exit codes in --rc-dir, default: the lists' folder)
    python -m minerva_nss.production_run.pipeline_status ... --record-failures fits PREFIX.fit PREFIX.post
    python -m minerva_nss.production_run.pipeline_status ... --record-failures spectra PREFIX.spec.0 PREFIX.spec.1 ...
    # by hand: the state of a whole run (no --first/--last: every line); read-only
    python -m minerva_nss.production_run.pipeline_status --root R --run RUN --tasklist T [--results-root D] [--manifest M] [--spectra 0] [--list] [--verify]
    # in the job script (tasklist_layout.sbatch), on the element's node-local folder L:
    python -m minerva_nss.production_run.pipeline_status ... --manifest L/manifest.json --first F --last G --local L --job-ref J --prepare
    python -m minerva_nss.production_run.pipeline_status ... --manifest L/manifest.json --first F --last G --local L --job-ref J --pack [--lock-wait S]
The work lists' lines (PREFIX.fit, PREFIX.post) are CATALOG ID PRIOR SEED BANDSET under a manifest,
CATALOG ID PRIOR SEED without one.

Exit status (chosen not to collide with Python's 1 = uncaught exception and 2 = usage error):
   0  every fit DONE or BAD_INPUT (--record-failures: failures recorded normally)
  10  work left that will be retried (FIT / POST / SPEC, or PACK in a job)
  11  nothing left to retry, but some fits GAVE_UP (listed)
  12  --record-failures only: circuit breaker tripped, nothing recorded
  13  the task list has a malformed line (line number printed)
  14  --pack: the append failed (nothing committed; the next pack retries)
  15  --pack: another packer of the element still running after --lock-wait s (skipped)
  16  --pack: the shard was changed by another job since this element last committed (nothing
      written; the job script requeues the element, whose next start repairs and re-reads it)
  17  --prepare: the shared filesystem keeps failing reads (nothing changed; requeue)
  18  --prepare: another shard of the run overlaps this element's lines (CHUNK changed in a run)
  19  the run is refused under its manifest (listed; see above): an unusable manifest, a task list
      or prior file that is not the manifest's, another manifest in the run folder, or fits in
      state OTHER_MANIFEST
Imports h5py, shards.py and run_manifest.py (no jax; efsps only to hash prior files under a
manifest), so it starts fast.
"""
import argparse
import ast
import json
import os
import re
import sys
import time
import zipfile

from minerva_nss.production_run import run_manifest as RM
from minerva_nss.production_run import shards as SH
from minerva_nss.utils import (BAND_SET_NAMES, PACKAGE_DIR, fit_stem, parse_stem, retry,
                               unfinished_stems, write_atomic)

EXIT_DONE, EXIT_WORK_LEFT, EXIT_GAVE_UP, EXIT_BREAKER, EXIT_BAD_TASKLIST = 0, 10, 11, 12, 13
EXIT_PACK_FAILED, EXIT_PACK_BUSY = 14, 15
EXIT_PACK_CONFLICT, EXIT_SHARED_IO, EXIT_OVERLAP, EXIT_MANIFEST = 16, 17, 18, 19
#: a run folder's own copy of its manifest (the job script writes it)
MANIFEST_NAME = "manifest.json"
#: Run(manifest=AUTO): by hand, the run folder's own manifest if it has one; in a job, none
AUTO = "auto"
#: refused fits and reasons printed, at most
SHOW_REFUSED = 20
FAILED_STATUSES = ("timed_out", "capped", "nonfinite")
READ_WAITS = (0.5, 1.0, 2.0)          # seconds between read attempts of a present file
H5_TIMEOUT = 60.0                     # s for one look inside a _post.h5 (a damaged file can hang HDF5)
TMP_RE = re.compile(r"^(?P<base>.+?)(?:\.json\.tmp\.|_post\.h5\.tmp\.|_post\.h5\.spectra_tmp\.)\d+$")
ERR_RE = re.compile(r"error|exception|traceback|killed|no such file|denied|no space|"
                    r"cannot|failed|abort|segmentation|memory|terminated", re.I)


def _const(path, name):
    """A module-level constant read from the source, so this script needs no efsps/jax imports."""
    m = re.search(rf"^{name}\s*=\s*(.+?)\s*(#.*)?$", open(path).read(), re.M)
    return ast.literal_eval(m.group(1))                         # a literal: int or str


FORMAT_VERSION = _const(os.path.join(PACKAGE_DIR, "products", "postprocess.py"), "FORMAT_VERSION")
N_DRAWS = _const(os.path.join(PACKAGE_DIR, "products", "postprocess.py"), "N_DRAWS")
SPECTRA_DONE = _const(os.path.join(PACKAGE_DIR, "products", "generate_spectra.py"), "DONE")


class TaskListError(Exception):
    pass


# ------------------------------------------------------------------------- reading with retries
def _read_raw(path, waits=READ_WAITS):
    """The file's bytes; None if it does not exist; raises OSError if it exists but stays
    unreadable after len(waits) retries (a transient error on a network filesystem gets time)."""
    def rd():
        with open(path, "rb") as fh:
            return fh.read()
    try:
        return retry(rd, waits)
    except FileNotFoundError:
        return None


def json_info(path, waits=READ_WAITS):
    """(kind, detail, data): kind 'absent', 'unreadable', 'invalid', 'ok' (fitted), 'bad_input'
    (detail = reason) or 'failed' (detail = the status: timed_out / capped / nonfinite / ...)."""
    try:
        raw = _read_raw(path, waits)
    except OSError as e:
        return "unreadable", f"json unreadable: {e!r}", None
    if raw is None:
        return "absent", "", None
    return json_kind(raw)


def json_kind(raw):
    """json_info's (kind, detail, data) from the file's bytes."""
    try:
        s = json.loads(raw)
    except ValueError as e:
        return "invalid", f"json invalid ({e.__class__.__name__}: truncated or corrupt)", None
    if not isinstance(s, dict):
        return "invalid", "json is not an object", None
    st = s.get("status")
    if st is None:                                     # no status key: judged by logZ / timed_out
        if "logZ" not in s:
            return "invalid", "json has neither status nor logZ", s
        if s.get("timed_out") is True:
            return "failed", "timed_out", s
        return "ok", "", s
    if st == "ok":
        return ("ok", "", s) if "logZ" in s else ("invalid", "status ok but no logZ", s)
    if st == "bad_input":
        return "bad_input", str(s.get("reason", "no reason given")), s
    return "failed", str(st), s


def _h5_checks(f, js):
    """Raises ValueError (with the reason) if the open _post.h5 is not a complete, consistent file.
    Returns 'post' or 'spectra'."""
    import h5py
    if int(f.attrs.get("format_version", -1)) != FORMAT_VERSION:
        raise _OldFormat(f"format_version {f.attrs.get('format_version')} != {FORMAT_VERSION}")
    for g in ("posterior", "draws", "percentiles", "bestfit", "obs", "fit"):
        if g not in f:
            raise ValueError(f"no {g} group")
    dsets = {}

    def visit(name, obj):                              # touches every object header
        if isinstance(obj, h5py.Dataset):
            dsets[name] = obj.shape
            obj[tuple(s - 1 for s in obj.shape)] if obj.size else None   # last element: data there
    f.visititems(visit)
    # datasets whose last value is never 0 in a valid file: a zero-filled region (a file cut
    # short and padded, or blocks that never reached the disk) reads as 0 without any HDF5
    # error. They lie throughout the file (posterior/ early, draws/rows, obs/err late).
    for k, ok in (("posterior/logl", lambda v: v == v and v != 0),
                  ("posterior/loglike", lambda v: v == v and v != 0),
                  ("draws/rows", lambda v: v > 0),
                  ("obs/err", lambda v: v != v or v > 0),
                  ("bestfit/model_flux", lambda v: v != 0), ("model_flux_percentiles", lambda v: v != 0),
                  ("spectra/bestfit", lambda v: v != 0),
                  ("draws/rest_mags", lambda v: v != 0)):
        if k in dsets and dsets[k] and not ok(float(f[k][tuple(s - 1 for s in dsets[k])])):
            raise ValueError(f"{k} ends in an impossible value (zero-filled or cut short)")
    names = json.loads(f["bestfit"].attrs["names"])
    if f["bestfit/theta"].shape != (len(names),):
        raise ValueError("bestfit/theta does not match its names")
    if dsets.get("draws/rows") != (N_DRAWS,):
        raise ValueError(f"draws/rows shape {dsets.get('draws/rows')} != ({N_DRAWS},)")
    ns = dsets.get("posterior/q", (0, 0))
    if ns[1:] != (len(names),) or json.loads(f["posterior"].attrs["names"]) != names:
        raise ValueError("the stored posterior's columns do not match bestfit's names")
    for k in ("posterior/logl", "posterior/logw", "posterior/loglike"):
        if dsets.get(k) != ns[:1]:
            raise ValueError(f"{k} shape {dsets.get(k)} does not match {ns[0]} stored rows")
    if dsets.get("posterior/derived_q", (None,))[0] != ns[0]:
        raise ValueError("posterior/derived_q missing or not one row per stored row")
    if int(f["draws/rows"][()].max()) >= ns[0]:
        raise ValueError("draws/rows points past the stored posterior")
    nb = dsets["obs/bands"][0]
    for k in ("obs/valid", "obs/flux", "obs/err", "bestfit/model_flux", "model_flux_percentiles"):
        if dsets.get(k, (None,))[0] != nb:
            raise ValueError(f"{k} shape {dsets.get(k)} does not match {nb} bands")
    npc = len(f.attrs["percents"])
    bad = [n for n, s in dsets.items() if n.startswith("percentiles/") and not n.endswith("_map")
           and (not s or s[-1] != npc)]                  # *_map: the best fit's values (generate_spectra)
    if bad:
        raise ValueError(f"percentiles without {npc} columns: {bad[:3]}")
    s = json.loads(f["fit"].attrs["summary_json"])
    if int(s.get("n_bands_used", -1)) != int(f["obs/valid"][()].sum()):
        raise ValueError("number of valid bands differs from the fit summary")
    lz = float(f.attrs["logZ"])
    if not _same(lz, s.get("logZ")):
        raise ValueError("logZ differs from the fit summary inside the file")
    if js is not None and "logZ" in js and not _same(lz, js.get("logZ")):
        raise ValueError("logZ differs from the fit's json (json and _post.h5 from different fits)")
    if not str(f.attrs.get("spectra", "")).startswith(SPECTRA_DONE):
        return "post"
    nw = dsets.get("spectra/bestfit", (None,))[0]
    nps = len(f["spectra/percentiles"].attrs.get("percents", ())) if "spectra/percentiles" in f else -1
    if nw is None or "wavelength_sha1" not in f["spectra"].attrs or dsets.get("spectra/percentiles") != (nw, nps) \
            or dsets.get("draws/rest_mags", (None,))[0] != N_DRAWS:
        raise ValueError("spectra marked done but their datasets are missing or the wrong shape")
    return "spectra"


class _OldFormat(Exception):
    pass


def _same(a, b):
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return False
    return a == b or abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


def _h5_check_once(path, js):
    """(state, detail) from one look inside the file: run in a child process (os.fork) that is
    killed after H5_TIMEOUT s, because the HDF5 library can loop forever (or crash) on a damaged
    file (e.g. h5py hangs reading an attribute of a _post.h5 whose last 1% is zero-filled).
    The child sends [state, detail] back as JSON through a pipe; no data means it crashed."""
    import select
    import signal
    import h5py                                        # imported once here, inherited by each child
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:                                       # child: never returns
        try:
            os.close(r)
            try:
                with h5py.File(path, "r") as f:
                    res = [_h5_checks(f, js), ""]
            except _OldFormat as e:
                res = ["old_format", str(e)]
            except FileNotFoundError:
                res = [None, ""]
            except Exception as e:                     # bad content, or a transient read error
                res = ["error", f"{e.__class__.__name__}: {e}"]
            os.write(w, json.dumps(res).encode())
        finally:
            os._exit(0)
    os.close(w)
    data, t_end = b"", time.time() + H5_TIMEOUT
    try:
        while True:
            left = t_end - time.time()
            if left <= 0 or not select.select([r], [], [], left)[0]:
                os.kill(pid, signal.SIGKILL)
                return "hung", f"reading it took more than {H5_TIMEOUT:g} s (HDF5 stuck on a damaged file)"
            chunk = os.read(r, 65536)
            if not chunk:
                break
            data += chunk
    finally:
        os.close(r)
        os.waitpid(pid, 0)
    if not data:
        return "error", "the HDF5 reader crashed on it"
    st, det = json.loads(data)
    return st, det


def post_info(path, js=None, waits=READ_WAITS):
    """(state, detail): state None (absent), 'old_format', 'damaged' (detail: why; includes a file
    that stays unreadable, or that hangs or crashes the HDF5 library), 'post' (valid, no spectra)
    or 'spectra'. js: the fit's json data."""
    err = None
    for attempt, w in enumerate((0.0,) + tuple(waits[-1:])):   # the content check: two attempts
        if w:
            time.sleep(w)
        try:
            raw = _read_raw(path, waits)
        except OSError as e:
            return "damaged", f"_post.h5 unreadable ({e!r}) after {len(waits)} retries"
        if raw is None:
            return None, ""
        st, det = _h5_check_once(path, js)
        if st == "hung":
            return "damaged", f"_post.h5 damaged: {det}"
        if st != "error":
            return st, det
        err = det                                      # bad content, or a transient error: again
    return "damaged", f"_post.h5 damaged: {err}"


def post_state(path, js=None):
    """post_info reduced to None (absent or not usable), 'post' or 'spectra'."""
    st, _ = post_info(path, js)
    return st if st in ("post", "spectra") else None


def npz_ok(path):
    """A readable full sample file (zip intact, the arrays postprocess.py needs)."""
    try:
        with zipfile.ZipFile(path) as z:
            names = set(z.namelist())
            return {"theta.npy", "w.npy", "names.npy"} <= names and z.testzip() is None
    except (OSError, zipfile.BadZipFile, ValueError):
        return False


# ------------------------------------------------------------------------- the run
def read_tasklist(path, first=None, last=None):
    """Non-blank lines first..last (1-based, inclusive, counted over non-blank lines), each
    checked: CATALOG ID PRIOR SEED. Raises TaskListError naming the file line."""
    rows = []
    a = first or 1
    n = 0
    with open(path) as fh:                     # read only up to line `last`, keep only a..last
        for lineno, l in enumerate(fh, 1):
            if l.strip():
                n += 1
                if n >= a:
                    rows.append((lineno, l.split()))
                if last is not None and n >= last:
                    break
    for lineno, f in rows:
        if len(f) != 4:
            raise TaskListError(f"{path} line {lineno}: expected 4 fields (CATALOG ID PRIOR SEED), "
                                f"got {len(f)}: {' '.join(f)!r}")
        if not re.fullmatch(r"-?\d+", f[3]) or "/" in f[1] or "/" in f[2]:
            raise TaskListError(f"{path} line {lineno}: SEED must be an integer and ID, PRIOR "
                                f"plain names: {' '.join(f)!r}")
    return [f for _, f in rows]


class Fit:
    __slots__ = ("line", "stem", "state", "stage", "notes", "reason", "where", "pack_as",
                 "spectra", "logz", "record")

    def __init__(self, line, stem):
        self.line, self.stem, self.state, self.stage, self.notes, self.reason = line, stem, None, None, [], ""
        self.where, self.pack_as, self.spectra, self.logz = "files", None, False, None
        self.record = {}                               # shards.fit_record of its json, once read


class Run:
    """A task list's fits and where each stands.

    By hand (local=None): every shard index of the run is read (RES/shards; only the shards
    whose line range overlaps --first/--last if given), then, for fits in no shard, the per-file
    layout RES/<PRIOR>/ (one listing per folder).
    In a job (local=DIR, the element's node-local folder): the per-fit files are under
    DIR/res/<PRIOR>/, the element's shard index is the copy DIR/index.json (kept by --prepare and
    --pack), fits finished in the per-file layout are in DIR/elsewhere.json, and failure counts
    are read from the mirror DIR/state/. Nothing on the shared filesystem is read then, except by
    --prepare and --pack.

    manifest: the run manifest (a path, or a manifest already loaded), None, or AUTO (by hand: the
    run folder's own RES/manifest.json if there is one; in a job: none). Under a manifest the
    fits' names carry its band set and finished fits made otherwise are OTHER_MANIFEST (foreign).
    An unusable manifest raises run_manifest.ManifestError."""

    def __init__(self, root, run, tasklist, first=None, last=None, results_root=None, waits=READ_WAITS,
                 local=None, shard=None, load_shards=True, verify=False, manifest=AUTO):
        self.root, self.run, self.waits = root, run, waits
        self.res = os.path.join(results_root or os.path.join(root, "results"), run)
        self.state_dir = os.path.join(self.res, ".state")
        tl = tasklist if os.path.isabs(tasklist) else os.path.join(root, tasklist)
        self.first, self.last, self.tasklist, self.results_root = first, last, tl, results_root
        self.lines = read_tasklist(tl, first, last)
        self._dirs = {}                                # dir -> set of names (one listing each)
        self._fails = None
        self.local = local
        self.files_res = os.path.join(local, "res") if local else self.res
        self.shard = shard or (SH.shard_name(first, last) if first and last else None)
        self.packed = {}                               # stem -> (index entry, shard name)
        self.elsewhere = {}                            # stem -> {"state", "reason"} (job only)
        self.shard_problems = []                       # (shard, what is wrong)
        self.n_shards = 0
        self.manifest_path = None
        if manifest == AUTO:
            own = os.path.join(self.res, MANIFEST_NAME)
            manifest = own if not local and os.path.exists(own) else None
        if isinstance(manifest, str):
            self.manifest_path, manifest = manifest, RM.load(manifest)
        self.manifest = manifest
        self.band_set = manifest["defines"]["band_set"]["name"] if manifest else None
        if local:
            self.load_local()
        elif load_shards:
            self.load_shards(verify)

    def stem(self, line):
        cat, i, prior, seed = line[:4]
        return os.path.join(self.files_res, prior, fit_stem(i, prior, seed, self.band_set))

    def task_line(self, line):
        """A task line as the work lists write it: CATALOG ID PRIOR SEED, and BANDSET under a
        manifest."""
        return " ".join(list(line[:4]) + ([self.band_set] if self.band_set else []))

    def foreign(self, line):
        """Under a manifest: why this line's fit, finished but not made under the manifest,
        cannot count (str), or None. Looked for under its own name and under the names of the
        other band sets and of no band set (fits made before band sets): its shard index entry,
        what --prepare found in the per-file layout (job), its json on disk."""
        if self.manifest is None:
            return None
        cat, i, prior, seed = line[:4]
        d = os.path.join(self.files_res, prior)
        for b in (self.band_set,) + tuple(x for x in (None,) + BAND_SET_NAMES if x != self.band_set):
            name = fit_stem(i, prior, seed, b)
            pk = self.packed.get(name)
            if pk is not None:
                why = RM.check_fit_record(self.manifest, pk[0])
                if why:
                    return f"{name} in shard {pk[1]}: {why}"
            el = self.elsewhere.get(name)
            if el is not None and el.get("state") == "OTHER_MANIFEST":
                return el.get("reason", "")
            js_path = os.path.join(d, name + ".json")
            if self.has(js_path):
                kind, _, js = json_info(js_path, self.waits)
                why = RM.check_fit_record(self.manifest, js) if kind in ("ok", "bad_input") else None
                if why:
                    return f"{name}.json: {why}"
        return None

    # shards --------------------------------------------------------------------------------
    def load_local(self):
        """Job mode: the element's shard index copy and what --prepare found elsewhere."""
        for name, attr in (("index.json", "packed"), ("elsewhere.json", "elsewhere")):
            try:
                d = json.load(open(os.path.join(self.local, name)))
            except FileNotFoundError:
                continue
            if attr == "packed":
                self.packed = {s: (e, self.shard) for s, e in d.get("fits", {}).items()}
            else:
                self.elsewhere = d

    def load_shards(self, verify=False):
        """By hand: every shard index of the run (one listing, one read and one stat each);
        verify: also read every member and check its crc32 (reads all the data: slow)."""
        def in_range(name):
            rng = SH.name_range(name)
            return not (self.first and self.last and (rng[1] < self.first or rng[0] > self.last))
        fits, problems, n_read = SH.read_fits(SH.shard_dir(self.res), keep=in_range, verify=verify)
        self.shard_problems += problems
        self.n_shards += n_read
        self.packed.update(fits)

    # one listing per directory ---------------------------------------------------------------
    # listing(d) -> (names, stale temporary files by fit base name, highest .log.prev<k> by base
    # name) of directory d, listed once and cached (retried on OSError; a missing d is empty)
    def listing(self, d):
        if d not in self._dirs:
            def scan():
                with os.scandir(d) as it:
                    return {e.name for e in it}
            try:
                names = retry(scan, self.waits)
            except FileNotFoundError:
                names = set()
            tmps = {}
            prev = {}
            for n in names:
                m = TMP_RE.match(n)
                if m:
                    tmps.setdefault(m.group("base"), []).append(n)
                m = re.match(r"^(.+)\.log\.prev(\d+)$", n)
                if m:
                    prev[m.group(1)] = max(prev.get(m.group(1), 0), int(m.group(2)))
            self._dirs[d] = (names, tmps, prev)
        return self._dirs[d]

    def has(self, path):
        return os.path.basename(path) in self.listing(os.path.dirname(path))[0]

    def _forget(self, path):
        self.listing(os.path.dirname(path))[0].discard(os.path.basename(path))

    def remove(self, path):
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
        self._forget(path)

    # failure counts -------------------------------------------------------------------------
    def _state_file(self, stem, local=False):
        d = os.path.join(self.local, "state") if (local and self.local) else self.state_dir
        return os.path.join(d, os.path.basename(stem) + ".json")

    def fails(self, stem):
        """Failure counts of a fit: RES/.state/<stem>.json (job mode: its node-local mirror,
        copied by --prepare and kept by add_fail)."""
        sf = self._state_file(stem, local=True)
        if self._fails is None:                        # one listing of .state, not a stat per fit
            try:
                self._fails = {n for n in os.listdir(os.path.dirname(sf)) if n.endswith(".json")}
            except FileNotFoundError:
                self._fails = set()
        if os.path.basename(sf) not in self._fails:
            return {"fits": 0, "spectra": 0}
        try:
            return json.load(open(sf))
        except (OSError, ValueError):
            return {"fits": 0, "spectra": 0}

    def add_fail(self, stem, stage, note, log=None):
        """One more failure of this fit's stage, with the error lines of its log (in a job the
        log is on node-local disk and gone after the job): written to RES/.state/ (shared, so it
        survives requeues) and, in a job, to the node-local mirror."""
        s = self.fails(stem)
        s[stage] = s.get(stage, 0) + 1
        s.setdefault("history", []).append(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {stage} failed: {note}")
        if log:
            s["last_error_lines"] = _error_lines(log)
        targets = [self._state_file(stem)] + ([self._state_file(stem, local=True)] if self.local else [])
        for path in targets:
            write_atomic(path, json.dumps(s, indent=1), makedirs=True)
        if self._fails is not None:
            self._fails.add(os.path.basename(self._state_file(stem)))

    # state ----------------------------------------------------------------------------------
    def stale_tmps(self, stem):
        return list(self.listing(os.path.dirname(stem))[1].get(os.path.basename(stem), []))

    def clean_stale(self, stem):
        """Temporary files of killed processes (only with --clean: nothing of this element runs)."""
        gone = self.stale_tmps(stem)
        d = os.path.dirname(stem)
        for n in gone:
            self.remove(os.path.join(d, n))
        self.listing(d)[1].pop(os.path.basename(stem), None)
        return gone

    def classify(self, line, spectra=True, max_fails=3, clean=False):
        """Returns a Fit with state, stage ('fits' / 'spectra' / None) and notes. Read-only unless
        clean (stale temporary files removed). A fit in a shard (or, in a job, finished
        elsewhere) is DONE / BAD_INPUT from its index entry; otherwise its files decide. In a job,
        a fit whose node-local files are finished but not yet in the shard is PACK (pack_as says
        DONE or BAD_INPUT)."""
        fit = Fit(line, self.stem(line))
        why = self.foreign(line)
        if why:
            fit.state, fit.reason = "OTHER_MANIFEST", why
            return fit
        stem = fit.stem
        base = os.path.basename(stem)
        pk = self.packed.get(base)
        if pk is not None:
            e = pk[0]
            fit.where, fit.spectra, fit.logz = f"shard {pk[1]}", bool(e.get("spectra")), e.get("logZ")
            if e.get("state") == "BAD_INPUT":
                fit.state, fit.reason = "BAD_INPUT", str(e.get("reason", ""))
                return fit
            if not spectra or e.get("spectra"):
                fit.state = "DONE"
                return fit
            if not self.local:                         # by hand: packed without spectra
                fit.state, fit.stage = "SPEC", "spectra"
                return self._gave_up(fit, max_fails)
            # job: --prepare copied its files to local disk; they decide below
        el = self.elsewhere.get(base)
        if el is not None:
            fit.where, fit.state, fit.reason = "elsewhere", el["state"], el.get("reason", "")
            return fit
        if clean:
            gone = self.clean_stale(stem)
            if gone:
                fit.notes.append(f"removed stale {', '.join(gone)}")
        js_path = stem + ".json"
        kind, detail, js = json_info(js_path, self.waits) if self.has(js_path) else ("absent", "", None)
        if kind in ("ok", "bad_input"):
            fit.record = SH.fit_record(js)
        if kind == "bad_input":
            fit.state, fit.reason = "BAD_INPUT", detail
            return self._unpacked(fit)
        if kind != "ok":
            fit.state, fit.stage = "FIT", "fits"
            if detail:
                fit.notes.append(detail)
            if self.n_shards and kind == "absent":
                fit.notes.append("not in a shard yet (running, or still to do)")
        else:
            fit.logz = js.get("logZ")
            h5 = stem + "_post.h5"
            ps, pdet = post_info(h5, js, self.waits) if self.has(h5) else (None, "")
            if pdet:
                fit.notes.append(pdet)
            if ps in ("post", "spectra"):
                fit.spectra = ps == "spectra"
                if spectra and ps != "spectra":
                    fit.state, fit.stage = "SPEC", "spectra"
                else:
                    fit.state = "DONE"
                    return self._unpacked(fit)
            else:
                npz = stem + ".npz"
                fit.state = "POST" if (self.has(npz) and npz_ok(npz)) else "FIT"
                fit.stage = "fits"
        return self._gave_up(fit, max_fails)

    def _gave_up(self, fit, max_fails):
        if self.fails(fit.stem).get(fit.stage, 0) >= max_fails:
            fit.reason = fit.state
            fit.state = "GAVE_UP"
        return fit

    def _unpacked(self, fit):
        """In a job, a finished fit only counts once it is in the shard."""
        if self.local:
            fit.pack_as, fit.state = fit.state, "PACK"
        return fit

    def prepare_refit(self, fit):
        """--clean: before a fit is rerun, its stale outputs go (and its log is kept as .log.prev<k>)."""
        stem = fit.stem
        removed = []
        if fit.state == "FIT":
            for suf in (".json", "_post.h5", ".npz", "_draws.npz"):
                if self.has(stem + suf):
                    self.remove(stem + suf)
                    removed.append(suf)
            if self.has(stem + ".log"):
                d = os.path.dirname(stem)
                prev = self.listing(d)[2]
                b = os.path.basename(stem)
                k = prev.get(b, 0) + 1
                os.replace(stem + ".log", f"{stem}.log.prev{k}")
                prev[b] = k
                self._forget(stem + ".log")
        elif fit.state == "POST" and self.has(stem + "_post.h5"):
            self.remove(stem + "_post.h5")
            removed.append("_post.h5")
        return removed


# ------------------------------------------------------------------------- after a pass
def _rc(path):
    """Exit code from an exit-code file; None if absent (the process was killed, not ended)."""
    try:
        return int(open(path).read().strip())
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return -1                                      # there but unreadable: it did end


def _error_lines(log, n=6):
    try:
        lines = [l.rstrip() for l in open(log, errors="replace")]
    except OSError:
        return [f"(no log {os.path.basename(log)})"]
    hits = [l for l in lines if ERR_RE.search(l)]
    return (hits or lines)[-n:] or ["(empty log)"]


def _workers(d):
    """The fit workers of a pass folder d that ran and ended (tasklist_layout.sbatch lists their
    names in d/workers; a line that ran its worker made d/<name>.claimed, and every line ends by
    writing d/<name>.rc): [(name, exit code, fits it took)]."""
    try:
        names = [l.strip() for l in open(os.path.join(d, "workers")) if l.strip()]
    except FileNotFoundError:
        return []
    ran = []
    for n in names:
        rc, cl = _rc(os.path.join(d, n + ".rc")), os.path.join(d, n + ".claimed")
        if rc is None or not os.path.exists(cl):
            continue
        try:
            took = [l.strip() for l in open(cl) if l.strip()]
        except OSError:
            took = ["(unreadable)"]
        ran.append((n, rc, took))
    return ran


class _PassTally:
    """What one pass's lists show: the charged failures [(stem, note, log, fresh)], the counts of
    ended / killed / never taken / BAD_INPUT, and the processes that ended and those that failed
    before starting any fit or galaxy (setup_fail [(name, exit code, log)])."""

    def __init__(self):
        self.charged = []
        self.killed = self.never = self.ended = self.ended_fresh = self.bad_input = 0
        self.setup_fail, self.proc_ended = [], 0

    def end(self, fresh):
        """One fit or galaxy ended; fresh: it had not failed before."""
        self.ended += 1
        self.ended_fresh += fresh


def _judge_fit_list(r, lf, entries, d, t):
    """A fits pass's task lines (lf: PREFIX.fit, or PREFIX.post for postprocessing reruns), with
    exit codes in d."""
    postrun = lf.endswith(".post")
    for l in entries:
        line = l.split()
        fit = r.classify(line, spectra=False, max_fails=10 ** 9)
        base = os.path.basename(fit.stem)
        rc = _rc(os.path.join(d, base + ".rc"))
        fresh = r.fails(fit.stem).get("fits", 0) == 0
        kind, detail, _ = json_info(fit.stem + ".json", r.waits)
        log = fit.stem + ("_postprocess.log" if postrun else ".log")
        if fit.state == "BAD_INPUT" or fit.pack_as == "BAD_INPUT":
            t.bad_input += 1
            t.end(fresh)
        elif kind == "failed":                         # the fit ended and said why
            t.end(fresh)
            t.charged.append((fit.stem, f"status {detail}", log, fresh))
        elif fit.state in ("FIT", "POST"):
            if rc is None and not postrun and os.path.exists(os.path.join(d, "fitq", base)):
                t.never += 1                           # still in the fit queue: no worker took it
            elif rc is None:
                t.killed += 1
            else:
                t.end(fresh)
                what = "postprocessing rerun" if postrun else "fit"
                t.charged.append((fit.stem, f"{what} exit {rc} without its output "
                                  f"(still {fit.state})", log, fresh))
        else:
            t.end(fresh)


def _judge_spectra_list(r, lf, entries, t):
    """A spectra process's list of _post.h5 paths (lf), its exit code lf.rc and the galaxies it
    started (lf.started). A galaxy it never started is not charged."""
    rc = _rc(lf + ".rc")
    try:
        started = [l.strip() for l in open(lf + ".started") if l.strip()]
    except FileNotFoundError:
        started = []
    log = os.path.join(r.local or r.res, "spectra_logs",
                       f"{os.path.basename(os.path.dirname(os.path.abspath(lf)))}."
                       f"{os.path.basename(lf)}.log")
    if rc is not None and entries:                     # a drain that had nothing to do is no evidence
        t.proc_ended += 1
        if rc != 0 and not started:
            t.setup_fail.append((lf, rc, log))
    for path in entries:
        stem = path[:-len("_post.h5")]
        if post_state(path) == "spectra":
            if rc is not None and path in started:
                t.end(r.fails(stem).get("spectra", 0) == 0)
            continue
        if rc is None:
            t.killed += 1
        elif path in started:
            fresh = r.fails(stem).get("spectra", 0) == 0
            t.end(fresh)
            last = path == started[-1]
            t.charged.append((stem, f"spectra process exit {rc}; "
                              f"{'was working on it' if last else 'finished it'} without spectra",
                              log, fresh))


def _judge_workers(wdir, t):
    """Fit workers that ended before taking a fit."""
    for n, rc, took in _workers(wdir):
        t.proc_ended += 1
        if rc != 0 and not took:
            t.setup_fail.append((n, rc, os.path.join(wdir, n + ".log")))


def _breaker(t, stage, breaker_min, breaker_frac, out):
    """The circuit breaker: True (and its report printed) if at least breaker_min and breaker_frac
    of the fresh fits (galaxies) that ended failed, or every process that ended failed before
    starting any."""
    n_fresh = sum(1 for c in t.charged if c[3])
    trip = n_fresh >= breaker_min and n_fresh >= breaker_frac * max(t.ended_fresh, 1)
    trip_setup = t.proc_ended >= 1 and len(t.setup_fail) == t.proc_ended
    if not (trip or trip_setup):
        return False
    procs = ("spectra process", "galaxy") if stage == "spectra" else ("fit worker", "fit")
    out("!! CIRCUIT BREAKER: " + (
        f"{n_fresh} of the {t.ended_fresh} {stage} that ended in this pass (and had not failed "
        f"before) failed (threshold: >= {breaker_min} and >= {breaker_frac:.0%})" if trip else
        f"every {procs[0]} that ended ({t.proc_ended}) failed before starting any {procs[1]}")
        + ". The node or the setup is at fault, not the galaxies: NO failures recorded.")
    shown = [(os.path.basename(c[0]), c[1], c[2]) for c in t.charged[:3]] if trip else \
            [(os.path.basename(lf), f"exit {rc}", log) for lf, rc, log in t.setup_fail[:3]]
    for name, note, log in shown:
        out(f"   {name}: {note}; {log}:")
        for l in _error_lines(log):
            out(f"      | {l}")
    return True


def record_failures(r, stage, lists, rc_dir=None, breaker_min=5, breaker_frac=0.5, out=print):
    """Judge one pass; returns EXIT_DONE or EXIT_BREAKER (then nothing is recorded)."""
    t = _PassTally()
    wdir = None
    for lf in lists:
        if not os.path.exists(lf):
            continue
        entries = [l.strip() for l in open(lf) if l.strip()]
        if stage == "fits":
            d = rc_dir or os.path.dirname(os.path.abspath(lf))
            wdir = wdir or d
            _judge_fit_list(r, lf, entries, d, t)
        else:
            _judge_spectra_list(r, lf, entries, t)
    if stage == "fits" and wdir:
        _judge_workers(wdir, t)
    out(f"pipeline_status: {stage} pass: {t.ended} ended, {t.killed} killed before ending"
        + (f", {t.never} never taken from the queue" if t.never else "") + " (not counted),"
        f" {len(t.charged)} failed" + (f", {t.bad_input} BAD_INPUT" if t.bad_input else ""))
    if _breaker(t, stage, breaker_min, breaker_frac, out):
        return EXIT_BREAKER
    for stem, note, log, _ in t.charged:
        r.add_fail(stem, stage, note, log)
        out(f"  failed: {os.path.basename(stem)} ({note})")
    if t.bad_input and t.ended and t.bad_input >= max(breaker_min, breaker_frac * t.ended):
        out(f"!! {t.bad_input} of {t.ended} fits are BAD_INPUT: check that the task list names the right "
            f"catalogue (BAD_INPUT is final; delete those jsons to retry them)")
    out(f"pipeline_status: {len(t.charged)} {stage} failure(s) recorded")
    return EXIT_DONE



# ------------------------------------------------------------------------- shards (job mode)
def validate_members(members, tmpdir):
    """A fit's state from its files' bytes (members = {suffix: bytes}), with the same checks as
    for files on disk: {"state", "spectra", "logZ", "reason"} and the json's shards.fit_record
    (manifest, prior_sha256, band_set), or None if it is not finished."""
    raw = members.get(".json")
    if raw is None:
        return None
    kind, det, js = json_kind(raw)
    if kind == "bad_input":
        return dict(SH.fit_record(js), state="BAD_INPUT", spectra=False, reason=det)
    if kind != "ok" or "_post.h5" not in members:
        return None
    os.makedirs(tmpdir, exist_ok=True)
    tmp = os.path.join(tmpdir, f"validate.{os.getpid()}_post.h5")
    try:
        with open(tmp, "wb") as fh:
            fh.write(members["_post.h5"])
        st, _ = post_info(tmp, js, waits=())
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    if st not in ("post", "spectra"):
        return None
    return dict(SH.fit_record(js), state="DONE", spectra=st == "spectra", logZ=js.get("logZ"))


def _extract(tarp, entry, stem, dest):
    """A packed fit's files back onto (node-local) disk, to continue it (e.g. add spectra)."""
    for suf, rec in entry["m"].items():
        write_atomic(os.path.join(dest, stem + suf), SH.read_member(tarp, rec), makedirs=True, fsync=False)


def prepare(r, spectra, job_ref="", verify=True, out=print):
    """Job start, on the element's node-local folder (r.local): repair (and check the crc32 of)
    the element's shard and copy its index; note the element's fits finished in the per-file
    layout (elsewhere.json); bring unfinished ones (packed without spectra while spectra are
    wanted; SPEC/POST in the per-file layout) onto local disk so they continue instead of being
    refitted; mirror the failure counts and job counters. Refuses (EXIT_OVERLAP) if another shard
    of the run overlaps this element's lines (CHUNK or the array changed within a run); stops
    (EXIT_SHARED_IO) without changing anything if the shared filesystem keeps failing reads."""
    try:
        return _prepare(r, spectra, job_ref, verify, out)
    except SH.ShardIOError as e:
        out(f"prepare: STOPPED, the shared filesystem keeps failing: {e}. Nothing was changed; "
            "the element requeues and tries again")
        return EXIT_SHARED_IO


def _overlapping_shards(r, sdir):
    """Other shards of the run whose line ranges overlap this element's."""
    return [n for n in SH.list_shards(sdir) if n != r.shard
            and not (SH.name_range(n)[1] < r.first or SH.name_range(n)[0] > r.last)]


def _repair_shard(r, tarp, idxp, verify, out):
    """Repair (and check) the element's shard, copy its index to local disk and load it into
    r.packed; the repair's notes."""
    idx, notes = SH.repair(tarp, idxp, verify=verify, out=out,
                           validate=lambda st, pr, mem: validate_members(mem, os.path.join(r.local, "work")))
    write_atomic(os.path.join(r.local, "index.json"), SH.index_bytes(idx), makedirs=True, fsync=False)
    r.packed = {s: (e, r.shard) for s, e in idx["fits"].items()}
    return notes


def _continue_packed(r, spectra, own, tarp, out):
    """Fits of this element packed without spectra while spectra are wanted: taken out of
    r.packed and extracted onto local disk, so their spectra are added. How many."""
    continued = 0
    for s, (e, name) in list(r.packed.items()):
        if s in own and e.get("state") == "DONE" and spectra and not e.get("spectra") \
                and not (r.manifest and RM.check_fit_record(r.manifest, e)):
            del r.packed[s]
            try:
                _extract(tarp, e, s, os.path.dirname(r.stem(own[s])))
                continued += 1
            except SH.ShardError as err:
                out(f"prepare: {s} in shard {name} unreadable ({err}): it will be redone")
    return continued


def _from_file_layout(r, spectra, own, elsewhere):
    """Fits in the per-file layout RES/<PRIOR>/<stem>.* (runs written without shards; read
    only): finished ones (and, under a manifest, those made under another: OTHER_MANIFEST) go
    into elsewhere, SPEC/POST ones are copied to local disk to continue. How many were copied."""
    continued = 0
    if not any(os.path.isdir(os.path.join(r.res, line[2])) for line in r.lines):
        return continued
    old = Run(r.root, r.run, r.tasklist, r.first, r.last, r.results_root, waits=r.waits,
              load_shards=False, manifest=r.manifest)
    for s, line in own.items():
        if s in r.packed or s in elsewhere:
            continue
        f = old.classify(line, spectra=spectra, max_fails=10 ** 9)
        if f.state in ("DONE", "BAD_INPUT", "OTHER_MANIFEST"):
            elsewhere[s] = {"state": f.state, "reason": f.reason, "from": "files"}
        elif f.state in ("SPEC", "POST"):
            dest = os.path.dirname(r.stem(line))
            for suf in (".json", "_post.h5", ".npz", "_draws.npz", ".log"):
                if old.has(f.stem + suf):
                    with open(f.stem + suf, "rb") as fh:
                        write_atomic(os.path.join(dest, s + suf), fh.read(), makedirs=True, fsync=False)
            continued += 1
    return continued


def _mirror_state(r, own, job_ref):
    """Copy the failure counts of this element's fits and the job's counters to DIR/state/; how
    many fits had failure counts."""
    try:
        names = set(os.listdir(r.state_dir))
    except FileNotFoundError:
        names = set()
    mirrored = 0
    for n in [s + ".json" for s in own] + [f"job_{job_ref}.self_requeues", f"job_{job_ref}.breaker_trips"]:
        if n in names:
            with open(os.path.join(r.state_dir, n), "rb") as fh:
                write_atomic(os.path.join(r.local, "state", n), fh.read(), makedirs=True, fsync=False)
            mirrored += n.endswith(".json")
    return mirrored


def _prepare(r, spectra, job_ref, verify, out):
    t0 = time.time()
    for d in ("res", "state", "work", "spectra_logs"):
        os.makedirs(os.path.join(r.local, d), exist_ok=True)
    sdir = SH.shard_dir(r.res)
    os.makedirs(sdir, exist_ok=True)
    others = _overlapping_shards(r, sdir)
    if others:
        out(f"prepare: REFUSED: shard(s) {', '.join(others)} of this run overlap lines {r.first}-"
            f"{r.last} with other bounds: CHUNK (or the array's line ranges) changed within the run. "
            "Never change CHUNK within a run; use a new RUN name, or resubmit with the old CHUNK")
        return EXIT_OVERLAP
    tarp, idxp = SH.paths(sdir, r.shard)
    notes = _repair_shard(r, tarp, idxp, verify, out)
    own = {os.path.basename(r.stem(line)): line for line in r.lines}
    elsewhere = {}
    continued = _continue_packed(r, spectra, own, tarp, out)
    continued += _from_file_layout(r, spectra, own, elsewhere)
    mirrored = _mirror_state(r, own, job_ref)
    write_atomic(os.path.join(r.local, "elsewhere.json"), json.dumps(elsewhere).encode(), makedirs=True, fsync=False)
    r.elsewhere = elsewhere
    foreign = [(line, why) for line in r.lines for why in (r.foreign(line),) if why]
    if foreign:
        _list_foreign(foreign, out)
        out(f"prepare: REFUSED: {len(foreign)} fit(s) of lines {r.first}-{r.last} were made under "
            f"another manifest (or none), not this run's {r.manifest['sha256']}: results under another "
            "manifest; start a new RUN or delete them. Nothing is refitted")
        return EXIT_MANIFEST
    n_spec = sum(1 for e, _ in r.packed.values() if e.get("spectra"))
    out(f"prepare: shard {r.shard}: {len(r.packed)} fit(s) of this element packed ({n_spec} with "
        f"spectra){'; ' + '; '.join(notes) if notes else ''}; {len(elsewhere)} finished elsewhere; "
        f"{continued} continued from earlier files; failure records of {mirrored} fit(s); "
        f"{time.time() - t0:.1f} s")
    return EXIT_DONE



def _busy_stems(local):
    """Fits of the running pass that have not ended (no exit code, no skip mark; a fit still
    waiting in the pass's fit queue counts too): their files may still be written, so they are not
    packed yet. The job script names the pass folder in DIR/current_pass and its task lines in
    w.fit / w.post there."""
    try:
        pd = open(os.path.join(local, "current_pass")).read().strip()
    except FileNotFoundError:
        return set()
    return unfinished_stems(pd)


def _pack_lock(r, lock_wait, t0):
    """The element's packer lock (node-local pack.lock), held while the returned file stays
    open; None if another packer still holds it after lock_wait s."""
    import fcntl
    lockf = open(os.path.join(r.local, "pack.lock"), "w")
    while True:
        try:
            fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return lockf
        except BlockingIOError:
            if time.time() - t0 > lock_wait:
                lockf.close()
                return None
            time.sleep(1.0)


def _gave_up_logs(r, fit, base, job_ref, idx):
    """The logs of a fit that GAVE_UP, as extras under failed_logs/<job_ref>/ (for the diagnosis)."""
    d = os.path.dirname(fit.stem)
    names, _, prev = r.listing(d)
    extras = []
    for suf in [".log", "_postprocess.log"] + [f".log.prev{k}" for k in range(1, prev.get(base, 0) + 1)]:
        member = f"failed_logs/{job_ref}/{base}{suf}"
        if base + suf in names and member not in idx["extra"]:
            extras.append((member, os.path.join(d, base + suf)))
    return extras


def _fit_files(r, fit, base, line):
    """(base, index info, [(suffix, path)]) of a finished fit to pack."""
    d = os.path.dirname(fit.stem)
    names, _, prev = r.listing(d)
    sufs = [".json", ".log", "_postprocess.log", "_draws.npz"] + \
        (["_post.h5"] if fit.pack_as == "DONE" else []) + \
        [f".log.prev{k}" for k in range(1, prev.get(base, 0) + 1)]
    files = [(suf, os.path.join(d, base + suf)) for suf in sufs if base + suf in names]
    info = dict(fit.record, state=fit.pack_as, spectra=fit.spectra, prior=line[2], logZ=fit.logz)
    if fit.reason:
        info["reason"] = fit.reason
    return base, info, files


def _fits_to_pack(r, spectra, max_fails, busy, idx, job_ref):
    """The element's fits to pack (finished, or fitted and waiting for spectra and not packed
    yet; fits whose task still runs are left), and the logs of fits that GAVE_UP."""
    fits, extras = [], []
    for line in r.lines:
        fit = r.classify(line, spectra=spectra, max_fails=max_fails)
        base = os.path.basename(fit.stem)
        if base in busy:
            continue
        if fit.state == "GAVE_UP" and fit.reason in ("FIT", "POST"):
            extras += _gave_up_logs(r, fit, base, job_ref, idx)
            continue
        if fit.state == "PACK":
            pass
        elif (fit.state == "SPEC" or (fit.state == "GAVE_UP" and fit.reason == "SPEC")) and base not in r.packed:
            fit.pack_as = "DONE"                   # fitted, spectra still to come: packed now so a
        else:                                      # requeue cannot lose the fit; packed again with them
            continue
        fits.append(_fit_files(r, fit, base, line))
    return fits, extras


def _spectra_log_extras(r, idx, job_ref):
    """Logs of spectra drains that ended (their .rc exists), as spectra_logs/<job_ref>/."""
    extras = []
    ld = os.path.join(r.local, "spectra_logs")
    for n in sorted(os.listdir(ld)) if os.path.isdir(ld) else []:
        pd, _, drain = n[:-len(".log")].partition(".")
        member = f"spectra_logs/{job_ref}/{n}"
        if n.endswith(".log") and member not in idx["extra"] and \
                os.path.exists(os.path.join(r.local, "work", pd, drain + ".rc")):
            extras.append((member, os.path.join(ld, n)))
    return extras


def _worker_log_extras(r, idx, job_ref):
    """Fit workers' own logs, once their line ended, as worker_logs/<job_ref>/."""
    extras = []
    wd = os.path.join(r.local, "work")
    for pd in sorted(os.listdir(wd)) if os.path.isdir(wd) else []:
        try:
            names = set(os.listdir(os.path.join(wd, pd)))
        except (NotADirectoryError, FileNotFoundError):
            continue
        for n in sorted(names):
            member = f"worker_logs/{job_ref}/{pd}.{n}"
            if re.fullmatch(r"worker\d+\.log", n) and n[:-len(".log")] + ".rc" in names and \
                    member not in idx["extra"]:
                extras.append((member, os.path.join(wd, pd, n)))
    return extras


def pack(r, spectra, job_ref="", lock_wait=600.0, max_fails=3, out=print):
    """Append the element's finished, validated, not yet packed fits (and the logs of finished
    spectra drains and fit workers) to its shard: one append, one fsync (shards.append). A
    fitted fit still waiting for its spectra (or whose spectra were given up) is packed too,
    without them, so that a requeue never loses a fit; it is packed again once it has them (the
    index keeps the newer entry). One packer at a time (a lock on node-local disk). Fits whose
    task is still running are left for the next pack. The logs of fits that GAVE_UP go in as
    extras under failed_logs/<job_ref>/."""
    t0 = time.time()
    lockf = _pack_lock(r, lock_wait, t0)               # held until pack returns
    if lockf is None:
        out(f"pack: another packer of this element is still running after {lock_wait:g} s; skipped")
        return EXIT_PACK_BUSY
    busy = _busy_stems(r.local)
    sdir = SH.shard_dir(r.res)
    tarp, idxp = SH.paths(sdir, r.shard)
    try:
        idx = SH.read_index(idxp) or SH.new_index(r.shard)
    except (SH.ShardError, SH.ShardIOError) as e:
        out(f"pack: FAILED, {e} (nothing written; the element repairs it at its next start)")
        return EXIT_PACK_FAILED
    try:                                       # what this element last committed (or prepared)
        mine = SH.committed(json.load(open(os.path.join(r.local, "index.json"))))
    except (OSError, ValueError):
        mine = None
    if mine is not None and SH.committed(idx) != mine:
        out(f"pack: REFUSED, the shard was changed by another job ({SH.committed(idx)} appends/length "
            f"on disk, {mine} last committed here): nothing written; the element requeues")
        return EXIT_PACK_CONFLICT
    r.packed = {s: (e, r.shard) for s, e in idx["fits"].items()}
    fits, extras = _fits_to_pack(r, spectra, max_fails, busy, idx, job_ref)
    extras += _spectra_log_extras(r, idx, job_ref)
    extras += _worker_log_extras(r, idx, job_ref)
    if not fits and not extras:
        out(f"pack: nothing new to pack ({len(busy)} fit(s) still running; {len(idx['fits'])} in the "
            f"shard; {time.time() - t0:.1f} s)")
        return EXIT_DONE
    try:
        idx, st = SH.append(tarp, idxp, fits, extras, job=job_ref, expect=mine)
    except SH.ShardConflict as e:
        out(f"pack: REFUSED, {e}: nothing written; the element requeues")
        return EXIT_PACK_CONFLICT
    except (OSError, SH.ShardError, SH.ShardIOError) as e:
        out(f"pack: FAILED appending to {tarp}: {e!r} (nothing committed; retried at the next pack)")
        return EXIT_PACK_FAILED
    write_atomic(os.path.join(r.local, "index.json"), SH.index_bytes(idx), makedirs=True, fsync=False)
    out(f"pack: {st['fits']} fit(s) and {st['extras']} log(s), {st['bytes'] / 1e6:.1f} MB -> "
        f"{r.shard}.tar: read {st['read_s']:.2f} s, write {st['write_s']:.2f} s, fsync "
        f"{st['fsync_s']:.2f} s, index {st['index_s']:.2f} s, total {time.time() - t0:.2f} s; "
        f"shard now {len(idx['fits'])} fit(s), {idx['length'] / 1e6:.1f} MB")
    for what, why in st["skipped"]:
        out(f"pack: {what} skipped ({why})")
    return EXIT_DONE



# ------------------------------------------------------------------------- the run manifest
def manifest_refusals(r):
    """[reasons] the run cannot go on under its manifest r.manifest: the task list is not the
    manifest's (sha256, line count, a line's catalogue, prior or seed), a prior file's content
    hashes differently from the manifest's copy, or (by hand) the run folder holds another
    manifest."""
    out = RM.check_tasklist(r.manifest, r.tasklist) + RM.check_prior_files(r.manifest)
    own = os.path.join(r.res, MANIFEST_NAME)
    if not r.local and r.manifest_path != own and os.path.exists(own):
        try:
            other = RM.load(own)["sha256"]
        except RM.ManifestError as e:
            other = f"unusable: {e}"
        if other != r.manifest["sha256"]:
            out.append(f"the run folder holds another manifest ({own}, sha256 {other}), not "
                       f"{r.manifest_path or 'the one given'} ({r.manifest['sha256']})")
    return out


def _list_foreign(foreign, out=print):
    """The fits made under another manifest: [(task line, reason)], the first SHOW_REFUSED."""
    for line, why in foreign[:SHOW_REFUSED]:
        out(f"  OTHER_MANIFEST {' '.join(line[:4])}: {why}")
    if len(foreign) > SHOW_REFUSED:
        out(f"  ... and {len(foreign) - SHOW_REFUSED} more")


def fit_records(res, waits=READ_WAITS):
    """The finished fits of a run folder as run_manifest.check_fit_records takes them:
    ({name: shard index entry or fit json}, [(shard, what is wrong)]): every entry of every
    shard index in RES/shards, and every fitted or bad_input json of the per-file layout
    RES/<PRIOR>/ that is not in a shard."""
    fits, problems, _ = SH.read_fits(SH.shard_dir(res))
    recs = {f"{name} (shard {sh})": e for name, (e, sh) in fits.items()}
    try:
        folders = sorted(os.listdir(res))
    except FileNotFoundError:
        folders = []
    for d in folders:
        p = os.path.join(res, d)
        if d.startswith(".") or d == os.path.basename(SH.shard_dir(res)) or not os.path.isdir(p):
            continue
        for n in sorted(os.listdir(p)):
            if n.endswith(".json") and n[:-5] not in fits and parse_stem(n[:-5]):
                kind, _, js = json_info(os.path.join(p, n), waits)
                if kind in ("ok", "bad_input"):
                    recs[f"{d}/{n}"] = js
    return recs, problems


# ------------------------------------------------------------------------- main
def _parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", required=True, help="nss_test/ (task list and code are under it)")
    p.add_argument("--run", required=True)
    p.add_argument("--tasklist", required=True)
    p.add_argument("--results-root", default=None,
                   help="where run folders are (default <root>/results); results in RESULTS_ROOT/RUN")
    p.add_argument("--first", type=int, default=None, help="first task-list line (1-based)")
    p.add_argument("--last", type=int, default=None, help="last task-list line (inclusive)")
    p.add_argument("--spectra", type=int, default=1, help="1: a fit needs spectra to be DONE")
    p.add_argument("--max-fails", type=int, default=3)
    p.add_argument("--write", default=None, help="prefix of the work lists to write")
    p.add_argument("--stage", choices=("fits", "spectra"), default="fits")
    p.add_argument("--nspec", type=int, default=10, help="spectra work lists (parallel processes)")
    p.add_argument("--clean", action="store_true",
                   help="job script only: remove stale temporary files and the stale outputs of "
                        "fits about to be redone (never while a job of this element runs)")
    p.add_argument("--record-failures", nargs="+", metavar=("STAGE", "LIST"), default=None)
    p.add_argument("--rc-dir", default=None, help="folder of the fits' exit-code files <stem>.rc")
    p.add_argument("--breaker-min", type=int, default=5)
    p.add_argument("--breaker-frac", type=float, default=0.5)
    p.add_argument("--list", action="store_true", help="print every fit's state")
    p.add_argument("--verify", action="store_true",
                   help="by hand: also read every packed member and check its crc32 (slow: reads "
                        "all the data)")
    p.add_argument("--local", default=None,
                   help="job script only: the element's node-local folder (job mode; see Run)")
    p.add_argument("--job-ref", default="", help="the element's <arrayjob>_<index>")
    p.add_argument("--prepare", action="store_true", help="job start (with --local): see prepare()")
    p.add_argument("--pack", action="store_true", help="job (with --local): see pack()")
    p.add_argument("--lock-wait", type=float, default=600.0, help="--pack: s to wait for another packer")
    p.add_argument("--manifest", default=None,
                   help="the run manifest (run_manifest.py); by hand, default: the run folder's own "
                        "RESULTS_ROOT/RUN/manifest.json if there is one (else none: a run made "
                        "before manifests)")
    return p


def _classify_all(r, a):
    """Every fit's state: {state: [Fit]}, and the notes split into stale files removed and the
    rest [(Fit, note)]; with --list, one line per fit."""
    keys = ("DONE", "FIT", "POST", "SPEC", "BAD_INPUT", "GAVE_UP") + (("PACK",) if r.local else ()) \
        + (("OTHER_MANIFEST",) if r.manifest else ())
    counts = {k: [] for k in keys}
    cleaned, damaged = [], []
    for line in r.lines:
        fit = r.classify(line, spectra=bool(a.spectra), max_fails=a.max_fails, clean=a.clean)
        counts[fit.state].append(fit)
        for n in fit.notes:
            (cleaned if n.startswith("removed") else damaged).append((fit, n))
        if a.list:
            extra = f"  [{fit.reason}]" if fit.reason else ""
            print(f"  {fit.state:9s} {os.path.basename(fit.stem)}{extra}"
                  + (f"  ({'; '.join(fit.notes)})" if fit.notes else ""))
    return counts, cleaned, damaged


def _report(r, counts, cleaned, damaged):
    """The counts per state, damaged shards and files, BAD_INPUT and GAVE_UP fits."""
    if cleaned:
        print(f"pipeline_status: removed stale temporary files of {len(cleaned)} fit(s): "
              + ", ".join(n[len('removed stale '):] for _, n in cleaned[:3]) + (" ..." if len(cleaned) > 3 else ""))
    n_sh = sum(1 for f in counts["DONE"] + counts["BAD_INPUT"] if f.where.startswith("shard"))
    where = (f"; {n_sh} of them in {r.n_shards} shard(s), not yet packed shown as FIT" if r.n_shards
             else f"; {n_sh} in the shard" if r.local else "")
    print("pipeline_status: " + ", ".join(f"{k} {len(v)}" for k, v in counts.items())
          + f"  ({len(r.lines)} fits; {r.run}; {r.res}{where})")
    for name, what in r.shard_problems[:20]:
        print(f"  DAMAGED shard {name}: {what}")
    serious = [(f, n) for f, n in damaged if "unreadable" in n or "damaged" in n or "differs" in n]
    for f, n in serious[:20]:
        print(f"  DAMAGED {os.path.basename(f.stem)}: {n}")
    if len(serious) > 20:
        print(f"  ... and {len(serious) - 20} more damaged files")
    for f in counts["BAD_INPUT"]:
        print(f"  BAD_INPUT {' '.join(f.line)}: {f.reason} (final; not retried)")
    if counts.get("OTHER_MANIFEST"):
        _list_foreign([(f.line, f.reason) for f in counts["OTHER_MANIFEST"]])
        print(f"!! {len(counts['OTHER_MANIFEST'])} fit(s) made under another manifest (or none), not "
              f"this run's {r.manifest['sha256']}: never counted done, never refitted. Results under "
              "another manifest: start a new RUN, or delete them")
    for f in counts["GAVE_UP"]:
        hist = r.fails(f.stem).get("history", [])
        print(f"  GAVE UP {' '.join(f.line)}: {hist[-1] if hist else ''} "
              f"(see {os.path.basename(f.stem)}.log*" + (", packed in the shard under failed_logs/)"
                                                         if r.n_shards or r.local else ")"))


def _write_fit_lists(r, a, counts):
    """PREFIX.fit / PREFIX.post (task lines) and PREFIX.spec (_post.h5 paths waiting for
    spectra); with --clean, the stale outputs of the fits to be redone go."""
    for k, key in (("fit", "FIT"), ("post", "POST")):
        with open(f"{a.write}.{k}", "w") as fh:
            fh.writelines(r.task_line(f.line) + "\n" for f in counts[key])
    with open(f"{a.write}.spec", "w") as fh:
        fh.writelines(f.stem + "_post.h5\n" for f in counts["SPEC"])
    if a.clean:
        n = sum(bool(r.prepare_refit(f)) for f in counts["FIT"] + counts["POST"])
        if n:
            print(f"pipeline_status: removed the stale outputs of {n} fit(s) about to be redone")


def _write_spectra_lists(a, counts):
    """PREFIX.spec.<k>: the _post.h5 paths waiting for spectra in at most --nspec lists (old
    lists removed first)."""
    d, b = os.path.split(os.path.abspath(a.write))
    for f in os.listdir(d):
        if f.startswith(b + ".spec."):
            os.remove(os.path.join(d, f))
    todo = [f.stem + "_post.h5" for f in counts["SPEC"]]
    k = min(a.nspec, len(todo))
    for j in range(k):
        with open(f"{a.write}.spec.{j}", "w") as fh:
            fh.writelines(t + "\n" for t in todo[j::k])


def main(argv=None):
    p = _parser()
    a = p.parse_args(argv)
    if (a.prepare or a.pack) and not (a.local and a.first and a.last):
        p.error("--prepare and --pack need --local, --first and --last")
    try:
        r = Run(a.root, a.run, a.tasklist, a.first, a.last, a.results_root, local=a.local,
                verify=a.verify, manifest=a.manifest or AUTO)
    except TaskListError as e:
        print(f"pipeline_status: MALFORMED TASK LIST: {e}")
        return EXIT_BAD_TASKLIST
    except RM.ManifestError as e:
        print(f"pipeline_status: MANIFEST REFUSED: {e}")
        return EXIT_MANIFEST
    refused = []
    if r.manifest is not None and (a.prepare or not a.local):    # by hand, and a job's start
        if not a.local:
            print(f"pipeline_status: manifest {r.manifest_path} (run {r.manifest['defines']['run']}, "
                  f"band set {r.band_set}, sha256 {r.manifest['sha256']})")
        refused = manifest_refusals(r)
        for why in refused[:SHOW_REFUSED]:
            print(f"  REFUSED (manifest): {why}")
    if a.prepare:
        if refused:
            print(f"prepare: REFUSED: the run is not its manifest's ({len(refused)} reason(s) above); "
                  "nothing ran")
            return EXIT_MANIFEST
        return prepare(r, bool(a.spectra), a.job_ref)
    if a.pack:
        return pack(r, bool(a.spectra), a.job_ref, a.lock_wait, a.max_fails)

    if a.record_failures:
        stage, lists = a.record_failures[0], a.record_failures[1:]
        if stage not in ("fits", "spectra"):
            p.error("--record-failures STAGE must be fits or spectra")
        return record_failures(r, stage, lists, a.rc_dir, a.breaker_min, a.breaker_frac)

    counts, cleaned, damaged = _classify_all(r, a)
    _report(r, counts, cleaned, damaged)
    if a.write:
        if a.stage == "fits":
            _write_fit_lists(r, a, counts)
        else:
            _write_spectra_lists(a, counts)
    if refused or counts.get("OTHER_MANIFEST"):
        print(f"pipeline_status: REFUSED under the manifest (exit {EXIT_MANIFEST}): "
              + "; ".join(([f"{len(refused)} refusal(s)"] if refused else [])
                          + ([f"{len(counts['OTHER_MANIFEST'])} OTHER_MANIFEST fit(s)"]
                             if counts.get("OTHER_MANIFEST") else [])))
        return EXIT_MANIFEST
    if counts["FIT"] or counts["POST"] or counts["SPEC"] or counts.get("PACK"):
        return EXIT_WORK_LEFT
    return EXIT_GAVE_UP if counts["GAVE_UP"] else EXIT_DONE


if __name__ == "__main__":
    sys.exit(main())
