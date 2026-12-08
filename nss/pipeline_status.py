"""Where each fit of a task list stands, and what still has to run: the restart logic of the
Blanca task-list jobs (blanca/tasklist_layout.sbatch), also usable by hand to check a run.

Each task-list line (CATALOG ID PRIOR SEED; PRIOR names priors/<PRIOR>.toml) is one fit, stem
<PRIOR>/<ID>_<PRIOR>_seed<SEED> (RESULTS_ROOT: --results-root, default <root>/results).

Where finished fits are (shards.py): each array element packs its finished fits into ONE shard,
<RESULTS_ROOT>/<RUN>/shards/<first>-<last>.tar with its index <first>-<last>.idx.json. By hand,
every shard index of the run is read (one listing, one read and one stat per shard: seconds for
a 230,000-fit run; --verify also reads every packed member and checks its crc32), then the
per-file layout <RESULTS_ROOT>/<RUN>/<PRIOR>/ of runs made before shards, for fits in no shard.
A packed fit is DONE (or BAD_INPUT, or SPEC if packed before its spectra) from its index entry;
fits not packed yet show as FIT. In a job (--local DIR, the element's node-local folder), the
per-fit files are under DIR/res/<PRIOR>/ and nothing on the shared filesystem is read except by
--prepare (job start: repair the shard, copy its index, note fits finished elsewhere) and --pack
(append finished fits to the shard); a fit finished on local disk but not packed is PACK.
Failure counts stay in <RESULTS_ROOT>/<RUN>/.state/ (mirrored on local disk in a job).

A fit's state from its files (nothing is trusted that a killed process could have left half
written):

  FIT       no fitted json: missing, truncated, unreadable, or a json whose "status" says the fit
            did not succeed ("timed_out", "capped", "nonfinite"); or a fitted json but no valid
            _post.h5 and no full .npz to postprocess from: (re)run the fit (nss_jax.py, which
            postprocesses at its end and writes the json LAST).
  POST      fitted json, no valid _post.h5, but a readable full .npz (nss_jax.py keeps it when its
            own postprocessing fails): rerun postprocess_nss.py on it.
  SPEC      fitted json and valid _post.h5, no spectra yet (spectra_nss.py), when spectra are wanted.
  DONE      everything there.
  BAD_INPUT the fit's json has "status": "bad_input" (nss_jax.py found nothing to fit: the id is
            not in the catalogue, no usable band). Final: never retried, never a failure; listed
            with its reason. Delete the json to retry it.
  GAVE_UP   a stage that already failed --max-fails times (see "Failures" below).

A json counts as fitted if it is valid and has "status": "ok", or (files written before the
status key existed) no "status" but a "logZ" and no "timed_out": true.

A valid _post.h5: opens; has the current FORMAT_VERSION of postprocess_nss.py (an older one is
redone); every object in it can be visited and the last element of every dataset read (catches a
truncated or zero-filled file that still opens); dataset shapes agree with each other and with
the fit summary stored in it; its logZ is the one in the fit's json (an old json next to a new
_post.h5, or the reverse, is not a valid pair). Spectra are done when the file's "spectra"
attribute starts with spectra_nss.DONE and the spectra datasets pass the same checks.
A file that exists but cannot be read (an I/O error, e.g. a network filesystem hiccup) is read
again a few times; if it stays unreadable it is treated as damaged and reported as such. The
look inside a _post.h5 runs in a forked child that is killed after H5_TIMEOUT (60 s): a damaged
file can make the HDF5 library hang or crash, which then counts as damaged instead of stalling.
Each results directory is listed once per invocation (the scan is linear in the number of files).

Failures (--record-failures, run by the job script after each pass): a fit or postprocessing
rerun counts as failed only on evidence that it ended without its output: its exit code file
(<rc-dir>/<stem>.rc) is there and the fit is still undone, or its json reports "timed_out" /
"capped" / "nonfinite". A fit's exit code is written after the fit ends by the fit worker that ran
it (nss_jax.py --worker), or by the worker's job line if the worker died during that fit; a
postprocessing rerun's by its task line after the process ends. A fit without an exit code file
was killed with the whole job (preemption, requeue, mpirun's death) or never taken from the
pass's fit queue (<rc-dir>/fitq), which is never a failure. A spectra galaxy is charged only if
its process ended (list.rc) after STARTING it (list.started, written by spectra_nss.py
--progress) and it has no spectra; galaxies the process never reached are not charged. Circuit
breaker: if, among fits (galaxies) that had not failed before, at least --breaker-min that ended
in this pass failed, and they are at least --breaker-frac of those that ended, or every spectra
process (or every fit worker, <rc-dir>/workers: <name>.rc and <name>.claimed) that ended failed
before starting any galaxy (fit), the node or the setup is at fault, not the galaxies: nothing is
recorded, a diagnosis with the first error lines of the logs is printed, and the exit status is
12. Failure counts live in <RESULTS_ROOT>/<RUN>/.state/<stem>.json, so they survive requeues.

READ-ONLY by default: a status run by hand changes nothing. --clean (the job script, between
passes, while it holds the element's lock) also removes stale temporary files of killed
processes, keeps the log of a fit about to be redone as .log.prev<k>, and removes the stale json,
_post.h5, .npz and _draws.npz of every fit scheduled for a refit (and the invalid _post.h5 of a
postprocessing rerun), so that a fit killed later can never leave an old json next to a new
_post.h5.

    # what the job script runs before each stage; writes PREFIX.fit / PREFIX.post (task-list
    # lines) or PREFIX.spec.<k> (lists of _post.h5 paths, NSPEC chunks)
    python pipeline_status.py --root R --run RUN --tasklist T --first 1 --last 200 --write PREFIX --stage fits --clean
    python pipeline_status.py ... --write PREFIX --stage spectra --nspec 10 --clean
    # after a pass: judge what was scheduled (exit codes in --rc-dir, default: the lists' folder)
    python pipeline_status.py ... --record-failures fits PREFIX.fit PREFIX.post
    python pipeline_status.py ... --record-failures spectra PREFIX.spec.0 PREFIX.spec.1 ...
    # by hand: the state of a whole run (no --first/--last: every line); read-only
    python pipeline_status.py --root R --run RUN --tasklist T [--results-root D] [--spectra 0] [--list] [--verify]
    # in the job script (tasklist_layout.sbatch), on the element's node-local folder L:
    python pipeline_status.py ... --first F --last G --local L --job-ref J --prepare
    python pipeline_status.py ... --first F --last G --local L --job-ref J --pack [--lock-wait S]

Exit status (chosen not to collide with Python's own 1 = uncaught exception, 2 = usage error):
   0  every fit DONE or BAD_INPUT (--record-failures: failures recorded normally)
  10  work left that will be retried (FIT / POST / SPEC)
  11  nothing left to retry, but some fits GAVE_UP (listed)
  12  --record-failures only: circuit breaker tripped, nothing recorded
  13  the task list has a malformed line (line number printed)
  14  --pack: the append failed (nothing committed; the next pack retries)
  15  --pack: another packer of the element still running after --lock-wait s (skipped)
  16  --pack: the shard was changed by another job since this element last committed (nothing
      written; the job script requeues the element, whose next start repairs and re-reads it)
  17  --prepare: the shared filesystem keeps failing reads (nothing changed; requeue)
  18  --prepare: another shard of the run overlaps this element's lines (CHUNK changed in a run)
Imports only h5py (no numpy/jax/efsps), so it is fast.
"""
import argparse
import ast
import io
import json
import os
import re
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import shards as SH                                    # noqa: E402

EXIT_DONE, EXIT_WORK_LEFT, EXIT_GAVE_UP, EXIT_BREAKER, EXIT_BAD_TASKLIST = 0, 10, 11, 12, 13
EXIT_PACK_FAILED, EXIT_PACK_BUSY = 14, 15
EXIT_PACK_CONFLICT, EXIT_SHARED_IO, EXIT_OVERLAP = 16, 17, 18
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


FORMAT_VERSION = _const(os.path.join(HERE, "postprocess_nss.py"), "FORMAT_VERSION")
N_DRAWS = _const(os.path.join(HERE, "postprocess_nss.py"), "N_DRAWS")
SPECTRA_DONE = _const(os.path.join(HERE, "spectra_nss.py"), "DONE")


class TaskListError(Exception):
    pass


# ------------------------------------------------------------------------- reading with retries
def _read_raw(path, waits=READ_WAITS):
    """The file's bytes; None if it does not exist; raises OSError if it exists but stays
    unreadable after len(waits) retries (a transient error on a network filesystem gets time)."""
    err = None
    for w in (0.0,) + tuple(waits):
        if w:
            time.sleep(w)
        try:
            with open(path, "rb") as fh:
                return fh.read()
        except FileNotFoundError:
            return None
        except OSError as e:
            err = e
    raise err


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
    if st is None:                                     # files from before the status key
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


def json_ok(path):
    return json_info(path)[0] == "ok"


def _h5_checks(f, js):
    """Raises ValueError (with the reason) if the open _post.h5 is not a complete, consistent file.
    Returns 'post' or 'spectra'."""
    import h5py
    if int(f.attrs.get("format_version", -1)) != FORMAT_VERSION:
        raise _OldFormat(f"format_version {f.attrs.get('format_version')} != {FORMAT_VERSION}")
    for g in ("draws", "percentiles", "bestfit", "obs", "fit"):
        if g not in f:
            raise ValueError(f"no {g} group")
    dsets = {}

    def visit(name, obj):                              # touches every object header
        if isinstance(obj, h5py.Dataset):
            dsets[name] = obj.shape
            obj[tuple(s - 1 for s in obj.shape)] if obj.size else None   # last element: data there
    f.visititems(visit)
    # data that cannot be exactly zero: a zero-filled region (a file cut short and padded, or
    # blocks that never reached the disk) reads as 0 there without any HDF5 error. These
    # datasets lie throughout the file (draws/loglike, draws/index and obs/err are written last).
    # In 1052 production files none of them ever ended in 0 (2026-11-16).
    for k, ok in (("draws/loglike", lambda v: v == v and v != 0), ("draws/total_mass", lambda v: v > 0),
                  ("draws/index", lambda v: v > 0), ("obs/err", lambda v: v != v or v > 0),
                  ("bestfit/model_flux", lambda v: v != 0), ("model_flux_percentiles", lambda v: v != 0),
                  ("spectra/wavelength_rest", lambda v: v > 0), ("spectra/bestfit", lambda v: v != 0),
                  ("draws/rest_mags", lambda v: v != 0)):
        if k in dsets and dsets[k] and not ok(float(f[k][tuple(s - 1 for s in dsets[k])])):
            raise ValueError(f"{k} ends in an impossible value (zero-filled or cut short)")
    names = json.loads(f["bestfit"].attrs["names"])
    if f["bestfit/theta"].shape != (len(names),):
        raise ValueError("bestfit/theta does not match its names")
    nd = {s[0] for n, s in dsets.items() if n.startswith("draws/") and s and n != "draws/rest_mags"}
    if nd != {N_DRAWS}:
        raise ValueError(f"draws lengths {sorted(nd)} != {N_DRAWS}")
    missing = [n for n in names if f"draws/{n}" not in dsets]
    if missing:
        raise ValueError(f"draws lack {missing[:3]}")
    nb = dsets["obs/bands"][0]
    for k in ("obs/valid", "obs/flux", "obs/err", "bestfit/model_flux", "model_flux_percentiles"):
        if dsets.get(k, (None,))[0] != nb:
            raise ValueError(f"{k} shape {dsets.get(k)} does not match {nb} bands")
    npc = len(f.attrs["percents"])
    bad = [n for n, s in dsets.items() if n.startswith("percentiles/") and not n.endswith("_map")
           and (not s or s[-1] != npc)]                  # *_map: the best fit's values (spectra_nss)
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
    nw = dsets.get("spectra/wavelength_rest", (None,))[0]
    if nw is None or dsets.get("spectra/bestfit") != (nw,) or dsets.get("spectra/percentiles") != (nw, npc) \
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
    file: a _post.h5 whose last 1% was zero-filled hung h5py reading an attribute (2026-11-17)."""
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
    for attempt, w in enumerate((0.0,) + tuple(waits[-1:])):   # the content: two attempts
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
    """Backwards-compatible: None (not usable), 'post' or 'spectra'."""
    st, _ = post_info(path, js)
    return st if st in ("post", "spectra") else None


def npz_ok(path):
    """A readable full sample file (zip intact, the arrays postprocess_nss.py needs)."""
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
                 "spectra", "logz")

    def __init__(self, line, stem):
        self.line, self.stem, self.state, self.stage, self.notes, self.reason = line, stem, None, None, [], ""
        self.where, self.pack_as, self.spectra, self.logz = "files", None, False, None


class Run:
    """A task list's fits and where each stands.

    By hand (local=None): every shard index of the run is read (RES/shards; only the shards
    whose line range overlaps --first/--last if given), then, for fits in no shard, the per-file
    layout RES/<PRIOR>/ of runs made before shards (one listing per folder).
    In a job (local=DIR, the element's node-local folder): the per-fit files are under
    DIR/res/<PRIOR>/, the element's shard index is the copy DIR/index.json (kept by --prepare and
    --pack), fits finished elsewhere (old layout, other shards) are in DIR/elsewhere.json, and
    failure counts are read from the mirror DIR/state/. Nothing on the shared filesystem is read
    then, except by --prepare and --pack."""

    def __init__(self, root, run, tasklist, first=None, last=None, results_root=None, waits=READ_WAITS,
                 local=None, shard=None, load_shards=True, verify=False):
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
        if local:
            self.load_local()
        elif load_shards:
            self.load_shards(verify)

    def stem(self, line):
        cat, i, prior, seed = line
        return os.path.join(self.files_res, prior, f"{i}_{prior}_seed{seed}")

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
        sdir = SH.shard_dir(self.res)
        for name in SH.list_shards(sdir):
            rng = SH.name_range(name)
            if self.first and self.last and (rng[1] < self.first or rng[0] > self.last):
                continue
            tarp, idxp = SH.paths(sdir, name)
            try:
                idx = SH.read_index(idxp)
            except (SH.ShardError, SH.ShardIOError) as e:
                self.shard_problems.append((name, str(e)))
                continue
            if idx is None:
                self.shard_problems.append((name, "a tar without its index (the element repairs it "
                                                  "when it runs again)"))
                continue
            self.n_shards += 1
            fits = idx["fits"]
            try:
                size = os.path.getsize(tarp)
            except OSError as e:
                self.shard_problems.append((name, f"its tar cannot be read ({e!r})"))
                continue
            if size < int(idx["length"]):
                self.shard_problems.append((name, f"tar shorter than its index ({size} of "
                                                  f"{idx['length']} B); fits beyond its end not counted"))
            good = {}
            with (open(tarp, "rb") if verify else io.BytesIO()) as fh:
                for s, e in fits.items():
                    for cand in (e, e.get("prev")):   # a damaged newest entry: the intact older one
                        if cand is None:
                            continue
                        if max(o + n for o, n, c in cand["m"].values()) > size:
                            why = "beyond the end of the tar"
                        elif not verify:
                            why = None
                        else:
                            try:
                                why = SH._check(tarp, cand, size, fh)
                            except SH.ShardIOError as err:
                                why = f"unreadable ({err})"
                        if why is None:
                            good[s] = cand
                            break
                        self.shard_problems.append((name, f"{s}: {why}; " + (
                            "its previous entry is checked" if cand is e and e.get("prev") else "not counted")))
            fits = good
            for s, e in fits.items():
                old = self.packed.get(s)
                if old is None or str(e.get("packed_utc")) >= str(old[0].get("packed_utc")):
                    self.packed[s] = (e, name)

    # one listing per directory ---------------------------------------------------------------
    def listing(self, d):
        if d not in self._dirs:
            names = set()
            for w in (0.0,) + tuple(self.waits):
                if w:
                    time.sleep(w)
                try:
                    with os.scandir(d) as it:
                        names = {e.name for e in it}
                    break
                except FileNotFoundError:
                    break
                except OSError:
                    continue
            else:
                raise OSError(f"cannot list {d}")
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
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + f".tmp.{os.getpid()}"
            with open(tmp, "w") as fh:
                json.dump(s, fh, indent=1)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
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


def record_failures(r, stage, lists, rc_dir=None, breaker_min=5, breaker_frac=0.5, out=print):
    """Judge one pass; returns EXIT_DONE or EXIT_BREAKER (then nothing is recorded)."""
    charged = []                                       # (stem, note, log, fresh)
    killed = never = ended = ended_fresh = bad_input = 0
    setup_fail, proc_ended, wdir = [], 0, None
    for lf in lists:
        if not os.path.exists(lf):
            continue
        entries = [l.strip() for l in open(lf) if l.strip()]
        if stage == "fits":
            d = rc_dir or os.path.dirname(os.path.abspath(lf))
            wdir = wdir or d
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
                    bad_input += 1
                    ended += 1
                    ended_fresh += fresh
                elif kind == "failed":                 # the fit ended and said why
                    ended += 1
                    ended_fresh += fresh
                    charged.append((fit.stem, f"status {detail}", log, fresh))
                elif fit.state in ("FIT", "POST"):
                    if rc is None and not postrun and os.path.exists(os.path.join(d, "fitq", base)):
                        never += 1                     # still in the fit queue: no worker took it
                    elif rc is None:
                        killed += 1
                    else:
                        ended += 1
                        ended_fresh += fresh
                        what = "postprocessing rerun" if postrun else "fit"
                        charged.append((fit.stem, f"{what} exit {rc} without its output "
                                        f"(still {fit.state})", log, fresh))
                else:
                    ended += 1
                    ended_fresh += fresh
        else:
            rc = _rc(lf + ".rc")
            try:
                started = [l.strip() for l in open(lf + ".started") if l.strip()]
            except FileNotFoundError:
                started = []
            log = os.path.join(r.local or r.res, "spectra_logs",
                               f"{os.path.basename(os.path.dirname(os.path.abspath(lf)))}."
                               f"{os.path.basename(lf)}.log")
            if rc is not None and entries:             # a drain that had nothing to do is no evidence
                proc_ended += 1
                if rc != 0 and not started:
                    setup_fail.append((lf, rc, log))
            for i, path in enumerate(entries):
                stem = path[:-len("_post.h5")]
                if post_state(path) == "spectra":
                    if rc is not None and path in started:
                        ended += 1
                        ended_fresh += r.fails(stem).get("spectra", 0) == 0
                    continue
                if rc is None:
                    killed += 1
                elif path in started:
                    fresh = r.fails(stem).get("spectra", 0) == 0
                    ended += 1
                    ended_fresh += fresh
                    last = path == started[-1]
                    charged.append((stem, f"spectra process exit {rc}; "
                                    f"{'was working on it' if last else 'finished it'} without spectra",
                                    log, fresh))
                # never started: not charged
    if stage == "fits" and wdir:                       # fit workers that ended before taking a fit
        for n, rc, took in _workers(wdir):
            proc_ended += 1
            if rc != 0 and not took:
                setup_fail.append((n, rc, os.path.join(wdir, n + ".log")))
    n_fresh = sum(1 for c in charged if c[3])
    trip = n_fresh >= breaker_min and n_fresh >= breaker_frac * max(ended_fresh, 1)
    trip_setup = proc_ended >= 1 and len(setup_fail) == proc_ended
    procs = ("spectra process", "galaxy") if stage == "spectra" else ("fit worker", "fit")
    out(f"pipeline_status: {stage} pass: {ended} ended, {killed} killed before ending"
        + (f", {never} never taken from the queue" if never else "") + " (not counted),"
        f" {len(charged)} failed" + (f", {bad_input} BAD_INPUT" if bad_input else ""))
    if trip or trip_setup:
        out("!! CIRCUIT BREAKER: " + (
            f"{n_fresh} of the {ended_fresh} {stage} that ended in this pass (and had not failed "
            f"before) failed (threshold: >= {breaker_min} and >= {breaker_frac:.0%})" if trip else
            f"every {procs[0]} that ended ({proc_ended}) failed before starting any {procs[1]}")
            + ". The node or the setup is at fault, not the galaxies: NO failures recorded.")
        shown = [(os.path.basename(c[0]), c[1], c[2]) for c in charged[:3]] if trip else \
                [(os.path.basename(lf), f"exit {rc}", log) for lf, rc, log in setup_fail[:3]]
        for name, note, log in shown:
            out(f"   {name}: {note}; {log}:")
            for l in _error_lines(log):
                out(f"      | {l}")
        return EXIT_BREAKER
    for stem, note, log, _ in charged:
        r.add_fail(stem, stage, note, log)
        out(f"  failed: {os.path.basename(stem)} ({note})")
    if bad_input and ended and bad_input >= max(breaker_min, breaker_frac * ended):
        out(f"!! {bad_input} of {ended} fits are BAD_INPUT: check that the task list names the right "
            f"catalogue (BAD_INPUT is final; delete those jsons to retry them)")
    out(f"pipeline_status: {len(charged)} {stage} failure(s) recorded")
    return EXIT_DONE


# ------------------------------------------------------------------------- shards (job mode)
def validate_members(members, tmpdir):
    """A fit's state from its files' bytes (members = {suffix: bytes}), with the same checks as
    for files on disk: {"state", "spectra", "logZ", "reason"} or None if it is not finished."""
    raw = members.get(".json")
    if raw is None:
        return None
    kind, det, js = json_kind(raw)
    if kind == "bad_input":
        return {"state": "BAD_INPUT", "spectra": False, "reason": det}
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
    return {"state": "DONE", "spectra": st == "spectra", "logZ": js.get("logZ")}


def _write_local(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


def _extract(tarp, entry, stem, dest):
    """A packed fit's files back onto (node-local) disk, to continue it (e.g. add spectra)."""
    for suf, rec in entry["m"].items():
        _write_local(os.path.join(dest, stem + suf), SH.read_member(tarp, rec))


def prepare(r, spectra, job_ref="", verify=True, out=print):
    """Job start, on the element's node-local folder (r.local): repair (and check the crc32 of)
    the element's shard and copy its index; note the element's fits finished in the per-file
    layout of an older run (elsewhere.json); bring unfinished ones (packed without spectra while
    spectra are wanted; old-layout SPEC/POST) onto local disk so they continue instead of being
    refitted; mirror the failure counts and job counters. Refuses (EXIT_OVERLAP) if another shard
    of the run overlaps this element's lines (CHUNK or the array changed within a run); stops
    (EXIT_SHARED_IO) without changing anything if the shared filesystem keeps failing reads."""
    try:
        return _prepare(r, spectra, job_ref, verify, out)
    except SH.ShardIOError as e:
        out(f"prepare: STOPPED, the shared filesystem keeps failing: {e}. Nothing was changed; "
            "the element requeues and tries again")
        return EXIT_SHARED_IO


def _prepare(r, spectra, job_ref, verify, out):
    t0 = time.time()
    for d in ("res", "state", "work", "spectra_logs"):
        os.makedirs(os.path.join(r.local, d), exist_ok=True)
    sdir = SH.shard_dir(r.res)
    os.makedirs(sdir, exist_ok=True)
    others = [n for n in SH.list_shards(sdir) if n != r.shard
              and not (SH.name_range(n)[1] < r.first or SH.name_range(n)[0] > r.last)]
    if others:
        out(f"prepare: REFUSED: shard(s) {', '.join(others)} of this run overlap lines {r.first}-"
            f"{r.last} with other bounds: CHUNK (or the array's line ranges) changed within the run. "
            "Never change CHUNK within a run; use a new RUN name, or resubmit with the old CHUNK")
        return EXIT_OVERLAP
    tarp, idxp = SH.paths(sdir, r.shard)
    idx, notes = SH.repair(tarp, idxp, verify=verify, out=out,
                           validate=lambda st, pr, mem: validate_members(mem, os.path.join(r.local, "work")))
    _write_local(os.path.join(r.local, "index.json"), SH.index_bytes(idx))
    r.packed = {s: (e, r.shard) for s, e in idx["fits"].items()}
    own = {os.path.basename(r.stem(line)): line for line in r.lines}
    elsewhere, continued = {}, 0

    def take(s, e, name, tar):
        nonlocal continued
        if e.get("state") == "BAD_INPUT" or not spectra or e.get("spectra"):
            elsewhere[s] = {"state": e["state"], "reason": e.get("reason", ""), "from": name}
            return
        try:
            _extract(tar, e, s, os.path.dirname(r.stem(own[s])))
            continued += 1
        except SH.ShardError as err:
            out(f"prepare: {s} in shard {name} unreadable ({err}): it will be redone")

    for s, (e, name) in list(r.packed.items()):
        if s in own and e.get("state") == "DONE" and spectra and not e.get("spectra"):
            del r.packed[s]
            take(s, e, name, tarp)
    # fits of a run made before shards: RES/<PRIOR>/<stem>.* (read only)
    if any(os.path.isdir(os.path.join(r.res, line[2])) for line in r.lines):
        old = Run(r.root, r.run, r.tasklist, r.first, r.last, r.results_root, waits=r.waits,
                  load_shards=False)
        for s, line in own.items():
            if s in r.packed or s in elsewhere:
                continue
            f = old.classify(line, spectra=spectra, max_fails=10 ** 9)
            if f.state in ("DONE", "BAD_INPUT"):
                elsewhere[s] = {"state": f.state, "reason": f.reason, "from": "files"}
            elif f.state in ("SPEC", "POST"):
                dest = os.path.dirname(r.stem(line))
                for suf in (".json", "_post.h5", ".npz", "_draws.npz", ".log"):
                    if old.has(f.stem + suf):
                        with open(f.stem + suf, "rb") as fh:
                            _write_local(os.path.join(dest, s + suf), fh.read())
                continued += 1
    try:
        names = set(os.listdir(r.state_dir))
    except FileNotFoundError:
        names = set()
    mirrored = 0
    for n in [s + ".json" for s in own] + [f"job_{job_ref}.self_requeues", f"job_{job_ref}.breaker_trips"]:
        if n in names:
            with open(os.path.join(r.state_dir, n), "rb") as fh:
                _write_local(os.path.join(r.local, "state", n), fh.read())
            mirrored += n.endswith(".json")
    _write_local(os.path.join(r.local, "elsewhere.json"), json.dumps(elsewhere).encode())
    n_spec = sum(1 for e, _ in r.packed.values() if e.get("spectra"))
    out(f"prepare: shard {r.shard}: {len(r.packed)} fit(s) of this element packed ({n_spec} with "
        f"spectra){'; ' + '; '.join(notes) if notes else ''}; {len(elsewhere)} finished elsewhere; "
        f"{continued} continued from earlier files; failure records of {mirrored} fit(s); "
        f"{time.time() - t0:.1f} s")
    return EXIT_DONE


def _busy_stems(local):
    """Fits of the pass now running that have not ended (no exit code, no skip mark; a fit still
    waiting in the pass's fit queue counts too): their files may still be written, so they are not
    packed yet."""
    try:
        pd = open(os.path.join(local, "current_pass")).read().strip()
    except FileNotFoundError:
        return set()
    busy = set()
    for k in ("w.fit", "w.post"):
        try:
            lines = [l.split() for l in open(os.path.join(pd, k))]
        except FileNotFoundError:
            continue
        for f in lines:
            if len(f) == 4:
                b = f"{f[1]}_{f[2]}_seed{f[3]}"
                if not (os.path.exists(os.path.join(pd, b + ".rc")) or os.path.exists(os.path.join(pd, b + ".skip"))):
                    busy.add(b)
    return busy


def pack(r, spectra, job_ref="", lock_wait=600.0, max_fails=3, out=print):
    """Append the element's finished, validated, not yet packed fits (and the logs of finished
    spectra drains and fit workers) to its shard: one append, one fsync (shards.append). A fitted fit still waiting for its
    spectra (or whose spectra were given up) is packed too, without them, so that a requeue never
    loses a fit; it is packed again once it has them (the index keeps the newer entry). One
    packer at a time (a lock on node-local disk). Fits whose task is still running are left for
    the next pack."""
    import fcntl
    t0 = time.time()
    lockf = open(os.path.join(r.local, "pack.lock"), "w")
    while True:
        try:
            fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.time() - t0 > lock_wait:
                out(f"pack: another packer of this element is still running after {lock_wait:g} s; skipped")
                return EXIT_PACK_BUSY
            time.sleep(1.0)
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
    fits, extras = [], []
    for line in r.lines:
        fit = r.classify(line, spectra=spectra, max_fails=max_fails)
        base = os.path.basename(fit.stem)
        if base in busy:
            continue
        if fit.state == "GAVE_UP" and fit.reason in ("FIT", "POST"):   # its logs, for the diagnosis
            d = os.path.dirname(fit.stem)
            names, _, prev = r.listing(d)
            for suf in [".log", "_postprocess.log"] + [f".log.prev{k}" for k in range(1, prev.get(base, 0) + 1)]:
                member = f"failed_logs/{job_ref}/{base}{suf}"
                if base + suf in names and member not in idx["extra"]:
                    extras.append((member, os.path.join(d, base + suf)))
            continue
        if fit.state == "PACK":
            pass
        elif (fit.state == "SPEC" or (fit.state == "GAVE_UP" and fit.reason == "SPEC")) and base not in r.packed:
            fit.pack_as = "DONE"                   # fitted, spectra still to come: packed now so a
        else:                                      # requeue cannot lose the fit; packed again with them
            continue
        d = os.path.dirname(fit.stem)
        names, _, prev = r.listing(d)
        sufs = [".json", ".log", "_postprocess.log", "_draws.npz"] + \
            (["_post.h5"] if fit.pack_as == "DONE" else []) + \
            [f".log.prev{k}" for k in range(1, prev.get(base, 0) + 1)]
        files = [(suf, os.path.join(d, base + suf)) for suf in sufs if base + suf in names]
        info = {"state": fit.pack_as, "spectra": fit.spectra, "prior": line[2], "logZ": fit.logz}
        if fit.reason:
            info["reason"] = fit.reason
        fits.append((base, info, files))
    ld = os.path.join(r.local, "spectra_logs")
    for n in sorted(os.listdir(ld)) if os.path.isdir(ld) else []:
        pd, _, drain = n[:-len(".log")].partition(".")
        member = f"spectra_logs/{job_ref}/{n}"
        if n.endswith(".log") and member not in idx["extra"] and \
                os.path.exists(os.path.join(r.local, "work", pd, drain + ".rc")):
            extras.append((member, os.path.join(ld, n)))
    wd = os.path.join(r.local, "work")                 # fit workers' own logs, once their line ended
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
    _write_local(os.path.join(r.local, "index.json"), SH.index_bytes(idx))
    out(f"pack: {st['fits']} fit(s) and {st['extras']} log(s), {st['bytes'] / 1e6:.1f} MB -> "
        f"{r.shard}.tar: read {st['read_s']:.2f} s, write {st['write_s']:.2f} s, fsync "
        f"{st['fsync_s']:.2f} s, index {st['index_s']:.2f} s, total {time.time() - t0:.2f} s; "
        f"shard now {len(idx['fits'])} fit(s), {idx['length'] / 1e6:.1f} MB")
    for what, why in st["skipped"]:
        out(f"pack: {what} skipped ({why})")
    return EXIT_DONE


# ------------------------------------------------------------------------- main
def main(argv=None):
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
    p.add_argument("--shard", default=None, help="the element's shard (default <first>-<last>)")
    p.add_argument("--job-ref", default="", help="the element's <arrayjob>_<index>")
    p.add_argument("--prepare", action="store_true", help="job start (with --local): see prepare()")
    p.add_argument("--pack", action="store_true", help="job (with --local): see pack()")
    p.add_argument("--lock-wait", type=float, default=600.0, help="--pack: s to wait for another packer")
    a = p.parse_args(argv)
    if (a.prepare or a.pack) and not (a.local and a.first and a.last):
        p.error("--prepare and --pack need --local, --first and --last")
    try:
        r = Run(a.root, a.run, a.tasklist, a.first, a.last, a.results_root, local=a.local,
                shard=a.shard, verify=a.verify)
    except TaskListError as e:
        print(f"pipeline_status: MALFORMED TASK LIST: {e}")
        return EXIT_BAD_TASKLIST
    if a.prepare:
        return prepare(r, bool(a.spectra), a.job_ref)
    if a.pack:
        return pack(r, bool(a.spectra), a.job_ref, a.lock_wait, a.max_fails)

    if a.record_failures:
        stage, lists = a.record_failures[0], a.record_failures[1:]
        if stage not in ("fits", "spectra"):
            p.error("--record-failures STAGE must be fits or spectra")
        return record_failures(r, stage, lists, a.rc_dir, a.breaker_min, a.breaker_frac)

    keys = ("DONE", "FIT", "POST", "SPEC", "BAD_INPUT", "GAVE_UP") + (("PACK",) if r.local else ())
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
    for f in counts["GAVE_UP"]:
        hist = r.fails(f.stem).get("history", [])
        print(f"  GAVE UP {' '.join(f.line)}: {hist[-1] if hist else ''} "
              f"(see {os.path.basename(f.stem)}.log*" + (", packed in the shard under failed_logs/)"
                                                         if r.n_shards or r.local else ")"))

    if a.write:
        if a.stage == "fits":
            for k, key in (("fit", "FIT"), ("post", "POST")):
                with open(f"{a.write}.{k}", "w") as fh:
                    fh.writelines(" ".join(f.line) + "\n" for f in counts[key])
            with open(f"{a.write}.spec", "w") as fh:          # galaxies waiting for spectra
                fh.writelines(f.stem + "_post.h5\n" for f in counts["SPEC"])
            if a.clean:
                n = sum(bool(r.prepare_refit(f)) for f in counts["FIT"] + counts["POST"])
                if n:
                    print(f"pipeline_status: removed the stale outputs of {n} fit(s) about to be redone")
        else:
            d, b = os.path.split(os.path.abspath(a.write))
            for f in os.listdir(d):
                if f.startswith(b + ".spec."):
                    os.remove(os.path.join(d, f))
            todo = [f.stem + "_post.h5" for f in counts["SPEC"]]
            k = min(a.nspec, len(todo))
            for j in range(k):
                with open(f"{a.write}.spec.{j}", "w") as fh:
                    fh.writelines(t + "\n" for t in todo[j::k])
    if counts["FIT"] or counts["POST"] or counts["SPEC"] or counts.get("PACK"):
        return EXIT_WORK_LEFT
    return EXIT_GAVE_UP if counts["GAVE_UP"] else EXIT_DONE


if __name__ == "__main__":
    sys.exit(main())
