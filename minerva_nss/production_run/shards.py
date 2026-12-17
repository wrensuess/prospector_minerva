"""One results file per job-array element ("shard"): an uncompressed tar of the element's
finished fits plus a small JSON index next to it. Written by pipeline_status.py --pack (the
job's packer), read by pipeline_status.py (status), make_catalog.py and anyone with `tar`.

    RESULTS_ROOT/<RUN>/shards/<first>-<last>.tar        the fits' files, as tar members named
                                                        <PRIOR>/<ID>_<PRIOR>_<BANDSET>_seed<S><suffix>
                                                        (suffix .json, _post.h5, .log, ...):
                                                        `tar -xf` gives the per-file layout back
    RESULTS_ROOT/<RUN>/shards/<first>-<last>.idx.json   which fits are in it, their state, and
                                                        where each member's bytes are

Why a tar: it is append-only. An append writes new members after the committed length and never
touches earlier bytes, so a process killed while appending can only leave junk after the
committed length, which the next append (or repair()) cuts off. Standard library only.

Append (append()): truncate the tar to the index's committed length; write the new members;
write tar's 1024-byte end marker (not counted in the length, overwritten by the next append);
fsync the tar ONCE; then replace the index atomically (temporary file, fsync, rename). The index
is the commit record: it never names bytes that are not on disk. A crash between the fsync and
the rename leaves the old index, i.e. the fits of that append are simply not there yet.

Index (JSON): {"format", "name", "length" (committed bytes), "appends", "updated_utc",
"fits": {stem: {"state": "DONE" | "BAD_INPUT", "spectra": bool, "prior", "logZ", "reason",
"config_used", "prior_sha256", "band_set", "job", "packed_utc", "m": {suffix: [offset, size, crc32]},
"prev": the entry it replaced}},
"extra": {member: [offset, size, crc32]}}. config_used, prior_sha256 and band_set come from the fit's
json (fit_record): the sha256 of the run config it was made under (None without one), its prior
file's content hash and its band set, so a fit can be checked against a config from its index
entry alone; an entry written before they existed has none of them (no config). A fit packed again (e.g. spectra added later) gets a
new entry pointing at its new members and keeps the replaced one as "prev" (used if the new one is
found damaged); tar keeps both copies, `tar -x` (which keeps the last) the newer one.

Repair (repair(), at an element's start):
  tar longer than the length          -> cut back (a killed append)
  tar shorter (cut short)             -> fits whose bytes lie beyond its end are dropped
  a member's crc32 differs (e.g. a    -> the fit is dropped, or its "prev" entry used if intact
  zero-filled tail that still opens)
  a read error that persists (a       -> ShardIOError; nothing is dropped or cut
  network filesystem failing)
  a temporary index left by a pack    -> removed
  killed before its rename
  index missing or unreadable while   -> rebuilt by scanning the tar's headers, each fit
  a tar exists                           re-validated by the caller's check
Dropped fits are simply redone.
"""
import io
import json
import os
import re
import tarfile
import time
import zlib

from minerva_nss.utils import retry, write_atomic

FORMAT = "nss-shard 1"
BLOCK = 512
END_MARKER = b"\0" * (2 * BLOCK)
#: member suffixes of one fit, longest first (so "_post.h5" is not read as ".h5" of "_post")
SUFFIXES = ("_postprocess.log", "_draws.npz", "_post.h5", ".json", ".log")
PREV_LOG = re.compile(r"\.log\.prev\d+$")
NAME_RE = re.compile(r"^(\d+)-(\d+)$")


#: the keys of an index entry that describe the fit (append copies them from the fit's info)
ENTRY_KEYS = ("state", "spectra", "prior", "logZ", "reason", "config_used", "prior_sha256", "band_set")


def fit_record(js):
    """The index entry's keys taken from a fit's json (dict): config_used (the run config's
    sha256, or None), prior_sha256 (prior.file_sha256) and band_set (photometry.band_set)."""
    m = js.get("config_used")
    return {"config_used": m.get("sha256") if isinstance(m, dict) else (m or None),
            "prior_sha256": (js.get("prior") or {}).get("file_sha256"),
            "band_set": (js.get("photometry") or {}).get("band_set")}


class ShardError(Exception):
    """The shard's bytes are wrong (cut short, crc32 differs, not an index): what it names is redone."""


class ShardIOError(Exception):
    """The shared filesystem would not read or write (retried): nothing is judged, dropped or cut;
    the caller stops (the element requeues and tries again later). Not a ShardError."""


class ShardConflict(Exception):
    """The shard was changed by another writer since this element last committed: not appended to."""


#: waits (s) between retries of a read that raised OSError (a transient error of a network
#: filesystem); after the last one the error is a ShardIOError
READ_WAITS = (0.5, 2.0, 5.0)


def _retry(fn, what):
    """fn() with utils.retry; an error that persists becomes a ShardIOError (FileNotFoundError
    passes through)."""
    try:
        return retry(fn, READ_WAITS)
    except FileNotFoundError:
        raise
    except OSError as e:
        raise ShardIOError(f"{what}: {e!r} (after {len(READ_WAITS) + 1} tries)")


def shard_name(first, last):
    return f"{int(first):07d}-{int(last):07d}"


def name_range(name):
    """(first, last) of a shard name, or None if it is not one."""
    m = NAME_RE.match(name)
    return (int(m.group(1)), int(m.group(2))) if m else None


def shard_dir(res):
    return os.path.join(res, "shards")


def paths(sdir, name):
    return os.path.join(sdir, name + ".tar"), os.path.join(sdir, name + ".idx.json")


def list_shards(sdir):
    """Names of the shards in sdir (from their index files or tars), sorted; one listing."""
    try:
        with os.scandir(sdir) as it:
            names = {e.name for e in it}
    except FileNotFoundError:
        return []
    out = set()
    for n in names:
        for ext in (".idx.json", ".tar"):
            if n.endswith(ext) and name_range(n[:-len(ext)]):
                out.add(n[:-len(ext)])
    return sorted(out)


def split_member(member):
    """'<PRIOR>/<stem><suffix>' -> (prior, stem, suffix); None for other members."""
    prior, _, base = member.rpartition("/")
    if not prior or "/" in prior:
        return None
    m = PREV_LOG.search(base)
    if m:
        return prior, base[:m.start()], base[m.start():]
    for s in SUFFIXES:
        if base.endswith(s):
            return prior, base[:-len(s)], s
    return None


def _padded(n):
    return -(-n // BLOCK) * BLOCK


def new_index(name):
    return {"format": FORMAT, "name": name, "length": 0, "appends": 0, "updated_utc": None,
            "fits": {}, "extra": {}}


def read_index(idx_path):
    """The index dict; None if the file does not exist. Raises ShardError if it exists but is not
    an index (truncated, corrupt; never silently empty), ShardIOError if it cannot be read."""
    def rd():
        with open(idx_path, "rb") as fh:
            return fh.read()
    try:
        raw = _retry(rd, idx_path)
    except FileNotFoundError:
        return None
    try:
        idx = json.loads(raw)
    except ValueError as e:
        raise ShardError(f"{idx_path}: not valid JSON ({e.__class__.__name__}: truncated or corrupt)")
    if not isinstance(idx, dict) or idx.get("format") != FORMAT or not isinstance(idx.get("fits"), dict):
        raise ShardError(f"{idx_path}: not a shard index of format {FORMAT!r}")
    idx.setdefault("extra", {})
    return idx


def index_bytes(idx):
    return json.dumps(idx, separators=(",", ":"), allow_nan=False).encode()


def _header(member, size, mtime):
    ti = tarfile.TarInfo(member)
    ti.size, ti.mtime, ti.mode, ti.type = size, int(mtime), 0o644, tarfile.REGTYPE
    return ti.tobuf(format=tarfile.PAX_FORMAT)


def _utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def committed(idx):
    """What identifies the state an element last committed: (appends, length)."""
    return [int(idx.get("appends", 0)), int(idx.get("length", 0))]


def append(tar_path, idx_path, fits, extras=(), job="", expect=None):
    """Append fits to the shard, crash-safely (module doc). fits: list of
    (stem, info, files): info = {"state", "spectra", "prior", "logZ", "reason", "config_used",
    "prior_sha256", "band_set"} (ENTRY_KEYS; those absent are left out), files = list of
    (suffix, local path); extras: list of (member name, local path). One fit's files are in memory
    at a time (read, crc32, written). A fit whose files cannot all be read is skipped (and
    returned in "skipped"). expect: committed() of the index this element last wrote or read; if
    the shared index differs (another writer), ShardConflict and nothing is written. A tar
    without its index is refused (repair() first). Returns the new index and timings."""
    t0 = time.time()
    idx = read_index(idx_path)
    if idx is None:
        if os.path.exists(tar_path) and os.path.getsize(tar_path) > 0:
            raise ShardError(f"{tar_path} exists but its index does not: repair() it first")
        idx = new_index(os.path.basename(idx_path)[:-len(".idx.json")])
    if expect is not None and committed(idx) != list(expect):
        raise ShardConflict(f"{idx_path}: {committed(idx)} (appends, length) on disk, this element "
                            f"last committed {list(expect)}: another job writes this shard")
    L = int(idx["length"])
    groups = [(stem, info, [(suf, f"{info['prior']}/{stem}{suf}", p) for suf, p in files])
              for stem, info, files in fits] + [(None, None, [(m, m, p)]) for m, p in extras]
    placed, skipped = {}, []
    nbytes = 0
    t_read = t_write = 0.0
    fd = os.open(tar_path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        if os.fstat(fd).st_size < L:
            raise ShardError(f"{tar_path} is shorter ({os.fstat(fd).st_size} B) than its index's "
                             f"committed length {L} B: repair() it first")
        os.ftruncate(fd, L)                      # whatever a killed append left after L
        os.lseek(fd, L, os.SEEK_SET)
        pos = L
        now = time.time()
        for stem, info, mem in groups:
            t1 = time.time()
            got = []
            try:
                for key, member, p in mem:
                    with open(p, "rb") as fh:
                        got.append((key, member, fh.read()))
            except OSError as e:
                skipped.append((stem or mem[0][0], repr(e)))
                continue
            t2 = time.time()
            t_read += t2 - t1
            for key, member, data in got:
                h = _header(member, len(data), now)
                _write_all(fd, h)
                _write_all(fd, data)
                _write_all(fd, b"\0" * (_padded(len(data)) - len(data)))
                placed[(stem, key)] = [pos + len(h), len(data), zlib.crc32(data)]
                pos += len(h) + _padded(len(data))
                nbytes += len(data)
            del got
            t_write += time.time() - t2
        t2 = time.time()
        _write_all(fd, END_MARKER)
        t_write += time.time() - t2
        t2 = time.time()
        os.fsync(fd)                             # the one fsync of the data
        t_fsync = time.time() - t2
    finally:
        os.close(fd)
    t3 = time.time()
    when = _utc()
    skipped_names = {s for s, _ in skipped}
    n_fits = 0
    for stem, info, files in fits:
        if stem in skipped_names:
            continue
        n_fits += 1
        e = {k: info[k] for k in ENTRY_KEYS if k in info}
        e.update(job=job, packed_utc=when, m={s: placed[(stem, s)] for s, _ in files})
        old = idx["fits"].get(stem)
        if old is not None:                      # kept: used if the new entry is ever found damaged
            e["prev"] = {k: v for k, v in old.items() if k != "prev"}
        idx["fits"][stem] = e
    n_x = 0
    for member, _ in extras:
        if (None, member) in placed:
            idx["extra"][member] = placed[(None, member)]
            n_x += 1
    idx.update(length=pos, appends=int(idx["appends"]) + 1, updated_utc=when)
    write_atomic(idx_path, index_bytes(idx))
    t_index = time.time() - t3
    return idx, {"fits": n_fits, "extras": n_x, "bytes": nbytes, "read_s": t_read, "write_s": t_write,
                 "fsync_s": t_fsync, "index_s": t_index, "total_s": time.time() - t0,
                 "skipped": skipped}


def _write_all(fd, buf):
    mv = memoryview(buf)
    while mv:
        n = os.write(fd, mv)
        mv = mv[n:]


def read_member(tar_path, rec, verify=True, fh=None):
    """The bytes of one member, rec = [offset, size, crc32]. Raises ShardError if they cannot be
    read in full (the file ends first) or (verify) their crc32 differs, after reading them once
    more to be sure; ShardIOError if the read itself keeps failing (OSError, retried)."""
    off, size, crc = rec

    def rd(f):
        f.seek(off)
        return f.read(size)

    def once(first):
        if fh is not None and first:
            return _retry(lambda: rd(fh), f"{tar_path} at {off}")

        def fresh():
            with open(tar_path, "rb") as f:
                return rd(f)
        return _retry(fresh, f"{tar_path} at {off}")

    for k in (0, 1):
        data = once(k == 0)
        if len(data) != size:
            why = f"member at {off} cut short ({len(data)} of {size} B)"
        elif verify and zlib.crc32(data) != crc:
            why = f"member at {off} damaged (crc32 differs)"
        else:
            return data
    raise ShardError(f"{tar_path}: {why}")


def rebuild(tar_path, validate, name):
    """A new index from the tar alone: every complete member read in order, grouped by fit; a
    zeroed or invalid stretch inside is skipped (tar's ignore_zeros), so members after it are
    still found; validate(stem, prior, members) with members = {suffix: bytes} returns the fit's
    info dict (as for append) or None (not a finished fit). The length is the end of the last
    complete member. A read error raises ShardIOError (nothing is decided on a partial scan)."""
    idx = new_index(name)
    groups, extra, end = {}, {}, 0
    size = _retry(lambda: os.path.getsize(tar_path), tar_path)
    try:
        with open(tar_path, "rb") as fh:
            tf = tarfile.open(fileobj=fh, mode="r:", ignore_zeros=True)
            while True:
                try:
                    ti = tf.next()
                except (tarfile.TarError, EOFError):
                    break                            # a header cut short at the end
                if ti is None:
                    break
                if not ti.isfile():
                    continue
                if ti.offset_data + ti.size > size:
                    break                            # this member's data was cut short
                fh.seek(ti.offset_data)
                data = fh.read(ti.size)
                rec = [ti.offset_data, ti.size, zlib.crc32(data)]
                sp = split_member(ti.name)
                if sp is None:
                    extra[ti.name] = rec
                else:
                    prior, stem, suffix = sp
                    groups.setdefault((prior, stem), {})[suffix] = (rec, data)
                end = max(end, ti.offset_data + _padded(ti.size))
    except OSError as e:
        raise ShardIOError(f"{tar_path}: read error while rebuilding its index ({e!r})")
    for (prior, stem), mem in groups.items():
        info = validate(stem, prior, {s: d for s, (r, d) in mem.items()})
        if info is None:
            continue
        idx["fits"][stem] = dict(info, prior=prior, job="rebuilt", packed_utc=_utc(),
                                 m={s: r for s, (r, d) in mem.items()})
    idx["extra"] = extra
    idx["length"] = end
    return idx


def _ends(e):
    return max((o + _padded(s) for o, s, c in e["m"].values()), default=0)


def _check(tar_path, e, size, fh):
    """None if every member of entry e is within the file and reads back with its crc32, else
    why not (ShardIOError propagates: nothing is judged on a read error)."""
    if _ends(e) > size:
        return "beyond the end of the tar"
    for rec in e["m"].values():
        try:
            read_member(tar_path, rec, verify=True, fh=fh)
        except ShardError as err:
            return str(err)
    return None


def read_fits(sdir, keep=None, verify=False):
    """Every fit packed in the shards of folder sdir, for readers (pipeline_status.py's status,
    make_catalog.py, reweight.py); nothing is changed on disk. A damaged shard or fit is reported
    and left out, never fatal. Returns (fits, problems, n_read):
      fits      {stem: (entry, shard name)}: the newest copy of each fit (the latest packed_utc;
                a tie goes to the later shard name). An entry is used only if all its members end
                within the tar (and, with verify, read back with their crc32); if not, its "prev"
                entry is used when that one passes, else the fit is left out.
      problems  [(shard name, why)] for each shard or fit left out or partly used.
      n_read    how many shard indexes were read.
    keep(name) -> bool: read only those shards (default all)."""
    fits, problems, n_read = {}, [], 0
    for name in list_shards(sdir):
        if keep is not None and not keep(name):
            continue
        tarp, idxp = paths(sdir, name)
        try:
            idx = read_index(idxp)
        except (ShardError, ShardIOError) as e:
            problems.append((name, str(e)))
            continue
        if idx is None:
            problems.append((name, "a tar without its index (the element repairs it when it runs again)"))
            continue
        n_read += 1
        try:
            size = os.path.getsize(tarp)
        except OSError as e:
            problems.append((name, f"its tar cannot be read ({e!r})"))
            continue
        if size < int(idx["length"]):
            problems.append((name, f"tar shorter than its index ({size} of {idx['length']} B); "
                                   "fits beyond its end not counted"))
        with (open(tarp, "rb") if verify else io.BytesIO()) as fh:
            for s, e in sorted(idx["fits"].items()):
                for cand in (e, e.get("prev")):    # a damaged newest entry: the intact older one
                    if cand is None:
                        continue
                    if _ends(cand) > size:
                        why = "beyond the end of the tar"
                    elif not verify:
                        why = None
                    else:
                        try:
                            why = _check(tarp, cand, size, fh)
                        except ShardIOError as err:
                            why = f"unreadable ({err})"
                    if why is None:
                        old = fits.get(s)
                        if old is None or str(cand.get("packed_utc")) >= str(old[0].get("packed_utc")):
                            fits[s] = (cand, name)
                        break
                    problems.append((name, f"{s}: {why}; " + (
                        "its previous entry is checked" if cand is e and e.get("prev") else "not counted")))
    return fits, problems, n_read


def repair(tar_path, idx_path, verify=True, validate=None, out=print):
    """Bring a shard to a consistent state before its element appends to it (module doc).
    Returns (index, notes); the files are changed only if something was wrong. Only a fit whose
    bytes are missing (cut short) or wrong (crc32) is dropped (its previous entry, if it had one
    that is intact, is used instead); the tar is never cut below the end of a member that is
    kept. A read error that persists raises ShardIOError before anything is changed."""
    notes = []
    name = os.path.basename(idx_path)[:-len(".idx.json")]
    d, b = os.path.split(idx_path)
    stale_tmp = [t for t in _retry(lambda: os.listdir(d or "."), d) if t.startswith(b + ".tmp.")]
    have_tar = os.path.exists(tar_path)
    try:
        idx = read_index(idx_path)
    except ShardError as e:
        idx = None
        notes.append(f"index unreadable ({e})")
    if idx is None:
        if not have_tar:
            for t in stale_tmp:
                os.remove(os.path.join(d, t))
            return new_index(name), notes
        if validate is None:
            raise ShardError(f"{idx_path}: no usable index and no validator to rebuild it")
        idx = rebuild(tar_path, validate, name)
        notes.append(f"index rebuilt from the tar: {len(idx['fits'])} fits")
        changed = True
    else:
        changed = False
    size = _retry(lambda: os.path.getsize(tar_path), tar_path) if have_tar else 0
    L0 = int(idx["length"])
    bad, fixed = [], 0
    with (_retry(lambda: open(tar_path, "rb"), tar_path) if have_tar else io.BytesIO()) as fh:
        for s, e in list(idx["fits"].items()):
            if "prev" in e and _ends(e["prev"]) > size:
                del e["prev"]                         # the older copy lies beyond the tar's end
                fixed += 1
            if not verify and _ends(e) <= size:
                continue
            why = _check(tar_path, e, size, fh)
            if why is None:
                continue
            prev = e.get("prev")
            if prev is not None and (_ends(prev) <= size if not verify else _check(tar_path, prev, size, fh) is None):
                idx["fits"][s] = prev                 # the older, intact entry (e.g. before spectra)
                fixed += 1
                notes.append(f"{s}: {why}; its previous entry is used")
            else:
                del idx["fits"][s]
                bad.append(s)
                notes.append(f"{s}: {why}")
        bad_x = []
        for m, rec in list(idx["extra"].items()):
            o, n, c = rec
            if o + _padded(n) > size:
                bad_x.append(m)
            elif verify:
                try:
                    read_member(tar_path, rec, verify=True, fh=fh)
                except ShardError:
                    bad_x.append(m)
        for m in bad_x:
            del idx["extra"][m]
    if size < L0:
        notes.append(f"tar cut short ({size} of {L0} B): what lies beyond its end dropped")
    if bad or bad_x or fixed or size < L0:
        changed = True
        # never below the end of a kept member; the dropped fits' bytes are just dead space
        idx["length"] = max([_ends(e) for e in idx["fits"].values()]
                            + [_ends(e["prev"]) for e in idx["fits"].values() if "prev" in e]
                            + [o + _padded(n) for o, n, c in idx["extra"].values()] + [0])
    L = int(idx["length"])
    if have_tar and size != L + len(END_MARKER):
        if size > L0 + len(END_MARKER):
            notes.append(f"{size - L0 - len(END_MARKER)} B after the committed length (a killed append): cut off")
        elif L0 < size < L0 + len(END_MARKER):
            notes.append("the end marker cut short (a killed append): rewritten")
        fd = os.open(tar_path, os.O_RDWR)
        try:
            os.ftruncate(fd, L)
            os.lseek(fd, L, os.SEEK_SET)
            os.write(fd, END_MARKER)
            os.fsync(fd)
        finally:
            os.close(fd)
    if changed:
        idx["updated_utc"] = _utc()
        write_atomic(idx_path, index_bytes(idx))
    for t in stale_tmp:                          # a temporary index of a pack killed mid-rename
        os.remove(os.path.join(d, t))
        notes.append("a temporary index left by a killed pack removed")
    for n in notes:
        out(f"shard {name}: {n}")
    return idx, notes
