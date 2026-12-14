"""The one shard reader (shards.read_fits) and its users, make_catalog.py and reweight.py
(pipeline_status.py's use of it is tested in test_pipeline_status.py). Seconds, no private data.

 1. read_fits: the newest copy of a fit wins across shards; a tar without its index and an
    unreadable index are reported, not fatal; a member cut short at the tar's end (its padding
    missing) is left out; with verify a damaged member is left out, and a damaged newest entry
    falls back to its intact "prev" entry.
 2. make_catalog.shard_sources over the same folder: no crash on the broken shards, the newest
    copy of each fit.
 3. reweight.iter_fits over the shard folder: a fit whose member is damaged is skipped with a
    warning, the others are read.

    python tests/test_shard_readers.py        -> ends RESULT: PASS or RESULT: FAIL
"""
import contextlib
import io
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import shards as SH                                                          # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


tmp = tempfile.mkdtemp()
files = os.path.join(tmp, "files")
os.makedirs(files)
sd = os.path.join(tmp, "run", "shards")
os.makedirs(sd)


def fake_fit(gid, version=1):
    stem = f"{gid}_production_seed0"
    p = os.path.join(files, f"{stem}.v{version}")
    with open(p + ".json", "w") as fh:
        json.dump({"status": "ok", "id": gid, "version": version, "pad": "x" * 600}, fh)
    with open(p + "_draws.npz", "wb") as fh:
        fh.write(os.urandom(900))
    return (stem, {"state": "DONE", "spectra": False, "prior": "production", "logZ": 1.0},
            [(".json", p + ".json"), ("_draws.npz", p + "_draws.npz")])


def set_packed(idxp, stem, when):
    idx = json.load(open(idxp))
    idx["fits"][stem]["packed_utc"] = when
    SH.write_atomic(idxp, SH.index_bytes(idx))


def damage(tarp, rec):
    off, size, _ = rec
    with open(tarp, "r+b") as fh:
        fh.seek(off + size // 2)
        fh.write(b"\0" * 16)


# shard A: fits 1, 2, 3; shard B: fit 1 again (newer) and fit 4
ta, ia = SH.paths(sd, SH.shard_name(1, 3))
SH.append(ta, ia, [fake_fit("1"), fake_fit("2"), fake_fit("3")], job="t")
tb, ib = SH.paths(sd, SH.shard_name(4, 6))
SH.append(tb, ib, [fake_fit("1", version=2), fake_fit("4")], job="t")
set_packed(ia, "1_production_seed0", "2026-01-01T00:00:00Z")
set_packed(ib, "1_production_seed0", "2026-01-02T00:00:00Z")
# shard C: a tar without its index; shard D: an index that is not JSON
open(SH.paths(sd, SH.shard_name(7, 9))[0], "wb").write(b"\0" * 1024)
open(SH.paths(sd, SH.shard_name(10, 12))[1], "w").write("{not json")
# fit 3 packed again in A (a new entry with a "prev"), its new member then damaged
SH.append(ta, ia, [fake_fit("3", version=2)], job="t")
damage(ta, json.load(open(ia))["fits"]["3_production_seed0"]["m"][".json"])
# fit 2's json damaged in place (no prev to fall back on)
damage(ta, json.load(open(ia))["fits"]["2_production_seed0"]["m"][".json"])
# shard B cut back to the end of fit 4's last member: its bytes are there, its padding is not
e4 = json.load(open(ib))["fits"]["4_production_seed0"]
end4 = max(o + n for o, n, c in e4["m"].values())
with open(tb, "r+b") as fh:
    fh.truncate(end4)

# 1. read_fits ---------------------------------------------------------------------------------
fits, problems, n_read = SH.read_fits(sd)
why = dict((n, w) for n, w in problems)
check("1a the newest copy of a fit wins across shards",
      fits["1_production_seed0"][1] == SH.shard_name(4, 6), f"{fits['1_production_seed0'][1]}")
check("1b a tar without its index, and an index that is not JSON, are reported (not fatal)",
      SH.shard_name(7, 9) in why and SH.shard_name(10, 12) in why and n_read == 2, f"{problems}")
check("1c a member whose tar padding is cut off is left out (the end counts the padding)",
      "4_production_seed0" not in fits
      and any("4_production_seed0: beyond the end of the tar" in w for n, w in problems), f"{problems}")
check("1d without verify, damaged bytes inside the tar are not noticed",
      "2_production_seed0" in fits and fits["3_production_seed0"][0].get("prev") is not None)
fv, pv, _ = SH.read_fits(sd, verify=True)
check("1e with verify, a damaged member is left out",
      "2_production_seed0" not in fv and any("2_production_seed0" in w for n, w in pv))
e3 = fv.get("3_production_seed0", (None,))[0]
check("1f with verify, a damaged newest entry falls back to its intact previous entry",
      e3 is not None and "prev" not in e3
      and json.loads(SH.read_member(ta, e3["m"][".json"]))["version"] == 1)
fk, pk, nk = SH.read_fits(sd, keep=lambda name: name == SH.shard_name(1, 3))
check("1g keep: only the shards asked for", nk == 1 and not pk
      and all(name == SH.shard_name(1, 3) for e, name in fk.values()))

# 2. make_catalog ------------------------------------------------------------------------------
import make_catalog as MC                                                     # noqa: E402
buf = io.StringIO()
try:
    with contextlib.redirect_stdout(buf):
        src = MC.shard_sources(tmp)
    err = None
except Exception as e:                         # noqa: BLE001
    src, err = {}, e
key1 = os.path.join(tmp, "run", "production", "1_production_seed0")
check("2a make_catalog.shard_sources: no crash on the broken shards; they are reported",
      err is None and "WARNING" in buf.getvalue(), f"{err!r}")
check("2b make_catalog.shard_sources: the newest copy of each fit",
      err is None and src[key1][1][1] == tb, f"{src.get(key1)}")

# 3. reweight ----------------------------------------------------------------------------------
import reweight as RW                                                         # noqa: E402
buf = io.StringIO()
try:
    with contextlib.redirect_stdout(buf):
        got = [(s, js["version"]) for s, js, dr in RW.iter_fits(sd)]
    err = None
except Exception as e:                         # noqa: BLE001
    got, err = [], e
check("3a reweight.iter_fits: the damaged fit is skipped with a warning, the rest read",
      err is None and dict(got) == {"1_production_seed0": 2, "3_production_seed0": 1}
      and "2_production_seed0" in buf.getvalue(), f"{got} {err!r}")

print(f"\nRESULT: {'FAIL' if FAILS else 'PASS'}" + (f" ({len(FAILS)} failed: {FAILS})" if FAILS else ""))
