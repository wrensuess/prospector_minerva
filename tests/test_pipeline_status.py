"""Unit test of pipeline_status.py on synthetic run folders (no fitting): every state a killed,
crashed or half-written process can leave, and the bookkeeping the job script relies on.

 1. classification: missing / truncated / unreadable json; json "status" ok, timed_out, capped,
    nonfinite, bad_input, and files from before the status key (logZ, timed_out true); json
    without post (with / without a full .npz, and with a corrupt .npz); corrupt, truncated,
    truncated-but-openable (zero-filled tail), old-format, unreadable _post.h5; a _post.h5 whose
    logZ is not the json's (old json + new h5); spectra marked done but missing; post without
    spectra (wanted or not); complete;
 2. read-only by default: a status run without --clean changes nothing (temporary files, logs,
    outputs); --clean removes stale temporary files; --record-failures never cleans;
 3. --write --stage fits / spectra: the work lists, NSPEC chunks covering every SPEC galaxy once;
    with --clean the stale json/_post.h5/.npz/_draws.npz of a fit to be redone are removed, its
    log kept as .log.prev<k>, and a postprocessing rerun's invalid _post.h5 removed;
 4. --record-failures fits from evidence only: exit code file non-zero or zero without output ->
    failure; no exit code file (killed: preemption, mpirun's death) -> no failure; a json with
    status timed_out -> failure noted "timed_out"; BAD_INPUT never; MAX_FAILS gives up, give-ups
    survive across runs;
 5. circuit breaker: most fits of a pass fail -> exit 12, NOTHING recorded, diagnosis with log
    lines; a few failures -> recorded; fits that had already failed don't trip it; every fit
    worker that ended failed before taking a fit -> exit 12 (fits never taken from the queue are
    not charged); one worker that took a fit -> no trip, only its fit charged;
 6. spectra attribution: only galaxies a process that ended had started are charged; a killed
    process (no exit code) charges nothing; every process failing before its first galaxy trips
    the breaker;
 7. exit codes 0 / 10 / 11 / 12 / 13 (none is Python's own 1 or 2); BAD_INPUT alone gives 0;
    a malformed task-list line is reported with its line number;
 8. --results-root: a run outside <root>/results;
 9. one directory listing per results directory per invocation (the scan is linear);
10. the shard file (shards.py): appends read back byte for byte; `tar` reads it; a pack killed
    mid-write or before its index rename commits nothing and is cut off; a zero-filled member is
    caught by crc32; a cut-short tar loses only the fits beyond its end; a lost or truncated
    index is rebuilt from the tar;
11. by hand: fits in shards and in the per-file layout of older runs together; read-only (also
    with --verify, --list);
12. in a job (--local): prepare, PACK, pack (fits whose task has not ended are left), a second
    packer waits and gives up, a requeue between two packs (packed fits not redone, nothing
    charged), failures written to the shared .state and the node-local mirror, older per-file
    results counted as done; a fit worker's own log packed once its line has ended;
13. spectra drains: every queued galaxy done once with at most --slots computing; the final
    drains wait for the pass's fits, but not for fits no worker is left to take; a drain without
    a slot takes nothing; a SpecModel setup failure starts no galaxy;
14. the status by hand of a 230,000-fit run in 1,150 shards takes seconds.
15. shard robustness: a lasting read error stops repair and rebuild with nothing dropped or cut;
    a passing one is retried; rebuild finds the fits after a zeroed block; a re-packed fit whose
    newer copy is damaged keeps its older copy; a tar cut inside a log's padding is never cut
    into a kept member; append refuses with its index missing, or when another writer changed
    the shard;
16. in a job: a pack after another job wrote the shard is refused (exit 16) and the next run packs;
    prepare stops on a shard it cannot read (exit 17) and refuses overlapping shards (exit 18);
    an element's lines of a 720,000-line list read in milliseconds; a drain stops at its end time.
17. the run manifest: a run folder without one keeps the names without a band set (every test
    above); with --manifest, or the run folder's own manifest.json by hand, the names carry the
    band set; refused by hand (exit 19): a task list that is not the manifest's (sha256, lines;
    a catalogue, prior or seed it does not name), an edited prior file, another manifest in the
    run folder; finished fits made under another manifest (a shard index entry, an index entry
    written before the keys existed, a json named without a band set, a json of another band
    set) are OTHER_MANIFEST, never counted done, never in the work lists; in a job, --prepare
    refuses an element with such fits (in its shard or in the per-file layout) and --write a
    node-local json of another manifest (exit 19); the work lists' lines carry the band set; a
    packed index entry records manifest, prior_sha256 and band_set (pack and validate_members);
    `run_manifest check` checks the run folder's fit records.

    python tests/test_pipeline_status.py
Ends RESULT: PASS or RESULT: FAIL.
"""
import glob
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile

import h5py
import numpy as np

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the repository root
from minerva_nss.production_run import pipeline_status as PS   # noqa: E402

ok_all = True
NAMES = ["zred", "logmass", "dust2"]
NB = 5


def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{': ' + str(detail) if detail else ''}")


def make_json(stem, valid=True, logz=1.0, **extra):
    d = {"id": "x", "logZ": logz, "postprocess": {}}
    d.update(extra)
    if "status" in extra and extra["status"] == "bad_input":
        d.pop("logZ")
    s = json.dumps(d, indent=1)
    open(stem + ".json", "w").write(s if valid else s[:15])


def make_post(stem, version=PS.FORMAT_VERSION, spectra=False, corrupt=False, logz=1.0,
              spectra_broken=False):
    path = stem + "_post.h5"
    if corrupt:
        open(path, "wb").write(b"\x89HDF\r\n\x1a\n" + b"\0" * 100)
        return
    pc = np.array([16., 50., 84.])
    with h5py.File(path, "w") as f:
        f.attrs.update({"format_version": version, "logZ": logz, "percents": pc,
                        "spectra": "not computed"})
        nrow = 50                                          # the stored posterior's rows
        s = f.create_group("posterior")
        s.attrs["names"] = json.dumps(NAMES)
        s.create_dataset("q", data=np.ones((nrow, len(NAMES)), np.uint16), compression="gzip", shuffle=True)
        for k in ("logl", "logw", "loglike"):
            s.create_dataset(k, data=np.arange(nrow, dtype=np.float32) + 1)
        s.create_dataset("derived_q", data=np.ones((nrow, 5), np.uint16))
        d = f.create_group("draws")
        d.create_dataset("rows", data=np.sort(np.arange(PS.N_DRAWS) % nrow).astype(np.uint16))
        p = f.create_group("percentiles")
        for n in NAMES:
            p.create_dataset(n, data=np.ones(3))
        p.create_dataset("sfh", data=np.ones((10, 3)))
        b = f.create_group("bestfit")
        b.create_dataset("theta", data=np.ones(len(NAMES)))
        b.attrs["names"] = json.dumps(NAMES)
        b.create_dataset("model_flux", data=np.ones(NB))
        f.create_dataset("model_flux_percentiles", data=np.ones((NB, 3)))
        o = f.create_group("obs")
        o.create_dataset("bands", data=np.array([f"b{i}" for i in range(NB)], dtype=h5py.string_dtype()))
        for k in ("flux", "err"):
            o.create_dataset(k, data=np.ones(NB))
        o.create_dataset("valid", data=np.array([1, 1, 1, 0, 1], np.int8))
        f.create_group("fit").attrs["summary_json"] = json.dumps({"logZ": logz, "n_bands_used": 4})
        if spectra:
            g = f.create_group("spectra")
            g.attrs["wavelength_sha1"] = "0" * 40
            g.create_dataset("bestfit", data=np.ones(20, np.float32))
            g.create_dataset("percentiles", data=np.ones((20, 3), np.float32))
            g["percentiles"].attrs["percents"] = np.array([15.9, 50, 84.1])
            p.create_dataset("rest_UVJugi_colors", data=np.ones((4, 3)))
            p.create_dataset("rest_UVJugi_colors_map", data=np.ones(4))   # best fit, no percentile axis
            if not spectra_broken:
                d.create_dataset("rest_mags", data=np.ones((PS.N_DRAWS, 10), np.float32))
            f.attrs["spectra"] = PS.SPECTRA_DONE + " 2026-11-16"


def truncate_openable(path, frac=0.7):
    """Cut the file and pad it back with zeros: still opens, but its tail is gone."""
    b = open(path, "rb").read()
    open(path, "wb").write(b[:int(len(b) * frac)] + b"\0" * (len(b) - int(len(b) * frac)))


def make_npz(stem, corrupt=False):
    np.savez_compressed(stem + ".npz", theta=np.zeros((3, 2)), w=np.ones(3), names=np.array(["a", "b"]))
    if corrupt:
        b = open(stem + ".npz", "rb").read()
        open(stem + ".npz", "wb").write(b[: len(b) // 2])


def run(root, *args, run="t", tasks="tasks.txt"):
    p = subprocess.run([sys.executable, "-m", "minerva_nss.production_run.pipeline_status",
                        "--root", root, "--run", run, "--tasklist", tasks, *args],
                       capture_output=True, text=True, cwd=HERE)
    return p.returncode, p.stdout + p.stderr


def snapshot(d):
    return {os.path.relpath(f, d): os.path.getmtime(f) for f in glob.glob(os.path.join(d, "**", "*"), recursive=True)}


root = tempfile.mkdtemp()
res = os.path.join(root, "results", "t", "mass")
os.makedirs(res)
cases = {   # id: (setup, expected state with spectra wanted, without)
    "1": ("nothing", "FIT", "FIT"),
    "2": ("truncated json", "FIT", "FIT"),
    "3": ("json, no post, no npz", "FIT", "FIT"),
    "4": ("json, no post, npz", "POST", "POST"),
    "5": ("json, no post, corrupt npz", "FIT", "FIT"),
    "6": ("json, corrupt post, npz", "POST", "POST"),
    "7": ("json, old-format post", "FIT", "FIT"),
    "8": ("json, post without spectra", "SPEC", "DONE"),
    "9": ("json, post without spectra", "SPEC", "DONE"),
    "10": ("json, post with spectra", "DONE", "DONE"),
    "11": ("post with spectra, truncated json", "FIT", "FIT"),
    "12": ("status ok json, post with spectra", "DONE", "DONE"),
    "13": ("status timed_out json, post", "FIT", "FIT"),
    "14": ("status capped json, post", "FIT", "FIT"),
    "15": ("status nonfinite json, post", "FIT", "FIT"),
    "16": ("legacy json timed_out true, post", "FIT", "FIT"),
    "17": ("status bad_input json", "BAD_INPUT", "BAD_INPUT"),
    "18": ("status ok json without logZ", "FIT", "FIT"),
    "19": ("truncated-but-openable post (zero-filled tail), no npz", "FIT", "FIT"),
    "20": ("truncated-but-openable post, npz", "POST", "POST"),
    "21": ("post logZ differs from the json (old json + new post)", "FIT", "FIT"),
    "22": ("spectra marked done, rest_mags missing", "FIT", "FIT"),
    "23": ("post truncated (shorter file)", "FIT", "FIT"),
}
with open(os.path.join(root, "tasks.txt"), "w") as fh:
    for i in cases:
        fh.write(f"cat.fits {i} mass 0\n")
S = {i: os.path.join(res, f"{i}_mass_seed0") for i in cases}
make_json(S["2"], valid=False)
for i in ("3", "4", "5", "6", "7", "8", "9", "10", "19", "20", "21", "22", "23"):
    make_json(S[i])
make_npz(S["4"]); make_npz(S["5"], corrupt=True); make_npz(S["6"]); make_npz(S["20"])
make_post(S["6"], corrupt=True); make_post(S["7"], version=PS.FORMAT_VERSION - 1)
make_post(S["8"]); make_post(S["9"]); make_post(S["10"], spectra=True)
make_post(S["11"], spectra=True); make_json(S["11"], valid=False)
make_json(S["12"], status="ok"); make_post(S["12"], spectra=True)
for i, st in (("13", "timed_out"), ("14", "capped"), ("15", "nonfinite")):
    make_json(S[i], status=st); make_post(S[i], spectra=True)
make_json(S["16"], timed_out=True); make_post(S["16"], spectra=True)
make_json(S["17"], status="bad_input", reason="id 17 not in cat.fits")
make_json(S["18"], status="ok"); d18 = json.load(open(S["18"] + ".json")); d18.pop("logZ")
json.dump(d18, open(S["18"] + ".json", "w"))
for i in ("19", "20"):
    make_post(S[i], spectra=True); truncate_openable(S[i] + "_post.h5")
make_post(S["21"], spectra=True, logz=2.5)
make_post(S["22"], spectra=True, spectra_broken=True)
make_post(S["23"], spectra=True)
b = open(S["23"] + "_post.h5", "rb").read(); open(S["23"] + "_post.h5", "wb").write(b[:len(b) // 2])
open(S["3"] + ".log", "w").write("old log\n")
stale = [S["10"] + "_post.h5.tmp.123", S["10"] + "_post.h5.spectra_tmp.4", S["1"] + ".json.tmp.9"]
for f in stale:
    open(f, "w").write("junk")

# 1. classification
r = PS.Run(root, "t", "tasks.txt", waits=())
for want_spec, col in ((True, 1), (False, 2)):
    got = {line[1]: r.classify(line, spectra=want_spec).state for line in r.lines}
    wrong = {i: (cases[i][0], got[i], cases[i][col]) for i in cases if got[i] != cases[i][col]}
    check(f"1 classification (spectra {'wanted' if want_spec else 'not wanted'})", not wrong, str(wrong))
f19 = r.classify(r.lines[18])
check("1b truncated-but-openable _post.h5 is reported as damaged", any("damaged" in n for n in f19.notes), f19.notes)
f21 = r.classify(r.lines[20])
check("1c old json + new _post.h5 is not a valid pair", any("differs from the fit's json" in n for n in f21.notes), f21.notes)
check("1d legacy files: plain json with logZ and post is DONE (case 10), timed_out true is not (16)", True)
# unreadable file (present, permission denied): retried, then damaged, and said so
up = os.path.join(root, "unreadable")
os.makedirs(up)
make_json(os.path.join(up, "u")); make_post(os.path.join(up, "u"), spectra=True)
os.chmod(os.path.join(up, "u_post.h5"), 0)
if os.access(os.path.join(up, "u_post.h5"), os.R_OK):
    check("1e unreadable _post.h5 (skipped: running as root)", True)
else:
    import time as _t
    t0 = _t.time()
    st, det = PS.post_info(os.path.join(up, "u_post.h5"), waits=(0.05, 0.05))
    check("1e unreadable _post.h5: retried, then 'damaged' with 'unreadable' in the reason (not 'absent')",
          st == "damaged" and "unreadable" in det and _t.time() - t0 >= 0.1, f"{st}: {det[:60]}")
    os.chmod(os.path.join(up, "u_post.h5"), stat.S_IRUSR | stat.S_IWUSR)
    os.chmod(os.path.join(up, "u.json"), 0)
    k, det, _ = PS.json_info(os.path.join(up, "u.json"), waits=(0.01,))
    check("1f unreadable json: 'unreadable', not 'absent'", k == "unreadable", det[:60])
    os.chmod(os.path.join(up, "u.json"), stat.S_IRUSR | stat.S_IWUSR)
orig_checks, orig_to = PS._h5_checks, PS.H5_TIMEOUT
PS._h5_checks, PS.H5_TIMEOUT = (lambda f, js: __import__("time").sleep(30)), 1.0
st, det = PS.post_info(S["10"] + "_post.h5", waits=())
PS._h5_checks, PS.H5_TIMEOUT = orig_checks, orig_to
check("1h a _post.h5 that hangs the HDF5 reader: killed after H5_TIMEOUT, 'damaged'", st == "damaged"
      and "took more than" in det, f"{st}: {det}")
PS._h5_checks = lambda f, js: os._exit(0)
st, det = PS.post_info(S["10"] + "_post.h5", waits=())
PS._h5_checks = orig_checks
check("1i a _post.h5 that crashes the HDF5 reader: 'damaged'", st == "damaged" and "crashed" in det, det)
check("1g absent file is 'absent' / None", PS.json_info(os.path.join(up, "nope.json"))[0] == "absent"
      and PS.post_info(os.path.join(up, "nope_post.h5"))[0] is None)

# 2. read-only by default
before = snapshot(root)
rc, out = run(root, "--list")
rc, out = run(root, "--write", os.path.join(root, "ro"), "--stage", "fits")
after = snapshot(root)
new = set(after) - set(before)
check("2a status without --clean changes no file (only the work lists it was asked to write)",
      all(after.get(k) == v for k, v in before.items()) and new <= {"ro.fit", "ro.post", "ro.spec"}, sorted(new))
open(os.path.join(root, "none.txt"), "w").close()
rc, out = run(root, "--record-failures", "fits", os.path.join(root, "none.txt"))
check("2b --record-failures leaves temporary files alone", all(os.path.exists(f) for f in stale))
rc, out = run(root, "--write", os.path.join(root, "w"), "--stage", "fits", "--clean")
check("2c a status run with --clean removes the stale temporary files", not any(os.path.exists(f) for f in stale),
      [l for l in out.splitlines() if "stale" in l])

# 3. work lists and refit cleanup
fit = open(os.path.join(root, "w.fit")).read().split("\n")
post = open(os.path.join(root, "w.post")).read().split("\n")
fit_ids = sorted(l.split()[1] for l in fit if l)
post_ids = sorted(l.split()[1] for l in post if l)
want_fit = sorted(i for i in cases if cases[i][1] == "FIT")
check("3a fit list", fit_ids == want_fit, str(fit_ids))
check("3b postprocessing-rerun list", post_ids == ["20", "4", "6"], str(post_ids))
check("3c exit 10 while work is left", rc == 10, f"exit {rc}")
check("3d log of a fit to be redone kept as .log.prev1",
      os.path.exists(S["3"] + ".log.prev1") and not os.path.exists(S["3"] + ".log"))
gone = [i for i in ("11", "13", "21", "23") if not any(os.path.exists(S[i] + s) for s in (".json", "_post.h5"))]
check("3e stale json and _post.h5 of fits to be redone removed (no old json can pair with a new h5)",
      gone == ["11", "13", "21", "23"], gone)
check("3f stale .npz of a refit removed, kept for a postprocessing rerun; rerun's bad _post.h5 removed",
      not os.path.exists(S["5"] + ".npz") and os.path.exists(S["20"] + ".npz")
      and not os.path.exists(S["20"] + "_post.h5") and os.path.exists(S["20"] + ".json"))
check("3g BAD_INPUT json kept, not scheduled", os.path.exists(S["17"] + ".json") and "17" not in fit_ids)
rc, out = run(root, "--write", os.path.join(root, "w"), "--stage", "spectra", "--nspec", "10")
chunks = sorted(glob.glob(os.path.join(root, "w.spec.*")))
paths = [l.strip() for c in chunks for l in open(c) if l.strip()]
check("3h spectra lists: one chunk per galaxy when NSPEC > galaxies, each once",
      len(chunks) == 2 and sorted(paths) == sorted([S["8"] + "_post.h5", S["9"] + "_post.h5"]), str(chunks))
rc, out = run(root, "--write", os.path.join(root, "w"), "--stage", "spectra", "--nspec", "1")
chunks = sorted(glob.glob(os.path.join(root, "w.spec.*")))
check("3i NSPEC 1: one chunk with both, old chunks removed", len(chunks) == 1
      and len(open(chunks[0]).read().split()) == 2)

# 4. failures from evidence
rcd = os.path.join(root, "rc")
os.makedirs(rcd)
def rcf(i, code):
    open(os.path.join(rcd, f"{i}_mass_seed0.rc"), "w").write(f"{code}\n")
make_json(S["1"]); make_post(S["1"], spectra=True); rcf("1", 0)   # "1" got fitted in the pass
rcf("2", 1)                                    # crashed
rcf("3", 0)                                    # exit 0 without output
# "5": no rc file: killed (preemption / mpirun death)
make_json(S["7"], status="timed_out")          # "7": wrote a timed_out json (no rc: still counts)
rcf("4", 137)                                  # postprocessing rerun OOM-killed, no output
fl = [os.path.join(root, "w.fit"), os.path.join(root, "w.post")]
rc, out = run(root, "--record-failures", "fits", *fl, "--rc-dir", rcd)
r = PS.Run(root, "t", "tasks.txt", waits=())
F = {i: r.fails(S[i]) for i in cases}
check("4a a fit that succeeded is not counted", F["1"].get("fits", 0) == 0, F["1"])
check("4b crashed (exit 1) and exit-0-without-output counted", F["2"].get("fits") == 1 and F["3"].get("fits") == 1)
check("4c no exit code file (killed) is NOT counted", F["5"].get("fits", 0) == 0 and F["11"].get("fits", 0) == 0,
      f"{F['5']} {F['11']}")
check("4d a json with status timed_out counts, noted timed_out", F["7"].get("fits") == 1
      and "timed_out" in F["7"]["history"][-1], F["7"].get("history"))
check("4e failed postprocessing rerun counted", F["4"].get("fits") == 1, F["4"])
check("4f BAD_INPUT never counted", F["17"].get("fits", 0) == 0)
check("4g exit 0 and the killed fits reported as not counted", rc == 0 and "killed before ending" in out,
      [l for l in out.splitlines() if "pass:" in l])
for _ in range(2):
    run(root, "--record-failures", "fits", *fl, "--rc-dir", rcd)
rc, out = run(root, "--max-fails", "3", "--list")
check("4h after 3 failures: GAVE_UP", "GAVE_UP   2_mass_seed0" in out and "GAVE UP" in out,
      [l for l in out.splitlines() if "2_mass" in l][:1])

# 5. circuit breaker (fits)
broot = tempfile.mkdtemp()
bres = os.path.join(broot, "results", "t", "mass")
os.makedirs(bres)
brc = os.path.join(broot, "rc")
os.makedirs(brc)
with open(os.path.join(broot, "tasks.txt"), "w") as fh:
    for i in range(10):
        fh.write(f"cat.fits b{i} mass 0\n")
for i in range(10):
    open(os.path.join(bres, f"b{i}_mass_seed0.log"), "w").write(
        "starting\nFileNotFoundError: [Errno 2] No such file or directory: 'cat.fits'\n")
    open(os.path.join(brc, f"b{i}_mass_seed0.rc"), "w").write("1\n")
shutil.copy(os.path.join(broot, "tasks.txt"), os.path.join(broot, "w.fit"))
open(os.path.join(broot, "w.post"), "w").close()
bl = [os.path.join(broot, "w.fit"), os.path.join(broot, "w.post")]
rc, out = run(broot, "--record-failures", "fits", *bl, "--rc-dir", brc)
check("5a every fit of the pass failed: exit 12 (breaker)", rc == 12, f"exit {rc}")
check("5b breaker: no failure recorded", not os.path.exists(os.path.join(broot, "results", "t", ".state"))
      or not os.listdir(os.path.join(broot, "results", "t", ".state")))
check("5c breaker diagnosis shows the logs' error lines", "CIRCUIT BREAKER" in out and "No such file" in out,
      out.splitlines()[1][:100] if len(out.splitlines()) > 1 else out)
for i in range(6):                             # 4 of 10 fail: below 50% -> recorded
    make_json(os.path.join(bres, f"b{i}_mass_seed0"))
    make_post(os.path.join(bres, f"b{i}_mass_seed0"), spectra=True)
    open(os.path.join(brc, f"b{i}_mass_seed0.rc"), "w").write("0\n")
rc, out = run(broot, "--record-failures", "fits", *bl, "--rc-dir", brc)
check("5d 4 of 10 failed: normal, 4 recorded", rc == 0 and "4 fits failure(s) recorded" in out, out.splitlines()[-1])
rc, out = run(broot, "--record-failures", "fits", *bl, "--rc-dir", brc, "--breaker-min", "2")
check("5e the same 4 failing again (already failed before) don't trip the breaker", rc == 0, f"exit {rc}")
rc, out = run(broot, "--record-failures", "fits", *bl, "--rc-dir", brc, "--breaker-min", "2",
              "--breaker-frac", "0.3")
check("5f still exit 0 with lower thresholds: only fresh fits are judged", rc == 0, f"exit {rc}")
# fit workers (the job script's queue): every worker that ran failed before taking a fit
wroot = tempfile.mkdtemp()
os.makedirs(os.path.join(wroot, "results", "t", "mass"))
wpd = os.path.join(wroot, "pd")
os.makedirs(os.path.join(wpd, "fitq", ".taken"))
with open(os.path.join(wroot, "tasks.txt"), "w") as fh:
    for i in range(10):
        fh.write(f"cat.fits w{i} mass 0\n")
        open(os.path.join(wpd, "fitq", f"w{i}_mass_seed0"), "w").write(f"cat.fits w{i} mass 0 /x\n")
shutil.copy(os.path.join(wroot, "tasks.txt"), os.path.join(wpd, "w.fit"))
open(os.path.join(wpd, "workers"), "w").write("worker1\nworker2\nworker3\n")
for w in ("worker1", "worker2"):
    open(os.path.join(wpd, w + ".claimed"), "w").close()
    open(os.path.join(wpd, w + ".rc"), "w").write("1\n")
    open(os.path.join(wpd, w + ".log"), "w").write("affinity ...\nModuleNotFoundError: No module named 'jax'\n")
open(os.path.join(wpd, "worker3.rc"), "w").write("0\n")          # a line that found nothing to do
wl = [os.path.join(wpd, "w.fit")]
rc, out = run(wroot, "--record-failures", "fits", *wl, "--rc-dir", wpd)
check("5g every fit worker that ended failed before taking a fit: exit 12 (breaker), nothing recorded",
      rc == 12 and "every fit worker that ended (2) failed before starting any fit" in out
      and "No module named" in out and not os.path.exists(os.path.join(wroot, "results", "t", ".state")),
      f"exit {rc}: {out.strip()[:200]}")
check("5h ... and the fits left in the queue are reported as never taken, not charged",
      "10 never taken from the queue" in out, [l for l in out.splitlines() if "pass:" in l])
os.rename(os.path.join(wpd, "fitq", "w0_mass_seed0"), os.path.join(wpd, "fitq", ".taken", "w0_mass_seed0"))
open(os.path.join(wpd, "worker2.claimed"), "w").write("w0_mass_seed0\n")   # worker2 died during w0:
open(os.path.join(wpd, "w0_mass_seed0.rc"), "w").write("137\n")             # its line charged w0
rc, out = run(wroot, "--record-failures", "fits", *wl, "--rc-dir", wpd)
rw = PS.Run(wroot, "t", "tasks.txt", waits=())
check("5i one worker took a fit and died on it: no breaker, only that fit charged",
      rc == 0 and rw.fails(os.path.join(wroot, "results", "t", "mass", "w0_mass_seed0")).get("fits") == 1
      and "1 fits failure(s) recorded" in out and "9 never taken" in out, out.strip().splitlines()[-1])
shutil.rmtree(wroot, ignore_errors=True)

# 6. spectra attribution
sroot = tempfile.mkdtemp()
sres = os.path.join(sroot, "results", "t", "mass")
os.makedirs(sres)
with open(os.path.join(sroot, "tasks.txt"), "w") as fh:
    for i in range(8):
        fh.write(f"cat.fits s{i} mass 0\n")
SS = [os.path.join(sres, f"s{i}_mass_seed0") for i in range(8)]
for s in SS:
    make_json(s); make_post(s)
wd = os.path.join(sroot, "work")
os.makedirs(wd)
L0, L1 = os.path.join(wd, "w.spec.0"), os.path.join(wd, "w.spec.1")
open(L0, "w").writelines(s + "_post.h5\n" for s in SS[:4])
open(L1, "w").writelines(s + "_post.h5\n" for s in SS[4:])
make_post(SS[0], spectra=True)                     # list 0: s0 done, s1 started and not, s2 working
open(L0 + ".started", "w").writelines(s + "_post.h5\n" for s in SS[:3])
open(L0 + ".rc", "w").write("137\n")               # OOM-killed while on s2; s3 never started
open(L1 + ".started", "w").writelines(s + "_post.h5\n" for s in SS[4:6])   # list 1: no rc: killed
rc, out = run(sroot, "--record-failures", "spectra", L0, L1)
rs = PS.Run(sroot, "t", "tasks.txt")
sf = [rs.fails(s).get("spectra", 0) for s in SS]
check("6a only galaxies an ended process had started are charged (s1 finished w/o output, s2 being worked on)",
      sf == [0, 1, 1, 0, 0, 0, 0, 0] and rc == 0, sf)
check("6b the note says which", "was working on it" in json.dumps(rs.fails(SS[2])) and
      "finished it" in json.dumps(rs.fails(SS[1])))
sroot2 = tempfile.mkdtemp()
shutil.copytree(os.path.join(sroot, "results"), os.path.join(sroot2, "results"))
shutil.rmtree(os.path.join(sroot2, "results", "t", ".state"))
shutil.copy(os.path.join(sroot, "tasks.txt"), sroot2)
wd2 = os.path.join(sroot2, "work"); os.makedirs(wd2)
for k, part in ((0, SS[:4]), (1, SS[4:])):
    L = os.path.join(wd2, f"w.spec.{k}")
    open(L, "w").writelines(s.replace(sroot, sroot2) + "_post.h5\n" for s in part)
    open(L + ".rc", "w").write("1\n")              # failed at SpecModel setup, started nothing
rc, out = run(sroot2, "--record-failures", "spectra", *sorted(glob.glob(os.path.join(wd2, "w.spec.?"))))
check("6c every spectra process failed before its first galaxy: breaker (12), nothing charged",
      rc == 12 and not os.path.exists(os.path.join(sroot2, "results", "t", ".state")), f"exit {rc}")

# 7. exit codes
for i in cases:
    if i in ("2", "17"):
        continue
    make_json(S[i]); make_post(S[i], spectra=True)
rc, out = run(root)
st = {l.split()[1].split("_")[0]: l.split()[0] for l in run(root, "--list")[1].splitlines() if "_mass_seed0" in l}
gave = sorted(i for i, s in st.items() if s == "GAVE_UP")
check("7a exit 11 when only given-up (and BAD_INPUT) fits are left", rc == 11 and gave == ["2"], f"exit {rc}, gave up {gave}")
check("7b BAD_INPUT listed with its reason", "BAD_INPUT cat.fits 17 mass 0: id 17 not in cat.fits" in out)
make_json(S["2"]); make_post(S["2"], spectra=True)
rc, out = run(root)
check("7c exit 0 when everything is DONE or BAD_INPUT (a given-up fit that got done counts as done)",
      rc == 0, out.splitlines()[0])
open(os.path.join(root, "bad.txt"), "w").write("cat.fits 1 mass 0\n\ncat.fits 2 mass\n")
rc, out = run(root, tasks="bad.txt")
check("7d malformed task list: exit 13, names line 3, no traceback", rc == 13 and "line 3" in out
      and "Traceback" not in out, out.strip()[:120])
rc, out = run(root, "--first", "1", "--last", "1", tasks="bad.txt")
check("7e lines outside the element's range are not judged", rc in (0, 10), f"exit {rc}")
check("7f no documented exit code is Python's own 1 or 2",
      not {PS.EXIT_DONE, PS.EXIT_WORK_LEFT, PS.EXIT_GAVE_UP, PS.EXIT_BREAKER, PS.EXIT_BAD_TASKLIST} & {1, 2})

# 8. --results-root
rr = tempfile.mkdtemp()
os.makedirs(os.path.join(rr, "t2", "mass"))
shutil.copy(S["10"] + ".json", os.path.join(rr, "t2", "mass", "10_mass_seed0.json"))
shutil.copy(S["10"] + "_post.h5", os.path.join(rr, "t2", "mass", "10_mass_seed0_post.h5"))
open(os.path.join(root, "one.txt"), "w").write("cat.fits 10 mass 0\n")
rc, out = run(root, "--results-root", rr, run="t2", tasks="one.txt")
check("8 --results-root: run found outside <root>/results", rc == 0 and "DONE 1" in out, out.splitlines()[0])

# 9. one listing per directory
calls = []
orig = os.scandir
os.scandir = lambda p: calls.append(p) or orig(p)
try:
    r9 = PS.Run(root, "t", "tasks.txt", waits=())
    for line in r9.lines:
        r9.classify(line, clean=True)
finally:
    os.scandir = orig
check("9 one listing of the results directory for all fits", calls.count(res) == 1, f"{len(calls)} scandir calls")

# 10-14: shards (one results file per array element, shards.py) --------------------------------
import io                                                          # noqa: E402
import signal                                                      # noqa: E402
import tarfile                                                     # noqa: E402
import threading                                                   # noqa: E402
import time                                                        # noqa: E402

from minerva_nss.production_run import shards as SH   # noqa: E402
from minerva_nss.products import posterior_store      # noqa: E402

sh_root = tempfile.mkdtemp()


def fit_files(d, i, spectra=True, prior="mass"):
    """A finished fit's files in folder d: json, _post.h5, log, _draws.npz."""
    os.makedirs(d, exist_ok=True)
    st = os.path.join(d, f"{i}_{prior}_seed0")
    make_json(st, status="ok")
    make_post(st, spectra=spectra)
    open(st + ".log", "w").write(f"log of {i}\n")
    posterior_store.write_store(st + "_draws.npz", posterior_store.build_store(   # run_fits.py's format
        np.arange(30.0).reshape(10, 3), np.ones(10), np.zeros(10), ["a", "b", "c"], 10))
    return st


def fit_entry(st, prior="mass", spectra=True):
    b = os.path.basename(st)
    return (b, {"state": "DONE", "spectra": spectra, "prior": prior, "logZ": 1.0},
            [(suf, st + suf) for suf in (".json", ".log", "_draws.npz", "_post.h5")])


def in_child(fn):
    """Run fn in a forked child that dies abruptly inside it (os._exit, no cleanup): a SIGKILL."""
    pid = os.fork()
    if pid == 0:
        try:
            fn()
        finally:
            os._exit(9)
    return os.waitpid(pid, 0)[1]


def validate(stem, prior, mem):
    return PS.validate_members(mem, os.path.join(sh_root, "vtmp"))


# 10. the shard file itself
src = os.path.join(sh_root, "src")
stems = [fit_files(src, i) for i in range(1, 7)]
sd = os.path.join(sh_root, "results", "s", "shards")
os.makedirs(sd)
tarp, idxp = SH.paths(sd, SH.shard_name(1, 6))
idx, st = SH.append(tarp, idxp, [fit_entry(x) for x in stems[:2]], job="j_0")
idx, st = SH.append(tarp, idxp, [fit_entry(stems[2])], extras=[("spectra_logs/j_0/a.log", stems[0] + ".log")], job="j_0")
back = all(SH.read_member(tarp, idx["fits"][os.path.basename(x)]["m"][suf]) == open(x + suf, "rb").read()
           for x in stems[:3] for suf in (".json", "_post.h5", ".log", "_draws.npz"))
check("10a two appends: every member reads back byte for byte with its crc32", back and idx["appends"] == 2)
check("10a' the stored posterior (_draws.npz) read in place from the shard gives its values back (16-bit)",
      np.allclose(posterior_store.load_draws(SH.read_member(tarp, idx["fits"][os.path.basename(stems[0])]["m"]["_draws.npz"]))
                  .equal_weight_draws(), np.arange(30.0).reshape(10, 3), rtol=0, atol=27 / 65535))
check("10b tar length = committed length + tar's end marker; timings reported",
      os.path.getsize(tarp) == idx["length"] + 1024 and all(k in st for k in ("write_s", "fsync_s", "index_s")))
with tarfile.open(tarp) as tf:
    names = tf.getnames()
    tf.extractall(os.path.join(sh_root, "x"), filter="data") if hasattr(tarfile, "data_filter") \
        else tf.extractall(os.path.join(sh_root, "x"))
check("10c a plain tar: `tar -x` gives the per-file layout <PRIOR>/<stem><suffix>",
      "mass/1_mass_seed0_post.h5" in names and os.path.exists(os.path.join(sh_root, "x", "mass", "3_mass_seed0.json")),
      names[:3])
tar_ok = subprocess.run(["tar", "-tf", tarp], capture_output=True, text=True)
check("10d the system's tar lists it", tar_ok.returncode == 0 and "mass/3_mass_seed0_draws.npz" in tar_ok.stdout,
      tar_ok.stderr[:100])

# killed half way through writing an append
L0, idx0 = idx["length"], json.load(open(idxp))


def die_mid_write():
    real = SH._write_all

    def half(fd, buf):
        real(fd, bytes(buf)[:len(buf) // 2])
        os._exit(9)
    SH._write_all = half
    SH.append(tarp, idxp, [fit_entry(stems[3])])


in_child(die_mid_write)
check("10e a pack killed mid-write: the index still names only the committed fits; junk after the length",
      json.load(open(idxp)) == idx0 and os.path.getsize(tarp) != L0 + 1024)
idx, notes = SH.repair(tarp, idxp, out=lambda *a: None)
check("10f repair cuts a killed append off (and says so); nothing committed is lost",
      os.path.getsize(tarp) == L0 + 1024 and len(idx["fits"]) == 3 and any("killed append" in n for n in notes), notes)


# killed after the fsync, before the index rename (temporary index left)
def die_before_rename():
    real = SH.write_atomic

    def half(path, data):
        open(f"{path}.tmp.{os.getpid()}", "wb").write(data[:len(data) // 2])
        os._exit(9)
    SH.write_atomic = half
    SH.append(tarp, idxp, [fit_entry(stems[3])])


in_child(die_before_rename)
tmp_left = [n for n in os.listdir(sd) if ".tmp." in n]
check("10g a pack killed before its index rename: old index, a temporary index left",
      len(json.load(open(idxp))["fits"]) == 3 and tmp_left, tmp_left)
idx, st = SH.append(tarp, idxp, [fit_entry(stems[3])])            # the next append without a repair
check("10h the next append cuts the junk itself and commits", len(idx["fits"]) == 4
      and os.path.getsize(tarp) == idx["length"] + 1024)
idx, notes = SH.repair(tarp, idxp, out=lambda *a: None)
check("10i repair removes the temporary index", not [n for n in os.listdir(sd) if ".tmp." in n], notes)

# a member zero-filled inside the tar (the tar still opens): crc32
e2 = idx["fits"]["2_mass_seed0"]["m"]["_post.h5"]
with open(tarp, "r+b") as fh:
    fh.seek(e2[0] + e2[1] // 2)
    fh.write(b"\0" * (e2[1] - e2[1] // 2))
try:
    SH.read_member(tarp, e2)
    caught = False
except SH.ShardError as e:
    caught = "crc32" in str(e)
with tarfile.open(tarp) as tf:
    opens = len(tf.getnames()) > 0
check("10j a zero-filled member: the tar still opens, read_member's crc32 check catches it", caught and opens)

# by-hand status with --verify reports it; without, not (fast path reads only the indexes)
open(os.path.join(sh_root, "t6.txt"), "w").write("".join(f"cat.fits {i} mass 0\n" for i in range(1, 7)))
rc, out = run(sh_root, "--verify", "--spectra", "1", run="s", tasks="t6.txt")
check("10k by hand --verify: the damaged fit is not counted and the shard reported DAMAGED",
      "DONE 3" in out and "DAMAGED shard" in out and "crc32" in out, out.splitlines()[0])
idx, notes = SH.repair(tarp, idxp, out=lambda *a: None)
check("10l repair drops the damaged fit (it is redone), keeps the others", sorted(idx["fits"]) ==
      ["1_mass_seed0", "3_mass_seed0", "4_mass_seed0"] and any("crc32" in n for n in notes), notes)

# cut short (a shard file truncated, e.g. a copy interrupted), then repaired
idx, _ = SH.append(tarp, idxp, [fit_entry(stems[4])])
e5 = idx["fits"]["5_mass_seed0"]["m"]["_post.h5"]
with open(tarp, "r+b") as fh:
    fh.truncate(e5[0] + 100)
rc, out = run(sh_root, run="s", tasks="t6.txt")
check("10m by hand: a cut-short tar is reported, the fits beyond its end not counted",
      "DONE 3" in out and "tar shorter than its index" in out, out.splitlines()[0])
idx, notes = SH.repair(tarp, idxp, out=lambda *a: None)
check("10n repair: fits beyond the end dropped, length fixed, the next append works",
      "5_mass_seed0" not in idx["fits"] and len(idx["fits"]) == 3
      and os.path.getsize(tarp) == idx["length"] + 1024, notes)
idx, _ = SH.append(tarp, idxp, [fit_entry(stems[4])])
check("10o ... and every member of every fit still verifies", all(SH.read_member(tarp, r) for e in idx["fits"].values()
                                                                for r in e["m"].values()))

# index lost: rebuilt from the tar, every fit re-validated
os.remove(idxp)
idx, notes = SH.repair(tarp, idxp, validate=validate, out=lambda *a: None)
check("10p index missing: rebuilt from the tar (each fit re-validated)", sorted(idx["fits"]) ==
      ["1_mass_seed0", "3_mass_seed0", "4_mass_seed0", "5_mass_seed0"] and any("rebuilt" in n for n in notes),
      sorted(idx["fits"]))
open(idxp, "w").write('{"format": "nss-shard 1", "fits": {"1_mass')
idx, notes = SH.repair(tarp, idxp, validate=validate, out=lambda *a: None)
check("10q index truncated: reported unreadable, rebuilt", len(idx["fits"]) == 4
      and any("unreadable" in n for n in notes), notes)

# 11. by hand: shards and the per-file layout of older runs together; read-only
mixed = os.path.join(sh_root, "results", "m")
md = os.path.join(mixed, "shards")
os.makedirs(md)
mst = [fit_files(os.path.join(sh_root, "msrc"), i) for i in range(1, 5)]
SH.append(*SH.paths(md, SH.shard_name(1, 4)), [fit_entry(x) for x in mst[:2]])
old_dir = os.path.join(mixed, "mass")
for x in mst[2:]:
    for suf in (".json", "_post.h5"):
        os.makedirs(old_dir, exist_ok=True)
        shutil.copy(x + suf, os.path.join(old_dir, os.path.basename(x) + suf))
open(os.path.join(sh_root, "t4.txt"), "w").write("".join(f"cat.fits {i} mass 0\n" for i in range(1, 6)))
before = {f: (os.path.getsize(f), os.path.getmtime(f)) for f in glob.glob(os.path.join(mixed, "**"), recursive=True)}
rc, out = run(sh_root, "--list", run="m", tasks="t4.txt")
rc2, out2 = run(sh_root, "--verify", run="m", tasks="t4.txt")
after = {f: (os.path.getsize(f), os.path.getmtime(f)) for f in glob.glob(os.path.join(mixed, "**"), recursive=True)}
check("11a by hand: 2 fits from the shard + 2 from the old per-file layout DONE, 1 FIT; exit 10",
      rc == 10 and "DONE 4, FIT 1" in out and "2 of them in 1 shard(s)" in out, out.splitlines()[-1][:120])
check("11b by hand (also --verify, --list) changes nothing in the run folder", before == after and rc2 == 10)
check("11c no work lists, no .state, no lock written by hand",
      not any(".state" in f or f.endswith((".fit", ".post", ".spec")) for f in after))

# 12. in a job: prepare, PACK, pack, busy fits, a requeue between two packs
jr = os.path.join(sh_root, "jobroot")
os.makedirs(jr)
open(os.path.join(jr, "t5.txt"), "w").write("".join(f"cat.fits {i} mass 0\n" for i in range(1, 6)))


def jrun(local, *args):
    return run(jr, "--first", "1", "--last", "5", "--spectra", "0", "--local", local, "--job-ref", "9_0",
               *args, run="j", tasks="t5.txt")


L1 = os.path.join(sh_root, "node", "r0")
os.makedirs(L1)
rc, out = jrun(L1, "--prepare")
check("12a prepare on an empty element: exit 0, index copied to local disk", rc == 0
      and os.path.exists(os.path.join(L1, "index.json")), out.strip()[:120])
for i in (1, 2, 3):
    fit_files(os.path.join(L1, "res", "mass"), i, spectra=False)
pd = os.path.join(L1, "work", "r0_p1")
os.makedirs(pd)
open(os.path.join(L1, "current_pass"), "w").write(pd + "\n")
open(os.path.join(pd, "w.fit"), "w").write("".join(f"cat.fits {i} mass 0\n" for i in range(1, 6)))
for i in (1, 2):
    open(os.path.join(pd, f"{i}_mass_seed0.rc"), "w").write("0\n")      # 3: files there, task not ended
rc, out = jrun(L1)
check("12b job status: finished on local disk but not packed is PACK (work left, exit 10)",
      rc == 10 and "PACK 3" in out and "DONE 0" in out, out.splitlines()[0][:110])
rc, out = jrun(L1, "--pack")
idx = SH.read_index(SH.paths(os.path.join(jr, "results", "j", "shards"), SH.shard_name(1, 5))[1])
check("12c pack: the 2 ended fits packed; the one whose task has not ended is left for later",
      rc == 0 and sorted(idx["fits"]) == ["1_mass_seed0", "2_mass_seed0"], out.strip()[:150])
check("12d pack prints its read / write / fsync / index times", "fsync" in out and "index" in out)
rc, out = jrun(L1)
check("12e job status after the pack: DONE 2 (from the local index copy), PACK 1",
      "DONE 2" in out and "PACK 1" in out, out.splitlines()[0][:110])
rcb, outb = run(jr, "--spectra", "0", run="j", tasks="t5.txt")
check("12f by hand meanwhile: DONE 2 from the shard, the rest FIT", "DONE 2, FIT 3" in outb, outb.splitlines()[0][:110])
# requeue between two packs: fit 3 finished but not packed, fit 4 killed mid-run (no exit code)
open(os.path.join(pd, "3_mass_seed0.rc"), "w").write("0\n")
open(os.path.join(pd, "4_mass_seed0.log"), "w").write("killed\n")
L2 = os.path.join(sh_root, "node", "r1")                            # the next run: maybe another node
os.makedirs(L2)
rc, out = jrun(L2, "--prepare")
rc, out = jrun(L2, "--write", os.path.join(L2, "w"), "--stage", "fits", "--clean")
todo = [l.split()[1] for l in open(os.path.join(L2, "w.fit"))]
check("12g requeued between two packs: the packed fits are not redone, the unpacked and killed ones are",
      todo == ["3", "4", "5"] and "DONE 2" in out, f"to fit {todo}")
rc, out = jrun(L2, "--record-failures", "fits", os.path.join(L2, "w.fit"), "--rc-dir", os.path.join(L2, "nope"))
check("12h ... and no failure is charged for them (no exit code in the new run)", "0 fits failure(s) recorded" in out,
      out.strip().splitlines()[-1])
# a real failure in job mode: recorded on the shared filesystem and in the local mirror
pd2 = os.path.join(L2, "work", "r1_p1")
os.makedirs(pd2)
open(os.path.join(pd2, "5_mass_seed0.rc"), "w").write("1\n")
open(os.path.join(L2, "w5.fit"), "w").write("cat.fits 5 mass 0\n")
rc, out = jrun(L2, "--record-failures", "fits", os.path.join(L2, "w5.fit"), "--rc-dir", pd2)
shared_f = os.path.join(jr, "results", "j", ".state", "5_mass_seed0.json")
check("12i job mode: a failure is written to .state on the shared filesystem and to the local mirror",
      os.path.exists(shared_f) and os.path.exists(os.path.join(L2, "state", "5_mass_seed0.json"))
      and json.load(open(shared_f)).get("fits") == 1, out.strip().splitlines()[-1])
L3 = os.path.join(sh_root, "node", "r2")
os.makedirs(L3)
jrun(L3, "--prepare")
check("12j prepare mirrors failure counts onto the next run's local disk",
      json.load(open(os.path.join(L3, "state", "5_mass_seed0.json"))).get("fits") == 1)
# old per-file results count as done in a job (elsewhere), BAD_INPUT too
os.makedirs(os.path.join(jr, "results", "j", "mass"), exist_ok=True)
x5 = fit_files(os.path.join(jr, "results", "j", "mass"), 5, spectra=False)
L4 = os.path.join(sh_root, "node", "r3")
os.makedirs(L4)
rcp, outp = jrun(L4, "--prepare")
rc, out = jrun(L4)
check("12k prepare: a fit finished in an older run's per-file folder counts as done (not refitted)",
      "DONE 3" in out and "1 finished elsewhere" in outp, out.splitlines()[0][:110])
# two packers at once: the second waits, then finds nothing new
for i in (3, 4):
    fit_files(os.path.join(L4, "res", "mass"), i, spectra=False)
import fcntl                                                         # noqa: E402
lk = open(os.path.join(L4, "pack.lock"), "w")
fcntl.flock(lk, fcntl.LOCK_EX)
rc, out = jrun(L4, "--pack", "--lock-wait", "1")
fcntl.flock(lk, fcntl.LOCK_UN)
check("12l a second packer while one runs: skipped after --lock-wait (exit 15), nothing written",
      rc == PS.EXIT_PACK_BUSY and "skipped" in out, f"exit {rc}")
rc, out = jrun(L4, "--pack")
rc, out = run(jr, "--spectra", "0", run="j", tasks="t5.txt")
check("12m then packed: by hand DONE 5 (4 in the shard, 1 in the old per-file layout)", "DONE 5" in out and rc == 0,
      out.splitlines()[0][:110])
# a fit worker's own log: packed once its line has ended (<name>.rc), not while it runs
wpd4 = os.path.join(L4, "work", "r0_p1")
os.makedirs(wpd4)
for w in ("worker1", "worker2"):
    open(os.path.join(wpd4, w + ".log"), "w").write(f"{w}: 3 fits\n")
open(os.path.join(wpd4, "worker1.rc"), "w").write("0\n")
rc, out = jrun(L4, "--pack")
ext = SH.read_index(SH.paths(os.path.join(jr, "results", "j", "shards"), SH.shard_name(1, 5))[1])["extra"]
wl4 = sorted(m for m in ext if m.startswith("worker_logs/"))
check("12n a fit worker's log is packed (worker_logs/<job>/<pass>.<worker>.log) once its line ended, not before",
      rc == 0 and wl4 == ["worker_logs/9_0/r0_p1.worker1.log"], f"{wl4}; {out.strip()[:120]}")

# 13. spectra drains: queue claims, slots, waiting for the pass's fits
from minerva_nss.products import generate_spectra as SPN   # noqa: E402
SPN.POLL_S = 0.05
qd = os.path.join(sh_root, "q")
os.makedirs(qd)
for i in range(12):
    open(os.path.join(qd, f"g{i:02d}"), "w").write(f"/x/g{i:02d}_post.h5\n")
done, active, peak = [], [0], [0]
lkk = threading.Lock()


def fake_process(sp, path, redo=False, priors=None):
    with lkk:
        active[0] += 1
        peak[0] = max(peak[0], active[0])
    time.sleep(0.05)
    with lkk:
        active[0] -= 1
        done.append(path)
    return "done"


class A:
    def __init__(self, **k):
        self.queue, self.claimed, self.slots, self.wait_pass, self.progress = qd, None, 2, None, None
        self.redo, self.priors = False, None
        self.__dict__.update(k)


SPN.fit_fixed = lambda path, priors=None: {}
ths = [threading.Thread(target=SPN.drain, args=(A(claimed=os.path.join(sh_root, f"c{k}"),
                                                  progress=os.path.join(sh_root, f"p{k}")),),
                        kwargs=dict(process_fn=fake_process, make_model=lambda f: object())) for k in range(5)]
for t in ths:
    t.start()
for t in ths:
    t.join()
claimed = sum((open(os.path.join(sh_root, f"c{k}")).read().split() for k in range(5)
               if os.path.exists(os.path.join(sh_root, f"c{k}"))), [])
check("13a 5 drains, 2 slots: every galaxy done exactly once, at most 2 computing at once",
      sorted(done) == sorted(f"/x/g{i:02d}_post.h5" for i in range(12)) and peak[0] <= 2
      and sorted(claimed) == sorted(done), f"{len(done)} done, peak {peak[0]}")
# --wait-pass: an empty queue is waited on while a fit of the pass runs
pdw = os.path.join(sh_root, "pw")
os.makedirs(pdw)
open(os.path.join(pdw, "w.fit"), "w").write("cat.fits 77 mass 0\n")
done.clear()
t = threading.Thread(target=SPN.drain, args=(A(wait_pass=pdw),),
                     kwargs=dict(process_fn=fake_process, make_model=lambda f: object()))
t.start()
time.sleep(0.4)
waiting = t.is_alive()
open(os.path.join(qd, "g77"), "w").write("/x/g77_post.h5\n")
open(os.path.join(pdw, "77_mass_seed0.rc"), "w").write("0\n")
t.join(5)
check("13b a final drain waits while the pass's fits run, takes the late galaxy, then ends",
      waiting and not t.is_alive() and done == ["/x/g77_post.h5"])
# fit workers: a fit without an exit code is waited for only while a worker line has not ended
pdx = os.path.join(sh_root, "px")
os.makedirs(pdx)
open(os.path.join(pdx, "w.fit"), "w").write("cat.fits 79 mass 0\n")     # never taken by any worker
open(os.path.join(pdx, "workers"), "w").write("worker1\nworker2\n")
open(os.path.join(pdx, "worker1.rc"), "w").write("1\n")
done.clear()
t = threading.Thread(target=SPN.drain, args=(A(wait_pass=pdx),),
                     kwargs=dict(process_fn=fake_process, make_model=lambda f: object()))
t.start()
time.sleep(0.4)
waiting = t.is_alive()
open(os.path.join(pdx, "worker2.rc"), "w").write("0\n")
t.join(5)
check("13e with fit workers: a final drain waits while a worker line runs, and stops once every one has "
      "ended though a fit has no exit code (no worker left to take it)", waiting and not t.is_alive())
# a drain with no free slot leaves the queue to the next one (no --wait-pass)
for i in range(3):
    open(os.path.join(qd, f"h{i}"), "w").write(f"/x/h{i}_post.h5\n")
held = [SPN._take_slot(qd, 2), SPN._take_slot(qd, 2)]
done.clear()
SPN.drain(A(), process_fn=fake_process, make_model=lambda f: object())
check("13c all slots busy: a drain takes nothing and ends", not done and len(os.listdir(qd)) - 2 == 3)
for h in held:
    h.close()
# a model that cannot be built: the claimed galaxy is not marked started (no failure charged)
SPN.fit_fixed = lambda path, priors=None: (_ for _ in ()).throw(RuntimeError("no prior"))
prog = os.path.join(sh_root, "prog_fail")
try:
    SPN.drain(A(progress=prog), process_fn=fake_process, make_model=lambda f: object())
    raised = False
except RuntimeError:
    raised = True
check("13d SpecModel setup fails: the drain dies before starting any galaxy (nothing in --progress)",
      raised and not os.path.exists(prog))

# 14. by-hand status of a 230k-fit run (1150 shards of 200) in seconds
big = os.path.join(sh_root, "results", "big", "shards")
os.makedirs(big)
N_EL, CH = 1150, 200
lines = []
t_gen = time.time()
for e in range(N_EL):
    a0, a1 = e * CH + 1, e * CH + CH
    name = SH.shard_name(a0, a1)
    ix = SH.new_index(name)
    off = 512
    for k in range(a0, a1 + 1):
        stem = f"{k}_mass_seed0"
        ix["fits"][stem] = {"state": "DONE", "spectra": True, "prior": "mass", "logZ": -10.0, "job": "1_0",
                            "packed_utc": "2026-12-07T00:00:00Z",
                            "m": {s: [off + 2048 * j, 1000, 12345] for j, s in enumerate((".json", ".log", "_draws.npz", "_post.h5"))}}
        off += 8192
    ix["length"] = off
    tp, ip = SH.paths(big, name)
    open(ip, "wb").write(SH.index_bytes(ix))
    with open(tp, "wb") as fh:
        fh.truncate(off + 1024)                                    # sparse: the size is what is checked
    lines += [f"c.fits {k} mass 0\n" for k in range(a0, a1 + 1)]
open(os.path.join(sh_root, "tbig.txt"), "w").writelines(lines)
t0 = time.time()
rc, out = run(sh_root, run="big", tasks="tbig.txt")
dt = time.time() - t0
check(f"14 by hand on 230,000 fits in 1,150 shards: all DONE in {dt:.1f} s (must be < 15 s)",
      rc == 0 and f"DONE {N_EL * CH}" in out and dt < 15, out.splitlines()[0][:100])

# 15. shard robustness: read errors, zeroed blocks, re-packed fits, concurrent writers ------------
import errno                                                       # noqa: E402

SH.READ_WAITS = (0, 0)                                             # retries without the waits
r15 = os.path.join(sh_root, "r15")


def attempt(name, fn):
    """A check whose code may raise (it then fails, with the error)."""
    try:
        ok, detail = fn()
    except Exception as e:                                         # noqa: BLE001
        ok, detail = False, f"raised {e!r}"[:200]
    check(name, ok, detail)


def shard15(tag, n=6, spectra=True):
    """A fresh shard of n fits, one append per fit; returns (tar, index, stems)."""
    d = os.path.join(r15, tag)
    os.makedirs(os.path.join(d, "shards"))
    st = [fit_files(os.path.join(d, "src"), i, spectra=spectra) for i in range(1, n + 1)]
    t, ip = SH.paths(os.path.join(d, "shards"), SH.shard_name(1, n))
    for x in st:
        SH.append(t, ip, [fit_entry(x, spectra=spectra)], job="j_0")
    return t, ip, st


class EIO:
    """A file object whose reads fail with EIO from read number `start` on, for `count` reads."""
    n = 0

    def __init__(self, f, start, count):
        self.f, self.start, self.count = f, start, count

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.f.close()

    def __getattr__(self, k):
        return getattr(self.f, k)

    def read(self, *a):
        EIO.n += 1
        if self.start <= EIO.n < self.start + self.count:
            raise OSError(errno.EIO, "Input/output error")
        return self.f.read(*a)


def flaky_open(path, start, count=10 ** 9):
    real = open
    EIO.n = 0
    SH.open = lambda p, m="r", *a, **k: EIO(real(p, m, *a, **k), start, count) if p == path else real(p, m, *a, **k)


def unflaky():
    if "open" in SH.__dict__:
        del SH.open


def t15a():
    t, ip, st = shard15("a")
    size0, idx0 = os.path.getsize(t), open(ip, "rb").read()
    flaky_open(t, 9)                                               # every read from the 3rd fit on
    try:
        SH.repair(t, ip, out=lambda *a: None)
        raised = "no error"
    except getattr(SH, "ShardIOError", ()) as e:
        raised = "ShardIOError"
    finally:
        unflaky()
    return (raised == "ShardIOError" and os.path.getsize(t) == size0 and open(ip, "rb").read() == idx0,
            f"{raised}; size {'kept' if os.path.getsize(t) == size0 else 'CHANGED'}, "
            f"{len(json.load(open(ip))['fits'])} of 6 fits in the index")


attempt("15a repair under a lasting read error (EIO): stops (ShardIOError), drops and cuts nothing", t15a)


def t15b():
    t, ip, st = shard15("b")
    size0 = os.path.getsize(t)
    flaky_open(t, 5, count=2)                                      # two failed reads, then fine
    try:
        idx, notes = SH.repair(t, ip, out=lambda *a: None)
    finally:
        unflaky()
    return len(idx["fits"]) == 6 and os.path.getsize(t) == size0 and not notes, f"{len(idx['fits'])} fits, notes {notes}"


attempt("15b a passing read error is retried: all 6 fits kept, nothing changed", t15b)


def t15c():
    t, ip, st = shard15("c")
    e2 = json.load(open(ip))["fits"]["2_mass_seed0"]["m"][".json"]
    with open(t, "r+b") as fh:                                     # fit 2's first header zeroed
        fh.seek(e2[0] - 512)
        fh.write(b"\0" * 512)
    size0 = os.path.getsize(t)
    os.remove(ip)
    idx, notes = SH.repair(t, ip, validate=validate, out=lambda *a: None)
    want = ["1_mass_seed0", "3_mass_seed0", "4_mass_seed0", "5_mass_seed0", "6_mass_seed0"]
    return sorted(idx["fits"]) == want and os.path.getsize(t) == size0, \
        f"{sorted(idx['fits'])}; size {os.path.getsize(t)} of {size0}"


attempt("15c rebuild past a zeroed block mid-tar: the fits after it are found, nothing cut", t15c)


def t15d():
    t, ip, st = shard15("d")
    size0 = os.path.getsize(t)
    os.remove(ip)
    flaky_open(t, 3)
    try:
        SH.repair(t, ip, validate=validate, out=lambda *a: None)
        raised = "no error"
    except getattr(SH, "ShardIOError", ()):
        raised = "ShardIOError"
    finally:
        unflaky()
    return raised == "ShardIOError" and os.path.getsize(t) == size0 and not os.path.exists(ip), \
        f"{raised}; size {'kept' if os.path.getsize(t) == size0 else 'CHANGED'}"


attempt("15d rebuild under a read error: stops (ShardIOError), the tar untouched, no index written", t15d)


def t15e():
    t, ip, st = shard15("e", n=3, spectra=False)
    old = json.load(open(ip))["fits"]["2_mass_seed0"]["m"]
    make_post(st[1], spectra=True)                                 # fit 2 gets its spectra: re-packed
    SH.append(t, ip, [fit_entry(st[1], spectra=True)], job="j_0")
    new = json.load(open(ip))["fits"]["2_mass_seed0"]["m"]["_post.h5"]
    with open(t, "r+b") as fh:                                     # the newer copy damaged
        fh.seek(new[0] + 10)
        fh.write(b"\xff" * 64)
    idx, notes = SH.repair(t, ip, out=lambda *a: None)
    e = idx["fits"].get("2_mass_seed0")
    return e is not None and e["m"] == old and all(SH.read_member(t, r) for r in e["m"].values()), \
        ("kept, older entry" if e is not None and e["m"] == old else "dropped" if e is None else "kept, damaged entry") + f"; {notes}"


attempt("15e a re-packed fit whose newer copy fails crc32: the older intact copy is kept", t15e)


def t15f():
    t, ip, st = shard15("f", n=2)
    lg = os.path.join(r15, "f", "drain.log")
    open(lg, "w").write("x" * 700)                                  # 700 B: not a whole block
    idx, _ = SH.append(t, ip, [], extras=[("spectra_logs/j_0/d.log", lg)], job="j_0")
    o, n, c = idx["extra"]["spectra_logs/j_0/d.log"]
    with open(t, "r+b") as fh:                                     # cut inside the log's padding
        fh.truncate(o + n + 10)
    idx, notes = SH.repair(t, ip, out=lambda *a: None)
    size = os.path.getsize(t)
    kept = [r for e in idx["fits"].values() for r in e["m"].values()] + list(idx["extra"].values())
    ok = all(r[0] + r[1] <= size - 1024 for r in kept) and all(SH.read_member(t, r) for r in kept) \
        and len(idx["fits"]) == 2
    return ok, f"{len(idx['fits'])} fits, extras {list(idx['extra'])}, length {idx['length']}, size {size}"


attempt("15f a tar cut inside a log member's padding: repair never cuts into a member it keeps", t15f)


def t15g():
    t, ip, st = shard15("g", n=3)
    size0 = os.path.getsize(t)
    os.remove(ip)
    try:
        SH.append(t, ip, [fit_entry(st[0])], job="j_0")
        what = "appended"
    except SH.ShardError:
        what = "refused"
    return what == "refused" and os.path.getsize(t) == size0, f"{what}; size {os.path.getsize(t)} of {size0}"


attempt("15g append with the index missing and a non-empty tar: refused, the tar untouched", t15g)


def t15h():
    t, ip, st = shard15("h", n=3)
    size0, idx0 = os.path.getsize(t), open(ip, "rb").read()
    stale = SH.committed(json.load(open(ip)))
    stale = [stale[0] - 1, stale[1]]                               # another job has appended since
    try:
        SH.append(t, ip, [fit_entry(st[0])], job="j_0", expect=stale)
        what = "appended"
    except getattr(SH, "ShardConflict", ()):
        what = "refused"
    return what == "refused" and os.path.getsize(t) == size0 and open(ip, "rb").read() == idx0, what


attempt("15h append when the shard changed since this element's copy: refused, nothing written", t15h)

# 16. in a job: a pack refused after another writer, prepare under read errors and overlapping
#     shards, a 720,000-line task list, a drain's end time
r16 = os.path.join(sh_root, "r16")
os.makedirs(r16)
open(os.path.join(r16, "t5.txt"), "w").write("".join(f"cat.fits {i} mass 0\n" for i in range(1, 6)))


def krun(local, *args, first="1", last="5"):
    return run(r16, "--first", first, "--last", last, "--spectra", "0", "--local", local, "--job-ref", "9_0",
               *args, run="k", tasks="t5.txt")


K1 = os.path.join(r16, "node1")
os.makedirs(K1)
krun(K1, "--prepare")
fit_files(os.path.join(K1, "res", "mass"), 1, spectra=False)
ksd = os.path.join(r16, "results", "k", "shards")
kt, ki = SH.paths(ksd, SH.shard_name(1, 5))
SH.append(kt, ki, [fit_entry(fit_files(os.path.join(r16, "other"), 2, spectra=False), spectra=False)], job="8_0")
k0 = (os.path.getsize(kt), open(ki, "rb").read())
rc, out = krun(K1, "--pack")
check("16a pack after another job wrote the shard: refused (exit 16), nothing written",
      rc == getattr(PS, "EXIT_PACK_CONFLICT", -1) and (os.path.getsize(kt), open(ki, "rb").read()) == k0,
      f"exit {rc}: {out.strip()[-120:]}")
K2 = os.path.join(r16, "node2")                                    # the requeued run
os.makedirs(K2)
krun(K2, "--prepare")
fit_files(os.path.join(K2, "res", "mass"), 1, spectra=False)
rc, out = krun(K2, "--pack")
check("16b ... the requeued run starts from the shard as it is and packs (both fits kept)", rc == 0
      and sorted(json.load(open(ki))["fits"]) == ["1_mass_seed0", "2_mass_seed0"], f"exit {rc}")

K3 = os.path.join(r16, "node3")
os.makedirs(K3)
k0 = (os.path.getsize(kt), open(ki, "rb").read())
os.chmod(kt, 0)                                                    # every open of the tar fails
t0 = time.time()
rc, out = krun(K3, "--prepare")
dt = time.time() - t0
os.chmod(kt, 0o644)
check(f"16c prepare when the shard cannot be read (retried, {dt:.0f} s): exit 17, shard untouched",
      rc == getattr(PS, "EXIT_SHARED_IO", -1) and (os.path.getsize(kt), open(ki, "rb").read()) == k0,
      f"exit {rc}: {out.strip()[-120:]}")
open(os.path.join(ksd, SH.shard_name(4, 8) + ".idx.json"), "wb").write(SH.index_bytes(SH.new_index(SH.shard_name(4, 8))))
K4 = os.path.join(r16, "node4")
os.makedirs(K4)
rc, out = krun(K4, "--prepare")
os.remove(os.path.join(ksd, SH.shard_name(4, 8) + ".idx.json"))
check("16d prepare when another shard of the run overlaps (CHUNK changed): refused (exit 18), nothing done",
      rc == getattr(PS, "EXIT_OVERLAP", -1) and (os.path.getsize(kt), open(ki, "rb").read()) == k0,
      f"exit {rc}: {out.strip()[-120:]}")

big_tl = os.path.join(r16, "t720k.txt")
with open(big_tl, "w") as fh:
    fh.writelines(f"cat.fits {i} production 0\n" for i in range(720000))
code = ("import sys, time, resource; sys.path.insert(0, %r); "
        "from minerva_nss.production_run import pipeline_status as PS; "
        "a = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss; t = time.time(); "
        "r = PS.read_tasklist(%r, 1001, 1200); "
        "print(len(r), time.time() - t, (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - a) / 2**20)") % (HERE, big_tl)
p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
try:
    nr, dt, dmb = p.stdout.split()
    nr, dt, dmb = int(nr), float(dt), float(dmb) / (1 if sys.platform == "darwin" else 2 ** -10)
except ValueError:
    nr, dt, dmb = -1, 99, 99
check(f"16e an element's 200 lines of a 720,000-line list: read in {dt * 1e3:.0f} ms, +{dmb:.1f} MB "
      "(it stops at its last line and keeps none before its first)", nr == 200 and dt < 0.1 and dmb < 5, p.stderr[-200:])

pdu = os.path.join(sh_root, "pu")
os.makedirs(pdu)
open(os.path.join(pdu, "w.fit"), "w").write("cat.fits 78 mass 0\n")   # a fit that never ends
qu = os.path.join(sh_root, "qu")
os.makedirs(qu)
t0 = time.time()
t = threading.Thread(target=SPN.drain, args=(A(queue=qu, wait_pass=pdu, wait_until=time.time() + 0.5),),
                     kwargs=dict(process_fn=fake_process, make_model=lambda f: object()))
t.start()
t.join(5)
check("16f a drain waiting for a pass's fits stops at its end time (--wait-until) even if they never end",
      not t.is_alive() and time.time() - t0 < 2, f"{time.time() - t0:.1f} s")

# 17. the run manifest ---------------------------------------------------------------------------
import contextlib                                                  # noqa: E402
import copy                                                        # noqa: E402

from minerva_nss.production_run import run_manifest as RM          # noqa: E402
from minerva_nss.utils import fit_stem                             # noqa: E402

r17 = tempfile.mkdtemp()
open(os.path.join(r17, "cat17.csv"), "w").write("id,use_phot,f_f444w,e_f444w\n"
                                                + "".join(f"{i},1,100,10\n" for i in range(1, 9)))
open(os.path.join(r17, "t17.txt"), "w").write("".join(f"cat17.csv {i} production 0\n" for i in range(1, 7)))
with contextlib.redirect_stdout(io.StringIO()):
    man17 = RM.build_manifest("t17.txt", "bb_mb", os.path.join(r17, "results"), run="m", base=r17,
                              allow_dirty=True, fields={"cat17.csv": "TST"})
M17 = os.path.join(r17, "m17.json")
RM.write_manifest(man17, M17)
SHA17, PSHA17 = man17["sha256"], man17["defines"]["priors"]["production"]["sha256"]
REC17 = {"manifest": {"sha256": SHA17, "run": "m"}, "photometry": {"band_set": "bb_mb"},
         "prior": {"file_sha256": PSHA17}}
FOREIGN17 = dict(REC17, manifest={"sha256": "f" * 64, "run": "other"})
res17 = os.path.join(r17, "results", "m")


def done17(d, i, rec, band_set="bb_mb"):
    """A finished fit's json (recording rec) and _post.h5 with spectra in folder d."""
    os.makedirs(d, exist_ok=True)
    st = os.path.join(d, fit_stem(str(i), "production", 0, band_set))
    make_json(st, status="ok", **rec)
    make_post(st, spectra=True)
    return st


def entry17(st, rec):
    """A shard entry of the fit at st; rec None: an entry from before the manifest keys."""
    info = {"state": "DONE", "spectra": True, "prior": "production", "logZ": 1.0}
    if rec is not None:
        info.update(SH.fit_record(rec))
    return (os.path.basename(st), info, [(suf, st + suf) for suf in (".json", "_post.h5")])


def mrun(*args, tasks="t17.txt"):
    return subprocess.run([sys.executable, "-m", "minerva_nss.production_run.pipeline_status", "--root", r17,
                           "--run", "m", "--tasklist", tasks, *args], capture_output=True, text=True, cwd=HERE)


r_old = PS.Run(r17, "m", "t17.txt")
r_new = PS.Run(r17, "m", "t17.txt", manifest=M17)
check("17a a run folder without a manifest: no manifest, names without a band set; with --manifest: "
      "the band set in the names and in the work lists' lines",
      r_old.manifest is None and r_old.stem(r_old.lines[0]).endswith("/production/1_production_seed0")
      and r_new.stem(r_new.lines[0]).endswith("/production/1_production_bb_mb_seed0")
      and r_new.task_line(r_new.lines[0]) == "cat17.csv 1 production 0 bb_mb",
      f"{r_old.stem(r_old.lines[0])} {r_new.stem(r_new.lines[0])}")
src17 = os.path.join(r17, "src")
done17(os.path.join(res17, "production"), 1, REC17)                     # per-file layout, this manifest
s17t, s17i = SH.paths(SH.shard_dir(res17), SH.shard_name(1, 6))
os.makedirs(SH.shard_dir(res17))
SH.append(s17t, s17i, [entry17(done17(src17, 2, REC17), REC17)], job="1_0")
p = mrun("--manifest", M17)
check("17b by hand with --manifest: this manifest's fits DONE (shard and per-file), the rest FIT, "
      "exit 10, no OTHER_MANIFEST", p.returncode == 10 and "DONE 2" in p.stdout and "OTHER_MANIFEST 0" in p.stdout,
      f"exit {p.returncode}: {p.stdout.strip()[-300:]}")
shutil.copy(M17, os.path.join(res17, "manifest.json"))
p = mrun()
check("17c by hand without --manifest: the run folder's own manifest.json is used",
      p.returncode == 10 and "DONE 2" in p.stdout and os.path.join(res17, "manifest.json") in p.stdout,
      f"exit {p.returncode}: {p.stdout.strip()[-300:]}")
open(os.path.join(r17, "t17b.txt"), "w").write(open(os.path.join(r17, "t17.txt")).read() + "cat17.csv 7 production 0\n")
open(os.path.join(r17, "t17c.txt"), "w").write("cat17.csv 1 production 0\nother.csv 2 production 0\n"
                                               "cat17.csv 3 tophat 0\ncat17.csv 4 production 1\n")
p_b, p_c = mrun(tasks="t17b.txt"), mrun(tasks="t17c.txt")
check("17d refused (exit 19): a task list edited since the manifest (sha256, lines)",
      p_b.returncode == 19 and "REFUSED (manifest)" in p_b.stdout and "sha256" in p_b.stdout
      and "7 lines, the manifest's 6" in p_b.stdout, p_b.stdout.strip()[-300:])
check("17e refused (exit 19): lines naming a catalogue or prior not in the manifest, another seed",
      p_c.returncode == 19 and "a catalogue not in the manifest" in p_c.stdout
      and "a prior not in the manifest" in p_c.stdout and "a seed other than" in p_c.stdout, p_c.stdout.strip()[-400:])
mv = copy.deepcopy(man17)
mv["defines"]["priors"]["production"]["sha256"] = "0" * 64
mv["sha256"] = RM.manifest_sha256(mv)
M17v = os.path.join(r17, "m17_prior_edited.json")
RM.write_manifest(mv, M17v)
p = mrun("--manifest", M17v)
check("17f refused (exit 19): a prior file whose content hashes otherwise than the manifest's copy; "
      "another manifest in the run folder", p.returncode == 19 and "the prior file was edited" in p.stdout
      and "the run folder holds another manifest" in p.stdout, p.stdout.strip()[-400:])
SH.append(s17t, s17i, [entry17(done17(src17, 3, FOREIGN17), FOREIGN17),
                       entry17(done17(src17, 4, REC17), None)], job="2_0")
done17(os.path.join(res17, "production"), 5, {}, band_set=None)          # named before band sets
done17(os.path.join(res17, "production"), 6, dict(REC17, photometry={"band_set": "bb"}), band_set="bb")
p = mrun("--list")
other = [l for l in p.stdout.splitlines() if l.strip().startswith("OTHER_MANIFEST ")]
st17 = {line[1]: PS.Run(r17, "m", "t17.txt").classify(line).state for line in r_new.lines}
check("17g OTHER_MANIFEST (exit 19, listed): a shard entry of another manifest, an index entry from "
      "before the manifest keys, a json named without a band set, a json of another band set; the "
      "manifest's own fits DONE",
      p.returncode == 19 and st17 == {"1": "DONE", "2": "DONE", "3": "OTHER_MANIFEST", "4": "OTHER_MANIFEST",
                                       "5": "OTHER_MANIFEST", "6": "OTHER_MANIFEST"}
      and sum(" OTHER_MANIFEST " in l for l in other) >= 4 and "made under manifest ffff" in p.stdout
      and "made without a manifest" in p.stdout and "band set bb," in p.stdout,
      f"exit {p.returncode}: {st17}; {other[:6]}")
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc_chk = RM.main(["check", "--manifest", M17, "--base", r17])
names_bad = [n for n in ("3_production_bb_mb_seed0", "4_production_bb_mb_seed0", "5_production_seed0",
                         "6_production_bb_seed0") if n in buf.getvalue()]
check("17h run_manifest check: the run folder's fit records (shard entries, per-file jsons) under "
      "another manifest fail it, named", rc_chk == 1 and "[FAIL] results: 6 finished fit(s)" in buf.getvalue()
      and len(names_bad) == 4, buf.getvalue()[-600:])
clean_root = os.path.join(r17, "clean")
done17(os.path.join(clean_root, "m", "production"), 1, REC17)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc_chk = RM.main(["check", "--manifest", M17, "--base", r17, "--results-root", clean_root])
check("17i ... and passes on a run folder whose fits are all the manifest's", rc_chk == 0
      and "[PASS] results: 1 finished fit(s)" in buf.getvalue(), buf.getvalue()[-600:])


def j17(local, *args, rr="jres", tasks="t17.txt"):
    return mrun("--results-root", os.path.join(r17, rr), "--first", "1", "--last", "6", "--spectra", "1",
                "--manifest", M17, "--local", local, "--job-ref", "7_0", *args, tasks=tasks)


J1 = os.path.join(r17, "node1")
p = j17(J1, "--prepare")
done17(os.path.join(J1, "res", "production"), 1, REC17)
done17(os.path.join(J1, "res", "production"), 2, FOREIGN17)          # a node-local json of another manifest
PD17 = os.path.join(r17, "pd17")
os.makedirs(PD17)
p2 = j17(J1, "--write", os.path.join(PD17, "w"), "--stage", "fits")
wfit = open(os.path.join(PD17, "w.fit")).read().split("\n")[:-1]
check("17j in a job: a node-local json of another manifest -> OTHER_MANIFEST, exit 19, not in the work "
      "list; the work list's lines carry the band set",
      p.returncode == 0 and p2.returncode == 19 and wfit == [f"cat17.csv {i} production 0 bb_mb" for i in (3, 4, 5, 6)],
      f"prepare {p.returncode}, write {p2.returncode}: {wfit} {p2.stdout.strip()[-200:]}")
p = j17(J1, "--pack")
jt, ji = SH.paths(SH.shard_dir(os.path.join(r17, "jres", "m")), SH.shard_name(1, 6))
ix = json.load(open(ji))["fits"] if os.path.exists(ji) else {}
e1 = ix.get("1_production_bb_mb_seed0", {})
check("17k pack: the index entry records manifest, prior_sha256 and band_set; the fit of another "
      "manifest is not packed", e1.get("manifest") == SHA17 and e1.get("prior_sha256") == PSHA17
      and e1.get("band_set") == "bb_mb" and "2_production_bb_mb_seed0" not in ix, f"exit {p.returncode}: {ix}")
vm = PS.validate_members({".json": open(done17(src17, 7, REC17) + ".json", "rb").read(),
                          "_post.h5": open(os.path.join(src17, "7_production_bb_mb_seed0_post.h5"), "rb").read()},
                         os.path.join(r17, "vtmp"))
check("17l validate_members (index rebuilt from the tar) keeps the same keys",
      vm and vm["manifest"] == SHA17 and vm["prior_sha256"] == PSHA17 and vm["band_set"] == "bb_mb", str(vm))
SH.append(jt, ji, [entry17(done17(src17, 3, FOREIGN17), FOREIGN17)], job="8_0")
p = j17(os.path.join(r17, "node2"), "--prepare")
check("17m in a job: --prepare refuses an element whose shard holds a fit of another manifest (exit 19)",
      p.returncode == 19 and "another manifest" in p.stdout and "OTHER_MANIFEST cat17.csv 3" in p.stdout,
      p.stdout.strip()[-300:])
done17(os.path.join(r17, "jres2", "m", "production"), 1, {}, band_set=None)
p = j17(os.path.join(r17, "node3"), "--prepare", rr="jres2")
check("17n in a job: --prepare refuses fits of the per-file layout made before manifests (exit 19)",
      p.returncode == 19 and "OTHER_MANIFEST cat17.csv 1" in p.stdout, p.stdout.strip()[-300:])
p = j17(os.path.join(r17, "node4"), "--prepare", rr="jres3", tasks="t17b.txt")
check("17o in a job: --prepare refuses a task list that is not the manifest's (exit 19), nothing done",
      p.returncode == 19 and "REFUSED (manifest)" in p.stdout and not os.path.exists(os.path.join(r17, "node4", "index.json")),
      p.stdout.strip()[-300:])

for d in (root, broot, sroot, sroot2, rr, sh_root, r17):
    shutil.rmtree(d, ignore_errors=True)
print(f"\nRESULT: {'PASS' if ok_all else 'FAIL'}")
sys.exit(0 if ok_all else 1)
