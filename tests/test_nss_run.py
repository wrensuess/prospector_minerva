"""Tests of the run driver (production_run/nss_run.py) on made-up catalogues and run folders in
a temporary folder, with Slurm faked (blanca/rehearsal/bin); no fit is run (about 1 min):

 1. config.toml: config_example.toml reads; an unknown key, a missing one, a value of the wrong kind, limit with ids_file,
    an unknown band set, a bad run name are refused, naming the line; $USER and ~ expanded, an
    unset variable refused; relative paths taken relative to code_folder; a spot check takes
    only spot_check_of, code_folder, run and [sampler] num_inner_steps;
 2. the array layout: fits per element max(200, ceil(n / 1000)), so a run never needs more than
    1,000 elements; the cores per element are the job script's --ntasks (95 elements at once in
    2,000 cores); every exit code the job script documents has a meaning here; the compact array
    list and sacct's bracketed pending rows;
 3. init: the task list is the catalogue's use_phot = 1 galaxies in catalogue order (limit,
    ids_file; an id not in the catalogue or without use_phot = 1 refused); config_used.json,
    fits_per_element.txt and the config.toml copy written; a prior file outside prior_files/
    and a code_folder that is not this code refused; an interrupted init (no config.toml copy)
    is not a run folder and init finishes it; init again with the same file changes nothing,
    with a changed one is refused, and --replace starts over only while nothing is fitted;
 4. submit: the run's jobs found in the queue by job name, recorded array id or lock holder;
    --dry-run submits only elements with work left (a missing shard, a fit to do), not a given-up
    fit's element unless --retry-given-up; the failure history of a retried fit is kept, and put
    back if sbatch fails; a submission is recorded with its elements and the array id;
 5. collect: refused while fits are left or jobs queued; --partial calls the catalogue builder
    once per field with the run folder, the field, catalog/<catalogue>_seed<S>, the code folder
    and the workers; a builder refusal gives exit 1;
 6. status of a 230,000-fit run (1,000 elements of 230, every fit in its shard, made under the
    run's config) in seconds, one line per element; its spot check: run <run>_seed1, about 1% of
    its galaxies at seed 1.

    python tests/test_nss_run.py        -> ends RESULT: PASS or RESULT: FAIL
"""
import contextlib
import io
import json
import math
import os
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
from minerva_nss.production_run import nss_run as NR                    # noqa: E402
from minerva_nss.production_run import run_config as RC                 # noqa: E402
from minerva_nss.production_run import shards as SH                     # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    if not ok:
        FAILS.append(name)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail and not ok else ""))


def run(*argv):
    """nss_run.main in this process: (exit code, stdout + stderr)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        rc = NR.main(list(argv))
    return rc, buf.getvalue()


def refused(fn, *args, **kw):
    """The DriverError message of fn(*args), or '' if it did not refuse."""
    try:
        fn(*args, **kw)
    except NR.DriverError as e:
        return str(e)
    return ""


TMP = tempfile.mkdtemp(prefix="test_nss_run_")
os.environ["FAKE_SLURM"] = os.path.join(TMP, "slurm")
os.environ["PATH"] = os.path.join(HERE, "blanca", "rehearsal", "bin") + os.pathsep + os.environ["PATH"]
for d in ("jobs", "refs", "names", "submitted"):
    os.makedirs(os.path.join(TMP, "slurm", d))
PRIOR = "minerva_nss/prior_files/priors_production.toml"


def toml(path, **kw):
    c = dict(run="t", catalog="CAT", band_set="bb_mb", priors=PRIOR,
             results_root=os.path.join(TMP, "results"), code_folder=HERE)
    c.update(kw)
    with open(path, "w") as fh:
        for k, v in c.items():
            if v is not None:
                fh.write(f"{k} = {json.dumps(v)}\n")
    return path


def catalogue(path, n, off=(), ids=None):
    """A CSV catalogue of n rows, use_phot = 0 at the row numbers in off."""
    ids = ids or [200001 + j for j in range(n)]
    with open(path, "w") as fh:
        fh.write("id,use_phot,f_f444w,e_f444w\n"
                 + "".join(f"{i},{0 if j in off else 1},100.0,10.0\n" for j, i in enumerate(ids)))
    return ids


try:
    # 1. config.toml ----------------------------------------------------------------------
    print("1. config.toml")
    cat = os.path.join(TMP, "minerva_testfield.csv")
    ids = catalogue(cat, 30, off=(2, 7))
    good = toml(os.path.join(TMP, "good.toml"), catalog=cat)
    c = NR.read_config(good)
    check("a complete config.toml reads", c["run"] == "t" and c["seed"] == 0 and c["sampler"] == {})
    c = NR.read_config(os.path.join(HERE, "config_example.toml"))
    check("config_example.toml reads: the production values, the field in the catalogue's name",
          c["band_set"] == "bb_mb" and c["sampler"] == {} and c["seed"] == 0
          and RC.field_of(c["catalog"]) == "UDS" and NR.prior_name(c["priors"]) == "production")
    p = os.path.join(TMP, "x.toml")
    open(p, "w").write(open(good).read() + "nlive = 500\n")
    check("an unknown key is refused, naming its line", "line 7: unknown key 'nlive'" in refused(NR.read_config, p))
    open(p, "w").write(open(good).read() + "[sampler]\nnlive = 500\n")
    check("an unknown sampler setting is refused, naming its line",
          "line 8: [sampler] nlive" in refused(NR.read_config, p))
    toml(p, catalog=cat, band_set=None)
    check("a missing key is refused", "band_set is missing" in refused(NR.read_config, p))
    toml(p, catalog=cat, seed="0")
    check("a value of the wrong kind is refused", "seed must be a number" in refused(NR.read_config, p))
    toml(p, catalog=cat, limit=5, ids_file="ids.txt")
    check("limit with ids_file is refused", "not both" in refused(NR.read_config, p))
    toml(p, catalog=cat, band_set="bb_mb_nircam")
    check("an unknown band set is refused", "band_set = 'bb_mb_nircam'" in refused(NR.read_config, p))
    toml(p, catalog=cat, run="my run")
    check("a run name with a space is refused", "letters, digits" in refused(NR.read_config, p))
    toml(p, catalog=cat, results_root="/scratch/alpine/$USER/nss_results")
    check("$USER is expanded", NR.read_config(p)["results_root"] == f"/scratch/alpine/{os.environ['USER']}/nss_results")
    toml(p, catalog=cat, results_root="$NSS_RUN_TEST_UNSET_VARIABLE/x")
    check("an unset variable is refused", "not set" in refused(NR.read_config, p))
    toml(p, catalog="catalogs/x.fits", results_root="~/r")
    c = NR.read_config(p)
    check("relative paths are relative to code_folder, ~ is the home folder",
          c["catalog"] == os.path.join(HERE, "catalogs/x.fits") and c["priors"] == os.path.join(HERE, PRIOR)
          and c["results_root"] == os.path.expanduser("~/r"))
    open(p, "w").write('spot_check_of = "/r/main"\ncode_folder = "/c"\n[sampler]\nnum_inner_steps = 48\n')
    check("a spot check reads with spot_check_of and num_inner_steps", NR.read_config(p)["sampler"] == {"num_inner_steps": 48})
    open(p, "w").write('spot_check_of = "/r/main"\ncode_folder = "/c"\nband_set = "bb"\n')
    check("a spot check refuses what it takes from its main run",
          "takes it from its main run" in refused(NR.read_config, p))

    # 2. the array layout ------------------------------------------------------------------
    print("2. the array layout")
    check("fits per element: 200 at least, ceil(n / 1000) for big runs",
          [NR.fits_per_element(n) for n in (10, 200_000, 230_000, 270_001, 720_000)] == [200, 200, 230, 271, 720])
    check("no run needs more than 1,000 elements",
          all(math.ceil(n / NR.fits_per_element(n)) <= NR.MAX_ARRAY_ELEMENTS
              for n in (1, 199_999, 200_001, 230_000, 999_999, 1_000_001, 5_000_000)))
    cores = NR.cores_per_element(HERE)
    check("cores per element are the job script's --ntasks: 95 elements in 2,000 cores",
          cores == 21 and NR.MAX_CORES // cores == 95, cores)
    script = open(os.path.join(HERE, NR.JOB_SCRIPT)).read()
    block = script.split("# Exit status")[1].split("# Settings")[0]
    codes = {int(l.split()[1]) for l in block.splitlines() if len(l.split()) > 1 and l.split()[1].isdigit()}
    check("every exit code the job script documents has a meaning here", codes and codes <= set(NR.EXIT_MEANINGS),
          sorted(codes - set(NR.EXIT_MEANINGS)))
    check("the compact array list", NR.array_spec([5, 0, 1, 2, 7, 9, 10, 11]) == "0-2,5,7,9-11"
          and NR.array_spec([3]) == "3")
    check("sacct rows of elements, and a pending array in brackets",
          NR.expand_array_ids("31_4") == [("31", 4)]
          and NR.expand_array_ids("31_[0-2,7%95]") == [("31", 0), ("31", 1), ("31", 2), ("31", 7)]
          and NR.expand_array_ids("31.batch") == [])

    # 3. init ------------------------------------------------------------------------------
    print("3. init")
    rc, out = run("init", good, "--allow-dirty")
    rd = os.path.join(TMP, "results", "t")
    tl = [l.split() for l in open(os.path.join(rd, "task_list.txt"))]
    want = [str(i) for j, i in enumerate(ids) if j not in (2, 7)]
    check("init: exit 0", rc == 0, out)
    check("the task list: use_phot = 1 galaxies, in catalogue order, prior production, seed 0",
          [l[1] for l in tl] == want and {l[2] for l in tl} == {"production"} and {l[3] for l in tl} == {"0"})
    conf = RC.load(os.path.join(rd, "config_used.json"))
    check("config_used.json: the run, its results root, its task list",
          conf["defines"]["run"] == "t" and conf["defines"]["tasklist"]["lines"] == 28
          and conf["defines"]["tasklist"]["path"] == os.path.join(rd, "task_list.txt"))
    check("fits per element written once: 200 for a small run",
          open(os.path.join(rd, "fits_per_element.txt")).read() == "200\n")
    check("the config.toml copy written", open(os.path.join(rd, "config.toml")).read() == open(good).read())
    check("the summary says the next step", "next: nss-run submit" in out)
    rc, out = run("init", good, "--allow-dirty")
    check("init again with the same file: nothing changed", rc == 0 and "nothing changed" in out, out)
    rc, out = run("init", toml(p, catalog=cat, seed=1), "--allow-dirty")
    check("init with a changed file: refused, naming the change", rc == 1 and "new run name" in out and "seed" in out, out)
    rc, out = run("init", toml(p, catalog=cat, limit=5), "--allow-dirty", "--replace")
    check("--replace with nothing fitted: starts over (limit = 5: the first five)",
          rc == 0 and [l.split()[1] for l in open(os.path.join(rd, "task_list.txt"))] == want[:5], out)
    os.makedirs(os.path.join(rd, "shards"))
    open(os.path.join(rd, "shards", "0000001-0000200.idx.json"), "w").write("{}")
    rc, out = run("init", good, "--allow-dirty", "--replace")
    check("--replace once something is in a shard: refused", rc == 1 and "already has results" in out, out)
    os.remove(os.path.join(rd, "config.toml"))
    check("an interrupted init is not a run folder", "interrupted init" in refused(NR.RunFolder, rd))
    shutil.rmtree(os.path.join(rd, "shards"))
    rc, out = run("init", toml(p, catalog=cat, limit=5), "--allow-dirty")
    check("init again finishes an interrupted init", rc == 0 and os.path.exists(os.path.join(rd, "config.toml")), out)
    idf = os.path.join(TMP, "ids.txt")
    open(idf, "w").write(f"{ids[4]}\n# a comment\n{ids[0]}\n")
    rc, out = run("init", toml(os.path.join(TMP, "ids.toml"), run="t_ids", catalog=cat, ids_file=idf), "--allow-dirty")
    check("ids_file: those galaxies, in catalogue order",
          rc == 0 and [l.split()[1] for l in open(os.path.join(TMP, "results", "t_ids", "task_list.txt"))]
          == [str(ids[0]), str(ids[4])], out)
    open(idf, "w").write(f"{ids[2]}\n999\n")
    rc, out = run("init", toml(os.path.join(TMP, "ids2.toml"), run="t_ids2", catalog=cat, ids_file=idf), "--allow-dirty")
    check("ids_file: an id not in the catalogue and one without use_phot = 1 refused",
          rc == 1 and "not in the catalogue ['999']" in out and f"without use_phot = 1 ['{ids[2]}']" in out, out)
    alt = os.path.join(TMP, "priors_production.toml")
    shutil.copy(os.path.join(HERE, PRIOR), alt)
    rc, out = run("init", toml(os.path.join(TMP, "pr.toml"), run="t_pr", catalog=cat, priors=alt), "--allow-dirty")
    check("a prior file outside prior_files/ refused", rc == 1 and "must be" in out and "prior_files" in out, out)
    rc, out = run("init", toml(os.path.join(TMP, "cf.toml"), run="t_cf", catalog=cat, code_folder=TMP), "--allow-dirty")
    check("a code_folder that is not this code refused", rc == 1 and "code folder the jobs will use" in out, out)

    # 4. submit ----------------------------------------------------------------------------
    print("4. submit")
    toml(p, run="t4", catalog=cat)
    rc, out = run("init", p, "--allow-dirty", "--fits-per-element", "4")
    rd4 = os.path.join(TMP, "results", "t4")
    rf = NR.RunFolder(rd4)
    rows = [("77_0", "78", "77", "nss_t4", "RUNNING", "1:02"), ("90_1", "91", "90", "other", "PENDING", "0:00"),
            ("95_2", "96", "95", "other", "PENDING", "0:00"), ("99_0", "99", "99", "other", "RUNNING", "5:00")]
    os.makedirs(os.path.join(rd4, ".state"))
    open(os.path.join(rd4, ".state", "lock_0000005-0000008"), "w").write("96 95_2 node 123\n")
    json.dump({"submissions": [{"array_id": "90", "elements": [1]}]}, open(os.path.join(rd4, "submitted_jobs.json"), "w"))
    check("the run's jobs in the queue: by job name, recorded array id, lock holder; no other",
          NR.queued_jobs(rf, rows) == ["77_0 RUNNING", "90_1 PENDING", "95_2 PENDING"], NR.queued_jobs(rf, rows))
    os.remove(os.path.join(rd4, "submitted_jobs.json"))
    os.remove(os.path.join(rd4, ".state", "lock_0000005-0000008"))
    rc, out = run("submit", rd4, "--dry-run")
    check("--dry-run: every element of a new run (7 of 4 fits), at most 95 at once",
          rc == 0 and "--array=0-6%95" in out and "--job-name=nss_t4" in out and "CHUNK=4" in out, out)
    s = NR.Survey(rf)
    stem = os.path.basename(s.fits["FIT"][4].stem)                 # element 1's first fit
    open(os.path.join(rd4, ".state", stem + ".json"), "w").write(json.dumps({"fits": 3, "history": ["x fits failed: boom"]}))
    # every fit finished but the given-up one: an index per element listing them as done
    sdir = SH.shard_dir(rd4)
    os.makedirs(sdir)
    for e in range(7):
        a0, a1 = e * 4 + 1, e * 4 + 4
        name = SH.shard_name(a0, a1)
        ix = SH.new_index(name)
        for f in s.fits["FIT"][a0 - 1:a1]:
            if os.path.basename(f.stem) == stem:
                continue
            ix["fits"][os.path.basename(f.stem)] = {
                "state": "DONE", "spectra": True, "prior": "production", "logZ": -1.0, "m": {},
                "packed_utc": "2026-12-17T00:00:00Z", "config_used": rf.conf["sha256"], "band_set": "bb_mb",
                "prior_sha256": rf.conf["defines"]["priors"]["production"]["sha256"]}
        ix["length"] = 1024
        tp, ip = SH.paths(sdir, name)
        open(ip, "wb").write(SH.index_bytes(ix))
        open(tp, "wb").write(b"\0" * 1024)
    rc, out = run("submit", rd4, "--dry-run")
    check("a given-up fit's element is not submitted", rc == 0 and "nothing to submit" in out and "1 given up" in out, out)
    rc, out = run("submit", rd4, "--dry-run", "--retry-given-up")
    check("--retry-given-up: its element is", rc == 0 and "--array=1%95" in out, out)
    os.remove(SH.paths(sdir, SH.shard_name(13, 16))[0])
    rc, out = run("submit", rd4, "--dry-run")
    check("an element whose shard lost its tar is submitted again", rc == 0 and "--array=3%95" in out, out)
    s = NR.Survey(rf)
    moved = NR.retry_given_up(rf, s)
    sf = os.path.join(rd4, ".state", stem + ".json")
    check("--retry-given-up keeps the failure history beside it", not os.path.exists(sf) and len(moved) == 1
          and json.load(open(moved[0][1]))["history"] == ["x fits failed: boom"])
    NR.restore_given_up(moved)
    check("and puts it back if sbatch fails", os.path.exists(sf))
    rc, out = run("submit", rd4, "--max-at-once", "2")
    subs = json.load(open(os.path.join(rd4, "submitted_jobs.json")))["submissions"]
    sub = json.load(open(os.path.join(TMP, "slurm", "submitted", subs[0]["array_id"] + ".json")))
    check("submit: one array of the job script, named nss_<run>, throttled, its .out in logs/",
          rc == 0 and subs[0]["elements"] == [3] and sub["throttle"] == 2 and sub["name"] == "nss_t4"
          and sub["output"] == os.path.join(rd4, "logs", "%x_%A_%a.out")
          and sub["script"].endswith("blanca/tasklist_layout.sbatch"), out)
    rc, out = run("submit", rd4)
    check("a second submit while it is queued: refused", rc == 1 and "queued or running" in out, out)
    rc, out = run("status", rd4)
    check("status: element 3 pending, element 1 given up with its reason, exit 10",
          rc == 10 and "PENDING" in out and "boom" in out, out)

    # 5. collect ---------------------------------------------------------------------------
    print("5. collect")
    rc, out = run("collect", rd4)
    check("collect while fits are left: refused", rc == 1 and "not finished" in out, out)
    from minerva_nss.products import make_catalog
    calls = []
    real_main = make_catalog.main
    make_catalog.main = lambda argv: calls.append(argv) or 0
    try:
        rc, out = run("collect", rd4, "--partial", "--workers", "3")
        want_out = os.path.join(rd4, "catalog", "minerva_testfield_seed0")
        check("--partial: the builder called once per field with the run's folders (one worker: "
              "this test process has loaded jax, and the builder's workers are forked)",
              rc == 0 and calls == [["--indir", rd4, "--field", "TESTFIELD", "--out", want_out,
                                     "--base", HERE, "--workers", "1"]] and "jax is loaded" in out, (calls, out))
        make_catalog.main = lambda argv: 1
        rc, out = run("collect", rd4, "--partial")
        check("a refusal of the builder gives exit 1", rc == 1 and "ended with 1" in out, out)
    finally:
        make_catalog.main = real_main

    code = ("import sys; from minerva_nss.production_run import nss_run as NR; "
            f"NR.Survey(NR.RunFolder({rd4!r}), refusals=False); print('jax' in sys.modules)")
    r = __import__("subprocess").run([sys.executable, "-c", code], capture_output=True, text=True, cwd=HERE)
    check("collect's own reading of the run loads no jax (the builder's workers can be forked)",
          r.stdout.strip() == "False", r.stdout + r.stderr[-500:])

    # 6. status of a 230,000-fit run ---------------------------------------------------------
    print("6. status of a 230,000-fit run")
    n_big = 230_000
    cat_big = os.path.join(TMP, "minerva_bigfield.csv")
    catalogue(cat_big, n_big, ids=list(range(1, n_big + 1)))
    t0 = time.time()
    rc, out = run("init", toml(os.path.join(TMP, "big.toml"), run="big", catalog=cat_big), "--allow-dirty")
    t_init = time.time() - t0
    rdb = os.path.join(TMP, "results", "big")
    check(f"init of 230,000 galaxies: 1,000 elements of 230 ({t_init:.0f} s)",
          rc == 0 and open(os.path.join(rdb, "fits_per_element.txt")).read() == "230\n", out)
    rf = NR.RunFolder(rdb)
    sdir = SH.shard_dir(rdb)
    os.makedirs(sdir)
    entry = {"state": "DONE", "spectra": True, "prior": "production", "logZ": -1.0, "job": "1_0",
             "packed_utc": "2026-12-17T00:00:00Z", "config_used": rf.conf["sha256"], "band_set": "bb_mb",
             "prior_sha256": rf.conf["defines"]["priors"]["production"]["sha256"]}
    for e in range(1000):
        a0, a1 = e * 230 + 1, e * 230 + 230
        name = SH.shard_name(a0, a1)
        ix = SH.new_index(name)
        off = 512
        for k in range(a0, a1 + 1):
            ix["fits"][f"{k}_production_bb_mb_seed0"] = dict(
                entry, m={s: [off + 2048 * j, 1000, 12345] for j, s in enumerate((".json", ".log", "_draws.npz", "_post.h5"))})
            off += 8192
        ix["length"] = off
        tp, ip = SH.paths(sdir, name)
        open(ip, "wb").write(SH.index_bytes(ix))
        with open(tp, "wb") as fh:
            fh.truncate(off + 1024)                                # sparse: the size is what is checked
    t0 = time.time()
    rc, out = run("status", rdb)
    dt = time.time() - t0
    n_lines = sum(1 for l in out.splitlines() if l.strip().split(" ")[0].isdigit())
    check(f"status of 230,000 fits in 1,000 shards: every fit done in {dt:.1f} s (must be < 20 s), "
          "one line per element", rc == 0 and "DONE 230000" in out and n_lines == 1000 and dt < 20, out[-600:])
    rc, out = run("status", rdb, "--brief")
    check("--brief: no element line when every element is done", rc == 0 and
          not any(l.strip().split(" ")[0].isdigit() for l in out.splitlines()), out[-300:])
    sp = os.path.join(TMP, "spot.toml")
    open(sp, "w").write(f'spot_check_of = "{rdb}"\ncode_folder = "{HERE}"\n')
    rc, out = run("init", sp, "--allow-dirty")
    rds = os.path.join(TMP, "results", "big_seed1")
    tls = [l.split() for l in open(os.path.join(rds, "task_list.txt"))] if rc == 0 else []
    cs = RC.load(os.path.join(rds, "config_used.json")) if rc == 0 else {}
    check("a spot check: run big_seed1, about 1% of the galaxies at seed 1, naming its main run",
          rc == 0 and 0.008 < len(tls) / n_big < 0.012 and {l[3] for l in tls} == {"1"}
          and cs["defines"]["spot_check_of"] == rf.conf["sha256"]
          and open(os.path.join(rds, "fits_per_element.txt")).read() == "200\n", out[-400:])
finally:
    shutil.rmtree(TMP, ignore_errors=True)

print(f"\nRESULT: {'PASS' if not FAILS else 'FAIL'}" + (f" ({len(FAILS)} failed: {FAILS})" if FAILS else ""))
sys.exit(1 if FAILS else 0)
