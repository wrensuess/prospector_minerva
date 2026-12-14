"""Local rehearsal of blanca/tasklist_layout.sbatch: the real job script, pipeline_status.py,
shards.py and generate_spectra.py's queue logic, on this machine, with Slurm, loadbalance, the fits and
the spectra computation faked (fake_fit.py, which also plays the fit workers, run_fits.py --worker;
stub_spectra.py, bin/mpirun, bin/scontrol, bin/squeue). Workers take at most WORKER_FITS = 4 fits
each here, and fake lb runs LB_SLOTS = 4 lines at once (the job script's first wave of staggered
workers is 4 lines), so that several workers take turns on one pass's queue.
It plays Slurm's part: starts the element, sends USR1 before the time limit to the job shell only
(as --signal=B:USR1), and on a `scontrol requeue` sends SIGTERM to every process of the run, then
SIGKILL after KILLWAIT s, and starts the next run with SLURM_RESTART_COUNT + 1 (same job id).

  --mode chaos (default): the restart test (blanca/chaos_monkey.sh, chaos_stages.py, CHAOS=1) on
      elements of the size of blanca/restart_test_tasks.txt (20 lines, the BAD_INPUT id first),
      each in a folder of its own, all at once, with 4 lb slots as on Blanca:
        at_once: every fit takes 8 s, WORKER_FITS 10 (Blanca's settings), so the fits the stages
          let run end in the same second;
        spread: fits of 3-6 s, WORKER_FITS 4 (workers come and go), plus a duplicate submission
          during restart 1 (-> exit 7, nothing touched);
      both through the whole sequence, plus, here only: restart 4 gets a 70 s time limit (the
      watchdog), restart 5 no usable node-local folder at all (-> requeued away from the node,
      uncounted), restart 6 an unusable LOCAL_BASE (-> the /dev/shm fallback); each must pass
      check_restart_test.py. And four runs that must NOT pass it, and must say why (CHAOS=0 after
      the stage concerned, so they end quickly):
        r1_gave_up: 4 fits, too few for restart 1;  r2_gave_up: 9 fits, too few for restart 2;
        too_many_workers: 20 lb slots for 20 lines (restart 2 has no worker that takes a second fit);
        preempted: Slurm preempts restart 1 4 s into it (a real preemption: the stages shift).
      About 4 min.
  --mode load: N elements of K fits at once, no chaos; then the status by hand, timed.

  --mode real: the same as load, with --tasklist's fits run by the real run_fits.py (its fit
      workers, --worker) and generate_spectra.py (only Slurm and loadbalance faked).

    python blanca/rehearsal/rehearse.py --work /path/to/empty/scratch/folder [--mode load -n 8 -k 12]
Ends RESULT: PASS or RESULT: FAIL. Nothing is written outside --work.
"""
import argparse
import glob
import os
import re
import shutil
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
NSS = os.path.dirname(os.path.dirname(HERE))
SCRIPT = os.environ.get("REHEARSAL_SCRIPT") or os.path.join(NSS, "blanca", "tasklist_layout.sbatch")   # the job script tested
ARRAY = "999"

WRAPPER = """#!/bin/bash
# rehearsal python: the fit and spectra modules are swapped for fakes, anything else runs as is
for a in "$@"; do
    case "$a" in
        minerva_nss.fit.run_fits|minerva_nss.products.postprocess) exec "{py}" "{here}/fake_fit.py" "$@" ;;
        minerva_nss.products.generate_spectra) exec "{py}" "{here}/stub_spectra.py" "$@" ;;
    esac
done
exec "{py}" "$@"
"""


def setup(work, n_lines_per_el, n_el, bad_line=None):
    for d in ("env/nss/bin", "env/efsps/bin", "efsps_src/efsps", "lib/slim", "slurm/jobs", "slurm/refs",
              "slurm/requests", "results", "node_local", "shm", "out"):
        os.makedirs(os.path.join(work, d), exist_ok=True)
    for env in ("nss", "efsps"):
        p = os.path.join(work, "env", env, "bin", "python")
        open(p, "w").write(WRAPPER.format(py=sys.executable, here=HERE))
        os.chmod(p, 0o755)
    open(os.path.join(work, "lib/slim/meta_data.pkl"), "wb").write(b"\0" * 1024)
    open(os.path.join(work, "lib/slim/weights.bin"), "wb").write(os.urandom(4 << 20))
    open(os.path.join(work, "not_a_folder"), "w").write("a file, so no folder can be made below it\n")
    tl = os.path.join(work, "tasks.txt")
    with open(tl, "w") as fh:
        k = 0
        for e in range(n_el):
            for j in range(n_lines_per_el):
                k += 1
                gid = 9999999 if (bad_line and k == bad_line) else 100000 + k
                fh.write(f"rehearsal.csv {gid} production 0\n")
    return tl


def base_env(work, tl, run, chunk):
    env = dict(os.environ)
    env.update({
        "NSS_ROOT": NSS, "NSS_ENV": f"{work}/env/nss", "EFSPS_ENV": f"{work}/env/efsps",
        "EFSPS_SRC": f"{work}/efsps_src", "EFSPS_LIB": f"{work}/lib/slim", "EFSPS_PARENT": f"{work}/efsps_src",
        "CURC_LB_BIN": f"{HERE}/bin", "PATH": f"{HERE}/bin:{os.environ['PATH']}",
        "FAKE_SLURM": f"{work}/slurm", "TIMEV": " ", "EXTRA": "", "TASKLIST": tl, "RUN": run,
        "RESULTS_ROOT": f"{work}/results", "CHUNK": str(chunk), "LOCAL_BASE": f"{work}/node_local",
        "SHM_BASE": f"{work}/shm", "SLURM_ARRAY_JOB_ID": ARRAY,
        "LB_WORKERS": "4", "FAKE_SPEC_S": "1.5", "POLL_S": "1", "WORKER_FITS": "4", "LB_SLOTS": "4",
        "USR1_LEAD": "30", "WATCHDOG_LEAD": "15", "FIT_BUDGET_S": "10", "PACK_EVERY": "8",
        "TRAP_PACK_S": "30", "MIN_RUN_S": "30", "PACK_TIMEOUT": "60", "SHARED_TIMEOUT": "20", "PREPARE_TIMEOUT": "60",
    })
    env.pop("SLURM_SCRATCH", None)
    return env


def set_job(work, ref, jid, state, end):
    open(f"{work}/slurm/refs/{ref}", "w").write(jid + "\n")
    open(f"{work}/slurm/jobs/{jid}", "w").write(f"{state} {end}\n")


class Element:
    """One array element's runs, as Slurm would drive them."""

    def __init__(self, work, env, i, killwait, limits, extra_env, log=print):
        self.work, self.env, self.i, self.killwait = work, env, i, killwait
        self.limits, self.extra_env, self.log = limits, extra_env, log
        self.ref, self.jid = f"{ARRAY}_{i}", str(1000 + i)
        self.out = f"{work}/out/nss_tasklist_{ARRAY}_{i}.out"
        self.restart, self.ends, self.p = 0, [], None

    def start(self):
        lim = self.limits(self.restart)
        self.t0 = time.time()
        self.end = self.t0 + lim
        self.usr1_sent = False
        set_job(self.work, self.ref, self.jid, "RUNNING", self.end)
        env = dict(self.env, SLURM_ARRAY_TASK_ID=str(self.i), SLURM_JOB_ID=self.jid,
                   SLURM_RESTART_COUNT=str(self.restart))
        env.update(self.extra_env(self.restart))
        fo = open(self.out, "a")
        self.p = subprocess.Popen(["bash", SCRIPT], env=env, stdout=fo, stderr=subprocess.STDOUT,
                                  cwd=self.work, start_new_session=True)
        fo.close()
        self.log(f"[{self.ref}] restart {self.restart} started (time limit {lim:.0f} s)")

    def _kill_group(self, sig):
        try:
            os.killpg(self.p.pid, sig)
        except ProcessLookupError:
            pass

    def _stop(self, how):
        self._kill_group(signal.SIGTERM)
        t = time.time()
        while self.p.poll() is None and time.time() - t < self.killwait:
            time.sleep(0.2)
        self._kill_group(signal.SIGKILL)
        self.p.wait()
        return how

    def step(self):
        """None while running; else how this run ended (and the next one is started if requeued)."""
        req = f"{self.work}/slurm/requests/{self.ref}"
        now = time.time()
        if os.path.exists(req):
            os.remove(req)
            state = self._stop("REQUEUED")
        elif self.p.poll() is not None:
            self._kill_group(signal.SIGKILL)               # the job's leftovers, as Slurm's cgroup
            state = "COMPLETED" if self.p.returncode == 0 else f"FAILED:{self.p.returncode}"
        elif now >= self.end:
            self._kill_group(signal.SIGKILL)
            self.p.wait()
            state = "TIMEOUT"
        else:
            if not self.usr1_sent and now >= self.end - float(self.env["USR1_LEAD"]):
                self.usr1_sent = True
                self.log(f"[{self.ref}] USR1 to the job shell (time limit in {self.env['USR1_LEAD']} s)")
                try:
                    os.kill(self.p.pid, signal.SIGUSR1)
                except ProcessLookupError:
                    pass
            return None
        self.ends.append((self.restart, state, round(time.time() - self.t0)))
        self.log(f"[{self.ref}] restart {self.restart} ended {state} after {time.time() - self.t0:.0f} s")
        if state == "REQUEUED":
            set_job(self.work, self.ref, self.jid, "PENDING", 0)
            time.sleep(1)
            self.restart += 1
            self.start()
            return None
        set_job(self.work, self.ref, self.jid, state, 0)
        return state


CHAOS_ENV = {"CHAOS": "1", "CHAOS_PACK_EVERY": "8", "CHAOS_N_PACKED": "3", "CHAOS_USR1_AFTER": "5"}
K = 20                                         # as blanca/restart_test_tasks.txt: 19 fits, BAD_INPUT first


def scenario(work, name, k, env_all, chaos_until=99, killwait=10.0):
    """One element of k task lines (the BAD_INPUT id first) in its own folder, CHAOS=1 for
    restarts 0..chaos_until and CHAOS=0 after; env_all applies to every restart. As on Blanca
    except, here only: restart 4 gets a 70 s time limit (the watchdog), restart 5 no usable
    node-local folder at all (-> requeued away from the node, uncounted), restart 6 an unusable
    LOCAL_BASE (-> the /dev/shm fallback)."""
    w = os.path.join(work, name)
    tl = setup(w, k, 1, bad_line=1)
    env = dict(base_env(w, tl, "restart_test", k), **CHAOS_ENV, **env_all)

    def extra(r):
        if r > chaos_until:
            return {"CHAOS": "0"}
        if r == 5:
            return {"SHM_BASE": "/nonexistent/rehearsal_shm"}   # (the chaos hook drops the local one)
        if r == 6:
            return {"LOCAL_BASE": f"{w}/not_a_folder/x"}
        return {}

    el = Element(w, env, 0, killwait, lambda r: 70.0 if r == 4 else 1800.0, extra,
                 log=lambda m: print(f"({name}) {m}", flush=True))
    el.name, el.tl, el.env_all = name, tl, env
    return el


def checker(el, runs=None):
    cmd = [sys.executable, f"{NSS}/blanca/check_restart_test.py", "--root", NSS, "--run", "restart_test",
           "--tasklist", el.tl, "--results-root", f"{el.work}/results", "--out", el.out]
    if runs:
        cmd += ["--runs", runs]
    return subprocess.run(cmd, capture_output=True, text=True)


def show(title, rows, ok):
    print(f"\n{title}:")
    for name, cond, det in rows:
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}{': ' + str(det) if det else ''}")
    return ok


def together(el, pd, n):
    """The largest number of a pass's fits that ended within 1 s of one another."""
    t = sorted(os.path.getmtime(f) for f in glob.glob(f"{el.work}/node_local/{pd}/*_seed*.rc")
               if not os.path.basename(f).startswith("9999999_"))
    return max([sum(1 for u in t if x <= u <= x + 1.0) for x in t] or [0])


def check_full(el, ok, dup_rc=None):
    """A full sequence: rehearsal-only checks, then check_restart_test.py (its output shown)."""
    runs = f"{el.work}/runs.txt"
    open(runs, "w").write("".join(f"{r} {s} {t}\n" for r, s, t in el.ends))
    upd = open(f"{el.work}/slurm/updates.log").read() if os.path.exists(f"{el.work}/slurm/updates.log") else ""
    rows = [("runs", True, " ".join(f"r{r}:{s}({t}s)" for r, s, t in el.ends)),
            ("restart 4 (stuck shell) ended REQUEUED, by the watchdog", any(r == 4 and s == "REQUEUED" for r, s, _ in el.ends), ""),
            ("restart 5 (no node-local folder) requeued away from the node, uncounted",
             any(r == 5 and s == "REQUEUED" for r, s, _ in el.ends) and "ExcNodeList=" in upd, upd.strip()),
            ("the element ended COMPLETED", el.ends and el.ends[-1][1] == "COMPLETED", "")]
    if dup_rc is not None or el.name == "spread":
        rows.append(("duplicate submission exits 7 and leaves the lock to the running job", dup_rc == 7, f"exit {dup_rc}"))
    if el.name == "at_once":       # fits that the stages saw end in the same second
        nl = int(el.env_all["LB_WORKERS"])
        for pd, what in (("*_r1/work/r1_p1", "restart 1"),):   # (restart 2 pass 1 lets fits go one by one)
            n = together(el, pd, nl)
            rows.append((f"{what}: {nl} fits (one per lb slot) ended within 1 s of one another", n >= nl,
                         f"at most {n} within 1 s"))
    ok = show(f"{el.name}: rehearsal-only checks", rows, ok)
    r = checker(el, runs)
    print(f"\n{el.name}: check_restart_test.py\n" + "\n".join("  " + l for l in r.stdout.splitlines()
                                                              if not l.startswith("  CHAOS")))
    if r.returncode != 0:
        print(r.stderr[-2000:])
    return ok and r.returncode == 0


def check_not_designed(el, ok, line_part, check_name, result_part, in_out=True):
    """A give-up or preemption case: the .out (a give-up) or the checker (a preemption) says so, and
    the checker fails, naming the reason."""
    out = open(el.out).read()
    r = checker(el)
    last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    return show(f"{el.name}: the test did not run as designed, and says so", (
        (f"the {'.out' if in_out else 'checker'} says '{line_part}'", line_part in (out if in_out else r.stdout), ""),
        ("check_restart_test.py fails, naming the reason", r.returncode == 1 and f"[FAIL] {check_name}" in r.stdout
         and line_part in r.stdout and last.startswith(f"RESULT: FAIL (the test did not run as designed: {result_part}"), last),
    ), ok)


def run_chaos(a):
    work = a.work
    four = {"LB_WORKERS": "4", "LB_SLOTS": "4"}
    full = [scenario(work, "at_once", K, dict(four, FAKE_FIT_S="8", WORKER_FITS="10")),   # Blanca's settings, every fit 8 s
            scenario(work, "spread", K, dict(four, WORKER_FITS="4"))]                     # 3-6 s, workers take turns
    short = [scenario(work, "r1_gave_up", 5, four, chaos_until=1),         # 4 fits: too few for restart 1
             scenario(work, "r2_gave_up", 10, four, chaos_until=2),        # 9: too few for restart 2
             scenario(work, "too_many_workers", K, {"LB_WORKERS": "20", "LB_SLOTS": "20"}, chaos_until=2),
             scenario(work, "preempted", K, dict(four, FAKE_FIT_S="8"), chaos_until=2)]   # a real preemption
    els = full + short
    for e in els:
        e.start()
    done, preempted = set(), False
    sp = full[1]
    dup, dup_rc, t_all = None, None, time.time()
    while len(done) < len(els):
        if sp.restart == 1 and dup is None and time.time() - sp.t0 > 3:      # a duplicate submission
            set_job(sp.work, "998_0", "2000", "RUNNING", time.time() + 600)
            fo = open(f"{sp.work}/out/duplicate_998_0.out", "w")
            dup = subprocess.Popen(["bash", SCRIPT], stdout=fo, stderr=subprocess.STDOUT, cwd=sp.work,
                                   start_new_session=True,
                                   env=dict(sp.env_all, SLURM_ARRAY_JOB_ID="998", SLURM_ARRAY_TASK_ID="0",
                                            SLURM_JOB_ID="2000", SLURM_RESTART_COUNT="0"))
            print("(spread) [998_0] duplicate submission of the element started", flush=True)
        if dup is not None and dup_rc is None and dup.poll() is not None:
            dup_rc = dup.returncode
            print(f"(spread) [998_0] duplicate ended with exit {dup_rc}", flush=True)
        pe = short[3]
        if not preempted and pe.restart == 1 and time.time() - pe.t0 > 4:     # Slurm preempts restart 1
            set_job(pe.work, pe.ref, pe.jid, "PENDING", 0)
            open(f"{pe.work}/slurm/requests/{pe.ref}", "w").write("preempt\n")
            print("(preempted) a real preemption of restart 1, 4 s into it", flush=True)
            preempted = True
        for j, e in enumerate(els):
            if j in done:
                continue
            if e.step() is not None or e.restart > a.max_restarts:
                done.add(j)
        if time.time() - t_all > a.max_s:
            print(f"!! rehearsal took over {a.max_s} s: stopping")
            for e in els:
                if e.p.poll() is None:
                    e._stop("STOPPED")
            break
        time.sleep(0.2)
    print(f"\nall runs ended after {time.time() - t_all:.0f} s")
    ok = True
    leftovers = subprocess.run(["pgrep", "-fl", work], capture_output=True, text=True).stdout.splitlines()
    ok = show("processes", [("no process of the rehearsal left running", not leftovers, leftovers[:3])], ok)
    ok = check_full(full[0], ok)
    ok = check_full(full[1], ok, dup_rc)
    ok = check_not_designed(short[0], ok, "gave up: no simulated preemption between two packs:",
                            "0b every CHAOS stage acted", "a CHAOS stage gave up")
    ok = check_not_designed(short[1], ok, "[restart 2 pass 1 r2p1] gave up:", "0b every CHAOS stage acted",
                            "a CHAOS stage gave up")
    ok = check_not_designed(short[2], ok, "[restart 2 pass 1 r2p1] gave up:", "0b every CHAOS stage acted",
                            "a CHAOS stage gave up")
    ok = check_not_designed(short[3], ok, "restart 1 ended without any of the test's own requeues",
                            "0a no real preemption", "a real preemption", in_out=False)
    print(f"\nREHEARSAL RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def run_load(a):
    work = a.work
    tl = setup(work, a.k, a.n)
    env = base_env(work, tl, "load_test", a.k)
    env["PACK_EVERY"] = str(a.pack_every)
    if a.mode == "real":                       # the real fits and spectra; only Slurm and lb faked
        tl = os.path.abspath(a.tasklist)
        n_lines = sum(1 for l in open(tl) if l.strip())
        a.n, a.k = -(-n_lines // a.k), a.k
        env.update(TASKLIST=tl, NSS_ENV=a.nss_env, EFSPS_ENV=a.efsps_env, EFSPS_SRC=a.efsps_src,
                   EFSPS_LIB=a.efsps_lib, EFSPS_PARENT=a.efsps_parent, EXTRA=a.extra, FIT_BUDGET_S="600",
                   LB_WORKERS=str(a.workers), LB_SLOTS=str(a.workers))
    crash = f"{work}/slurm/crash_first_drain"
    if a.mode == "load":                       # element 0's first spectra drain dies at import
        open(crash, "w").close()
    els = [Element(work, env, i, a.killwait, lambda r: 3600.0,
                   (lambda r: {"FAKE_SPEC_CRASH_FIRST": crash}) if i == 0 and a.mode == "load" else (lambda r: {}))
           for i in range(a.n)]
    els[-1].jid = ARRAY                        # as in Slurm: the last element's job id is the array's id
    t0 = time.time()
    for e in els:
        e.start()
    left = set(range(a.n))
    while left and time.time() - t0 < a.max_s:
        for i in list(left):
            if els[i].step() is not None:
                left.discard(i)
        time.sleep(0.2)
    print(f"\n{a.n} elements x {a.k} fits in {time.time() - t0:.0f} s:",
          " ".join(f"{e.ref}:{e.ends[-1][1] if e.ends else 'RUNNING'}" for e in els))
    t = time.time()
    r = subprocess.run([sys.executable, "-m", "minerva_nss.production_run.pipeline_status", "--root", NSS,
                        "--run", "load_test", "--tasklist", tl, "--results-root", f"{work}/results"],
                       capture_output=True, text=True, cwd=NSS)
    print(r.stdout[-1500:], r.stderr[-1500:])
    print(f"status by hand: exit {r.returncode} in {time.time() - t:.1f} s")
    ok = r.returncode == 0 and all(e.ends and e.ends[-1][1] == "COMPLETED" for e in els)
    # each element read its own time limit from squeue (the last one too, whose job id is the
    # array's: `squeue -j <array id>` lists the whole array) and ran once, without a requeue
    bad = []
    for e in els:
        txt = open(e.out).read()
        if len(e.ends) != 1 or "WATCHDOG" in txt or "no usable time left" in txt or " 1969" in txt \
                or " 1970" in txt or "time limit at" not in txt:
            bad.append(f"{e.ref} (job id {e.jid}): {len(e.ends)} run(s)")
    print(f"every element ran once with its own time limit: {'yes' if not bad else 'NO: ' + '; '.join(bad)}")
    ok = ok and not bad
    if a.mode == "load":                       # the crashed drain is named in the element's .out
        said = [l for l in open(els[0].out) if l.startswith("!! spectra drain") and "FileNotFoundError" in l]
        print(f"a spectra drain that died at start is reported in the .out: {said[0].strip()[:160] if said else 'NO'}")
        ok = ok and bool(said)
    if a.mode == "real":                       # each drain had its own cache folders (not ~/.cache)
        caches = glob.glob(f"{work}/node_local/*/cache/*drain*")
        mpl = [c for c in caches if glob.glob(f"{c}/mpl/fontlist*.json")]
        r2 = subprocess.run([f"{a.efsps_env}/bin/python", "-c",
                             "from platformdirs.unix import Unix; print(Unix('arviz', 'arviz').user_cache_dir)"],
                            capture_output=True, text=True, env=dict(os.environ, XDG_CACHE_HOME="/drain/own"))
        unix_ok = r2.stdout.strip().startswith("/drain/own/")
        print(f"spectra drains' own cache folders: {len(caches)}, matplotlib's cache in {len(mpl)} of them; "
              f"arviz's stamp on Linux would go to {r2.stdout.strip() or r2.stderr.strip()[-100:]}")
        ok = ok and bool(caches) and len(mpl) >= 1 and unix_ok
    print(f"\nREHEARSAL RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def real_env(a, env):
    """The real fitter and spectra in env (only Slurm and lb faked)."""
    env.update(NSS_ENV=a.nss_env, EFSPS_ENV=a.efsps_env, EFSPS_SRC=a.efsps_src, EFSPS_LIB=a.efsps_lib,
               EFSPS_PARENT=a.efsps_parent, EXTRA=a.extra, FIT_BUDGET_S="600",
               LB_WORKERS=str(a.workers), LB_SLOTS=str(a.workers))
    return env


def run_real_chaos(a):
    """The restart test's whole sequence with the real run_fits.py fit workers and generate_spectra.py
    on --tasklist (blanca/restart_test_tasks.txt), as on Blanca (4 lb slots, WORKER_FITS 10); runs
    get 3600 s (restart 4: 70 s, the watchdog). Then check_restart_test.py."""
    el = scenario(a.work, "real", 1, {})
    tl = os.path.abspath(a.tasklist)
    k = sum(1 for l in open(tl) if l.strip())
    el.env_all.update(real_env(a, dict(el.env_all)), TASKLIST=tl, CHUNK=str(k), WORKER_FITS="10")
    el.env, el.tl = el.env_all, tl
    el.limits = lambda r: 70.0 if r == 4 else 3600.0
    first = el.extra_env                       # restart 4 (70 s here) must still start a pass, whose
    el.extra_env = lambda r: dict(first(r), **({"FIT_BUDGET_S": "10"} if r == 4 else {}))   # scan hangs
    el.start()
    t_all = time.time()
    while el.step() is None and el.restart <= a.max_restarts:
        if time.time() - t_all > a.max_s:
            print(f"!! rehearsal took over {a.max_s} s: stopping")
            el._stop("STOPPED")
            break
        time.sleep(0.5)
    print(f"\nall runs ended after {time.time() - t_all:.0f} s")
    leftovers = subprocess.run(["pgrep", "-fl", a.work], capture_output=True, text=True).stdout.splitlines()
    ok = show("processes", [("no process of the rehearsal left running", not leftovers, leftovers[:3])], True)
    ok = check_full(el, ok)
    print(f"\nREHEARSAL RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def run_missing(a):
    """A catalogue that is not there (the real fitter): --n-missing task lines name a missing
    catalogue, followed by the first --n-good lines of --tasklist. Every fit of the missing one
    fails inside its worker (the worker goes on to its next fit); that is most of the pass, so
    the circuit breaker trips (no failure recorded), the finished fits are packed, the element
    requeues once, trips again and stops with exit 6."""
    w = a.work
    tl = os.path.join(w, "tasks_missing.txt")
    setup(w, 1, 1)
    good = [l for l in open(a.tasklist) if l.strip() and not l.split()[1].startswith("9999999")][:a.n_good]
    with open(tl, "w") as fh:
        for j in range(a.n_missing):
            fh.write(f"minerva_missing_catalogue.fits {1000001 + j} production 0\n")
        fh.writelines(good)
    k = a.n_missing + len(good)
    env = real_env(a, base_env(w, tl, "missing_catalogue", k))
    env["TASKLIST"] = tl
    el = Element(w, env, 0, a.killwait, lambda r: 3600.0, lambda r: {})
    el.start()
    t0 = time.time()
    while el.step() is None and time.time() - t0 < a.max_s:
        time.sleep(0.5)
    out = open(el.out).read()
    sys.path.insert(0, NSS)
    from minerva_nss.production_run import pipeline_status as PS
    r = PS.Run(NSS, "missing_catalogue", tl, results_root=f"{w}/results")
    states, fails = {}, {}
    for line in r.lines:
        f = r.classify(line, spectra=True, max_fails=10 ** 9)
        states[os.path.basename(f.stem)] = f.state
        fails[os.path.basename(f.stem)] = r.fails(f.stem)
    nfail = {b: s.get("fits", 0) for b, s in fails.items() if s.get("fits", 0)}
    wlogs = glob.glob(f"{w}/node_local/*/work/*/worker*.log")
    went_on = [p for p in wlogs if re.search(r"rc 1 .*\n(.*\n)*.* rc 0 ", open(p).read())]
    fit_logs = glob.glob(f"{w}/node_local/*/res/*/100000[1-9]_production_seed0.log")
    why = ""
    for p in fit_logs:
        tb = [l for l in open(p) if "Error" in l or "error" in l]
        if tb:
            why = tb[-1].strip()[:200]
            break
    good_b = [f"{l.split()[1]}_{l.split()[2]}_seed{l.split()[3]}" for l in good]
    ok = show("a missing catalogue (real fitter)", [
        ("runs", True, " ".join(f"r{x}:{s}({t}s)" for x, s, t in el.ends)),
        ("why a fit of the missing catalogue failed (its log)", bool(why), why),
        ("the circuit breaker tripped, then tripped again: exit 6", el.ends and el.ends[-1][1] == "FAILED:6"
         and out.count("CIRCUIT BREAKER") >= 2, f"{out.count('CIRCUIT BREAKER')} trips"),
        ("no failure recorded for any fit (the breaker records none)", not nfail, str(nfail)),
        (f"the {len(good_b)} good fits finished and packed (DONE)", all(states.get(b) == "DONE" for b in good_b),
         {b: states.get(b) for b in good_b}),
        ("a worker went on to a good fit after a failed one (rc 1 then rc 0 in one worker's log)",
         bool(went_on), f"{len(went_on)} worker log(s)"),
    ], True)
    print(f"\nREHEARSAL RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--work", required=True, help="an empty scratch folder (removed and remade)")
    p.add_argument("--mode", choices=("chaos", "load", "real", "real-chaos", "missing"), default="chaos",
                   help="real: --tasklist's fits with the real run_fits.py and generate_spectra.py; real-chaos: "
                        "the restart test with them; missing: a missing catalogue with them")
    p.add_argument("--n-missing", type=int, default=6, help="missing: lines naming the missing catalogue")
    p.add_argument("--n-good", type=int, default=2, help="missing: good lines from --tasklist")
    p.add_argument("--tasklist", help="real: the task list (catalogue paths relative to the code folder)")
    p.add_argument("--extra", default="--no-full-npz", help="real: EXTRA, extra run_fits.py options")
    p.add_argument("--workers", type=int, default=4, help="real: fake lb's workers")
    p.add_argument("--nss-env", default=os.path.dirname(os.path.dirname(sys.executable)))
    p.add_argument("--efsps-env", default=None)
    p.add_argument("--efsps-src", default=os.environ.get("EFSPS_SRC"))
    p.add_argument("--efsps-lib", default=os.environ.get("EFSPS_LIB"))
    p.add_argument("--efsps-parent", default=os.environ.get("EFSPS_PARENT"))
    p.add_argument("-n", type=int, default=6, help="load: elements")
    p.add_argument("-k", type=int, default=30, help="fits per element")
    p.add_argument("--pack-every", type=int, default=8, help="load: PACK_EVERY")
    p.add_argument("--killwait", type=float, default=10.0, help="s between SIGTERM and SIGKILL (Slurm's KillWait)")
    p.add_argument("--max-restarts", type=int, default=12)
    p.add_argument("--max-s", type=float, default=1800.0)
    a = p.parse_args()
    a.work = os.path.abspath(a.work)
    if os.path.isdir(a.work):
        shutil.rmtree(a.work)
    os.makedirs(a.work)
    return {"chaos": run_chaos, "real-chaos": run_real_chaos, "missing": run_missing}.get(a.mode, run_load)(a)


if __name__ == "__main__":
    sys.exit(main())
