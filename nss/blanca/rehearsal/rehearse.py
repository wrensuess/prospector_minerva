"""Local rehearsal of blanca/tasklist_layout.sbatch: the real job script, pipeline_status.py,
shards.py and spectra_nss.py's queue logic, on this machine, with Slurm, loadbalance, the fits and
the spectra computation faked (fake_fit.py, which also plays the fit workers, nss_jax.py --worker;
stub_spectra.py, bin/mpirun, bin/scontrol, bin/squeue). Workers take at most WORKER_FITS = 4 fits
each here, and fake lb runs LB_SLOTS = 4 lines at once (the job script's first wave of staggered
workers is 4 lines), so that several workers take turns on one pass's queue.
It plays Slurm's part: starts the element, sends USR1 before the time limit to the job shell only
(as --signal=B:USR1), and on a `scontrol requeue` sends SIGTERM to every process of the run, then
SIGKILL after KILLWAIT s, and starts the next run with SLURM_RESTART_COUNT + 1 (same job id).

  --mode chaos (default): one element with CHAOS=1 through the restart test's whole sequence
      (blanca/chaos_monkey.sh), plus, here only: restart 4 gets a 70 s time limit (the watchdog),
      restart 5 has no usable node-local folder at all (-> requeue away from the node, uncounted),
      restart 6 an unusable LOCAL_BASE (-> the /dev/shm fallback), and a duplicate submission of
      the element during restart 1 (-> exit 7, nothing touched). Then check_restart_test.py.
      About 5 min.
  --mode load: N elements of K fits at once, no chaos; then the status by hand, timed.

  --mode real: the same as load, with --tasklist's fits run by the real nss_jax.py (its fit
      workers, --worker) and spectra_nss.py (only Slurm and loadbalance faked).

    python blanca/rehearsal/rehearse.py --work /path/to/empty/scratch/folder [--mode load -n 8 -k 12]
Ends RESULT: PASS or RESULT: FAIL. Nothing is written outside --work.
"""
import argparse
import glob
import os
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
# rehearsal python: the fit and spectra scripts are swapped for fakes, anything else runs as is
for a in "$@"; do
    case "$a" in
        nss_jax.py|postprocess_nss.py) exec "{py}" "{here}/fake_fit.py" "$@" ;;
        spectra_nss.py) exec "{py}" "{here}/stub_spectra.py" "$@" ;;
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


def run_chaos(a):
    work = a.work
    tl = setup(work, a.k, 1, bad_line=a.k // 2)
    env = base_env(work, tl, "restart_test", a.k)
    env["CHAOS"] = "1"
    env.update({"CHAOS_PACK_EVERY": "8", "CHAOS_N_PACKED": "3", "CHAOS_KILL_AFTER": "8", "CHAOS_LB_AFTER": "6", "CHAOS_USR1_AFTER": "5"})

    def limits(r):
        return 70.0 if r == 4 else 1800.0

    def extra(r):
        if r == 5:
            return {"SHM_BASE": "/nonexistent/rehearsal_shm"}   # (the chaos hook drops the local one)
        if r == 6:
            return {"LOCAL_BASE": f"{work}/not_a_folder/x"}
        return {}

    el = Element(work, env, 0, a.killwait, limits, extra)
    el.start()
    dup, dup_rc, t_all = None, None, time.time()
    while True:
        if el.restart == 1 and dup is None and time.time() - el.t0 > 3:
            set_job(work, "998_0", "2000", "RUNNING", time.time() + 600)
            fo = open(f"{work}/out/duplicate_998_0.out", "w")
            dup = subprocess.Popen(["bash", SCRIPT], stdout=fo, stderr=subprocess.STDOUT, cwd=work,
                                   start_new_session=True,
                                   env=dict(env, SLURM_ARRAY_JOB_ID="998", SLURM_ARRAY_TASK_ID="0",
                                            SLURM_JOB_ID="2000", SLURM_RESTART_COUNT="0"))
            print("[998_0] duplicate submission of element 0 started")
        if dup is not None and dup_rc is None and dup.poll() is not None:
            dup_rc = dup.returncode
            print(f"[998_0] duplicate ended with exit {dup_rc}")
        st = el.step()
        if st is not None or el.restart > a.max_restarts:
            break
        if time.time() - t_all > a.max_s:
            print(f"!! rehearsal took over {a.max_s} s: stopping")
            el._stop("STOPPED")
            break
        time.sleep(0.2)
    runs = f"{work}/runs.txt"
    open(runs, "w").write("".join(f"{r} {s} {t}\n" for r, s, t in el.ends))
    print(f"\nruns ({time.time() - t_all:.0f} s in all):", " ".join(f"r{r}:{s}({t}s)" for r, s, t in el.ends))
    upd = open(f"{work}/slurm/updates.log").read() if os.path.exists(f"{work}/slurm/updates.log") else ""
    ok = True
    print("\nrehearsal-only checks:")
    for name, cond, det in (
        ("duplicate submission exits 7 and leaves the lock to the running job", dup_rc == 7, f"exit {dup_rc}"),
        ("restart 4 (stuck shell) ended REQUEUED, by the watchdog",
         any(r == 4 and s == "REQUEUED" for r, s, _ in el.ends), ""),
        ("restart 5 (no node-local folder) requeued away from the node, uncounted",
         any(r == 5 and s == "REQUEUED" for r, s, _ in el.ends) and "ExcNodeList=" in upd, upd.strip()),
        ("the element ended COMPLETED", el.ends and el.ends[-1][1] == "COMPLETED", ""),
    ):
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}{': ' + det if det else ''}")
    leftovers = [l for l in subprocess.run(["pgrep", "-fl", work], capture_output=True, text=True).stdout.splitlines()]
    ok &= not leftovers
    print(f"  [{'PASS' if not leftovers else 'FAIL'}] no process of the rehearsal left running {leftovers[:3]}")
    print("\ncheck_restart_test.py:")
    rc = subprocess.run([sys.executable, f"{NSS}/blanca/check_restart_test.py", "--root", NSS,
                         "--run", "restart_test", "--tasklist", tl, "--results-root", f"{work}/results",
                         "--out", el.out, "--runs", runs]).returncode
    ok &= rc == 0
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
    r = subprocess.run([sys.executable, f"{NSS}/pipeline_status.py", "--root", NSS, "--run", "load_test",
                        "--tasklist", tl, "--results-root", f"{work}/results"], capture_output=True, text=True)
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


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--work", required=True, help="an empty scratch folder (removed and remade)")
    p.add_argument("--mode", choices=("chaos", "load", "real"), default="chaos",
                   help="real: --tasklist's fits with the real nss_jax.py and spectra_nss.py")
    p.add_argument("--tasklist", help="real: the task list (catalogue paths relative to nss/)")
    p.add_argument("--extra", default="--no-full-npz", help="real: EXTRA, extra nss_jax.py options")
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
    return run_chaos(a) if a.mode == "chaos" else run_load(a)


if __name__ == "__main__":
    sys.exit(main())
