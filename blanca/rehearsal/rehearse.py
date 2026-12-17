"""Local rehearsal of blanca/tasklist_layout.sbatch: the real job script, pipeline_status.py,
shards.py and generate_spectra.py's queue logic, on this machine, with Slurm, loadbalance, the fits and
the spectra computation faked (fake_fit.py, which also plays the fit workers, run_fits.py --worker;
stub_spectra.py, bin/mpirun, bin/scontrol, bin/squeue). Workers take at most WORKER_FITS = 4 fits
each here, and fake lb runs LB_SLOTS = 4 lines at once (the job script's first wave of staggered
workers is 4 lines), so that several workers take turns on one pass's queue.
It plays Slurm's part: starts the element, sends USR1 before the time limit to the job shell only
(as --signal=B:USR1), and on a `scontrol requeue` sends SIGTERM to every process of the run, then
SIGKILL after KILLWAIT s, and starts the next run with SLURM_RESTART_COUNT + 1 (same job id).
Every run gets a run config (run_config.py write --allow-dirty: the tree may have local changes
while the job script is developed), passed as CONFIG_USED; the fake fits' task lists name a small CSV
catalogue made here (every id with use_phot = 1; the fake fitter still makes id 9999999 bad input).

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
      Then two runs of the run config (no chaos):
        resubmit: a run finished under config A; resubmitted with another config B for the same
          RUN -> exit 9, nothing refitted; resubmitted with RUN only -> runs under the run folder's
          copy (A), exit 0, nothing refitted;
        foreign: a finished fit made under another config (and one made before run configs, named
          without a band set) in the run folder -> the element stops (exit 9) before any fit, and
          the status by hand lists them as OTHER_CONFIG (exit 19).
      About 5 min.
  --mode load: N elements of K fits at once, no chaos; then the status by hand, timed.

  --mode driver: a small field (N elements of K fits) run with the driver alone
      (minerva_nss/production_run/nss_run.py; the fake sbatch, squeue, sacct and scontrol in bin/,
      and FakeSlurm here, which runs what was submitted): init from a config.toml (again: nothing
      changes; changed: refused), submit (at most 2 at once), a second submit refused while the
      jobs are queued, an outage that kills the run, a cut-short shard, a task list and a run
      config edited by hand (refused), then submit again and run to the end: only the elements
      with work left are submitted, and status says every fit finished. About 2 min for -n 6 -k 4.

  --mode real: the same as load, with --tasklist's fits run by the real run_fits.py (its fit
      workers, --worker) and generate_spectra.py (only Slurm and loadbalance faked). Fails if a
      fit the run's config selected ends as bad input (every one is in its catalogue with use_phot = 1).

  In the real modes the config is written for --tasklist's lines whose id is in its catalogue with
  use_phot = 1 (a config refuses the others; restart_test_tasks.txt's id 9999999 is left out,
  so real-chaos expects no BAD_INPUT); --config-options are passed to `run_config write` (an
  EXTRA option the config fixes, e.g. --n-live, must be given there too).

    python blanca/rehearsal/rehearse.py --work /path/to/empty/scratch/folder [--mode load -n 8 -k 12]
Ends RESULT: PASS or RESULT: FAIL. Nothing is written outside --work.
"""
import argparse
import glob
import json
import os
import re
import shlex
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


CATALOG = "rehearsal.csv"                      # the fake fits' catalogue, in --work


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
    cat = os.path.join(work, CATALOG)
    k, ids = 0, []
    for e in range(n_el):
        for j in range(n_lines_per_el):
            k += 1
            ids.append(9999999 if (bad_line and k == bad_line) else 100000 + k)
    with open(cat, "w") as fh:                 # every id with use_phot = 1 (a config needs that)
        fh.write("id,use_phot,f_f444w,e_f444w\n" + "".join(f"{i},1,100.0,10.0\n" for i in ids))
    with open(tl, "w") as fh:
        fh.writelines(f"{cat} {i} production 0\n" for i in ids)
    return tl


def write_config(work, tl, run, env, out="config_used.json", base=None, options=()):
    """The run's config (run_config.py write --allow-dirty), in the job's environment, for
    task list tl (catalogue paths relative to base, default the code folder); its path."""
    path = os.path.join(work, out)
    cats = sorted({l.split()[0] for l in open(tl) if l.strip()})
    fields = [a for c in cats if "minerva" not in os.path.basename(c).lower() for a in ("--field", f"{c}=REHEARSAL")]
    r = subprocess.run([sys.executable, "-m", "minerva_nss.production_run.run_config", "write",
                        "--tasklist", tl, "--results-root", env["RESULTS_ROOT"], "--run", run,
                        "--base", base or NSS, "--allow-dirty", "--out", path, *fields, *options],
                       capture_output=True, text=True, cwd=base or NSS, env=env)
    if r.returncode != 0:
        raise SystemExit(f"rehearsal: could not write the config for {tl}:\n{r.stdout}{r.stderr}")
    return path


def code_path(path, base=NSS):
    """A task list's catalogue path, resolved against the code folder."""
    return path if os.path.isabs(path) else os.path.join(base, path)


def config_tasklist(src, dst, base=NSS):
    """A copy of task list src with only the lines a config takes (id in its catalogue with
    use_phot = 1); how many lines were left out."""
    sys.path.insert(0, NSS)
    from minerva_nss.production_run import run_config as RC
    lines = [l for l in open(src) if l.strip()]
    sel = {c: RC.catalog_selection(RC.resolve(c, base))[0] for c in {l.split()[0] for l in lines}}
    norm = RC._id_normaliser()
    keep = [l for l in lines if sel[l.split()[0]].get(norm(l.split()[1])) == 1]
    open(dst, "w").writelines(keep)
    return len(lines) - len(keep)


def base_env(work, tl, run, chunk):
    env = dict(os.environ)
    env.update({
        "NSS_ROOT": NSS, "NSS_ENV": f"{work}/env/nss", "EFSPS_ENV": f"{work}/env/efsps",
        "EFSPS_SRC": f"{work}/efsps_src", "EFSPS_LIB": f"{work}/lib/slim",
        "CURC_LB_BIN": f"{HERE}/bin", "PATH": f"{HERE}/bin:{os.environ['PATH']}",
        "FAKE_SLURM": f"{work}/slurm", "TIMEV": " ", "EXTRA": "--full-npz", "TASKLIST": tl, "RUN": run,
        "RESULTS_ROOT": f"{work}/results", "CHUNK": str(chunk), "LOCAL_BASE": f"{work}/node_local",
        "SHM_BASE": f"{work}/shm", "SLURM_ARRAY_JOB_ID": ARRAY,
        "LB_WORKERS": "4", "FAKE_SPEC_S": "1.5", "POLL_S": "1", "WORKER_FITS": "4", "LB_SLOTS": "4",
        "USR1_LEAD": "30", "WATCHDOG_LEAD": "15", "FIT_BUDGET_S": "10", "PACK_EVERY": "8",
        "TRAP_PACK_S": "30", "MIN_RUN_S": "30", "PACK_TIMEOUT": "60", "SHARED_TIMEOUT": "20", "PREPARE_TIMEOUT": "60",
    })
    env.pop("SLURM_SCRATCH", None)
    env["CONFIG_USED"] = write_config(work, tl, run, env, options=("--full-npz",))   # full .npz: postprocessing reruns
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
        self.script, self.cwd = SCRIPT, work
        self.restart, self.ends, self.p = 0, [], None

    def start(self):
        lim = self.limits(self.restart)
        self.t0 = time.time()
        self.end = self.t0 + lim
        self.usr1_sent = False
        set_job(self.work, self.ref, self.jid, "RUNNING", self.end)
        os.makedirs(f"{self.work}/slurm/starts", exist_ok=True)
        open(f"{self.work}/slurm/starts/{self.jid}", "w").write(f"{self.t0}\n")
        env = dict(self.env, SLURM_ARRAY_TASK_ID=str(self.i), SLURM_JOB_ID=self.jid,
                   SLURM_RESTART_COUNT=str(self.restart))
        env.update(self.extra_env(self.restart))
        fo = open(self.out, "a")
        self.p = subprocess.Popen(["bash", self.script], env=env, stdout=fo, stderr=subprocess.STDOUT,
                                  cwd=self.cwd, start_new_session=True)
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
            how = open(req).read().strip()
            os.remove(req)
            state = self._stop("CANCELLED" if how == "cancel" else "REQUEUED")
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
        os.makedirs(f"{self.work}/slurm/ends", exist_ok=True)
        open(f"{self.work}/slurm/ends/{self.jid}", "w").write(f"{time.time()}\n")
        return state


class FakeSlurm:
    """Slurm's scheduler for what fake sbatch submitted (slurm/submitted/<array id>.json): each
    element is started as an Element (requeues included) with the environment it was submitted
    with, in its submission folder, its .out where --output says; at most the array's %N at once.
    outage(): every running element killed and every queued one dropped (a cluster outage or an
    scancel of the whole run), as Slurm lists them afterwards: CANCELLED."""

    def __init__(self, work, killwait=10.0, limit_s=1800.0, log=print):
        self.work, self.d, self.killwait, self.limit_s, self.log = work, f"{work}/slurm", killwait, limit_s, log
        self.subs, self.running, self.started = {}, {}, set()

    def _load(self):
        for p in sorted(glob.glob(f"{self.d}/submitted/*.json")):
            arr = os.path.basename(p)[:-5]
            if arr not in self.subs:
                self.subs[arr] = json.load(open(p))

    def _state(self, jid):
        try:
            return open(f"{self.d}/jobs/{jid}").read().split()[0]
        except (FileNotFoundError, IndexError):
            return None

    def _element(self, sub, t, jid):
        env = dict(sub["env"], SLURM_ARRAY_JOB_ID=sub["array_id"])
        el = Element(self.work, env, t, self.killwait, lambda r: self.limit_s, lambda r: {}, log=self.log)
        el.ref, el.jid, el.script, el.cwd = f"{sub['array_id']}_{t}", jid, sub["script"], sub["cwd"]
        out = (sub["output"].replace("%x", sub["name"]).replace("%A", sub["array_id"])
               .replace("%a", str(t)))
        el.out = out if os.path.isabs(out) else os.path.join(sub["cwd"], out)
        os.makedirs(os.path.dirname(el.out), exist_ok=True)
        return el

    def tick(self):
        """Steps every running element and starts pending ones; how many are running or queued."""
        self._load()
        for ref, el in list(self.running.items()):
            if el.step() is not None:
                del self.running[ref]
        queued = 0
        for arr, sub in self.subs.items():
            n_run = sum(1 for r in self.running if r.startswith(arr + "_"))
            for t, jid in sub["elements"]:
                ref = f"{arr}_{t}"
                if ref in self.running or ref in self.started or self._state(jid) != "PENDING":
                    continue
                queued += 1
                if sub["throttle"] is None or n_run < sub["throttle"]:
                    el = self._element(sub, t, jid)
                    self.running[ref] = el
                    self.started.add(ref)
                    el.start()
                    n_run += 1
                    queued -= 1
        return len(self.running) + queued

    def run_until(self, done, max_s=600.0):
        """tick() until done() is true or nothing is running or queued; True if done()."""
        t0 = time.time()
        while time.time() - t0 < max_s:
            if done():
                return True
            if self.tick() == 0:
                return bool(done())
            time.sleep(0.2)
        return False

    def outage(self):
        for ref, el in list(self.running.items()):
            el._kill_group(signal.SIGKILL)
            el.p.wait()
            set_job(self.work, el.ref, el.jid, "CANCELLED", 0)
            del self.running[ref]
        for arr, sub in self.subs.items():
            for t, jid in sub["elements"]:
                if self._state(jid) in ("PENDING", "RUNNING"):
                    set_job(self.work, f"{arr}_{t}", jid, "CANCELLED", 0)
                    self.started.add(f"{arr}_{t}")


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
           "--tasklist", el.tl, "--results-root", f"{el.work}/results", "--out", el.out,
           "--expect-bad-input", str(getattr(el, "expect_bad_input", 1))]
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
    ok = run_config_runs(work, ok)
    print(f"\nREHEARSAL RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def run_once(el, max_s=300.0):
    """Start el and drive it until it ends (requeues included); how its last run ended."""
    el.start()
    t0 = time.time()
    while True:
        st = el.step()
        if st is not None:
            return st
        if time.time() - t0 > max_s:
            return el._stop("STOPPED")
        time.sleep(0.2)


def submission(work, name, env, array, jid):
    """Element 0 submitted as array job `array` (job id jid) with env."""
    el = Element(work, dict(env, SLURM_ARRAY_JOB_ID=array), 0, 10.0, lambda r: 1800.0, lambda r: {},
                 log=lambda m: print(f"({name}) {m}", flush=True))
    el.ref, el.jid, el.out = f"{array}_0", jid, f"{work}/out/nss_tasklist_{array}_0.out"
    return el


def run_config_runs(work, ok):
    """The run config's two runs (module docstring): resubmit and foreign."""
    sys.path.insert(0, HERE)
    import fake_outputs as FO
    from minerva_nss.utils import fit_stem
    # resubmit: finished under config A; then config B for the same RUN; then RUN only
    w = os.path.join(work, "resubmit")
    tl = setup(w, 4, 1)
    env = dict(base_env(w, tl, "resubmit", 4), CHAOS="0")
    st1 = run_once(submission(w, "resubmit", env, ARRAY, "1000"))
    idx = os.path.join(w, "results", "resubmit", "shards", "0000001-0000004.idx.json")
    idx1 = open(idx).read() if os.path.exists(idx) else ""
    m_b = write_config(w, tl, "resubmit", env, out="config_used_b.json", options=("--full-npz", "--n-live", "500"))
    el2 = submission(w, "resubmit", dict(env, CONFIG_USED=m_b), "997", "3001")
    st2 = run_once(el2)
    out2 = open(el2.out).read()
    idx2 = open(idx).read() if os.path.exists(idx) else ""
    run_copy = json.load(open(os.path.join(w, "results", "resubmit", "config_used.json")))
    env3 = {k: v for k, v in env.items() if k != "CONFIG_USED"}
    el3 = submission(w, "resubmit", env3, "996", "3002")
    st3 = run_once(el3)
    out3 = open(el3.out).read()
    idx3 = open(idx).read() if os.path.exists(idx) else ""
    ran3 = glob.glob(f"{w}/node_local/nss_996_0_r*/work/*/worker*.log")
    ok = show("resubmit: one run, one config", [
        ("the run under config A ended COMPLETED with its 4 fits packed", st1 == "COMPLETED"
         and len(json.loads(idx1 or "{}").get("fits", {})) == 4, st1),
        ("resubmitted with config B: exit 9, nothing refitted (the shard unchanged)",
         st2 == "FAILED:9" and "is not this run's config" in out2 and idx2 == idx1, st2),
        ("the run folder keeps config A", run_copy["sha256"] == json.load(open(env["CONFIG_USED"]))["sha256"], ""),
        ("resubmitted with RUN only: runs under the run folder's copy, exit 0, nothing refitted",
         st3 == "COMPLETED" and f"config {w}/results/resubmit/config_used.json" in out3 and idx3 == idx1
         and not ran3, f"{st3}; {len(ran3)} worker log(s)"),
    ], ok)
    # foreign: a fit made under another config, and one from before run configs, in the run folder
    w = os.path.join(work, "foreign")
    tl = setup(w, 4, 1)
    env = dict(base_env(w, tl, "foreign", 4), CHAOS="0")
    conf = json.load(open(env["CONFIG_USED"]))
    d = os.path.join(w, "results", "foreign", "production")
    os.makedirs(d)
    FO.write_json(os.path.join(d, fit_stem("100002", "production", 0, "bb_mb") + ".json"),
                  {"status": "ok", "logZ": 1.0, "config_used": {"sha256": "f" * 64, "run": "elsewhere"},
                   "photometry": {"band_set": "bb_mb"},
                   "prior": {"file_sha256": conf["defines"]["priors"]["production"]["sha256"]}})
    FO.write_json(os.path.join(d, fit_stem("100003", "production", 0) + ".json"), {"status": "ok", "logZ": 1.0})
    el = submission(w, "foreign", env, ARRAY, "1000")
    st = run_once(el)
    out = open(el.out).read()
    ran = glob.glob(f"{w}/node_local/*/work/*/worker*.log")
    r = subprocess.run([sys.executable, "-m", "minerva_nss.production_run.pipeline_status", "--root", NSS,
                        "--run", "foreign", "--tasklist", tl, "--results-root", f"{w}/results"],
                       capture_output=True, text=True, cwd=NSS)
    listed = [l for l in r.stdout.splitlines() if l.strip().startswith("OTHER_CONFIG")]
    ok = show("foreign: results under another config", [
        ("the element stopped (exit 9) before any fit", st == "FAILED:9" and "another config" in out
         and not ran, f"{st}; {len(ran)} worker log(s)"),
        ("by hand: both listed as OTHER_CONFIG, exit 19", r.returncode == 19 and len(listed) == 2
         and any("100002" in l for l in listed) and any("100003" in l for l in listed),
         f"exit {r.returncode}: {listed}"),
    ], ok)
    return ok


def run_load(a):
    work = a.work
    tl = setup(work, a.k, a.n)
    env = base_env(work, tl, "load_test", a.k)
    env["PACK_EVERY"] = str(a.pack_every)
    if a.mode == "real":                       # the real fits and spectra; only Slurm and lb faked
        tl = real_tasklist(a, work)
        n_lines = sum(1 for l in open(tl) if l.strip())
        a.n, a.k = -(-n_lines // a.k), a.k
        real_env(a, env)
        env.update(TASKLIST=tl)
        env["CONFIG_USED"] = write_config(work, tl, "load_test", env, options=shlex.split(a.config_options))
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
    if a.mode == "real":                       # the config took only ids in their catalogue with
        m = re.search(r"\bBAD_INPUT (\d+)", r.stdout)   # use_phot = 1: none of them may end as bad input
        n_bad = int(m.group(1)) if m else -1
        print(f"fits the run's config selected that ended as bad input: {n_bad if m else 'not reported'}"
              + "".join(f"\n  {l.strip()}" for l in r.stdout.splitlines()
                        if l.strip().startswith("BAD_INPUT ")))
        ok = ok and n_bad == 0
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


def real_tasklist(a, work):
    """--tasklist as a config takes it (config_tasklist), in work."""
    tl = os.path.join(work, "tasks_real.txt")
    n = config_tasklist(os.path.abspath(a.tasklist), tl)
    if n:
        print(f"{n} line(s) of {a.tasklist} left out: their id is not in the catalogue with use_phot = 1 "
              "(a config refuses them)", flush=True)
    return tl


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
    tl = real_tasklist(a, el.work)
    k = sum(1 for l in open(tl) if l.strip())
    el.env_all.update(real_env(a, dict(el.env_all)), TASKLIST=tl, CHUNK=str(k), WORKER_FITS="10")
    el.env_all["CONFIG_USED"] = write_config(el.work, tl, "restart_test", el.env_all,
                                             options=shlex.split(a.config_options))
    el.env, el.tl = el.env_all, tl
    el.expect_bad_input = sum(1 for l in open(tl) if l.split()[1] == "9999999")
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
    """A catalogue that went missing after the run's config was written (the real setup): the
    config names a copy of --tasklist's first catalogue, with its first --n-missing lines, and
    the first --n-good lines of --tasklist; the copy is removed before the job starts. The
    element's start check finds the catalogue missing and stops it (exit 9) before any fit: no
    fit runs, no failure is recorded, nothing is packed."""
    w = a.work
    setup(w, 1, 1)
    src = real_tasklist(a, w)
    lines = [l for l in open(src) if l.strip()]
    cat0 = lines[0].split()[0]
    gone = os.path.join(w, "minerva_missing_catalogue" + os.path.splitext(cat0)[1])
    shutil.copy(code_path(cat0), gone)
    tl = os.path.join(w, "tasks_missing.txt")
    with open(tl, "w") as fh:
        fh.writelines([f"{gone} {' '.join(l.split()[1:])}\n" for l in lines if l.split()[0] == cat0][:a.n_missing])
        fh.writelines(lines[:a.n_good])
    k = sum(1 for l in open(tl) if l.strip())
    env = real_env(a, base_env(w, tl, "missing_catalogue", k))
    env["TASKLIST"] = tl
    env["CONFIG_USED"] = write_config(w, tl, "missing_catalogue", env, options=shlex.split(a.config_options))
    os.remove(gone)
    el = Element(w, env, 0, a.killwait, lambda r: 3600.0, lambda r: {})
    el.start()
    t0 = time.time()
    while el.step() is None and time.time() - t0 < a.max_s:
        time.sleep(0.5)
    out = open(el.out).read()
    fit_logs = glob.glob(f"{w}/node_local/*/res/*/*_seed*.log")
    state_files = glob.glob(f"{w}/results/missing_catalogue/.state/*_seed*.json")
    ok = show("a catalogue missing at the job's start (real setup)", [
        ("runs", True, " ".join(f"r{x}:{s}({t}s)" for x, s, t in el.ends)),
        ("the start check names the missing catalogue", "minerva_missing_catalogue" in out and "not found" in out, ""),
        ("the element stopped with exit 9, once", [e[1] for e in el.ends] == ["FAILED:9"], ""),
        ("no fit ran, no failure recorded, nothing packed", not fit_logs and not state_files
         and not glob.glob(f"{w}/results/missing_catalogue/shards/*.tar"), f"{len(fit_logs)} fit log(s)"),
    ], True)
    print(f"\nREHEARSAL RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def driver_env(work):
    """The environment a person's shell would have on the login node, with the fake Slurm and
    the fake fits: what `nss-run submit` passes on to the jobs (sbatch --export=ALL)."""
    env = dict(os.environ)
    env.update({
        "NSS_ENV": f"{work}/env/nss", "EFSPS_ENV": f"{work}/env/efsps",
        "EFSPS_SRC": f"{work}/efsps_src", "EFSPS_LIB": f"{work}/lib/slim",
        "CURC_LB_BIN": f"{HERE}/bin", "PATH": f"{HERE}/bin:{os.environ['PATH']}",
        "FAKE_SLURM": f"{work}/slurm", "TIMEV": " ", "EXTRA": "", "LOCAL_BASE": f"{work}/node_local",
        "SHM_BASE": f"{work}/shm", "LB_WORKERS": "4", "FAKE_SPEC_S": "1.5", "POLL_S": "1",
        "WORKER_FITS": "4", "LB_SLOTS": "4", "USR1_LEAD": "30", "WATCHDOG_LEAD": "15",
        "FIT_BUDGET_S": "10", "PACK_EVERY": "8", "TRAP_PACK_S": "30", "MIN_RUN_S": "30",
        "PACK_TIMEOUT": "60", "SHARED_TIMEOUT": "20", "PREPARE_TIMEOUT": "60"})
    for k in ("SLURM_SCRATCH", "CONFIG_USED", "TASKLIST", "RUN", "RESULTS_ROOT", "CHUNK", "NSS_ROOT"):
        env.pop(k, None)
    return env


def run_driver(a):
    """A small field run with the driver only: init, submit, an outage, a damaged shard, a run
    folder that no longer matches its config, a second submit that finishes the run, all
    judged from `nss-run status`."""
    w = a.work
    setup(w, 1, 1)                                         # the fake environment's folders
    env = driver_env(w)
    n_el, k = a.n, a.k
    cat = os.path.join(w, "minerva_rehearsal.csv")         # the field is in the file name
    ids = [100001 + j for j in range(n_el * k + 2)]
    with open(cat, "w") as fh:                             # two rows with use_phot = 0: never fitted
        fh.write("id,use_phot,f_f444w,e_f444w\n" + "".join(
            f"{i},{0 if j in (1, 5) else 1},100.0,10.0\n" for j, i in enumerate(ids)))
    def config(path, **kw):
        c = dict(run="drv", catalog=cat, band_set="bb_mb",
                 priors="minerva_nss/prior_files/priors_production.toml",
                 results_root=f"{w}/results", code_folder=NSS)
        c.update(kw)
        open(path, "w").write("".join(f"{k_} = {v!r}\n".replace("'", '"') for k_, v in c.items()))
        return path
    cfg = config(f"{w}/config.toml")
    run_dir = f"{w}/results/drv"
    ok = True

    def nss(*args, want=0, name=""):
        nonlocal ok
        r = subprocess.run([sys.executable, "-m", "minerva_nss.production_run.nss_run", *args],
                           capture_output=True, text=True, env=env, cwd=NSS)
        out = r.stdout + r.stderr
        good = r.returncode == want
        ok = ok and good
        print(f"  [{'PASS' if good else 'FAIL'}] {name or ' '.join(args[:1])}: exit {r.returncode}"
              + ("" if good else f" (expected {want})\n" + "\n".join("      " + l for l in out.splitlines()[-25:])))
        return out

    def check(name, cond, detail=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))

    print("\ninit:")
    out = nss("init", cfg, "--fits-per-element", str(k), "--allow-dirty", name="init")
    lines = [l for l in open(f"{run_dir}/task_list.txt")] if os.path.exists(f"{run_dir}/task_list.txt") else []
    check("the task list holds the use_phot = 1 galaxies, in catalogue order", len(lines) == n_el * k
          and [l.split()[1] for l in lines] == [str(i) for j, i in enumerate(ids) if j not in (1, 5)],
          f"{len(lines)} lines")
    check("fits per element written once", open(f"{run_dir}/fits_per_element.txt").read().strip() == str(k))
    out = nss("init", cfg, "--fits-per-element", str(k), "--allow-dirty", name="init again, same config")
    check("init again changes nothing", "nothing changed" in out)
    out = nss("init", config(f"{w}/config_b.toml", seed=1), "--allow-dirty", want=1,
              name="init with a changed config.toml")
    check("a changed config needs a new run name", "new run name" in out and "seed" in out)

    print("\nfirst submit, then an outage:")
    out = nss("status", run_dir, want=10, name="status before any submit")
    check("status: every element never submitted", out.count("never submitted") == n_el)
    out = nss("submit", run_dir, "--max-at-once", "2", name="submit")
    out = nss("submit", run_dir, want=1, name="submit while the run's jobs are queued")
    check("refused while jobs are queued", "queued or running" in out)
    fs = FakeSlurm(w, killwait=a.killwait)
    shards = f"{run_dir}/shards"
    fs.run_until(lambda: len(glob.glob(f"{shards}/*.tar")) >= 2 and
                 sum(1 for e in fs.running.values() if time.time() - e.t0 > 5) >= 1, a.max_s)
    fs.outage()
    out = nss("status", run_dir, want=10, name="status after the outage")
    check("status: elements cancelled by the outage", "CANCELLED" in out, out.split("totals:")[1].split("\n")[0]
          if "totals:" in out else "")

    print("\na damaged shard, and a run folder that is not its config's:")
    tars = sorted(glob.glob(f"{shards}/*.tar"))
    done_el = (SH_range(tars[0])[0] - 1) // k
    with open(tars[0], "r+b") as fh:
        fh.truncate(os.path.getsize(tars[0]) // 2)
    out = nss("status", run_dir, want=10, name="status with a cut-short shard")
    check(f"status names the damaged shard of element {done_el}", "DAMAGED SHARD" in out)
    tl = f"{run_dir}/task_list.txt"
    keep = open(tl).read()
    open(tl, "a").write(f"{cat} {ids[1]} production 0\n")
    out = nss("submit", run_dir, want=1, name="submit with the task list changed by hand")
    check("refused: the task list is not the config's", "REFUSED" in out and "task list" in out)
    open(tl, "w").write(keep)
    cu = f"{run_dir}/config_used.json"
    keep_cu = open(cu).read()
    open(cu, "w").write(keep_cu.replace('"n_live": 1000', '"n_live": 500'))
    out = nss("status", run_dir, want=1, name="status with config_used.json edited by hand")
    check("refused: the config was edited", "was edited" in out)
    open(cu, "w").write(keep_cu)

    print("\nsubmit again: only what is missing, to the end:")
    out = nss("submit", run_dir, "--dry-run", name="submit --dry-run")
    m = re.search(r"--array=(\S+)%", out)
    spec = m.group(1) if m else ""
    els = {x for part in spec.split(",") if part for x in
           range(int(part.split("-")[0]), int(part.split("-")[-1]) + 1)}
    finished = {e for e in range(n_el) if e != done_el and
                os.path.exists(f"{shards}/{e * k + 1:07d}-{e * k + k:07d}.tar") and
                fs_done(run_dir, e, k)}
    check("the resubmission takes the damaged element and those not finished, no other",
          done_el in els and not (els & finished) and els, f"elements {spec}; finished before: {sorted(finished)}")
    out = nss("submit", run_dir, name="submit")
    fs.run_until(lambda: False, a.max_s)
    out = nss("status", run_dir, name="status at the end")
    check("every fit finished", "every fit finished" in out, out.split("totals:")[1].split("\n")[0]
          if "totals:" in out else "")
    out = nss("submit", run_dir, name="submit once finished")
    check("nothing left to submit", "nothing to submit" in out)
    out = nss("qa", run_dir, name="qa")
    check("qa report written", os.path.exists(f"{run_dir}/qa_report.txt"))
    left = subprocess.run(["pgrep", "-f", w], capture_output=True, text=True).stdout.split()
    check("no process of the rehearsal left running", not left, " ".join(left))
    print(f"\nREHEARSAL RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def SH_range(tar):
    m = re.match(r"^(\d+)-(\d+)\.tar$", os.path.basename(tar))
    return int(m.group(1)), int(m.group(2))


def fs_done(run_dir, e, k):
    """Whether element e's shard index lists all its k fits, each with its spectra (read
    directly, not through the driver)."""
    p = f"{run_dir}/shards/{e * k + 1:07d}-{e * k + k:07d}.idx.json"
    try:
        fits = json.load(open(p)).get("fits", {})
    except (OSError, ValueError):
        return False
    return len(fits) >= k and all(x.get("spectra") for x in fits.values())


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--work", required=True, help="an empty scratch folder (removed and remade)")
    p.add_argument("--mode", choices=("chaos", "load", "real", "real-chaos", "missing", "driver"), default="chaos",
                   help="real: --tasklist's fits with the real run_fits.py and generate_spectra.py; real-chaos: "
                        "the restart test with them; missing: a missing catalogue with them")
    p.add_argument("--n-missing", type=int, default=6, help="missing: lines naming the missing catalogue's copy")
    p.add_argument("--n-good", type=int, default=2, help="missing: good lines from --tasklist")
    p.add_argument("--tasklist", help="real: the task list (catalogue paths relative to the code folder)")
    p.add_argument("--extra", default="--no-full-npz", help="real: EXTRA, extra run_fits.py options")
    p.add_argument("--config-options", default="",
                   help="real: options of `run_config write` (sampler and product settings: an EXTRA "
                        "option the config fixes must be given here too)")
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
    return {"chaos": run_chaos, "real-chaos": run_real_chaos, "missing": run_missing,
            "driver": run_driver}.get(a.mode, run_load)(a)


if __name__ == "__main__":
    sys.exit(main())
