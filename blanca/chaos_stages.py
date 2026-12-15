"""The restart test's stages that act on fit workers, the shard and the node-local files
(blanca/chaos_monkey.sh calls this; only with CHAOS=1; blanca/README.md, "Restart test").

    python blanca/chaos_stages.py STAGE [PASS]
with the job script's BATCH_PID, SCONTROL, JOBREF, RES, L, WORK, RESTART, SHARD in the environment.

Every stage waits for events (a claim, a fit ended, a drain starting a galaxy), never for a time, so
it acts the same whether fits take 3 s or 20 min and whether they end together or spread out. It
sees the fit workers only through the worker interface: the pass's queue folder (<pass>/fitq),
each worker's list of claimed fits (<pass>/<worker>.claimed, its last line the fit it is on until
<pass>/<stem>.rc or .skip appears) and the worker processes (python ... -m
minerva_nss.fit.run_fits --worker --pass-dir <pass> ... --worker-id <worker>). Its tool is
freezing: a worker is stopped (SIGSTOP) the moment it has claimed a fit, so that fit is certainly
in flight (claimed, no exit code) until the worker is let go (SIGCONT) or killed; a frozen worker
takes no further fit.

Stages (the restart number is Slurm's SLURM_RESTART_COUNT):
  r1     restart 1 pass 1: a preemption between two packs. The job script packs only when asked
         (CHAOS=1, restart 1). Two fits are frozen while in flight, chosen as they are claimed so
         that the fits not frozen bring the finished count to CHAOS_N_PACKED + 2 (5); once 5 have
         finished, one pack of every finished fit but the 2 seen finishing last (their exit codes
         moved aside for it, so it takes them for still running), then `scontrol requeue`.
  r2p1   restart 2 pass 1: every claim is held (the worker frozen) and let go so that exactly 5 fits
         finish first (the local damage after the pass needs them); then a worker that has finished
         at least one fit of this pass and is held on its next claim is SIGKILLed (that fit: one
         counted failure; its finished fits: no failure, kept), while fits are still waiting in the
         queue; the other workers are let go and must take every one of those; the first fit
         claimed after the kill is frozen in flight, and once the queue is empty `mpirun lb` is
         SIGKILLed (the fits in flight: killed, not failed).
  r2p2   restart 2 pass 2: a hung worker (frozen on its first claim, never let go: the pass cannot
         end); a spectra drain SIGKILLed the moment it starts a galaxy (at most that galaxy charged
         one spectra failure); once every other fit task of the pass has ended, the time-limit
         signal (USR1) to the job (-> pack, requeue; the hung worker's fit is killed, not failed).
  shard  restart 2 before prepare: junk after the shard's committed length, zeros over the second
         half of one packed fit's _post.h5.
  local  restart 2 after pass 1 (packer held off): damage 5 finished, unpacked fits on local disk.
The fit ids in CHAOS_BAD_IDS (default 9999999, the task list's BAD_INPUT id) are never frozen to be
killed. Each stage prints "CHAOS [...]" lines (the job's .out) and appends the expected outcome of
every fit it touched to RES/chaos_expect.txt ("stem what outcome epoch [detail]") for
blanca/check_restart_test.py; a stage that cannot act prints "!! CHAOS ... gave up: why", records
gave_up, lets the element go on (every frozen worker let go) and the checker then fails.
"""
import fcntl
import glob
import json
import os
import re
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the code folder
from minerva_nss.utils import fit_stem                                          # noqa: E402

E = os.environ
L, WORK, RES = E.get("L", ""), E.get("WORK", ""), E.get("RES", "")
RESTART = int(E.get("RESTART", "0"))
SHARD = E.get("SHARD", "")
EXP = os.path.join(RES, "chaos_expect.txt")
TAR = os.path.join(RES, "shards", SHARD + ".tar")
IDX = os.path.join(RES, "shards", SHARD + ".idx.json")
N_PACKED = int(E.get("CHAOS_N_PACKED", "3"))
N_DAMAGE = 5                                   # finished fits the local damage needs
BAD_IDS = set(E.get("CHAOS_BAD_IDS", "9999999").split(","))
POLL = 0.1
STAGE, PASS = "", 0


class GaveUp(Exception):
    pass


def say(msg):
    print(f"CHAOS [restart {RESTART} pass {PASS} {STAGE}] {msg}", flush=True)


def expect(stem, what, outcome, detail=""):
    with open(EXP, "a") as fh:
        fh.write(f"{stem} {what} {outcome} {int(time.time())} {detail}".rstrip() + "\n")


def record(stem, what, outcome, detail=""):
    expect(stem, what, outcome, detail)
    say(f"{stem}: {what} -> expect {outcome}" + (f" ({detail})" if detail else ""))


def gave_up(why):
    print(f"!! CHAOS [restart {RESTART} pass {PASS} {STAGE}] gave up: {why} (the restart test did not "
          f"run as designed)", flush=True)
    expect("-", "gave_up", f"restart_{RESTART}")


# ---- what the files say ------------------------------------------------------------------------
def gid(stem):
    return stem.split("_", 1)[0]


def index_fits(path):
    try:
        return json.load(open(path))["fits"]
    except Exception:
        return {}


class Pass:
    """One pass folder of this run: its work lists, queue, claims and exit codes."""

    def __init__(self, n):
        self.pd = os.path.join(WORK, f"r{RESTART}_p{n}")
        self.fq = os.path.join(self.pd, "fitq")

    def p(self, name):
        return os.path.join(self.pd, name)

    def ended(self, s):
        return os.path.exists(self.p(s + ".rc")) or os.path.exists(self.p(s + ".skip"))

    def rc(self, s):
        try:
            return int(open(self.p(s + ".rc")).read().strip())
        except (OSError, ValueError):
            return None

    def queued(self):
        """Fits still in the queue (not claimed by any worker)."""
        try:
            return sorted(n for n in os.listdir(self.fq) if not n.startswith("."))
        except OSError:
            return []

    def claims(self):
        """{worker: [stems it claimed, in order]}."""
        out = {}
        for c in glob.glob(self.p("*.claimed")):
            try:
                out[os.path.basename(c)[:-len(".claimed")]] = [x for x in open(c).read().split("\n") if x]
            except OSError:
                pass
        return out

    def in_flight(self, claims=None):
        """{stem: worker} of the fit each worker is on now (claimed, no exit code, no skip)."""
        out = {}
        for w, ss in (claims if claims is not None else self.claims()).items():
            if ss and not self.ended(ss[-1]):
                out[ss[-1]] = w
        return out

    def result(self, s):
        """The fit's json on local disk (L/res/<prior>/<stem>.json), or None."""
        for j in glob.glob(os.path.join(L, "res", "*", s + ".json")):
            return j
        return None

    def finished(self, s):
        """Ended with exit code 0, a json with status ok and its _post.h5."""
        if self.rc(s) != 0:
            return False
        j = self.result(s)
        try:
            return bool(j) and os.path.exists(j[:-5] + "_post.h5") and json.load(open(j)).get("status") == "ok"
        except Exception:
            return False

    def finished_unpacked(self):
        """Finished fits of this pass not in this run's local index; oldest exit code first."""
        pk = index_fits(os.path.join(L, "index.json"))
        out = []
        for f in glob.glob(self.p("*_seed*.rc")):
            s = os.path.basename(f)[:-3]
            if s not in pk and self.finished(s):
                out.append((os.path.getmtime(f), s))
        return [s for _, s in sorted(out)]

    def stems(self, *lists):
        out = []
        for li in lists:
            try:
                for line in open(self.p(li)):
                    f = line.split()
                    if len(f) in (4, 5):               # CATALOG ID PRIOR SEED [BANDSET]
                        out.append(fit_stem(f[1], f[2], f[3], f[4] if len(f) == 5 else None))
            except OSError:
                pass
        return out

    def unended_fit_tasks(self):
        """Fits and postprocessing reruns of the pass not ended yet (fits still in the queue are not
        waited for once every worker line has ended)."""
        lines = ["w.fit", "w.post"]
        try:
            ws = [w for w in open(self.p("workers")).read().split() if w]
            if ws and all(os.path.exists(self.p(w + ".rc")) for w in ws):
                lines = ["w.post"]
        except OSError:
            pass
        return [s for s in self.stems(*lines) if not self.ended(s)]


def procs():
    r = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True)
    for line in r.stdout.splitlines():
        pid, _, cmd = line.strip().partition(" ")
        if pid.isdigit():
            yield int(pid), cmd.split()


def is_python(tok):
    return bool(tok) and re.match(r"python[0-9.]*$", os.path.basename(tok[0])) is not None


def arg(tok, name):
    return tok[tok.index(name) + 1] if name in tok and tok.index(name) + 1 < len(tok) else None


def worker_pids(ps):
    """{worker name: pid of its python} for the fit workers of pass ps."""
    out = {}
    for pid, tok in procs():
        if (is_python(tok) and "minerva_nss.fit.run_fits" in tok and "--worker" in tok
                and arg(tok, "--pass-dir") == ps.pd):
            out[arg(tok, "--worker-id")] = pid
    return out


def drains():
    """[(pid, progress file)] of the spectra drains of this run."""
    out = []
    for pid, tok in procs():
        if (is_python(tok) and "minerva_nss.products.generate_spectra" in tok
                and (arg(tok, "--queue") or "").startswith(WORK + "/")):
            out.append((pid, arg(tok, "--progress")))
    return out


def lb_pids():
    return [pid for pid, tok in procs() if f"mpirun lb {WORK}/" in " ".join(tok)]


def signal_pid(pid, sig):
    try:
        os.kill(pid, sig)
        return True
    except ProcessLookupError:
        return False


def earlier(what):
    """Stems with an expectation `what` recorded in an earlier stage."""
    try:
        return {l.split()[0] for l in open(EXP) if len(l.split()) > 1 and l.split()[1] == what}
    except OSError:
        return set()


FREEZERS = []


DAMAGE = ("damaged_member", "truncated_json", "deleted_post", "deleted_post_and_npz", "stale_tmp_files",
          "truncated_openable_post")


def touched(whats):
    """Fits an earlier stage recorded one of these expectations for."""
    try:
        return {l.split()[0] for l in open(EXP) if len(l.split()) > 1 and l.split()[1] in whats}
    except OSError:
        return set()


class Freezer:
    """Freezes fit workers on their claims. held: {stem: (worker, pid)} frozen now."""

    def __init__(self, ps):
        self.ps, self.seen, self.held = ps, set(), {}
        FREEZERS.append(self)

    def new_claims(self):
        """Fits claimed since the last call and still in flight: [(stem, worker)], oldest first."""
        cl = self.ps.claims()
        new = [(s, w) for s, w in self.ps.in_flight(cl).items() if s not in self.seen]
        self.seen.update(s for s, _ in new)
        return new

    def freeze(self, s, w):
        """SIGSTOP the worker on fit s; True if s is then certainly in flight (no exit code, no json)."""
        for _ in range(50):                          # its process can appear a moment after its claim
            pid = worker_pids(self.ps).get(w)
            if pid or self.ps.ended(s):
                break
            time.sleep(POLL)
        if not pid or not signal_pid(pid, signal.SIGSTOP):
            return False
        if self.ps.ended(s) or self.ps.result(s):
            signal_pid(pid, signal.SIGCONT)
            return False
        self.held[s] = (w, pid)
        return True

    def let_go(self, s):
        w, pid = self.held.pop(s)
        signal_pid(pid, signal.SIGCONT)

    def thaw(self):
        for s in list(self.held):
            self.let_go(s)


def ask_pack():
    """Ask the job script for one pack now (restart 1); its exit status, or None."""
    for f in (".chaos_pack_rc",):
        try:
            os.remove(os.path.join(L, f))
        except FileNotFoundError:
            pass
    open(os.path.join(L, ".chaos_pack_now"), "w").close()
    for _ in range(10000):
        try:
            return int(open(os.path.join(L, ".chaos_pack_rc")).read().strip())
        except (OSError, ValueError):
            time.sleep(POLL)
    return None


def packed_with_post():
    return {s: e for s, e in index_fits(IDX).items() if "_post.h5" in e["m"]}


# ---- the stages --------------------------------------------------------------------------------
def r1():
    ps = Pass(PASS)
    fz = Freezer(ps)
    target = N_PACKED + 2
    say(f"2 fits are frozen in flight as they are claimed, so that the others bring the finished count to "
        f"{target}; then one pack of every finished fit but the 2 seen finishing last, and a requeue")
    try:
        while True:
            fin = ps.finished_unpacked()
            for s, w in fz.new_claims():
                others = [x for x in ps.in_flight() if x != s and x not in fz.held]
                if len(fz.held) < 2 and gid(s) not in BAD_IDS and len(fin) + len(others) >= target:
                    if fz.freeze(s, w):
                        say(f"froze worker {w} in flight on {s} (the preemption will kill it)")
            if len(fz.held) == 2 and len(fin) >= target:
                break
            if not ps.queued():                      # no claim to come: freeze fits in flight instead
                for s, w in ps.in_flight().items():
                    if len(fz.held) < 2 and s not in fz.held and gid(s) not in BAD_IDS and fz.freeze(s, w):
                        say(f"froze worker {w} in flight on {s} (the preemption will kill it; the queue is empty)")
                running = [x for x in ps.in_flight() if x not in fz.held]
                if len(fin) + len(running) < target or (len(fz.held) < 2 and not running):
                    raise GaveUp(f"no simulated preemption between two packs: {len(fin)} fit(s) finished, "
                                 f"{len(running)} running, {len(fz.held)} frozen and none left in the queue "
                                 f"(need {target} finished and 2 frozen)")
            time.sleep(POLL)
        hold = fin[-2:]
        for s in hold:
            os.rename(ps.p(s + ".rc"), ps.p(s + ".rc.chaos_held"))
        say(f"{len(fin)} fits finished, 2 frozen in flight ({' '.join(fz.held)}): asking the job for a pack now, "
            f"with the 2 seen finishing last ({' '.join(hold)}) held back from it (taken for still running)")
        prc = ask_pack()
        for s in hold:
            os.rename(ps.p(s + ".rc.chaos_held"), ps.p(s + ".rc"))
        pk = packed_with_post()
        if prc != 0 or len(pk) < N_PACKED:
            raise GaveUp(f"no simulated preemption between two packs: the pack asked for ended with "
                         f"{prc if prc is not None else 'no answer'} and left {len(pk)} fit(s) in the shard "
                         f"(need {N_PACKED})")
        fl = ps.in_flight()
        unpacked = [s for s in ps.finished_unpacked()]
        say(f"{len(pk)} fits packed, {len(unpacked)} finished but not packed, {len(fl)} in flight: simulated "
            f"preemption between two packs (scontrol requeue {E['JOBREF']})")
        for s, e in pk.items():
            expect(s, "packed_before_requeue", "kept", str(e["m"][".json"][2]))
        for s in fl:
            expect(s, "preempted", "zero_fails", fl[s])
        for s in hold:
            expect(s, "finished_unpacked", "zero_fails")
        expect("-", "preempted_unpacked", str(len(unpacked)))
        if subprocess.run([E["SCONTROL"], "requeue", E["JOBREF"]]).returncode != 0:
            raise GaveUp(f"scontrol requeue {E['JOBREF']} failed")
        time.sleep(300)                              # Slurm stops the job now
        raise GaveUp("the requeue was accepted but the job was not stopped within 5 min")
    except GaveUp as g:
        gave_up(str(g))
        fz.thaw()
        open(os.path.join(ps.pd, "chaos_release"), "w").close()


def r2p1():
    ps = Pass(PASS)
    fz = Freezer(ps)
    killed_before = earlier("preempted")
    say(f"every claim is held (its worker frozen) and let go so that {N_DAMAGE} fits finish first; then a "
        f"worker that has finished a fit of this pass is SIGKILLed on its next claim while fits wait in the "
        f"queue; the others take those; the first fit claimed after that is frozen and mpirun lb SIGKILLed")
    try:
        # phase A: exactly N_DAMAGE fits finish; then pick the worker to kill
        let = set()                                  # let go, not ended yet
        victim = None
        while victim is None:
            for s, w in fz.new_claims():
                fz.freeze(s, w)
            let = {s for s in let if not ps.ended(s)}
            fin = ps.finished_unpacked()
            while fz.held and len(fin) + len(let) < N_DAMAGE:
                s = next(iter(fz.held))             # oldest claim first
                fz.let_go(s)
                let.add(s)
            if len(fin) >= N_DAMAGE:
                cl = ps.claims()
                cands = []
                for s, (w, pid) in fz.held.items():
                    done = [x for x in cl.get(w, [])[:-1] if ps.finished(x)]
                    if done and gid(s) not in BAD_IDS:
                        cands.append((s in killed_before, s, w, pid, done))
                if cands:
                    victim = sorted(cands)[0][1:]
                    break
                if not fz.held and not let and not ps.in_flight():
                    raise GaveUp(f"no worker to kill: {len(fin)} fits finished, none held on a later claim "
                                 f"with a finished fit before it, nothing running")
                if not let and fz.held:              # let one more go: its worker's next claim may do
                    s = next(iter(fz.held))
                    fz.let_go(s)
                    let.add(s)
            elif not fz.held and not let and not ps.queued() and not ps.in_flight():
                raise GaveUp(f"only {len(fin)} fit(s) finished in pass {PASS} and none left to run "
                             f"(need {N_DAMAGE} for the local damage)")
            time.sleep(POLL)
        x, wa, pa, done = victim
        queued = ps.queued()
        if not queued:
            raise GaveUp("no fit left in the queue when the worker was to be killed (too few fits for the lb "
                         "slots: the restart test needs fewer lb slots than fits, see blanca/README.md)")
        say(f"SIGKILL fit worker {wa} (pid {pa}, frozen on its claim of {x}, after finishing {' '.join(done)}) with "
            f"{len(queued)} fit(s) still in the queue -> expect one counted failure for {x} and a refit; its "
            f"finished fits kept, not charged; the queued fits taken by other workers, not charged")
        fz.held.pop(x)
        signal_pid(pa, signal.SIGKILL)
        expect(x, "killed_fit", "refit", wa)
        for s in done:
            expect(s, "finished_by_killed_worker", "kept", wa)
        for _ in range(1200):                        # its line writes the fit's exit code (2 s later)
            if ps.ended(x):
                break
            time.sleep(POLL)
        if not ps.ended(x):
            raise GaveUp(f"the killed worker's line wrote no exit code for {x} within 2 min")
        say(f"{x}: exit code {ps.rc(x)} written by worker {wa}'s line")
        # phase C: the others take the queue; the first fit claimed now is frozen in flight
        fz.thaw()
        b = None
        while True:
            for s, w in fz.new_claims():
                if b is None and gid(s) not in BAD_IDS and fz.freeze(s, w):
                    b = s
                    say(f"froze worker {w} in flight on {s} (to be in flight when mpirun lb dies)")
            cl = ps.claims()
            by = {s: w for w, ss in cl.items() for s in ss}
            if all(q in by for q in queued) and not ps.queued():
                if b is None:                        # no claim to freeze any more: a fit in flight will do
                    for s, w in ps.in_flight(cl).items():
                        if gid(s) not in BAD_IDS and fz.freeze(s, w):
                            b = s
                            say(f"froze worker {w} in flight on {s} (to be in flight when mpirun lb dies)")
                            break
                if b is None:
                    for q in queued:
                        expect(q, "queued_at_worker_kill", "zero_fails", by.get(q, "-"))
                    raise GaveUp("no fit in flight to have mpirun lb killed with (every fit ended)")
                break
            time.sleep(POLL)
        for q in queued:
            record(q, "queued_at_worker_kill", "zero_fails", by[q])
        fl = ps.in_flight()
        lb = lb_pids()
        if not lb:
            raise GaveUp("mpirun lb no longer running; cannot kill it")
        say(f"SIGKILL mpirun lb (pid {' '.join(map(str, lb))}) with {len(fl)} fit(s) in flight -> expect them "
            f"killed, not failed")
        for s in fl:
            expect(s, "mpirun_killed", "zero_fails", fl[s])
        expect("-", "mpirun_killed", "lb_exit_reported")
        for p in lb:
            signal_pid(p, signal.SIGKILL)
    except GaveUp as g:
        gave_up(str(g))
        fz.thaw()


def r2p2():
    ps = Pass(PASS)
    fz = Freezer(ps)
    avoid = touched(DAMAGE + ("killed_fit",))         # its outcome would hide the earlier stage's evidence
    say("a hung worker: frozen on its first claim and never let go; a spectra drain SIGKILLed the moment it "
        "starts a galaxy; once every other fit task of the pass has ended, USR1 to the job")
    hung, killed, seen, t_fits = None, False, {}, None
    try:
        while True:
            if hung is None:
                new = fz.new_claims()
                for s, w in new:
                    if gid(s) not in BAD_IDS and s not in avoid and fz.freeze(s, w):
                        hung = s
                        say(f"worker {w} hangs (frozen, never let go) on {s} -> expect it killed with the job at "
                            f"the requeue, not failed, and refitted later")
                        expect(s, "frozen_worker", "zero_fails", w)
                        break
                if hung is None and not ps.queued():
                    raise GaveUp("no fit left in this pass to leave hanging that was not damaged or SIGKILLed before")
            if not killed:
                for pid, prog in drains():
                    if not prog:
                        continue
                    try:
                        n = len(open(prog).read().splitlines())
                    except OSError:
                        n = 0
                    if n > seen.get(prog, 0):        # it has just started a galaxy
                        signal_pid(pid, signal.SIGKILL)
                        last = open(prog).read().splitlines()[-1] if n else "?"
                        say(f"SIGKILL spectra drain pid {pid} as it starts a galaxy ({os.path.basename(last)}) -> "
                            f"expect at most that galaxy charged one spectra failure")
                        expect("-", "killed_drain", "at_most_one_spectra_failure")
                        killed = True
                        break
                    seen[prog] = n
            if hung is not None and set(ps.unended_fit_tasks()) <= {hung} and not ps.queued():
                t_fits = t_fits or time.time()
                if killed:
                    break
                if time.time() - t_fits > 600 and not drains():
                    gave_up("no spectra drain started a galaxy in this pass; USR1 anyway")
                    break
            time.sleep(POLL)
        say("every fit task of the pass but the hung worker's has ended: USR1 to the job (as Slurm before the time "
            "limit) -> expect a pack and a self-requeue")
        expect("-", "usr1", "requeued")
        os.kill(int(E["BATCH_PID"]), signal.SIGUSR1)
    except GaveUp as g:
        gave_up(str(g))
        fz.thaw()
        expect("-", "usr1", "requeued")
        os.kill(int(E["BATCH_PID"]), signal.SIGUSR1)


def shard():
    import zlib  # noqa: F401  (crc32 is checked by the job script)
    if not (os.path.exists(IDX) and os.path.exists(TAR)):
        gave_up("no shard yet to damage")
        return
    idx = json.load(open(IDX))
    fits = [(s, e) for s, e in sorted(idx["fits"].items()) if "_post.h5" in e["m"]]
    if fits:
        s, e = fits[0]
        off, size, _ = e["m"]["_post.h5"]
        with open(TAR, "r+b") as fh:
            fh.seek(off + size // 2)
            fh.write(b"\0" * (size - size // 2))
        record(s, "damaged_member", "redone")
    with open(TAR, "r+b") as fh:
        fh.seek(idx["length"])
        fh.write(os.urandom(3000))
    record("-", "killed_append", "cut_off")


def local():
    ps = Pass(PASS)
    lk = open(os.path.join(L, "pack.lock"), "w")
    fcntl.flock(lk, fcntl.LOCK_EX)                   # the packer held off
    pk = set(index_fits(os.path.join(L, "index.json")))
    st = []
    for j in sorted(glob.glob(os.path.join(L, "res", "*", "*_seed*.json"))):
        s = j[:-5]
        try:
            if os.path.exists(s + "_post.h5") and json.load(open(j)).get("status") == "ok" \
                    and os.path.basename(s) not in pk:
                st.append(s)
        except Exception:
            pass
    b = os.path.basename
    keep = touched(("finished_by_killed_worker",))   # damaged last, so that their "kept" check runs
    st = [x for x in st if b(x) not in keep] + [x for x in st if b(x) in keep]
    if len(st) >= 1:
        open(st[0] + ".json", "w").write(open(st[0] + ".json").read()[:200])
        record(b(st[0]), "truncated_json", "refit")
    if len(st) >= 2:
        os.remove(st[1] + "_post.h5")
        record(b(st[1]), "deleted_post", "rerun_postprocess" if os.path.exists(st[1] + ".npz") else "refit")
    if len(st) >= 3:
        os.remove(st[2] + "_post.h5")
        if os.path.exists(st[2] + ".npz"):
            os.remove(st[2] + ".npz")
        record(b(st[2]), "deleted_post_and_npz", "refit")
    if len(st) >= 4:
        for t in ("_post.h5.tmp.99999", "_post.h5.spectra_tmp.99999", ".json.tmp.99999"):
            open(st[3] + t, "w").write("junk")
        record(b(st[3]), "stale_tmp_files", "removed")
    if len(st) >= 5:
        p = st[4] + "_post.h5"
        d = open(p, "rb").read()
        k = int(len(d) * 0.7)
        open(p, "wb").write(d[:k] + b"\0" * (len(d) - k))
        record(b(st[4]), "truncated_openable_post", "redone_post")
    if len(st) < N_DAMAGE:
        gave_up(f"only {len(st)} finished, unpacked fit(s) on local disk to damage (need {N_DAMAGE})")


STAGES = {"r1": r1, "r2p1": r2p1, "r2p2": r2p2, "shard": shard, "local": local}

if __name__ == "__main__":
    STAGE = sys.argv[1]
    PASS = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    try:
        STAGES[STAGE]()
    except Exception as e:                           # a bug here must not pass unnoticed
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        gave_up(f"the stage crashed: {e!r}")
        for fz in FREEZERS:
            fz.thaw()
        if PASS:
            open(os.path.join(Pass(PASS).pd, "chaos_release"), "w").close()
        if STAGE == "r2p2":                          # the pass would otherwise wait for the time limit
            os.kill(int(E["BATCH_PID"]), signal.SIGUSR1)
