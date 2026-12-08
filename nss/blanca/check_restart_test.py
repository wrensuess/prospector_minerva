"""Checks the outcome of the restart test (blanca/README.md, "Restart test"): a task-list job run
with CHAOS=1 (blanca/chaos_monkey.sh), i.e. a pass where every fit fails at once (every fit worker
fails before taking a fit), a preemption between two packs, a shard damaged as a crash could, a fit
worker in the middle of a fit, `mpirun lb` and a spectra drain killed, finished fits damaged on local disk, a time-limit requeue, a status scan stalled across
the time-limit signal, a shell that does not act on it (the watchdog), and no node-local folder.
Passes if the job nevertheless ended with every fit cleanly fitted, postprocessed, with spectra
and in its shard, and no failure charged that was not a real one:

 1. every fit of the task list is DONE (pipeline_status.py, from the shard: fitted json, valid
    _post.h5 of the current format matching it, spectra) or BAD_INPUT (at least
    --expect-bad-input of them), nothing given up;
 2. the shard is consistent (every member's crc32, nothing after its committed length), no
    temporary file is left in the run folder, and the fit workers' own logs are in the shard;
 3. every packed json is complete and records no unresolved postprocessing error; every packed
    _post.h5 opens and its draws and spectrum are finite;
 4. each damage in chaos_expect.txt had its expected outcome: the breaker tripped (and recorded
    nothing); fits packed before the preemption were never redone; the killed append was cut off;
    the zeroed member was found and its fit redone; locally damaged fits were refitted (their
    earlier log is packed as .log.prev1) or rerun (rerun_standalone in the json); the fit its
    worker was killed on has exactly one counted failure; the fits still in the queue then (taken
    by other workers) and fits killed by the preemption or by mpirun's death have none;
    the stalled scan ended in a requeue by the trap and the stuck shell in one by the watchdog;
 5. failure counts overall: no fit has a fits failure except the SIGKILLed one; at most one
    spectra failure in all; the BAD_INPUT task has none;
 6. the job's .out (all runs of the element are appended to it): restarts 0-5 happened, every
    CHAOS action is there, one run used the /dev/shm fallback, and the last run ends with
    "===== done" and exit 0; with --runs (the local rehearsal's record of each run's end), no run
    ended as TIMEOUT.

    python blanca/check_restart_test.py --root /projects/$USER/nss_blanca/nss_test --run restart_test \
        --tasklist blanca/restart_test_tasks.txt --out blanca/nss_tasklist_<jobid>_0.out
Ends RESULT: PASS or RESULT: FAIL.
"""
import argparse
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import pipeline_status as PS                                    # noqa: E402

ok_all = True


def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{': ' + str(detail) if detail else ''}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--tasklist", required=True)
    p.add_argument("--results-root", default=None, help="as the job's RESULTS_ROOT (default <root>/results)")
    p.add_argument("--out", required=True, help="the job's .out file (Slurm appends every restart)")
    p.add_argument("--expect-bad-input", type=int, default=1,
                   help="BAD_INPUT tasks the task list has (restart_test_tasks.txt: 1)")
    p.add_argument("--min-restarts", type=int, default=5, help="restarts 0..N must appear in the .out")
    p.add_argument("--runs", default=None, help="local rehearsal: file of '<restart> <end state>' lines")
    a = p.parse_args()
    import io
    import h5py
    import numpy as np
    import shards as SH
    r = PS.Run(a.root, a.run, a.tasklist, results_root=a.results_root, verify=True)
    res = r.res

    # 1. states
    fits = [r.classify(line, spectra=True, max_fails=10 ** 9) for line in r.lines]
    bad = [(f.state, os.path.basename(f.stem)) for f in fits if f.state not in ("DONE", "BAD_INPUT")]
    badin = [f for f in fits if f.state == "BAD_INPUT"]
    check("1 every fit DONE (fitted, postprocessed, spectra, packed) or BAD_INPUT", not bad,
          f"{len(r.lines) - len(bad)}/{len(r.lines)}" + (f"; not done: {bad}" if bad else ""))
    check(f"1b {a.expect_bad_input} BAD_INPUT task(s) (an id not in its catalogue)",
          len(badin) == a.expect_bad_input, [f"{os.path.basename(f.stem)}: {f.reason}" for f in badin])
    fails = {os.path.basename(f.stem): r.fails(f.stem) for f in fits}
    gave_up = [b for b, s in fails.items() if max(s.get(k, 0) for k in ("fits", "spectra")) >= 3]
    check("1c nothing reached the give-up count", not gave_up, str(gave_up) if gave_up else "")
    check("1d every fit came from a shard", all(f.where.startswith("shard") for f in fits),
          sorted({f.where for f in fits}))

    # 2. the shard and temporary files
    check("2a every packed member reads back with its crc32", not r.shard_problems, r.shard_problems[:3])
    sdir = SH.shard_dir(res)
    tails = []
    for name in SH.list_shards(sdir):
        tarp, idxp = SH.paths(sdir, name)
        idx = SH.read_index(idxp)
        if os.path.getsize(tarp) != idx["length"] + len(SH.END_MARKER):
            tails.append(f"{name}: {os.path.getsize(tarp)} B, committed {idx['length']} + end marker")
    check("2b nothing after any shard's committed length but tar's end marker", not tails, tails[:3])
    tmps = [f for pat in ("*.tmp.*", "*.spectra_tmp.*", "*.cut")
            for f in glob.glob(os.path.join(res, "**", pat), recursive=True)]
    check("2c no temporary files left in the run folder", not tmps, ", ".join(os.path.basename(t) for t in tmps[:5]))
    wlogs = [m for name in SH.list_shards(sdir) for m in SH.read_index(SH.paths(sdir, name)[1])["extra"]
             if m.startswith("worker_logs/")]
    check("2d the fit workers' own logs are packed in the shard (worker_logs/)", wlogs, f"{len(wlogs)} log(s)")

    def member(f, suffix):
        e, name = r.packed[os.path.basename(f.stem)]
        if suffix not in e["m"]:
            return None
        return SH.read_member(SH.paths(sdir, name)[0], e["m"][suffix])

    # 3. json and h5 contents
    probs = []
    for f in fits:
        if f.state == "BAD_INPUT":
            continue
        b = os.path.basename(f.stem)
        try:
            s = json.loads(member(f, ".json"))
            pp = s.get("postprocess", {})
            if "error" in pp and not pp.get("rerun_standalone"):
                probs.append(f"{b}: postprocess error {pp['error']}")
        except Exception as e:
            probs.append(f"{b}.json: {e!r}")
            continue
        try:
            with h5py.File(io.BytesIO(member(f, "_post.h5")), "r") as h:
                lm = h["draws/logmass"][()]
                sb = h["spectra/bestfit"][()]
                if not (np.isfinite(lm).all() and np.isfinite(sb).all()):
                    probs.append(f"{b}_post.h5: non-finite draws or spectrum")
        except Exception as e:
            probs.append(f"{b}_post.h5: {e!r}")
    check("3 every packed json complete and every packed _post.h5 readable and finite", not probs,
          "; ".join(probs[:5]))

    # 4. each damage had its expected outcome
    out = open(a.out).read() if os.path.exists(a.out) else ""
    runs = re.split(r"(?m)^(?====== .* restart \d+$)", out)
    by_restart = {}
    for seg in runs:
        m = re.match(r"===== .* restart (\d+)$", seg, re.M)
        if m:
            by_restart.setdefault(int(m.group(1)), "")
            by_restart[int(m.group(1))] += seg
    exp_file = os.path.join(res, "chaos_expect.txt")
    expect = [l.split() for l in open(exp_file) if l.strip()] if os.path.exists(exp_file) else []
    whats = {e[1] for e in expect}
    need = {"all_fits_fail", "packed_before_requeue", "killed_append", "damaged_member",
            "truncated_json", "deleted_post", "deleted_post_and_npz", "stale_tmp_files",
            "truncated_openable_post", "killed_fit", "mpirun_killed", "killed_drain", "usr1",
            "stalled_scan_usr1", "stuck_shell"}
    check("4 chaos_expect.txt lists every kind of damage", need <= whats, f"missing {sorted(need - whats)}")
    # failures each fit is expected to have: one per deliberate SIGKILL (killed_fit), none for
    # anything else. A fit can be preempted at one restart and SIGKILLed at another; its single
    # failure then belongs to the SIGKILL, so a "zero failures" check allows for it.
    killed = {}
    for e in expect:
        if e[1] == "killed_fit":
            killed[e[0]] = killed.get(e[0], 0) + 1
    by_base = {os.path.basename(f.stem): f for f in fits}
    damaged_later = {e[0] for e in expect if e[1] == "damaged_member"}
    for e in expect:
        base, what, outcome = e[0], e[1], e[2]
        detail = e[4] if len(e) > 4 else ""
        if outcome == "breaker":
            check("4 every fit failing at once -> CIRCUIT BREAKER and a requeue",
                  "CIRCUIT BREAKER" in out and "circuit breaker; self-requeue" in out)
            continue
        if outcome == "lb_exit_reported":
            check("4 mpirun's death reported", "!! mpirun lb exited" in out)
            continue
        if outcome == "cut_off":
            check("4 the killed append was found and cut off", "a killed append" in out)
            continue
        if what == "preempted_unpacked" or what == "killed_drain":
            continue                                   # informational / checked in 5b
        if outcome == "requeued":
            check("4 USR1 -> a pack and a self-requeue", "(time limit; self-requeue" in out)
            continue
        if outcome == "requeued_by_trap":
            seg = by_restart.get(3, "")
            check("4 a status scan stalled across USR1 -> the trap packs and requeues (not TIMEOUT)",
                  "status scan hangs" in seg and "time limit near" in seg and "(time limit; self-requeue" in seg,
                  "restart 3 segment")
            continue
        if outcome == "requeued_by_watchdog":
            seg = by_restart.get(4, "")
            check("4 a shell that does not act on USR1 -> the watchdog requeues",
                  "is not acted on" in seg and "WATCHDOG" in seg and "requeued" in seg, "restart 4 segment")
            continue
        f = by_base.get(base)
        if f is None:
            check(f"4 {base} {what}", False, "not in the task list")
            continue
        if f.state != "DONE" and not (outcome == "zero_fails" and f.state == "BAD_INPUT"):
            check(f"4 {base} {what}", False, f"not DONE ({f.state})")
            continue
        e_, _ = r.packed[base]
        if outcome == "kept":
            if base in damaged_later:
                continue
            check(f"4 {base} packed before the preemption -> never redone",
                  str(e_["m"][".json"][2]) == detail, "same packed json (crc32)")
        elif outcome == "redone" and what == "damaged_member":
            check(f"4 {base} zeroed inside the shard -> found (crc32) and redone",
                  f"{base}: " in out and "crc32 differs" in out, "repair note in the .out")
        elif outcome in ("refit", "redone_post"):
            js = json.loads(member(f, ".json"))
            check(f"4 {base} {what} -> redone", ".log.prev1" in e_["m"]
                  or (js.get("postprocess") or {}).get("rerun_standalone") is True,
                  "its earlier log packed as .log.prev1 (or a postprocessing rerun)")
        elif outcome == "rerun_postprocess":
            pp = json.loads(member(f, ".json")).get("postprocess", {})
            check(f"4 {base} {what} -> postprocessing rerun", pp.get("rerun_standalone") is True
                  and "_postprocess.log" in e_["m"], "json records rerun_standalone")
        elif outcome == "removed":
            check(f"4 {base} {what} -> fit DONE, nothing left in the run folder", True)
        elif outcome == "zero_fails":
            n = fails[base].get("fits", 0) - killed.get(base, 0)
            note = f" (its {killed[base]} SIGKILL failure set aside)" if base in killed else ""
            how = "left to the other workers, not charged" if what == "queued_at_worker_kill" else "killed, not failed"
            check(f"4 {base} {what} -> {how} (zero failures{note})", n == 0, f"fails {fails[base]}")
        if what == "killed_fit":
            n = fails[base].get("fits", 0)
            check(f"4 {base} the fit its worker was SIGKILLed on counted as exactly one failure",
                  n == killed[base], f"fails {fails[base]}")

    # 5. failure counts overall
    extra = {b: s.get("fits", 0) for b, s in fails.items() if s.get("fits", 0) != killed.get(b, 0)}
    check("5a no fits failure except the SIGKILLed fit's (breaker, preemption, mpirun death charge none)",
          not extra, str(extra) if extra else "")
    nspec = sum(s.get("spectra", 0) for s in fails.values())
    check("5b at most one spectra failure in all (the galaxy the killed drain was working on)",
          nspec <= 1, f"{nspec}")
    for f in badin:
        b = os.path.basename(f.stem)
        check(f"5c BAD_INPUT {b}: no failure", fails[b].get("fits", 0) == 0, f"fails {fails[b]}")

    # 6. the job log
    restarts = sorted(by_restart)
    check(f"6a restarts 0-{a.min_restarts} happened", set(range(a.min_restarts + 1)) <= set(restarts),
          f"restarts seen {restarts}")
    chaos = re.findall(r"^CHAOS .*$", out, re.M)
    for key in ("every fit of this pass will fail", "simulated preemption between two packs",
                "truncated_json", "deleted_post", "SIGKILL fit", "SIGKILL mpirun", "SIGKILL spectra drain",
                "USR1 to the job", "status scan hangs", "not acted on", "node-local folder is made unusable"):
        check(f"6b CHAOS action '{key}' happened", any(key in c for c in chaos))
    check("6c one run used /dev/shm (the fallback) and said so", "!! using " in out and "instead" in out)
    last = out.split("===== ")[-2:] if out else ["", ""]
    check("6d the last run ends with '===== done' and exit 0", last[0].startswith("done")
          and last[1].strip().endswith("exit 0"), " | ".join(x.strip()[:60] for x in last))
    if a.runs:
        ends = [l.split() for l in open(a.runs) if l.strip()]
        check("6e no run ended as TIMEOUT", not any(x[1] == "TIMEOUT" for x in ends),
              " ".join(f"r{x[0]}:{x[1]}" for x in ends))
    print("\nCHAOS log:\n" + "\n".join("  " + c for c in chaos))
    print(f"\nRESULT: {'PASS' if ok_all else 'FAIL'}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
