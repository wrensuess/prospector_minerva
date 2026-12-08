#!/bin/bash
# Fault injection for the restart test ONLY (blanca/README.md, "Restart test"): called by
# tasklist_layout.sbatch when CHAOS=1, with BATCH_PID, SCONTROL, JOBREF, RES, L (the node-local
# folder), WORK, RUN, RESTART, SHARD set.
#   chaos_monkey.sh before_prepare 0 | before_pass PASS | during_pass PASS | after_pass PASS
# What it does, by restart (Slurm's SLURM_RESTART_COUNT):
#   restart 0, pass 1   make every fit worker of the pass fail before it takes a fit (the job script
#                       swaps the worker for a command that exits 1: a broken setup) -> expect the
#                       circuit breaker: no failure recorded, a diagnosis, one self-requeue
#   restart 1, pass 1   once CHAOS_N_PACKED (default 3) fits are in the shard and 2 more have
#                       finished on local disk but are not packed yet: `scontrol requeue` (a
#                       preemption between two packs) -> the packed fits must never be redone, the
#                       fits it kills must have zero failures, the unpacked ones are redone
#   restart 2, before   damage the shard as a crash could: junk after its committed length (an
#              prepare  append killed half way -> cut off) and zeros over the second half of one
#                       packed fit's _post.h5 (the tar still opens -> found by crc32, redone)
#   restart 2, pass 1   SIGKILL one fit worker CHAOS_KILL_AFTER s (60) after the first one started,
#                       in the middle of a fit, preferring a fit the preemption did not kill (the
#                       worker is stopped first, so the fit it is on cannot change; -> that fit has
#                       one counted failure and is refitted; the fits still in the queue are taken by
#                       the other workers, not charged), and CHAOS_LB_AFTER s (30) later `mpirun lb`
#                       itself (-> the fits in flight killed, not failed: zero failures)
#   restart 2, after    with the packer held off: damage finished, unpacked fits on local disk:
#              pass 1   truncate a json (-> refit), delete a _post.h5 with the full .npz kept (->
#                       postprocessing rerun; needs EXTRA= so the .npz exists, else a refit), delete
#                       a _post.h5 and its .npz (-> refit), leave stale temporary files (-> removed),
#                       cut a _post.h5 to 70% and pad it with zeros (-> redone)
#   restart 2, pass 2   SIGKILL a spectra drain while it computes (-> at most the galaxy it was on
#                       charged one spectra failure), then, once the pass's refits have ended, USR1
#                       to the job (-> pack, self-requeue; the refits are in the shard)
#   restart 3, pass 1   the status scan hangs (as in a stalled file operation) and USR1 arrives
#                       CHAOS_USR1_AFTER s (20) later -> the trap must act at once: REQUEUED, not
#                       TIMEOUT
#   restart 4, pass 1   the status scan hangs and the time-limit signal is not acted on -> the
#                       watchdog must requeue the element WATCHDOG_LEAD s before the limit (this
#                       run lasts until then: submit the test with a short --time)
#   restart 5           (in the job script) the node-local folder is unusable -> /dev/shm fallback
#   restart >= 6        nothing: the job must finish everything cleanly
# With CHAOS=1 the job script packs every CHAOS_PACK_EVERY s (60), except in restart 2 (only after
# passes), so that restart 1 finds packed and unpacked fits and restart 2's damage hits unpacked ones.
# Everything it does is printed with "CHAOS" (in the job's .out) and the expected outcome of
# each damaged fit goes to $RES/chaos_expect.txt for blanca/check_restart_test.py.
EVENT=$1; PASS=$2
N_PACKED=${CHAOS_N_PACKED:-3}
KILL_AFTER=${CHAOS_KILL_AFTER:-60}
LB_AFTER=${CHAOS_LB_AFTER:-30}
USR1_AFTER=${CHAOS_USR1_AFTER:-20}
say() { echo "CHAOS [restart $RESTART pass $PASS $EVENT] $*"; }
FIT_PAT="^[^ ]*python[0-9.]* .*nss_jax\.py --worker .*--pass-dir $WORK/"     # a fit worker
SPEC_PAT="^[^ ]*python[0-9.]* .*spectra_nss\.py .*--queue $WORK/"
LB_PAT="mpirun lb $WORK/"
EXP=$RES/chaos_expect.txt
TAR=$RES/shards/$SHARD.tar
IDX=$RES/shards/$SHARD.idx.json
expect() { echo "$1 $2 $3 $(date +%s) ${4:-}" >> "$EXP"; }     # stem what outcome time [detail]

in_flight() {       # $1 pid of a fit worker: the fit (stem) it is on now, i.e. the last one in its
    local c pd w s      # .claimed if that has no exit code and no skip mark yet; else nothing
    c=$(ps -o command= -p "$1" 2> /dev/null)
    pd=$(echo "$c" | grep -o -- '--pass-dir [^ ]*' | awk '{print $2}')
    w=$(echo "$c" | grep -o -- '--worker-id [^ ]*' | awk '{print $2}')
    [ -n "$pd" ] && [ -n "$w" ] || return 0
    s=$(tail -n 1 "$pd/$w.claimed" 2> /dev/null)
    if [ -n "$s" ] && [ ! -e "$pd/$s.rc" ] && [ ! -e "$pd/$s.skip" ]; then echo "$s"; fi
}
running_fits() {    # stem of every fit running now (the fit each worker is on)
    for p in $(pgrep -f "$FIT_PAT"); do in_flight "$p"; done | sort -u
}
stop_one_fit() {    # SIGSTOP a fit worker that is in the middle of a fit, preferring a fit the
    local p s round     # simulated preemption did not kill (so each fit's failure count has one
    for round in 1 2; do    # cause); prints "pid stem", the worker left stopped. Stopped, it cannot
        for p in $(pgrep -f "$FIT_PAT"); do     # finish that fit or take another
            kill -STOP "$p" 2> /dev/null || continue
            s=$(in_flight "$p")
            if [ -n "$s" ] && { [ $round = 2 ] || ! grep -q "^$s preempted " "$EXP" 2> /dev/null; }; then
                echo "$p $s"; return 0
            fi
            kill -CONT "$p" 2> /dev/null
        done
    done
    return 1
}
# python helpers on the shard and the local files; print "stem what outcome" lines to record
PYHELP='
import fcntl, glob, json, os, sys, zlib
mode, L, idx_path, tar_path = sys.argv[1:5]
def index():
    try:
        return json.load(open(idx_path))["fits"]
    except Exception:
        return {}
def local_done():
    out = []
    for j in sorted(glob.glob(os.path.join(L, "res", "*", "*_seed*.json"))):
        s = j[:-5]
        if os.path.exists(s + "_post.h5") and json.load(open(j)).get("status") == "ok":
            out.append(s)
    return out
if mode == "count":                      # packed fits, finished-unpacked local fits
    pk = index()
    print(len(pk), len([s for s in local_done() if os.path.basename(s) not in pk]))
elif mode == "packed":                   # stem and crc32 of its packed json
    for s, e in index().items():
        if "_post.h5" in e["m"]:
            print(s, e["m"][".json"][2])
elif mode == "shard":                    # junk after the committed length; zeros in one member
    idx = json.load(open(idx_path))
    fits = [(s, e) for s, e in sorted(idx["fits"].items()) if "_post.h5" in e["m"]]
    if fits:
        s, e = fits[0]
        off, size, crc = e["m"]["_post.h5"]
        with open(tar_path, "r+b") as fh:
            fh.seek(off + size // 2)
            fh.write(b"\0" * (size - size // 2))
        print(s, "damaged_member", "redone")
    with open(tar_path, "r+b") as fh:
        fh.seek(idx["length"])
        fh.write(os.urandom(3000))
    print("-", "killed_append", "cut_off")
elif mode == "local":                    # damage finished, unpacked local fits, packer held off
    lk = open(os.path.join(L, "pack.lock"), "w")
    fcntl.flock(lk, fcntl.LOCK_EX)
    pk = set(json.load(open(os.path.join(L, "index.json"))).get("fits", {})) \
        if os.path.exists(os.path.join(L, "index.json")) else set()
    st = [s for s in local_done() if os.path.basename(s) not in pk]
    def b(s):
        return os.path.basename(s)
    if len(st) >= 1:
        open(st[0] + ".json", "w").write(open(st[0] + ".json").read()[:200])
        print(b(st[0]), "truncated_json", "refit")
    if len(st) >= 2:
        os.remove(st[1] + "_post.h5")
        print(b(st[1]), "deleted_post", "rerun_postprocess" if os.path.exists(st[1] + ".npz") else "refit")
    if len(st) >= 3:
        os.remove(st[2] + "_post.h5")
        if os.path.exists(st[2] + ".npz"):
            os.remove(st[2] + ".npz")
        print(b(st[2]), "deleted_post_and_npz", "refit")
    if len(st) >= 4:
        for t in ("_post.h5.tmp.99999", "_post.h5.spectra_tmp.99999", ".json.tmp.99999"):
            open(st[3] + t, "w").write("junk")
        print(b(st[3]), "stale_tmp_files", "removed")
    if len(st) >= 5:
        p = st[4] + "_post.h5"
        d = open(p, "rb").read(); k = int(len(d) * 0.7)
        open(p, "wb").write(d[:k] + b"\0" * (len(d) - k))
        print(b(st[4]), "truncated_openable_post", "redone_post")
'
helper() { python -c "$PYHELP" "$1" "$L" "$IDX" "$TAR"; }
pass_running() {    # fits and postprocessing reruns of a pass folder not ended yet (no .rc, no .skip;
    local lists="$1/w.fit $1/w.post" w      # the fits not waited for once every worker line ended)
    if [ -f "$1/workers" ]; then
        lists="$1/w.post"
        while read -r w; do [ -e "$1/$w.rc" ] || { lists="$1/w.fit $1/w.post"; break; }; done < "$1/workers"
    fi
    cat $lists 2> /dev/null | while read -r _ id prior seed; do
        b=${id}_${prior}_seed$seed
        [ -f "$1/$b.rc" ] || [ -f "$1/$b.skip" ] || echo "$b"
    done | wc -l | tr -d ' '
}
record() { while read -r s w o; do [ -n "$s" ] && expect "$s" "$w" "$o" && say "$s: $w -> expect $o"; done; }

if [ "$RESTART" = 0 ] && [ "$EVENT" = before_pass ] && [ "$PASS" = 1 ]; then
    : > "$EXP"
    touch "$L/.chaos_break_all"
    say "every fit of this pass will fail at once (simulated broken setup: every fit worker fails before taking a fit) -> expect the circuit breaker, no failures recorded, one requeue"
    expect - all_fits_fail breaker
fi

if [ "$RESTART" = 1 ] && [ "$EVENT" = before_pass ] && [ "$PASS" = 1 ]; then
    (
        for _ in $(seq 1 720); do                                   # at most 1 h
            read -r np nu < <(helper count)
            if [ "${np:-0}" -ge "$N_PACKED" ] && [ "${nu:-0}" -ge 2 ]; then
                R=$(running_fits)
                say "$np fits packed, $nu finished but not packed, $(echo $R | wc -w | tr -d ' ') running: simulated preemption between two packs (scontrol requeue $JOBREF)"
                helper packed | while read -r s c; do expect "$s" packed_before_requeue kept "$c"; done
                for x in $R; do expect "$x" preempted zero_fails; done
                expect - preempted_unpacked "$nu"
                $SCONTROL requeue "$JOBREF"
                exit 0
            fi
            sleep 5
        done
        say "gave up waiting for $N_PACKED packed fits"
    ) &
fi

if [ "$RESTART" = 2 ] && [ "$EVENT" = before_prepare ]; then
    if [ -f "$IDX" ] && [ -f "$TAR" ]; then
        helper shard | record
    else
        say "no shard yet to damage"
    fi
fi

if [ "$RESTART" = 2 ] && [ "$EVENT" = during_pass ] && [ "$PASS" = 1 ]; then
    (
        for _ in $(seq 1 360); do                                   # at most 30 min
            if [ -n "$(pgrep -n -f "$FIT_PAT")" ]; then
                sleep "$KILL_AFTER"
                read -r pid k < <(stop_one_fit)
                [ -n "$pid" ] || { say "no fit worker in the middle of a fit any more to kill"; exit 0; }
                w=$(ps -o command= -p "$pid" | grep -o -- '--worker-id [^ ]*' | awk '{print $2}')
                q=$(ls "$WORK/r${RESTART}_p$PASS/fitq" 2> /dev/null)
                say "SIGKILL fit worker pid $pid ($w) in the middle of fit $k, $(echo $q | wc -w | tr -d ' ') fit(s) still in the queue -> expect one counted failure for $k and a refit; the queued fits taken by other workers, not charged"
                expect "$k" killed_fit refit
                for x in $q; do expect "$x" queued_at_worker_kill zero_fails; done
                kill -KILL "$pid"
                sleep "$LB_AFTER"
                R=$(running_fits | grep -vx "$k")
                lb=$(pgrep -f "$LB_PAT")
                if [ -z "$lb" ]; then say "mpirun lb no longer running; cannot kill it"; exit 0; fi
                say "SIGKILL mpirun lb (pid $lb) with $(echo $R | wc -w | tr -d ' ') fit(s) in flight -> expect them killed, not failed"
                for x in $R; do expect "$x" mpirun_killed zero_fails; done
                expect - mpirun_killed lb_exit_reported
                kill -KILL $lb
                exit 0
            fi
            sleep 2
        done
    ) &
fi

if [ "$RESTART" = 2 ] && [ "$EVENT" = after_pass ] && [ "$PASS" = 1 ]; then
    helper local | record
fi

if [ "$RESTART" = 2 ] && [ "$EVENT" = during_pass ] && [ "$PASS" = 2 ]; then
    (
        for _ in $(seq 1 360); do
            for pid in $(pgrep -f "$SPEC_PAT"); do
                prog=$(ps -o command= -p "$pid" | grep -o -- '--progress [^ ]*' | awk '{print $2}')
                if [ -s "$prog" ]; then
                    sleep 1
                    say "SIGKILL spectra drain pid $pid while it computes -> expect at most its galaxy charged one spectra failure"
                    expect - killed_drain at_most_one_spectra_failure
                    kill -KILL "$pid"
                    for _ in $(seq 1 1800); do                  # the pass's refits end (so they are packed)
                        [ "$(pass_running "$WORK/r${RESTART}_p$PASS")" = 0 ] && break
                        sleep 1
                    done
                    say "USR1 to the job (as Slurm before the time limit) -> expect a pack and a self-requeue"
                    expect - usr1 requeued
                    kill -USR1 "$BATCH_PID"
                    exit 0
                fi
            done
            sleep 1
        done
        say "no spectra drain computing within 6 min; USR1 anyway"
        expect - usr1 requeued
        kill -USR1 "$BATCH_PID"
    ) &
fi

if [ "$RESTART" = 3 ] && [ "$EVENT" = before_pass ] && [ "$PASS" = 1 ]; then
    touch "$L/.chaos_stall"
    say "the status scan will hang; USR1 in $USR1_AFTER s -> expect the trap to act at once (REQUEUED, not TIMEOUT)"
    expect - stalled_scan_usr1 requeued_by_trap
    ( sleep "$USR1_AFTER"; say "USR1 to the job while its status scan hangs"; kill -USR1 "$BATCH_PID" ) &
fi

if [ "$RESTART" = 4 ] && [ "$EVENT" = before_pass ] && [ "$PASS" = 1 ]; then
    touch "$L/.chaos_stall" "$L/.chaos_ignore_usr1"
    say "the status scan will hang and the time-limit signal will not be acted on -> expect the watchdog to requeue"
    expect - stuck_shell requeued_by_watchdog
fi
exit 0
