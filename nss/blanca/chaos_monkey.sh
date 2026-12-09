#!/bin/bash
# Fault injection for the restart test ONLY (blanca/README.md, "Restart test"): called by
# tasklist_layout.sbatch when CHAOS=1, with BATCH_PID, SCONTROL, JOBREF, RES, L (the node-local
# folder), WORK, RUN, RESTART, SHARD set.
#   chaos_monkey.sh before_prepare 0 | before_pass PASS | during_pass PASS | after_pass PASS
# The stages that act on fit workers, the shard or local files are in blanca/chaos_stages.py
# (they wait for events, never for a time, so they act the same whether fits take 3 s or 20 min
# and whether they end together or spread out; their tool is freezing a worker the moment it has
# claimed a fit). What happens, by restart (Slurm's SLURM_RESTART_COUNT):
#   restart 0, pass 1   every fit worker of the pass fails before it takes a fit (the job script
#                       swaps the worker for a command that exits 1: a broken setup) -> expect the
#                       circuit breaker: no failure recorded, a diagnosis, one self-requeue
#   restart 1, pass 1   a preemption between two packs (chaos_stages.py r1). The job script packs
#                       only when asked, and one extra task holds the pass open. 2 fits frozen in
#                       flight; once CHAOS_N_PACKED + 2 (5) have finished, one pack of all but the 2
#                       seen finishing last; `scontrol requeue` -> the packed fits never redone; the
#                       fits in flight (frozen or not) and the 2 finished-unpacked ones: no failures
#   restart 2, before   damage the shard as a crash could: junk after its committed length (an
#              prepare  append killed half way -> cut off) and zeros over the second half of one
#                       packed fit's _post.h5 (the tar still opens -> found by crc32, redone)
#   restart 2, pass 1   (chaos_stages.py r2p1; packs only after passes) claims held so that 5 fits
#                       finish; SIGKILL a worker held on a claim after it finished a fit of this
#                       pass, with fits waiting in the queue (-> that fit one counted failure and a
#                       refit; its finished fits kept, not charged; the queued fits taken by other
#                       workers, not charged); the next fit claimed is frozen and `mpirun lb`
#                       SIGKILLed once the queue is empty (-> the fits in flight killed, not failed)
#   restart 2, after    damage the finished, unpacked fits on local disk (packer held off):
#              pass 1   truncate a json (-> refit), delete a _post.h5 with the full .npz kept (->
#                       postprocessing rerun; needs a full .npz, i.e. no --no-full-npz in EXTRA,
#                       else a refit), delete a _post.h5 and its .npz (-> refit), leave stale
#                       temporary files (-> removed), cut a _post.h5 to 70% and pad it with zeros
#                       (-> redone)
#   restart 2, pass 2   (chaos_stages.py r2p2; one extra task holds the pass open) a hung worker:
#                       frozen on its first claim, never let go; a spectra drain SIGKILLed the
#                       moment it starts a galaxy (-> at most that galaxy charged one spectra
#                       failure); once every other fit task has ended, USR1 to the job (-> pack,
#                       self-requeue; the hung worker's fit killed with the job, not failed)
#   restart 3, pass 1   the status scan hangs (as in a stalled file operation) and USR1 arrives
#                       CHAOS_USR1_AFTER s (20) later -> the trap must act at once: REQUEUED, not
#                       TIMEOUT
#   restart 4, pass 1   the status scan hangs and the time-limit signal is not acted on -> the
#                       watchdog must requeue the element WATCHDOG_LEAD s before the limit (this
#                       run lasts until then: submit the test with a short --time)
#   restart 5           (in the job script) the node-local folder is unusable -> /dev/shm fallback
#   restart >= 6        nothing: the job must finish everything cleanly
# Restarts 1 and 2 need more fits than lb runs at once (blanca/restart_test_tasks.txt: 20 lines, 4
# lb slots on Blanca; restart 2 pass 1 needs 5 fits finished, one per worker held, and at least one
# still in the queue at the kill). The task list's BAD_INPUT id (CHAOS_BAD_IDS, 9999999) is never
# frozen to be killed. Each stage uses only its own run's node-local files, so the next run may be
# on another node; within restart 2, pass 2 uses pass 1's local files (the same run, same node).
# With CHAOS=1 the job script packs every CHAOS_PACK_EVERY s (60), except in restart 1 (only when
# asked) and restart 2 (only after passes, so that its damage hits unpacked fits).
# Everything it does is printed with "CHAOS" (in the job's .out) and the expected outcome of each
# fit it touched goes to $RES/chaos_expect.txt for blanca/check_restart_test.py. A stage that
# cannot act says so with a "!! CHAOS ... gave up" line (and records gave_up), lets the element go
# on, and the checker then fails.
EVENT=$1; PASS=$2
USR1_AFTER=${CHAOS_USR1_AFTER:-20}
say() { echo "CHAOS [restart $RESTART pass $PASS $EVENT] $*"; }
EXP=$RES/chaos_expect.txt
PD=$WORK/r${RESTART}_p$PASS
expect() { echo "$1 $2 $3 $(date +%s) ${4:-}" >> "$EXP"; }     # stem what outcome time [detail]
stage() { python -u "$NSS_ROOT/blanca/chaos_stages.py" "$@"; }   # (cwd is NSS_ROOT; python the nss env's)
NSS_ROOT=${NSS_ROOT:-$(pwd)}
hold_open() {       # one extra task at the end of the pass's list: lb cannot end before $PD/chaos_release
    echo "until [ -f $PD/chaos_release ]; do sleep 1; done; echo 0 > $PD/chaos_hold.rc" >> "$PD/tasks"
}

if [ "$RESTART" = 0 ] && [ "$EVENT" = before_pass ] && [ "$PASS" = 1 ]; then
    : > "$EXP"
    touch "$L/.chaos_break_all"
    say "every fit of this pass will fail at once (simulated broken setup: every fit worker fails before taking a fit) -> expect the circuit breaker, no failures recorded, one requeue"
    expect - all_fits_fail breaker
fi

if [ "$RESTART" = 1 ] && [ "$EVENT" = during_pass ] && [ "$PASS" = 1 ]; then
    hold_open
    stage r1 "$PASS" &
fi

if [ "$RESTART" = 2 ] && [ "$EVENT" = before_prepare ]; then
    stage shard 0
fi

if [ "$RESTART" = 2 ] && [ "$EVENT" = during_pass ] && [ "$PASS" = 1 ]; then
    stage r2p1 "$PASS" &
fi

if [ "$RESTART" = 2 ] && [ "$EVENT" = after_pass ] && [ "$PASS" = 1 ]; then
    stage local "$PASS"
fi

if [ "$RESTART" = 2 ] && [ "$EVENT" = during_pass ] && [ "$PASS" = 2 ]; then
    hold_open
    stage r2p2 "$PASS" &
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
