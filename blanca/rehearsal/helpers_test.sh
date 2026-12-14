#!/bin/bash
# Helpers of tasklist_layout.sbatch (its own code, taken from the script):
#   1. bounded: a command that outlives its time limit is killed with every process it started
#      (a shell function's python child would otherwise keep running, and keep a lock);
#   2. fetch_count: a requeue counter on the shared filesystem that cannot be read counts as the
#      restart count, never as 0 (so MAX_REQUEUE still bounds the requeues); a missing one is 0;
#   3. secs_left: squeue's %L for one job -> seconds; several lines (squeue -j <array id> lists
#      the whole array), none, UNLIMITED, NOT_SET, INVALID or zero -> refused (the job falls back
#      to WALLTIME_S); D-HH:MM:SS, HH:MM:SS and MM:SS read right;
#   4. the lock holder is asked about by its <array id>_<task> (old one-field locks: by the id),
#      and job_alive calls an answer of several lines ambiguous (2), never "alive".
#     bash blanca/rehearsal/helpers_test.sh          (about 3 s)
# Ends RESULT: PASS or RESULT: FAIL.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
SB=${SB:-$HERE/../tasklist_layout.sbatch}      # the job script tested
W=$(mktemp -d)
for f in descendants bounded shared fetch_count secs_left lock_holder holder_ref job_alive; do
    awk -v f="$f" '$0 ~ "^" f "\\(\\) \\{" {on = 1} on {print} on && /^}/ {exit}' "$SB" >> "$W/fns.sh"
done
ok_all=1
check() { if [ "$2" = 1 ]; then echo "  [PASS] $1"; else echo "  [FAIL] $1: $3"; ok_all=0; fi; }
# shellcheck source=/dev/null
source "$W/fns.sh"
SHARED_TIMEOUT=5

tree() { sh -c "sleep 3017 & sleep 3018 & wait" & sleep 3019; }     # a function with grandchildren
bounded 1 tree; rc=$?
sleep 0.5
left=$(pgrep -f "^sleep 301[789]" | tr '\n' ' ')
check "bounded: past its limit -> 124, and none of the processes it started is left" \
    "$([ $rc = 124 ] && [ -z "$left" ] && echo 1 || echo 0)" "exit $rc, left: $left"
[ -n "$left" ] && kill $left 2> /dev/null

L=$W/node; mkdir -p "$L/state"; STATE=$W/shared/.state; mkdir -p "$STATE"; RESTART=4
fetch_count missing > /dev/null
check "fetch_count: no counter on the shared filesystem -> 0" "$([ "$(cat "$L/state/missing")" = 0 ] && echo 1 || echo 0)" \
    "$(cat "$L/state/missing")"
echo 2 > "$STATE/c"
fetch_count c > /dev/null
check "fetch_count: a readable counter is copied" "$([ "$(cat "$L/state/c")" = 2 ] && echo 1 || echo 0)" "$(cat "$L/state/c")"
chmod 000 "$STATE/c"
msg=$(fetch_count c)
chmod 644 "$STATE/c"
check "fetch_count: an unreadable counter counts as the restart count ($RESTART), not 0, and says so" \
    "$([ "$(cat "$L/state/c")" = $RESTART ] && [ -n "$msg" ] && echo 1 || echo 0)" "$(cat "$L/state/c"); $msg"
echo "garbage" > "$STATE/c"
fetch_count c > /dev/null
check "fetch_count: a counter that is not a number counts as the restart count" \
    "$([ "$(cat "$L/state/c")" = $RESTART ] && echo 1 || echo 0)" "$(cat "$L/state/c")"
for c in "8:00:00=28800" "1-02:03:04=93784" "59:59=3599" "0:07:30=450" "12-00:00:00=1036800" \
         "UNLIMITED=" "NOT_SET=" "INVALID=" "=" "0:00=" "7:59:00|7:58:00|0:10:00=" "abc=" "1:2:3:4="; do
    in=${c%%=*} want=${c#*=}
    got=$(printf '%s\n' "$in" | tr '|' '\n' | secs_left); rc=$?
    if [ -n "$want" ]; then ok=$([ $rc = 0 ] && [ "$got" = "$want" ] && echo 1 || echo 0)
    else ok=$([ $rc != 0 ] && [ -z "$got" ] && echo 1 || echo 0); fi
    check "secs_left '${in//|/ + }' -> ${want:-refused}" "$ok" "got '$got' (exit $rc)"
done

LOCK=$W/shared/lock; mkdir -p "$W/shared"
echo "30165525 30165525_99 node 0" > "$LOCK"
check "lock holder: job id for 'is it mine', <array id>_<task> for squeue" \
    "$([ "$(lock_holder)" = 30165525 ] && [ "$(holder_ref)" = 30165525_99 ] && echo 1 || echo 0)" "$(lock_holder) / $(holder_ref)"
echo "4242" > "$LOCK"
check "an old one-field lock: still read, asked about by its id" \
    "$([ "$(lock_holder)" = 4242 ] && [ "$(holder_ref)" = 4242 ] && echo 1 || echo 0)" "$(lock_holder) / $(holder_ref)"
printf '#!/bin/bash\nwhile [ $# -gt 0 ]; do [ "$1" = -j ] && j=$2; shift; done\ncase $j in *_*) echo RUNNING ;; 7) printf "RUNNING\\nPENDING\\nRUNNING\\n" ;; *) echo COMPLETED ;; esac\n' > "$W/squeue"
chmod +x "$W/squeue"; SQUEUE=$W/squeue
job_alive 7_3 2> /dev/null; r1=$?
job_alive 7 2> /dev/null; r2=$?
job_alive 8 2> /dev/null; r3=$?
check "job_alive: one element running -> 0; an array id listing several -> 2 (ambiguous, not 'alive'); finished -> 1" \
    "$([ $r1 = 0 ] && [ $r2 = 2 ] && [ $r3 = 1 ] && echo 1 || echo 0)" "$r1 $r2 $r3"
rm -rf "$W"
echo "RESULT: $([ $ok_all = 1 ] && echo PASS || echo FAIL)"
[ $ok_all = 1 ]
