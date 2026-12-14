#!/bin/bash
# The element lock of tasklist_layout.sbatch under a race: N jobs for the same lines start at the
# same moment (its own take_lock and helpers, taken from the script), with
#   1. no lock yet;
#   2. a lock left by a job that is gone (the stale lock is taken over);
# each repeated TRIALS times. Exactly one job may get the lock each time; the others exit 7.
#   3. two jobs, the second one's write of the lock 3 s late (a slow shared filesystem);
# and: the holder is alive -> every newcomer exits 7 and the lock is untouched.
#     bash blanca/rehearsal/lock_race.sh [N] [TRIALS]          (about 1 min)
# Ends RESULT: PASS or RESULT: FAIL.
set -u
N=${1:-8}
TRIALS=${2:-10}
HERE=$(cd "$(dirname "$0")" && pwd)
SB=${SB:-$HERE/../tasklist_layout.sbatch}      # the job script tested
W=$(mktemp -d)
FN=$W/fns.sh
for f in descendants bounded shared lock_holder holder_ref job_alive take_lock; do       # the script's own code
    awk -v f="$f" '$0 ~ "^" f "\\(\\) \\{" {on = 1} on {print} on && /^}/ {exit}' "$SB" >> "$FN"
done
grep -q '^take_lock()' "$FN" || { echo "take_lock not found in $SB"; exit 1; }
# squeue: job ids in $W/alive are running, every other one has left the queue; a job is asked about
# by its <array id>_<task>, here <job id>_0
cat > "$W/squeue" <<EOF
#!/bin/bash
while [ \$# -gt 0 ]; do [ "\$1" = -j ] && j=\$2; shift; done
grep -qx "\${j%_0}" "$W/alive" && echo RUNNING
exit 0
EOF
chmod +x "$W/squeue"
cat > "$W/job.sh" <<EOF
# one job (its own process, as on its own node): prints GOT if it holds the lock
set -u
JOBID=\$1; JOBREF=\${1}_0; L=$W/node_\$1; mkdir -p "\$L"; LOCK=$W/shared/lock; SQUEUE=$W/squeue
SHARED_TIMEOUT=30; FIRST=1; LAST=20; RUN=race; HAVE_LOCK=0
requeue_self() { return 1; }; finish() { exit "\$1"; }; cleanup_local() { :; }
DELAY=\${2:-}; if [ -n "\$DELAY" ]; then cp() { sleep "\$DELAY"; command cp "\$@"; }; fi   # a slow shared filesystem
source "$FN"
take_lock > "\$L/out" 2>&1 && echo "GOT \$JOBID"
EOF
one() { bash "$W/job.sh" "$@"; }
ok_all=1
check() { if [ "$2" = 1 ]; then echo "  [PASS] $1"; else echo "  [FAIL] $1: $3"; ok_all=0; fi; }
for case in free stale; do
    bad=""
    for ((t = 0; t < TRIALS; t++)); do
        rm -rf "$W/shared" "$W"/node_*; mkdir -p "$W/shared"; : > "$W/alive"
        for ((j = 1; j <= N; j++)); do echo $((1000 + j)) >> "$W/alive"; done
        [ $case = stale ] && echo "999 999_0 deadnode 0" > "$W/shared/lock"      # 999: gone
        for ((j = 1; j <= N; j++)); do one $((1000 + j)) > "$W/got_$j" 2>&1 & done
        wait
        got=$(cat "$W"/got_* | grep -c '^GOT')
        holder=$(awk '{print $1; exit}' "$W/shared/lock" 2> /dev/null)
        winner=$(cat "$W"/got_* | awk '/^GOT/ {print $2}')
        left=$(ls "$W/shared" | grep -v '^lock$' | tr '\n' ' ')
        if [ "$got" != 1 ] || [ "$holder" != "$winner" ] || [ -n "$left" ]; then
            bad="$bad trial $t: $got got it, lock holds '$holder', winner '$winner', left over '$left';"
        fi
    done
    check "$N jobs at once, $case lock, $TRIALS trials: exactly one gets it, the lock names it, nothing left over" \
        "$([ -z "$bad" ] && echo 1 || echo 0)" "$bad"
done
# a slow shared filesystem: the second job's write of the lock lands 3 s after the first's
rm -rf "$W/shared" "$W"/node_*; mkdir -p "$W/shared"; printf '1001\n1002\n' > "$W/alive"
one 1001 > "$W/got_1" 2>&1 &
one 1002 3 > "$W/got_2" 2>&1 &
wait
got=$(cat "$W"/got_1 "$W"/got_2 | grep -c '^GOT')
check "2 jobs, the second's write 3 s late (slow filesystem): exactly one gets it" "$([ "$got" = 1 ] && echo 1 || echo 0)" \
    "$got got it"
rm -f "$W"/got_*
rm -rf "$W/shared" "$W"/node_*; mkdir -p "$W/shared"; echo 1001 > "$W/alive"
echo "1001 1001_0 node 0" > "$W/shared/lock"
for ((j = 2; j <= N; j++)); do one $((1000 + j)) > "$W/got_$j" 2>&1 & done
wait
got=$(cat "$W"/got_* 2> /dev/null | grep -c '^GOT')
check "holder alive: no newcomer gets it, the lock untouched" \
    "$([ "$got" = 0 ] && [ "$(cat "$W/shared/lock")" = "1001 1001_0 node 0" ] && [ "$(ls "$W/shared")" = lock ] && echo 1 || echo 0)" \
    "$got got it; lock '$(cat "$W/shared/lock")'; files $(ls "$W/shared" | tr '\n' ' ')"
rm -rf "$W"
echo "RESULT: $([ $ok_all = 1 ] && echo PASS || echo FAIL)"
[ $ok_all = 1 ]
