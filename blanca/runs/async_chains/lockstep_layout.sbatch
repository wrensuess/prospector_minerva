#!/bin/bash -l
# Task S5 (PRODUCTION_PLAN section 5): fits with blackjax's own update ("blackjax", the
# production code path, unchanged) and with the async slice strategy (async_update.py,
# "async"), in the production layout: 21 tasks per node, CURC loadbalance, one fit per core.
# A job array over a task list, CHUNK lines per element. Each line:
#   STRATEGY CATALOG ID SEED        STRATEGY = blackjax | async
# Every fit runs `lockstep_fit.py --strategy STRATEGY -- run_fits.py <production settings>`
# (prior file minerva_nss/prior_files/priors_production.toml, 1000 live points, 100 deleted per
# iteration, 32 inner steps, 1e6 prior start, mass integrated out; no postprocessing; 4000
# posterior draws kept).
# Results: RESULTS_ROOT/RUN/<STRATEGY>/<ID>_seed<S>.{json,log,_draws.npz,_counts.npz}
# (counts: async only). A fit whose json exists is skipped, so a requeued element redoes only
# unfinished fits. Small runs only (hundreds of fits): one folder per strategy, no shards.
#
# Settings (via --export=ALL,NAME=value,...):
#   TASKLIST      task list, relative to nss_test/ or absolute      (required)
#   RUN           run name (the results folder)                      (required)
#   CHUNK         task lines per element                             (default 20)
#   RESULTS_ROOT  where RUN goes                                     (default /scratch/alpine/$USER/nss_results)
#   LEVELS        async batch widths                                 (default "100 50 25")
#   NSS_ROOT      the unpacked bundle's nss_test/ (efsps-photfit/ next to it)
#                                                                    (default /projects/$USER/nss_blanca/nss_test)
# e.g. the one-node-type speed test on CASA's own node:
#   sbatch --partition=blanca-casa --qos=blanca-casa --array=0 --export=ALL,TASKLIST=blanca/runs/async_chains/lockstep_speed_blackjax.txt,RUN=s5_speed lockstep_layout.sbatch
#
# Core binding as in fullfit_layout.sbatch: --hint=nomultithread, one physical core per fit
# (each fit's log starts with its affinity).
#
#SBATCH --account=blanca-casa
#SBATCH --partition=blanca
#SBATCH --qos=preemptable
#SBATCH --requeue
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=21
#SBATCH --hint=nomultithread
#SBATCH --mem=40G                  # as fullfit_layout.sbatch: 20 fits x 1.57 GB peak = 31.4 GB worst case on paper
#SBATCH --job-name=nss_s5_lockstep
#SBATCH --output=%x_%A_%a.out
#SBATCH --error=%x_%A_%a.err

NSS_ROOT=${NSS_ROOT:-/projects/$USER/nss_blanca/nss_test}
export EFSPS_PARENT=${EFSPS_PARENT:-$(dirname "$NSS_ROOT")/efsps-photfit}
NSS_ENV=${NSS_ENV:-/projects/$USER/software/anaconda/envs/nss}

module purge
module load loadbalance
if [ ! -x "$NSS_ENV/bin/python" ]; then echo "no python in $NSS_ENV on $(hostname)"; exit 1; fi
export PATH=$NSS_ENV/bin:$PATH
if [ -z "$CURC_LB_BIN" ]; then echo "no loadbalance module on $(hostname)"; exit 1; fi
export SLURM_EXPORT_ENV=ALL
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

: "${TASKLIST:?set TASKLIST}" "${RUN:?set RUN}"
CHUNK=${CHUNK:-20}
RESULTS_ROOT=${RESULTS_ROOT:-/scratch/alpine/$USER/nss_results}
LEVELS=${LEVELS:-100 50 25}
I=${SLURM_ARRAY_TASK_ID:-0}
cd "$NSS_ROOT" || exit 1
[ -f "$TASKLIST" ] || { echo "no task list $TASKLIST"; exit 1; }
OUT=$RESULTS_ROOT/$RUN
mkdir -p "$OUT/blackjax" "$OUT/async" "$OUT/tasks"
FIRST=$((I * CHUNK + 1)); LAST=$(((I + 1) * CHUNK))
TASKS=$OUT/tasks/element_${I}_r${SLURM_RESTART_COUNT:-0}.txt
echo "===== $(date) on $(hostname), job ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_$I, restart ${SLURM_RESTART_COUNT:-0}"
echo "task lines $FIRST-$LAST of $TASKLIST -> $OUT; async levels $LEVELS; code $NSS_ROOT"; cat "$NSS_ROOT/BUNDLE_INFO.txt" 2>/dev/null | head -3
echo "CPU: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2); node CPUs $(nproc --all); job allowed $(nproc)"
CPU=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ *//')

sed -n "${FIRST},${LAST}p" "$TASKLIST" | while read -r ST CAT ID SEED; do
    [ -z "$ST" ] && continue
    case $ST in
        blackjax) OPT="--strategy blackjax";;
        async) OPT="--strategy async --levels $LEVELS";;
        *) echo "!! unknown strategy '$ST' in $TASKLIST"; continue;;
    esac
    D=$OUT/$ST
    [ -f "$D/${ID}_seed${SEED}.json" ] && continue
    echo "cd $NSS_ROOT && { python -u -c 'import os; a = sorted(os.sched_getaffinity(0)); c = {open(f\"/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list\").read().strip() for i in a}; print(\"$ST $ID seed $SEED affinity\", a, \"=\", len(c), \"physical core(s); node $(hostname); cpu $CPU\", flush=True)'; /usr/bin/time -v python -u studies/lockstep_fit.py $OPT -- --catalog $CAT --id $ID --tag seed$SEED --seed $SEED --out $D --no-postprocess --no-full-npz --save-draws 4000; } > $D/${ID}_seed${SEED}.log 2>&1"
done > "$TASKS"
N=$(wc -l < "$TASKS")
echo "$N fits to run"
[ "$N" -gt 0 ] && $CURC_LB_BIN/mpirun lb "$TASKS"

echo "===== $(date) done; per fit: strategy id seed iterations logZ sampling-s whole-s"
python - "$OUT" "$TASKLIST" "$FIRST" "$LAST" <<'EOF'
import json, os, sys
out, tl, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
for line in open(tl).read().splitlines()[a - 1:b]:
    if not line.strip():
        continue
    st, cat, gid, seed = line.split()
    f = os.path.join(out, st, f"{gid}_seed{seed}.json")
    if not os.path.exists(f):
        print(f"{st:8s} {gid} {seed:>3s}  MISSING")
        continue
    s = json.load(open(f))
    ps = s.get("prior_start", {}).get("eval_s", 0.0)
    print(f"{st:8s} {gid} {seed:>3s} {s['iterations']:5d} {s['logZ']:10.4f} "
          f"{s['wall_s'] - ps:8.1f} {s['process_elapsed_s']:8.1f}")
EOF
