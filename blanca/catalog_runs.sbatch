#!/bin/bash -l
# After task-list runs (tasklist_layout.sbatch) finish: count finished and failed fits, then build
# the collected HDF5 files and the FITS SPS catalogue (make_catalog.py) for every run, field
# and seed. Submit with a dependency on the arrays, e.g.
#   sbatch --dependency=afterany:<job1>:<job2> --export=ALL,RESULTS_ROOT=/scratch/alpine/$USER/nss_results,RUNS=specz1k_pp:blanca/runs/benchmark/pp_specz1k_tasks.txt+dust48_pp:blanca/runs/dust/pp_dust48_tasks.txt catalog_runs.sbatch
# RUNS: '+'-separated RUN:TASKLIST pairs (no spaces or commas: --export splits on commas) (RUN = the
# folder under RESULTS_ROOT tasklist_layout wrote to, default $NSS_ROOT/results, production
# /scratch/alpine/$USER/nss_results: pass the same RESULTS_ROOT; TASKLIST relative to nss_test/). Each task list names its photometric catalogues; a catalogue's
# fits are picked by id prefix (UDS ids start with 1, COSMOS with 2; the field is read from the
# catalogue's name, any case), because make_catalog.py
# needs one band set per catalogue. One catalogue per seed (seed s = the fits *_seed<s>_post.h5).
# Output: RESULTS_ROOT/<RUN>/catalog/<catalogue stem>_seed<s>/ (quant_, sfh_ h5, chains_, spec_ parts and
# sps_catalog/*.fits), and RESULTS_ROOT/<RUN>/catalog/fit_report.txt (pipeline_status.py's count of
# every fit's state, damaged shards, BAD_INPUT and given-up fits, and the fits not done). The fits
# are read from the shards (read in place, never unpacked) and from the per-file layout of runs
# made before shards. Safe to rerun: everything is rebuilt.
#
#SBATCH --account=blanca-casa
#SBATCH --partition=blanca
#SBATCH --qos=preemptable
#SBATCH --requeue
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=nss_catalog
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

NSS_ROOT=${NSS_ROOT:-/projects/$USER/nss_blanca/nss_test}
export EFSPS_PARENT=${EFSPS_PARENT:-/projects/$USER/nss_blanca/efsps-photfit}
NSS_ENV=${NSS_ENV:-/projects/$USER/software/anaconda/envs/nss}
RESULTS_ROOT=${RESULTS_ROOT:-$NSS_ROOT/results}      # as the task-list jobs' RESULTS_ROOT
if command -v module > /dev/null 2>&1; then module purge; fi
if [ ! -x "$NSS_ENV/bin/python" ]; then echo "no python in $NSS_ENV on $(hostname)"; exit 1; fi
export PATH=$NSS_ENV/bin:$PATH
export PYTHONPATH=$NSS_ROOT${PYTHONPATH:+:$PYTHONPATH}   # the run code, minerva_nss/ in NSS_ROOT (not installed)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$NSS_ROOT" || exit 1
: "${RUNS:?set RUNS, e.g. --export=ALL,RUNS=\"specz1k_pp:blanca/runs/benchmark/pp_specz1k_tasks.txt\"}"
echo "===== $(date) on $(hostname), job $SLURM_JOB_ID, restart ${SLURM_RESTART_COUNT:-0}"

for PAIR in ${RUNS//+/ }; do
    RUN=${PAIR%%:*}; TASKLIST=${PAIR#*:}
    RES=$RESULTS_ROOT/$RUN
    [ -d "$RES" ] || { echo "!! $RUN: no $RES"; continue; }
    [ -f "$TASKLIST" ] || { echo "!! $RUN: no task list $TASKLIST"; continue; }
    mkdir -p "$RES/catalog"
    REPORT=$RES/catalog/fit_report.txt
    # ---- where every fit stands (from the shards' indexes, and the per-file layout of older runs)
    python -u -m minerva_nss.production_run.pipeline_status --root "$NSS_ROOT" --run "$RUN" --tasklist "$TASKLIST" \
        --results-root "$RESULTS_ROOT" --list > "$REPORT.tmp" 2>&1
    RC=$?
    { grep '^pipeline_status:' "$REPORT.tmp"; grep -E '^  DAMAGED|^  BAD_INPUT|^  GAVE UP' "$REPORT.tmp"
      echo; echo "NOT DONE (rerun their array elements):"; grep -E '^  (FIT|POST|SPEC|GAVE_UP) ' "$REPORT.tmp"
    } > "$REPORT"
    rm -f "$REPORT.tmp"
    echo "== $RUN: $(head -1 "$REPORT")  (exit $RC; details: $REPORT)"
    # ---- one catalogue per photometric catalogue and seed
    for CAT in $(awk 'NF {print $1}' "$TASKLIST" | sort -u); do
        case "$(echo "$CAT" | tr 'A-Z' 'a-z')" in
            *uds*) PFX=1 ;;
            *cosmos*) PFX=2 ;;
            *) echo "!! $CAT: field unknown (no uds/cosmos in the name); skipped"; continue ;;
        esac
        for SEED in $(awk -v c="$CAT" '$1 == c {print $4}' "$TASKLIST" | sort -un); do
            OUT=$RES/catalog/$(basename "$CAT" .fits)_seed$SEED
            rm -rf "$OUT"
            python -u -m minerva_nss.products.make_catalog --indir "$RES" --pattern "${PFX}*_seed${SEED}_post.h5" \
                --catalog "$CAT" --out "$OUT" --workers ${SLURM_CPUS_PER_TASK:-1} > "$OUT.log" 2>&1
            RC=$?
            echo "   $CAT seed $SEED -> $OUT (exit $RC; $(tail -1 "$OUT.log"))"
        done
    done
done
echo "===== $(date) done"
