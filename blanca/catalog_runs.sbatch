#!/bin/bash -l
# After a run's arrays (tasklist_layout.sbatch) finish: count finished and failed fits, then build
# each field's release files (make_catalog.py: the SPS catalogue, quant_, sfh_, and chains_ and spec_
# in parts). The fields and their catalogues come from the run's config,
# RESULTS_ROOT/<RUN>/config_used.json; any field works. Submit from nss_test/blanca with a dependency
# on the arrays, e.g.
#   sbatch --dependency=afterany:<job1>:<job2> --export=ALL,RESULTS_ROOT=/scratch/alpine/$USER/nss_results,RUNS=uds_bb_mb catalog_runs.sbatch
# RUNS: '+'-separated run names (no spaces or commas: --export splits on commas). FIELDS (optional,
# '+'-separated, e.g. FIELDS=UDS): only these fields of each run; one job per field runs the fields
# side by side. A run made before run configs is given as RUN:TASKLIST (TASKLIST relative to
# nss_test/): one build per catalogue of the task list and seed, each catalogue's fits being those
# whose json records it (seed s = the fits *_seed<s>_post.h5).
# Output: RESULTS_ROOT/<RUN>/catalog/<catalogue stem>_seed<s>/ (release files; failed_files.txt and
# refit_list.txt name the fits without a usable row; .build/ is the builder's staging folder, not
# for release) with its log beside it, and RESULTS_ROOT/<RUN>/catalog/fit_report.txt
# (pipeline_status.py's count of every fit's state, damaged shards, BAD_INPUT and given-up fits,
# and the fits not done). The fits are read from the shards in place, never unpacked.
# Resumable: nothing is deleted; a requeued or resubmitted job keeps every part already written
# whose fits have not changed and builds the rest (make_catalog.py). Time and memory, scaled from
# 4,000 fits on a Mac (80 fits/s with 8 cores): a field of 230,000 fits about 50 min there, so
# about 1-1.5 h on a Blanca node, and under 3 GB; one field per job.
#
#SBATCH --account=blanca-casa
#SBATCH --partition=blanca
#SBATCH --qos=preemptable
#SBATCH --requeue
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --mem=8G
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
: "${RUNS:?set RUNS, e.g. --export=ALL,RUNS=uds_bb_mb}"
WORKERS=${SLURM_CPUS_PER_TASK:-1}
echo "===== $(date) on $(hostname), job $SLURM_JOB_ID, restart ${SLURM_RESTART_COUNT:-0}"

wanted() {                     # is field $1 among FIELDS (any case)? yes if FIELDS is not set
    [ -z "$FIELDS" ] && return 0
    local f
    for f in ${FIELDS//+/ }; do
        [ "$(echo "$f" | tr 'a-z' 'A-Z')" = "$(echo "$1" | tr 'a-z' 'A-Z')" ] && return 0
    done
    return 1
}

build() {                      # build OUT [make_catalog.py options]: one field, its log beside it
    local out=$1; shift
    python -u -m minerva_nss.products.make_catalog --indir "$RES" --out "$out" --workers "$WORKERS" "$@" \
        > "$out.log" 2>&1
    local rc=$?
    echo "   -> $out (exit $rc; $(tail -1 "$out.log"))"
}

for ITEM in ${RUNS//+/ }; do
    RUN=${ITEM%%:*}
    TASKLIST=; [ "$ITEM" != "$RUN" ] && TASKLIST=${ITEM#*:}
    SPECTRA=1                                         # does a fit need spectra to be done?
    RES=$RESULTS_ROOT/$RUN
    CONF=$RES/config_used.json
    [ -d "$RES" ] || { echo "!! $RUN: no $RES"; continue; }
    if [ -z "$TASKLIST" ]; then
        [ -f "$CONF" ] || { echo "!! $RUN: no $CONF (a run made before run configs: give RUN:TASKLIST)"; continue; }
        SETTINGS=$(python -m minerva_nss.production_run.run_config settings --config-used "$CONF")
        TASKLIST=$(echo "$SETTINGS" | sed -n 3p); SPECTRA=$(echo "$SETTINGS" | sed -n 5p)
        [ -n "$TASKLIST" ] || { echo "!! $RUN: the config $CONF cannot be used"; continue; }
    fi
    [ -f "$TASKLIST" ] || { echo "!! $RUN: no task list $TASKLIST"; continue; }
    mkdir -p "$RES/catalog"
    REPORT=$RES/catalog/fit_report.txt
    # ---- where every fit stands (from the shards' indexes, and the per-file layout of older runs)
    python -u -m minerva_nss.production_run.pipeline_status --root "$NSS_ROOT" --run "$RUN" --tasklist "$TASKLIST" \
        --results-root "$RESULTS_ROOT" --spectra "$SPECTRA" --list > "$REPORT.tmp" 2>&1
    RC=$?
    { grep '^pipeline_status:' "$REPORT.tmp"; grep -E '^  DAMAGED|^  BAD_INPUT|^  GAVE UP|^  OTHER_CONFIG' "$REPORT.tmp"
      echo; echo "NOT DONE (rerun their array elements):"; grep -E '^  (FIT|POST|SPEC|GAVE_UP) ' "$REPORT.tmp"
    } > "$REPORT"
    rm -f "$REPORT.tmp"
    echo "== $RUN: $(grep -m1 " DONE " "$REPORT")  (exit $RC; details: $REPORT)"
    if [ -f "$CONF" ]; then
        # ---- one build per field of the config (field, catalogue, seed)
        python -c 'import json, sys
d = json.load(open(sys.argv[1]))["defines"]
for c in d["catalogs"]:
    print(c["field"], c["path"], d["seed"]["seed"])' "$CONF" > "$RES/catalog/fields.txt"
        while read -r FIELD CAT SEED; do
            wanted "$FIELD" || continue
            echo "   field $FIELD ($CAT, seed $SEED)"
            build "$RES/catalog/$(basename "$CAT" .fits)_seed$SEED" --config-used "$CONF" --field "$FIELD"
        done < "$RES/catalog/fields.txt"
        rm -f "$RES/catalog/fields.txt"
    else
        # ---- a run made before run configs: one build per catalogue and seed of its task list
        for CAT in $(awk 'NF {print $1}' "$TASKLIST" | sort -u); do
            for SEED in $(awk -v c="$CAT" '$1 == c {print $4}' "$TASKLIST" | sort -un); do
                echo "   $CAT seed $SEED"
                build "$RES/catalog/$(basename "$CAT" .fits)_seed$SEED" --catalog "$CAT" \
                    --pattern "*_seed${SEED}_post.h5"
            done
        done
    fi
done
echo "===== $(date) done"
