#!/bin/bash -l
# Many different NSS fits in the production layout (21 tasks per node, CURC loadbalance, one
# physical core per fit), as a job ARRAY: element i runs lines [CHUNK i + 1, CHUNK (i + 1)] of a
# task list, one fit per line:   CATALOG ID PRIOR SEED   (blanca/runs/dust/make_dust_tasks.py and
# blanca/runs/benchmark/make_benchmark_sample.py write them). PRIOR names the prior file
# minerva_nss/prior_files/priors_<PRIOR>.toml (read_prior_file.py; e.g. production): the fit runs with
# run_fits.py --priors minerva_nss/prior_files/priors_<PRIOR>.toml and stores that prior; a PRIOR without
# its file stops the element (exit 9) before any work.
#
# Every run has a run config (minerva_nss/production_run/run_config.py, blanca/README.md "The run
# config"): one small JSON, written on the login node before submitting, that fixes the run name,
# RESULTS_ROOT, the task list (its sha256), the catalogues, the band set, the sampler and product
# settings, the prior files' content, the seed, the code commits, the emulator and the library
# versions. The job takes RUN, RESULTS_ROOT, TASKLIST and SPECTRA from it, and every fit worker runs
# with --config-used (the band set, sampler settings and products come from it). Submit with
# CONFIG_USED=<file>: the first element copies it to RESULTS_ROOT/RUN/config_used.json (atomically; the
# first copy wins), and every later start, requeue or resubmission runs under that copy (a
# resubmission needs CONFIG_USED, or RUN and RESULTS_ROOT to find the copy). A CONFIG_USED that differs from
# the run folder's copy, settings given that disagree with it, or no config at all stop the element
# (exit 9) before any work. At its start each element also checks (seconds) this node's code,
# efsps-photfit and E-FSPS commits, emulator, libraries and NSS_EMU_DTYPE, the prior files, the
# catalogues' size, rows and band columns (their sha256 once per run: the first element that passes
# leaves a stamp in .state/) and the fit workers' options against the config, and pipeline_status.py
# --prepare refuses a task list that is not the config's and results made under another config
# (or none): any of these stops the element (exit 9) before any work, and nothing is refitted.
# The fits' files are named <ID>_<PRIOR>_<BANDSET>_seed<SEED> (utils.fit_stem).
#
# Where things are written (blanca/README.md, "Where results go"):
#   - every per-fit file (json, log, _post.h5, work lists, exit codes, temporary
#     copies) and the spectra go to the node's own disk: $SLURM_SCRATCH/nss_<job>_<i>_r<restart>,
#     or /dev/shm/$USER/... (said in the .out) where $SLURM_SCRATCH is unset; never /tmp, never
#     the shared filesystem;
#   - finished fits are packed into the element's ONE shard on the shared filesystem,
#     RESULTS_ROOT/RUN/shards/<first>-<last>.tar (+ .idx.json, its index): every PACK_EVERY
#     seconds, after each pass and at the end (shards.py: append-only, one fsync per append). A
#     requeue loses at most what finished since the last pack plus the fits in flight;
#   - RESULTS_ROOT/RUN/.state/ holds the lock, the requeue and breaker counters and the failure
#     counts of fits that failed (a few small files).
#
# Each element works until every one of its fits is fitted, postprocessed, has spectra and is in
# its shard:
#   - I/O check at the start: a few create/write/fsync/rename on the node-local folder and on the
#     shared one, with a timeout. A node that fails it is recorded in .state/bad_nodes_<job>_<i>
#     and the element requeues itself with those nodes excluded.
#   - lock: the element takes RESULTS_ROOT/RUN/.state/lock_<first>-<last> (its Slurm job id; atomically, a hard link); a
#     second job for the same lines while the holder is still in squeue exits 7 at once.
#   - shared-filesystem read errors are retried; if they persist, prepare stops without dropping or
#     cutting anything and the element requeues itself (counted). A pack whose shared index no longer
#     matches the one this run started from (another job wrote it) writes nothing; the element requeues.
#   - prepare: the shard is checked (a killed append cut off, a cut-short or damaged tail found
#     by crc32: those fits are redone) and its index copied to local disk; fits finished in an
#     older run's per-file folder count as done.
#   - passes: pipeline_status.py says what is missing (on local disk) and removes the stale
#     outputs of what it schedules; fits, postprocessing reruns and spectra all run in one
#     `mpirun lb` pool of 20. The pass's fits go into a queue folder (<pass dir>/fitq, one item
#     per fit); fit "workers" (run_fits.py --worker, one lb line each) each compile once and take
#     fits from it one at a time, at most WORKER_FITS each (fewer, staggered, in the first wave),
#     until it is empty (lines that find it empty end at once; see "Chunk size" for how many lines).
#     Spectra "drains" (generate_spectra.py --queue), one after each worker line past the first wave,
#     take each galaxy whose fit has finished; at most SPEC_WIDTH compute at once (memory). Then again, until nothing is left (at most MAX_PASSES passes per
#     run of the job).
#   - every fit has its own exit code (<pass dir>/<stem>.rc), written after it ends by its worker,
#     or by the worker's lb line if the worker died during it (each worker notes in
#     <pass dir>/<worker>.claimed which fit it took); postprocessing reruns and drains write theirs
#     after their process ends. A fit is charged a failure only if it ended (exit code there, or a
#     json saying timed_out / capped / nonfinite) without its output: a worker killed (OOM, a
#     signal) charges the one fit it was on; the fits it had not taken yet stay in the queue for
#     the other workers. A fit with no exit code was killed with the whole job (preemption,
#     requeue, mpirun's death) or never taken, never a failure. lb's own exit status is printed,
#     and leftover processes of a pass are killed before the next one.
#   - no fit starts that could not finish before the time limit: a worker takes no fit later than
#     FIT_BUDGET_S before the time-limit signal (it marks the fits it would have taken skipped;
#     never a failure).
#   - circuit breaker: if most fits of a pass fail (>= BREAKER_FRAC and >= BREAKER_MIN of the fits
#     that ended and had not failed before), or every fit worker (or every spectra drain) that
#     ended failed before taking its first fit (galaxy), the node or setup is at fault: no failures
#     are recorded, a diagnosis is printed, the element requeues itself once (it may land on
#     another node); a second trip in a row stops it (exit 6).
#   - preemption: Slurm requeues the element (--requeue); on its SIGTERM the element packs what
#     is finished (at most 60 s); the next run starts from the shard.
#   - time limit: Slurm signals USR1 USR1_LEAD s before it; the element packs (at most TRAP_PACK_S)
#     and requeues itself. Every step that can touch the shared filesystem runs in the background
#     and is waited for, so the signal is acted on at once even if that step hangs; a watchdog
#     process requeues the element WATCHDOG_LEAD s before the limit if that has not happened.
#     Self-requeues (time limit, work left after MAX_PASSES, breaker, I/O check, watchdog) are
#     counted in .state/job_<arrayjob>_<i>.self_requeues and bounded by MAX_REQUEUE; preemptions
#     are not counted (SLURM_RESTART_COUNT counts both, so it is only printed).
#   - after MAX_FAILS failures of a stage the fit is given up and listed (exit 3).
#   - every write is atomic (json, _post.h5, spectra, exit codes, shard index), so a kill at any
#     moment leaves either the old file or the new one.
# After a successful `scontrol requeue` of itself the script waits for Slurm to stop it (requeue of
# a running job terminates it and puts it back to PENDING, same job id), so a requeued run has no
# exit status of its own; it only exits if the requeue failed or did not take effect.
#
# Exit status (Slurm's ExitCode of the element's last run; also in blanca/README.md):
#   0  done: every fit fitted, postprocessed, with spectra and in the shard (or BAD_INPUT: final)
#   1  setup missing before any work (no python env, no loadbalance module, no task list)
#   3  done except fits given up after MAX_FAILS failures (listed at the end of the .out)
#   4  fits done but no spectra: spectra wanted but their setup is missing (README, "Spectra inputs")
#   5  work left but not requeued: MAX_REQUEUE self-requeues used up, no scontrol, or
#      `scontrol requeue` failed or did not stop the job; resubmit the element
#   6  circuit breaker tripped twice in a row (or its requeue failed): node or setup problem,
#      no failures were recorded; see the diagnosis in the .out
#   7  another live job holds this element's lock (duplicate submission); nothing ran
#   8  pipeline_status.py itself failed (a bug or a broken environment); see the .out
#   9  malformed task-list line (its line number is in the .out), a PRIOR without its prior file,
#      the element's lines overlap another shard of the run (never change CHUNK within a run), or
#      the run config refuses: no config, a CONFIG_USED other than the run folder's copy, settings
#      that disagree with it, this node's code or environment, a catalogue, prior file, task list
#      or EXTRA option that is not the config's, or results made under another config (start a
#      new RUN or delete them); the .out says which
#   (a bash error before the first status could also give 1, 2 or 127)
#
# Settings (via --export=ALL,NAME=value,...):
#   CONFIG_USED the run config (run_config.py write; a path, relative to nss_test/ or absolute).
#              Needed at the first submission; later ones may give it again (it must be the run
#              folder's copy) or leave it out and give RUN (and RESULTS_ROOT) instead
#   TASKLIST, RUN, RESULTS_ROOT, SPECTRA   taken from the config (task list and catalogue paths
#              relative to nss_test/; RESULTS_ROOT in production /scratch/alpine/$USER/nss_results,
#              since /projects is nearly full; SPECTRA 1: spectra are part of "done"). Given as well,
#              each must agree with the config
#   CHUNK      fits per array element                       (default 20)
#   EXTRA      run_fits.py options added to the default --no-full-npz (only the json, the log
#              and _post.h5 are written, not the ~14 MB full sample file;
#              EXTRA=--full-npz undoes it: the last one given wins). An option the config fixes
#              otherwise (sampler, products) stops the element at its start (exit 9)
#   SPEC_WIDTH spectra processes computing at once, at most (default 4; memory: see --mem below)
#   WORKER_FITS fits one worker process takes at most (default 10): it compiles once for them (the
#              first LB_SLOTS workers of a pass take fewer, staggered, see "Chunk size" below)
#   SPEC_EVERY drains at the start: one per SPEC_EVERY galaxies already waiting for spectra (at
#              most SPEC_WIDTH); and one after every SPEC_EVERY postprocessing reruns (default 20)
#   LB_SLOTS   lines lb runs at once (default 20: --ntasks minus lb's own task; testing)
#   FIT_BUDGET_S time one fit may need, conservatively (default 1800 s, ~3x the slowest CPU type's
#              median fit); no fit starts later than this before the time-limit signal
#   PACK_EVERY seconds between packs while fits run       (default 600)
#   MAX_FAILS  failures of one fit's stage before giving up (default 3)
#   MAX_PASSES passes per run of the job                    (default MAX_FAILS + 1)
#   MAX_REQUEUE self-requeues per job (preemptions not counted) (default 20)
#   BREAKER_MIN, BREAKER_FRAC circuit breaker thresholds    (default 5, 0.5)
#   LOCAL_BASE node-local folder to use instead of $SLURM_SCRATCH (testing; default unset)
#   SHM_BASE   the fallback's base folder                  (testing; default /dev/shm)
#   USR1_LEAD, WATCHDOG_LEAD, TRAP_PACK_S, PACK_TIMEOUT, SHARED_TIMEOUT, PREPARE_TIMEOUT, POLL_S:
#              timeouts of the end of a run and of shared-filesystem steps (see their definitions)
#   WALLTIME_S, MIN_RUN_S: the time limit assumed when squeue cannot say (keep it = --time), and
#              the least time after the start squeue's answer must give to be believed (testing)
#   CHAOS      1: inject kills, corruption and requeues (blanca/chaos_monkey.sh), for the restart
#              test only (blanca/README.md, "Restart test"). Never in production.
# Chunk size: a fit worker takes the next fit from the queue as soon as it finishes one, so an element
# of CHUNK fits keeps its 20 cores busy until the queue runs out; the idle tail is about half a fit
# per core. Bigger chunks waste less (production uses 200).
# Spectra keep pace with the fits: lb hands out lines in order, one per free core, so a drain gets a
# core only when a line before it ends. The first wave of worker lines (one per lb slot) has staggered
# --max-fits (worker k of 20: max(1, round(WORKER_FITS k / 20)), i.e. 1, 1, 2, 2, ... 10, 10 fits
# for WORKER_FITS 10), so its workers end spread through the pass; after it, drain and worker lines
# alternate, so each worker that ends is followed by a drain (about every WORKER_FITS x fit time / 20,
# ~4 min in production). A drain that finds no galaxy waiting ends at once without starting python.
# Worker lines per pass: ceil(fits / WORKER_FITS), plus what the shorter first wave lacks,
# ceil((20 WORKER_FITS - its sum) / WORKER_FITS) (9 lines for WORKER_FITS 10), plus 20 spare.
# Submit (from /projects/$USER/nss_blanca/nss_test/blanca, after `module load slurm/blanca`):
#   sbatch --array=0-28 --export=ALL,CONFIG_USED=<the config> tasklist_layout.sbatch
# Output: RESULTS_ROOT/$RUN/config_used.json (the run's config) and RESULTS_ROOT/$RUN/shards/<first>-<last>.tar
# with, per fit, <PRIOR>/<ID>_<PRIOR>_<BANDSET>_seed<S>.json,
# .log and _post.h5 (with spectra and the stored posterior: 2000 weighted samples,
# posterior_store.py; read it with posterior_store.load_draws); a fit that was not postprocessed
# has its stored posterior in _draws.npz instead;
# `tar -xf` gives the per-file layout. The full .npz is never packed (it stays on the node).
# Check a run by hand (login node): see blanca/README.md, "Checking a run".
#
#SBATCH --account=blanca-casa
#SBATCH --partition=blanca
#SBATCH --qos=preemptable
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --constraint="epyc9354|gold5418y|5418y|milan|icelake|rome|cascadelake"
# DEFAULT (Wren, 2026-11-13): every CPU type within ~1.35x of the fastest per NSS iteration
# (STATUS.md §2.2 and §3.10): EPYC 9354, Gold 5418Y, EPYC 7413 (`milan` is only the two 7413
# nodes; the EPYC 7713 nodes carry epyc7713/epyc7713p), Gold 6342 (`icelake`, three nodes plus one
# untimed 32-core node), and EPYC 7452 (`rome`) and Gold 6230 (`cascadelake`), ~1.35x slower but
# many more nodes. `rome`/`cascadelake` also cover some untimed models (the 128- and 256-core Rome
# nodes, the non-40-core Cascade Lake nodes, which may include the Gold 6254). Gold 6130 (skylake)
# and E5-2680 v4 (broadwell), 1.7-1.85x, stay out. Only the fast types, e.g. for timing:
#   --constraint="epyc9354|gold5418y|5418y|milan|icelake"
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=21
#SBATCH --hint=nomultithread
#SBATCH --mem=40G                  # measured on Blanca (load test, job 30165525, 2026-12-07; max RSS): a spectra process 2.8 GB median / 3.2 GB max, a fit 1.40 / 1.57 GB. Worst case on paper, SPEC_WIDTH 4 spectra + 16 fits at their peaks at once: 4 x 3.2 + 16 x 1.57 = 37.8 GB (RSS counts shared pages twice; peaks rarely coincide). Each element prints the job's real peak (cgroup) at its end
#SBATCH --job-name=nss_tasklist
#SBATCH --output=%x_%A_%a.out
#SBATCH --error=%x_%A_%a.err
#SBATCH --open-mode=append         # keep every run of a requeued element in one .out (default truncates)

NSS_ROOT=${NSS_ROOT:-/projects/$USER/nss_blanca/nss_test}
export EFSPS_PARENT=${EFSPS_PARENT:-/projects/$USER/nss_blanca/efsps-photfit}
NSS_ENV=${NSS_ENV:-/projects/$USER/software/anaconda/envs/nss}
TIMEV=${TIMEV:-/usr/bin/time -v}
SCONTROL=$(command -v scontrol)          # before `module purge`, which can drop them from PATH
SQUEUE=$(command -v squeue)

if command -v module > /dev/null 2>&1; then module purge; module load loadbalance; fi
if [ ! -x "$NSS_ENV/bin/python" ]; then echo "no python in $NSS_ENV on $(hostname)"; exit 1; fi
export PATH=$NSS_ENV/bin:$PATH
export PYTHONPATH=$NSS_ROOT${PYTHONPATH:+:$PYTHONPATH}   # the run code, minerva_nss/ in NSS_ROOT (not installed)
if [ -z "$CURC_LB_BIN" ]; then echo "no loadbalance module on $(hostname)"; exit 1; fi
export SLURM_EXPORT_ENV=ALL
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# TASKLIST, RUN, RESULTS_ROOT and SPECTRA come from the run config (below)
CHUNK=${CHUNK:-20}
WOPTS="--no-full-npz${EXTRA:+ $EXTRA}"   # the fit workers' per-fit options: EXTRA adds to the default
SPEC_WIDTH=${SPEC_WIDTH:-4}
SPEC_EVERY=${SPEC_EVERY:-20}
WORKER_FITS=${WORKER_FITS:-10}
LB_SLOTS=${LB_SLOTS:-20}            # lines lb runs at once: the job's tasks minus lb's own
FIT_BUDGET_S=${FIT_BUDGET_S:-1800}
PACK_EVERY=${PACK_EVERY:-600}
MAX_FAILS=${MAX_FAILS:-3}
MAX_PASSES=${MAX_PASSES:-$((MAX_FAILS + 1))}
MAX_REQUEUE=${MAX_REQUEUE:-20}
BREAKER_MIN=${BREAKER_MIN:-5}
BREAKER_FRAC=${BREAKER_FRAC:-0.5}
# timing of the end of a run; USR1_LEAD must equal the @ of #SBATCH --signal above
USR1_LEAD=${USR1_LEAD:-600}
WATCHDOG_LEAD=${WATCHDOG_LEAD:-300}
TRAP_PACK_S=${TRAP_PACK_S:-180}     # the time-limit trap's last pack, at most
PACK_TIMEOUT=${PACK_TIMEOUT:-900}   # any other pack, at most (a hung shared filesystem)
SHARED_TIMEOUT=${SHARED_TIMEOUT:-120}   # a small operation on the shared filesystem, at most
PREPARE_TIMEOUT=${PREPARE_TIMEOUT:-1200}  # checking the shard at the start (reads it once), at most
WALLTIME_S=${WALLTIME_S:-28800}     # used only if squeue cannot say how much time is left
MIN_RUN_S=${MIN_RUN_S:-600}         # a time limit nearer than this after the start is not believed
POLL_S=${POLL_S:-5}
I=${SLURM_ARRAY_TASK_ID:?submit as an array, e.g. --array=0-28}
JOBREF=${SLURM_ARRAY_JOB_ID}_${I}       # <array id>_<task>: names this element only. Every squeue and
JOBID=${SLURM_JOB_ID:-$JOBREF}           # scontrol call uses it; never JOBID, which for the last
                                         # element equals the array id (squeue -j <it> lists the whole
                                         # array). JOBID is only this run's own mark (lock owner, kept
                                         # across requeues)
RESTART=${SLURM_RESTART_COUNT:-0}
if [ "${CHAOS:-0}" = 1 ]; then       # restart test: packs often, except in restarts 1 (only when chaos_stages.py asks) and 2 (see chaos_monkey.sh)
    PACK_EVERY=${CHAOS_PACK_EVERY:-60}; [ "$RESTART" = 2 ] && PACK_EVERY=1000000
fi
T_START=$(date +%s)
USR1_EARLY=0
trap 'USR1_EARLY=1' USR1                 # the time-limit signal before its handler is set: noted, acted on below
cd "$NSS_ROOT" || exit 1
echo "===== $(date) on $(hostname), job $JOBREF (id $JOBID), restart $RESTART"
echo "CPU: $(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2); node CPUs $(nproc --all 2>/dev/null); job allowed $(nproc 2>/dev/null)"

# ---- helpers: nothing the job shell waits on may hang it --------------------------------------
# bounded S CMD...: run CMD in the background and poll it; 124 if it still runs after S s (it is
# then killed, with every process it started, e.g. the python of a shell function, which could
# otherwise keep a lock; and never waited on: a process stuck in a file operation cannot be).
descendants() { local c; for c in $(pgrep -P "$1" 2> /dev/null); do echo "$c"; descendants "$c"; done; }
bounded() {
    local t=$1 k=0 p all
    shift
    "$@" &
    p=$!
    while kill -0 $p 2> /dev/null; do                    # polled every 0.1 s for the first second
        if [ $k -ge $((t * 10)) ]; then all=$(descendants $p); kill -KILL $p $all 2> /dev/null; return 124; fi
        if [ $k -lt 10 ]; then sleep 0.1; k=$((k + 1)); else sleep 1; k=$((k + 10)); fi
    done
    wait $p
}
shared() { bounded "$SHARED_TIMEOUT" "$@"; }          # a small operation on the shared filesystem
# bg_wait CMD...: run CMD in the background and wait for it, so a signal's trap runs at once
bg_wait() {
    local p rc
    "$@" &
    p=$!
    wait $p
    rc=$?
    while [ $rc -gt 128 ] && kill -0 $p 2> /dev/null; do wait $p; rc=$?; done
    return $rc
}

# ---- the run config: RUN, RESULTS_ROOT, TASKLIST, SPECTRA and the band set ------------------
no_config_used() {     # $1: what is missing
    echo "!! $1"
    echo "!! every run needs a run config. Write one on the login node, from $NSS_ROOT (seconds), e.g."
    echo "!!   python -m minerva_nss.production_run.run_config write --tasklist <TASKLIST> --band-set bb_mb --results-root <RESULTS_ROOT> --run <RUN> --out <RUN>_config_used.json"
    echo "!! and submit with --export=ALL,CONFIG_USED=<RUN>_config_used.json (blanca/README.md, \"The run config\")"
    echo "===== $(date) exit 9"
    exit 9
}
if [ -n "$CONFIG_USED" ]; then
    CONFIG_USED_SRC=$CONFIG_USED
elif [ -n "$RUN" ]; then            # a resubmission: the run folder's copy
    RESULTS_ROOT=${RESULTS_ROOT:-$NSS_ROOT/results}
    CONFIG_USED_SRC=$RESULTS_ROOT/$RUN/config_used.json
else
    no_config_used "no CONFIG_USED given (nor a RUN whose folder holds the run's copy)"
fi
MS=$(shared python -m minerva_nss.production_run.run_config settings --config-used "$CONFIG_USED_SRC" 2>&1); R=$?
if [ $R = 124 ]; then echo "!! could not read $CONFIG_USED_SRC within ${SHARED_TIMEOUT} s (shared filesystem); resubmit"; echo "===== $(date) exit 5"; exit 5; fi
if [ $R != 0 ]; then
    [ -n "$CONFIG_USED" ] || [ -e "$CONFIG_USED_SRC" ] || no_config_used "no CONFIG_USED given, and the run folder has no copy ($CONFIG_USED_SRC)"
    echo "$MS"
    echo "!! the config $CONFIG_USED_SRC cannot be used (see above): stopping before any work"
    echo "===== $(date) exit 9"
    exit 9
fi
mval() { printf '%s\n' "$MS" | sed -n "$1p"; }
M_RUN=$(mval 1); M_ROOT=$(mval 2); M_TASKLIST=$(mval 3); BANDSET=$(mval 4); M_SPECTRA=$(mval 5); M_SHA=$(mval 6)
DISAGREE=""
[ -z "$RUN" ] || [ "$RUN" = "$M_RUN" ] || DISAGREE="$DISAGREE RUN=$RUN (the config's $M_RUN);"
[ -z "$RESULTS_ROOT" ] || [ "${RESULTS_ROOT%/}" = "${M_ROOT%/}" ] || DISAGREE="$DISAGREE RESULTS_ROOT=$RESULTS_ROOT (the config's $M_ROOT);"
[ -z "$TASKLIST" ] || [ "$TASKLIST" = "$M_TASKLIST" ] || [ "$TASKLIST" -ef "$M_TASKLIST" ] || DISAGREE="$DISAGREE TASKLIST=$TASKLIST (the config's $M_TASKLIST);"
[ -z "$SPECTRA" ] || [ "$SPECTRA" = "$M_SPECTRA" ] || DISAGREE="$DISAGREE SPECTRA=$SPECTRA (the config's $M_SPECTRA);"
if [ -n "$DISAGREE" ]; then
    echo "!! settings given that the config $CONFIG_USED_SRC sets otherwise:$DISAGREE"
    echo "!! leave them out (the config sets them), or write a new config for a new RUN; stopping before any work"
    echo "===== $(date) exit 9"
    exit 9
fi
RUN=$M_RUN; RESULTS_ROOT=$M_ROOT; TASKLIST=$M_TASKLIST; SPECTRA=$M_SPECTRA
echo "config $CONFIG_USED_SRC: run $RUN, band set $BANDSET, sha256 $M_SHA"
[ -f "$TASKLIST" ] || { echo "no task list $TASKLIST"; exit 1; }
RES=$RESULTS_ROOT/$RUN
STATE=$RES/.state
FIRST=$((I * CHUNK + 1)); LAST=$((I * CHUNK + CHUNK))
SHARD=$(printf '%07d-%07d' $FIRST $LAST)
echo "results in $RES/shards/$SHARD.tar; lines $FIRST-$LAST of $TASKLIST"

# ---- the node-local folder ----------------------------------------------------------------
pick_local() {      # $1: base folder; 0 if a fresh element folder could be made in it
    [ -n "$1" ] && mkdir -p "$1/nss_${JOBREF}_r${RESTART}" 2> /dev/null \
        && L=$(cd "$1/nss_${JOBREF}_r${RESTART}" && pwd) && [ -w "$L" ]
}
SHM=0
L=""
if [ "${CHAOS:-0}" = 1 ] && [ "$RESTART" = "${CHAOS_NOLOCAL_RESTART:-5}" ]; then
    echo "CHAOS [restart $RESTART] the node-local folder is made unusable for this run -> expect the /dev/shm fallback"
    SLURM_SCRATCH=/nonexistent/chaos_no_local; LOCAL_BASE=
fi
if [ -n "$LOCAL_BASE" ]; then
    pick_local "$LOCAL_BASE" && echo "node-local folder: $L (LOCAL_BASE)" || echo "!! LOCAL_BASE=$LOCAL_BASE is not usable"
elif pick_local "$SLURM_SCRATCH"; then
    echo "node-local folder: $L (\$SLURM_SCRATCH)"
else
    echo "!! \$SLURM_SCRATCH=${SLURM_SCRATCH:-(unset)} is not usable"
fi
if [ -z "$L" ]; then
    SHM_BASE=${SHM_BASE:-/dev/shm}
    rm -rf "$SHM_BASE/$USER/nss_${JOBREF}_r"* 2> /dev/null    # this element's earlier runs on this node
    if pick_local "$SHM_BASE/$USER"; then
        SHM=1; echo "!! using $L instead (memory: counts against the job's --mem, 40 GB, which leaves ~2 GB above the 37.8 GB worst case for these files; removed at the end)"
    else
        L=""
    fi
fi
cleanup_local() { if [ "$SHM" = 1 ] && [ -n "$L" ]; then rm -rf "$L" 2> /dev/null; fi; }
SELFQ=job_${JOBREF}.self_requeues
BREAKS=job_${JOBREF}.breaker_trips
LOCK=$STATE/lock_${FIRST}-${LAST}
HAVE_LOCK=0
WD_PID=; PL_PID=

count() { local n; n=$(cat "$L/state/$1" 2>/dev/null); case "$n" in ''|*[!0-9]*) echo 0 ;; *) echo "$n" ;; esac; }
fetch_count() {     # $1 counter name: the shared value into the node-local mirror. A missing file is 0;
    local v         # one that cannot be read is NOT 0: the restart count (which counts every
    v=$(shared sh -c "if [ -e '$STATE/$1' ]; then cat '$STATE/$1'; else echo 0; fi" 2> /dev/null)   # requeue) stands in
    case "$v" in
        ''|*[!0-9]*) v=$RESTART
            echo "!! could not read $STATE/$1 within ${SHARED_TIMEOUT} s; counting it as $v (the restart count) so the bound holds" ;;
    esac
    echo "$v" > "$L/state/$1"
}
set_count() {       # $1 counter name, $2 value: node-local mirror, then the shared file (bounded)
    mkdir -p "$L/state"; echo "$2" > "$L/state/$1"
    shared cp "$L/state/$1" "$STATE/$1.tmp.$$" && shared mv "$STATE/$1.tmp.$$" "$STATE/$1" \
        || echo "!! could not write $STATE/$1 within ${SHARED_TIMEOUT} s (shared filesystem); counted on this node only"
}
lock_holder() {     # the job id in the lock file (empty if none); 124 if it could not be read in time.
    rm -f "$L/holder"   # Also keeps the holder's <array id>_<task> (2nd field) in $L/holder for holder_ref
    shared sh -c "awk 'NR == 1 {print \$1, \$2}' '$LOCK' > '$L/holder' 2> /dev/null; true" || return 124
    awk '{print $1}' "$L/holder" 2> /dev/null
}
holder_ref() {      # the lock holder as squeue should be asked about it: its <array id>_<task> (locks
    awk '{print ($2 ~ /^[0-9]+_[0-9]+$/) ? $2 : $1}' "$L/holder" 2> /dev/null   # with one field: the id)
}
secs_left() {       # stdin: squeue -o %L for ONE job; prints the seconds left, or fails (several lines,
    awk 'NF {n++; v = $1}                                # none, UNLIMITED, NOT_SET, INVALID, zero)
         END {
             if (n != 1 || v !~ /^([0-9]+-)?[0-9]+(:[0-9]+)?(:[0-9]+)?$/) exit 1
             d = 0
             if (v ~ /-/) { split(v, a, "-"); d = a[1]; v = a[2] }
             k = split(v, p, ":")
             s = p[k] + (k >= 2 ? 60 * p[k - 1] : 0) + (k >= 3 ? 3600 * p[k - 2] : 0) + 86400 * d
             if (s <= 0) exit 1
             print s
         }'
}
peak_mem() {        # the job's peak memory as its cgroup saw it (cgroup v2 memory.peak, v1
    local p base d f v    # memory.max_usage_in_bytes, of the job_<id> level); else sstat's MaxRSS
    p=$(awk -F: '$2 == "" || $2 ~ /(^|,)memory(,|$)/ {print $3; exit}' /proc/self/cgroup 2> /dev/null)
    if [ -n "$p" ]; then
        for base in /sys/fs/cgroup /sys/fs/cgroup/memory; do
            d=$base$p
            while [ "${#d}" -gt "${#base}" ]; do
                case "${d##*/}" in job_*)
                    for f in memory.peak memory.max_usage_in_bytes; do
                        if v=$(cat "$d/$f" 2> /dev/null) && [ -n "$v" ]; then
                            echo "memory: the job's peak $(awk -v b="$v" 'BEGIN {printf "%.2f", b / 1e9}') GB (cgroup $d/$f; --mem 40G; includes page cache)"
                            return 0
                        fi
                    done ;;
                esac
                d=${d%/*}
            done
        done
    fi
    if command -v sstat > /dev/null 2>&1 && v=$(bounded 30 sstat -n -P -j "$JOBREF.batch" -o MaxRSS 2> /dev/null) && [ -n "$v" ]; then
        echo "memory: the batch step's MaxRSS $v (sstat; the cgroup peak was not readable)"
    else
        echo "memory: the job's peak is not readable here (no cgroup memory.peak, no sstat)"
    fi
}
finish() {          # $1: exit status; the element ends for good (no requeue): give the lock back
    : > "$L/finished" 2> /dev/null
    peak_mem
    # the pack loop, with a pack it may have started after the final one (it then has nothing
    # new to pack, as nothing runs any more; killing it mid-pack is safe anyway) so that nothing
    # is printed after the exit line
    kill $WD_PID $PL_PID $( [ -n "$PL_PID" ] && descendants "$PL_PID") 2> /dev/null
    if [ "$HAVE_LOCK" = 1 ] && [ "$(lock_holder)" = "$JOBID" ]; then shared rm -f "$LOCK"; fi
    cleanup_local
    echo "===== $(date) exit $1"
    exit "$1"
}

# ---- self-requeue: on success Slurm stops this job; we wait here for that ---------------------
requeue_self() {    # $1: why; $2: nodes to exclude (optional). Returns only if NOT requeued.
    local n
    trap '' USR1                                    # one requeue at a time (no second via the trap)
    n=$(count "$SELFQ")
    if [ "$n" -ge "$MAX_REQUEUE" ]; then
        echo "!! $n self-requeues used (MAX_REQUEUE $MAX_REQUEUE); not requeueing ($1). Resubmit this element to finish it."
        return 1
    fi
    if [ -z "$SCONTROL" ]; then echo "!! no scontrol found; cannot requeue ($1). Resubmit this element."; return 1; fi
    set_count "$SELFQ" $((n + 1))
    peak_mem
    echo "requeueing $JOBREF ($1; self-requeue $((n + 1)) of at most $MAX_REQUEUE)"
    # the requeue makes Slurm send SIGTERM at once; with nodes to exclude, ignore it so the update
    # below still runs (SIGKILL follows after Slurm's KillWait)
    if [ -n "$2" ]; then trap '' TERM; fi
    if ! bounded 60 $SCONTROL requeue "$JOBREF"; then
        echo "!! scontrol requeue $JOBREF failed or hung; resubmit this element."
        return 1
    fi
    : > "$L/requeued" 2> /dev/null
    if [ -n "$2" ]; then        # accepted only while the job is pending, i.e. right after the requeue
        if bounded 30 $SCONTROL update JobId="$JOBREF" ExcNodeList="$2"; then
            echo "excluded node(s) $2 for the next run"
        else
            echo "!! could not exclude $2 (scontrol update ExcNodeList refused); the next run may land there again"
        fi
        cleanup_local                               # SIGTERM is ignored here, so on_term will not
    fi
    sleep 300 &                                     # Slurm terminates the job now
    wait $!
    echo "!! requeue of $JOBREF accepted but the job was not stopped within 5 min"
    return 1
}

# ---- I/O check: local folder, then the shared one ---------------------------------------------
IOCHECK_PY='import os, sys, time
d, n = sys.argv[1], int(sys.argv[2]); t = time.time()
for k in range(n):
    p = os.path.join(d, f".iocheck.{os.getpid()}.{k}")
    with open(p + ".tmp", "wb") as f:
        f.write(os.urandom(65536)); f.flush(); os.fsync(f.fileno())
    os.replace(p + ".tmp", p); os.remove(p)
print(f"{n} x (create, write 64 kB, fsync, rename, remove) in {time.time() - t:.2f} s")'
bad_node() {        # $1: what failed. Record this node, requeue with every recorded bad node excluded
    local h nodes
    h=$(hostname -s 2> /dev/null || hostname)
    echo "!! I/O check failed on $h: $1"
    if [ -z "$L" ]; then        # nowhere to keep a counter: requeue uncounted, away from this node
        trap '' TERM                # (the requeue's SIGTERM must not stop the exclude below)
        if [ -n "$SCONTROL" ] && bounded 60 $SCONTROL requeue "$JOBREF"; then
            echo "requeueing $JOBREF (no node-local folder on $h; not counted)"
            bounded 30 $SCONTROL update JobId="$JOBREF" ExcNodeList="$h" && echo "excluded node(s) $h for the next run" \
                || echo "!! could not exclude $h (scontrol update ExcNodeList refused); the next run may land there again"
            sleep 300 &
            wait $!
        fi
        echo "!! could not requeue away from $h; resubmit this element"
        echo "===== $(date) exit 5"
        exit 5
    fi
    nodes=$h
    shared sh -c "mkdir -p '$STATE' && echo $h >> '$STATE/bad_nodes_$JOBREF' && sort -u '$STATE/bad_nodes_$JOBREF' | paste -sd, - > '$L/bad_nodes'" \
        && nodes=$(cat "$L/bad_nodes")
    requeue_self "I/O check failed on $h" "$nodes" || finish 5
}
if [ -z "$L" ]; then bad_node "no usable node-local folder (\$SLURM_SCRATCH and /dev/shm)"; fi
mkdir -p "$L/state" "$L/res" "$L/work" "$L/spectra_logs"
if out=$(bounded 60 python -c "$IOCHECK_PY" "$L" 20 2>&1); then echo "I/O check, node-local: $out"
else bad_node "node-local folder $L: ${out:-no answer within 60 s}"; fi
shared mkdir -p "$STATE" "$RES/shards" || bad_node "cannot create $STATE within ${SHARED_TIMEOUT} s"
if out=$(shared python -c "$IOCHECK_PY" "$STATE" 3 2>&1); then echo "I/O check, shared $STATE: $out"
else bad_node "shared folder $STATE: ${out:-no answer within ${SHARED_TIMEOUT} s}"; fi
for c in "$SELFQ" "$BREAKS"; do fetch_count "$c"; done

# ---- the run folder's copy of the config: the first element puts it there (a hard link: the
# first copy wins); every later start, requeue or resubmission runs under it. This run uses its
# node-local copy $L/config_used.json (the fit workers and pipeline_status.py get it)
RUN_CONFIG_USED=$RES/config_used.json
if ! shared cp "$RUN_CONFIG_USED" "$L/config_used.json" 2> /dev/null; then
    t=$RUN_CONFIG_USED.new.$JOBID.$$
    if shared cp "$CONFIG_USED_SRC" "$t"; then
        shared ln "$t" "$RUN_CONFIG_USED" 2> /dev/null && echo "config copied to $RUN_CONFIG_USED: the run's config from now on"
        shared rm -f "$t"
    fi
    shared cp "$RUN_CONFIG_USED" "$L/config_used.json" \
        || { echo "!! could not put the config in $RUN_CONFIG_USED and read it back within ${SHARED_TIMEOUT} s"; requeue_self "shared filesystem not answering" || finish 5; }
fi
LS=$(python -m minerva_nss.production_run.run_config settings --config-used "$L/config_used.json" 2>&1)
if [ "$(printf '%s\n' "$LS" | sed -n 6p)" != "$M_SHA" ]; then
    echo "!! CONFIG_USED=$CONFIG_USED_SRC (sha256 $M_SHA) is not this run's config $RUN_CONFIG_USED ($(printf '%s\n' "$LS" | sed -n 6p | grep . || printf '%s' "$LS" | head -c 300)):"
    echo "!! a run's results all come from one config. Resubmit with the run's own config (or with RUN and RESULTS_ROOT only), or start a new RUN; nothing ran"
    finish 9
fi

# ---- one job per element: the lock ------------------------------------------------------------
job_alive() {       # $1 <array id>_<task> (or a job id): 0 if squeue lists it pending/running/requeued,
    local out k     # 1 if gone or finished, 2 if squeue keeps failing or its answer is ambiguous
    [ -n "$SQUEUE" ] || return 2
    for k in 1 2 3; do
        if out=$(bounded 60 $SQUEUE -h -j "$1" -o %T 2>&1); then
            if [ "$(printf '%s\n' "$out" | grep -c .)" -gt 1 ]; then
                echo "!! squeue -j $1 lists several jobs (an array id, from an old lock): cannot tell" >&2
                return 2
            fi
            case "$out" in
                ''|COMPLETED|CANCELLED*|FAILED|TIMEOUT|NODE_FAIL|BOOT_FAIL|DEADLINE|OUT_OF_MEMORY|SPECIAL_EXIT) return 1 ;;
                *) return 0 ;;
            esac
        fi
        case "$out" in *"nvalid job id"*) return 1 ;; esac     # left the queue long ago
        sleep 10
    done
    return 2
}
take_lock() {       # atomic: a hard link to a file that already holds this job's id (ln fails if
    local h k st mine=$LOCK.$JOBID.$$        # the lock exists, so two jobs can never both get it)
    echo "$JOBID $JOBREF $(hostname) $(date +%s)" > "$L/lock.new"
    shared cp "$L/lock.new" "$mine" \
        || { echo "!! cannot write $mine"; requeue_self "shared filesystem not answering" || finish 5; }
    for k in 1 2 3 4 5; do
        if shared ln "$mine" "$LOCK" 2> /dev/null; then shared rm -f "$mine"; HAVE_LOCK=1; return 0; fi
        h=$(lock_holder) || { echo "!! cannot read $LOCK within ${SHARED_TIMEOUT} s"; shared rm -f "$mine"
                              requeue_self "shared filesystem not answering" || finish 5; }
        if [ "$h" = "$JOBID" ]; then shared rm -f "$mine"; HAVE_LOCK=1; return 0; fi   # this job's (an earlier run)
        [ -n "$h" ] || continue                     # released meanwhile: try again
        job_alive "$(holder_ref)"
        case $? in
            0) echo "!! lines $FIRST-$LAST of $RUN are being run by job $h ($(holder_ref), still in squeue; lock $LOCK)."
               echo "!! This job ($JOBID) is a duplicate and stops without touching anything. Cancel one of them."
               shared rm -f "$mine"; cleanup_local; exit 7 ;;
            2) echo "!! cannot ask squeue whether job $h (holder of $LOCK) is alive; stopping to be safe. Resubmit later."
               shared rm -f "$mine"; cleanup_local; exit 7 ;;
        esac
        # the holder is gone: move its lock aside (rename is atomic: of two jobs doing this, one
        # gets the dead job's lock, the other finds a live one in what it moved and puts it back)
        st=$LOCK.stale.$JOBID.$$
        shared mv "$LOCK" "$st" 2> /dev/null || continue
        if [ "$(shared awk 'NR == 1 {print $1}' "$st")" = "$h" ]; then
            echo "lock $LOCK was left by job $h, which is gone: taken over"
            shared rm -f "$st"
        else
            shared ln "$st" "$LOCK" 2> /dev/null; shared rm -f "$st"
            echo "!! another job took over $LOCK at the same moment; this job ($JOBID) stops."
            shared rm -f "$mine"; cleanup_local; exit 7
        fi
    done
    echo "!! could not take $LOCK in 5 tries; this job ($JOBID) stops. Resubmit later."
    shared rm -f "$mine"; cleanup_local; exit 7
}
take_lock

# ---- every prior file this element's lines name must exist (lines counted over non-blank ones,
# as pipeline_status.py counts them)
MISSING_PRIORS=$(awk -v a="$FIRST" -v b="$LAST" 'NF { n++; if (n >= a && n <= b) print $3 }' "$TASKLIST" \
    | sort -u | while read -r P; do [ -f "minerva_nss/prior_files/priors_$P.toml" ] || echo "$P"; done | tr '\n' ' ')
if [ -n "$MISSING_PRIORS" ]; then
    echo "!! $TASKLIST lines $FIRST-$LAST name prior(s) without a file in $NSS_ROOT/minerva_nss/prior_files: $MISSING_PRIORS"
    echo "!! the third column is PRIOR = minerva_nss/prior_files/priors_<PRIOR>.toml (e.g. production); fix the task list and resubmit"
    finish 9
fi

EFSPS_ENV=${EFSPS_ENV:-/projects/$USER/software/anaconda/envs/efsps}
export EFSPS_SRC=${EFSPS_SRC:-/projects/$USER/nss_blanca/E-FSPS}
export EFSPS_LIB=${EFSPS_LIB:-/projects/$USER/nss_blanca/efsps_lib/c3k_hr-mist-afe_cc1b132_slim}
SPEC_SETUP_MISSING=0
if [ "$SPECTRA" = 1 ] && ! { [ -x "$EFSPS_ENV/bin/python" ] && [ -d "$EFSPS_SRC/efsps" ] && [ -f "$EFSPS_LIB/meta_data.pkl" ]; }; then
    echo "!! spectra wanted but setup missing: need $EFSPS_ENV/bin/python, $EFSPS_SRC/efsps and $EFSPS_LIB/meta_data.pkl; fits only"
    SPECTRA=0; SPEC_SETUP_MISSING=1
fi

# ---- the start check against the config: this node's code and environment (E-FSPS too when
# spectra are made), the prior files, the catalogues (sha256 once per run: a stamp in .state/) and
# the fit workers' options (EXTRA included). Seconds; any mismatch stops the element before any work
echo "$(date) checking this node, the prior files, the catalogues and the fit workers' options against the config"
bounded "$PREPARE_TIMEOUT" python -u -m minerva_nss.production_run.run_config check --job --config-used "$L/config_used.json" \
    --stamp "$STATE/catalogs_sha256_checked" --worker-options="$WOPTS" --spectra "$SPECTRA"; R=$?
case $R in
    0) ;;
    124) echo "!! the start check did not end within $PREPARE_TIMEOUT s (shared filesystem?)"
         requeue_self "start check hung" || finish 5 ;;
    *) echo "!! this node, the run's files or EXTRA do not match the run's config (see above): stopping before any work"
       finish 9 ;;
esac

status() {          # pipeline_status.py on this element, in job mode (node-local files)
    if [ "${CHAOS:-0}" = 1 ] && [ "$1" = --write ] && [ -f "$L/.chaos_stall" ]; then
        rm -f "$L/.chaos_stall"
        echo "CHAOS [restart $RESTART] this status scan hangs (as in a stalled file operation)"
        sleep 100000
    fi
    python -u -m minerva_nss.production_run.pipeline_status --root "$NSS_ROOT" --run "$RUN" --tasklist "$TASKLIST" \
        --results-root "$RESULTS_ROOT" --first $FIRST --last $LAST --spectra $SPECTRA \
        --max-fails $MAX_FAILS --breaker-min $BREAKER_MIN --breaker-frac $BREAKER_FRAC \
        --config-used "$L/config_used.json" --local "$L" --job-ref "$JOBREF" "$@"
}
status_failed() {   # $1: exit status of pipeline_status.py outside its documented set
    if [ "$1" = 13 ]; then echo "!! malformed task list (see above): fix it and resubmit"; finish 9; fi
    if [ "$1" = 19 ]; then
        echo "!! refused under the run's config (see above): a task list or prior file that is not the config's, or results under another config; start a new RUN or delete them. Nothing is refitted"
        finish 9
    fi
    echo "!! pipeline_status.py failed with exit $1 (a Python error or bad arguments, see above)"; finish 8
}
packer() {          # $1: s to wait for another packer of this element
    status --pack --lock-wait "$1"
}

# ---- prepare: the shard checked and its index on local disk; earlier results found ---------
chaos() { if [ "${CHAOS:-0}" = 1 ]; then NSS_ROOT=$NSS_ROOT BATCH_PID=$$ SCONTROL=$SCONTROL JOBREF=$JOBREF RES=$RES RUN=$RUN \
          L=$L WORK=$L/work RESTART=$RESTART SHARD=$SHARD bash "$NSS_ROOT/blanca/chaos_monkey.sh" "$@"; fi; }
chaos before_prepare 0
echo "$(date) preparing (shard check, earlier results)"
bounded "$PREPARE_TIMEOUT" status --prepare; R=$?
case $R in
    0) ;;
    13) status_failed 13 ;;
    124) echo "!! preparing did not finish within $PREPARE_TIMEOUT s (shared filesystem?)"
         requeue_self "prepare hung" || finish 5 ;;
    17) echo "!! the shard could not be read (shared filesystem errors, retried); nothing was dropped or cut"
        requeue_self "shared filesystem read errors at the start" || finish 5 ;;
    18) echo "!! this element's lines overlap another shard of this run (CHUNK changed within the run?): stopping, nothing ran"
        finish 9 ;;
    *) status_failed $R ;;
esac
echo "self-requeues so far: $(count "$SELFQ") of at most $MAX_REQUEUE (restart count $RESTART includes preemptions)"

# ---- the time this run has: no fit starts that could not finish before the signal ---------------
raw="" left="" END_EPOCH=""
if [ -n "$SQUEUE" ]; then
    raw=$(bounded 30 $SQUEUE -h -j "$JOBREF" -o %L 2> /dev/null)
    left=$(printf '%s\n' "$raw" | secs_left)
fi
NOW=$(date +%s)
case "$left" in ''|*[!0-9]*) ;; *) END_EPOCH=$((NOW + left)) ;; esac
if [ -z "$END_EPOCH" ] || [ "$END_EPOCH" -lt $((T_START + MIN_RUN_S)) ]; then
    echo "!! squeue -j $JOBREF gave no usable time left ('$(printf '%s' "$raw" | head -c 80 | tr '\n' ' ')'): assuming WALLTIME_S $WALLTIME_S s from the start"
    END_EPOCH=$((T_START + WALLTIME_S))
fi
LATEST_START=$((END_EPOCH - USR1_LEAD - FIT_BUDGET_S))
echo "time limit at $(date -d @$END_EPOCH 2> /dev/null || date -r $END_EPOCH); no fit starts after $(date -d @$LATEST_START 2> /dev/null || date -r $LATEST_START) (FIT_BUDGET_S $FIT_BUDGET_S)"

# ---- time limit: pack, then requeue. The shell only ever waits on background work, so this runs
# at once; the watchdog below covers the case that it does not run at all.
on_time_limit() {
    if [ "${CHAOS:-0}" = 1 ] && [ -f "$L/.chaos_ignore_usr1" ]; then
        echo "CHAOS [restart $RESTART] $(date) the time-limit signal is not acted on (as by a shell stuck in a file operation) -> expect the watchdog"
        return
    fi
    trap '' USR1
    : > "$L/trap_fired"
    echo "===== $(date) time limit near"
    bounded "$TRAP_PACK_S" packer $((TRAP_PACK_S - 10)) || echo "!! the last pack did not end within $TRAP_PACK_S s; what it had not packed is redone"
    requeue_self "time limit" || finish 5
}
trap on_time_limit USR1
if [ "$USR1_EARLY" = 1 ]; then on_time_limit; fi
on_term() {         # preemption (or scancel): pack what is finished, at most 60 s, and go
    trap '' TERM USR1
    echo "===== $(date) SIGTERM (preemption, requeue or cancel): packing what is finished (at most 60 s)"
    bounded 60 packer 5 > /dev/null 2>&1
    cleanup_local
    exit 143
}
trap on_term TERM
watchdog() {        # its own process: requeues if the shell has not, WATCHDOG_LEAD s before the limit
    trap - USR1 TERM
    case "$END_EPOCH" in ''|*[!0-9]*) END_EPOCH=0 ;; esac
    if [ "$END_EPOCH" -lt $((T_START + MIN_RUN_S)) ]; then
        echo "!! WATCHDOG not armed: the end time '$END_EPOCH' is not a time after the start; the element relies on the time-limit signal"
        return 0
    fi
    while [ "$(date +%s)" -lt $((END_EPOCH - WATCHDOG_LEAD)) ]; do sleep "$POLL_S"; done
    # the time-limit trap is packing: let it finish and requeue (until 60 s before the limit)
    while [ -f "$L/trap_fired" ] && [ ! -f "$L/requeued" ] && [ ! -f "$L/finished" ] \
          && [ "$(date +%s)" -lt $((END_EPOCH - 60)) ]; do sleep "$POLL_S"; done
    [ -f "$L/requeued" ] || [ -f "$L/finished" ] && return 0
    if [ "$(count "$SELFQ")" -ge "$MAX_REQUEUE" ]; then
        echo "!! WATCHDOG $(date): the time-limit signal was not acted on and MAX_REQUEUE is used up: the element will end as TIMEOUT; resubmit it"
        return 0
    fi
    echo "$(( $(count "$SELFQ") + 1 ))" > "$L/state/$SELFQ"
    shared cp "$L/state/$SELFQ" "$STATE/$SELFQ"
    echo "!! WATCHDOG $(date): the time-limit signal was not acted on ${WATCHDOG_LEAD} s before the limit (the job shell is stuck): requeueing $JOBREF from outside it"
    trap '' TERM                # the requeue's SIGTERM must not stop it before it has said so
    if bounded 60 $SCONTROL requeue "$JOBREF"; then
        : > "$L/requeued"
        echo "!! WATCHDOG: requeued"
    else
        echo "!! WATCHDOG $(date): scontrol requeue $JOBREF failed; the element will end as TIMEOUT"
    fi
}
watchdog & WD_PID=$!
pack_loop() {       # every PACK_EVERY s while fits run; skipped if another pack is running
    trap - USR1 TERM
    if [ "${CHAOS:-0}" = 1 ] && [ "$RESTART" = 1 ]; then   # restart test: only when chaos_stages.py asks
        while sleep 1; do
            [ -f "$L/finished" ] && return 0
            [ -f "$L/.chaos_pack_now" ] || continue
            echo "CHAOS [restart $RESTART] $(date) a pack, as chaos_stages.py asks"
            bounded "$PACK_TIMEOUT" packer 5; echo $? > "$L/.chaos_pack_rc.tmp"
            rm -f "$L/.chaos_pack_now"; mv "$L/.chaos_pack_rc.tmp" "$L/.chaos_pack_rc"
        done
    fi
    while sleep "$PACK_EVERY"; do
        [ -f "$L/finished" ] && return 0
        bounded "$PACK_TIMEOUT" packer 5 || echo "!! a pack did not end within $PACK_TIMEOUT s"
    done
}
pack_loop & PL_PID=$!

# ---- the stellar library on local disk, once per run (spectra read it at every start) --------
if [ "$SPECTRA" = 1 ]; then
    LIB=$L/lib/$(basename "$EFSPS_LIB")
    t0=$(date +%s)
    mkdir -p "$L/lib"
    if bounded 900 cp -R "$EFSPS_LIB" "$L/lib/" && [ -f "$LIB/meta_data.pkl" ]; then
        echo "stellar library copied to $LIB in $(( $(date +%s) - t0 )) s ($(du -sm "$LIB" | cut -f1) MB)"
    else
        echo "!! could not copy $EFSPS_LIB to local disk within 900 s; spectra read it from there"
        LIB=$EFSPS_LIB
    fi
fi

kill_leftovers() {  # $1: pass dir. Anything of this pass still alive after lb returned (every line,
    local p all=""  # and every worker's own command line, names the pass dir)
    for p in $(pgrep -f -- "$1/"); do all="$all $p $(descendants "$p")"; done
    [ -n "${all// /}" ] || return 0
    echo "!! $(echo $all | wc -w | tr -d ' ') leftover process(es) of this pass still running after lb ended: killing them"
    kill -KILL $all 2> /dev/null
    sleep 1
}

run_lb() {          # $1: task file (one shell command per line), 20 at a time, one core each
    local rc
    bg_wait $CURC_LB_BIN/mpirun lb "$1"
    rc=$?
    if [ $rc -ne 0 ]; then
        echo "!! mpirun lb exited $rc: only tasks that wrote their own exit code are judged; the rest were killed, not failed"
    fi
    kill_leftovers "$(dirname "$1")"
    return $rc
}

breaker() {         # the circuit breaker tripped in this pass
    local n
    n=$(count "$BREAKS"); set_count "$BREAKS" $((n + 1))
    if [ "$n" -ge 1 ]; then
        echo "!! circuit breaker tripped twice in a row (here on $(hostname)): stopping. Fix the setup or node, then resubmit."
        finish 6
    fi
    echo "!! circuit breaker: packing what is finished, then requeueing once (the next run may get another node)"
    bounded "$PACK_TIMEOUT" packer 600 > /dev/null || echo "!! the pack before the breaker requeue did not end"
    requeue_self "circuit breaker" || finish 6
}
after_record() {    # $1: exit status of --record-failures
    case $1 in
        0) [ "$(count "$BREAKS")" = 0 ] || set_count "$BREAKS" 0 ;;
        12) breaker ;;
        *) status_failed "$1" ;;
    esac
}

# a task line's exit code, written after its process ends (atomically; after a non-zero exit wait
# 2 s first, so a task killed together with the whole job never leaves one). Uses $rc.
rc_write() { echo "[ \$rc -eq 0 ] || sleep 2; echo \$rc > $1.tmp && mv $1.tmp $1"; }

# the affinity of a process; printed at the top of each worker's log, and (by the worker) of each fit's
AFF="python -u -c 'import os; a = sorted(os.sched_getaffinity(0)); c = {open(f\"/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list\").read().strip() for i in a}; print(\"affinity\", a, \"=\", len(c), \"physical core(s)\", flush=True)'"
RC=10
for PASS in $(seq 1 $MAX_PASSES); do
    if [ "$(date +%s)" -gt "$LATEST_START" ]; then
        echo "===== $(date) too close to the time limit for another fit (FIT_BUDGET_S $FIT_BUDGET_S): no more passes"
        break
    fi
    echo "===== $(date) pass $PASS"
    PD=$L/work/r${RESTART}_p${PASS}                # this pass's work lists, exit codes, queues, worker logs
    Q=$PD/queue                                    # spectra queue: one item per fitted galaxy
    FQ=$PD/fitq                                    # fit queue: one item per fit, taken by the workers
    rm -rf "$PD"; mkdir -p "$Q" "$FQ/.taken"
    echo "$PD" > "$L/current_pass"
    chaos before_pass $PASS
    t0=$(date +%s)
    bg_wait status --write "$PD/w" --stage fits --clean; RC=$?
    echo "(status: $(( $(date +%s) - t0 )) s)"
    case $RC in 0|11) break ;; 10) ;; *) status_failed $RC ;; esac
    BREAK_ALL=0
    if [ "${CHAOS:-0}" = 1 ] && [ -f "$L/.chaos_break_all" ]; then rm -f "$L/.chaos_break_all"; BREAK_ALL=1; fi
    ENQ=""
    if [ "$SPECTRA" = 1 ]; then
        while read -r P5; do S5=$(basename "$P5" _post.h5); echo "$P5" > "$Q/.$S5" && mv "$Q/.$S5" "$Q/$S5"; done < "$PD/w.spec"
    fi
    DR=0
    drain_line() {  # one spectra drain; $1: extra generate_spectra.py options
        DR=$((DR + 1))
        # its own cache and config folders on the node's disk: arviz (imported by E-FSPS) writes a
        # daily stamp file in the user cache dir with a fixed temporary name, and drains starting
        # together on a shared ~/.cache raced on it and died at import; matplotlib keeps its font
        # cache there. XDG_* is what platformdirs (arviz) uses on Linux, MPLCONFIGDIR matplotlib's.
        local C=$L/cache/$(basename "$PD").drain$DR
        local R="mkdir -p $C/mpl && XDG_CACHE_HOME=$C XDG_CONFIG_HOME=$C MPLCONFIGDIR=$C/mpl EFSPS_SIDECAR=0 EFSPS_SRC=$EFSPS_SRC EFSPS_LIB=$LIB EFSPS_PARENT=$EFSPS_PARENT $TIMEV $EFSPS_ENV/bin/python -u -m minerva_nss.products.generate_spectra --libdir $LIB --queue $Q --slots $SPEC_WIDTH --claimed $PD/drain$DR --progress $PD/drain$DR.started $1 > $L/spectra_logs/$(basename "$PD").drain$DR.log 2>&1; rc=\$?"
        # a drain that would not wait (no --wait-pass) and finds the queue empty starts no python
        # (~26 s to start): it ends at once with exit code 0, claiming nothing, as a drain with
        # nothing to do does
        [ -n "$1" ] || R="if [ -z \"\$(ls -A $Q | grep -v '^\.')\" ]; then rc=0; else $R; fi"
        echo "cd $NSS_ROOT && $R; $(rc_write "$PD/drain$DR.rc")"
    }
    # the fit queue: one item per fit of the pass, named as the fit's files <ID>_<PRIOR>_<BANDSET>_seed<SEED>
    # (from the work list's lines CATALOG ID PRIOR SEED BANDSET), holding "CATALOG ID PRIOR SEED OUTDIR",
    # written atomically (workers ignore names starting with '.'); the workers' names go to $PD/workers
    NF=0
    while read -r CAT ID PRIOR SEED BS; do
        OUT=$L/res/$PRIOR; mkdir -p "$OUT"; STEM=${ID}_${PRIOR}_${BS:+${BS}_}seed${SEED}
        echo "$CAT $ID $PRIOR $SEED $OUT" > "$FQ/.$STEM" && mv "$FQ/.$STEM" "$FQ/$STEM"
        NF=$((NF + 1))
    done < "$PD/w.fit"
    # worker lines: the first wave (one per lb slot) gets staggered --max-fits, worker k of LB_SLOTS
    # max(1, round(WORKER_FITS k / LB_SLOTS)), so that the first workers end spread through the
    # pass; every later one WORKER_FITS. How many: ceil(NF / WORKER_FITS), plus what the shorter
    # first wave lacks, ceil((LB_SLOTS WORKER_FITS - its sum) / WORKER_FITS), plus 20 spare lines (a
    # worker that dies leaves its fits to the next ones; lines that find the queue empty end at once)
    MF=(); MSUM=0
    for ((k = 1; k <= LB_SLOTS; k++)); do
        m=$(( (2 * WORKER_FITS * k + LB_SLOTS) / (2 * LB_SLOTS) )); [ $m -ge 1 ] || m=1   # rounded half up
        MF[$k]=$m; MSUM=$((MSUM + m))
    done
    NW=0
    [ $NF -gt 0 ] && NW=$(( (NF + WORKER_FITS - 1) / WORKER_FITS + (LB_SLOTS * WORKER_FITS - MSUM + WORKER_FITS - 1) / WORKER_FITS + 20 ))
    : > "$PD/workers"
    for ((k = 1; k <= NW; k++)); do echo "worker$k" >> "$PD/workers"; done
    WCMD="python -u -m minerva_nss.fit.run_fits --worker --queue $FQ --pass-dir $PD --latest-start $LATEST_START"
    [ "$SPECTRA" = 1 ] && WCMD="$WCMD --spec-queue $Q"
    worker_line() { # one fit worker, $1 its name, $2 its --max-fits. Past LATEST_START: every fit left in the queue is
        # taken and marked skipped; an empty queue: nothing to do; else the worker runs, and if it
        # ends badly the fit it was on (the last in its .claimed, if that has no exit code or skip
        # mark yet) gets the worker's exit code, after 2 s (a job-wide kill leaves none). Every line
        # ends with <name>.rc (the worker's exit code; 0 for a line that ran none); <name>.claimed
        # exists only for a line that ran its worker.
        local nm=$1 W="$WCMD --worker-id $1 --max-fits $2 --config-used $L/config_used.json $WOPTS"
        if [ $BREAK_ALL = 1 ]; then W="python -u -c \"raise SystemExit('CHAOS: simulated broken setup, every fit worker fails before taking a fit')\""; fi
        echo "cd $NSS_ROOT && if [ \$(date +%s) -gt $LATEST_START ]; then for f in $FQ/*; do [ -e \"\$f\" ] || continue; s=\${f##*/}; mv \"\$f\" $FQ/.taken/\$s 2> /dev/null && : > $PD/\$s.skip; done; rc=0; elif [ -z \"\$(ls -A $FQ | grep -v '^\.')\" ]; then rc=0; else : >> $PD/$nm.claimed; { $AFF; $TIMEV $W; } > $PD/$nm.log 2>&1; rc=\$?; if [ \$rc -ne 0 ]; then sleep 2; s=\$(tail -n 1 $PD/$nm.claimed); if [ -n \"\$s\" ] && [ ! -e $PD/\$s.rc ] && [ ! -e $PD/\$s.skip ]; then echo \$rc > $PD/\$s.rc.tmp && mv $PD/\$s.rc.tmp $PD/\$s.rc; fi; fi; fi; echo \$rc > $PD/$nm.rc.tmp && mv $PD/$nm.rc.tmp $PD/$nm.rc"
    }
    TASKS=$PD/tasks
    {
        if [ "$SPECTRA" = 1 ]; then          # galaxies already waiting for spectra: drains first
            NB=$(( ($(wc -l < "$PD/w.spec") + SPEC_EVERY - 1) / SPEC_EVERY )); [ $NB -le $SPEC_WIDTH ] || NB=$SPEC_WIDTH
            for ((k = 0; k < NB; k++)); do drain_line ""; done
        fi
        N=0                                  # a drain after every SPEC_EVERY postprocessing reruns
        while read -r CAT ID PRIOR SEED BS; do   # postprocessing reruns (short) before the workers
            OUT=$L/res/$PRIOR; STEM=${ID}_${PRIOR}_${BS:+${BS}_}seed${SEED}
            [ "$SPECTRA" = 1 ] && ENQ="[ -f $OUT/${STEM}_post.h5 ] && echo $OUT/${STEM}_post.h5 > $Q/.$STEM && mv $Q/.$STEM $Q/$STEM;"
            echo "cd $NSS_ROOT && if [ \$(date +%s) -gt $LATEST_START ]; then : > $PD/$STEM.skip; else $TIMEV python -u -m minerva_nss.products.postprocess --catalog $CAT --id $ID --npz $OUT/$STEM.npz --json $OUT/$STEM.json --out $OUT/${STEM}_post.h5 > $OUT/${STEM}_postprocess.log 2>&1; rc=\$?; $ENQ $(rc_write "$PD/$STEM.rc"); fi"
            N=$((N + 1))
            if [ "$SPECTRA" = 1 ] && [ $((N % SPEC_EVERY)) = 0 ]; then drain_line ""; fi
        done < "$PD/w.post"
        for ((k = 1; k <= NW; k++)); do     # the first wave, then drain, worker, drain, worker, ...:
            if [ $k -le $LB_SLOTS ]; then   # each time a worker ends, the next line is a drain
                worker_line "worker$k" "${MF[$k]}"
            else
                [ "$SPECTRA" = 1 ] && drain_line ""
                worker_line "worker$k" "$WORKER_FITS"
            fi
        done
        if [ "$SPECTRA" = 1 ]; then          # the last drains wait for the pass's last fits
            for ((k = 0; k < SPEC_WIDTH; k++)); do drain_line "--wait-pass $PD --wait-until $((LATEST_START + FIT_BUDGET_S))"; done
        fi
    } > "$TASKS"
    echo "$NF fits ($NW fit worker lines: the first $LB_SLOTS at most ${MF[1]}..${MF[$LB_SLOTS]} fits, the rest $WORKER_FITS), $(wc -l < "$PD/w.post" | tr -d ' ') postprocessing reruns, $(wc -l < "$PD/w.spec" | tr -d ' ') galaxies waiting for spectra; $DR spectra drains (at most $SPEC_WIDTH computing at once)"
    chaos during_pass $PASS
    run_lb "$TASKS"
    rm -f "$L/current_pass"                         # nothing of this pass runs any more
    echo "===== $(date) pass $PASS done"
    NBAD=0
    for f in "$PD"/worker*.rc; do                   # a fit worker that ended badly: say why, here
        [ -e "$f" ] || continue                     # (the first 5; the rest counted)
        rc=$(cat "$f" 2> /dev/null); [ "$rc" = 0 ] && continue
        NBAD=$((NBAD + 1)); [ $NBAD -le 5 ] || continue
        w=$(basename "$f" .rc); s=$(tail -n 1 "$PD/$w.claimed" 2> /dev/null)
        echo "!! fit $w of pass $PASS exited $rc ($( [ -n "$s" ] && echo "last fit taken: $s" || echo "before taking any fit")): $(awk '/Command (being timed|exited with)/ {exit} NF {last = $0} END {print last}' "$PD/$w.log" 2> /dev/null | cut -c1-300) (log: work/$(basename "$PD")/$w.log, packed in the shard as worker_logs/$JOBREF/$(basename "$PD").$w.log)"
    done
    [ $NBAD -le 5 ] || echo "!! ... and $((NBAD - 5)) more fit worker(s) of pass $PASS exited non-zero (their logs: work/$(basename "$PD")/worker*.log, packed under worker_logs/)"
    if [ -s "$PD/w.fit" ] || [ -s "$PD/w.post" ]; then
        bg_wait status --record-failures fits "$PD/w.fit" "$PD/w.post" --rc-dir "$PD"; after_record $?
    fi
    for f in "$PD"/drain*.rc; do                    # a drain that ended badly: say why, here
        [ -e "$f" ] || continue
        rc=$(cat "$f" 2> /dev/null); [ "$rc" = 0 ] && continue
        d=$(basename "$f" .rc)
        echo "!! spectra $d of pass $PASS exited $rc: $(awk '/Command (being timed|exited with)/ {exit} NF {last = $0} END {print last}' "$L/spectra_logs/$(basename "$PD").$d.log" 2> /dev/null | cut -c1-300) (log: spectra_logs/$(basename "$PD").$d.log, packed in the shard)"
    done
    DRAINS=$(ls "$PD" | grep -E '^drain[0-9]+$' | sed "s|^|$PD/|")
    if [ -n "$DRAINS" ]; then
        bg_wait status --record-failures spectra $DRAINS; after_record $?
    fi
    chaos after_pass $PASS
    bounded "$PACK_TIMEOUT" packer 600; R=$?
    case $R in
        0) ;;
        16) requeue_self "the shard was changed by another job" || finish 5 ;;
        *) echo "!! the pack after pass $PASS failed or did not end within $PACK_TIMEOUT s (exit $R)" ;;
    esac
done
echo "===== $(date) final pack and state:"
for k in 1 2 3; do
    bounded "$PACK_TIMEOUT" packer 600; R=$?
    [ $R = 0 ] && break
    [ $R = 16 ] && { requeue_self "the shard was changed by another job" || finish 5; }
    echo "!! final pack attempt $k failed (exit $R)"; sleep 30
done
bg_wait status; RC=$?
case $RC in
    0) if [ $SPEC_SETUP_MISSING = 1 ]; then echo "!! fits done but no spectra: spectra setup missing"; finish 4; fi
       echo "===== done: every fit fitted, postprocessed$( [ "$SPECTRA" = 1 ] && echo ', with spectra') and in $RES/shards/$SHARD.tar (BAD_INPUT fits, if any, are listed above)"
       finish 0 ;;
    11) echo "!! some fits were given up after $MAX_FAILS failures (listed above)"; finish 3 ;;
    10) echo "!! work left (not finished, or finished but not packed)"
        requeue_self "work left" || finish 5 ;;
    *) status_failed $RC ;;
esac
finish 8
