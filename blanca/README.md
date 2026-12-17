# Running NSS on Blanca

Production fits get exactly one core each, so all timing here is one physical core per fit.
Mac timings are multi-threaded (XLA used 1.75–4 cores) and can't stand in for that.

Commands below run either on the Mac or on Blanca, as each step says. On the Mac, write
your CURC user name for `<curc-user>` (in the remote paths too: `$USER` there would be the
Mac's user). On Blanca, `$USER` is your CURC user.

Layout on Blanca (next to the prospector session's `/projects/$USER/speedtest/`):
```
/projects/$USER/nss_blanca/nss_test/         code, inputs, logs/, results/ (from the bundle)
/scratch/alpine/$USER/nss_results/<RUN>/     production results (RESULTS_ROOT; /projects is nearly full):
                                             shards/ (one .tar + .idx.json per array element) and .state/
/projects/$USER/nss_blanca/efsps-photfit/    the efsps-photfit package + emulator (from the bundle)
/projects/$USER/nss_blanca/E-FSPS/           E-FSPS source, for spectra (with .git)
/projects/$USER/nss_blanca/efsps_lib/        the weights-only stellar library, for spectra
/projects/$USER/software/anaconda/envs/nss   the fits' env; prosp is never touched
/projects/$USER/software/anaconda/envs/efsps the spectra env (a clone of nss + E-FSPS's imports)
```

## Code: the bundle (Mac → Blanca, every time the code changes)

1. On the Mac, build the bundle. It prints an md5 to compare on Blanca, and records the
   commits it was built from in `nss_test/BUNDLE_INFO.txt`. `NSS_PRIVATE` names the private
   folder: the MINERVA catalogue subsets are taken from its `catalogs/` and the build lists
   them; without it the bundle has no MINERVA galaxies (it says so):
   `EFSPS_PARENT=/Users/wren/Projects/minerva/efsps-photfit NSS_PRIVATE=/Users/wren/Projects/minerva/nss_private_handoff bash /Users/wren/Projects/minerva/prospector_minerva_nss/blanca/make_bundle.sh`
2. On the Mac, copy it (Duo push), then delete it (it is rebuilt from its commit if needed;
   bundles never go in the home folder):
   `scp /Users/wren/Projects/minerva/prospector_minerva_nss/bundles/nss_blanca_bundle.tar.gz <curc-user>@login.rc.colorado.edu:/projects/<curc-user>/`
   `rm /Users/wren/Projects/minerva/prospector_minerva_nss/bundles/nss_blanca_bundle.tar.gz`
3. On Blanca (`ssh <curc-user>@login.rc.colorado.edu`), unpack, check, and delete the copied
   file. Unpacking replaces the code and keeps `results/`:
   `mkdir -p /projects/$USER/nss_blanca && cd /projects/$USER/nss_blanca && tar -xzf ../nss_blanca_bundle.tar.gz && md5sum ../nss_blanca_bundle.tar.gz && cat nss_test/BUNDLE_INFO.txt && rm ../nss_blanca_bundle.tar.gz`

## Environments (once; done: nss 2026-10-08, efsps 2026-11-16)

Installs must run on a compile node, `acompile`, which belongs to Alpine: load
`slurm/alpine` first, and `slurm/blanca` again after leaving it (before any `sbatch` or
`squeue` for Blanca). On the compile node `module load anaconda` works; the login nodes have
no anaconda module.

4. On Blanca, go to a compile node:
   `module load slurm/alpine && acompile`
5. The fits' env (`requirements_nss.txt`: jax/jaxlib 0.10.2, blackjax 1.7.1, numpy 2.4.6, ...):
   `module load anaconda && conda create -y -p /projects/$USER/software/anaconda/envs/nss python=3.11`
   `/projects/$USER/software/anaconda/envs/nss/bin/pip install -r /projects/$USER/nss_blanca/nss_test/blanca/requirements_nss.txt`
   Check: `/projects/$USER/software/anaconda/envs/nss/bin/python -c "import jax, blackjax; print(jax.__version__, blackjax.__version__)"` prints `0.10.2 1.7.1`.
6. The spectra env: a clone of the nss env plus E-FSPS's imports, with the jax/numpy pins kept
   (pip leaves them as they are):
   `module load anaconda && conda create -y -p /projects/$USER/software/anaconda/envs/efsps --clone /projects/$USER/software/anaconda/envs/nss`
   `/projects/$USER/software/anaconda/envs/efsps/bin/pip install arviz numpyro optax dill matplotlib corner dynesty nautilus-sampler jax==0.10.2 jaxlib==0.10.2 numpy==2.4.6`
   Check (after step 8 below): `/projects/$USER/software/anaconda/envs/efsps/bin/python -c "import sys; sys.path.insert(0, '/projects/$USER/nss_blanca/E-FSPS'); import efsps, jax; print('efsps ok, jax', jax.__version__)"` prints `efsps ok, jax 0.10.2` (an ArviZ FutureWarning before it is harmless).
7. Leave the compile node and switch back to Blanca:
   `exit`
   `module load slurm/blanca`

## Spectra inputs (once; done 2026-11-16)

Each `tasklist_layout.sbatch` element computes spectra (spectrum percentiles, best-fit spectrum,
rest-frame colours, added to each `_post.h5` by `generate_spectra.py`) in the same pool of 20 cores
as its fits: "drains" (`generate_spectra.py --queue`) spread through the task list take every galaxy
whose fit has finished, at most `SPEC_WIDTH` (default 4) computing at once, because one takes
~2.8 GB (measured on Blanca, load test job 30165525, 2026-12-07: max RSS 2.8 GB median, 3.2 GB
max; a fit 1.40 GB median, 1.57 GB max, when each fit was its own process). Worst case on paper,
4 spectra and 16 fits at their peaks at once: 4 x 3.2 + 16 x 1.57 = 37.8 GB, so the job asks for
`--mem=40G` (from 2026-12-07; it was 32 GB: no out-of-memory in the load test, as peaks rarely
coincide and RSS counts shared pages twice, but no margin on paper). The other option was
`SPEC_WIDTH=2` (2 x 3.2 + 18 x 1.57 = 34.7 GB, still over 32 GB on paper, and spectra twice as
slow). Each element prints the job's real peak memory as its cgroup saw it (`memory: the job's
peak ...` in the `.out`, at its end and before each self-requeue): check it after the next run,
and again after the first run with fit workers (see "Restarts and retries"), which keep their
compiled model and prior draws from one fit to the next (each fit's log ends with its peak
memory). Spectra and fit workers share the pool in task-list order (lb starts each line when a
core frees up), so spectra keep pace with the fits this way: the first 20 worker lines of a pass
take staggered numbers of fits (worker k: max(1, round(`WORKER_FITS` k / 20)), i.e. 1, 1, 2, 2,
..., 10, 10), so they end spread through the pass, and after them drain and worker lines
alternate, so a drain gets a core each time a worker ends (about every `WORKER_FITS` x fit time /
20, ~4 min in production). A drain that finds no galaxy waiting ends at once without starting
python. One Blanca core: 7.6 s per galaxy on EPYC 9354, 16.4 s on Gold 6230, plus ~26 s to
start each process (2026-11-16), paid once per drain, not per galaxy. The stellar library
(241 MB) is copied to the node's local disk once per run. It needs the efsps env (step 6) and
the two inputs below; without them the job runs the fits only, says so at the top of its `.out`
and exits 4. Override the paths with `EFSPS_ENV`, `EFSPS_SRC`, `EFSPS_LIB` in `--export`;
`SPECTRA=0` turns the step off.

8. E-FSPS source (Emily's private repo; read only, never commit to it). Keep `.git`: every
   spectrum records the E-FSPS commit (`git rev-parse` on this folder), which is `unknown`
   without it. Either on Blanca, clone it pinned to the commit the tests used (needs GitHub
   access from Blanca: an SSH key, or a read-only token at the prompt):
   `git clone git@github.com:efburnham/E-FSPS.git /projects/$USER/nss_blanca/E-FSPS && git -C /projects/$USER/nss_blanca/E-FSPS checkout fbfe4fa`
   or on the Mac, copy the Mac's checkout, `.git` included:
   `rsync -a --partial --exclude __pycache__ /Users/wren/Projects/minerva/E-FSPS/ <curc-user>@login.rc.colorado.edu:/projects/<curc-user>/nss_blanca/E-FSPS/`
   Check on Blanca: `git -C /projects/$USER/nss_blanca/E-FSPS rev-parse --short HEAD`.
9. On the Mac, the weights-only library (241 MB; made with `generate_spectra.py --make-slim`). rsync
   prints nothing when it succeeds; `-v` lists the 5 files:
   `rsync -av --partial /Users/wren/Software/efsps/c3k_hr-mist-afe_cc1b132_slim <curc-user>@login.rc.colorado.edu:/projects/<curc-user>/nss_blanca/efsps_lib/`
10. Check on Blanca that all three are there:
    `ls -d /projects/$USER/software/anaconda/envs/efsps/bin/python /projects/$USER/nss_blanca/E-FSPS/efsps /projects/$USER/nss_blanca/efsps_lib/c3k_hr-mist-afe_cc1b132_slim/meta_data.pkl`

## A production run: `nss-run`

One command sets a run up, submits it, checks it and collects it
(`minerva_nss/production_run/nss_run.py`). A person edits two files and nothing else: the run's
`config.toml` (copy `config_example.toml`, at the top of the repository and of `nss_test/`
on Blanca: run name, catalogue,
band set, prior file, results root, the code folder, and optionally `limit` or `ids_file` for a
small run) and the prior file it names, `minerva_nss/prior_files/priors_<name>.toml`. The code
writes everything else into the run folder `RESULTS_ROOT/<RUN>/`: `task_list.txt`,
`config_used.json` (the run config, below), `fits_per_element.txt`, a copy of `config.toml`,
`submitted_jobs.json`, the jobs' `.out` files in `logs/`, and the results. Nothing there is
edited by hand; a changed `config.toml` needs a new run name.

In each login shell, from the code bundle (the commands below use these three lines):
```
cd /projects/$USER/nss_blanca/nss_test && module load slurm/blanca && export EFSPS_PARENT=/projects/$USER/nss_blanca/efsps-photfit
NSS="/projects/$USER/software/anaconda/envs/nss/bin/python -m minerva_nss.production_run.nss_run"
ONCASA="srun --partition=blanca-casa --qos=blanca-casa --account=blanca-casa --time=00:15:00 --ntasks=1 --mem=4G"
```

1. **Set up** (login node, under a minute for a 230,000-galaxy field): reads the catalogue's
   `use_phot = 1` galaxies in catalogue order and writes the run folder. It prints the number of
   fits, the fits per array element (at least 200, and enough that the run needs at most 1,000
   array elements; fixed for the life of the run) and the core-hours to expect. Run again with
   the same file it changes nothing; with a changed file it refuses (`--replace` starts over,
   only while nothing is fitted). Write the config from a clean, bundled checkout:
   `$NSS init my_config.toml`
2. **Submit** (seconds): finds the elements with work left from the shards (a fit to fit,
   postprocess or give spectra; a damaged or missing shard) and submits only those, as one array
   of `tasklist_layout.sbatch` named `nss_<RUN>`, at most 95 elements (1,995 cores) at once. It
   refuses while any job of the run is queued or running, and while the run is refused under
   its config. Safe to run again after anything: an outage, a cancelled run, a submit that was
   interrupted. `--dry-run` prints the `sbatch` command; `--retry-given-up` tries again the fits
   given up after 3 failures (their history is kept in `.state/`):
   `$ONCASA $NSS submit /scratch/alpine/$USER/nss_results/<RUN>`
3. **Check** (about 10 s for 230,000 fits): one line per array element (its fits done, to do,
   given up and made under another config; its latest job's state, exit code with its meaning
   and run time; the last `!!` line of its `.out`; a damaged shard), the totals, then the
   problems with their reasons, and what to do next. `--brief` shows only the elements with
   something to say. Exit 0 every fit finished, 10 work left, 11 nothing left to run but fits
   given up or something refused:
   `$ONCASA $NSS status /scratch/alpine/$USER/nss_results/<RUN> --brief`
4. **Collect** (1–1.5 h and under 3 GB for a 230,000-fit field with 8 workers, estimated from
   the Mac): the release catalogue of each field with `make_catalog.py`, into
   `<RUN>/catalog/<catalogue>_seed<S>/`, resumable. It refuses while fits are left or jobs queued
   (`--partial` builds from what is finished). It prints how many fits the builder lists for a
   refit (`refit_list.txt`):
   `sbatch --partition=blanca-casa --qos=blanca-casa --account=blanca-casa --time=04:00:00 --ntasks=1 --cpus-per-task=8 --mem=8G --output=/scratch/alpine/$USER/nss_results/<RUN>/logs/collect_%j.out --wrap "$NSS collect /scratch/alpine/$USER/nss_results/<RUN> --workers 8"`
5. **Re-weight** to another prior (not timed at field scale yet; it reads every stored
   posterior once): `<RUN>/reweight/reweight_<name>.csv` and the refit list `refit_<name>.txt`:
   `sbatch --partition=blanca-casa --qos=blanca-casa --account=blanca-casa --time=08:00:00 --ntasks=1 --mem=8G --output=/scratch/alpine/$USER/nss_results/<RUN>/logs/reweight_%j.out --wrap "$NSS reweight /scratch/alpine/$USER/nss_results/<RUN> --prior minerva_nss/prior_files/priors_<name>.toml"`
6. **Report** (seconds; `--verify` reads every packed file: minutes): counts by state, shard
   sizes, each element's last job state, everything refused or given up, and the catalogues
   built, written to `<RUN>/qa_report.txt`:
   `$ONCASA $NSS qa /scratch/alpine/$USER/nss_results/<RUN>`

The 1% second-seed spot check is its own run: a `config.toml` with only
`spot_check_of = "/scratch/alpine/$USER/nss_results/<RUN>"` and `code_folder` (optionally
`run`, and `num_inner_steps` under `[sampler]`); everything else comes from the main run.

## Jobs (on the Blanca login node, from `/projects/$USER/nss_blanca/nss_test/blanca`)

First, in each new login shell (and after `acompile`): `module load slurm/blanca` (so
`sbatch` goes to Blanca, not Alpine). The job scripts don't load it; inside a job it only
gives an Lmod error.

11. **Production-style runs: `tasklist_layout.sbatch`** (a production run submits it with
    `nss-run`, above; by hand as follows), a job array over a task list
    (`CATALOG ID PRIOR SEED` per line; PRIOR names the prior file `minerva_nss/prior_files/priors_<PRIOR>.toml`), 20 fits
    and spectra at a time per node, 8 h per run; each element retries and requeues until its
    fits are done (see "Restarts and retries"). The fits are run by fit workers
    (`minerva_nss.fit.run_fits --worker`): one process per core compiles once and takes fits from the pass's
    queue one after another, at most `WORKER_FITS` (default 10) each (the first 20 of a pass
    fewer, staggered: see "Spectra inputs"). Settings and defaults are
    at the top of the script. Every per-fit file is written to the node's own disk; finished fits are packed into
    the element's one shard, `RESULTS_ROOT/<RUN>/shards/<first>-<last>.tar` (with its index
    `.idx.json`; see "Where results go"). The default `RESULTS_ROOT` is `nss_test/results` (so
    older runs are found where they are), but production runs must set it to scratch, since
    `/projects` has ~27 GB free. Task-list and catalogue paths stay relative to `nss_test/`.
    Every run needs its config first (see "The run config" below). E.g. 1052 fits, 100 per
    element, from `nss_test/` (the config, seconds), then from `nss_test/blanca` (the array):
    `mkdir -p /scratch/alpine/$USER/nss_results && python -m minerva_nss.production_run.run_config write --tasklist blanca/runs/benchmark/pp_specz1k_tasks.txt --band-set bb_mb --results-root /scratch/alpine/$USER/nss_results --run specz1k_pp --out blanca/specz1k_pp_config_used.json`
    `cd blanca && sbatch --array=0-10 --export=ALL,CONFIG_USED=blanca/specz1k_pp_config_used.json,CHUNK=100 tasklist_layout.sbatch`
    Submit each element once: a second job for the same lines while the first is still in
    `squeue` (running, pending or requeued) stops at once with exit 7 (see "Exit status").
12. **Catalogues after the arrays: `catalog_runs.sbatch`**, with a dependency on them (it
    reports every fit's state with `pipeline_status.py`, then builds each field's release
    files from the run's config, reading the shards in place); pass the arrays'
    `RESULTS_ROOT` and the run name; `FIELDS=UDS` builds one field (one job per field):
    `sbatch --dependency=afterany:<arrayjob> --export=ALL,RESULTS_ROOT=/scratch/alpine/$USER/nss_results,RUNS=specz1k_pp catalog_runs.sbatch`
    A resubmitted or requeued job keeps the parts already written. A run made before
    run configs is given as `RUNS=<run>:<task list>`.
13. Other checks:
    - the one-core profile (`profile_nss.sbatch`) and 20 seeds of one galaxy in the production
      layout (`fullfit_layout.sbatch`) are superseded: the scripts are in `legacy/blanca/`
      since 2026-12-10, are not in the bundle and are not kept running;
    - the binding check: `sbatch --hint=nomultithread check_binding.sbatch`.

Check jobs with `squeue -u $USER -o "%.12i %.20j %.9T %.10M %R"`. Slurm's `.out`/`.err` files
land in the submit directory (`nss_test/blanca/`); the fits' logs and outputs are in the shards,
`RESULTS_ROOT/<RUN>/shards/` (default `nss_test/results/<RUN>/shards/`); runs made before
shards have them as files in `RESULTS_ROOT/<RUN>/<PRIOR>/`.

## The run config

Every run of `tasklist_layout.sbatch` has a config: one small JSON
(`minerva_nss/production_run/run_config.py`) that fixes what the run is, so that every fit of
it is made the same way and can be checked against it. It holds the run name and
`RESULTS_ROOT`, the task list (its sha256 and line count), each catalogue (sha256, size, rows,
the band columns fitted, dropped and left out, the selection `use_phot` = 1), the band set
(`bb`, `bb_mb` or `bb_mb_miri`), the sampler and product settings, each prior file's content and
hash, the seed (the same for every galaxy of the run), the code commits (this repository,
efsps-photfit, E-FSPS via `$EFSPS_SRC`), the emulator's md5 and the library versions. Its own
sha256 (of these values) names it.

- Write it on the login node from `nss_test/`, from a clean checkout (seconds, plus ~1-2 s per
  catalogue for its sha256): every task-list id must be in its catalogue with `use_phot` = 1 and
  every line at one seed. Defaults: band set `bb_mb`, the production sampler, 2,000 stored draws,
  no full `.npz`, postprocessing and spectra; other settings are options of `write`
  (`--n-live`, `--num-delete`, `--full-npz`, ...; `--help` lists them):
  `python -m minerva_nss.production_run.run_config write --tasklist <TASKLIST> --band-set bb_mb --results-root /scratch/alpine/$USER/nss_results --run <RUN> --out blanca/<RUN>_config_used.json`
- Check it, and later the run's results, on a compute node (seconds; the catalogues' sha256 and
  every task-list id are read): this node's code and libraries, the prior files, the task list,
  the catalogues and the selection, and every finished fit in `RESULTS_ROOT/<RUN>` (shard index
  entries and per-file jsons), which must all be made under this config. It ends `RESULT: PASS`
  or `RESULT: FAIL` with the reasons:
  `cd /projects/$USER/nss_blanca/nss_test && srun --partition=blanca-casa --qos=blanca-casa --account=blanca-casa --time=00:10:00 --ntasks=1 --mem=4G /projects/$USER/software/anaconda/envs/nss/bin/python -m minerva_nss.production_run.run_config check --config-used blanca/<RUN>_config_used.json`
- Submit with `CONFIG_USED=<the config>`. RUN, RESULTS_ROOT, TASKLIST and SPECTRA come from it
  (given as well, they must agree, else exit 9). The first element copies it to
  `RESULTS_ROOT/<RUN>/config_used.json` (the first copy wins); every later start, requeue or
  resubmission runs under that copy, so a resubmission needs `CONFIG_USED` again or just `RUN`
  (and `RESULTS_ROOT`). A `CONFIG_USED` that differs from the run folder's copy stops the element
  (exit 9) and nothing is refitted: a run's results all come from one config, so a new
  config needs a new RUN. A job without any config stops with exit 9 and says how to write one.
- At its start each element checks, in seconds, this node's code, efsps-photfit and E-FSPS
  commits, emulator, libraries and `NSS_EMU_DTYPE`, the prior files, the catalogues' size, rows
  and band columns (their sha256 only once per run: the first element that passes leaves the
  stamp `.state/catalogs_sha256_checked`), and the fit workers' options: `EXTRA` adds to the
  default `--no-full-npz` (`EXTRA=--full-npz` undoes it), and an option the config fixes
  otherwise (`--n-live`, `--save-draws`, ...) stops the element. Then `pipeline_status.py
  --prepare` refuses a task list that is not the config's and fits made under another config
  (or none, or with another prior file or band set): state `OTHER_CONFIG`. Any of these stops
  the element with exit 9 before any work, and nothing is refitted.
- Each fit worker runs with `--config-used` (band set, sampler and products from it) and records
  the config's sha256 in the fit's json and in its shard index entry. The fits' files are
  named `<ID>_<PRIOR>_<BANDSET>_seed<S>`; runs made before run configs keep their names
  `<ID>_<PRIOR>_seed<S>` and are read as before.
- The 1% second-seed spot check is its own run, with its own config (seed 1, run
  `<RUN>_seed1`) and task list (the galaxies `run_config` picks):
  `python -m minerva_nss.production_run.run_config write --spot-check-of blanca/<RUN>_config_used.json --tasklist-out blanca/<RUN>_seed1_tasks.txt --out blanca/<RUN>_seed1_config_used.json`

## Where results go (tasklist_layout.sbatch)

- While an element runs, every per-fit file (json, log, `_post.h5`, work lists,
  exit codes, the fit queue, the fit workers' own logs, temporary copies) and the spectra are on
  the node's own disk, `$SLURM_SCRATCH/nss_<arrayjob>_<i>_r<restart>`. Where `$SLURM_SCRATCH` is unset or unusable it
  uses `/dev/shm/$USER/...` (memory: it counts against the job's 40 GB; with the 37.8 GB worst
  case on paper that leaves ~2 GB, while an element's files there are ~0.25 GB of stellar library
  plus ~1 MB per fit, so it fits; an element should not live there long) and says so with a `!!`
  line in the `.out`; never `/tmp`, never the shared filesystem. If neither works, or the I/O
  check at the start (a few create/write/fsync/rename, with a timeout) fails, the node is
  recorded in `.state/bad_nodes_<arrayjob>_<i>` and the element requeues itself with it excluded.
- One file per element on the shared filesystem: `RESULTS_ROOT/<RUN>/shards/<first>-<last>.tar`,
  an ordinary uncompressed tar of its finished fits (members `<PRIOR>/<ID>_<PRIOR>_<BANDSET>_seed<S>.json`,
  `.log`, `_post.h5`, and `_draws.npz` for a fit that was not postprocessed; `tar -xf` gives the
  per-file layout), and its index
  `<first>-<last>.idx.json` (which fits are in it, their state, where each member's bytes are and
  their crc32). One packer appends to it every `PACK_EVERY` (600) s, after each pass and at the
  end: one fsync per append, then the index is replaced atomically. The tar is append-only, so a
  pack killed half way leaves only junk after the committed length, which the next pack cuts
  off; the index never names bytes that are not on disk. A fit is packed once fitted (spectra
  or not) and again when its spectra are added; the index keeps the newer entry. Logs of fits
  given up go in as `failed_logs/<arrayjob>_<i>/`, spectra logs as `spectra_logs/`, the fit
  workers' own logs (`work/<pass>/worker<k>.log` on the node: what each worker took, one line per
  fit with its exit code, status, time, engine reused or compiled, peak memory; packed once the
  worker's line has ended) as `worker_logs/<arrayjob>_<i>/<pass>.worker<k>.log`. Each fit's own
  log stays `<PRIOR>/<stem>.log`.
- A requeue (preemption, time limit) loses only what finished since the last pack and the fits
  in flight; the next run reads its own shard's index and redoes the rest.
- `RESULTS_ROOT/<RUN>/config_used.json`: the run's config (see "The run config").
- `RESULTS_ROOT/<RUN>/.state/`: the element's lock, its requeue and breaker counters, failure
  counts (`<stem>.json`), bad nodes and the catalogues' checked stamp: a few small files.
- Why a tar and a JSON index (not HDF5 or zip): appending never rewrites what is there (HDF5
  rewrites its metadata in place, so a kill mid-write can damage earlier fits; zip rewrites its
  central directory at the end of the file), the standard library writes and reads it, `tar`
  opens it anywhere, and members (whole `_post.h5` files) are read in place by offset.

## Bring results back to the Mac

From the Mac, with rsync (one Duo push; resumes with `--partial`). Never run `tar` on Blanca
(the shards already are tars: copy them as they are). One run's shards and catalogues:
`rsync -av --partial --include='shards/***' --include='catalog/***' --exclude='*' <curc-user>@login.rc.colorado.edu:/scratch/alpine/<curc-user>/nss_results/<RUN>/ /Users/wren/Projects/minerva/nss_private_handoff/results/<RUN>/`
On the Mac, read them in place (`pipeline_status.py`, `make_catalog.py --indir`), or unpack
one element's fits into the per-file layout:
`cd /Users/wren/Projects/minerva/nss_private_handoff/results/<RUN> && tar -xf shards/<first>-<last>.tar`
A run made before shards (per-file layout; never copy the full per-fit `*_seed<S>.npz` files,
~14 MB each):
`rsync -av --partial --prune-empty-dirs --include='*/' --include='*.json' --include='*.log' --include='*_post.h5' --include='*_draws.npz' --include='catalog/***' --exclude='*' <curc-user>@login.rc.colorado.edu:/projects/<curc-user>/nss_blanca/nss_test/results/<RUN> /Users/wren/Projects/minerva/nss_private_handoff/results/`
The job `.out` files:
`rsync -av --partial '<curc-user>@login.rc.colorado.edu:/projects/<curc-user>/nss_blanca/nss_test/blanca/nss_tasklist_<jobid>_*.out' /Users/wren/Projects/minerva/nss_private_handoff/results/blanca/`
Results stay in the private folder (MINERVA results never go in this public repo).

## Clean up when a run is done

Disk is short on the Mac and on `/projects`, and `/scratch/alpine` is purged 90 days after
creation. When a run's numbers are recorded (STATUS) and nothing pending reads its fits:

1. List what is kept (and what reads it) and what goes, with sizes; Wren approves the list.
2. On Blanca, delete the run and its job output:
   `rm -rf /scratch/alpine/$USER/nss_results/<RUN>`
   `rm /projects/$USER/nss_blanca/nss_test/blanca/nss_tasklist_<jobid>_*.out`
3. On the Mac, delete the run's fit files (shards, unpacked fits), keeping reports, plots,
   logs and summary tables:
   `rm -rf /Users/wren/Projects/minerva/nss_private_handoff/results/<RUN>/shards`

A run that later work compares against (a benchmark, a reference refit) is kept and named in
STATUS §5.

## What to look at

- Profile header: ONE physical core, i.e. 1 CPU, or 2 hyperthreads of one core on a
  hyperthreaded node. Otherwise there's a WARNING and the timings are not one-core.
- Baseline wall time for 60 iterations. Times ~306/60, that's the one-core sampling time
  of a full fit. The Mac (multi-threaded) took 139 s for 60 iterations.
- `fix_twopoint` and `fix_tables`: the speed-up on one core. `logZ` must equal the
  baseline's, which shows the trajectory stayed identical.
- CPU/wall ≈ 1.00 on nodes without hyperthreading; up to ~2 on hyperthreaded ones.
- Full-fit job: the first line of each `results/blanca_layout_<job>/seed*.log` must say
  `1 physical core(s)`. The `.out` ends with a table of logZ, z, logM, wall, RSS and CPU%
  per fit, plus the logZ scatter across the 20 seeds.
- Task-list job: the first line of each fit's log (in the shard: `tar -xOf shards/<shard>.tar
  <PRIOR>/<stem>.log | head -1`) must say `1 physical core(s)` (the worker that ran it prints its
  affinity there); the `.out` ends with the element's final state (`pipeline_status: DONE n,
  ...`, `===== done` and `===== <date> exit 0`). Each `pack:` line gives the read, write, fsync
  and index times of an append; each fit's log gives the postprocessing's compute, write, fsync
  and rename times and ends with the fit's peak memory (`[worker] peak memory this fit`), each
  spectra log the same times per galaxy; each worker's log (`worker_logs/`) one line per fit.

## Why Slurm, not XLA_FLAGS

XLA sizes its CPU thread pool from the process's CPU affinity. The flags usually used to
cap it, `--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1`, are ignored by
jax 0.6.1 and 0.10.2 (tested 2026-10-08). The prospector session measured on Blanca
(OpenMPI 4.1.1):
- nodes without hyperthreading: `mpirun lb` binds each task to one core (in
  `tasklist_layout.sbatch` a task is a fit worker, which runs its fits one after another on that
  core, a postprocessing rerun or a spectra drain);
- hyperthreaded nodes (Xeon Gold 6130): 21 tasks get 11 physical cores and fits aren't
  bound (~2× slower) unless the job sets `#SBATCH --hint=nomultithread`. All jobs here do.

## Restarts and retries (tasklist_layout.sbatch)

An element keeps working until every fit of its lines is fitted, postprocessed, has spectra
and is in its shard. A packed fit is done from its shard index entry (it was checked before it
was packed); any other fit's state is read from its files on the node's disk only
(`pipeline_status.py`): a fitted json (written
last and atomically by `run_fits.py`; `"status": "ok"`, or a `logZ` and no `timed_out` in files
from before the status key), a valid `_post.h5` of the current format whose logZ matches the
json (every dataset's last element read, shapes checked against the fit summary inside it, so a
cut-short or zero-filled file that still opens is caught), spectra in it. A file that exists but
cannot be read is read again a few times, then treated as damaged and listed as `DAMAGED`; so
is one that makes the HDF5 library hang (each look inside a `_post.h5` runs in a child process
killed after 60 s; a zero-filled tail hung h5py in a test) or crash.
- One job per element: the element holds `RESULTS_ROOT/<RUN>/.state/lock_<first>-<last>` (its
  job id), taken atomically (a hard link: of two jobs starting at the same moment exactly one
  gets it, however slow the filesystem). A second job for the same lines exits 7 while the
  holder is still in `squeue` (pending, running or requeued); a lock left by a job that is gone
  is taken over (moved aside first, so of two jobs doing this only one succeeds).
- A pack writes only if the shard is as this run last left it (appends and length in its index);
  if another job changed it, nothing is written and the element requeues itself.
- At the start of each run the shard is checked: junk after its committed length (a pack killed
  mid-append) is cut off, members are checked against their crc32 (a damaged or cut-short tail
  is found even if the tar still opens; those fits are redone, or, for a fit packed again with
  its spectra, its earlier intact copy is used), a lost index is rebuilt from the tar (past any
  zeroed stretch). The file is never cut below a member that is kept. A read error is retried
  (3 times over ~8 s); if it persists nothing is dropped or cut: the element requeues itself
  (counted) and tries again. Another shard of the run overlapping the element's lines (CHUNK
  changed within the run) stops it with exit 9 before anything is done. Fits finished in an older run's per-file folder count as done; a fit packed before its
  spectra is brought back to the node's disk to get them.
- Before each pass the status removes stale temporary files and the old json, `_post.h5`,
  `.npz` and `_draws.npz` of every fit it schedules for a refit (the old log is kept as
  `.log.prev<k>`), so a fit killed half way can never leave an old json next to a new `_post.h5`.
- Fit workers: each pass writes one queue item per fit to its work folder (`fitq/`), and the task
  list has ceil(fits / `WORKER_FITS`) worker lines, plus what the shorter first wave lacks (9
  for `WORKER_FITS` 10, see "Spectra inputs"), plus 20 spare ones (they find the queue empty and
  end at once, or take over the fits of a worker that died). A worker takes one fit at a time
  (an atomic rename; noted in `worker<k>.claimed`), fits it, and writes that fit's exit code
  (`<stem>.rc` in the pass's work folder); an exception in a fit is that fit's failure only, and
  the worker goes on. If the worker itself dies (out of memory, a signal), its line writes the
  worker's exit code for the fit it was on: that fit is charged one failure; the fits it had not
  taken stay in the queue for the other workers. Postprocessing reruns and spectra drains write
  their exit codes after their process ends. A fit counts as failed only if it ended without its
  output (exit code there and still undone, or a json with status `timed_out`, `capped` or
  `nonfinite`); a fit with no exit code was killed with the whole job (preemption, requeue,
  `mpirun` dying) or never taken from the queue, which never counts. A worker that ends badly is
  named in the `.out` (`!! fit worker<k> of pass <n> exited <code> (...)`: its last line). The
  `mpirun lb` exit status is printed, and processes of a pass still alive after it are killed.
- Spectra: `generate_spectra.py --progress` records each galaxy as it starts; when a spectra process
  ends badly, only the galaxy it was working on and any it finished without spectra are
  charged; galaxies it never reached are not. A spectra process that ends badly is named in the
  element's `.out` (`!! spectra drain<k> of pass <n> exited <code>: <its last error line>`). Each
  one keeps its caches (`XDG_CACHE_HOME`, `XDG_CONFIG_HOME`, `MPLCONFIGDIR`) in its own folder on
  the node's disk, never in `~/.cache`: arviz, imported by E-FSPS, writes a daily stamp file
  there under a fixed temporary name, and drains starting together raced on it and died at
  import (load test 2026-12-07, 8 drains; their galaxies were done by the next ones).
- Circuit breaker: if at least `BREAKER_MIN` (5) and at least `BREAKER_FRAC` (50%) of the fits
  of a pass that ended (counting only fits that had not failed before) failed, or every fit worker
  that ended failed before taking its first fit (e.g. a broken env: an import error), or every
  spectra process failed before its first galaxy, the node or setup is at fault: no failures are
  recorded, the `.out` shows `!! CIRCUIT BREAKER` with the first error lines of the logs, and the
  element requeues itself once (it may land on another node). A second trip in a row stops it
  (exit 6): fix the setup (missing catalogue, broken env, full disk) and resubmit.
- `"status": "bad_input"` (the id is not in its catalogue or is on more than one row, no usable band): `BAD_INPUT`, final,
  never retried or counted, listed with its reason; it does not make the element fail. Delete
  that json to retry it (e.g. after fixing the catalogue).
- Preempted: Slurm requeues it (`--requeue`); on its SIGTERM the element packs what is finished
  (at most 60 s), and the next run continues from the shard.
- Time limit (8 h): no fit starts later than `FIT_BUDGET_S` (1800 s, ~3x the slowest CPU type's
  median fit; a setting) before the time-limit signal: a worker checks before each fit and marks
  the fit skipped instead (as does a worker line that starts that late, for every fit left in the
  queue; a postprocessing rerun line skips itself), never a failure. Slurm signals USR1 10 min before the limit; the element packs (at most
  `TRAP_PACK_S`, 180 s) and requeues itself. The job shell never waits on anything but
  background work (every step that can touch the shared filesystem runs in the background or
  with a timeout), so it acts on the signal at once even if a status scan or pack hangs; and a
  separate watchdog process requeues the element 5 min before the limit if that has not
  happened (a shell stuck anyway), so the element ends REQUEUED, not TIMEOUT. The time left is asked of
  `squeue -j <array id>_<task>` (this element only: the last element's own job id is the array's
  id, and `squeue -j <array id>` lists the whole array, which once made element 99 of the load
  test requeue itself at once); an answer that is not one plain time (several lines, `UNLIMITED`,
  `INVALID`, none) is not used: the element assumes `WALLTIME_S` (8 h) from its start and says
  so with `!!`, and the watchdog never acts on an end time that is not after the start. The element's own
  requeues (time limit, watchdog, work left after `MAX_PASSES`, circuit breaker, a failed I/O
  check) are counted in `.state/job_<arrayjob>_<i>.self_requeues` and bounded by `MAX_REQUEUE`
  (20); preemptions are not counted (`SLURM_RESTART_COUNT` counts both). A resubmission starts a
  new count. After `scontrol requeue` of itself the script waits for Slurm to stop it; a
  requeued job restarts after ~2 min.
- Killed or crashed mid-write: every write is atomic (temporary file, fsync, rename; the shard
  append-only with its index replaced last), so a file is either complete or absent.
- A fit's own postprocessing failed: `run_fits.py` kept the full `.npz`, and the element reruns
  `postprocess.py` on it (which then records the rerun in the json).
- A real failure is counted in `RESULTS_ROOT/<RUN>/.state/<stem>.json` (with the last error
  lines of its log); after `MAX_FAILS` (3) the fit is given up, listed at the end of the `.out`,
  its logs packed under `failed_logs/`, and the element exits 3. Fix the cause, delete that
  `.state` file and resubmit the element.
- A task-list line without exactly `CATALOG ID PRIOR SEED`, or a PRIOR without its `minerva_nss/prior_files/priors_<PRIOR>.toml`, stops the element with exit 9 and
  the line number in the `.out`; so does anything the run config refuses (see "The run
  config"; the `.out` says which).
- The `.out` is appended across restarts (`--open-mode=append`); each run starts with
  `===== <date> on <node>, job <id>_<i> (id <jobid>), restart <n>` and an element that ends
  for good ends with `===== <date> exit <code>`.

### Exit status of an element

| Exit | Meaning | What to do |
|---|---|---|
| 0 | done: every fit fitted, postprocessed, with spectra and in the shard (`BAD_INPUT` fits are listed, final) | nothing |
| 1 | setup missing before any work (env, loadbalance module, task list) | fix, resubmit |
| 3 | done except fits given up after `MAX_FAILS` failures (listed) | fix, delete their `.state` files, resubmit |
| 4 | fits done, no spectra: spectra setup missing | see "Spectra inputs", resubmit |
| 5 | work left, not requeued (`MAX_REQUEUE` self-requeues used, no `scontrol`, the requeue failed, or no usable node-local folder and no requeue) | resubmit the element |
| 6 | circuit breaker tripped twice in a row (or its requeue failed); nothing was charged | read the diagnosis, fix node/setup, resubmit |
| 7 | another live job holds this element's lock (duplicate submission); nothing touched | none, or cancel the other job |
| 8 | `pipeline_status.py` itself failed (Python error or bad arguments) | read the `.out`; a bug |
| 9 | malformed task-list line (line number in the `.out`), a PRIOR without its file, the element's lines overlap another shard of the run (CHUNK changed), or the run config refuses (no config, a `CONFIG_USED` other than the run folder's copy, settings that disagree with it, this node's code or environment, a catalogue, prior file, task list or `EXTRA` option that is not the config's, results made under another config) | fix the task list, or resubmit with the run's CHUNK; for the config, what the `.out` says (a new config needs a new RUN) |

A requeued run has no exit status of its own: `scontrol requeue` of a running job puts it back
to PENDING under the same job id and Slurm stops the running script (Slurm docs: `scontrol
requeue` "Requeue a running, suspended or finished Slurm batch job into pending state"; the
Blanca restart test of 2026-11-16 showed it restarting under the same id). The script never
exits on its own after a successful requeue; it waits up to 5 min to be stopped and only then
exits 5. `sacct -j <jobid> --duplicates -o JobID,State,ExitCode` lists each run; requeued runs
show `REQUEUED`. (A bash error before the first status could give 1, 2 or 127.)
`pipeline_status.py`'s own codes (0 done, 10 work left, 11 given up, 12 circuit breaker, 13
malformed task list, 14 a pack failed, 15 a pack skipped while another runs, 16 a pack refused
because another job changed the shard, 17 prepare stopped by read errors that persisted, 18
prepare refused overlapping shards, 19 refused under the run config: an unusable config, a
task list or prior file that is not the config's, another config in the run folder, or fits in
state `OTHER_CONFIG`) avoid Python's 1 (uncaught exception) and 2 (usage error).

Catch-up by hand (normally unnecessary): `make_catalog.py` writes `missing_spectra.txt`
for galaxies without spectra; resubmitting their elements does them (the only way for fits in
shards, listed as `<shard>.tar:<member>`), or, for a run made before shards, run in a job:
`EFSPS_SRC=/projects/$USER/nss_blanca/E-FSPS EFSPS_PARENT=/projects/$USER/nss_blanca/efsps-photfit PYTHONPATH=/projects/$USER/nss_blanca/nss_test /projects/$USER/software/anaconda/envs/efsps/bin/python -m minerva_nss.products.generate_spectra --libdir /projects/$USER/nss_blanca/efsps_lib/c3k_hr-mist-afe_cc1b132_slim --list missing_spectra.txt`

## Checking a run

On a compute node, not the login node (CURC: no heavy file work there): `srun` on CASA's node,
~10 s plus the wait for a slot. Every fit of the task list, or `--first/--last` for one
element's lines; `--list` prints each fit's state and why; `--results-root` if the run was
submitted with `RESULTS_ROOT`. It uses the run folder's `config_used.json` (or `--config-used M`); a run
made before run configs has none and is read as before:
`cd /projects/$USER/nss_blanca/nss_test && srun --partition=blanca-casa --qos=blanca-casa --account=blanca-casa --time=00:10:00 --ntasks=1 --mem=4G /projects/$USER/software/anaconda/envs/nss/bin/python -m minerva_nss.production_run.pipeline_status --root . --run <RUN> --tasklist <TASKLIST> --results-root /scratch/alpine/$USER/nss_results`
It prints `DONE n, FIT n, POST n, SPEC n, BAD_INPUT n, GAVE_UP n` (and `OTHER_CONFIG n` under a
config) and how many are in how many shards, then any `DAMAGED` shard or fit, `BAD_INPUT`,
`OTHER_CONFIG` and `GAVE UP` fits with their reasons, and exits 19 if the config refuses
anything (see "The run config"). Fits
finished but not packed yet show as `FIT` (they are on a node's disk). It reads one index per
shard (and stats its tar), so it takes seconds: 230,000 fits in 1,150 shards in 3.5 s on the
Mac (`tests/test_pipeline_status.py`, 2026-12-07). `--verify` also reads every packed member and
checks its crc32 (reads all the data: minutes for a large run). It is read-only and safe to
run while jobs of the run are running: it removes, renames and records nothing. Only the job
script cleans (`--clean`, on the node's own files, while it holds the element's lock); never
pass `--clean`, `--prepare` or `--pack` by hand. For runs made before shards each results
folder is listed once (one folder of 200,000 files, 2026-11-17 on the Mac: an element's 200
fits 0.9 s; each `_post.h5` checked adds ~30 ms).

## Restart test (CHAOS=1)

Proves that an element ends with everything done and packed, and that only real failures are
charged, although it is interrupted every way it can be. `blanca/chaos_monkey.sh` (only with
`CHAOS=1`) injects the faults; the stages that act on fit workers, the shard and local files are
in `blanca/chaos_stages.py`. Every stage waits for events (a claim, fits finished, a drain
starting a galaxy), never for a time, so it acts the same whether fits take 3 s or 20 min and
whether they end together or spread out. It sees the workers only through the worker interface
(the pass's queue folder, each worker's `<worker>.claimed`, the exit codes, the worker
processes), and its one tool is freezing: a worker is stopped (SIGSTOP) the moment it has
claimed a fit, so that fit is certainly in flight (claimed, no exit code) until the worker is let
go or killed. By restart:
- 0: every fit worker of a pass fails before taking a fit, as with a broken setup (expect the
  circuit breaker: no failures, one requeue).
- 1: a preemption between two packs. Nothing is packed until the monkey asks, and the pass is
  held open. Two fits are frozen in flight as they are claimed; once 5 others have finished, one
  pack (the job script's own) takes every finished fit but the 2 seen finishing last, and the
  monkey requeues. Expect: packed fits never redone; the fits in flight and the 2 left unpacked
  without failures (the SIGTERM handler's pack takes those 2, or they are refitted).
- 2: at the start, junk written after the shard's committed length (a pack killed mid-append:
  cut off) and half of one packed `_post.h5` zeroed inside the tar (found by crc32, redone).
  Pass 1: every claim is held and let go so that exactly 5 fits finish first; then a worker that
  has finished a fit of this pass, held on its next claim, is SIGKILLed while fits still wait in
  the queue (expect: that fit one counted failure, refitted; the fits it finished before: no
  failure, kept; the queued fits taken by other workers, no failures); the first fit claimed
  after that is frozen and, once the queue is empty, `mpirun lb` is SIGKILLed (the fits in flight:
  killed, no failures). After pass 1, finished fits are damaged on the node's disk: a truncated
  json, a deleted `_post.h5` with and without its full `.npz` (the first: a postprocessing
  rerun), stale temporary files, a `_post.h5` cut to 70% and padded with zeros. Pass 2 (held
  open): a hung worker (frozen on its first claim, never let go), a spectra drain SIGKILLed the
  moment it starts a galaxy (at most that galaxy charged one spectra failure), and once every
  other fit of the pass has ended, the time-limit signal (pack, requeue; the hung worker's fit
  killed with the job, no failure).
- 3: the status scan hangs and the time-limit signal arrives (the trap must act at once:
  REQUEUED, not TIMEOUT).
- 4: the status scan hangs and the signal is not acted on (the watchdog must requeue 5 min
  before the limit: this run lasts until then, hence the short `--time`).
- 5: no usable `$SLURM_SCRATCH` (the `/dev/shm` fallback); then everything must finish.

With `CHAOS=1` the element packs every 60 s (`CHAOS_PACK_EVERY`; in restart 1 only when the
monkey asks, in restart 2 only after passes). A stage that cannot act (e.g. too few fits)
prints a `!! CHAOS ... gave up` line, lets the element go on, and `check_restart_test.py` then
fails with that reason. Restart 2 pass 1 needs fits waiting in the queue while workers come and
go, so the test runs with fewer lb slots than fits: `--ntasks=5` and `LB_SLOTS=4` (4 fit lines
at once, as in the Mac rehearsal; with 20 slots every fit is claimed in the first second and no
worker ever takes a second one, and the stage gives up). The task list
`blanca/restart_test_tasks.txt` has 19 spec-z galaxies (`use_phot` = 1; a config refuses an
id that is not in its catalogue, so `BAD_INPUT` is exercised by the fake rehearsal, not here);
restart 1 needs 7 of them, restart 2 pass 1 about 10 (5 to finish, one held per worker, one
left in the queue). `CHUNK=19`, one element. Fits with 200 live points and the full `.npz`
kept, so the postprocessing rerun is exercised: both are in the config (`--n-live 200
--num-delete 20 --full-npz`) and in `EXTRA` (`--full-npz` undoes the default `--no-full-npz`).
`FIT_BUDGET_S=600` (~3x a 200-live-point
fit), `--time=01:00:00`: no fit starts later than 40 min into a run, and restart 2 runs about 8
rounds of 4 fits before the monkey's time-limit signal. A missing catalogue (every fit of a pass
failing inside its worker: the breaker's other branch) is not part of this job; it is checked on
the Mac with the real fitter (see below). A full disk is not injected.

Expected on CASA's own node (bgpu-casa1, never preempted, so the only requeues are the test's),
with ~3 min fits: restart 0 ~3 min, 1 ~10 min, 2 ~25-30 min, 3 ~2 min, 4 ~55 min (the watchdog),
5 ~5-10 min, plus ~1-2 min of queue after each of the 5 requeues: ~1.75-2 h in all (job 30189730:
1 h 36 min). A node change
at a requeue is fine (each stage uses only its own run's node-local files). A real preemption (or
node failure) during the test is not: that run ends without the test's own requeue, and every
later stage runs one restart late. `check_restart_test.py` detects it (check 0a) and fails; rerun
from scratch. So use `blanca-casa`, as below, not the preemptable partition. From
`nss_test/blanca`, after `module load slurm/blanca`:
`rm -rf /scratch/alpine/$USER/nss_results/restart_test && cd .. && /projects/$USER/software/anaconda/envs/nss/bin/python -m minerva_nss.production_run.run_config write --tasklist blanca/restart_test_tasks.txt --band-set bb_mb --results-root /scratch/alpine/$USER/nss_results --run restart_test --n-live 200 --num-delete 20 --full-npz --out blanca/restart_test_config_used.json && cd blanca`
`sbatch --array=0 --partition=blanca-casa --qos=blanca-casa --account=blanca-casa --ntasks=5 --mem=20G --time=01:00:00 --export=ALL,CONFIG_USED=blanca/restart_test_config_used.json,CHUNK=19,LB_SLOTS=4,EXTRA="--full-npz",CHAOS=1,FIT_BUDGET_S=600 tasklist_layout.sbatch`
When `squeue` no longer lists it:
`cd .. && srun --partition=blanca-casa --qos=blanca-casa --account=blanca-casa --time=00:10:00 --ntasks=1 --mem=4G /projects/$USER/software/anaconda/envs/nss/bin/python blanca/check_restart_test.py --root . --run restart_test --tasklist blanca/restart_test_tasks.txt --results-root /scratch/alpine/$USER/nss_results --expect-bad-input 0 --out blanca/nss_tasklist_<jobid>_0.out`
It must end `RESULT: PASS`. A run that did not go as designed ends `RESULT: FAIL (the test did
not run as designed: ...)` with the reason above it: rerun it. History: the per-file version
passed on Blanca 2026-11-16 (job 29641695, bgpu-casa1, 18/18, ~35 min); the shard version ran on
Blanca 2026-12-07 on the preemptable partition (job 30166994) and its restart 1 never acted
because its fits finished together, which led to the event-driven stages; this worker version
passed the Mac rehearsal below on 2026-12-08, with fake fits and with the real fitter and spectra,
and passed on Blanca the same day (job 30189730, bgpu-casa1, 72 checks, 1 h 36 min; one fit
failure recorded, the fit whose worker was killed, then refitted; 19 DONE + 1 BAD_INPUT). The
pure-logic cases (every
damaged-file state, json statuses, failure attribution, circuit breaker, exit codes, the shard
file killed mid-append, cut short, zero-filled or without its index, a requeue between two
packs, the spectra drains, the fit workers (a worker dying charges only its fit; every worker
failing before its first fit trips the breaker; their logs packed), the status of a 230,000-fit
run) are in `tests/test_pipeline_status.py`,
which runs anywhere (~1 min), with the shard under read errors (retried; if they persist nothing
dropped or cut), zeroed blocks, a re-packed fit's damaged copy, a second writer, overlapping
shards and a 720,000-line task list. The lock under a race (8 jobs at once, a stale lock, a slow
filesystem): `bash blanca/rehearsal/lock_race.sh` (~20 s); the job script's `bounded` (kills
everything it started) and requeue counter (an unreadable one never resets the bound):
`bash blanca/rehearsal/helpers_test.sh` (~2 s).

**Local rehearsal** (the Mac, ~4 min): the real job script, `pipeline_status.py`, `shards.py` and
the spectra queue, with Slurm (`scontrol`, `squeue`, USR1, SIGTERM then SIGKILL on a requeue),
`mpirun lb`, the fits (the fit workers too) and the spectra computation faked
(`blanca/rehearsal/`). Six elements of their own at once, each with the BAD_INPUT id first like
the real task list and 4 lb slots like the Blanca run: two play the whole sequence above with 20
lines, one with every fit taking the same 8 s and `WORKER_FITS=10` (the fits restart 1 lets run
end in the same second) and one with fits of 3-6 s and `WORKER_FITS=4` (workers come and go;
plus a duplicate submission, exit 7), each with, here only, a run with no usable node-local
folder at all (requeued away from the node, uncounted) before the `/dev/shm` one; both must pass
`check_restart_test.py`. Four must make it fail, and say why: 4 fits (too few for restart 1), 9
fits (too few for restart 2), 20 lb slots for 20 lines (restart 2 pass 1 cannot act), and a real
preemption of restart 1:
`cd /Users/wren/Projects/minerva/prospector_minerva_nss && /Users/wren/envs/nss/bin/python blanca/rehearsal/rehearse.py --work /private/tmp/nss_rehearsal`
It must end `REHEARSAL RESULT: PASS`. With the real fitter and spectra (only Slurm and
loadbalance faked; the private catalogues must sit at the top of the code folder the job runs
in, which the repository does not hold: run it from an unpacked bundle's `nss_test/`, which has them; and `--efsps-env ~/envs/efsps --efsps-src
<E-FSPS> --efsps-lib <slim library> --efsps-parent <efsps-photfit>`): `--mode real-chaos
--tasklist blanca/restart_test_tasks.txt --extra "--full-npz" --config-options "--n-live 200 --num-delete 20 --full-npz"` plays the
whole restart test (33 min on the Mac; PASS 2026-12-08, every stage acted on the real workers); `--mode missing --tasklist blanca/restart_test_tasks.txt`
has 6 fits name a catalogue that is not there and 2 good ones: every fit of the missing one fails
inside its worker, which goes on to its next fit; the breaker trips twice (no failure recorded),
the good fits are packed, exit 6 (~7 min). `--mode load -n 8 -k 12` runs 8 elements at once
without chaos; `--mode real --tasklist T` runs real fits (real fit workers) and spectra.

## Load test (100 elements: enough to fill the 2,000-core preemptable limit)

Checks the shared filesystem at scale: 100 elements packing into their shards at once, the
status by hand of the whole run, the pack timings. 2,000 quick fits (the first 2,000 of the
1052 spec-z galaxies with seeds 0 and 1, production prior, 200 live points), 20 per element, so
100 elements of 21 cores each (20 fits and the task master), i.e. 2,100 cores: about 95 run at once under the 2,000-core limit and the last few start as others end. Measured 2026-12-07 (job 30165525): each element 4-10 min once it has its node (median 6.5),
the whole test 36 min; results in "Second run" below and in STATUS §2.5. The shards: ~0.9 MB per fit with spectra, ~2 GB in all. Every command with `<curc-user>` runs on the Mac, the others on
Blanca (`module load slurm/blanca` first).

1. Mac, the bundle (~1 min) and its copy (~1 min, Duo push):
   `EFSPS_PARENT=/Users/wren/Projects/minerva/efsps-photfit NSS_PRIVATE=/Users/wren/Projects/minerva/nss_private_handoff bash /Users/wren/Projects/minerva/prospector_minerva_nss/blanca/make_bundle.sh`
   `scp /Users/wren/Projects/minerva/prospector_minerva_nss/bundles/nss_blanca_bundle.tar.gz <curc-user>@login.rc.colorado.edu:/projects/<curc-user>/ && rm /Users/wren/Projects/minerva/prospector_minerva_nss/bundles/nss_blanca_bundle.tar.gz`
2. Blanca, unpack (~1 min) and make the task list (seconds):
   `mkdir -p /projects/$USER/nss_blanca && cd /projects/$USER/nss_blanca && tar -xzf ../nss_blanca_bundle.tar.gz && md5sum ../nss_blanca_bundle.tar.gz && cat nss_test/BUNDLE_INFO.txt && rm ../nss_blanca_bundle.tar.gz`
   `cd /projects/$USER/nss_blanca/nss_test/blanca && { awk 'NF {$3 = "production"; $4 = 0; print}' runs/benchmark/pp_specz1k_tasks.txt; awk 'NF {$3 = "production"; $4 = 1; print}' runs/benchmark/pp_specz1k_tasks.txt; } | head -2000 > load_test_tasks.txt && wc -l load_test_tasks.txt`
   (must say 2000: elements 0-99.)
3. Blanca, submit (seconds):
   `mkdir -p /scratch/alpine/$USER/nss_results && sbatch --array=0-99 --export=ALL,TASKLIST=blanca/load_test_tasks.txt,RUN=load_test,CHUNK=20,EXTRA="--no-full-npz --n-live 200 --num-delete 20",RESULTS_ROOT=/scratch/alpine/$USER/nss_results tasklist_layout.sbatch`
   EXTRA holds spaces but no comma, so `--export` keeps it whole.
   (Run before run configs. To repeat it now, each seed is its own run with its own config
   ("The run config" above): seeds 0 and 1 are two task lists, two `run_config write`, two
   submissions with `CONFIG_USED=`.)
4. Blanca, while it runs and at the end: the queue (seconds), the status by hand (~10 s plus
   the wait for a slot; prints how long it took), the element states (seconds) and the slowest
   packs (seconds):
   `squeue -u $USER -o "%.16i %.9T %.10M %R" | head -20; squeue -u $USER -h | wc -l`
   `cd /projects/$USER/nss_blanca/nss_test && time srun --partition=blanca-casa --qos=blanca-casa --account=blanca-casa --time=00:10:00 --ntasks=1 --mem=4G /projects/$USER/software/anaconda/envs/nss/bin/python -m minerva_nss.production_run.pipeline_status --root . --run load_test --tasklist blanca/load_test_tasks.txt --results-root /scratch/alpine/$USER/nss_results`
   `sacct -j <jobid> --duplicates -X -n -o State,ExitCode | sort | uniq -c`
   `grep -h '^pack: [0-9]' blanca/nss_tasklist_<jobid>_*.out | sed -E 's/.*write ([0-9.]+) s, fsync ([0-9.]+) s, index ([0-9.]+) s, total ([0-9.]+) s.*/\4 total, \1 write, \2 fsync, \3 index/' | sort -n | tail -5`
   `grep -l '!! using\|I/O check failed\|WATCHDOG\|did not end within\|!! spectra drain\|no usable time left' blanca/nss_tasklist_<jobid>_*.out`
   `grep -h 'prepare: shard' blanca/nss_tasklist_<jobid>_*.out | awk '{print $(NF-1), $0}' | sort -n | tail -3`
   Expect: in the end `DONE 2000` (or failures listed), every element `COMPLETED 0:0` (plus
   `REQUEUED` runs), the slowest pack a few seconds, the status by hand under ~30 s, and the
   last grep but one empty (or each hit explained in its `.out`).

   To measure in the load test (things left as they are until measured):
   - prepare re-reads and crc-checks the whole shard at every start of an element (every
     requeue): its time is the `prepare: shard ... <s> s` line (last grep above); a few seconds
     for a 20-fit shard is fine, minutes would need a lighter check of the older members.
   - never change CHUNK within a run: an element whose lines overlap another shard of the run
     refuses to start (exit 9, "Never change CHUNK within a run" in its `.out`); a new CHUNK
     needs a new RUN name.
5. Mac, the shards and the `.out` files back (~5-10 min for ~2 GB, Duo push each):
   `rsync -av --partial --include='shards/***' --exclude='*' <curc-user>@login.rc.colorado.edu:/scratch/alpine/<curc-user>/nss_results/load_test/ /Users/wren/Projects/minerva/nss_private_handoff/results/load_test/`
   `rsync -av --partial '<curc-user>@login.rc.colorado.edu:/projects/<curc-user>/nss_blanca/nss_test/blanca/nss_tasklist_<jobid>_*.out' /Users/wren/Projects/minerva/nss_private_handoff/results/load_test/blanca/`


## Second run (production-length fits: sustained load, the three fixes, memory)

The load test's fits were short, so few elements packed at the same moment and no packed file
grew past ~20 MB. This run repeats it with the production sampler settings (no `--n-live`),
from a bundle built after the three fixes (the time limit of the last element, the spectra
cache folders, 40 GB). Same 2,000 task lines, a NEW run name (`load_test2`): with the old name
every fit would count as done and nothing would run. Measured (job 30166511): ~8 min per fit, each element 11.8 min
median once it has its node (max 30.7), 32 min in all with nodes free; ~2.1 GB of shards.

1. Mac, a new bundle and its copy (~2 min, Duo push): the two commands of step 1 above.
2. Blanca, unpack and make the task list (~1 min): the two commands of step 2 above.
3. Blanca, submit (seconds):
   `module load slurm/blanca && cd /projects/$USER/nss_blanca/nss_test/blanca && sbatch --array=0-99 --export=ALL,TASKLIST=blanca/load_test_tasks.txt,RUN=load_test2,CHUNK=20,EXTRA="--no-full-npz",RESULTS_ROOT=/scratch/alpine/$USER/nss_results tasklist_layout.sbatch`
4. Blanca, checks: as step 4 above with `--run load_test2`, plus the memory each element was
   charged and the last element's time limit (seconds each):
   `grep -h "memory: the job's peak" blanca/nss_tasklist_<jobid>_*.out | sort | uniq -c | sort -k1,1nr | head`
   `grep -h "time limit at\|WATCHDOG" blanca/nss_tasklist_<jobid>_99.out`
   Expect `DONE 2000`, every peak under 40 GB, a real date after "time limit at" and no WATCHDOG line.
5. Mac, results back (~5-10 min, Duo push each): the two commands of step 5 above with
   `load_test2` in place of `load_test` (both paths).

**Measured 2026-12-07 (job 30166511):** 2,000 of 2,000 fits ok with spectra, every element
exit 0, no warning line in any log; whole run 32 min (up to 57 elements at once), one element
11.8 min median (max 30.7); postprocessing 2.7 s per fit median; one pack 1.0 s median (max
4.3); the last element had a real time limit and was not requeued; no spectra process crashed;
job memory peak 26.6 GB median, 28.6 max of the 40 GB; 3 elements really preempted, requeued
by Slurm and finished (nothing had been packed yet). Details: STATUS §2.5 and §4, "The load test's three problems".
