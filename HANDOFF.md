# NSS + E-FSPS for MINERVA: setup, code map, working rules

For whoever picks this up next, human or Claude. A new user starts with the user guide
[`README.md`](README.md). Then this file, then [`STATUS.md`](STATUS.md) for the current
state (settings, numbers, open and fixed issues), then
[`PRODUCTION_PLAN.md`](PRODUCTION_PLAN.md) for what is left and in what order.

The public code is on branch `nss-efsps` of `wrensuess/prospector_minerva`. Unreleased
MINERVA photometry and per-galaxy results are NOT in this public repo; they are in the
private folder `nss_private_handoff/` (`$NSS_PRIVATE`; STATUS §5).

## 1. What this is

A pure-JAX photometric SED fitter: the efsps-photfit model (Joel Leja; E-FSPS emulator, 26
free parameters) sampled with blackjax **nested slice sampling** (NSS; Yallup, Kroupa &
Handley 2026, arXiv:2601.23252). The goal is a fast, robust fitter for every MINERVA galaxy
with `use_phot = 1` on Blanca, one core per fit. It is a different model from the
production pipeline (dynesty + Parrot), so its output is a new catalogue, not a faster copy
of the old one.

## 2. Repositories and versions

| What | Where | Version used |
|---|---|---|
| this code | `wrensuess/prospector_minerva`, branch `nss-efsps`, package `minerva_nss/` at the root | |
| efsps-photfit (model, priors, emulator files) | `jrleja/efsps-photfit` (Joel's) | commit `6d5ab6d` (v0.2.1), **unmodified** |
| E-FSPS (spectra; reference for the emulator forward pass) | `efburnham/E-FSPS` (Emily's) | read-only |

**Never commit to Joel's or Emily's repos; fork them under `wrensuess` first.**

## 3. Setup on a new machine

```bash
git clone -b nss-efsps https://github.com/wrensuess/prospector_minerva.git
git clone https://github.com/jrleja/efsps-photfit.git && git -C efsps-photfit checkout 6d5ab6d
python3.11 -m venv ~/envs/nss            # a PERMANENT location: macOS deletes old files in /private/tmp
~/envs/nss/bin/pip install -r prospector_minerva/blanca/requirements_nss.txt
export EFSPS_PARENT=$PWD/efsps-photfit   # every script finds efsps-photfit (and the emulator) through this
```
`requirements_nss.txt` pins jax/jaxlib 0.10.2, **blackjax 1.7.1** (1.2.x has no
`blackjax.ns`), numpy 2.4.6, scipy 1.17.1, astropy 8.0.1, h5py 3.16.0. Python 3.11.

**Intel Mac:** pip fails (PyPI has no Intel-macOS jaxlib after 0.4.38). Use conda-forge with
the same pins:
```bash
conda create -y -p ~/envs/nss -c conda-forge --override-channels python=3.11 jax=0.10.2 jaxlib=0.10.2 blackjax=1.7.1 numpy=2.4.6 scipy=1.17.1 astropy=8.0.1 h5py=3.16.0
```

Every command runs from the repository root; nothing needs installing
(`pip install -e . --no-deps` is optional and adds the short commands of §4).

- Check the environment (seconds): `python -m minerva_nss.production_run.check_setup` must
  end `RESULT: PASS`.
- Quick numerics check (minutes), each ending `RESULT: PASS`:
  `python tests/test_tabulated_mass_prior.py`,
  `python tests/test_jax_loglike.py --n 2000 --n-fixed 200`,
  `python tests/test_jax_prior_transform.py --n 5000 --n-fixed 500`.
- A 1-second smoke fit:
  `python -m minerva_nss.fit.run_fits --catalog minerva_nss/data/uncover_test.csv --id 58858 --tag smoke --n-live 200 --num-delete 20 --max-seconds 1 --out /tmp`.
- To see the prior a fit uses:
  `python -m minerva_nss.priors.show_prior minerva_nss/prior_files/priors_production.toml`.

For MINERVA galaxies, set `NSS_PRIVATE` to the private folder and name a catalogue subset
there, e.g. `--catalog $NSS_PRIVATE/catalogs/minerva_uds_test9.fits`. The subsets are never
copied into the repository folder.

## 4. Code map

**The run code** is the package `minerva_nss/`: what a production fit, its products or a
run imports (25 Python files).

| Folder of `minerva_nss/` | What it holds |
|---|---|
| `fit/` | One fit: `run_fits.py`, `sampler.py`, `async_update.py`, `fit_engine.py`, `likelihood.py`, `mass_integrated_likelihood.py`, `jax_prior_transform.py`, `build_model.py`, `read_photometry.py`. |
| `priors/` | The code for prior files: `read_prior_file.py`, `apply_priors.py`, `mass_and_redshift_priors.py`, `show_prior.py`. |
| `prior_files/` | The 17 prior files; `priors_production.toml` is the default. |
| `products/` | What follows a fit: `postprocess.py`, `posterior_store.py`, `generate_spectra.py`, `make_catalog.py`, `reweight.py`. |
| `production_run/` | Many fits on Blanca: `nss_run.py`, `run_config.py`, `shards.py`, `pipeline_status.py`, `check_setup.py`. |
| `data/` | The four data files the run code reads. |
| top of the package | `provenance.py` and `utils.py`, the shared helpers and path constants. |

**Running it.** From the repository root a run file is a module:
`python -m minerva_nss.fit.run_fits ...`; tests and studies run as `python tests/test_x.py`.
The Blanca job scripts set `PYTHONPATH` to the bundle's root. `pip install -e . --no-deps`
adds `nss-run`, `nss-fit`, `nss-show-prior`, `nss-status`, `nss-spectra`, `nss-catalog`,
`nss-reweight` and `nss-check-setup`.

The folders at the repository root:

| Folder | What belongs in it |
|---|---|
| `minerva_nss/` | Only the run code, the prior files and the four data files. |
| `tests/` | The tests of the run code, `tests/test_data/`, and the reference fits of UNCOVER 58858 that tests read. |
| `studies/` | Validation studies and their tests, in one flat folder because they import each other. |
| `make_inputs/` | Scripts that make input files (spec-z sample, catalogue subsets, mocks, the three `.npz` tables). |
| `examples/` | Examples for the team, which need none of the run code. |
| `blanca/` | What a Blanca run needs: `README.md` (exact commands), job scripts, `make_bundle.sh`, `requirements_nss.txt`, the restart test, `rehearsal/`. |
| `blanca/runs/<run>/` | One folder per finished run: its task lists and the script that built them. |
| `legacy/` | Superseded code, kept for reference; need not run. `legacy/old_pipeline/` holds the dynesty + Parrot pipeline's files. |
| the root itself | The docs, `pyproject.toml` and `config_example.toml`. |

The private catalogue subsets (`minerva_*.fits`) are in `$NSS_PRIVATE/catalogs`, where tests
read them and `blanca/make_bundle.sh` takes them from. The Blanca bundle ships
`minerva_nss/`, `tests/`, `blanca/` and `studies/` (five tests of the run code use study
code). `git log --follow` gives a file's earlier names.

**What a person edits.** Two kinds of file, and nothing else:

| File | What it is | Written by |
|---|---|---|
| `minerva_nss/prior_files/priors_<name>.toml` | The priors of a fit. To change one, copy a file under a new name and edit the copy. `<name>` is the PRIOR of task lists and of fit names. | a person |
| `config.toml`, one per run | What the run fits and where its results go: run name, catalogue, band set, the path of the prior file, results root. Copy `config_example.toml`; `nss-run init` reads it. | a person |
| `<run folder>/task_list.txt` | One line per fit: `CATALOG ID PRIOR SEED`. | the code |
| `<run folder>/config_used.json` | The run config: the settings the run uses, with checksums of the catalogues, prior files and code. Every fit is checked against it. Never edited: an edited copy is refused, and a changed setting needs a new run name. | the code |

**The run code, file by file**

| File | Role |
|---|---|
| `fit/run_fits.py` | **The runner:** the command line, the queue worker (`--worker`, which the job scripts use) and `fit_one`, one fit as a short list of steps. `--band-set {bb,bb_mb,bb_mb_miri}`; `--priors FILE`; `--config-used FILE` takes the settings from the run config and refuses whatever differs from it. Files are named `<ID>_<PRIOR>_<BANDSET>_seed<S>` (`<id>_<tag>_<bandset>` for a one-galaxy run). The JSON stores the full prior, its sha256, the settings, a `status`, `diagnostics` (STATUS §2.1) and provenance. Defaults are the production setting (STATUS §2.1). Tests: `tests/test_fit_guards.py`, `tests/test_run_fits.py`. |
| `fit/sampler.py` | The sampling core: the prior start, the rebuilding of dropped draws from the seed, the NSS loop, posterior weights, and the fit's sampling diagnostics (insertion-rank test, slice-chain summary). Tests: `tests/test_sampler.py`. |
| `fit/async_update.py` | The slice-chain update production uses: asynchronous chains (`--strategy async`, the default) or blackjax's own (`blackjax`). Tests: `tests/test_async_update.py`, `tests/test_lockstep_wiring.py`. |
| `fit/fit_engine.py` | Compile once per worker process: an engine of compiled functions keyed on the settings and the prior; the cache of the prior draws' network outputs; the memory helpers. The docstring is the design. Tests: `tests/test_compile_once.py` (~10 min). |
| `fit/likelihood.py` | `JaxLogLike`: prior transform + w256 emulator + Gaussian likelihood, pure JAX, with the photometry as an argument padded to a fixed band count. `NSS_EMU_DTYPE=float32` runs the hidden layers in float32 (off; plan S4). |
| `fit/mass_integrated_likelihood.py` | Stellar mass integrated out of the likelihood on a mass grid, with the A_V cap applied inside the integral. Tests: `tests/test_mass_integrated_likelihood.py`. |
| `fit/jax_prior_transform.py` | JAX port of the efsps-photfit prior transform, built from the numpy model's own tables. |
| `fit/build_model.py` | `build(phot, priors=...)`: the efsps `FitModel` from a prior file. |
| `fit/read_photometry.py` | One reader for UNCOVER and MINERVA SUPER catalogues (FITS) and efsps CSV, and the band-set lists (PRODUCTION_PLAN §3). A band column in no list is refused; UVIS `f275wu` and `f336wu` are mapped; F098M and F470N are dropped. Masks fluxes < −5σ. An id on more than one row is refused. |
| `priors/read_prior_file.py` | **The prior file:** loads, checks and hashes `prior_files/priors_<name>.toml`; refuses anything it cannot honour, naming the line. The docstring lists every entry and prior kind. Rebuilds from the prior stored with a fit go through `prior_file_for_fit`. Tests: `tests/test_read_prior_file.py`. |
| `priors/apply_priors.py` | Applies a prior file to a built efsps model (efsps stays unmodified): the NSS-only prior kinds, the redshift prior, the mass priors, and the low-mass A_V cap (not renormalised at each mass; STATUS §3.5). Paths that cannot apply the cap refuse a file with it on. Tests: `tests/test_apply_priors.py`, `tests/test_dust_prior.py`. |
| `priors/mass_and_redshift_priors.py` | The tabulated mass prior (the default), the top-hat, the table for COSMOS2020 or any `flat_below`, the mass functions and dV/dz. `--mass-prior exact` is refused for every prior but the plain tabulated one. Tests: `tests/test_mass_prior_kinds.py`, `tests/test_tabulated_mass_prior.py`. |
| `priors/show_prior.py` | Shows, compares and plots a prior file: `python -m minerva_nss.priors.show_prior FILE [--diff OTHER] [--plot PNG]`. The plot shows the file's prior in grey and the one a fit uses, with the A_V cap, in red. |
| `prior_files/` | `priors_production.toml` (Leja+20 flat below 10⁹); candidates, none adopted: `priors_tophat.toml`, `priors_afe_free.toml`, `priors_leja20_*.toml`, `priors_cosmos2020*.toml`, `priors_prospector_beta.toml`; earlier settings, not for new fits: `priors_efsps_original.toml`, `priors_prod_20261113.toml`, `priors_prod_20261116.toml` (Leja+20 at every mass). Delete none. |
| `products/postprocess.py` | Run at the end of every fit: one `<name>_post.h5` (format 4; the layout is in the docstring) with percentiles from the full posterior, the stored posterior, 1,000 draws kept as rows of it, best fit, SFH, model photometry. `--regenerate FILE` rebuilds a file from its stored posterior. Tests: `tests/test_postprocess.py`. |
| `products/posterior_store.py` | The stored posterior of a fit: 2,000 weighted points in the `_post.h5`. **Every reader goes through `load_draws`** (`.percentiles`, `.pz`, `.solutions`, `.solution_table`, `.ess`, `.equal_weight_draws`); never take `np.percentile` of the file's columns. Tests: `tests/test_posterior_store.py`. |
| `products/generate_spectra.py` | Spectra (E-FSPS SpecModel) and rest-frame colours, added to the `_post.h5`: best fit and 16/50/84th percentiles on one observed-frame grid. Runs in Blanca jobs as "drains" (`--queue`) inside the fits' pool; restartable. Needs the efsps env. Tests: `tests/test_generate_spectra.py`. |
| `products/make_catalog.py` | Gathers one field's `_post.h5` files (read in place from the shards) into its release files: the SPS catalogue, `quant_`, `sfh_`, and `chains_` and `spec_` in parts of 30,000 galaxies. `--field F` picks one of the run config's catalogues, and a fit is the field's only if the task list names it for that catalogue. Resumes after a stop (`--rebuild` starts over); writes `failed_files.txt`, `refit_list.txt` (task-list lines to fit again) and `other_fits.txt`. `main(argv)` returns 0, 1 or 2 and can be called from other code. Tests: `tests/test_make_catalog.py` (~3 min). |
| `products/reweight.py` | `python -m minerva_nss.products.reweight RESULTS --prior priors_NEW.toml`: a new redshift or mass prior applied to finished fits; writes `reweight_<new>.csv` and `refit_<new>.txt` (STATUS §2.6). Tests: `tests/test_reweight.py`. |
| `production_run/nss_run.py` | **The driver** of a production run: `nss-run init CONFIG.toml` makes the run folder (task list from the catalogue's `use_phot = 1` galaxies, run config, fits per element); `submit` sends only the array elements with work left, at most 95 at once, and refuses while the run has jobs queued; `status` gives one line per element, totals and problems with reasons; `collect` calls `make_catalog.main` per field; `reweight`; `qa`. Safe to run again after any interruption. Tests: `tests/test_nss_run.py`. |
| `production_run/run_config.py` | The run config (`config_used.json`), one JSON that defines a run: `write`, `write --spot-check-of`, `check`, and `settings` / `check --job` for the job script. The docstring is the layout. Tests: `tests/test_run_config.py`. |
| `production_run/pipeline_status.py` | Where each fit of a task list stands (FIT / POST / SPEC / DONE / GAVE_UP / OTHER_CONFIG) and what still has to run; the restart logic of the job script, its packer (`--pack`) and start-up repair (`--prepare`); also the way to check a run by hand (read-only). Exits 19 on OTHER_CONFIG. Tests: `tests/test_pipeline_status.py`. |
| `production_run/shards.py` | The results file of one array element: an append-only tar and a JSON index that is the commit record. `read_fits` is the one reader of packed results. The docstring is the format. Tests: `tests/test_shard_readers.py`. |
| `production_run/check_setup.py` | Checks a new environment against `requirements_nss.txt`, efsps-photfit's commit and the emulator's md5. |
| `utils.py`, `provenance.py` | Helpers several run files share, each written once (weighted percentiles, safe writes, the fit file-name rule, the spectra's wavelength grid, paths); code and library versions, host, CPU and checksums for every product. Tests: `tests/test_utils.py`, `tests/test_refusals_and_records.py`. |

**Blanca files**

| File | Role |
|---|---|
| `blanca/tasklist_layout.sbatch` | The job array: task lines `CATALOG ID PRIOR SEED`, 20 fits per job as queue workers, spectra in the same pool, results on the node's disk and packed into one shard per element. Submitted with `CONFIG_USED=<file>` (RUN alone on a resubmission); `EXTRA` adds options. |
| `blanca/rehearsal/` | The job script run on the Mac with Slurm and `mpirun` faked: `rehearse.py` (chaos mode ~5 min; `--mode driver` ~1 min; `--mode load`, `real`, `real-chaos` ~30 min, `missing`), `lock_race.sh`, `helpers_test.sh`. |
| `blanca/chaos_monkey.sh`, `chaos_stages.py`, `check_restart_test.py`, `restart_test_tasks.txt` | The restart test with injected failures: `CHAOS=1` with `--ntasks=5`, ~1.6 h on CASA's own node. |
| `blanca/catalog_runs.sbatch`, `make_bundle.sh` | The catalogue job: one job per field of each run (`RUNS=run1+run2`, optionally `FIELDS=UDS`), 8 cores, 8 GB, 4 h; a second submission resumes. The bundle builder. |
| `blanca/runs/` | Task lists of finished runs with their builders: `benchmark/` (Z1), `convergence/`, `seed_noise/`, `stored_draws/`, `async_chains/`, `dust/`. |
| `legacy/blanca/prior_refits/` | The finished prior refits' task lists and builder; its README maps their prior names to today's files. |

**Input scripts and examples**

| File | Role |
|---|---|
| `make_inputs/dja_specz_catalog.py` | Spec-z truth: DJA v4.5 grade-3 redshifts attached to MINERVA sources by the segmentation map; every rule in the docstring. |
| `make_inputs/build_survival_table.py`, `make_restframe_filters.py`, `make_spectrum_wavelength.py` | Build the three `.npz` tables in `minerva_nss/data/`. |
| `make_inputs/make_minerva_subset.py`, `make_mocks.py` | Catalogue subsets; mocks. |
| `examples/plot_galaxy.py`, `.ipynb`, `make_notebook.py` | Plots one galaxy's spectrum, photometry, SFH and p(z) from the release files alone (numpy, h5py, astropy, matplotlib, sedpy). |

**Studies** (`studies/`; never imported by the run code)

| File | Role |
|---|---|
| `photoz_metrics.py` | The one frozen photo-z metrics script: outliers, σ_NMAD, bias, by z and magnitude. |
| `analyze_inner_steps.py`, `analyze_convergence.py`, `analyze_rhat.py`, `plot_k_compare.py` | Convergence of 20-seed runs: seed scatter, R̂, solution weights from the products' solution finder. |
| `seed_noise.py`, `analyze_seed_noise.py`, `analyze_seed_noise_rounds.py` | Seed noise on two-solution galaxies (STATUS §3.2). |
| `r11_missed_solutions.py`, `r11_fix_prototypes.py` | Narrow solutions found by only some seeds (STATUS §3.4). |
| `p1_reweight_study.py` | When re-weighting can be trusted (STATUS §2.6). |
| `prior_candidates.py`, `av_cap_normalisation.py`, `plot_av_cap_normalisation.py`, `close_pairs.py` | Candidate priors as plain densities; the A_V cap against a normalised one, with its plots; the close-pair photo-z test (STATUS §3.5). |
| `lockstep_tools.py`, `lockstep_fit.py`, `lockstep_analyze.py`, `lockstep_compare.py` | Measuring the slice chains' wasted evaluations and comparing strategies. |
| `profile_nss.py`, `diagnose_nss.py`, `prior_start_check.py`, `analyze_prior_start.py`, `compare_massmarg.py`, `select_bimodal.py`, `sim_ideal_ns.py`, `evidence_budget.py` | Profiling and diagnostics of single fits; the prior start; choosing two-solution test galaxies; a perfect nested sampler's seed scatter; why one redshift solution outweighs another. |
| `linear_mass.py`, `mass_ppf_candidates.py` | Mass coordinates that were tried and not adopted (STATUS §4, 'Parameters disagreed between seeds'). |

## 5. Working rules (Wren's)

- **One core per fit.** Judge speed single-threaded; Mac timings do not count.
- **Robustness over speed:** sampler settings are the minimum at which repeated seeds give
  the same answers; never cut settings just for speed.
- **Real galaxies out to z ≈ 11 are very important:** never trade their recovery for lower-z
  gains. Photo-z comparisons report σ_NMAD with the outlier fraction, by z bin.
- **Tests** cover a range of redshifts on real galaxies and report by z bin. Testing is
  sized to the change: fits are re-run only when a fit's result could change, and a Blanca
  run is asked for only with the reason why a Mac test cannot answer the question.
- **A change meant not to change results** gives meaningfully the same results, not bit for
  bit (PRODUCTION_PLAN §3); a near miss goes to Wren.
- **Commits:** test first; report and wait for Wren's go-ahead; messages describe the change
  in words; the three docs are updated in the same commit.
- **Docs, before asking to commit or merge:** read `STATUS.md`, `PRODUCTION_PLAN.md` and
  this file top to bottom and make them up to date, trimmed and free of repeated
  information. A change replaces text; nothing is appended as a log, and history is git's.
  STATUS holds the current state and every measured number, once; the plan holds the tasks,
  short; this file holds setup, code map, rules and pitfalls.
- **Code layout:** a new file goes in the folder for its kind and gets a row in §4;
  `minerva_nss/` takes run code only, and run code imports only run code; no absolute paths
  (a private location comes from an argument or an environment variable); one
  `test_<module>.py` per module; a task list is committed with the script that builds it;
  no photometry, results or logs in the repository folder. A change of layout is checked
  by same-seed fits before and after.
- **Run code style:** comments explain the code as it is, with no history and no plan
  labels; a function two files need is written once, in `utils.py`; plotting has its own
  file; code production no longer runs moves to `legacy/`.
- **Blanca:** Wren runs every command; give exact copy-paste commands and an expected
  duration; results come back by rsync, never `tar` on Blanca. No node type should be much
  slower for a preventable reason.
- **Storage:** bundles are never written to the home folder and are deleted after the
  copy; every run ends with a clean-up of fit files nothing pending reads, on the Mac and
  Blanca, once Wren approves the list.
- **How the work is organised:** one coordinator session and a thread session per task,
  each on its own branch. Threads do not edit the three docs: they report, and the
  coordinator merges and updates the docs.
- MIRI only in the MIRI band set; `use_phot = 0` sources are never fitted; MINERVA
  catalogues on disk are never changed.

## 6. Blanca essentials (commands in `blanca/README.md`)

- Login `ssh <curc-user>@login.rc.colorado.edu`. Code in `/projects/$USER/...`;
  `/scratch/alpine/$USER` is mounted on Blanca nodes.
- On the login node, `module load slurm/blanca` before `sbatch`/`squeue`.
- Preemptable: `--account=blanca-casa --partition=blanca --qos=preemptable --requeue`.
- **CASA's own node bgpu-casa1** (`--partition=blanca-casa --qos=blanca-casa`): 40 physical
  cores (Gold 6230), never preempted, shared with the group. Use it for matched-CPU timing
  and for jobs that are costly to lose.
- **Always `#SBATCH --hint=nomultithread`:** on hyperthreaded nodes a 21-task job otherwise
  gets 11 physical cores and fits run ~2× slower. XLA ignores its thread flags; one core
  must come from Slurm/mpirun binding.
- `--constraint=skylake` can land on Cascade Lake.
- Build the bundle with `EFSPS_PARENT=... NSS_PRIVATE=... bash blanca/make_bundle.sh`; it
  is written to `bundles/` at the top of the repository (git-ignored).
- A run is set up, submitted, checked and collected with `nss-run` (`init`, `submit`,
  `status`, `collect`); `submit` and `status` go through `srun` on bgpu-casa1. By hand: write
  the run config (`run_config write`), check it (`run_config check`), submit with
  `CONFIG_USED=<file>`.
- Inside `srun`, name the shell `/bin/bash`: plain `bash` is not found on bgpu-casa1.
- A job array of 2,000 elements is refused, one of 1,000 accepted (STATUS §5).
- Results are one shard per array element in `RESULTS_ROOT/<RUN>/shards/`
  (`RESULTS_ROOT=/scratch/alpine/$USER/nss_results`).
- Jobs ask for 40 GB (STATUS §2.2). Runs may use up to the 2,000 preemptable cores at once.
- The restart test needs fewer fit slots than fits (`--ntasks=5`, 19 task lines).

## 7. Pitfalls already hit

- `jnp.cumsum` sums in a different order from `np.cumsum`, and XLA fuses `u*cum[-1] - c0`
  into an FMA: tests judge masses at u within ~1e-9 of 1 in probability space.
- On x86 the mass-function pdf was ~80% of the likelihood time, hence the tabulated prior.
- **Fits made before `0477777` store biased draws** (STATUS §3.1): check
  `prior_start.log10_weight_fraction_dropped_discards` in an old fit's JSON.
- **Percentiles from the stored posterior are noisy** by 1–2% of the 16–84 width and can
  jump across the gap between two solutions; compare fits on the JSON's own percentiles.
- **NSS's quoted log Z error covers shrinkage only,** not imperfect mixing: judge per-galaxy
  differences against seed repeats, not one fit (STATUS §3.2).
- **A fit can miss a narrow solution** with no sign of it in that fit (STATUS §3.4).
- **A run config belongs to one run name.** A different run config for the same RUN, or
  finished fits in the run folder made under another run config or before run configs,
  stop the job (exit 9; the status tool lists them as OTHER_CONFIG). Nothing is refitted
  by itself: a changed setting, catalogue or prior file needs a new run config and a new
  RUN.
- **`priors_production.toml` changed content on 2026-12-15.** In the stage-2 and stage-3
  results `production` is `priors_prod_20261116.toml` and `leja20_flat_below_1e9` is
  today's production. Results made before run configs are told apart only by run name, so
  never reuse one; the Z1 results sit under `<RUN>/mass/`.
- **Per-fit files in the older format** (format 3, with a separate `_draws.npz`): the
  status tool redoes such a fit, `generate_spectra.py` refuses it, `make_catalog.py` lists
  it for a refit unless given `--accept-old-format`, and `posterior_store.load_draws`
  still reads it.
- An `EXTRA` option that disagrees with the run config stops the element at its start.
- Never change CHUNK within a run: shards are named by their element's first and last
  line. A new CHUNK needs a new RUN name.
- One queue item is one fit; never edit a pass's `fitq/` by hand while the pass runs.
- `squeue -j <array id>` lists the whole array, and the array's last element has the
  array's own id: ask about one element as `<array id>_<task>`.
- arviz (imported by E-FSPS) writes a stamp file under `~/.cache` at import; each spectra
  process has its own cache folder for that reason.
- macOS deletes old files in `/private/tmp`: never keep environments or results there.

## 8. Design notes for tasks not yet built

- **Fits a catalogue build lists for a refit:** `collect` reports `refit_list.txt` and does
  not requeue it. Those fits are done in their shard's index, so `submit` does not see
  them; requeuing needs a refit mark that `pipeline_status.py` and the job script honour.
- **Skipping unchanged band sets (plan S7):** `nss_run.py`'s `init` has a marked place for
  leaving out the galaxies whose band set does not change between runs.
- **Re-weighting to a likelihood setting (not built):** zero points or a damping-wing
  correction, applied by re-running the emulator on the stored points (~40 µs each).
- **Team documentation (plan P6):** columns and units; how to get p(z), solutions, draws,
  SFHs and spectra; what differs from spsv1.0 (stellar-mass table, SFR definition, best
  fit, χ², 10 SFH bins, spectra on an observed-frame grid, files in parts); whether the
  draws file keeps all 35 columns as plain floats.
