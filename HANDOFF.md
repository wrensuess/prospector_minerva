# NSS + E-FSPS for MINERVA: startup, status, next steps

Handoff guide (2026-11-09; pointers and code map updated 2026-12-14) for whoever picks this up
next, human or Claude. **A new user starts with the user guide [`README.md`](README.md)**
(draft, 2026-12-07: what the code does, how to fit a galaxy, the prior file, running on
Blanca). Then read this file (setup, code map, working rules), then
[`STATUS.md`](STATUS.md) for the current state of the NSS fitter (settings and numbers, open
issues, fixed issues), then [`PRODUCTION_PLAN.md`](PRODUCTION_PLAN.md) for what
is left before and during production, in order, and every decision. **Sections 5 and 6 below are the state and
next steps as of 2026-11-09 and are kept as history; where they differ from STATUS.md or
PRODUCTION_PLAN.md, those two are current** (convergence is solved with the mass integrated
out and 32 inner steps, the priors match production, postprocessing, restart logic, fit
guards and provenance exist, the Z1 photo-z benchmark is fitted and analysed, one prior
file per fit is built, committed 2026-12-07, and running at scale, with one packed results
file per array element, is built, tested on the Mac and passed two Blanca runs of 100
elements on 2026-12-07: the load test, job 30165525, with short fits, found three problems,
fixed; the second run, job 30166511, with production-length fits, passed with the fixes;
committed the same day; S5, M5 and S2+S3 below are merged as of 2026-12-08).
**Committed 2026-12-07 (the commit after `ddb1a2b`, 'Run at scale'):** the scale work (`shards.py`, the job scripts,
`pipeline_status.py`, the readers, `blanca/rehearsal/`) with the load test's three fixes,
`check_setup.py` and the document updates. Wren chose to test on Blanca before committing (a
bundle needs no commit; fits record the modified files) and gave the go-ahead once both runs
had passed.
**Merged 2026-12-08 in one merge commit, `a4b4b59` (each tested on Blanca and committed first on its own
branch):** S5, the lockstep waste (`12b3803`: asynchronous slice chains, the same fits with
2.63× fewer likelihood evaluations, 1.65× less total core time in the production layout;
adopted by Wren 2026-12-08; since `b37064f` of the same day it runs inside the fitter and is the
default of `run_fits.py`, `--strategy async`, after its queue-worker test on Blanca passed:
the same fits, whole fits 1.99× faster on EPYC 9354 and 1.53× on Xeon Gold 6230), M5, the mass and
redshift prior options (`c455cf8`: COSMOS2020, a mass function flat below a break,
counts-weighted z, eleven prior files; production prior unchanged; Wren chose the five priors of
the stage-2 refits on 2026-12-08, STATUS §3.5), and S2+S3, compile once per worker process
(`aebc1fc`: fits run as queue workers that keep their compiled fitter and prior draws from one
galaxy to the next; on Blanca identical results and 0.83 of the old process time per fit on EPYC
9354; the one-galaxy command line is unchanged). **Fixed on 2026-12-08 (`0477777`):** stored
posterior draws left out part of the posterior and weighted the prior-start draws too high
(STATUS §4, two entries; PRODUCTION_PLAN R8, R10). Fits made before that commit still carry
both (STATUS §3.1; pitfall in §9).
**Merged later on 2026-12-08:** the restart test on queue workers (`62fffcb`; STATUS §4
"Restart test did not fit the queue workers"): the chaos test of 2026-12-07 now acts on
workers, and passed on Blanca (job 30189730: `RESULT: PASS`, 72 checks, 1 h 36 min on CASA's
own node) and, with asynchronous chains, on the Mac. The one-fit-per-process version is kept
for reference on branch `restart-test-one-process-per-fit` (`f78b679`, on Wren's Mac, not
pushed). Also merged: the code of the seed-noise study (`89b825f`; STATUS §3.2) and of its
second round at 2,000 live points (`0fe2101`, 2026-12-09); both runs are analysed. The
stage-2 refits with the five priors Wren chose and the random photometric sample (stage 3)
ran on Blanca on 2026-12-09 and are analysed (STATUS §2.4); their task lists are merged, and
the production mass prior is, for now, Leja+20 made flat below 10⁹ (Wren, 2026-12-14), the
content of `production.toml` since 2026-12-15 (`80bb719`; STATUS §3.5).
Next: the seed-noise columns Wren chose (STATUS §3.2) are built with the collected products
(plan P4); the study of narrow solutions missed in some seeds is finished and merged
(`bbba4d7`), with no fix for now (STATUS §3.4); the stored weighted posterior and the
re-weighting tool are merged (`9ab8392`; STATUS §2.6); the close-pair photo-z test is done and
merged (`4a1ded1`; STATUS §3.5); then the order of work in
PRODUCTION_PLAN §6. The files were sorted into folders by role on 2026-12-10 and the run
code became the package `minerva_nss/` at the repository root on 2026-12-14 (§4); new files
follow the rules of PRODUCTION_PLAN §4.7.
The public parts live here, on branch `nss-efsps` of `wrensuess/prospector_minerva`: the NSS
code is the repository's main content, and the files of the dynesty + Parrot pipeline that
this branch carried are in `legacy/old_pipeline/`. Unreleased MINERVA photometry and
MINERVA-specific results are NOT in this public repo; they are in the private handoff folder
(see "Data and private files").

## 1. What this is

A pure-JAX photometric SED fitter: the efsps-photfit model (Joel Leja; E-FSPS emulator,
Prospector-beta priors, 26 free parameters) sampled with blackjax **nested slice sampling**
(NSS; Yallup, Kroupa & Handley 2026, arXiv:2601.23252). The goal is a fast, *robust* fitter
for every MINERVA galaxy with `use_phot = 1` on Blanca, one core per fit: ~720k galaxies in
the three current fields and 1.63M fits over the three band-set runs (PRODUCTION_PLAN §1). It is a different model from the
production pipeline (dynesty + Parrot in `prospector_minerva`), so its output would be a new
catalogue, not a faster copy of the old one.

## 2. Repositories and versions

| What | Where | Version used |
|---|---|---|
| this code | `wrensuess/prospector_minerva`, branch `nss-efsps`, package `minerva_nss/` at the root | |
| efsps-photfit (model, priors, emulator files) | `jrleja/efsps-photfit` (Joel's) | commit `6d5ab6d` (v0.2.1), **unmodified** |
| E-FSPS (reference only: its `PhotModel` branch has the emulator forward pass we ported) | `efburnham/E-FSPS` (Emily's) | read-only |

Rule from Wren: **never commit to Joel's or Emily's repos; fork them under `wrensuess` first**
(needed when this code is ported into efsps-photfit).

## 3. Setup on a new machine

```bash
git clone -b nss-efsps https://github.com/wrensuess/prospector_minerva.git
git clone https://github.com/jrleja/efsps-photfit.git && git -C efsps-photfit checkout 6d5ab6d
python3.11 -m venv ~/envs/nss            # a PERMANENT location: the last venv lived in /private/tmp and macOS deleted it
~/envs/nss/bin/pip install -r prospector_minerva/blanca/requirements_nss.txt
export EFSPS_PARENT=$PWD/efsps-photfit   # every script finds efsps-photfit (and the emulator) through this
```
`requirements_nss.txt` pins jax/jaxlib 0.10.2, **blackjax 1.7.1** (1.2.x has no `blackjax.ns`),
numpy 2.4.6, scipy 1.17.1, astropy 8.0.1, h5py 3.16.0. Python 3.11.

**Intel Mac:** the pip recipe above fails, because PyPI has no Intel-macOS jaxlib after 0.4.38
and blackjax >= 1.4 needs jaxlib >= 0.9 (blackjax 1.3, the last to install, has no
`blackjax.ns`). conda-forge still builds them, so use a conda env with the same pins
(validated 2026-11-09: all numerics tests pass, matching the Apple-silicon logs):
```bash
conda create -y -p ~/envs/nss -c conda-forge --override-channels python=3.11 jax=0.10.2 jaxlib=0.10.2 blackjax=1.7.1 numpy=2.4.6 scipy=1.17.1 astropy=8.0.1 h5py=3.16.0
```

The step-by-step version for a new user is README §2. Every command runs from the repository
root, and nothing needs installing (`pip install -e . --no-deps` is optional and adds the
short commands of §4). First check the environment (seconds):
`python -m minerva_nss.production_run.check_setup` compares Python and every library with
`requirements_nss.txt`, checks efsps-photfit's commit and the emulator file, and must end
`RESULT: PASS`.

Quick check (minutes): `python tests/test_tabulated_mass_prior.py`,
`python tests/test_jax_loglike.py --n 2000 --n-fixed 200`, `python tests/test_jax_prior_transform.py --n 5000 --n-fixed 500`.
Each must end `RESULT: PASS`. Then a 1-second NSS smoke run (with the default prior file,
`minerva_nss/prior_files/production.toml`):
`python -m minerva_nss.fit.run_fits --catalog minerva_nss/data/uncover_test.csv --id 58858 --tag smoke --mass-prior tabulated --n-live 200 --num-delete 20 --max-seconds 1 --out /tmp`.
To see the prior a fit uses, after clipping to the emulator's range:
`python -m minerva_nss.priors.show_prior minerva_nss/prior_files/production.toml`.

For MINERVA galaxies, set `NSS_PRIVATE` to the private folder and name the catalogue subset
there, e.g. `--catalog $NSS_PRIVATE/catalogs/minerva_uds_test9.fits`. The subsets are never
copied into the repository folder.

## 4. Code map

**The run code** is the package `minerva_nss/` at the repository root: what a production
fit, its products or a run imports (23 Python files).

| Folder of `minerva_nss/` | What it holds |
|---|---|
| `fit/` | One fit: `run_fits.py`, `sampler.py`, `async_update.py`, `fit_engine.py`, `likelihood.py`, `mass_integrated_likelihood.py`, `jax_prior_transform.py`, `build_model.py`, `read_photometry.py`. |
| `priors/` | The code for prior files: `read_prior_file.py`, `apply_priors.py`, `mass_and_redshift_priors.py`, `show_prior.py`. |
| `prior_files/` | The 17 prior files; `production.toml` is the default. |
| `products/` | What follows a fit: `postprocess.py`, `posterior_store.py`, `generate_spectra.py`, `make_catalog.py`, `reweight.py`. |
| `production_run/` | Many fits on Blanca: `shards.py`, `pipeline_status.py`, `check_setup.py`. |
| `data/` | The three data files the run code reads: `uncover_test.csv`, `restframe_filters_c3k_hr.npz`, `surviving_fraction_mist_chabrier.npz`. |
| top of the package | `provenance.py` and `utils.py`, the shared helpers and the path constants (`ROOT_DIR`, `DATA_DIR`, `PRIOR_FILES_DIR`). |

**Running it.** From the repository root, a run file is a module:
`python -m minerva_nss.fit.run_fits ...`, `python -m minerva_nss.priors.show_prior FILE`,
`python -m minerva_nss.products.reweight ...`, `python -m minerva_nss.production_run.pipeline_status ...`;
tests and studies run as `python tests/test_x.py`. Nothing needs installing: under
`python -m` the root is on the import path, and the Blanca job scripts set `PYTHONPATH` to
the bundle's root. `pip install -e . --no-deps` (`pyproject.toml`) adds the short commands
`nss-fit`, `nss-show-prior`, `nss-status`, `nss-spectra`, `nss-catalog`, `nss-reweight` and
`nss-check-setup`. Inside the package the import path is set in two places only: for
efsps-photfit (`utils.add_efsps_to_path`) and for E-FSPS (`generate_spectra.py`). An import
line reads `from minerva_nss.fit import run_fits`.

Everything else is a test, a validation study, a script that makes an input file, a run
input or superseded code, in the root folder for its kind (PRODUCTION_PLAN §4.7).


The folders at the repository root:

| Folder | What belongs in it |
|---|---|
| `minerva_nss/` | Only the run code, the prior files and the three data files (table above). |
| `tests/` | The tests of the run code, `tests/test_data/`, and the reference fits of UNCOVER 58858 that tests read (`tests/58858_{free,jax_free}_L1000.{npz,json}`). |
| `studies/` | Validation studies and their tests, in one flat folder because they import each other. |
| `make_inputs/` | Scripts that make input files (spec-z sample, catalogue subsets, mocks, the two `.npz` tables), with the mock files. |
| `blanca/` | What a Blanca run needs: job scripts, `make_bundle.sh`, the restart test, `rehearsal/`. |
| `blanca/runs/<run>/` | One folder per finished run: its task lists and the script that built them. |
| `legacy/` | Superseded code, kept for reference; need not run. `legacy/old_pipeline/` holds the 19 files of the dynesty + Parrot pipeline that sat at the root of this branch (unchanged since June 2025; that pipeline's live code is on `main`). |
| the root itself | The docs (`README.md`, this file, `STATUS.md`, `PRODUCTION_PLAN.md`) and `pyproject.toml`. |

Names before 2026-12-14, for old notes and scripts. Until then the code was in the folder `nss/`, with the run files at its top and the prior files in `nss/priors/`. The clean-up of that day: `nss_jax.py` → `run_fits.py` and `sampler.py`; `nss_efsps.py` → `build_model.py`; `jax_model.py` → `likelihood.py`; `jax_prior.py` → `jax_prior_transform.py`; `mass_marginal.py` → `mass_integrated_likelihood.py`; `photometry.py` → `read_photometry.py`; `lockstep_strategy.py` → `async_update.py` (its measured copy of blackjax's update → `studies/lockstep_tools.py`); `postprocess_nss.py`, `make_catalog_nss.py`, `spectra_nss.py` → `postprocess.py`, `make_catalog.py`, `generate_spectra.py`; `malloc_tools.py` → inside `fit_engine.py`; `efsps_fast_lines.py` → inside `generate_spectra.py`. The package move of the same day: `fit_config` → `read_prior_file` (its `show` command → `show_prior.py`); `nss_priors.py`, `dust_prior.py` → `apply_priors.py`; `mass_functions.py`, `tabulated_mass_prior.py` → `mass_and_redshift_priors.py` (between the two moves all four were one file, `priors_nss`). Tests follow their files (`test_nss_jax.py` → `test_run_fits.py`, `test_lockstep.py` → `test_async_update.py`, and the tests of the prior file and of applying it → `test_read_prior_file.py`, `test_apply_priors.py`).

The private MINERVA catalogue subsets (`minerva_*.fits`) are not in the repository folder: they
are in `$NSS_PRIVATE/catalogs` (`nss_private_handoff/catalogs/`), where tests and scripts read them
and where `blanca/make_bundle.sh` takes them from (the bundle puts them at the top of `nss_test/`).
Old logs and results of reference runs were removed from the tree (git history keeps them).
The Blanca bundle ships `minerva_nss/`, `tests/`, `blanca/` and `studies/` (five
tests of the run code use study code), not `make_inputs/` or `legacy/`.

| File | Role |
|---|---|
| `pyproject.toml` | Makes `minerva_nss` installable (`pip install -e . --no-deps`) and names the seven short commands; lists no libraries, which come from the environment (`blanca/requirements_nss.txt`) and `$EFSPS_PARENT`. |
| `README.md` | **User guide (draft, 2026-12-07); where a new user starts:** what the code does, setup, fitting one galaxy, the prior file and how to change it, running on Blanca, reproducing a fit, which tests to run. |
| `minerva_nss/fit/jax_prior_transform.py` | JAX port of the efsps-photfit prior transform (u -> theta). Built from the numpy `FitModel`'s own tables. Since M5 (2026-12-08) z is clamped to the mass-prior table's end nodes, which gives the same result for production. |
| `minerva_nss/priors/read_prior_file.py` | **The prior file** (PRODUCTION_PLAN §4.6, M1): loads, checks and hashes `minerva_nss/prior_files/<name>.toml`; refuses anything it cannot honour, naming the line. Showing a prior file is `show_prior.py` (next row); applying one to a model is `apply_priors.py`. The docstring lists every entry and prior kind. Rebuilds from the prior stored with a fit go through `config_for_fit`. Since M5 (merged 2026-12-08): `logmass` may take `mass_function = "leja20"`, `"leja20_tacchella18"` or `"cosmos2020"` and an optional `flat_below = "completeness"`, `"knee"` or a log mass; `zred` may take `prior = "galaxy_counts"` (needs the mass function). |
| `minerva_nss/priors/show_prior.py` | Shows, compares and plots a prior file, after clipping to the emulator's range: `python -m minerva_nss.priors.show_prior FILE [--diff OTHER] [--plot PNG] [--n N]` (FILE may be a fit JSON). The plot shows the prior file in grey and the prior a fit uses, with the A_V cap, in red. The only run file that imports matplotlib. |
| `minerva_nss/prior_files/` | The prior files: `production.toml` (the default; Leja+20 flat below 10⁹ since 2026-12-15), the candidates `tophat.toml` (flat log M) and `afe_free.toml` (free [α/Fe]), the ten other candidates of 2026-12-08 `leja20_{flat_below_completeness,flat_below_knee,counts,counts_flat_below_completeness}.toml` and `cosmos2020{,_flat_below_completeness,_flat_below_knee,_flat_below_1e9,_counts,_counts_flat_below_completeness}.toml` and `prospector_beta.toml` (production with the n(z) table of Wang+23 as the redshift prior; 2026-12-09), none adopted, and the earlier settings `efsps_original.toml` (efsps's own priors), `prod_20261113.toml` (before the 2026-11-16 node of the A_V cap) and `prod_20261116.toml` (Leja+20 at every mass, production until 2026-12-15; not for new fits). Sections `[redshift]`, `[stars]`, `[dust]`, `[agn]`, `[nebular]`. |
| `tests/test_read_prior_file.py`, `tests/test_data/` | Tests of the prior file: shipped files load, hashing, every refusal, supported edits, `efsps_original.toml` against efsps, the top-hat, and `production.toml` against `test_data/prior_ref_production_652a242.npz`, a reference made once with the code before prior files (commit 652a242; its generator `tests/test_data/make_prior_ref_652a242.py` is kept for tracing and no longer runs). |
| `minerva_nss/priors/apply_priors.py`: applying a prior file | Applies a prior file to a built efsps-photfit `FitModel` on the NSS side (efsps stays unmodified): `apply_nss_priors(model, cfg)` adds the NSS-only kinds (`log_flat_gauss_tail`, production's fagn prior, flat in log10 fagn to −1 with a 0.25-dex half-Gaussian tail, P(fagn > 0.1) = 7.3%, called "flat1_s025" in fit JSONs made before prior files; `log_truncnormal`, production's duste_gamma), the z prior choice (uniform or efsps's n(z)) and the top-hat mass prior, and patches the numpy reference transform so the numerics tests cover them. Since M5 (2026-12-08) also the COSMOS2020 and flat-below mass priors (as a `mass_and_redshift_priors.ShapedMassPrior` table) and the galaxy-counts z prior (`GalaxyCountsRedshiftPrior`: comoving volume times the mass function integrated over the mass range, WMAP9). Holds no presets since the prior file (2026-12-07): every number is in `minerva_nss/prior_files/*.toml`. Tests: `tests/test_apply_priors.py`. |
| `minerva_nss/priors/apply_priors.py`: the A_V cap | The low-mass A_V cap against the low-z dusty-dwarf trap (STATUS §4 'Low-z dusty-dwarf trap'): the flat dust2 prior below a cap that depends on mass, a half-Gaussian penalty above. Production (`av_cap` in `minerva_nss/prior_files/production.toml`): A_V 0.5 mag at log M ≤ 7, 1 at 8, no cap from 9, width 0.2172 mag; the 2026-11-11 two-node cap is `minerva_nss/prior_files/prod_20261113.toml`. The cap is not renormalised at each mass, so a fit's prior on log M is the file's times the share of the dust2 prior that survives the cap, 5.6× lower at log M ≤ 7 than at 10⁹ (`python studies/av_cap_normalisation.py prior` prints the share; STATUS §3.5). The SFR-based kinds are gone. Applied inside the mass integral: `MassMarginal` takes the cap from the model's prior, and the paths that cannot apply it (`--mass-coord cdf`, `studies/diagnose_nss.py` without `--mass-coord marginal`, `legacy/blanca/fullfit_layout.sbatch` with `MASSCOORD` other than `marginal`) refuse a prior file with the cap on. Tests: `tests/test_dust_prior.py`. |
| `minerva_nss/production_run/check_setup.py` | `python -m minerva_nss.production_run.check_setup` checks a new environment (seconds): Python and library versions against `blanca/requirements_nss.txt`, efsps-photfit's commit, the emulator file's md5, and that `minerva_nss/prior_files/production.toml` loads; ends `RESULT: PASS` or `FAIL` (README §2, step 4). |
| `blanca/tasklist_layout.sbatch`, `blanca/runs/dust/make_dust_tasks.py` | Job array in the 20-fit layout over a task list of `CATALOG ID PRIOR SEED`, PRIOR naming `minerva_nss/prior_files/<PRIOR>.toml` (a missing file stops the element before any work). Since 2026-12-07 (committed that day; tested on the Mac, two Blanca runs of 100 elements passed, the second with production-length fits): every per-fit file on the node's own disk, finished fits packed into one shard per element, `RESULTS_ROOT/<RUN>/shards/<first>-<last>.tar` + `.idx.json` (tar members `<PRIOR>/<ID>_<PRIOR>_seed<S>...`); spectra in the same 20-wide pool, at most 4 at once, each with its own cache folder; 40 GB per job (was 32 GB); atomic lock, watchdog, bad-node exclusion, 8 h limit; never change CHUNK within a run (exit 9). Since S2+S3 (merged 2026-12-08) the fits of a pass run as queue workers (`run_fits.py --worker`): one queue item per fit in `$PD/fitq`, at most `WORKER_FITS` (10) fits per worker process, the first wave staggered and spectra drains alternating with workers (`LB_SLOTS` 20); the workers' own logs are packed as `worker_logs/`. Runs made before shards have their files under `RESULTS_ROOT/<RUN>/<PRIOR>/`. Requeued elements skip finished fits. `make_dust_tasks.py` (old name; it now writes prior names) builds such lists. Task lists and result folders made before the prior file (third column a dust setting, e.g. the Z1 results under `<RUN>/mass/`) are history: do not pair a newly written list (PRIOR `production`) with them, or every fit is redone. `run_fits.py --save-draws 4000` writes the small file to copy back. |
| `minerva_nss/priors/mass_and_redshift_priors.py`: the mass priors | Tabulated Prospector-beta mass prior (no mass-function evaluation per call). **Use this** (`--mass-prior tabulated`, the default). Also `TopHatMassPrior`, the top-hat (`logmass = { prior = "uniform", ... }`), with which `--mass-prior exact` is refused, and `ShapedMassPrior` (M5, 2026-12-08), the table for COSMOS2020 or any `flat_below`; with it `--mass-prior exact` is NOT yet refused and would silently run the table (§9). |
| `minerva_nss/priors/mass_and_redshift_priors.py`: the mass functions and the redshift priors | (M5, 2026-12-08) The mass functions behind the prior kinds: Leja+20, Leja+20 → Tacchella+18, COSMOS2020 (Weaver+23 Table C.1), their knee and completeness limits for `flat_below`, and dV/dz (WMAP9). |
| `studies/prior_candidates.py` | (M5) Every candidate mass/redshift prior as a plain density (no data): the reference for M5's re-weighting analysis and the prior-file tests. |
| `tests/test_mass_prior_kinds.py` | (M5) Tests of the new prior kinds: draws through the fitter's prior transform against the independent densities for all 12 priors, JAX against numpy. |
| `minerva_nss/fit/likelihood.py` | `JaxLogLike`: prior transform + w256 emulator + efsps Gaussian likelihood, pure JAX. `NSS_EMU_DTYPE=float32` runs the network's hidden layers in float32 (off by default in the code; production switches it on at Gate A, Wren 2026-12-14; PRODUCTION_PLAN task S4). Since S2+S3 (merged 2026-12-08): `PhotArgs`, the photometry as an argument padded to a fixed band count, and the `_p` methods that take it (band sums in units of each band's error, so padded bands are exact zeros); the old API is unchanged. `mass_integrated_likelihood.py` has the same `_p` methods, plus `features` and `logprior_and_loglike_f` (the network output computed once, reused per galaxy). |
| `minerva_nss/fit/fit_engine.py` | (S2+S3, merged 2026-12-08) Compile once per process: an engine of compiled functions per worker process, keyed on the settings and the prior (fingerprint of everything but the photometry), at most one per process; every shape fixed or padded, so no fit after a worker's first compiles again; the cache of the 10⁶ prior draws' network outputs, reused at the same seed; peak memory per fit; the sampler is built by `async_update.nss_algorithm(strategy=...)` ( "async", S5's asynchronous slice chains, or "blackjax", blackjax's own). The strategy is part of the engine key, so an engine is never reused across strategies. Also holds the memory helpers (trim after the prior start and the compile, map large arrays after the loop). The docstring is the design. |
| `minerva_nss/fit/read_photometry.py` | One reader for UNCOVER and MINERVA SUPER catalogues (FITS) and efsps CSV. mu = 1 if no `mu` column; drops F098M (no emulator band); masks fluxes < -5 sigma (as prospector does). MIRI only with `include_miri` (`--include-miri`), from the mophongo catalogues: `flag_mophongo` = 0, e = max(e, e_ap). An id on more than one row is refused, and so is a CSV with MIRI bands when MIRI is asked for. |
| `minerva_nss/fit/build_model.py` | `build(phot, priors=...)`: the `FitModel` from a prior file (efsps table through efsps's own `config.apply_overrides`, then `apply_priors.apply_nss_priors`), and `reusable_emulator`; used by `run_fits.py` and the analysis scripts. The first sampler of the project (numpy callbacks) is retired, in `legacy/numpy_callback_sampler.py`. |
| `minerva_nss/fit/sampler.py` | The sampling core, with the pure-JAX likelihood: the prior start and the rebuilding of dropped draws from the seed, the NSS loop (first live set, iterations, merging the prior start, posterior weights), `run_nss_jax` and `run_nss_core`. |
| `minerva_nss/fit/run_fits.py` | **The runner**: the command line, the queue worker and `fit_one`, one fit as a short list of steps (check options, read inputs, sample, summarise, save, postprocess, write the JSON); the sampling is `sampler.py`. Stored draws cover the whole posterior since `0477777`: the prior-start draws whose positions are not kept (all but the best n_live plus `--keep-discards`, default 10,000) are represented by `--resample-dropped` (default 10,000) of them, picked in proportion to their weight and rebuilt from the seed; the JSON records `prior_start.weight_fraction_unrepresented` (0 unless `--resample-dropped 0`). Stored weights are the mean of each draw's Monte Carlo weights. Prior from `--priors FILE` (default `minerva_nss/prior_files/production.toml`; `--fagn-prior` and `--dust-prior` are removed); the summary JSON stores the full prior, its sha256 and the final emulator-clipped bounds, plus settings, photometry handling, a `status` (ok / timed_out / capped / nonfinite / bad_input; defaults `--max-iterations 5000`, `--max-seconds 5400`) and provenance (`provenance.py`: code commit, library versions, host, CPU, Slurm ids, catalogue and emulator checksums). Tests of the guards: `tests/test_fit_guards.py`. **`--worker` (S2+S3, merged 2026-12-08):** the queue mode the job scripts use: takes fits one after another from a queue folder (`--queue`, `--pass-dir`, `--worker-id`, `--max-fits`, default 10), each with its own files, log, JSON, status, time guard and exit code, as the one-galaxy command line would make them (the interface is in `blanca/README.md`); the JSON also records `engine` (reused or compiled, compiles this fit), `peak_memory_mb`, `peak_memory_how` and `peak_rss_how`. Starts from the best n_live of 1e6 prior draws by default (`--n-prior-start`; 0 = standard start); see §5. Defaults since 2026-11-11 are the production setting: n_live 1000, num_delete 100, tabulated mass prior, mass integrated out (`--mass-coord marginal`, `mass_integrated_likelihood.py`), 32 inner steps (130 if `--mass-coord cdf`, which refuses a prior file with the A_V cap on). The reasons: PRODUCTION_PLAN §3 (the decisions of 2026-11-09 and 2026-11-11), STATUS §2.3 and STATUS §4 ('Redshift solutions lost early in the run', 'Parameters disagreed between seeds'). `--strategy async\|blackjax` chooses the slice chains' update strategy (default async since 2026-12-08, D10; recorded in the JSON's `settings.strategy` and `engine.key`). |
| `tests/test_compile_once.py` | (S2+S3) The likelihoods with the photometry as an argument against the code before and numpy, across z; an engine reused for another galaxy; the prior start with the cache against without; the prior fingerprint; no compile after a worker's first galaxy; the worker end to end and its failure paths. ~10 min; needs the private MINERVA subsets. |
| `minerva_nss/products/postprocess.py` | Per-galaxy postprocessing, run at the end of every fit by `run_fits.py` (or standalone on a full `.npz`): one `<id>_<tag>_post.h5` with percentiles from the full posterior, 1,000 draws with each draw's likelihood, best fit and chi², SFH, stellar mass, SFRs, MWA, model photometry. Surviving mass uses the Chabrier table (`surviving_fraction_mist_chabrier.npz`, built by `make_inputs/build_survival_table.py`). Spectra are added later by `generate_spectra.py` (PRODUCTION_PLAN §3, the decision of 2026-11-13). Rebuilds the model from the prior stored with the fit; a fit made before prior files needs `--priors FILE`, checked against what its JSON recorded. Tests: `tests/test_postprocess.py`. |
| `minerva_nss/products/make_catalog.py` | The one script after the fits: gathers every `_post.h5` (as files, or read in place from the shards below `--indir`, checksum-checked) into the `quant_`/`sfh_`/`chains_`/`spec_` HDF5 files and the FITS SPS catalogue (old column names, plus a column for every other free parameter of the fits; the prior file's name and sha256 in the header). |
| `minerva_nss/products/generate_spectra.py` | Spectra (E-FSPS SpecModel, library c3k_hr-mist-afe) and rest-frame colours, added to the `_post.h5` files; in Blanca jobs since 2026-12-07 as "drains" (`--queue`) inside the fits' pool, taking each fit as it finishes, at most `SPEC_WIDTH` (4) at once (before: one process after the fits); restartable (skips finished galaxies, atomic writes); the final drains stop once every fit worker's line has ended (S2+S3). `--make-slim` writes the weights-only library. Uses the fit's own prior and values (stored with the fit; `--priors FILE` for fits made before prior files). Holds the patch for E-FSPS emission lines with a fixed line width (profile matrix built once, same spectra, half the time). Records the E-FSPS commit and the code versions with the spectra, also from a Blanca bundle. Needs the efsps env (E-FSPS and its dependencies). Tests: `tests/test_generate_spectra.py`. |
| `minerva_nss/production_run/pipeline_status.py` | Where each fit of a task list stands (FIT / POST / SPEC / DONE / GAVE_UP, from the shard indexes and the node's files only) and what still has to run: the restart logic of `blanca/tasklist_layout.sbatch`, including its packer (`--pack`) and start-up repair (`--prepare`); since S2+S3 its circuit breaker also trips when every fit worker of a pass fails before its first fit, and fits never taken from the queue are not charged; also the way to check a run by hand (`blanca/README.md`, "Checking a run"; read-only). Tests: `tests/test_pipeline_status.py` (~1 min); on the Mac, `blanca/rehearsal/` (below); on Blanca, the `CHAOS=1` restart test (`blanca/chaos_monkey.sh`, `blanca/check_restart_test.py`). |
| `minerva_nss/production_run/shards.py` | The results file of one array element (2026-12-07): an append-only tar of its finished fits and a JSON index that is the commit record (offset, size and checksum of each member); append, read in place, and repair after a killed write. `read_fits` is the one reader of packed results, used by the status tool, the catalogue and the re-weighting tool: the newest copy of a fit, an intact earlier copy if the newest is damaged, and a damaged or unreadable shard reported instead of stopping the reader (`verify` checks every member's checksum). The docstring is the format's description. Tests: `tests/test_shard_readers.py`. |
| `minerva_nss/utils.py` | The helpers several run files share, each written once: weighted percentiles and the effective sample size, safe file writes and retried reads, the git commit look-up, the fit file-name rule, the efsps path, the list of a pass's unfinished fits. Standard library and numpy only, so the status tool runs without JAX or efsps. Tests: `tests/test_utils.py`. |
| `tests/test_refusals_and_records.py` | What the run code refuses and records: an id on more than one row, a non-numeric id, MIRI in a CSV, the exact mass prior with the mass integral, the engine key's named fields, the code record written with spectra, the catalogue's percentile columns. Two checks need the private catalogues and are skipped without them. |
| `blanca/rehearsal/` | The job script run on the Mac with Slurm, `mpirun lb`, fits and spectra faked (`rehearse.py`; chaos mode ~3–4 min, ends `REHEARSAL RESULT: PASS`; `--mode load`, `--mode real`; `--mode real-chaos` plays the whole restart test with the real fitter and spectra, ~22–35 min; `--mode missing` a missing catalogue, ~7 min; the fit workers are faked too, `WORKER_FITS` 4, `LB_SLOTS` 4, and `--mode real` ran real workers, 8 fits, PASS, 2026-12-07), the lock under a race (`lock_race.sh`, ~20 s) and the job script's helpers (`helpers_test.sh`, ~2 s). |
| `make_inputs/build_survival_table.py`, `minerva_nss/data/surviving_fraction_mist_chabrier.npz` | Surviving-mass table in efsps-photfit's format for any FSPS IMF (run in the prosp env, python-fsps). The Chabrier one (`--imf-type 1`) matches the emulator's training library; checked against python-fsps' tabular-SFH surviving mass to 3e-5. |
| `make_inputs/make_restframe_filters.py`, `minerva_nss/data/restframe_filters_c3k_hr.npz` | sedpy's rest-frame filter integration (U V J u g i, g z, NUV r) tabulated on the library grid; run in the prosp env. |
| `tests/test_prior_start.py` | Known-answer toys (10-d, logZ = 0, two-mode bottlenecks) for the prior start's evidence bookkeeping and mode loss. |
| `studies/prior_start_check.py` | Offline diagnostic: share of the best n_live of N prior draws near a target redshift, for N = 1e3..1e7 (finds a galaxy's volume bottleneck without sampling). |
| `studies/analyze_prior_start.py` | Prior-start vs standard runs on the agreed criteria (found rate, logZ, median shifts, iterations/time). |
| `tests/test_jax_prior_transform.py`, `tests/test_jax_loglike.py`, `tests/test_tabulated_mass_prior.py` | Numerics tests vs numpy, by redshift bin, `--catalog/--id/--mass-prior`. Run before trusting any change. |
| `studies/profile_nss.py` | Where the time goes inside the real NSS step (component doubling, lane counts, variants). Default strategy blackjax (its reference numbers are blackjax's); `--strategy async` profiles the asynchronous strategy, whose per-chain counts come from the strategy's own recorder. |
| `studies/diagnose_nss.py` | Per-iteration diagnostics of a fit. Default strategy blackjax; `--strategy async` records the counts from the strategy's recorder (shrinks, expansions, accepted, insertion ranks). Trajectory checkpoints only with blackjax's strategy (the trajectories are identical). |
| `minerva_nss/fit/async_update.py` | (S5, adopted 2026-12-08) The update production uses. `async_strategy`: asynchronous slice chains, blackjax's slice algorithm and random numbers with each chain advancing as soon as it is ready. `nss_algorithm(strategy=...)` builds the sampler of every fit, with this update ("async", the default everywhere) or blackjax's own ("blackjax", the reference). |
| `studies/lockstep_tools.py`, `studies/test_lockstep_tools.py` | (S5; study code and its test) `lockstep_strategy`, a copy of blackjax's update with per-chain counters, and the cost models; for measurements only, never imported by the run code. |
| `studies/lockstep_fit.py` | (S5) Runs `run_fits.py` unchanged with a chosen strategy: `python studies/lockstep_fit.py --strategy blackjax\|lockstep\|async -- <run_fits args>`; writes `<id>_<tag>_counts.npz`. For measurements (the per-chain counts files); it sets `run_fits.py`'s own strategy to blackjax and injects the one asked for. Production fits use `run_fits.py --strategy async`. |
| `tests/test_async_update.py` | (S5) Identity with blackjax on toys (always) and full 26-d Gaussian and banana runs against the known answers (`--seeds N --k K`; logs `logs/test_lockstep_toys_k32.log`, `_k130.log`, plots in `logs/lockstep_toys/`; the committed logs are in git history only). |
| `studies/lockstep_analyze.py`, `studies/lockstep_compare.py` | (S5) Where the waste is, and the cost of the alternatives, from counts files; strategy A against B (same-seed agreement, seed scatter, solution weights with a fixed solution finder, R-hat, evaluations, paired one-core timing by CPU type). `studies/lockstep_compare.py` also reads queue-worker shards unpacked with `tar -xf` (`--a-tag production_seed`) and compares runs from different jobs by CPU type (paired ratios only on the same CPU model). |
| `tests/test_lockstep_wiring.py` | (S5) The strategy inside the fitter: `nss_algorithm` against `blackjax.nss` bit for bit on toys, `run_nss_core` with both strategies, engines never reused across strategies, the `--strategy` option and that workers inherit it, refusals. ~30 s. |
| `studies/seed_noise.py`, `studies/analyze_seed_noise.py`, `studies/test_seed_noise.py` | (R9, validation study) Seed noise on two-solution galaxies: reads a seed-repeat run from shards or folders, finds each galaxy's redshift solutions with boundaries pooled over all seeds, and gives per-galaxy and seed-pair spreads of the solution weights and of log Z, the noise model a·√(p(1−p)), flips, and the outlier fraction per seed by z bin, with plots. The test takes ~2 s; its comparison with the private `assess_z1.py` runs only when the environment variable `NSS_ASSESS_Z1` names that file. |
| `studies/analyze_seed_noise_rounds.py`, `studies/test_analyze_seed_noise_rounds.py` | (R9; validation study and its test) Two seed-repeat rounds of the same galaxies compared in common redshift solutions: per-galaxy spread of the solution weights, flips, log Z error ratio and cost per fit, for single seeds of each round and for pools of round-one seeds; four plots. The test takes ~1 s. |
| `blanca/runs/seed_noise/make_seed_noise_sample.py`, `blanca/runs/seed_noise/seed_noise_tasks.txt` | (R9) Builds the 127-galaxy spec-z sample from Z1 (two-solution galaxies spread over redshift, S/N and weight; named galaxies; controls) and its task list of 1,270 fits, which ran as job 30192265. |
| `blanca/runs/seed_noise/make_seed_noise_round2_tasks.py`, `blanca/runs/seed_noise/seed_noise_nlive2000_tasks.txt` | (R9; the script that built the task list, and the task list) The second round: the 27 two-solution galaxies with total S/N ≥ 50, picked from round one's per-galaxy table (private, given by argument), × 10 seeds = 270 fits. The 2,000 live points are not in the task list; they are given at submission (`EXTRA="--no-full-npz --n-live 2000"`). Ran as job 30194011. |
| `studies/r11_missed_solutions.py`, `studies/test_r11_missed_solutions.py` | (R11, validation study) Where a fit's live points sit in redshift. `census` redoes a fit's prior start exactly and keeps the best draws; `track` runs a normal fit while recording every iteration's live and deleted points (the fit itself is unchanged, which the test checks); `summary` counts the live points in a redshift window and plots them. Outputs for MINERVA galaxies go outside the repo. |
| `studies/r11_fix_prototypes.py`, `studies/test_r11_fix_prototypes.py` | (R11, validation study) Candidate fixes for a narrow mode that some seeds lose, on the toys of `tests/test_prior_start.py`: a larger prior start, more live points only at the start, protecting groups of live points that have separated; compared with more live points and pooled seeds by how often the mode is lost and by cost. None is adopted (STATUS §3.4). |
| `minerva_nss/products/posterior_store.py`, `tests/test_posterior_store.py` | (P1, 2026-12-09; fitter and its test) The stored posterior of a fit, `<id>_<tag>_draws.npz`: 2,000 of the fit's weighted samples (`run_fits.py --save-draws 2000 --draws-beta 0.7`, what `blanca/tasklist_layout.sbatch` runs), kept without repeats with chance ∝ weight^0.7, each with all parameters, log L and a weight, quantised to 16 bits; about 0.12 MB. **Every reader goes through `load_draws`**: `.percentiles(name)`, `.quantiles(name, q)`, `.prob(name, above)`, `.pz(edges)`, `.solutions()`, `.mean/.std`, `.ess()` and `.equal_weight_draws(n)` for ordinary samples; the 4,000-draw files of older fits read the same way. Never take `np.percentile` of the file's columns. |
| `minerva_nss/products/reweight.py`, `tests/test_reweight.py` | (P1; products tool and its test; the fitter never imports it) `python -m minerva_nss.products.reweight RESULTS --prior minerva_nss/prior_files/NEW.toml [--from-prior TAG]`: applies a new redshift or mass prior to finished fits from their stored posterior, with the old prior taken from the copy in each fit's JSON. Writes `reweight_<new>.csv` (re-weighted percentiles, solution shares, ESS, the share of the ESS kept, new log Z) and `refit_<new>.txt`, a task list of the fits that keep less than half their ESS (STATUS §2.6). `nss_run.py reweight` will call its `main` (plan O2). |
| `studies/p1_reweight_study.py`, `studies/test_p1_reweight_study.py` | (P1; validation study and its test) When re-weighting can be trusted: every fit of a run re-weighted to every other prior of the run and compared with that prior's own fit, against second seeds of the same galaxies. Run on the stage-2 and stage-3 fits (STATUS §2.6), whose prior names it maps to today's files by the sha256 each fit stored. |
| `tests/test_run_fits.py` | (R8, R10; test) The stored draws: toys with known posteriors for both fixes, positions rebuilt from the seed, identical sampling with and without the resample, the `exact` guard. ~2–3 min on the Mac. |
| `blanca/runs/stored_draws/make_r8_refit_tasks.py`, `blanca/runs/stored_draws/r8_refit_tasks.txt` | (R8; the script that built the task list, and the task list) The 1,223 Z1 fits with more than 1% of the posterior in the prior start, built from the Z1 task list and fit results given as arguments; ran as job 30192167. |
| `blanca/chaos_monkey.sh`, `blanca/chaos_stages.py`, `blanca/check_restart_test.py`, `blanca/restart_test_tasks.txt` | (O5) The restart test with injected failures, on queue workers: `chaos_stages.py` holds the stages that act on the workers, the shard and the node's files (a worker is frozen as it claims a fit, then let go, killed or left hung); `check_restart_test.py` judges the run and fails if a stage could not act. Blanca: `CHAOS=1` with `--ntasks=5` and 20 task lines, ~1.6 h on CASA's own node (`blanca/README.md`). |
| `blanca/runs/async_chains/lockstep_layout.sbatch`, `blanca/runs/async_chains/lockstep_*.txt` | (S5) The Blanca runs: the paired speed test (job 30172392) and the 21 × 20 run with both strategies (job 30174500). |
| `legacy/blanca/prior_refits/m5_refit57_tasks.txt` | (M5; finished, kept as the record) The 741-fit refit (57 galaxies × 12 priors plus a second production seed; job 30174552). The prior names in these lists are those of their time: `legacy/blanca/prior_refits/README.md` maps them to today's files. |
| `legacy/blanca/prior_refits/make_m5_tasks.py`, `legacy/blanca/prior_refits/test_make_m5_tasks.py` | (M5; the script that built the task lists, and its test) Builds the task lists of the prior refits from private inputs given by argument or `$NSS_PRIVATE` / `$MINERVA_SURVEYS`: `stage2` (4,362 spec-z galaxies × 5 priors, second seeds for z ≥ 7 and for 1,000 random production fits), `stage3` (1,611 random `use_phot = 1` galaxies without a spec-z, 50 per cell of F444W × eazy redshift, with catalogue weights), `miri` (uniform log M with MIRI for every galaxy of either set that has MIRI) and `refit57-pb`. The test rebuilds the committed lists. |
| `legacy/blanca/prior_refits/m5_stage2_tasks.txt`, `legacy/blanca/prior_refits/m5_stage3_tasks.txt`, `legacy/blanca/prior_refits/m5_miri_tasks.txt`, `legacy/blanca/prior_refits/m5_refit57_pb_tasks.txt` | (M5; run inputs) 24,295, 8,375 and 4,069 fits, run as jobs 30199982, 30199983 and 30200034 on 2026-12-09 (STATUS §2.4); and the 57-galaxy list with `prospector_beta.toml`, not run (Prospector-β was obtained by re-weighting). |
| `blanca/runs/convergence/s3_timing_tasks.txt`, `blanca/runs/convergence/conv21_production_tasks.txt` | (S2+S3) The 114-galaxy timing set (jobs 30186452/30186453) and the 21 galaxies × 20 seeds with the production prior (jobs 30186454/30186455). |
| `studies/analyze_inner_steps.py` | Convergence analysis of 20-seed runs (logZ scatter vs quoted error, parameter-median scatter, shift vs a reference setting). |
| `studies/analyze_convergence.py` | Per-parameter convergence from the 20-seed JSON summaries alone (no draws needed): scatter of p16/p50/p84 in posterior half-widths (R-hat ~ sqrt(1+S50^2)), width and bias vs k=260, logZ R, posterior/prior width (rho). Right-solution runs only. Acceptance criteria: PRODUCTION_PLAN §3, 'Convergence acceptance'. |
| `studies/analyze_rhat.py` | Rank-normalized R-hat (Vehtari+2021; max of bulk and folded) per parameter from `draws.npz`, with every fit kept; redshift-solution weights per fit; R-hat inside the main solution. **Known bug (2026-12-07, not fixed):** `find_solutions` compares only neighbouring peaks, so a small bump of draws between two solutions merges them (UDS 1201575); `studies/lockstep_compare.py` has a fixed copy. |
| `studies/select_bimodal.py` | Classifies every galaxy in a production Prospector catalogue by its redshift solutions, from the 7 `zred` quantiles in `quant_*.h5` (a gap between neighbouring quantiles brackets the second solution's weight). For choosing test galaxies with two solutions and estimating how common they are. Production dynesty under-reports second solutions. |
| `studies/compare_massmarg.py` | Standard NSS against mass-marginal NSS per galaxy and setting: logZ scatter and offset, R-hat, solution-weight std, iterations, paired cost per CPU type. |
| `studies/plot_k_compare.py` | Plots for mass-marginal runs at several inner-step settings: a summary page (each run's median offset and width against the pooled posterior, per parameter), then one page per galaxy with every seed's posterior histogram for all 26 parameters, one strip per setting, the pooled posterior dashed, and R-hat per setting (zred in log(1+z) bins, log density, so small solutions show). PDF plus one PNG per page. |
| `studies/sim_ideal_ns.py` | The floor: seed scatter of a *perfect* nested sampler with the NSS bookkeeping (26-d Gaussian toy, exact constrained-prior draws). Log: `logs/sim_ideal_ns.log` (git history only). |
| `legacy/compare_runs.py`, `legacy/combine_windows.py`, `legacy/audit_prior_draws.py` | Older analysis helpers (two-run comparison; z-window evidence combination, weighted with the fits' own stored z prior; brute-force best logL per z bin). |
| `make_inputs/make_minerva_subset.py`, `legacy/make_csv.py`, `make_inputs/make_mocks.py`, `studies/mass_ppf_candidates.py` | Helpers / superseded experiments. |
| `make_inputs/dja_specz_catalog.py` | Spec-z truth (PRODUCTION_PLAN Z1b): DJA v4.5 grade-3 redshifts attached to MINERVA sources by F444W light in the segmentation map at the spectrum position; every rule and its date in the docstring. Inputs (DJA table, veto, overrides, verdicts) and outputs are private paths given as arguments. ~8 min. |
| `studies/photoz_metrics.py` | The one frozen photo-z metrics script (Z1): outlier fraction, NMAD, bias, by z (7–9, 9–11, > 11 separate) and F444W magnitude, raw and weighted. Tests: `studies/test_photoz_metrics.py`. |
| `studies/close_pairs.py`, `studies/test_close_pairs.py` | (Z5) The close-pair photo-z test (Quadri & Williams 2010): photo-z errors of faint galaxies without spec-zs, from the redshift differences of pairs close on the sky, with the chance pairs taken from a control annulus. numpy and scipy only; positions, redshifts or posterior draws and weights come in as arrays, and no survey path or data is in it. The test (24 synthetic checks, about 40 s) runs from any folder. The MINERVA driver scripts are private (`results/z5_close_pairs/`; STATUS §3.5). |
| `studies/av_cap_normalisation.py`, `studies/plot_av_cap_normalisation.py`, `studies/test_av_cap_normalisation.py` | (M6) The A_V cap as fits apply it against a cap normalised at each mass, by re-weighting finished fits with `minerva_nss/products/reweight.py`: subcommands `prior` (the share of the dust2 prior that survives the cap at each mass, and the mass prior a fit uses), `specz` (outliers, σ_NMAD and the share at the true z by redshift bin) and `catalog` (how far photo-zs move without truth). Fits are selected by the prior checksum they store, never by prior name. Plots in the plot file; the test uses synthetic data only. Result and Wren's decision: STATUS §3.5. |
| `blanca/runs/benchmark/make_benchmark_sample.py` | Builds the Z1 benchmark (catalogue subsets, task list, flags incl. `clean`, tune/confirm halves) from `make_inputs/dja_specz_catalog.py`'s output; `use_phot = 1` only. Writes private files. |
| `blanca/` | Everything for Blanca: `README.md` (run order, exact commands, the load test and its second run, the restart test), `catalog_runs.sbatch` (catalogues after the arrays, reading the shards in place), `check_binding.*`, `posterior_draws.*`, `make_bundle.sh`, `requirements_nss.txt`; `blanca/runs/` (task lists of finished runs). |
| `legacy/` | Superseded code: `old_pipeline/` (the dynesty + Parrot pipeline's 19 files, with its README), `compare_runs.py`, `combine_windows.py`, `audit_prior_draws.py`, `make_csv.py`, `numpy_callback_sampler.py` (the project's first sampler); `legacy/blanca/profile_nss.sbatch`, `legacy/blanca/fullfit_layout.sbatch` (20 seeds of one galaxy in the production layout, one process per fit, replaced by `tasklist_layout.sbatch`; `PRIOR` names the prior file, and one with the A_V cap needs `MASSCOORD=marginal`, the default), `legacy/blanca/high_z_dead_points.py`, `legacy/blanca/memprof/`. Not in the bundle. |
| `tests/58858_{free,jax_free}_L1000.{npz,json}` | Reference runs for UNCOVER 58858, read by `tests/test_jax_prior_transform.py`, `tests/test_jax_loglike.py` and `studies/profile_nss.py`. The other old results and logs (previously `results/`, `logs/`) are in git history only; `results/` and `logs/` are git-ignored for local outputs. |

## 5. Status as of 2026-11-09 (history; current status is STATUS.md)

**Done and validated**
- JAX model == numpy to <= 1e-11 relative (theta and log L) at z = 0.01-15, every z bin,
  fixed z at all prior switch points, unit-cube edges, on UNCOVER 58858 and a MINERVA galaxy;
  on Mac (jax 0.5.3 and 0.10.2) and on 5 Blanca CPU types. The full NSS fit of 58858
  reproduces the numpy-callback run point for point.
- Tabulated mass prior: identical to the exact prior above z = 3 and below 0.2 (rounding),
  <= 4e-6 dex (KS <= 2e-7) for 0.2 < z <= 3 with nodes every 0.01. 5-10x faster fits on one core.
- MINERVA photometry reader; emulator is always w256 (`v4_n22000000_w256_d5_s0_parrot.npy`,
  md5 c9567f26..., the +-2.5% net; never use w64 for real data).

**Speed (one core, production layout = 20 fits per node, tabulated prior)**: cost is linear
in inner steps; median 37 ms per (iteration x inner step) (10-90%: 26-48; EPYC 9475F 15,
EPYC 7713P 45). ~230-365 iterations per fit at 1000 live points. At the median CPU:
52 steps (2d) 8 min, 78 (3d) 13 min, 130 (5d) 21 min, 260 (10d) 42 min per fit.

**NOT done: convergence (the gate for production)**
- 20 seeds x 9 MINERVA galaxies x inner steps 2d/3d/5d/10d: reproducibility improves
  steadily with inner steps but does not plateau by 10d (parameter medians still move
  ~0.14 posterior widths between seeds; logZ scatter 1.3-3.8x its quoted error).
- **Redshift mode-finding is the main failure**: for one high-z galaxy ~30% of runs miss the
  correct redshift solution at every inner-step setting (a discovery race lost in the first
  ~20% of the run; dead points show the failed runs never got near the good fit). Another
  galaxy has two genuine redshift solutions that runs weight inconsistently.
- Per-galaxy numbers are in the private folder (`PRIVATE_STATUS.md`).

**Update 2026-11-09: prior start (fixes the redshift discovery failures; now the default)**
- Cause, found with `studies/prior_start_check.py`: the failing galaxy's correct solution holds only
  ~0.4% of the constrained prior volume over a stretch early in the run (~4 of 1000 live
  points), so runs lose it by chance. The share recovers later (7% by 1e7 prior draws). The
  other test galaxies never fall below ~1% and never failed. The starting points do not
  decide the outcome: the same initial set succeeds at some inner-step settings and fails at
  others.
- Fix (`run_fits.py --n-prior-start N`, default 1e6): draw N prior points, delete the worst
  N - n_live without replacement (no MCMC; this compresses ln(N/n_live) nats almost for free),
  run NSS from the best n_live. This is nested sampling with a live set that shrinks from N to
  n_live, so it is valid. The handover volume is X_h ~ Beta(n_live + 1, N - n_live), sampled
  per Monte Carlo draw; the NSS phase uses blackjax's weights scaled by X_h.
- Toys (`tests/test_prior_start.py`; its log `logs/test_prior_start_toys.log` is in git history only): logZ unbiased at every
  start. Lost mode 15/30 -> 1/30 and 28/30 -> 3/30 at 1e7. 30-50% fewer iterations.
- Blanca, 9 MINERVA galaxies x 20 seeds, 130 inner steps, 1e6 and 1e7:
  - the failing galaxy found its redshift in 20/20 (standard 11/20);
  - no harm elsewhere: wrong-z runs unchanged or fewer; logZ within 2 combined SE at 1e6;
    median-shift tests at the chance rate, none surviving Bonferroni;
  - 20-30% fewer iterations at the same cost per iteration. The 1e6 draws take ~30 s on one
    core; 1e7 takes 3-6 min, so it saves less overall. Hence 1e6.
  - Details: `PRIVATE_STATUS.md`.
- **Not fixed:** in single-solution galaxies, logZ scatter between seeds is still 1-5x the
  quoted error and parameter medians still move between seeds. Also not fixed: the
  inconsistent weights of two genuine solutions. Both are now the main open problems.

## 6. Next steps as seen on 2026-11-09 (history; current list is PRODUCTION_PLAN.md)

0. **(New, 2026-11-09) Single-solution convergence**, now the main robustness gap. Diagnose
   before buying more inner steps (which is what costs time). Candidates: curved degeneracies
   (age-dust-metallicity) that one linear covariance shape handles badly; deleting 100 of 1000
   per iteration; inner chains that do not decorrelate from their start points. Also the speed
   lever: blackjax's lockstep waste (only ~35% of likelihood lanes are used).
1. **Clustering kernel: SET ASIDE 2026-11-09.** It doesn't address the failures above: the
   redshift losses happen before the live points separate into clusters (now fixed by the
   prior start), and single-solution fits have one cluster. NSS is essentially PolyChord's
   algorithm, so running PolyChord with clustering on/off is the cheap way to test clustering
   if it's ever wanted. Its one likely benefit is PolyChord-style allocation by cluster volume,
   for the inconsistent weights of two genuine solutions. Original plan, for reference:
   PolyChord-style (Handley+2015, arXiv:1506.00171 Sec. 5.3): cluster live points with
   mutual k-nearest neighbours (k increased from 2 until the partition stops changing);
   each new point's slice chain uses its *starting* point's cluster covariance for the
   whole chain (fixed per chain keeps the MCMC valid); shrink small-cluster covariances
   toward the global one. Plug into blackjax via `nss(..., inner_kernel_params=...,
   update_strategy=...)` (copy `blackjax/ns/from_mcmc.update_with_mcmc_take_last`, give each
   chain its own `covariance_factor`); no blackjax changes needed. Validate first on toy
   problems with known answers (single Gaussian; separated multi-mode Gaussians in 26-d with
   unequal weights) over many seeds: evidence and mode weights must be right; measure overhead.
2. **Test matrix on Blanca** (superseded by the prior-start test above; keep the 1000 vs 2000
   live-point comparison in mind for the convergence work): {global, clustered} x {1000, 2000 live points} at 130 inner
   steps, 20 seeds, the 9 MINERVA test galaxies (`legacy/blanca/fullfit_layout.sbatch`, extend it with the
   new option). Agree acceptance criteria with Wren *before* looking: e.g. zero catastrophic
   redshift failures in 20 seeds; logZ scatter <= ~1.5x quoted; parameter-median scatter
   <= 0.1 posterior width. Pick the cheapest passing setting (Wren: robustness over speed).
3. Broader validation: ~50-100 galaxies across z and type (EELGs, dusty, quiescent, faint,
   spec-z as truth), 3-5 seeds each; failure rates; comparison with spec-z and the
   production dynesty catalogue.
4. **Model configuration with Wren/Ikki** - AGN first (production pins it because free AGN
   sent dusty high-z galaxies to low z; efsps currently has `fagn` log-uniform 1e-5..3).
   Wren's idea (2026-11-09): allow AGN but penalise fagn above ~0.1-0.3, where real galaxies
   saturate. Recommended form: flat in log10(fagn) from -5 to -1, then a half-Gaussian tail
   in log10(fagn) (sigma ~0.3 dex) up to the emulator limit; closed-form inverse CDF (flat
   part + `ndtri` for the tail), easy in numpy and JAX. NOT a half-Gaussian in *linear*
   fagn: sampled in log space it peaks at fagn ~ sigma, i.e. it would *favour* AGN.
   Prior mass by fagn range (computed 2026-11-09, sampled in log10 fagn over 1e-5..3):

   | prior | <1e-3 | 1e-3-0.1 | 0.1-0.3 | 0.3-1 | 1-3 | density at 0.3 / 1 / 3 rel. to 0.01 |
   |---|---|---|---|---|---|---|
   | current log-uniform | 36.5% | 36.5% | 8.7% | 9.5% | 8.7% | 1 / 1 / 1 |
   | half-Gaussian in linear fagn, sigma 0.1 | 0.8% | 67.5% | 31.5% | 0.3% | 0% | 0.33 / 2e-20 / ~0 |
   | flat to log -1, tail sigma 0.3 dex | 45.7% | 45.7% | 7.6% | 1.0% | 0% | 0.28 / 4e-3 / 5e-6 |
   | flat to log -1, tail sigma 0.2 dex | 47.1% | 47.1% | 5.8% | 0.1% | 0% | 0.06 / 4e-6 / 1e-12 |

   Needs Wren's sign-off on break and width, then a new prior kind + tests; validate on the
   galaxies where free AGN caused catastrophic low-z solutions in production.
5. Engineering for production: port JAX prior/tabulated prior/reader/tests into a **fork** of
   efsps-photfit; production driver (many galaxies per process, checkpointing for
   preemption, outputs Ikki's postprocessing can read, redshift-mode flags, provenance);
   end-to-end scale test (~1000 galaxies) for throughput, failure rate and cost
   (~21-45 min/fit -> roughly 0.2-0.4M core-hours for 500k galaxies).

## 7. Wren's standing preferences (how to work on this)

- **Well-organised code**, eventually an installable package: the files were sorted into
  folders by role on 2026-12-10 (the map approved by Wren on 2026-12-09; PRODUCTION_PLAN
  O11); new files follow the rules of §4.7 there. Folder names say plainly what is in them.
- **Run code style** (Wren, 2026-12-10; applied to every run file on 2026-12-14). Comments
  explain the code as it is: no history, no plan labels, nothing a reader needs another
  document for. A function two files need is written once, in `utils.py`. Showing and
  plotting have their own file. Code production no longer runs moves to `legacy/`. Keep
  only what works: the update production uses stays compact and simple.
- Production fits get **exactly one core**. Judge speed single-threaded; Mac timings are
  multi-threaded and do not count. Never propose multi-core or concurrent-fit speedups.
- **Robustness over speed**: sampler settings = the minimum at which repeated seeds give the
  same answers; slightly longer fits are fine. Never cut settings just for speed.
- Every test covers a range of redshifts (low z < 0.15 through high z, including the prior's
  switch points) and reports by z bin. Use **real galaxies, not mocks**.
- Test before committing, on every branch (on Blanca where the task needs it); commit/push
  only when Wren says; commit messages describe the change in words.
- **Testing is sized to the change** (Wren, 2026-12-09: "really small changes shouldn't need
  whole fits to be re-run"). A doc, a path, a task-list builder or an analysis script gets
  its own quick test and nothing else. A merge that does not touch the fitter is checked by
  its diff and the tests of the files it touches. Fits are re-run only when a fit's result
  could change: a few on the Mac across redshift first. A Blanca run is asked for only with
  the reason why existing fits or a Mac test cannot answer the question.
- **Storage** (Wren, 2026-12-09; her Mac disk is short). Bundles are never written to the
  home folder and are deleted after the copy (§8). Every run ends with a clean-up: fit files
  that nothing pending reads are deleted from the Mac and Blanca once the numbers are
  recorded; Wren approves the list (`blanca/README.md`, "Clean up when a run is done").
- **How the work is organised since 2026-12-07:** the plan is run from one coordinator
  session, with a separate thread session per task, each on its own branch (and worktree).
  Threads do not edit `STATUS.md`, `PRODUCTION_PLAN.md` or this file: they report, and the
  coordinator merges their branches and updates the three documents. Every branch is tested,
  on Blanca where the task needs it, before it is committed (S5, M5 and S2+S3 were done this
  way and merged on 2026-12-08, in one merge commit).
- Documents stay consistent top to bottom: a change in one place is carried through every
  section it touches (Wren, 2026-11-16).
- **What each document holds (2026-12-08), for whoever updates them next:** `STATUS.md` is NSS
  only and the current state: settings and numbers (§2); open issues, each with what, evidence,
  owner and next (§3); fixed issues as short entries: the issue, the solution with the failed
  approaches worth remembering, the commit (§4). `PRODUCTION_PLAN.md` holds the tasks with
  done/doing/todo/waiting marks, the decisions, the order of work and the risks. A measured
  result is written once, in STATUS; the plan and this file point to it. A remeasured number
  replaces the old one; nothing is appended as a log. The full measurement history is the long
  STATUS as of the merge commit `a4b4b59`.
- Real galaxies out to z ≈ 11 are very important: never trade their recovery for lower-z gains.
- Report before each step of multi-step work; Wren decides.
- A code change meant not to change results is judged by Wren's limits of 2026-12-07
  (PRODUCTION_PLAN D9: "meaningfully the same", not bit for bit); a near miss goes to her.
- Photo-z comparisons report σ_NMAD alongside the outlier fraction and weigh it at least
  equally (Wren, 2026-11-24).
- For Blanca: always give **exact, copy-paste commands** (full paths, one per block) for every
  transfer, job submission and progress check.
- No Blanca node type should be much slower for a *preventable* reason (binding, ISA, ...).
- Give justification from documentation/papers for sampler settings.

## 8. Blanca essentials (details in `blanca/README.md`)

- Login `ssh <curc-user>@login.rc.colorado.edu` (Duo push per ssh/scp). Code in
  `/projects/$USER/...`; `/scratch/alpine/$USER` is mounted on Blanca nodes.
- On the LOGIN node, `module load slurm/blanca` before `sbatch`/`squeue` (inside jobs it
  only gives an Lmod error, so the scripts don't load it).
- Preemptable: `--account=blanca-casa --partition=blanca --qos=preemptable --requeue`;
  CASA's own nodes: `--partition=blanca-casa`.
- **Dedicated node bgpu-casa1** (`--partition=blanca-casa --qos=blanca-casa`): 40 physical
  cores (Gold 6230), ~385 GB, V100. It's never preempted and starts at once when free, and
  it's shared with the group. Use it for matched-CPU timing comparisons and for jobs that are
  costly to lose to preemption. Check it's free with `sinfo -p blanca-casa -N -o "%N %C %T"`.
- **Always `#SBATCH --hint=nomultithread`.** On hyperthreaded nodes (Xeon Gold 6130 etc.) a
  21-task job otherwise gets 11 physical cores, mpirun doesn't bind, fits run ~2x slower.
- XLA thread flags (`--xla_cpu_multi_thread_eigen=false`, `intra_op_parallelism_threads=1`)
  are **ignored** by jax 0.6.1 and 0.10.2; XLA sizes its thread pool from CPU affinity, so
  one core must come from Slurm/mpirun binding.
- `--constraint=skylake` can land on Cascade Lake (the bhpc-c7 nodes are labelled skylake).
- Build the bundle with `EFSPS_PARENT=... NSS_PRIVATE=... bash blanca/make_bundle.sh`; it unpacks to the
  `nss_test/` + `efsps-photfit/` layout the job scripts expect. It is written to `bundles/`
  at the top of the repository (git-ignored), never the home folder, and deleted after the
  copy, on the Mac and on Blanca.
- Production-style runs set `RESULTS_ROOT=/scratch/alpine/$USER/nss_results`; results are one
  shard per array element in `RESULTS_ROOT/<RUN>/shards/` (since 2026-12-07; tested on the Mac;
  the Blanca load test, job 30165525, ran 2,000 short fits in 36 min, and the second run, job
  30166511, 2,000 production-length fits in 32 min, both with postprocessing and spectra at
  their quiet-filesystem cost). Bring them back with rsync as they are; never `tar`
  on Blanca.
- Jobs of `tasklist_layout.sbatch` (and the superseded `legacy/blanca/fullfit_layout.sbatch`) ask for 40 GB (Wren,
  2026-12-07; was 32 GB): at the peaks measured in the load test, 4 spectra and 16 fits need
  37.8 GB on paper (`tasklist_layout`), 20 fits alone 31.4 GB (`fullfit_layout`); those were
  one-fit processes. Each `tasklist_layout` element prints the peak memory Slurm charged it:
  26.6 GB median, 28.6 max in the second run. With queue workers (S2+S3, measured on Blanca
  2026-12-08, 21 × 20 with spectra, job 30186455, EPYC 9354): a fit 1.48 GB median, 1.77 max
  (1.68 max with one catalogue per job; the 1.77 is a worker that built a second engine for
  COSMOS), spectra up to 3.09 GB, job peak 30.1 and 31.9 GB of the 40. Stage 2 peaked at 37.4 GB (STATUS §3.11); 40 GB
  stays (Wren, 2026-12-14).
- Runs may use up to the 2,000 preemptable cores at once (Wren, 2026-12-07). Run on Blanca on
  2026-12-08 from the R8 thread's code folder, both back on the Mac: the R8 refit (job
  30192167) and R9's seed-repeat run (job 30192265) (STATUS §4, §3.2).
- The restart test needs fewer fit slots than fits (`--ntasks=5`, 4 slots, 20 task lines);
  with a slot per fit no worker takes a second fit and its stages cannot act.

## 9. Pitfalls already hit (don't rediscover)

- `jnp.cumsum` sums in a different order from `np.cumsum`; the exact mass CDF uses a
  sequential `lax.scan` (moot with the tabulated prior).
- XLA fuses `u*cum[-1] - c0` into an FMA; masses at u within ~1e-9 of 1 (flat CDF tail) then
  differ visibly while the CDF agrees to 1 ulp. Tests judge those rows in probability space.
- On x86 the mass-function pdf (~4000 pow/exp per evaluation) was ~80% of the likelihood
  time - hence the tabulated prior. "Fixes" that kept the mass function (two-point gather,
  tables + two-point) were *slower* on one x86 core.
- blackjax vmaps its slice while-loops over `num_delete` chains in lockstep: only ~35% of
  likelihood lanes are needed by any chain. Measured and addressed by S5 (2026-12-08): the fitter's default,
  `run_fits.py --strategy async`, gives the same fits with 2.63× fewer
  evaluations. Drawing several candidates per slice step instead was costed in S5 and
  dropped: it would compute 4–9× more.
- **Fits made before `0477777` store biased draws** (STATUS §3.1): they weight the prior-start
  draws 1.3× too high, and 3.8% of the Z1 fits without MIRI leave out more than 1% of the
  posterior. Check `prior_start.log10_weight_fraction_dropped_discards` in an old fit's JSON
  before trusting its draws or re-weighting them. Newer fits record
  `prior_start.weight_fraction_unrepresented`, which is 0.
- **Percentiles from the stored posterior are noisy** by 1–2% of the 16–84 width (measured on
  the 4,000 draws of fits before `9ab8392`), and can jump across the gap between two
  solutions; compare fits on the JSON's own percentiles. Since `9ab8392` the file holds
  weighted points, not draws: read it with `posterior_store.load_draws`, never with
  `np.percentile` on its columns.
- NSS's quoted logZ error covers shrinkage only, not imperfect mixing - use seed repeats. On a
  two-solution galaxy the gap can be large (COSMOS 2264892, 2026-12-08: log Z up to 0.6 apart
  between seeds against a quoted 0.08, and the correct solution's share 0.47–0.70; STATUS §3.2),
  so judge per-galaxy differences against seed repeats, not one fit.
- **A fit can miss a narrow solution** (STATUS §3.4): COSMOS 2187194 and EGS 3428557 have one
  that only some seeds find. A single fit shows no sign of it. Between seeds the sign is a best
  log L that differs by more than about 2 nats; log Z need not differ. 2,000 live points or a
  ten times larger start help only in part, at 2.1–3.3× the time. Wren decided no fix for now
  (2026-12-09).
- Running full NSS in every z window costs ~1 full fit per window (rejected approach).
- macOS deletes old files in `/private/tmp`: never keep environments or results there.
- `EXTRA` in `tasklist_layout.sbatch` replaces the default `--no-full-npz`, so a MIRI run needs
  `EXTRA="--no-full-npz --include-miri"` on every submission, resubmissions included: in the
  Z1 MIRI run one resubmitted element (78 fits) ran without MIRI because it was left out.
- A task list's PRIOR column names the result folder (`<RUN>/<PRIOR>/`, and the folder inside a
  shard). Results made before the prior file sit under the old dust setting (the Z1 runs:
  `<RUN>/mass/`); a newly written list with PRIOR `production` pointed at them refits
  everything.
- One queue item is one fit. `WORKER_FITS` caps the fits per worker process, not per task-list
  line; never edit a pass's `fitq/` by hand while the pass runs.
- Never change CHUNK within a run: shards are named by their element's first and last line, so
  an element whose lines overlap an existing shard with other bounds refuses to start (exit 9).
  A new CHUNK needs a new RUN name.
- `squeue -j <array id>` lists the whole array, and the array's last element has the array's
  own id: ask about one element as `<array id>_<task>` (the load test's last element got no
  time limit this way and requeued itself three times; fixed 2026-12-07, confirmed in the
  second run).
- arviz (imported by E-FSPS) writes a daily stamp file under `~/.cache` at import; spectra
  processes starting together crashed on it (load test, 2026-12-07). Each spectra process now
  has its own cache folder on the node's disk.
- The job script and `pipeline_status.py` find a run's finished fits by run name, galaxy,
  prior NAME and seed. `production.toml` changed content on 2026-12-15, so a run under an
  older run name would take fits made with Leja+20 at every mass as done: every new run
  takes a new run name. In the stage-2 and stage-3 results `production` is
  `prod_20261116.toml` and `leja20_flat_below_1e9` is today's production (STATUS §3.5).

## 10. Design details for tasks not yet built (moved from the plan)

From the long plan as of the merge commit `a4b4b59`. Built behaviour is
described where it lives: every refusal of a prior file and the hash rule (comments, whitespace
and key order do not change it) in `read_prior_file.py`'s docstring; the check of a fit made before
prior files (`check_old_fit`, `config_for_fit`) and the refusal to rebuild a fit made with
another emulator md5 (`check_emulator`) in `read_prior_file.py`; production's literal `av_cap` line
in `minerva_nss/prior_files/production.toml`; logs packed inside the shard (O3) in `blanca/README.md`, "Where
results go"; the stellar library copied once to node-local disk (S6) in
`blanca/tasklist_layout.sbatch`.

- **O1, the manifest** (plan §4.1), written by `nss_run.py init`: catalogue path, sha256 and
  row count; selection; band set and the exact filter list; sampler settings; the prior file
  with its resolved content and hash; seed rule; commits of nss, efsps-photfit and E-FSPS;
  emulator md5; library versions; output format version; results root. Every fit JSON and
  collected product carries the manifest's hash. The switch is `--band-set
  {bb,bb_mb,bb_mb_miri}` in `read_photometry.py`/`run_fits.py`; the band set goes in the output name.
- **O2, the driver:** `init` writes the task list from `use_phot = 1` minus the galaxies S7
  skips; `submit` stays within 2,000 cores and refuses if the run already has jobs queued;
  `status` gives one line per element plus totals and failures with reasons.
- **O9:** if `/pl/active/suess-minerva` is not visible inside a job (it is on the login node),
  O3 copies from a login or compile node. CURC's docs say "most" Blanca nodes have a local SSD
  of 100–400 GB; the probes in STATUS §5 replace that.
- **P1 (built for priors; this part not built):** the new input may also be a likelihood setting (Z1's zero points, the damping-wing
  correction), applied by re-running the emulator on the stored points (~40 µs each).
- **P2:** draws as one compressed array without derivable columns; no per-file wavelength grid;
  spectrum percentiles in quantised log (3 or 5 of them); float32 throughout; no separate
  4000-draw file.
- **P5:** the field taken from the manifest; one job per field; deep validation sends a bad
  file back to the fit queue.
- **P6:** columns and units; how to get p(z), solutions, draws, SFHs and spectra; what differs
  from spsv1.0 (stellar-mass table, SFR definition, best fit, χ², 10 SFH bins, cumulative formed
  mass).
- **M1, why TOML:** not a Python param file like `params_prosp_parrot_AGNfree.py`, which cannot
  be diffed, hashed and checked before a fit without running it.
