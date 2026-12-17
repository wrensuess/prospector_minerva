# MINERVA SED fitting with NSS + E-FSPS: user guide

**2026-12-07.** The prior file (`--priors`) and the packed results of §5 are tested on the Mac
and were run twice on Blanca at 100 elements (2026-12-07), the second time with
production-length fits. Since 2026-12-08 the fits of a run go through queue workers (§5); the
restart test on Blanca has yet to pass on that code. For the current state and measurements, and for decisions and the to-do list,
see [`STATUS.md`](STATUS.md) and [`PRODUCTION_PLAN.md`](PRODUCTION_PLAN.md); for the cluster,
[`blanca/README.md`](blanca/README.md).

## 1. What the code does

It fits a galaxy's photometry with a stellar-population model and returns the posterior of
redshift, stellar mass, star-formation history, dust, AGN and nebular parameters.

| Piece | Choice |
|---|---|
| Model | efsps-photfit (Joel Leja), unmodified: E-FSPS spectra (MIST isochrones, C3K library, Chabrier IMF), a 10-bin non-parametric SFH, two-component dust attenuation with a free slope, dust emission, AGN torus, nebular emission |
| Emulator | a neural network (`w256`) that returns the 42 band fluxes for 29 inputs; valid for z = 0.01–15 |
| Likelihood | Gaussian in flux; 5% of the observed flux is added in quadrature to every error, plus the emulator's own error term |
| Priors | one text file per run, `minerva_nss/prior_files/priors_<name>.toml` (§4). Default: `minerva_nss/prior_files/priors_production.toml`, 26 free parameters |
| Sampler | nested slice sampling (blackjax), 1000 live points, 32 slice steps per new point, started from the best 1000 of 10⁶ prior draws; stellar mass is integrated out analytically during sampling and drawn afterwards |
| Cost | ~6–9 min per galaxy on one Blanca core; each fit uses exactly one core |

Same inputs and same `--seed` give the same fit (logZ equal to 1e-13 across CPU types).

## 2. Set up

Always work in a new environment made for this code. The fits need exact versions of numpy,
jax and the other libraries (listed in `blanca/requirements_nss.txt`); an existing environment
with other versions will fail or give fits that cannot be compared with anyone else's.

**Step 1. Get the code.** Two repositories side by side. efsps-photfit is Joel Leja's; ask him
for access if the clone is refused.

```bash
git clone -b nss-efsps https://github.com/wrensuess/prospector_minerva.git
```

```bash
git clone https://github.com/jrleja/efsps-photfit.git && git -C efsps-photfit checkout 6d5ab6d
```

**Step 2. Make the environment.** Use conda where you have it (it is the only way on an Intel
Mac); it takes a few minutes:

```bash
conda create -y -p ~/envs/nss -c conda-forge --override-channels python=3.11 jax=0.10.2 jaxlib=0.10.2 blackjax=1.7.1 numpy=2.4.6 scipy=1.17.1 astropy=8.0.1 h5py=3.16.0 matplotlib
```

Without conda (Linux, Apple-silicon Macs): `python3.11 -m venv ~/envs/nss`, then
`~/envs/nss/bin/pip install -r prospector_minerva/blanca/requirements_nss.txt matplotlib`.
Keep the environment somewhere permanent, not under `/tmp`.

**Step 3. Point the code at efsps-photfit.** Run this in the folder that holds the two clones,
and add the line (with the full path) to your shell start-up file so every new terminal has it:

```bash
export EFSPS_PARENT=$PWD/efsps-photfit
```

**Step 4. Check the setup.** From `prospector_minerva/` (every command in this guide runs from
there):

```bash
~/envs/nss/bin/python -m minerva_nss.production_run.check_setup
```

It prints the version of Python and of each library next to the version needed, checks that
efsps-photfit is at the right commit and unmodified, and checks the emulator file. It must end
`RESULT: PASS`. If a line says FAIL, fix that item before going on; do not fit with a failing
setup. Run every later command with `~/envs/nss/bin/python` (or after `conda activate ~/envs/nss`),
so the right environment is used.

Nothing needs installing. If you want shorter commands, `~/envs/nss/bin/pip install -e . --no-deps`
adds `nss-run`, `nss-fit`, `nss-show-prior`, `nss-status`, `nss-spectra`, `nss-catalog`, `nss-reweight`
and `nss-check-setup`; this guide uses the `python -m` form throughout.

**Step 5. Check the numbers** (about 3 minutes; each must end `RESULT: PASS`):

```bash
~/envs/nss/bin/python tests/test_tabulated_mass_prior.py && ~/envs/nss/bin/python tests/test_jax_loglike.py --n 2000 --n-fixed 200 && ~/envs/nss/bin/python tests/test_jax_prior_transform.py --n 5000 --n-fixed 500
```

**Step 6. A small fit of the public test galaxy** (about 2 minutes; ends `status ok`, with the
redshift near 3.87):

```bash
~/envs/nss/bin/python -m minerva_nss.fit.run_fits --catalog minerva_nss/data/uncover_test.csv --id 58858 --seed 0 --out results --tag test --n-live 200 --num-delete 20
```

Steps 1 to 6 were run from nothing in a new folder and a new environment on 2026-12-07 (Intel
Mac, conda route) and passed; the pip route was not rerun that day. MINERVA photometry is not in this public repo; ask Wren for the catalogues.

## 3. Fit one galaxy

```bash
python -m minerva_nss.fit.run_fits --catalog <catalogue.fits> --id <id> --seed 0 --out results --tag test
```

That is the production setting; no other option is needed. It fits the band set `bb_mb`: the
HST and JWST wide bands and the JWST medium bands, without MIRI. `--band-set bb` fits the wide
bands only; `--band-set bb_mb_miri` adds MIRI, only for the MIRI run (mophongo fluxes, error never
below the aperture error). Add `--priors minerva_nss/prior_files/priors_<name>.toml` to use another prior file.

Outputs in `results/`, named with the band set (here `<id>_test_bb_mb`):

| File | Content |
|---|---|
| `<id>_<tag>_<bandset>.json` | summary: `status` (`ok`, or why not), logZ, percentiles of every parameter, band set and bands used, **the full prior and its hash**, code and emulator versions, CPU, timings |
| `<id>_<tag>_<bandset>_post.h5` | products: parameter percentiles, SFH, stellar mass, SFRs, model photometry, 1000 posterior draws with their likelihood, the observed photometry as fitted; spectra once `generate_spectra.py` has run |
| `<id>_<tag>_<bandset>.npz` | every weighted sample (~14 MB); skip with `--no-full-npz` |
| `<id>_<tag>.log` | the fit's log |

Only a fit with `"status": "ok"` is used downstream.

## 4. Priors

**The prior file is the whole prior.** Every model parameter has exactly one line in it, free
with its prior and bounds or fixed at a value, grouped as `[redshift]`, `[stars]`, `[dust]`,
`[agn]`, `[nebular]`. Nothing comes from code defaults, and a file the code cannot honour
exactly is refused with a message naming the line.

See what a file means, after the emulator's range is applied:

```bash
python -m minerva_nss.priors.show_prior minerva_nss/prior_files/priors_production.toml --plot prior.png
```

### The production prior in words

| Parameter(s) | Prior |
|---|---|
| Redshift | uniform, 0.01–15 |
| Stellar mass (log M formed) | Leja+20 mass function at the galaxy's z above 10^9, flat in log M below 10^9; normalised over 6–12.5 at each z (held at its z = 0.2 form below 0.2 and its z = 3 form above 3) |
| Stellar metallicity | normal around the Gallazzi+05 mass–metallicity relation |
| SFH (9 ratios of adjacent bins) | Student-t (scale 0.3) around the history Prospector-β expects at that z and mass |
| [α/Fe] | fixed at 0 |
| Dust attenuation: τ_V (`dust2`) | uniform 0–4, with a cap at low mass: A_V ≲ 0.5 mag at log M ≤ 7, 1 mag at 8, no cap from 9 (soft edge, 0.22 mag) |
| Dust slope; birth-cloud fraction | uniform −1 to 0.4; normal (1, 0.3) on 0–2 |
| Dust emission (U_min, q_PAH, γ) | broad truncated normals, as in the production Prospector fits |
| AGN fraction | flat in log f_AGN up to 0.1, then a 0.25-dex fall-off (7% of the prior above 0.1); torus τ log-uniform 5–150 |
| Nebular (gas Z, log U, density, three ionising-spectrum offsets) | uniform |

The A_V cap removes the dusty low-mass part of the prior without giving its weight back to
the same mass, so the prior on log M a fit uses is lower at low mass than the file's: with
this file it peaks at 10^9 and is about 5× lower at 10^6. `show_prior --plot` draws both, the
file's prior in grey and the one a fit uses in red.

### The AGN and dust priors: why they are not flat, and the options

Every prior here is as flat as it can be. Two are not flat, because with flat priors the fit
has a false low-redshift solution that the photometry alone cannot rule out. Each was made as
weak as possible: flat wherever real galaxies are, and falling off only where the false
solutions live. Both can be switched off with one line.

**AGN fraction (`fagn` in `[agn]`).** f_AGN is the AGN's mid-infrared luminosity as a fraction
of the galaxy's total luminosity.

- *What goes wrong when flat.* With log f_AGN flat up to 3, bright red galaxies at z ≈ 2–4 are
  fitted as z < 1 galaxies whose red light comes from an AGN torus with f_AGN of 0.1 to above
  1. In the UDS spec-z sample the Prospector fits with a free AGN had 6.3% such outliers among
  bright galaxies, against 1.0% in COSMOS where the AGN was held off. Real AGN rarely have
  f_AGN above 0.1–0.4.
- *Production choice.* Flat in log f_AGN from 10⁻⁵ to 0.1, then a Gaussian fall-off 0.25 dex
  wide. 7% of the prior is above 0.1 and 0.3% above 0.32, so a real AGN is still found when
  the data ask for one. In the test (49 trapped galaxies and 39 controls, each fitted twice)
  it fixed 22 of the 40 bright trapped galaxies and moved 1 control; steeper fall-offs moved 3
  controls and lost a known AGN.

| Option | Line in `[agn]` |
|---|---|
| production | `fagn = { prior = "log_flat_gauss_tail", bounds = [1e-5, 3.0], x0 = -1.0, sigma = 0.25 }` |
| a different turn-over or width | change `x0` (log₁₀ of the f_AGN where the fall-off starts) or `sigma` (dex) |
| flat in log f_AGN (the efsps-photfit original) | `fagn = { prior = "log_uniform", bounds = [1e-5, 3.0] }` |
| no AGN | `fagn = { fixed = 1e-5 }` |

**Dust attenuation (`dust2` and `av_cap` in `[dust]`).** `dust2` is the optical depth of the
diffuse dust; A_V = 1.086 × `dust2`.

- *What goes wrong when flat.* A galaxy at z > 5.5 with a Lyman break can be fitted instead as
  a very dusty dwarf (log M ≈ 6–7.7, A_V ≈ 1.5 mag) at z ≈ 0.2. Real dwarfs are not that
  dusty: among fits with a secure redshift, none below log M = 8.5 has `dust2` above 1.
- *Production choice.* `dust2` stays uniform on 0–4. On top of it, a cap on A_V that depends
  on stellar mass: 0.5 mag at log M ≤ 7, rising to 1 mag at 8, and no cap from 9 up. Below the
  cap the prior is unchanged; above it, it falls off as a half-Gaussian 0.22 mag wide. In the
  test on 673 spec-z galaxies the number of z > 5.5 galaxies placed at z < 1 fell from 33 to
  11, and no galaxy that really is at low redshift moved.
- The cap depends on mass only, not on redshift or star-formation rate.

| Option | Line in `[dust]` |
|---|---|
| production | `av_cap = { mass_nodes = [7.0, 8.0, 9.0], av_max = [0.5, 1.0, 4.344], width = 0.2172 }` |
| other masses or cap values | edit the node lists (log M; A_V in mag; 4.344 mag is the top of the `dust2` range, i.e. no cap) |
| no cap: flat in `dust2` at every mass (the efsps-photfit original) | `av_cap = "none"` |
| the prior of the production Prospector fits | `dust2 = { prior = "truncnormal", bounds = [0.0, 4.0], mu = 0.3, sigma = 1.0 }` with `av_cap = "none"` |

The ready-made `minerva_nss/prior_files/priors_efsps_original.toml` has both pieces flat. Before using a variant for
science, check it on the test galaxies of both kinds: the trapped ones and galaxies that
really are at low redshift.

### Change a prior

Copy the file, edit one line, check it, fit with it:

```bash
cp minerva_nss/prior_files/priors_production.toml minerva_nss/prior_files/priors_mytest.toml
python -m minerva_nss.priors.show_prior minerva_nss/prior_files/priors_mytest.toml --diff minerva_nss/prior_files/priors_production.toml
python -m minerva_nss.fit.run_fits --catalog <catalogue.fits> --id <id> --priors minerva_nss/prior_files/priors_mytest.toml
```

Common edits:

| To do this | Write this |
|---|---|
| fix every galaxy at one redshift | `zred = { fixed = 2.31 }` |
| fix each galaxy at its catalogue spec-z | `zred = { fixed = "catalog", column = "z_spec" }` |
| flat prior in log M (ready-made: `minerva_nss/prior_files/priors_tophat.toml`) | `logmass = { prior = "uniform", bounds = [6.0, 12.5] }` |
| the COSMOS2020 mass function (Weaver+23) instead of Leja+20 (ready-made: `minerva_nss/prior_files/priors_cosmos2020.toml`) | `mass_function = "cosmos2020"` in the `logmass` line |
| the mass function made flat in log M below another break: its completeness limit, its knee, or another log M (ready-made: `minerva_nss/prior_files/priors_leja20_flat_below_*.toml`, `minerva_nss/prior_files/priors_cosmos2020_flat_below_*.toml`) | `flat_below = "completeness"`, `"knee"` or e.g. `8.5` in the `logmass` line |
| the Leja+20 mass function at every mass (ready-made: `minerva_nss/prior_files/priors_prod_20261116.toml`, the production prior until 2026-12-15) | drop `flat_below = 9.0` from the `logmass` line |
| redshift prior weighted by galaxy counts (comoving volume × the mass function integrated over the mass range; ready-made: `minerva_nss/prior_files/priors_*_counts*.toml`) | `zred = { prior = "galaxy_counts", bounds = [0.001, 15.0] }` (needs `logmass` with a mass function) |
| free [α/Fe] (ready-made: `minerva_nss/prior_files/priors_afe_free.toml`) | `afe = { prior = "uniform", bounds = [-0.2, 0.6] }` |
| no A_V cap | `av_cap = "none"` |
| fix any other parameter | `name = { fixed = value }` |

Prior kinds for ordinary parameters: `uniform`, `log_uniform`, `truncnormal` (`mu`, `sigma`),
`log_truncnormal`, `log_flat_gauss_tail` (`x0`, `sigma`). Redshift, mass, stellar metallicity
and the SFH are chained (mass depends on z, metallicity on mass, SFH on both) and accept only
the kinds listed at the top of `read_prior_file.py`.

`priors_tophat.toml`, `priors_afe_free.toml` and the eleven `leja20_*.toml` / `cosmos2020*.toml` files are
candidates, not adopted. `priors_efsps_original.toml` and
`priors_prod_20261113.toml` reproduce earlier settings.

Four things to know:
- The A_V cap acts on mass and dust together. With the cap on, a flat prior in log M is not
  flat in effect: low masses lose the part of the dust range above the cap (about a factor 3
  below 10^8). Write `av_cap = "none"` for a prior that is flat in log M at every dust value.
- The cap needs the default sampling, where mass is integrated out. Scripts that sample mass
  directly (`--mass-coord cdf`) refuse a prior file with the cap on.
- Do not use `--mass-prior exact` with the COSMOS2020 or any `flat_below` prior: it is not yet
  refused there, and would run the table anyway while recording "exact".
- Editing a prior file does not redo fits already finished in a run folder. Give an edited
  prior a new file name, so its fits go to their own folder (`<RUN>/<PRIOR>/`).

A fit made before prior files existed has no stored prior. Postprocessing or spectra for it
need `--priors FILE`, and the file is refused if it contradicts the settings the old fit
recorded.

## 5. Run many galaxies on Blanca

A run is a task list, one line per fit: `CATALOG ID PRIOR SEED`, where PRIOR is the name of a
file in `minerva_nss/prior_files/`. A job array works through it, 20 fits at a time per node, with spectra made
on the same cores as each fit finishes (at most 4 at once, for memory). The fits are run by
worker processes (`minerva_nss.fit.run_fits --worker`), each fitting up to 10 galaxies one after another
(`WORKER_FITS`) and compiling only for the first, which saves about a sixth of the time per
fit; each fit still gets its own files, log and exit code, exactly as the one-galaxy command
of §3 makes them. Each array element
restarts itself after preemption or a time limit and redoes only what is missing, so the same
four steps apply whatever happens in between. One command, `nss-run`
(`python -m minerva_nss.production_run.nss_run`), does them:

1. `nss-run init my_config.toml` (under a minute): copy `config_example.toml`, set the run
   name, catalogue, band set, prior file and results root, and `init` makes the run folder with
   its task list (the catalogue's `use_phot = 1` galaxies) and its run config,
   `config_used.json`: one small JSON that fixes the task list, the catalogues, the band set,
   the sampler and product settings, the prior files, the seed, the code commits, the emulator
   and the library versions;
2. `nss-run submit <run folder>` (seconds): submits only the array elements with work left;
   every fit is made under the run config, and an element whose node, files or settings do not
   match it stops before any work;
3. `nss-run status <run folder>` (about 10 s): one line per element, the totals, the problems
   with their reasons and the next step;
4. `nss-run collect <run folder>`: the release files of each field (`make_catalog.py`).

`submit` and `status` run through `srun` on `blanca-casa`, not on the login node. The commands
are in [`blanca/README.md`](blanca/README.md), "A production run: `nss-run`"; the steps by
hand are under "The run config" there.

**Where the results are.** Each element works on its node's own disk and packs its finished
fits into one file on the shared filesystem, `RESULTS_ROOT/<RUN>/shards/<first>-<last>.tar`
(task-list lines first to last), with an index next to it, `<first>-<last>.idx.json`, that
lists every fit in it. The tar is an ordinary uncompressed tar; inside it each fit has the
usual files under `<PRIOR>/`: `<ID>_<PRIOR>_<BANDSET>_seed<S>.json`, `.log`, `_post.h5` (a fit
that was not postprocessed has `_draws.npz` instead). The run's config is
`RESULTS_ROOT/<RUN>/config_used.json`.
`pipeline_status.py` and `make_catalog.py` read the fits inside the shards directly, so
nothing needs unpacking. Runs made before shards (one file per fit in `RESULTS_ROOT/<RUN>/<PRIOR>/`)
and before run configs (names `<ID>_<PRIOR>_seed<S>`, no band set) are still read the same way.

**The release files.** `make_catalog.py` gathers the fits into what team members download: the
SPS catalogue (FITS), `quant_<prior>.h5` (percentiles of everything) and `sfh_<prior>.h5`, and,
in parts of 30,000 galaxies, `chains_<prior>_part<NNN>.h5` (1,000 draws per galaxy as plain
numbers; p(z) is the histogram of z) and `spec_<prior>_part<NNN>.h5` (observed and model
photometry, best-fit spectrum and its 16/50/84th percentiles, wavelength grid). The catalogue's `part`
column says which part holds a galaxy. [`examples/plot_galaxy.py`](examples/plot_galaxy.py)
(and the same cells as `examples/plot_galaxy.ipynb`) plots a galaxy's spectrum, photometry, SFH
and p(z) from them with numpy, h5py, astropy, matplotlib and sedpy; no per-fit file and none
of this code is needed.

**One fit's file.** `_post.h5` holds everything a fit made, for the pipeline: percentiles of
every parameter and derived quantity (from the full posterior), the SFH, the best fit, the
photometry fitted, the spectra (best fit and 16/50/84th percentiles over the draws, each draw at
its own redshift; float32 to 0.1%, in observed-frame bins at R ≈ 1000 up to 30 µm that keep the
flux; the grid is not stored per fit: `minerva_nss/data/spectrum_wavelength_obs_R1000.npz`, named
by the sha1 in the spectra group's attributes), and the stored posterior.

**Reading a fit's posterior.** The group `posterior/` of `_post.h5` holds 2,000 weighted points,
not equal-weight draws, so never take `np.percentile` of them. Use the reader:

```python
from minerva_nss.products import posterior_store
d = posterior_store.load_draws("<ID>_<PRIOR>_<BANDSET>_seed0_post.h5")
d.percentiles("zred")            # 16, 50, 84
d.prob("zred", 9)                # P(z > 9)
d.pz(edges)                      # p(z) on your grid
d.solutions()                    # redshift solutions and their shares
d.percentiles("stellar_mass")    # also mwa, sfr_10myr/30myr/100myr, ssfr_*, loglike
d.equal_weight_draws(1000)       # ordinary samples, if you want them
draws = posterior_store.read_draws("<ID>_<PRIOR>_<BANDSET>_seed0_post.h5")   # the file's 1,000 draws
```

The same calls read a `_draws.npz` and the files of older fits (format 3: the posterior is in
their `_draws.npz`, or 4,000 equal-weight draws in older ones).

**A new prior without refitting.** `python -m minerva_nss.products.reweight RESULTS --prior minerva_nss/prior_files/priors_NEW.toml` applies
a new redshift or mass prior to finished fits. It writes the re-weighted numbers and a task
list of the fits that must be refitted instead (those that keep less than half of their
effective sample size; a few percent, more at z > 4).

**Read one fit back** (anywhere with `tar`, e.g. on the Mac after the rsync of
[`blanca/README.md`](blanca/README.md)):

```bash
tar -tf shards/<first>-<last>.tar | head
tar -xOf shards/<first>-<last>.tar <PRIOR>/<ID>_<PRIOR>_<BANDSET>_seed<S>.json
tar -xf shards/<first>-<last>.tar <PRIOR>/<ID>_<PRIOR>_<BANDSET>_seed<S>_post.h5
```

The first lists the members, the second prints a fit's summary, the third writes its
`_post.h5` into `<PRIOR>/` in the current folder. `tar -xf shards/<first>-<last>.tar` unpacks
a whole element into the per-file layout. A fit packed twice (before and after its spectra)
appears twice in the tar: `tar -x` keeps the later copy, which is the one the index names, and
`tar -xO` prints both, the later last.

Two rules: never change `CHUNK` (fits per element) within a run, because an element whose
lines overlap an existing shard with other bounds refuses to start; and never `tar` on Blanca:
copy the shards back as they are.

The exact commands, where results go and how to copy them back are in
[`blanca/README.md`](blanca/README.md). Without the driver, `catalog_runs.sbatch` builds
each field of a run from the run config's catalogues, and a second submission carries on
where the first stopped. The packed layout passes every test on the Mac and was run twice
on Blanca, 100 elements and 2,000 fits each (2026-12-07): short fits first (36 min),
then production-length fits (32 min; postprocessing 2.7 s per fit; all fits done with
spectra). Each job asks for 40 GB of memory (4 spectra and 16 fits at their measured peaks);
the second run used at most 28.6 GB, and a test with worker processes and spectra (2026-12-08)
31.9 GB.

## 6. Reproduce a fit

The fit JSON holds everything needed: catalogue path, id, bands used, seed, sampler settings,
the complete prior with its sha256, the commits of this code and efsps-photfit, the emulator's
md5 and the library versions. Two fits agree if those agree. `python -m minerva_nss.priors.show_prior FILE`
prints a prior file's sha256 to compare with the one in a JSON.

## 7. Tests

Every test prints `RESULT: PASS` or `FAIL`. Run the ones that cover what you changed, on
galaxies from low to high redshift, from the repository root (e.g. `python tests/test_read_prior_file.py`). Tests that
use the private MINERVA catalogue subsets read them from `$NSS_PRIVATE/catalogs`:

| Changed | Run |
|---|---|
| a prior file, `read_prior_file.py` or `show_prior.py` | `tests/test_read_prior_file.py`, `tests/test_apply_priors.py`, `tests/test_jax_prior_transform.py` |
| the likelihood or emulator | `tests/test_jax_loglike.py`, `tests/test_mass_integrated_likelihood.py` |
| the sampler (`sampler.py`, `async_update.py`) | `tests/test_run_fits.py`, `tests/test_async_update.py`, `tests/test_lockstep_wiring.py`, `tests/test_fit_guards.py` |
| the dust cap | `tests/test_dust_prior.py` |
| postprocessing, spectra, catalogue | `tests/test_postprocess.py`, `tests/test_generate_spectra.py`, `tests/test_refusals_and_records.py` |
| the stored posterior or a new prior on finished fits (`posterior_store.py`, `reweight.py`) | `tests/test_posterior_store.py`, `tests/test_reweight.py` |
| the shared helpers (`utils.py`) | `tests/test_utils.py` (seconds) |
| catalogue reading or refusals (`read_photometry.py`, `read_prior_file.py`) | `tests/test_read_prior_file.py`, `tests/test_refusals_and_records.py` |
| worker processes (`--worker`, `fit_engine.py`) | `tests/test_compile_once.py` (~10 min) |
| job scripts, status or shards | `tests/test_pipeline_status.py` (~1 min), `tests/test_shard_readers.py` (seconds), `tests/test_fit_guards.py`; on the Mac, `blanca/rehearsal/rehearse.py` (~3–4 min), `blanca/rehearsal/lock_race.sh` (~20 s), `blanca/rehearsal/helpers_test.sh` (~2 s); commands in `blanca/README.md` |
| a new environment | `python -m minerva_nss.production_run.check_setup` (§2) |

## 8. Known limits

- Photo-z: on the spec-z benchmark NSS has ~10% outliers against eazy's ~7%. The difference is
  in galaxies with more than one redshift solution; single-solution galaxies do as well as
  eazy. At z > 9 redshifts read high by ~0.25.
- The emulator is accurate to ~0.02–0.05 mag and will be replaced by a retrained one before
  production; fits made with different emulators are not comparable.
- Never fit sources with `use_phot = 0`.
- Running at scale (§5) was run twice on Blanca at 100 elements (2026-12-07), the second time
  with production-length fits, before the fits ran as worker processes. Not yet shown there:
  runs lasting hours with ~95 elements at once and packed files of hundreds of MB. The
  restart test with kills passed on the code with worker processes (one job element,
  2026-12-08).
