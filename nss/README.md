# MINERVA SED fitting with NSS + E-FSPS: user guide

**2026-12-07.** The prior file (`--priors`) is tested on the Mac and not yet run on Blanca. For history, measurements and the to-do list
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
| Priors | one text file per run, `priors/<name>.toml` (§4). Default: `priors/production.toml`, 26 free parameters |
| Sampler | nested slice sampling (blackjax), 1000 live points, 32 slice steps per new point, started from the best 1000 of 10⁶ prior draws; stellar mass is integrated out analytically during sampling and drawn afterwards |
| Cost | ~6–9 min per galaxy on one Blanca core; each fit uses exactly one core |

Same inputs and same `--seed` give the same fit (logZ equal to 1e-13 across CPU types).

## 2. Set up

```bash
git clone -b nss-efsps https://github.com/wrensuess/prospector_minerva.git
git clone https://github.com/jrleja/efsps-photfit.git && git -C efsps-photfit checkout 6d5ab6d
python3.11 -m venv ~/envs/nss
~/envs/nss/bin/pip install -r prospector_minerva/nss/blanca/requirements_nss.txt
export EFSPS_PARENT=$PWD/efsps-photfit
```

On an Intel Mac pip cannot install jax; use the conda recipe in [`HANDOFF.md`](HANDOFF.md) §3.
Check the install from `nss/` (a few minutes; each must end `RESULT: PASS`):

```bash
python test_tabulated_mass_prior.py
python test_jax_loglike.py --n 2000 --n-fixed 200
python test_jax_prior.py --n 5000 --n-fixed 500
```

MINERVA photometry is not in this public repo. Ask Wren for the catalogues.

## 3. Fit one galaxy

```bash
python nss_jax.py --catalog <catalogue.fits> --id <id> --seed 0 --out results --tag test
```

That is the production setting; no other option is needed. It reads every band the emulator
knows, without MIRI. Add `--include-miri` only for the MIRI run (mophongo fluxes, error never
below the aperture error). Add `--priors priors/<name>.toml` to use another prior file.

Outputs in `results/`:

| File | Content |
|---|---|
| `<id>_<tag>.json` | summary: `status` (`ok`, or why not), logZ, percentiles of every parameter, bands used, **the full prior and its hash**, code and emulator versions, CPU, timings |
| `<id>_<tag>_post.h5` | products: parameter percentiles, SFH, stellar mass, SFRs, model photometry, 1000 posterior draws with their likelihood, the observed photometry as fitted; spectra once `spectra_nss.py` has run |
| `<id>_<tag>.npz` | every weighted sample (~14 MB); skip with `--no-full-npz` |
| `<id>_<tag>.log` | the fit's log |

Only a fit with `"status": "ok"` is used downstream.

## 4. Priors

**The prior file is the whole prior.** Every model parameter has exactly one line in it, free
with its prior and bounds or fixed at a value, grouped as `[redshift]`, `[stars]`, `[dust]`,
`[agn]`, `[nebular]`. Nothing comes from code defaults, and a file the code cannot honour
exactly is refused with a message naming the line.

See what a file means, after the emulator's range is applied:

```bash
python fit_config.py show priors/production.toml --plot prior.png
```

### The production prior in words

| Parameter(s) | Prior |
|---|---|
| Redshift | uniform, 0.01–15 |
| Stellar mass (log M formed) | Leja+20 mass function at the galaxy's z, normalised over 6–12.5 at each z (held at its z = 0.2 form below 0.2 and its z = 3 form above 3) |
| Stellar metallicity | normal around the Gallazzi+05 mass–metallicity relation |
| SFH (9 ratios of adjacent bins) | Student-t (scale 0.3) around the history Prospector-β expects at that z and mass |
| [α/Fe] | fixed at 0 |
| Dust attenuation: τ_V (`dust2`) | uniform 0–4, with a cap at low mass: A_V ≲ 0.5 mag at log M ≤ 7, 1 mag at 8, no cap from 9 (soft edge, 0.22 mag) |
| Dust slope; birth-cloud fraction | uniform −1 to 0.4; normal (1, 0.3) on 0–2 |
| Dust emission (U_min, q_PAH, γ) | broad truncated normals, as in the production Prospector fits |
| AGN fraction | flat in log f_AGN up to 0.1, then a 0.25-dex fall-off (7% of the prior above 0.1); torus τ log-uniform 5–150 |
| Nebular (gas Z, log U, density, three ionising-spectrum offsets) | uniform |

Why the two non-standard pieces exist: the A_V cap removes a false solution that put z > 5.5
galaxies at z ≈ 0.2 as dusty dwarfs; the AGN fall-off stops a free AGN from sending dusty
high-z galaxies to low z. Both leave the prior flat where real galaxies are.

### Change a prior

Copy the file, edit one line, check it, fit with it:

```bash
cp priors/production.toml priors/mytest.toml
python fit_config.py show priors/mytest.toml --diff priors/production.toml
python nss_jax.py --catalog <catalogue.fits> --id <id> --priors priors/mytest.toml
```

Common edits:

| To do this | Write this |
|---|---|
| fix every galaxy at one redshift | `zred = { fixed = 2.31 }` |
| fix each galaxy at its catalogue spec-z | `zred = { fixed = "catalog", column = "z_spec" }` |
| flat prior in log M (ready-made: `priors/tophat.toml`) | `logmass = { prior = "uniform", bounds = [6.0, 12.5] }` |
| free [α/Fe] (ready-made: `priors/afe_free.toml`) | `afe = { prior = "uniform", bounds = [-0.2, 0.6] }` |
| no A_V cap | `av_cap = "none"` |
| fix any other parameter | `name = { fixed = value }` |

Prior kinds for ordinary parameters: `uniform`, `log_uniform`, `truncnormal` (`mu`, `sigma`),
`log_truncnormal`, `log_flat_gauss_tail` (`x0`, `sigma`). Redshift, mass, stellar metallicity
and the SFH are chained (mass depends on z, metallicity on mass, SFH on both) and accept only
the kinds listed at the top of `fit_config.py`.

`tophat.toml` and `afe_free.toml` are candidates, not adopted. `efsps_original.toml` and
`prod_20261113.toml` reproduce earlier settings.

Three things to know:
- The A_V cap acts on mass and dust together. With the cap on, a flat prior in log M is not
  flat in effect: low masses lose the part of the dust range above the cap (about a factor 3
  below 10^8). Write `av_cap = "none"` for a prior that is flat in log M at every dust value.
- The cap needs the default sampling, where mass is integrated out. Scripts that sample mass
  directly (`--mass-coord cdf`) refuse a prior file with the cap on.
- Editing a prior file does not redo fits already finished in a run folder. Give an edited
  prior a new file name, so its fits go to their own folder (`<RUN>/<PRIOR>/`).

A fit made before prior files existed has no stored prior. Postprocessing or spectra for it
need `--priors FILE`, and the file is refused if it contradicts the settings the old fit
recorded.

## 5. Run many galaxies on Blanca

A run is a task list, one line per fit: `CATALOG ID PRIOR SEED`, where PRIOR is the name of a
file in `priors/`. A job array works through it, 20 fits at a time per node, then makes
spectra. Each array element restarts itself after preemption or a time limit and redoes only
what is missing, so the same three steps apply whatever happens in between:

1. submit the array (`blanca/tasklist_layout.sbatch`);
2. check it (`pipeline_status.py`, through `srun` on `blanca-casa`, not on the login node);
3. build the catalogue (`blanca/catalog_runs.sbatch`, which runs `make_catalog_nss.py`).

The exact commands, where results go and how to copy them back are in
[`blanca/README.md`](blanca/README.md). Not built yet: a single driver that writes the task
list from a catalogue and submits only what is missing (plan task O2), and packed output files
(O3); until O3 is in, runs of more than a few thousand fits are slowed by the shared
filesystem.

## 6. Reproduce a fit

The fit JSON holds everything needed: catalogue path, id, bands used, seed, sampler settings,
the complete prior with its sha256, the commits of this code and efsps-photfit, the emulator's
md5 and the library versions. Two fits agree if those agree. `fit_config.py show FILE` prints a
prior file's sha256 to compare with the one in a JSON.

## 7. Tests

Every test prints `RESULT: PASS` or `FAIL`. Run the ones that cover what you changed, on
galaxies from low to high redshift:

| Changed | Run |
|---|---|
| a prior file or `fit_config.py` | `test_fit_config.py`, `test_nss_priors.py`, `test_jax_prior.py` |
| the likelihood or emulator | `test_jax_loglike.py`, `test_mass_marginal.py` |
| the dust cap | `test_dust_prior.py` |
| postprocessing, spectra, catalogue | `test_postprocess_nss.py`, `test_spectra_nss.py` |
| job scripts or status | `test_pipeline_status.py`, `test_fit_guards.py` |

## 8. Known limits

- Photo-z: on the spec-z benchmark NSS has ~10% outliers against eazy's ~7%. The difference is
  in galaxies with more than one redshift solution; single-solution galaxies do as well as
  eazy. At z > 9 redshifts read high by ~0.25.
- The emulator is accurate to ~0.02–0.05 mag and will be replaced by a retrained one before
  production; fits made with different emulators are not comparable.
- Never fit sources with `use_phot = 0`.
