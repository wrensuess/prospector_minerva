# NSS fitter: current status

**As of 2026-12-17.** The current state of the NSS fitter (blackjax nested slice sampling
with the E-FSPS emulator; branch `nss-efsps`, package `minerva_nss/`). What is left and in
what order: [`PRODUCTION_PLAN.md`](PRODUCTION_PLAN.md). Setup, code map, rules and pitfalls:
[`HANDOFF.md`](HANDOFF.md). How to fit a galaxy: [`README.md`](README.md).

This repo is public: MINERVA ids are fine here; photometry and per-galaxy results stay in
the private `nss_private_handoff/` (§5).

## 1. Where NSS stands

- **Works today:** with the redshift free, fits find every redshift solution and agree
  between seeds on the 21 hard test galaxies (§2.3). Every prior is in one readable file.
  Each fit postprocesses itself; spectra and the release files follow. Jobs restart until
  every fit is done, write on the node's own disk and pack one file per array element. Two
  Blanca runs of 2,000 fits passed (§2.5).
- **Run once on Blanca, on 60 fits:** the driver `nss-run`, the run config with band set
  `bb_mb`, the compact per-fit file and the catalogue builder (§2.5). The code as a
  package is not yet compared there (§3.3).
- **Open:** photo-z trails eazy (8.7% outliers against 6.3% on the stage-2 set; §2.4,
  §3.5); the split between two redshift solutions moves between seeds by more than any
  quoted error (§3.2); a narrow solution is found by only some seeds in a few galaxies
  (§3.4); NSS reads high at z ≥ 9 until the retrained emulator (§3.6, §3.7); BB-only and
  MIRI band sets and a random sample are not validated (§3.8); the products are built in
  part (§3.9).

## 2. Current settings and numbers

The measurements in §2.2–§2.6 and §3.1–§3.4 were made with the production prior of their
time, called "Leja+20 at every mass" here (now `priors_prod_20261116.toml`), unless a row names
another prior. "Production" is today's prior (§2.1).

### 2.1 Production settings

| What | Setting |
|---|---|
| Model | efsps-photfit model (Joel Leja), E-FSPS emulator w256 (about ±2.5%), 26 free parameters, AGN free, [α/Fe] fixed at 0 |
| Sampler | blackjax nested slice sampling: 1000 live points, 100 deleted per iteration, 32 inner slice steps |
| Start | the best 1000 of 10⁶ prior draws; positions of those plus the next 10,000 are stored (`--keep-discards`); the other 989,000 are represented by 10,000 of them picked in proportion to their weight (`--resample-dropped`) |
| Band set | `--band-set bb_mb` by default: the HST and JWST wide bands and F410M (BB) plus the other NIRCam medium bands (MB), no MIRI. `bb` is BB only; `bb_mb_miri` adds the MIRI mophongo fluxes. The lists are in `read_photometry.py` (plan §3); a band column in no list is refused. The band set is part of every fit's name |
| Stored posterior | 2,000 weighted points per fit (`--save-draws 2000`), each kept with chance ∝ weight^0.7 so that low-weight tails survive for re-weighting; all parameters, five derived quantities, log L and a weight; 0.14 MB, inside the per-fit file (§2.6). Read it only with `posterior_store.load_draws` |
| Per-fit file | one `<ID>_<PRIOR>_<BANDSET>_seed<S>_post.h5` per fit (format 4), 0.26 MB in a shard (251–268 kB on 7 fits; 0.42 TB for 1.63M fits): percentiles from the full posterior, the stored posterior, 1,000 equal-weight draws kept as rows of it, best fit, SFH, the photometry fitted, spectra. Beside it the fit's `.log` and `.json`; the JSON's `diagnostics` hold the insertion-rank test, a summary of the slice chains and the redshift-solution table of the stored posterior (2.6 kB). A fit that was not postprocessed has `_draws.npz` instead |
| Stored spectra | the best fit and the 16/50/84th percentiles over the 1,000 draws, each draw at its own redshift, on one observed-frame grid of 6,285 bins (R ≈ 1000 from 0.1 to 30 µm, R ≈ 100 beyond; `minerva_nss/data/spectrum_wavelength_obs_R1000.npz`), float32 in maggies to 0.1%. Synthetic photometry from them agrees with the full-resolution spectrum within 1.1 mmag. Rest-frame magnitudes come from the full-resolution spectrum |
| Release files | one set per field, self-contained (`make_catalog.py`), from the fits the run config's task list names for that field's catalogue; a run folder may hold several fields. The build resumes where it stopped and lists every unusable fit in `refit_list.txt`. The SPS catalogue, `quant_` and `sfh_`, and `chains_` (1,000 draws × 35 columns) and `spec_` (photometry, best-fit spectrum and its percentiles, the wavelength grid) in matching parts of 30,000 galaxies. For COSMOS's 219,770 galaxies about 24 GB, 6 GB and 1 GB for the rest. `examples/plot_galaxy.py` plots a galaxy from them with h5py, astropy and sedpy only |
| Stellar mass | integrated out of the likelihood on a tabulated mass prior, then drawn back for every posterior sample |
| Prior file | `minerva_nss/prior_files/priors_production.toml` (sha256 `85fa9631…`) |
| Redshift and mass priors | z uniform on [0.001, 15] (the emulator covers 0.01–15); the Leja+20 mass function, held at its z = 0.2 and z = 3 forms, above 10⁹ M☉ and flat in log M below it (formed mass; the choice for now, §3.5); log M 6–12.5. With the A_V cap, the prior on log M a fit uses is not flat below 10⁹ (§3.5) |
| Dust and AGN priors | dust2 flat below a low-mass A_V cap (0.5 mag at log M ≤ 7, 1 mag at 8, none from 9); dust emission as production; AGN fraction flat in log up to 0.1, then a 0.25-dex half-Gaussian tail |
| SFH and nebular | 10 SFH bins, ratios clipped to ±4; nebular parameters free |
| Guards | at most 5000 iterations and 5400 s of sampling; each fit ends with a status (ok, timed_out, capped, nonfinite, bad_input) |
| Network precision | float64 today. Production runs the hidden layers in float32, switched at Gate A with the new emulator (plan S4): 8% faster in the one measurement (§2.2) |
| Sampler strategy | asynchronous slice chains (`--strategy async`, the default): blackjax's slice algorithm and random numbers, each chain moving on when it is ready; the same fits, 1.5–2× faster (§2.2). blackjax's own chains in lockstep stay selectable (`--strategy blackjax`) |
| Run config | one JSON per run, `config_used.json` (`run_config.py write`): run name and results root, task list, catalogues with checksums, selection `use_phot = 1`, band set and filter list, sampler and product settings, prior files with hashes, seed, code commits, emulator and library versions. Every fit, the status check and the job's start check compare with it; what differs is refused and the job stops, with no refit by itself. A finished fit made under another run config or none has the state OTHER_CONFIG |
| Job layout | submitted with `CONFIG_USED=<file>` (a resubmission needs only RUN); task lines `CATALOG ID PRIOR SEED`; 21 cores per job (20 fits + load balancer); queue workers of at most 10 fits; spectra in the same pool, at most 4 at once; `EXTRA` adds options to the defaults. The driver `nss-run` writes the task list and run config from a `config.toml` and gives an array element 200 fits, or more so that a run needs at most 1,000 elements (UDS: 999 elements of 230) |
| Job limits | 40 GB; 8 h; no fit starts within 1800 s of the time-limit signal; finished fits packed every 600 s |
| Where results go | node-local disk during the job; one shard per element, `RESULTS_ROOT/<RUN>/shards/<first>-<last>.tar` + `.idx.json`, and the run's `config_used.json` beside them |
| CPU types | `epyc9354\|gold5418y\|5418y\|milan\|icelake\|rome\|cascadelake`; Gold 6130 and E5-2680 v4 (1.7–1.85× slower) stay out |
| Seed | every galaxy of a run at the run config's seed, 0 in production. The 1% second-seed spot check is a run of its own at seed 1 under its own run config (`run_config write --spot-check-of`); its galaxies are picked by a hash of field and id |

### 2.2 Cost per fit and memory (one core per fit)

| Quantity | Value | Measured on |
|---|---|---|
| Whole fit in the production layout (asynchronous chains in queue workers), mixed CPU types | 4.9 core-min per fit (stage 2), 3.9 (stage 3, fainter), 4.7 with MIRI; spectra not made | jobs 30199982, 30199983, 30200034: 36,739 fits, 2.9k core-hours (sacct) |
| The same on one CPU type, median | 2.6 min (156 s) on EPYC 9354; 6.9 min (415 s) on Gold 6230 | jobs 30190295/30190304, 30190308/30190309 |
| Gain from the layout, same results | asynchronous chains: whole fit 1.99× faster on EPYC 9354, 1.53× on Gold 6230; queue workers: 0.83 of the time of one process per fit | the same jobs; jobs 30186452/3, 114 paired fits |
| Per CPU type, time per iteration against EPYC 9354 | EPYC 7542 1.36, Gold 5418Y 1.36, Gold 6258R 1.50, Gold 6230 1.98 | 1,616 fits on full nodes |
| Postprocessing | 2.7 s median | job 30166511; not remeasured with the compact per-fit file |
| Spectra | 15.6 s per galaxy median | job 30165525; not remeasured with the binned grid |
| Per-fit diagnostics | under 0.1 s per fit; whole fit 1.005 ± 0.032 of the time without them | the Mac, 4 pairs at production settings; one core not measured |
| Catalogue build of one field | about 80 fits per s with 8 processes, so about 50 min for 230,000 fits; 1–1.5 h expected on Blanca; peak memory 2.0 GB | the Mac, 4,000 fits with spectra; not measured on Blanca |
| Driver on a full field | set-up 7 s; `status` 6 s before any fit, about 10 s with every fit finished | the Mac: UDS's 229,769 galaxies from the real catalogue; finished fits faked |
| float32 network | ×0.92 total wall; log Z, z50 and log M within seed noise | jobs 29643430/2, Gold 6230, 20 fits of one galaxy |
| Memory per fit / per spectra process | 1.48 GB median, 1.77 max / up to 3.09 GB | jobs 30186454/5, 840 fits |
| Job peak, 20 fits plus spectra | 34.5 GB median, 37.4 GB at most of the 40 GB | job 30199982 (sacct) |
| Interruptions on the preemptable queue | one per about 18–21 element-hours; about 0.9% of core time | 88 interruptions |

The production estimates in the plan (§1 there) are these numbers scaled, not a measurement
at scale.

### 2.3 Convergence across seeds

Test set: 21 galaxies × 20 seeds, chosen to be hard: 9 UDS galaxies (1174326, 1113001,
1169924, 1212906, 1192179, 1198917, 1241601, 1197855, 1152437; z 0.44–6.1) and 12 COSMOS
galaxies with a strong second redshift solution (ids in private
`bimodal_cosmos_test12.csv`). The acceptance criteria are in the plan (§3 there).

| Measure | Value | Measured on |
|---|---|---|
| R̂, median parameter, median galaxy | 1.004 | job 30186455, 420 fits |
| Hardest galaxy, COSMOS 2137258 | worst R̂ 1.048; solution-weight scatter 0.16 | same |
| Solution-weight scatter, the 10 galaxies with more than one solution, median [worst] | 0.030 [0.16]; 9 of 10 within the 0.10 criterion | same, 200 fits |
| R̂, worst parameter, median galaxy [worst] | 1.008 [1.029] | 32-step scan, 420 fits |
| log Z scatter between seeds / quoted error, median | 1.82 | weekend run, 420 fits |

Why 32 inner steps: over 16, 25, 32, 52 and 78 steps, cost per fit goes as (k + 8.6) and
seed scatter as 1/√k down to about 32; below that the hardest galaxies break in R̂ (k = 16:
up to 1.075). Their solution weights scatter only a little more (worst 0.14 at 16 steps
against 0.12 at 32, in coarse redshift bins).

### 2.4 Photo-z on the Z1 benchmark

Z1: every DJA v4.5 grade-3 spec-z on a `use_phot = 1` MINERVA source in UDS, COSMOS and EGS
(9,642 galaxies; 335 at z ≥ 7, 42 at z ≥ 9, 8 at z > 11), split by id hash into a tuning
and a confirmation half. Fitted under Leja+20 at every mass, without MIRI (9,642) and with
MIRI (6,871; "combined" takes the MIRI fit where it exists). eazy used no magnitude prior
and fitted MIRI. These fits predate the stored-draw fixes (§3.1) and the UVIS bands (§3.9).

| Sample (outliers \|dz\|/(1+z) > 0.15; σ_NMAD) | NSS without MIRI | NSS combined | eazy |
|---|---|---|---|
| Validation sample, 8,384 (≥ 2 ACS and ≥ 6 medium bands) | 10.31%; 0.0166 | 9.73% | 6.74%; 0.0137 |
| Single-solution galaxies (77%) | 2.7% | | 3.1% |
| Multi-solution galaxies | 39% | | 20% |

- **Where the gap is:** in multi-solution posteriors. The largest class is Lyα ↔ Balmer
  break confusion (367 of 864 outliers); 784 of the 864 have the true z in the posterior,
  so it is priors and model, not discovery.
- **By redshift:** at z ≥ 9 NSS reads high, median dz/(1+z) +0.023 (eazy −0.013; §3.6).
  NSS's rates per z bin are in private `benchmark/v45/`.

**Mass and redshift priors, refitted (stage 2).** 4,362 Z1 galaxies under five priors,
without MIRI, same seed (job 30199982). Outliers and σ_NMAD from the 4,163 of the tuning
half; the z ≥ 9 and faint counts from all 4,362.

| Prior | Outliers | σ_NMAD | Real z ≥ 9 missed, of 38 | Wrong photo-z ≥ 9 picks (confidently wrong) | Faint true z < 1 missed, of 75 |
|---|---|---|---|---|---|
| Leja+20 at every mass | 10.26% | 0.0165 | 4 | 15 of 51 (3) | 3 |
| **production:** Leja+20, flat below 10⁹ | 8.72% | 0.0166 | 3 | 18 of 57 (6) | 5 |
| Leja+20, flat below the knee | 8.67% | 0.0165 | 3 | 21 of 61 (7) | 7 |
| uniform log M (`priors_tophat.toml`) | 8.72% | 0.0165 | 2 | 20 of 61 (7) | 7 |
| Leja+20 × galaxy counts in z | 10.67% | 0.0167 | 5 | 8 of 44 (2) | 1 |
| Leja+20 + the n(z) of Wang+23 (Prospector-β; re-weighted) | 11.63% | 0.0171 | 5 | 6 of 40 (2) | 3 |
| eazy (4,151 have a fit) | 6.34% | 0.0135 | 4 | 5 of 37 | 7 of 74 |

- **Seed noise:** 2σ on a change in outliers is 13 galaxies (0.32 points); the flat priors'
  64–66 fewer outliers are far outside it.
- **Where the gain is:** at true z 1.5–7 and fainter than F444W = 26. z 9–11 and z > 11
  hold 16 and 5 tuning-half galaxies, too few to read.
- **z ≥ 9 failures, the same under every prior:** missed z ≥ 9 galaxies are fitted as
  low-mass galaxies at z 1.5–3.5; wrong z ≥ 9 picks are real z 6.7–8.5 galaxies.
- **MIRI** (uniform log M refitted with MIRI, 3,101 pairs): 8.2% with, 8.3% without.
- Production dynesty + Parrot on the same 4,163 (2,783 have a fit): 10.74%, σ_NMAD 0.0197.

**The same priors on the catalogue (stage 3).** 1,611 random `use_phot = 1` galaxies
without a spec-z, weighted to the catalogue (job 30199983). No truth: it measures how much
the prior decides.

| Prior | Photo-z moved by > 0.15 (1 + z) | Share at photo-z > 7 | Disagrees with eazy by > 0.15 (1 + z) |
|---|---|---|---|
| Leja+20 at every mass | 0.4% (another seed) | 1.7% | 48.0% |
| **production:** Leja+20, flat below 10⁹ | 31% | 3.5% | 43.8% |
| Leja+20, flat below the knee | 32–33% | 5.2% | 43.7% |
| uniform log M | 33% | 5.1% | 44.0% |
| Leja+20 × galaxy counts in z | 15–16% | 0.8% | 49.7% |

- The moves under the flat priors are upward, and 95% are fainter than F444W = 27. eazy
  puts 4.9% of the catalogue at z > 7.
- **Stellar mass at unchanged redshift:** production raises log M by 0.13 dex below 10⁸ and
  0.06 dex at 10⁸–10⁹.

**By re-weighting only, not refitted:** NSS's own per-band zero points gain about 1 point
(most of the σ_NMAD gap); a 2–3% error floor 0.3–0.6.

### 2.5 Scale tests passed

| Test | Jobs | Fits | Result |
|---|---|---|---|
| Z1 benchmark | 29896834, 29897295 | 9,642 + 6,871 | all ok; exposed the filesystem slowdown (§4) |
| Load test, 100 elements | 30165525 | 2,000 | all ok with spectra |
| Second run, production-length fits | 30166511 | 2,000 | all ok; 3 real preemptions requeued and finished |
| Asynchronous chains against blackjax in queue workers | 30190295/30190304, 30190308/30190309 | 1,068 | all 534 same-seed pairs agree |
| Restart test with chaos, queue workers, one element | 30189730 | 20 | PASS, 72 checks; 1 h 36 min |
| Seed repeats, 127 galaxies × 10 seeds; 27 × 10 at 2,000 live points | 30192265, 30194011 | 1,270 + 270 | all ok |
| Prior refits: stage 2, stage 3, the MIRI set | 30199982, 30199983, 30200034 | 36,739 | all ok; 185 elements, 2.9k core-hours |
| A run by the driver under a run config: 3 elements, cancelled mid-run, resubmitted | 30258025, 30258202 | 60 | all ok with spectra; the second `submit` sent only the 2 unfinished elements; `collect` built the catalogue from 60 of 60 fits in 10 s |

Not yet shown on Blanca: hours-long runs with about 95 elements at once; shards of hundreds
of MB; a restart with fits already packed; `FIT_BUDGET_S` in action; the `bb` and
`bb_mb_miri` band sets.

### 2.6 Re-weighting a finished fit to another prior

`python -m minerva_nss.products.reweight RESULTS --prior priors_NEW.toml` applies a new redshift
or mass prior to finished fits from their stored posterior and writes the re-weighted
percentiles and solution shares, the effective sample size (ESS) and a list of fits to
refit. Tested on the stage-2 and stage-3 fits, where every galaxy also has its own fit
under the new prior.

- **Rule:** re-weight when f = ESS after / ESS before is at least 0.5 (`--min-ess-frac`);
  refit below.
- **Refits the rule asks for:**

| Prior change | Spec-z set | Catalogue set (weighted) |
|---|---|---|
| Leja+20 at every mass → production | 0.1% | 1.5% |
| production → Leja+20 at every mass | 0.3% | 2.4% |
| production → uniform log M | 0.7% | 3.1% |
| production → Leja+20 × galaxy counts | 1.2% | 7.8% |

- **High redshift is the weak spot:** on the catalogue set, above photo-z 4, 20–31% of all
  changes need a refit.
- **How well a trusted re-weighting does:** at f ≥ 0.5 the shift in median log M (90th
  percentile) is 0.039 dex, against 0.041 between two seeds. Below 0.5 it is 0.07–0.11
  against 0.04–0.05.
- **Limits:** re-weighting cannot add a redshift solution the fit never found. The tool
  refuses, and lists for a refit: wider bounds, a freed parameter, redshift fixed ↔ free, a
  changed SFH or metallicity prior, another emulator. A new band set is always a refit.

## 3. Open issues

### 3.1 Fits made before the stored-draw fixes
- **What:** every fit made before `0477777` stores draws that weight the prior-start draws
  1.3× too high, and some leave out part of the posterior (§4). Their log Z is right; their
  draws, percentiles, z50 and p(z) are not.
- **Evidence:** of the 9,642 Z1 fits without MIRI, the 1,223 that hold more than 1% of the
  posterior in the prior start are refitted. Not refitted: the 6,871 Z1 fits with MIRI.
- **Next:** refit the affected Z1 MIRI fits before §2.4's MIRI numbers are used again;
  check `prior_start.log10_weight_fraction_dropped_discards` in an old fit's JSON before
  trusting its draws.

### 3.2 Seed noise on two-solution galaxies
- **What:** on a galaxy with two redshift solutions, the split of weight between them
  changes from seed to seed by more than any quoted error suggests, most in bright
  galaxies.
- **Evidence** (127 spec-z galaxies × 10 seeds, job 30192265; 27 bright ones again at 2,000
  live points, job 30194011):
  - A solution of share p moves by a·√(p(1−p)), with a = 0.12 at total S/N < 50 and 0.28
    at S/N ≥ 50. At S/N ≥ 50 only 19 of 27 two-solution galaxies meet the 0.10 criterion.
  - The preferred solution flips in 10 of 28 galaxies with a minor share of 35–50%.
  - Photo-z statistics move by about a third of their sampling error or less in every z bin.
  - log Z scatters 1.5× its quoted error in the median, 2.1× at S/N ≥ 50.
  - 2,000 live points: 2.1× the time, 0.79× the spread. Three pooled seeds at 1,000: 3× the
    time, 0.58× the spread, and seeds that disagree show the failures.
- **In the products, not in the fits:** a weight error per solution, a·√(p(1−p)); a
  "preferred solution uncertain" flag (minor solutions ≥ 35%, or S/N ≥ 50 with a second
  solution ≥ 5%); the quoted log Z error × 1.5, × 2.5 at S/N ≥ 50. No refit of bright
  two-solution galaxies; if they give trouble, three pooled seeds.
- **Next:** the three product columns (plan P4). Private `seed_noise/REPORT.md`.

### 3.3 The run code: not yet compared on Blanca
- **What:** the clean-up of the run files and the move to the package `minerva_nss/` are
  checked on the Mac only (same seed, identical fits, draws and spectra).
- **Next:** the Blanca comparison: the first 20 galaxies of the convergence task list
  fitted from a bundle of the code before the clean-up (`d96a57d`) and from a bundle of the
  package (`02dafd5`), about 30 min on CASA's own node. Both bundles predate the run config.
- **Left as they are:** `pipeline_status.py` is 1,430 lines in one file; five tests of the
  run code use study code, so the bundle ships `studies/`; four scripts and
  `blanca/README.md` hold fixed paths on Wren's Mac; the private analysis scripts name the
  file names of before 2026-12-14 (`git log --follow` gives a file's earlier names); the
  code that reads fits made before prior files and the exact mass-prior path stay for now.
- **Open:** whether the NSS code is still to be ported into a fork of efsps-photfit.

### 3.4 A narrow solution is found by only some seeds
- **What:** a redshift solution held by a handful of live points can lose them all, at the
  hand-over from the prior start or mid-run. Nothing in a single fit shows it; only another
  seed does, by a best log L higher by more than about 2 nats.
- **Evidence** (private `results/r11_missed_solutions/REPORT.md`):
  - COSMOS 2187194 (z_spec 9.29): its z 3.4 solution is found in 2 of 10 seeds; 5 of 10 at
    2,000 live points (2.1× the time); 8 of 10 with 10⁷ prior draws (3.3× the time).
  - EGS 3428557 (z_spec 8.80): its z 9.58 peak dies mid-run in 4 of 10 seeds; found in 9 of
    10 at 2,000 live points; 64 slice steps do not help.
  - 4 of the 127 seed-repeat galaxies show it, in about 2% of their fits. Not a catalogue
    rate: that needs a second seed on a random sample.
  - Finding the solution makes 2187194 and 2182782 photo-z outliers: a prior question.
- **No fix for now.** If missed solutions turn up often, untested: a short optimisation
  after each fit from the best prior-start draws of each redshift group the fit dropped,
  and a refit when one beats the fit's best log L by about 2 nats.
- **Next:** each fit's JSON now gives every solution's best log L, so the 1% second-seed
  spot check can show a missed solution (plan R12); the product documentation says a
  single fit can miss one (plan P6).

### 3.5 Photo-z gap to eazy, and the mass prior
- **What:** NSS trails eazy (§2.4). The production mass prior, Leja+20 made flat in log M
  below 10⁹ (formed mass), removes 1.5 of the 4 points. The cost: a few more confidently
  wrong z ≥ 9 picks, a few more faint z < 1 galaxies missed, and two to three times as many
  catalogue galaxies at z > 7, which nothing can check. It changes the catalogue least of
  the three flat priors and leaves masses above 10⁹ alone. It is the choice for now and is
  measured again on the retrained emulator; the other candidates' files stay until then.
- **Single galaxies** (56 fitted under both priors at the same seed): at total S/N < 5 the
  median redshift rises by 1–2, because there the prior sets it; bright spec-z galaxies
  stay where their data put them.
- **Prior names in the finished runs:** the stage-2 and stage-3 fits keep the names of
  their time: there `production` is Leja+20 at every mass and `leja20_flat_below_1e9` is
  today's production. Every fit stores its prior's content and sha256;
  `legacy/blanca/prior_refits/README.md` has the map.
- **The A_V cap changes the mass prior a fit uses.** The cap removes dusty low-mass
  combinations and does not give their weight back to that mass, so the prior on log M
  peaks at 10⁹ and is about 5× lower toward 10⁶ (`show_prior.py` plots both). The share of
  the `dust2` prior that survives is 0.178 at log M ≤ 7, 0.293 at 8 and 1 from 9.
- **The cap stays as it is, not normalised at each mass.** Normalising it, measured by
  re-weighting: 9.8% outliers against 8.8%; real z ≥ 9 galaxies found 34 against 35 of 38;
  fewer wrong z ≥ 9 picks (14 against 18); the dwarf trap does not reopen; the catalogue's
  share at z > 7 halves. Private `results/m6_av_cap/`.
- **Close-pair test at the faint end** (`studies/close_pairs.py`; production Prospector
  chains of COSMOS and EGS re-weighted to the production prior): the photo-z error is the
  same under both priors at F444W 24–27 (0.029 ± 0.006 against 0.033 ± 0.005); fainter
  than 27 the pairs cannot measure it. A relative check of priors, about 12 min per field.
- **Limits:** the catalogue result has no truth; the spec-z set is unlike the catalogue
  (log M < 8: 17% against 64%); the z ≥ 9 counts are small; one seed per prior; SFR and SFH
  posteriors have not been looked at.
- **Still open after the prior:** [OIII] ↔ [OII] line confusion; z 5.5–7 and F444W > 28;
  the zero points and the error floor, not confirmed by refit.
- **Next:** the prior measured again at Gate B (plan Z3, Z4, M4).

### 3.6 NSS reads high at z ≥ 9
- **What:** the emulator's training spectra have no Lyα damping wing.
- **Evidence:** median dz/(1+z) +0.023 at z ≥ 9 (about +0.25 in z at z ≈ 10); a per-band
  correction halves it, by re-weighting.
- **Next:** the damping wing is in E-FSPS and comes with the retrained emulator; the bias
  is measured again at Gate B (plan Z4, J1).

### 3.7 Emulator error on realistic star-formation histories
- **What:** the network was trained on SFR ratios uniform in ±4 and rarely saw smooth,
  prior-like histories.
- **Evidence:** error 0.048 mag per band (68%) on our test vectors, against 0.012 on its
  own held-out set; `phot_check` in each `_post.h5` measures it. Spectra and rest-frame
  colours use exact E-FSPS and are right.
- **Next:** Joel retrains with mixture training draws (about 0.02 mag expected). E-FSPS's
  model has changed since the current network (AGN, dust emission, age bins), and our
  spectra code runs on an E-FSPS of 2026-11-06 and has to follow. To ask Joel: the date;
  whether the 29 inputs and 42 bands stay (plan J1).

### 3.8 Validation coverage
- Convergence was tested on hand-picked hard galaxies with BB+MB. Not tested: BB only,
  BB+MB+MIRI, a random sample (plan R4, R5).
- No high-precision reference for a few galaxies, needed for the width criterion (plan R6).

### 3.9 Products and driver: what is left
- **Left on Blanca:** two submissions of one run config compared, and the per-fit file's
  size over many fits (plan R3); the `bb` and `bb_mb_miri` band sets; the catalogue job
  on a full field.
- **Left in the products** (plan P4–P6): no p(z) on a common grid; no redshift-solution
  table (each fit's JSON has its own); no quality or seed-noise columns; no column
  documentation; the run name is not in the file names. The draws file is the largest
  (about 24 GB per field).
- **Fits in COSMOS and EGS gain UVIS bands.** Every earlier NSS fit in those fields ran
  without F275W and F336W (Z1 and the prior refits included). F275W has data for about 43%
  of their `use_phot = 1` galaxies, at S/N > 3 for about 2%. Two EGS galaxies with and
  without it: median z 2.640 → 2.646 and 8.924 → 8.919. COSMOS's ACS F475W is fitted with
  the UVIS F475W curve until the retrained emulator has the ACS band (plan J1).
- **Not built:** the copy of finished shards to `/pl/active/suess-minerva/` and the space
  check (plan O3); sending the fits of a catalogue build's `refit_list.txt` back to the
  queue; skipping galaxies whose band set is unchanged (plan S7).

### 3.10 Slow CPU types
- Gold 6230 ran 1.98× the EPYC 9354 at full node load, against 1.36× with 8 fits per node;
  unexplained. An AVX2 cap and the hyperthreading setup are untested (plan S1).

### 3.11 Smaller open findings
- Job memory is close to the 40 GB asked (§2.2); no job ran out.
- blackjax is biased on a curved 26-dimension toy at 32 inner steps (log Z +0.75 ± 0.08
  nats; fine at 130). The real-galaxy tests pass at 32.
- The per-fit diagnostics have no thresholds yet (plan R12). On about 30 Mac fits at 200
  live points the slice chains' memory of their start is 0.08–0.15 on one-solution
  galaxies and 0.16–0.26 on galaxies with several; 0.14 on one fit at 1,000 live points.
- A single fit's solution table can split one solution in two when the dip between the
  pieces is at the finder's threshold (COSMOS 2243320 and 2355389, in about half the
  seeds).
- `tests/test_mass_integrated_likelihood.py`: the check of points where the likelihood
  times the mass prior peaks at a prior bound judges only points within 40 nats of the best
  fit, and on its test galaxies none is that near, so it judges nothing yet. With the
  COSMOS2020 file the test last ended FAIL, before that rule; not run since. With the
  top-hat it passes on UDS 1197855 and 1201575 (plan M2).
- The mass integral on faint galaxies (56 galaxies, 31 with total S/N < 5): at S/N ≥ 5
  every posterior point is within 0.0035 nats of brute force; at S/N < 5, 11 galaxies have
  points 0.01–0.19 nats off, from the A_V cap's edge in mass, and correcting the posterior
  moves log Z by at most 0.002 nats and no parameter. Left: a faint BB-only sample, and
  the retrained emulator (plan R7).
- `tests/test_prior_start.py` ends `RESULT: FAIL` on the committed code (five toy cases),
  and `tests/test_postprocess.py` fails one check on a 200-live-point `bb_mb` fit (1.1×10⁻⁴
  against a limit of 10⁻⁴). Both pass rules need a look before Gate A.
- With the A_V cap on, the top-hat's effective log M prior is not flat either; M4's report
  must say so.
- Catalogue HST F125W and F160W are 0.05–0.10 mag fainter than the neighbouring NIRCam
  bands predict, in every field: a catalogue question for Wren, not acted on in the fits.
- Not run: M3's tests with `afe` free. For Joel: when `afe` ≠ 0, is `logzsol` total Z or
  [Fe/H]?
- `make_catalog.py` calls two private names of `pipeline_status.py` (`_h5_checks`,
  `_OldFormat`) to check a packed fit without a second process; they should be public.
- `nss-run init` leaves an empty run folder behind when it refuses a config (harmless: the
  next `init` uses it).
- `blanca/tasklist_layout.sbatch` prints "--mem 40G" as fixed text whatever the job asked.
  RSS units in the fit JSON are unchecked.

## 4. Fixed issues

Each entry: (a) the issue, (b) the solution and what was tried and dropped, (c) the commit.

**Redshift solutions lost early in the run.**
- (a) The z ≈ 6 EELG 1152437 lost its correct solution in about 45% of runs: it held about
  4 of 1000 live points and died out by chance.
- (b) Start from 10⁶ prior draws and begin nested sampling from the best 1000: 20 of 20
  seeds right. Rejected: full fits in redshift windows (each costs about a full fit).
- (c) `8d11645`.

**Parameters disagreed between seeds (single-solution repeatability).**
- (a) At 130 inner steps parameter medians moved about 0.2 posterior half-widths between
  seeds: the chains hardly moved, because mass is pinned along a curved brightness ridge.
- (b) Stellar mass is integrated out of the likelihood on a mass grid and drawn back per
  sample: the same posterior, much better mixing, and 32 steps suffice (§2.3). Rejected: a
  linear log-mass coordinate; physical-parameter coordinates; a local covariance; the
  clustering kernel.
- (c) `7dede63`.

**Two redshift solutions got inconsistent weights.**
- (a) In 1241601 runs weighted the two solutions anywhere from 10% to 90%.
- (b) Fixed by the same change: its weight scatter fell from 0.22 to 0.02. Seed noise on
  some two-solution galaxies remains (§3.2).
- (c) `7dede63`.

**Mass integral wrong for faint galaxies and for peaks at the mass bounds.**
- (a) For faint galaxies (total S/N ≲ 5) the integral missed most of its mass; where the
  likelihood peaked outside the bounds it came out up to 6 nats low or −inf.
- (b) The integral is the fine window around the likelihood peak plus the rest of the mass
  range on the coarse grid with a cheap flux-linear likelihood. Within 1.6e-3 nats of brute
  force at S/N 5 and 3; cost 0–7%. Rejected: a finer grid (1.85–4.4× the fit time); the
  exact likelihood on the coarse grid (1.4–2.5×).
- (c) `9378612`.

**Low-z dusty-dwarf trap.**
- (a) Real z > 5.5 galaxies were fitted at z ≈ 0.2 as dusty, old dwarfs (log M 6–7.7).
- (b) A dust2 prior that stays flat below a low-mass A_V cap: 0.5 mag at log M ≤ 7, 1 mag
  at 8, none from 9. z > 5.5 galaxies with most weight at z < 1: 33 → 11. Rejected: caps
  depending on SFR; A_V 0.3 at the low node; a ramp to log M 10.
- (c) `6482a98`, `f31bd5a`.

**Low-z AGN interlopers.**
- (a) With the AGN fraction free, galaxies can be fitted as low-z solutions with a high
  AGN fraction.
- (b) The prior "flat1_s025": flat in log fagn up to 0.1, a 0.25-dex half-Gaussian tail
  above. On 40 bright failures it fixed 22 and broke 1 of 39 controls. A harsher tail fixed
  no more and broke a real AGN.
- (c) `6482a98`.

**Memory per fit.**
- (a) Peak memory was 1.6–2.0 GB per fit while the data held was 0.15–0.35 GB.
- (b) Memory is trimmed after the prior start and the compile, and large arrays are mapped
  after the loop: peak 1.69 → 1.31 GB, same outputs. Not adopted: glibc settings (5%
  slower); XLA's legacy fusion emitters (6% slower per iteration).
- (c) `6482a98`.

**Fits that never ended or ended dishonestly.**
- (a) No iteration or time cap; a loop that never ended if every live point had
  log L = −inf; `timed_out` fits counted as done; JSONs that could hold NaN.
- (b) Every fit has a status, NaN-safe termination, caps (5000 iterations, 5400 s) and
  atomic NaN-free JSONs.
- (c) `8442ac2`.

**Restart logic that miscounted failures, and no provenance.**
- (a) The load balancer's exit status was ignored, nothing stopped a pass in which most
  fits failed, the same run could be submitted twice, and every product read code version
  "unknown".
- (b) Failures judged from each task's own exit file, a circuit breaker, deep `_post.h5`
  checks, a read-only status scan, a per-element lock; `provenance.py` writes versions,
  host, CPU and checksums into every product.
- (c) `8442ac2`.

**Slowdown on the shared filesystem, and time-limit requeues that got stuck.**
- (a) In the Z1 runs postprocessing rose from 3–5 s to 10–30 min per fit, and 52 elements
  hung in a file operation and ended TIMEOUT instead of requeueing.
- (b) Every per-fit file is written to the node's own disk and finished fits are packed
  every 10 min into one append-only tar per element; long steps run in the background so
  the time-limit trap acts; a watchdog requeues a stuck shell.
- (c) `20b31e2`.

**The load test's three problems.**
- (a) The array's last element got no time limit; spectra processes starting together
  crashed on arviz's shared stamp file; memory peaks exceeded the 32 GB asked.
- (b) Every Slurm call names the single element; each spectra process has its own cache
  folder; jobs ask for 40 GB and run at most 4 spectra at once.
- (c) `20b31e2`.

**Priors spread over five places.**
- (a) A fit's prior came from efsps defaults, presets, the dust cap, tables and command
  flags; nothing showed the final prior, and postprocessing rebuilt from defaults.
- (b) One TOML prior file per run, checked, hashed and shown by `read_prior_file.py` and
  stored with every fit; every rebuild uses the stored copy.
- (c) `ddb1a2b`.

**High fixed cost per fit.**
- (a) Every galaxy recompiled the fitter: 174 s of a 477 s median fit was outside sampling.
- (b) Queue workers keep their compiled fitter and the emulator outputs of the prior draws;
  the photometry is passed as data padded to a fixed band count. Replaced on the way: a
  mask over the padded bands (13% slower per iteration on Blanca).
- (c) `aebc1fc`.

**Spec-z truth gave one spectrum to several sources.**
- (a) The catalogue's z_spec match handed one spectrum to several neighbours.
- (b) `make_inputs/dja_specz_catalog.py` assigns each DJA v4.5 grade-3 spectrum to one
  MINERVA source by the segmentation map, never by photo-z. The truth lives in a separate
  file; catalogue copies keep every value unchanged.
- (c) `c61fa3b`, `e9c240d`.

**MIRI not read from the current catalogues.**
- (a) The reader found no MIRI columns in the `_mophongo` catalogues.
- (b) MIRI from the mophongo columns where `flag_mophongo` = 0, error max(mophongo,
  aperture).
- (c) `652a242`.

**Spectra fainter than the network, and the wrong IMF table.**
- (a) E-FSPS spectra were 0.09 mag fainter than the network at z 0.05; surviving mass used
  a Kroupa table though the library is Chabrier.
- (b) Spectra use WMAP9 distances, as the training set did (Joel confirmed ≤ 0.002 mag);
  surviving mass uses a Chabrier table.
- (c) `5bb6b66`.

**Stored draws left out part of the posterior.**
- (a) Only 11,000 of the 10⁶ prior-start draws kept their positions; the rest counted in
  log Z but were missing from the stored draws, so percentiles and p(z) leaned to the
  higher-likelihood solution (368 of 9,642 Z1 fits left out more than 1%).
- (b) The left-out draws are represented by 10,000 of them, picked in proportion to their
  weight (`--resample-dropped`). Sampling and log Z are unchanged; about 2.4 s per fit.
  Photo-z is unchanged (864 → 861 outliers of 8,384). Rejected: keeping all 10⁶ draws
  (2.1× the time, ~10 GB per fit).
- (c) `0477777`.

**Stored weights favoured the prior-start draws.**
- (a) Each stored draw's weight was averaged on a log scale, so prior-start draws counted
  1.3× too much in every fit. log Z was not affected.
- (b) The weight is the mean of the Monte Carlo weights; on toys with known posteriors the
  stored draws agree with the truth within 1.6 standard errors (up to 19 before).
- (c) `0477777`.

**Restart test did not fit the queue workers.**
- (a) The Blanca restart test with injected failures acted on single fit processes, which
  no longer exist.
- (b) The stages act on workers and wait for events, not times; new cases: a worker killed
  mid-fit, a hung worker, a missing catalogue. Blanca job 30189730 passed. Not covered: a
  full disk, the requeue limit, two or more elements on `preemptable`.
- (c) `62fffcb`.

**Likelihood evaluations wasted by slice chains in lockstep.**
- (a) blackjax advances its slice chains in lockstep: only about 35% of the likelihood
  evaluations it computed were needed.
- (b) Asynchronous slice chains (`async_update.py`): the same algorithm and random numbers,
  each chain moving on when ready. The same fits with 2.6× fewer evaluations (534 same-seed
  pairs on Blanca; §2.2). Dropped: several candidate points per slice step (4–9× more
  evaluations).
- (c) `12b3803`, `b37064f`.

**The code was not organised by role.**
- (a) The code folder held 85 Python files at its top, 24 of them the run code, with old
  logs, results and the private catalogue subsets among them.
- (b) Tests, studies, input scripts, run inputs and superseded code each have a root
  folder; old logs left the tree; the private subsets are in `nss_private_handoff/catalogs/`.
- (c) `d96a57d`.

**The run files did several jobs each, repeated code, and could go wrong in ways a review found.**
- (a) Files held several jobs; packed results were read by three pieces of code that
  behaved differently on a damaged file; helpers were written two to four times; a review
  listed 13 things that could go wrong.
- (b) Plain file names, one job per file, shared helpers once in `utils.py`, one reader of
  packed results (`shards.read_fits`); all 13 findings fixed. A catalogue id on more than
  one row is refused. Same seed, identical fits before and after. `prior_fingerprint` in a
  fit's JSON differs from older fits of the same prior: compare priors by sha256.
- (c) `45f82ba`.

**NSS replaces the fit method but lived in a sub-folder, as a flat list of files.**
- (a) The NSS code sat in `nss/` beside the old pipeline's files, as one flat list that
  ran only from inside that folder.
- (b) The run code is the package `minerva_nss/` at the repository root, in folders by job
  (HANDOFF §4); the old pipeline is in `legacy/old_pipeline/`. Same seed, identical fits.
  Not yet compared on Blanca (§3.3).
- (c) `02dafd5`.

**The production prior file did not hold the mass prior Wren chose.**
- (a) `priors_production.toml` held Leja+20 at every mass; the chosen prior existed under a
  candidate's name.
- (b) `priors_production.toml` holds the chosen prior (sha256 `85fa9631…`); the earlier content is
  `priors_prod_20261116.toml` (`8bcec39d…`), not for new fits.
- (c) `80bb719`.

**The mass integral was wrong where the photometry prefers no galaxy.**
- (a) Where the best-fitting amplitude is zero or negative the likelihood has no peak in
  mass, and the integral was up to 0.78 nats off; faint galaxies are there.
- (b) The fine points span the masses where the likelihood is 0.02 to 12 nats below its
  top. The error is 0.12 nats at most, from the A_V cap's edge (§3.11). Bright galaxies
  give identical fits.
- (c) `80bb719`, `7c284b4`.

**An old fit made under another mass prior could pass as made under the current one.**
- (a) The check that refuses to rebuild an old fit's products under a different prior did
  not compare the mass prior's flat-below break.
- (b) The fit record and the check use one tag for the mass prior, which includes it.
- (c) `80bb719`.

**A run was defined by its command line, and the band set could not be chosen.**
- (a) No band-set switch; `EXTRA` replaced the job's default options (78 Z1 MIRI fits ran
  without MIRI that way); nothing tied a finished fit to the prior file, catalogue and
  settings of its run; the UVIS bands of COSMOS and EGS were dropped.
- (b) `--band-set bb`, `bb_mb` or `bb_mb_miri`, in every fit's name. A run config names
  everything that defines the run, and a fit, the job's start check and the status check
  refuse what does not match it; the job stops and nothing is refitted by itself. `EXTRA`
  adds to the defaults. The UVIS names are mapped. Logical catalogue columns (COSMOS's
  `use_phot`) read as 1 and 0. Run on Blanca on 60 `bb_mb` fits (§2.5).
- (c) `6915ece`, `e04cc4d`.

**A fit took 0.8 MB in two files, and its spectrum percentiles mixed redshifts.**
- (a) A fit's products were two files, 809 kB together. Spectrum percentiles were taken
  per rest-frame pixel over draws at different redshifts, so a two-solution galaxy's band
  mixed two spectra at the wrong wavelengths.
- (b) One `_post.h5` per fit, 260 kB, with the stored posterior inside. Every stored
  spectrum is on one observed-frame grid at R ≈ 1000, each draw put at its own redshift
  before the percentiles are taken (R ≈ 500 moved synthetic photometry by up to 5.6 mmag;
  R ≈ 1000 by 1.1). `postprocess --regenerate` rebuilds a file from its stored posterior;
  its percentiles differ from the full-posterior ones by up to 12% of the 16–84 width, so
  a file keeps the full-posterior ones. Sampling is unchanged. Files in the older format:
  the status check redoes the fit.
- (c) `6419c7e`.

**A run was set up, submitted and resubmitted by hand.**
- (a) Task lists, run configs and array ranges were written by hand, and a resubmission
  had to work out by hand what was missing.
- (b) `nss-run` (HANDOFF §4): `init` makes the run folder from a `config.toml`, and
  `submit` sends only the array elements with work left. A 60-fit run on Blanca was
  cancelled mid-run and finished with `submit` and `status` alone (§2.5).
- (c) `70ee2c8`.

**Nothing in a fit's record showed whether the sampler had worked.**
- (a) A fit recorded no check of its sampling, and the convergence study's own solution
  finder could join two solutions.
- (b) Every fit's JSON has `diagnostics` (§2.1); on toys a broken sampler and a single
  slice step are both flagged. The study uses the products' finder. Same seed, identical
  fits from z 0.12 to 9.8.
- (c) `3be4b95`.

**The catalogue builder took a results folder as one field and started over after any stop.**
- (a) `make_catalog.py` filled rows from every fit it found, an interrupted build began
  again, and a damaged per-fit file was not found.
- (b) A fit is a field's only if the run config's task list names it for that field's
  catalogue. Each part of 30,000 galaxies is recorded when finished, and a restart keeps
  the parts whose fits are unchanged. Every per-fit file gets the status tool's full
  check; an unusable one gets a masked row and a line in `refit_list.txt`. On the same
  fits the release files are the same as before.
- (c) `2f02cc2`.

## 5. Where things live

- **Code:** `wrensuess/prospector_minerva`, branch `nss-efsps` (HANDOFF §4); efsps-photfit
  at `6d5ab6d`, unmodified. Blanca commands: `blanca/README.md`.
- **Private results:** `nss_private_handoff/` (`PRIVATE_STATUS.md` has per-galaxy numbers;
  the catalogue subsets are in `catalogs/`). Z1 and the prior studies in `benchmark/v45/`;
  the spec-z truth in `benchmark/specz_v45/`; the prior refits in `results/m5/blanca/`
  (25 GB of fit files, read by the re-weighting study); the re-weighting study in
  `results/p1_reweight_store/`; the A_V cap study in `results/m6_av_cap/`; the close-pair
  test in `results/z5_close_pairs/`; seed noise in `seed_noise/`; missed solutions in
  `results/r11_missed_solutions/`; the per-fit file's test files in `p2_test_file/`.
- **On Blanca:** Z1 results in
  `/scratch/alpine/kasu8993/nss_results/z1_v45_{nomiri,miri}/mass/` (a new run never reuses
  their run names); production writes to `/scratch/alpine/$USER` (purged after 90 days)
  and keeps finished shards in `/pl/active/suess-minerva/` (4.2 TB free, shared; visible
  and writable inside a job, on bgpu-casa1 and on a preemptable EPYC 9354 node);
  `/projects` has 27 GB free, code and environments only. Environment
  `/projects/kasu8993/software/anaconda/envs/nss`. Preemptable QoS: 24 h wall limit, 2,000
  cores and 1,000 running jobs per user, no limit on submitted jobs, 120 s grace on
  preemption. `sbatch` accepts a job array of 1,000 elements and refuses one of 2,000,
  though `MaxArraySize` reads 4,000,001, so a run is kept to 1,000 elements; the 2,000
  cores bind first (95 elements at once).
- **Node-local disk:** `$SLURM_SCRATCH` on every probed node (250 GB–6.8 TB), 3–14× faster
  than `/scratch/alpine` for create-fsync-rename; `/tmp` only 2 GB on EPYC 9354. Not
  probed: EPYC 7713P/7413, Gold 5418Y/6342 (the job's start-up check covers them).
