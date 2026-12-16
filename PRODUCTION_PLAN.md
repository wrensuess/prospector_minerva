# NSS production-readiness plan

## Where we are in the plan

- **Current:** step 2 of §6, running at scale, is done except O9 (a): built and committed
  (`20b31e2`), two Blanca runs of 2,000 fits passed, and the restart test on queue workers
  passed on Blanca on 2026-12-08 (job 30189730, `62fffcb`). Of step 3 the prior refits are
  done, and the prior chosen for now is the production prior file (2026-12-15). Step 4 is
  under way. S2+S3, S5 and M5 are done and merged
  (2026-12-08, one merge commit, `a4b4b59`), ahead of their steps; S5 is in the fitter and its
  default (`b37064f`, D10).
- **Next:** the code of steps 4 and 5, which waits on neither Joel nor Blanca, in parallel
  threads (Wren, 2026-12-14): the run manifest with the band sets and the seed rule (O1,
  R3) and the compact per-fit file (P2), both built on their branches and to be merged.
  Then the Blanca facts (O9, S1, O3's copy) once
  CURC is back, readiness for the new emulator, and the driver and the products, before
  the emulator arrives if it is late (Wren, 2026-12-09).
- **Waiting on Wren:** the Blanca comparison of the package move when CURC is back on
  2026-12-17 (20 fits from the code before the clean-up and 20 from the package, about
  30 min; the commands are with the O11 thread).
- **Waiting on others:** Joel's retrained emulator, needed at Gate A (D7), not by steps 2–5.
  He confirmed the retrain on 2026-12-09; the date and whether the inputs change are open.
- **New on 2026-12-15:** `production.toml` holds the mass prior chosen for now, and the
  mass integral is fixed where the photometry prefers no galaxy (M5, R7; STATUS §4, the three
  entries from 'The production prior file…'). The close-pair test is done and merged (Z5; STATUS §3.5). Wren decided
  (§3): the mass integral's limit on faint galaxies is judged on the posterior; the A_V
  cap stays as it is, not normalised at each mass (M6; STATUS §3.5).
- **New on 2026-12-14:** the run files are cleaned up (plain names, one job per file,
  shared helpers written once, the review's findings fixed) and the run code is the package
  `minerva_nss/` at the repository root, with the old pipeline's files in
  `legacy/old_pipeline/` (O11; STATUS §4, 'The run files did several jobs each…' and 'NSS replaces the fit method…'); a fit computes what it did.
  Wren decided (§3): Leja+20 made flat below 10⁹ is the production mass prior for now; the
  network runs in float32 from Gate A; 40 GB per job stays.
- **New on 2026-12-10:** the files are sorted into folders by role, with the run
  code unchanged (O11's first move; STATUS §4, 'The code was not
  organised by role').
- **New on 2026-12-09:** the stored weighted posterior and the re-weighting tool are done and
  merged (P1; STATUS §2.6). The stage-2 and stage-3 prior refits are done and analysed (STATUS
  §2.4, §3.5), and their task lists are merged. The damping wing is in E-FSPS and comes with
  the new emulator (Z4). A close-pair photo-z test for the faint end is started (Z5). R9 and
  R11 are finished: seed noise goes into the products (STATUS §3.2), and narrow solutions
  missed in some seeds get no fix for now (STATUS §3.4).
- **New on 2026-12-08:** the thread on seed noise on two-solution galaxies (R9; STATUS §3.2);
  code organisation (D11, §4.7, O11).
- **Measurements** are in `STATUS.md`; each task row names the STATUS section.

`STATUS.md`, `HANDOFF.md` and this plan are committed with every code commit. **Editing rule
(Wren):** the file must be consistent top to bottom. A change is carried to every number,
status, cross-reference, task row, step and risk it touches; no appended corrections. The same
holds for `STATUS.md`, `HANDOFF.md` and the READMEs.

Read order: [`HANDOFF.md`](HANDOFF.md) (setup, code map, working rules) →
[`STATUS.md`](STATUS.md) (current state and numbers) → this file (what is left, in what order,
how each piece is judged done, and every decision).

## 1. What production has to deliver

1. Fits that are **reliable**: robust to several redshift solutions, and consistent if the
   catalogue is re-run.
2. Fits that are **fast**: hundreds of thousands of galaxies per run on Blanca, one core each.
3. **Photo-z statistics similar to eazy's**: σ_NMAD and outlier fraction, weighed at least
   equally. Individual redshifts need not match eazy's, a template code's (D1).
4. **Real galaxies out to z ≈ 11 are very important.** Every validation reports z 7–9, 9–11
   and > 11 separately; nothing is adopted that lowers the recovery of real z ≥ 9 galaxies.
5. Post-processing products that are **made efficiently, stored compactly and easy for the team
   to use**; each band-set catalogue is complete on its own (D4).
6. **Prior re-weighting from the stored products** without refitting; where re-weighting is not
   enough, the tools say so and name the galaxies to refit.
7. **Easy for a postdoc to run**: "no looping through tons of scripts trying to deal with fits
   that cut off or were corrupted partway through".
8. **Every prior of a fit visible in one place and changeable by a person**, e.g. the mass prior
   switched to a top-hat, or [α/Fe] fixed or freed (M1–M5).

### Scale

Counted 2026-11-16 on the catalogues in `/Volumes/DarkPhoenix/Surveys/MINERVA`:

| Field | Catalogue | Rows | `use_phot = 1` | ≥ 1 MB band (D3) | any MIRI mophongo flux |
|---|---|---|---|---|---|
| UDS | n3.0_m3.1_v1.2.1 | 345,792 | 229,769 | 216,107 | 107,925 |
| COSMOS | n3.0_m3.0_v1.0.1 | 294,126 | 219,770 | 148,816 | 181,238 |
| EGS | n2.0_m2.1_v1.3.1 | 520,875 | 270,269 | 156,938 | 96,639 |
| **Total** | | 1,160,793 | **719,808** | 521,861 | 385,802 |

- **Selection:** everything with `use_phot = 1`. GOODS-N later, perhaps GOODS-S.
- **Three runs:** BB only, BB+MB, BB+MB+MIRI (D3).
- **Fits:** 2.16M if every run fits every galaxy; **1.63M** because a galaxy whose band set does
  not change between runs is not refit (D4, S7): 719,808 + 521,861 + 385,802.
- **Cost (planning estimate):** at the weekend run's median of 8.2 min per fit over all allowed
  CPU types, ~220k core-hours; ~135k at the fast types' ~5 min. That was one process per fit
  with blackjax's own chains. With queue workers (about 0.8 of that time) and asynchronous
  chains (whole fits 1.5–2× faster, slow to fast CPU types; STATUS §2.2): roughly 110k
  core-hours over all allowed types and 55k on the fast types. Rescaled 2026-12-08 from the
  queue-worker test of the asynchronous chains; a product of two measured factors, not a
  measurement at scale.
- **Throughput:** 2,000 preemptable cores per user (D6) = ~95 jobs of 21 cores (20 fits and the
  load balancer), ~28,000 fits per hour at the rescaled ~4 min per fit: ~2.5 days of continuous
  full-cap running for 1.63M fits, more with preemptions and queue waits (~5 days at the old
  8.2 min).
- **Faint galaxies:** with all bands, < 2% of `use_phot = 1` galaxies have total S/N < 5 (median
  14–19). BB-only fits will sit lower (R7).
- **Storage:** today ~0.8 MB per fit with P1's stored posterior (1.08 MB before), ~1.3 TB for 1.63M fits; the permanent home has
  4.2 TB free and `/projects` 27 GB (D6). Packing per element is built (O3); the compact format
  (P2, ~0.3 MB per fit, ~0.5 TB in all) must land before production.

## 2. Gaps by goal, and the tasks that close them

| Goal | Tasks |
|---|---|
| Reliable | R1, R8, R9, R10, R11 (done), R2–R7 |
| Fast | S1–S7 (S2, S3, S5 done; S4 decided, switched at Gate A) |
| Photo-z | Z1 (two band sets done), Z1b (done), Z2–Z4, Z5 (done), J1, M4, M5 (done), M6 (done) |
| Products | P1 (done), P2–P6, O4 (done) |
| Re-weighting | P1 (done), P3 |
| Easy to run | O0 (done), O1–O3, O5, O6, O9, O10 (done), O11 (done on the Mac), P5, P6 |
| Priors visible and changeable | M1 (done), M2–M4, M5 (done), M6 (done) |

## 3. Decisions

| # | Date | Who | Decision |
|---|---|---|---|
| D1 | 2026-11-16 | Wren | "As good as eazy" means similar aggregate statistics (σ_NMAD and outlier fraction, weighted to the parent spec-z pool), judged by Wren from the benchmark; no eazy-agreement flag, no hybrid redshift. |
| D2 | 2026-11-16 | Wren | Speed work that changes fit numerics is allowed: many galaxies per process (S3), a float32 network if it gains on one core (S4), a time-boxed lockstep prototype (S5). |
| D3 | 2026-11-16 | Wren | Band sets follow "pre- and post-MINERVA" (arXiv:2507.19706); the lists are under the table. |
| D4 | 2026-11-16 | Wren | Unchanged band sets are not refit; every band-set catalogue is complete on its own, with every product of a skipped galaxy copied in and a column naming its source run. |
| D5 | 2026-11-16 | Wren | The other session's restart work finished first (`4f7d337`, Blanca restart test passed), with the review's fixes (O0) on top. |
| D6 | 2026-11-16, -11-23, -12-07 | Wren | During a run, fits write node-local and pack per element onto `/scratch/alpine/$USER`; shards and catalogues are copied to `/pl/active/suess-minerva/`; only code under `/projects`; up to 2,000 cores at once. |
| D7 | 2026-11-16 | Wren | Joel retrains the emulator with mixture training draws once E-FSPS is final (he asks 3–5 days' notice); needed at Gate A, not before early January. |
| D8 | 2026-12-07 | Wren | The prior file as built (§4.6) is confirmed; whether production adopts the top-hat or a free `afe` follows M4's report. The user guide states the AGN and dust prior options and why they are not flat. |
| D9 | 2026-12-07 | Wren | A change meant not to alter the science must give meaningfully the same results; the limits are under the table, and a narrow miss goes to Wren, not straight to "fail". |
| D10 | 2026-12-08 | Wren | S5's asynchronous slice chains become the fitter's sampler and then the production default, once wired in and tested inside queue workers on Blanca (S5). |
| D11 | 2026-12-08, -12-09, -12-14 | Wren | The NSS code is to be well organised, and an installable package. The map of where things go was drawn and approved on 2026-12-09 and the first move made on 2026-12-10; the package at the repository root followed on 2026-12-14 (the rows of that date below); new files follow the rules of §4.7 (O11). |

**D3, band sets.** BB = every HST band + JWST wide bands + F410M. MB = every other NIRCam medium
band (F140M, F162M, F182M, F210M, F250M, F300M, F335M, F360M, F430M, F460M, F480M). MIRI = the
mophongo fluxes (`f_/e_<band>`), used only where `flag_mophongo_<band>` = 0, with error
max(mophongo, aperture) until Wren adds a MIRI error term. The lists are defined in code, not
taken from the catalogues' `n_bands_mb` (which counts F410M in COSMOS but not UDS). F098M and
F470N have no emulator band and stay dropped. Open, for GOODS-N only: its pre-MINERVA F182M,
F210M and F335M.

**D9, limits.** Prior transform: parameters to 1 part in 10¹⁰. Log-likelihood: within 1e-8
nats. A full fit at the same seed: log Z within 0.01 nats and every percentile within 1% of its
posterior width. Applies to M1, S2, S5, R3 and the O3 and O1 refactors. Earlier results recorded
as bitwise equal stay as recorded.

**Convergence acceptance (Wren, 2026-11-09; how she applies it, 2026-11-11).** On
single-solution galaxies, 20 seeds, judged on the median over galaxies (the worst galaxy is a
warning): rank-normalised R̂ < 1.01 for every parameter (a parameter with scatter above 0.28
half-widths is a warning); one run's 16–84% width within 10% of a reference posterior; log Z
seed scatter ≤ 1.5× the quoted error to start, else inflate the error; the std of a redshift
solution's weight across seeds ≤ 0.10; no wrong-z or wrong-solution runs. In practice:
per-seed posteriors and SFHs agree by eye.

### Earlier decisions still in force

| Date | Who | Decision |
|---|---|---|
| 2026-10-08 | Wren | Tabulated mass prior (≤ 4e-6 dex from exact, 5–10× faster). |
| 2026-10-09 | Wren | The emulator is always w256; w64 is never used for real data. |
| 2026-10-09 | Wren | Full fits in redshift windows rejected: each window costs about a full fit. |
| 2026-11-09 | Wren | Clustering kernel set aside: it does not address the failures seen. |
| 2026-11-09 | Wren | Start from the best live points of 10⁶ prior draws by default. |
| 2026-11-11 | Wren | Stellar mass integrated out of the likelihood by default (the same prior, computed differently; tabulated expected SFH ratios approved). |
| 2026-11-11 | Wren | 32 inner slice steps by default; n_live 1000, 100 deleted per iteration. |
| 2026-11-11 | Wren | dust2 flat below a low-mass A_V cap, mass only; low-mass node added 2026-11-16 (A_V 0.5 at log M ≤ 7, 1 at 8, none from 9). |
| 2026-11-11 | Wren | Results come back from Blanca by `rsync` from the Mac, never `tar` on Blanca. |
| 2026-11-12/13 | Wren | Allowed CPU types: the default constraint `epyc9354\|gold5418y\|5418y\|milan\|icelake\|rome\|cascadelake`; Gold 6130 and E5-2680 v4 (1.7–1.85× slower) stay out. |
| 2026-11-13 | Wren | Priors matched to production: z uniform, Leja+20 held above z = 3, mass floor 10⁶, dust-emission truncated normals; the fagn prior flat1_s025 becomes production's too. |
| 2026-11-13 | Wren | Spectra are a separate restartable pass, not inside each fit; best fit = highest-likelihood sample. |
| 2026-11-16 | Wren | Chabrier IMF everywhere, including the surviving-mass table. |
| 2026-11-23 | Wren | Prior-file format: grouped by physics, physical units (A_V cap in magnitudes), node vectors, no jargon, redshift fixed or free in the file. |
| 2026-11-24 | Wren | Photo-z validation sample: clean Z1 galaxies with ≥ 2 valid ACS and ≥ 6 valid medium bands (8,384); σ_NMAD reported and weighed with the outlier fraction in every comparison. |
| 2026-12-07 | Wren | Order of work as in §6: running at scale first, then the photo-z refits, then the rest. |
| 2026-12-07 | Wren | Test on Blanca before committing where the task needs it, on every branch; then a status report and her go-ahead. |
| 2026-12-07 | Wren | Job memory 40 GB; at most 4 spectra processes at once. |
| 2026-12-07 | Wren | S2+S3 as queue workers, at most 10 fits per worker process. |
| 2026-12-07 | Wren | R8 goes to the S2+S3 thread as a separate change with its own tests and commit, after S2+S3. |
| 2026-12-08 | Wren | The restart test on queue workers goes to a new thread; S5, M5 and S2+S3 go into `nss-efsps` in one merge commit. |
| 2026-12-08 | Wren | R8's fix is the weighted resample (chosen from four options; keeping all 10⁶ draws was ruled out at 2.1× the time and ~10 GB per fit). |
| 2026-12-08 | Wren | Stage-2 priors: production; Leja+20 flat below 10⁹; Leja+20 flat below the knee; Leja+20 × galaxy counts; uniform log M; the set must span redshift. |
| 2026-12-08 | Wren | Prospector-β proper is obtained by re-weighting the Leja+20 × galaxy counts fits, not refitted. |
| 2026-12-08 | Wren | The random photometric sample (stage 3) goes in the same submission as the stage-2 refits. |
| 2026-12-08 | Wren | The planning numbers of §1 are rescaled for S2+S3 and S5 only when results with the new code are back from Blanca. (Done the same day, from the queue-worker test of the asynchronous chains.) |
| 2026-12-08 | Wren | Seed noise on two-solution galaxies goes to a new thread (R9). |
| 2026-12-08 | Wren | The asynchronous slice chains are the default of `run_fits.py`, after their queue-worker test on Blanca passed (D10 met). |
| 2026-12-08 | Wren | The fix for the stored draws' weights (R10) goes into the same change as R8's resample; the Blanca refit widens from 368 to 1,223 Z1 fits. |
| 2026-12-08 | Wren | A second round of the seed-noise run: the 27 bright two-solution galaxies × 10 seeds at 2,000 live points (R9). |
| 2026-12-09 | Wren | Seed noise goes into the products, not into the fits: a weight error per redshift solution, a "preferred solution uncertain" flag, and the quoted log Z error × 1.5 (× 2.5 at S/N ≥ 50). No refit of bright two-solution galaxies now; three pooled seeds is the route if the bright fits give trouble (R9; STATUS §3.2). |
| 2026-12-09 | Wren | Storage: bundles stay out of the home folder and are deleted once copied to Blanca; unneeded results are deleted from the Mac and Blanca when a run is done. |
| 2026-12-09 | Wren | Testing is sized to the change: small changes (docs, paths, builders, analysis scripts) do not need fits re-run; fits only when a fit's result could change. |
| 2026-12-09 | Wren | The damping wing comes with Joel's retrained emulator (it is in E-FSPS since 2026-12-08); no refits with our own per-band correction (Z4). |
| 2026-12-09 | Wren | The close-pair test (Z5) is an overall validation, done when it can be (the pilot; production fits re-weighted by P1's tool). It does not hold up the choice of prior and gets no Blanca run of its own. |
| 2026-12-09 | Wren | The driver and the catalogue products may be built before the new emulator arrives. |
| 2026-12-09 | Wren | The stored posterior is 2,000 weighted points per fit, kept with chance ∝ weight^0.7, in place of the 4,000 equal-weight draws, in the same file. No separate Blanca run to test it: the first run with it is the check. |
| 2026-12-09 | Wren | Production mass prior, tentative: Leja+20 made flat below 10⁹, uniform redshift; final after she talks to Joel. The other prior files are not deleted. |
| 2026-12-09 | Wren | The map of the code folder (O11): old logs and results leave the tree; task lists are kept, in `blanca/runs/`; the private catalogue subsets go to a catalogue folder outside the repository. The move goes ahead as in the revised map (made on 2026-12-10). |
| 2026-12-09 | Wren | A finished fit is re-weighted to a new prior when it keeps at least half of its effective sample size, and refitted otherwise (`reweight.py --min-ess-frac 0.5`; STATUS §2.6). |
| 2026-12-09 | Wren | Narrow solutions missed in some seeds (R11): no fix for now, no sampler change and no larger prior start. If they turn up often, the option to try is a short optimisation after each fit from the best prior-start draws of each redshift group the fit dropped, with a refit when one beats the fit by about 2 nats (untested; STATUS §3.4). |
| 2026-12-10 | Wren | The move into folders is committed as it is; then the run files are cleaned up in a thread (O11): the plot commands in a file of their own, retired code to `legacy/`, the update production uses kept compact and simple, repeated functions in one shared file, comments that explain the code with no history and no plan labels, and the review's findings (STATUS §3.11) fixed in the same work. |
| 2026-12-10 | Wren | In the clean-up of the run files, the code that reads fits made before prior files and the exact mass-prior path both stay for now. |
| 2026-12-10 | Wren | A catalogue id on more than one row is refused: the readers stop, and the fit is recorded as bad input. |
| 2026-12-14 | Wren | The cleaned-up run files are merged into `nss-efsps` after same-seed checks on the Mac (fits, spectra, and the whole job script with real workers); no Blanca run of its own, CURC being down until 2026-12-16. |
| 2026-12-14 | Wren | NSS is replacing the fit method, so its code should be the repository's main folder, not a sub-folder. The coordinator drafts a layout with the run code as a package at the root, for her approval, before anything moves. |
| 2026-12-14 | Wren | The layout is approved: the package `minerva_nss/` at the root, with `fit/`, `priors/`, `prior_files/`, `products/`, `production_run/` (her name for the folder of the run's tools) and `data/`; tests, studies, input scripts, Blanca files and legacy code in root folders; the old pipeline's files in `legacy/old_pipeline/`. Merged after same-seed checks on the Mac; the Blanca comparison follows when CURC is back. |
| 2026-12-14 | Wren | Production mass prior, for now: Leja+20 made flat below 10⁹, uniform redshift. The emulator is retrained with the damping wing, which may fix part of the high-redshift problems; the prior is measured again on it (Gate B). |
| 2026-12-14 | Wren | The network's hidden layers run in float32 in production (S4), switched at Gate A with the new emulator. The evidence so far is 20 fits of one galaxy on one CPU type, so Gate B reports the gain per CPU type on the current code and the agreement with float64 at the same seeds, by redshift bin. The numerics tests against numpy stay in float64. |
| 2026-12-14 | Wren | Job memory stays at 40 GB. |
| 2026-12-14 | Wren | Order from here: finish the package move and update the docs; then threads for the prior in the production file, the run manifest with the band sets, and the compact per-fit file; the Blanca facts when CURC is back. |
| 2026-12-15 | Wren | "Production" is the only name for the production prior: the candidate file with the same content is removed, the previous content is kept under a dated name, and the finished prior-refit task lists are retired to `legacy/`. The stored fits keep the names of their time. |
| 2026-12-15 | Wren | The fix to the mass integral where the photometry prefers no galaxy goes in with the prior. |
| 2026-12-15 | Wren | The mass integral on faint galaxies (total S/N < 5) is judged on the posterior: correcting it moves log Z by less than 0.01 nats and no parameter's mean by more than 0.05 of its width. At S/N ≥ 5 the limit stays 0.01 nats per point. The test of bound-peaked points judges only points within 40 nats of the best fit. |
| 2026-12-15 | Wren | The A_V cap stays as it is, not normalised at each mass: normalising it costs a point of outliers and some real z ≥ 9 recovery, and does not help against the dwarf trap (M6). |
| 2026-12-15 | Wren | Run manifest (O1): results made under another manifest are refused and the job stops, with no automatic refit ("we don't want to spin up a million jobs if someone just made a typo"). The 1% spot check is a single run of its own. |
| 2026-12-15 | Wren | Per-fit file (P2): one file per fit; every stored spectrum on one binned grid at R≈1000, with the 16/50/84 percentiles (2026-12-16). The products are self-contained: a team member downloads the catalogue, and the larger combined files to plot spectra, photometry, SFH and p(z), with no per-fit file, no efsps and none of our code needed (sedpy may be assumed); an example script or notebook shows how. The combined files keep the spectrum percentiles, split into several files if too large; the wavelength grid need not be in every per-fit file. She sees a test file before the commit. |

Standing rules: one core per fit; robustness before speed; tests span redshift on real
galaxies and report by z bin; MIRI only in the MIRI run; never commit to Joel's or Emily's
repos (fork first); exact copy-paste commands for every Blanca step; bundles never in the
home folder and deleted after the copy; a finished run's fit files that nothing pending
reads are deleted from the Mac and Blanca, on Wren's yes; testing is sized to the change (no
fits re-run for a change that cannot alter a fit's result). Both in HANDOFF §7.

## 4. Design choices this plan rests on

1. **One run manifest per (field, band set).** A small JSON naming everything that defines the
   run (catalogue and its checksum, selection, filter list, sampler settings, prior file and
   hash, seed rule, code and emulator versions, output format, results root); every product
   carries its hash, and the status check refuses results made under another manifest,
   including a fit whose prior hash differs. Why: re-runs are reproducible and mixed-up runs
   detectable. Built on the O1 thread's branch, not merged (O1).
2. **Keep a compact weighted posterior sample per fit, derive everything else from it.** The
   dead points with their weights (parameters, drawn mass, log L), not only equal-weight draws.
   Why: re-weighting needs the low-posterior regions, and a format change then never forces a
   refit. Built (P1): 2,000 points, thinned by weight^0.7.
3. **Write locally, pack per element.** Fits, postprocessing and spectra write to the node's own
   disk; one packer per element appends finished fits to the element's single shard on
   `/scratch/alpine` every ~10 min. Why: the shared filesystem cannot take per-fit file traffic
   from many nodes (the Z1 runs). A requeue loses at most ~10 min of finished work plus the fits
   in flight. Built (O3); format in `shards.py`, use in `blanca/README.md`. CHUNK never changes
   within a run.
4. **Everything that changes fit numerics lands before the validation gate** (band sets, prior
   changes, speed changes, R8, the retrained emulator). The gate runs once, on the frozen
   configuration.
5. **One idempotent driver.** `nss_run.py submit` works out what is missing and submits only
   that, so running it again after any interruption is always safe (O2).
6. **One prior file per run, complete and explicit** (M1, built). `minerva_nss/prior_files/<name>.toml`,
   sections `[redshift]`, `[stars]`, `[dust]`, `[agn]`, `[nebular]`; every emulator input,
   `logmass` and the A_V cap appear once, free with prior and bounds or fixed; nothing comes from
   code defaults, and a file the code cannot honour is refused with the line named. Every fit
   stores the file, its hash and the clipped bounds; every rebuild uses that copy. Why TOML: it
   allows comments, needs no new dependency, and can be diffed, hashed and checked before a fit.
   Options as built (D8): top-hat flat in log M on [6, 12.5] (`tophat.toml`); `afe` free uniform
   on [−0.2, 0.6] (`afe_free.toml`); since M5, `mass_function` (`"leja20"`, `"cosmos2020"`),
   `flat_below` and redshift `prior = "galaxy_counts"`; `--mass-prior {tabulated,exact}` stays
   as the numerical method. Syntax and every kind: `read_prior_file.py`'s docstring, README §4,
   HANDOFF §4.
7. **Code organised by role, as a package** (D11, O11). The run code is the package
   `minerva_nss/` at the repository root (23 Python files): `fit/` for one fit, `priors/`
   for the code that reads, applies and shows prior files, `prior_files/` for the prior
   files, `products/` for what follows a fit, `production_run/` for the shards, the status
   tool and the setup check, `data/` for the three data files, and `utils.py` and
   `provenance.py` at its top. Beside it at the root: tests in `tests/`, validation studies
   in `studies/`, scripts that make input files in `make_inputs/`, the Blanca files in
   `blanca/` with the task lists of finished runs and the scripts that build them in
   `blanca/runs/<run>/`, superseded code in `legacy/` (the dynesty + Parrot pipeline's
   files in `legacy/old_pipeline/`), and the docs. The private catalogue subsets are
   outside the repository, in `nss_private_handoff/catalogs/` (HANDOFF §4). Commands run
   from the root as `python -m minerva_nss.<folder>.<file>`; nothing needs installing, and
   `pip install -e . --no-deps` adds short commands. How it got here: STATUS §4, the three
   entries from 'The code was not organised by role'. A change of layout edits the run code, a change under D9, so it is checked by
   same-seed fits before and after.
   Rules for new files:
   - a new file goes in the folder for its kind and gets a row in HANDOFF §4;
     `minerva_nss/` takes run code only;
   - the run code imports only run code, never a test, a study or a script from another
     folder;
   - no absolute paths and no dependence on the working directory; a private location comes
     from an argument or an environment variable, a place inside the repository from the
     path constants in `utils.py`;
   - one `test_<module>.py` per module;
   - a function that two files need is written once, in `utils.py`; showing or plotting
     has a file of its own; code that production no longer runs goes to `legacy/`;
   - comments describe the code as it is: no history, no plan labels, nothing a reader
     needs another document for (Wren, 2026-12-10; HANDOFF §7);
   - a task list is committed with the script that builds it, in its run's folder;
   - no photometry, per-galaxy results, logs or fit outputs in the repository folder.

## 5. Tasks

Size in brackets: S ≤ 1 day, M 2–4 days, L ≥ 1 week of agent work, excluding Blanca turnaround
(Wren or the postdoc runs every Blanca command). "numerics" marks a task that changes fit numbers
and must land before Gate A; other tasks are judged by D9's limits. "Step N" is its place in §6.

### R. Reliability of each fit

| ID | Task | Done when | Status | Numbers |
|---|---|---|---|---|
| R1 | Guards: caps, NaN-safe end, a `status` per fit honoured by the status check and catalogue [S] | toy with all log L = −inf ends; a test per status; a `timed_out` fit is not DONE | ✓ done (`8442ac2`) | STATUS §4 "Fits that never ended" |
| R2 | Per-fit diagnostics in the JSON: insertion-rank test, slice summary, redshift-solution table [M] | reproduces `studies/analyze_rhat.py`'s solution weights on the 21 galaxies, its finder fixed; insertion ranks uniform on the toy | todo (step 5); the solution finder needs its fix first | STATUS §3.11 |
| R3 | Seed rule in the manifest; library versions and CPU recorded per fit [S] | two submissions of one manifest on one CPU type agree for 20 galaxies within D9 | doing: library versions and the CPU model are recorded in every fit's JSON (`8442ac2`, with O4); the seed rule (every galaxy of a run at seed 0; the 1% spot check a run of its own at seed 1) is built with the manifest on the O1 thread's branch (`6915ece`), not merged; the two-submission check goes with the next Blanca run | — |
| R4 | Convergence in each band set: 21 galaxies × 20 seeds for BB, BB+MB, BB+MB+MIRI [M + Blanca] | the acceptance criteria reported per band set; any setting change decided by Wren | todo (Gate B) | STATUS §2.3, §3.8 |
| R5 | Representative two-seed test: ~2,000 random `use_phot = 1` galaxies by field and F444W, each band set [M + Blanca] | report of seed-pair \|Δz50\|/(1+z) > 0.15, weight and Δlog M differences by magnitude; Wren sets the pass line | todo (Gate B) | STATUS §3.2, §3.8 |
| R6 | High-precision reference for ~5 galaxies (one at z > 7); log Z error inflation factor in the products [S + Blanca] | width criterion checked; factor in the catalogue header | todo (Gate B); the factor is decided: × 1.5, × 2.5 at S/N ≥ 50 (STATUS §3.2) | STATUS §3.8 |
| R7 | Mass integral on real faint galaxies and BB-only fits, incl. where the best-fitting amplitude is not positive [S; maybe numerics] | against brute force on ≥ 20 real galaxies with total S/N < 5: at S/N ≥ 5 within 0.01 nats where the posterior is; at S/N < 5 correcting the posterior moves log Z by < 0.01 nats and no parameter's mean by > 0.05 of its width (Wren, 2026-12-15) | doing: done for BB+MB on the current emulator (56 galaxies, 31 of them faint; the non-positive-amplitude case fixed, `80bb719`); left: BB-only fits (after O1) and a larger faint sample on the retrained emulator (step 7) | STATUS §3.11 |
| R8 | Stored draws that cover the whole posterior: the weighted resample, a warning above 1% left out, the `exact` guard [S–M + Blanca; numerics] | see note R8 | ✓ done (`0477777`); Blanca refit of 1,223 Z1 fits: same sampling, stored percentiles corrected, photo-z unchanged | STATUS §4 "Stored draws left out part of the posterior" |
| R9 | Seed noise on two-solution galaxies: how far the split between solutions and log Z move from seed to seed, what predicts it, and what the products should quote [M + Blanca] | measured on the existing two-seed fits and on a seed-repeat run of 127 spec-z galaxies × 10 seeds; z 7–9, 9–11 and > 11 separate; a recommendation Wren decides on (weight error and flag in the products, the 0.10 criterion, any sampler change) | ✓ done (`89b825f`, `0fe2101`): two seed-repeat runs analysed; 1,000 live points stay; Wren chose three products, not built yet (they come with P4), and no refit of bright galaxies | STATUS §3.2 |
| R10 | Stored draws weighted by their expected volume: the mean of the 100 Monte Carlo weights, not of their logs [S + Blanca; numerics] | toys: stored draws match the exact posterior; real fits: the prior-start draws' share of the stored weight equals their share of log Z; the R8 refit | ✓ done (`0477777`), in the same change as R8 | STATUS §4 "Stored weights favoured the prior-start draws" |
| R11 | Narrow solutions found by only some seeds: why they are lost, a sign of it in a single fit, how common, the cheapest robust fix [M + Blanca; numerics] | why, the sign, the rate and the fixes measured with their cost; nothing worse across redshift, z 7–9, 9–11 and > 11 separate; Wren decides any setting. (The first criterion, found in 10 of 10 seeds, was not reachable at an affordable cost) | ✓ done (`bbba4d7`): measured on Mac reruns; no fix is cheap or complete; Wren decided no fix for now | STATUS §3.4 |

**Note R8.** Met differently from the plan in one point: with the resample the share left
unrepresented is 0 by construction and is recorded per fit, so no status value was added to
`pipeline_status.py`. Fits made before the fix: STATUS §3.1.

### Z. Photo-z and the emulator

| ID | Task | Done when | Status | Numbers |
|---|---|---|---|---|
| Z1 | Standing benchmark: every Z1b spec-z, tuning and confirmation halves, one frozen metrics script, fitted in all three band sets [M + Blanca] | see note Z1 | waiting (on O1's band-set switch, for BB only); two band sets done | STATUS §2.4 |
| Z1b | Spec-z truth from DJA by segmentation map, one source per spectrum, photo-zs never used [M] | Wren's by-eye check of the change list (z ≥ 7 + random 50) | ✓ done (`c61fa3b`); open (Wren): full EGS F444W mosaic | STATUS §4 "Spec-z truth" |
| Z2 | Per-outlier diagnosis by failure class: best χ² at the spec-z against the chosen z [M] | table per class: truth fits better / equal / worse | todo (step 3): only what is left after Z3/Z4 (z 5.5–7, F444W > 28); the M5 thread's note has a first look at the z 4–7 losses, not merged or checked | STATUS §2.4 |
| Z3 | Levers by re-weighting on the tuning half, confirmed by refit on the other half; first the stage-2 refits [L; numerics] | see note Z3 | doing: stages 2 and 3 refitted and analysed (2026-12-09); the prior is chosen for now (Wren, 2026-12-14) and is the production prior file (`80bb719`); zero points and error floor not refitted | STATUS §2.4, §3.5 |
| Z4 | The retrained emulator, which carries the Lyα damping wing (in E-FSPS since 2026-12-08): the z ≥ 9 bias and the chosen prior measured again on it [M + Blanca; numerics] | at Gate B on the benchmark: the z ≥ 9 bias, and production against the chosen prior on the stage-2 set; the prior stays only if it still helps without lowering z ≥ 9 recovery | waiting (on Joel's emulator); the refits with our per-band correction are dropped (Wren, 2026-12-09) | STATUS §3.6, §3.7 |
| Z5 | Close-pair photo-z test for the faint end, where there are no spec-zs (Quadri & Williams 2010): a basic version [M] | tool and its test committed; validated against spec-z truth on eazy and production Prospector; states the sky density of fits it needs; then run on the pilot and on re-weighted production fits | ✓ done (`4a1ded1`; the thread's numbers, not rechecked by the coordinator): `studies/close_pairs.py` and its test; validated on eazy and production Prospector; run on the catalogue's production Prospector chains of COSMOS and EGS re-weighted to flat below 10⁹, which are dense enough on the sky, so the pilot is not needed for it. An overall validation, no Blanca run of its own (Wren). Rerun for another prior as needed (about 12 min per field) | STATUS §3.5 |
| J1 | Requests to Joel: the retrain and the damping-wing / mass-prior note [S; numerics] | new emulator md5 in the manifest; numerics tests pass on it | doing: Joel confirmed the retrain to Wren (2026-12-09) and the damping wing is in E-FSPS; open with him: the date, whether the 29 inputs and 42 bands stay, his view of the flat low-mass prior, and two questions from the M5 thread that nobody has checked: what neutral fraction the damping wing assumes at z 5–6, and whether the training spectra carry a Lyα line. Wren asks him for three more bands in the new emulator (2026-12-15, in the O1 thread; by the coordinator's reading the catalogue bands the emulator lacks: F098M, F470N and the ACS F475W of COSMOS; to confirm at O1's merge) | STATUS §3.6, §3.7 |

**Note Z1.** The sample: every Z1b spec-z on a `use_phot = 1` source in UDS, COSMOS and EGS,
including every one above z 7; possible blends and conflicting spectra flagged, not dropped;
split by id hash. The metrics script: z50, outliers |dz|/(1+z) > 0.15, σ_NMAD and bias, by z
(7–9, 9–11, > 11 separate) and magnitude, raw and weighted to the parent pool, with eazy
non-fits and `spec_suspect` handled explicitly and eazy and production alongside. Done when the
script reproduces the 2026-11-16 specz1k numbers and the fits are done: 9,642 galaxies × 3 band
sets (~4.0k core-hours).

**Note Z3.** Candidates: mass priors (the top-hat and M5's options), NSS's own per-band zero
points, a lower error floor; not yet tried: nebular and line priors, q_PAH tied to mass or
metallicity. Choose by outlier rate and σ_NMAD weighed at least equally, with no z or magnitude
bin worse and z ≥ 9 recovery not reduced; any replacement of the mass function keeps the
high-mass cut-off. Two rounds at most. Done when the chosen prior set is confirmed by refit on
the confirmation half. **Stages 2 and 3 (done 2026-12-09):** the five priors Wren chose (§3)
on 4,362 spec-z galaxies (4,163 of the tuning half for the ranking; 199 confirmation-half
galaxies for the two vetoes only) and on 1,611 random catalogue galaxies without a spec-z;
with the MIRI set 36,739 fits, 2.9k core-hours. Prospector-β by re-weighting. Results:
STATUS §2.4.

**Note J1.** Asked for: one mixture component drawn from the Prospector-β SFH prior; coverage
kept to z 15; an emulator error term matching the new training; duste_gamma sampled up to 1;
one cosmology for distances and ages (Planck18 preferred; training used WMAP9). To stay the
same: the 29 parameters and ranges, the 42 bands, Chabrier IMF, w256, file layout. The second
note (private `benchmark/v45/note_joel_dampingwing_flatM.md`): retrain with a damping-wing input
or use our per-band correction (settled: the damping wing is in E-FSPS and comes with the
retrain); and his view of a flat log M prior for photo-z fits (Wren talks to him).

### M. Model and priors: one prior file per run

| ID | Task | Done when | Status | Numbers |
|---|---|---|---|---|
| M1 | Prior file, loader, `show`, task lists by prior name, every rebuild from the stored prior [M] | `production.toml` matches `652a242` within D9 at z 0.1–11; older-settings files match theirs; every refusal tested; Wren has seen `show` for `production.toml` | ✓ done (`ddb1a2b`); Wren saw `show_prior.py`'s output for `production.toml` on 2026-12-15, and its plot is labelled since (`80bb719`) | STATUS §4 "Priors spread over five places" |
| M2 | Top-hat mass prior, flat in log M on [6, 12.5] (`tophat.toml`) [S; numerics if adopted] | JAX and numpy agree; mass integral matches brute force; draws flat at z 0.5, 3, 8, 12 | doing: built; brute-force test left (step 3) | STATUS §3.11 |
| M3 | Fix or free any parameter from the file; first [α/Fe] (`afe_free.toml`) [S, + Blanca if adopted; numerics if adopted] | prior, likelihood, postprocessing and spectra tests pass with `afe` free; smoke fits across z; if adopted, 21 × 20 meets the criteria | doing: built; tests left (step 3) | — |
| M4 | Science check before adopting M2 or M3: Z1 metrics by z bin, dwarf-trap count, refits, mass posteriors, faint low-z galaxies [S + Blanca] | report to Wren stating that with the A_V cap the effective log M prior is not flat; adoption is hers | doing: photo-z metrics by z bin, faint low-z galaxies and the shift in log M measured in stages 2 and 3; SFR and SFH posteriors not looked at; `afe` todo | STATUS §2.4, §3.5 |
| M5 | Mass and redshift prior options: flat below a break, COSMOS2020, z weighted by galaxy counts [S; numerics if adopted] | JAX and numpy agree; draws follow the intended shape at z 0.5, 3, 8, 12; mass integral matches brute force | ✓ done (`c455cf8`); the `exact` guard came with R8; the prior chosen for now (Leja+20 flat below 10⁹; Wren, 2026-12-14) is the content of `production.toml` (`80bb719`), its mass integral checked at every z on 56 real galaxies (R7) | STATUS §2.4, §3.5, §3.11 |
| M6 | The A_V cap and the mass prior a fit uses: the cap removes dusty low-mass combinations without giving their weight back to that mass, so the prior on log M is not the file's (about 5× lower toward 10⁶ than at 10⁹). Normalise the cap at each mass, or keep it; and whether the mass grid should follow the cap's edge (R7) [M; numerics if adopted] | both options measured on the 48-galaxy dust test set and on the stage-2 and stage-3 fits (by re-weighting where that serves), outliers and σ_NMAD side by side, z 7–9 / 9–11 / > 11 separate; the choice is Wren's | ✓ done: both options measured by re-weighting stored fits (no galaxy needed a refit; `studies/av_cap_normalisation.py`); the cap stays as it is (Wren, 2026-12-15); with it, the mass grid need not follow the cap's edge | STATUS §3.5 |

### S. Speed

| ID | Task | Done when | Status | Numbers |
|---|---|---|---|---|
| S1 | Why Gold 6230 is 1.98× at full load: time a full node per type, with and without an AVX2 cap; up to ~15% of total [S + Blanca] | per-type table; flag adopted or type dropped | todo (step 4) | STATUS §3.10 |
| S2 | Fixed chunk shapes, so the last chunk does not recompile [S] | outputs the same within D9 | ✓ done with S3 (`aebc1fc`) | STATUS §2.2 |
| S3 | Many galaxies per process (queue workers), reusing the compiled fitter and prior-draw outputs [M; numerics] | numerics tests by z pass; 21 × 20 convergence unchanged; memory per process measured | ✓ done (`aebc1fc`); restart test with workers in O5 | STATUS §2.2 |
| S4 | Network hidden layers in float32 (switch built, off by default); ~8% [S; numerics] | switched on at Gate A; recorded in the fit JSON; Gate B run on it, reporting the gain per CPU type and the same-seed agreement with float64 by z bin (7–9, 9–11, > 11 separate) | decided (Wren, 2026-12-14): float32 in production; the switch is made at Gate A (step 6) | STATUS §2.1, §2.2 |
| S5 | Asynchronous slice chains instead of blackjax's lockstep chains [M–L; numerics] | toys unbiased; ≥ 1.4× on one Blanca core; 21 × 20 convergence unchanged (all met) | ✓ done (`12b3803`; in the fitter and the default, `b37064f`; D10) | STATUS §2.2, §4 "Likelihood evaluations wasted by slice chains in lockstep" |
| S6 | Job-level waste: no fit that cannot finish, 8 h limit, spectra in the fit pool, limits and CPU list per type and queue; ~10%, more at scale [S] | idle core-time per element < 5% in the pilot | doing: 8 h, `FIT_BUDGET_S`, spectra in the pool built (`20b31e2`); 40 GB per job confirmed (Wren, 2026-12-14); per-type settings todo (step 5) | STATUS §2.1 |
| S7 | Skip refits for unchanged band sets (D4); 25% of fits [S] | driver skips them; the collector copies every product with a source-run column | todo (step 5) | — |

Not planned: fewer inner steps or live points (robustness first); mid-fit checkpointing (a
preemption loses at most part of one fit per core).

### O. Operations

| ID | Task | Done when | Status | Numbers |
|---|---|---|---|---|
| O0 | Fix the restart logic's faults found in review (exit status, circuit breaker, failure counting, shallow checks) [M] | each fault has a unit test or chaos case | ✓ done (`8442ac2`); Blanca restart test passed | STATUS §4 "Restart logic" |
| O1 | Run manifest (§4.1) with the prior-hash check; `--band-set` with D3's lists; `EXTRA` appends; band set passed to reruns; UVIS names mapped [M] | three band sets of one galaxy give three labelled outputs; MIRI read matches D3 | doing: MIRI part done (`652a242`). The rest is built, tested on the Mac and committed on the O1 thread's branch (`6915ece`; merged there with the production prior, `4f9db68`), not merged here: it follows the per-fit file's merge, since both edit the runner, the status check and the postprocessing (the thread's report, not checked): `--band-set` with the lists in code, the manifest and its refusals in the fit, the status check and the job script, `EXTRA` adding to the defaults, the UVIS names mapped, and three labelled outputs of one galaxy. Mapping UVIS adds F275W to COSMOS and EGS fits and F336W to COSMOS fits, which no fit so far had (STATUS §3.9) | STATUS §3.9 |
| O2 | The driver `nss_run.py`: `init`, `submit`, `status`, `collect`, `reweight`, `qa`; no hand-edited lists or array ranges [M–L] | a field launched, interrupted and finished with only `submit` and `status` | todo (step 5) | — |
| O3 | Node-local writing, one shard per element, readers on shard indexes; copy to `/pl/active`; space check [M–L] | status of a 230k run in seconds; thousands of files per field-run; nothing under `/projects`; ≥ 100-element load test at quiet cost | doing: built, two Blanca runs passed (`20b31e2`); copy and space check not built | STATUS §2.5, §3.9 |
| O4 | Bundle and provenance in every JSON and product [S] | no "unknown" code version in any Blanca product | ✓ done (`8442ac2`); RSS units unchecked | STATUS §4 "Restart logic" |
| O5 | Chaos test on O3's layout on `preemptable` [M + Blanca] | `RESULT: PASS` on Blanca; see note O5 | doing: one-element test on queue workers passed on Blanca (job 30189730, `62fffcb`); two or more elements on `preemptable`, full disks and the requeue limit todo (step 5) | STATUS §2.5, §4 "Restart test did not fit the queue workers" |
| O6 | Runbook (one page, exact commands) and a dry run [S] | the postdoc runs the pilot from the runbook alone | todo (step 5) | — |
| O9 | Blanca facts: (a) is `/pl/active` visible inside a job; (b) node-local disk per CPU type [S + Blanca] | both recorded in STATUS §5 | doing: (b) most types probed; (a) todo, carried from step 2 into step 4, needs Blanca | STATUS §3.9 |
| O10 | A time-limit requeue that cannot get stuck: long steps in the background, a watchdog [S] | a chaos case with a status scan stalled across the signal ends REQUEUED | ✓ done (`20b31e2`); the stalled status scan and the watchdog requeued on real Slurm in the restart test (job 30189730) | STATUS §4 "Slowdown on the shared filesystem" |
| O11 | Map out where everything should go (Wren approves the map), then move it [M–L + Blanca] | after the move every suite, a bundle build and the fake-fit rehearsal pass; a same-seed fit on Blanca is unchanged | done on the Mac, in three parts. Folders by role (2026-12-10; everything but the run code). Clean-up of the run files (2026-12-14, by Wren's instructions of 2026-12-10 in §3): plain names, the sampler and the prior display in their own files, shared helpers once, one shard reader, the review's 13 findings fixed with tests. The run code as the package `minerva_nss/` at the repository root (2026-12-14, `02dafd5`, by the layout Wren approved that day): 23 run files, the old pipeline in `legacy/old_pipeline/`. After each part the same seed gives identical fits, draws and spectra, alone and through the job script, and every test passes from the tree and from a bundle. To do: the Blanca comparison, 20 fits from the code before the clean-up (`d96a57d`) and 20 from the package, about 30 min on CASA's own node, when CURC is back (2026-12-17) | STATUS §4 (the three entries from 'The code was not organised by role'), §3.3 |

**Note O5.** Cases: real preemption, `mpirun` death, missing catalogue, full disk (local and
shared), truncated but openable h5 and shard, duplicate submission, status during a run, the
`MAX_REQUEUE` path, a file operation stalled across the time-limit signal, a requeue between two
packings; preempted fits have zero failure counts. First the one-element `CHAOS=1` test on the
merged code (step 2: passed on queue workers, job 30189730, 1 h 36 min on CASA's own node),
then ≥ 2 elements on `preemptable` (step 5).

### P. Products

| ID | Task | Done when | Status | Numbers |
|---|---|---|---|---|
| P1 | Weighted-sample store and `nss_run.py reweight`: new prior in, re-weighted columns, ESS and a refit list out [M] | re-weighted z weights match refits within seed noise above the ESS threshold; threshold and bytes per fit recorded | ✓ done (`9ab8392`): 2,000 weighted points per fit, 0.12 MB; rule: re-weight when the ESS keeps at least half, else refit; `nss_run.py reweight` will call it (O2) | STATUS §2.6 |
| P2 | One compact per-fit file and a single format bump: compressed draws, no derivable columns, quantised spectra, float32 [M] | ≤ 0.35 MB per fit with spectra and the P1 store (≤ 0.6 TB in all); postprocessing tests pass | doing: built and tested on the Mac on the P2 thread's branch, not committed or merged (the thread's report, not checked): about 240 kB per fit in a shard, 0.42 TB for 1.63M fits; sampling and the full-posterior percentiles unchanged at the same seed. After Wren's look at a test file (2026-12-15 and 16, §3): the wavelength grid is out of the per-fit file, every stored spectrum is on one binned grid at R≈1000 with its 16/50/84 percentiles, the combined files are built per field and split into parts, and an example plots from the catalogue and the combined files alone | STATUS §3.9 |
| P3 | Postprocessing regenerable from the P1 store [S] | regenerated file equals the original within D9 | doing: built with P2 on the same branch, not merged (the thread's report): a regenerated file keeps the posterior, the draws and the spectra; its percentiles differ from the full-posterior ones by a median 0.9% of the 16–84 width (up to 12%), outside D9, so the file keeps the full-posterior percentiles and regeneration serves a changed definition | — |
| P4 | Collected products per (field, band set), each complete, run name in every file name; see note P4 [M] | built for the pilot; reviewed by Wren | todo (step 5) | STATUS §3.9 |
| P5 | Catalogue builder: any field, incremental, resumable, atomic, deep validation [M] | a 230k field built in one job; killed and resumed in a test | todo (step 5) | STATUS §3.9 |
| P6 | Team documentation and a small reader module, one example notebook [S–M] | a team member loads p(z) and an SFH from the README alone | todo (step 5); `README.md` covers fitting and priors only | — |

**Note P1.** Built as a thinned weighted set (all dead points above a weight cut did not fit
the byte budget), tested on the stage-2 and stage-3 fits, where every galaxy has its own fit
under each new prior. The fit's own prior is read from the copy stored with it; `submit` will
accept the refit list (O2).

**Note P4.** FITS catalogue with quality columns (`status`, χ², bands used, ESS, convergence
flag, number of redshift solutions, second solution's z and weight, source run) and the
seed-noise columns of STATUS §3.2 (weight error per solution, "preferred solution uncertain"
flag, inflated log Z error); p(z) on a common grid to z = 15 from the full weighted posterior;
a redshift-solution table; chains, SFH and spectra as now; full provenance in headers; units
as attributes.

## 6. Order of work, gates and expected timing

Wren agreed to this order on 2026-12-07. The schedule of 2026-11-16 has passed. Since 2026-12-07
the work runs as separate threads (HANDOFF §7), so S5, M5 and S2+S3 finished ahead of their steps.
Estimates are agent work plus Blanca turnaround; Wren or the postdoc runs every Blanca command.
Uncertain: Blanca round trips over the holidays and the date of Joel's emulator. Steps 4 and 5
wait on neither Joel nor the prior and run as parallel threads; the driver and the products may
be finished before the emulator arrives (Wren, 2026-12-09).

| Step | Work | Estimate | Status |
|---|---|---|---|
| 1. Prior file | M1 and the code parts of M2, M3 | — | ✓ done (`ddb1a2b`) |
| 2. Running at scale | O3, O10, S6's time limit and spectra in the pool; then the one-element restart test on the merged code (O5); O9 (a). Every later Blanca run depends on it | restart test 1 h 36 min on CASA's own node (5 cores) | ✓ done except O9 (a) (`20b31e2`; restart test `62fffcb`, job 30189730) |
| 3. Photo-z confirmation | Stage-2 and stage-3 refits (done); the choice of prior (Wren: Leja+20 flat below 10⁹ for now, 2026-12-14); what is left of Z2; M2's and M3's tests; the close-pair tool (Z5) | stages 2 and 3 took 2.9k core-hours | doing: refits done and analysed 2026-12-09; the prior chosen for now 2026-12-14 and in the production prior file 2026-12-15; Z5 done; Z2, M2's and M3's tests not started |
| 4. Foundations | P1 (done) → P2, P3; the folders, the clean-up of the run files and the package at the root (O11, done on the Mac); the chosen prior into the production prior file (done); rest of O1, R3; S1; R7; M6 (done); O9 (a) and O3's copy; readiness for the new emulator (J1) | ~2 weeks, in parallel threads | doing: R8, R10, R9, R11, S5, P1, O11 and the prior in the production file done; R7 done but for BB-only fits; M6 done; O1 and P2 built on their branches, not merged |
| 5. Driver and products | O2, P4, P5, P6, O6, R2, S7, the rest of S6, then O5 with ≥ 2 elements | ~1½–2 weeks + Blanca chaos test | todo |
| 6. **Gate A, configuration freeze** | Joel's retrained emulator swapped in, with the damping wing; the network switched to float32 (S4); the chosen mass prior and D8's choices in the production prior file; R8's and R10's fixes in (done); S5 the sampler (done); one commit the manifest names; every numerics suite passes (below the table) | not before early January; nearer mid-January at the task sizes | todo |
| 7. **Gate B, validation per band set** | R4, R5, R6, the Z1 benchmark with Z4's confirmation (9,642 × 3), O5: ~45k fits, ~6k core-hours; S4's float32 against float64 at the same seeds (gain per CPU type, agreement by z bin); plus production against the chosen prior on the stage-2 set (~8.7k fits, ~0.7k core-hours, estimate). Reported criterion by criterion, outliers and σ_NMAD side by side, z 7–9 / 9–11 / > 11 separate; Wren decides pass | ~1 week | todo |
| 8. **Gate C, pilot** | ~10,000 `use_phot = 1` galaxies per field (random), BB+MB, run by the postdoc from the runbook, end to end with one re-weighting demo; measures failures, wall time per CPU type, idle cores, storage, status and collect times | ~1 week | todo |
| 9. Production | One field and band set at a time: BB+MB, then BB only, then BB+MB+MIRI, skipping unchanged galaxies (S7); a 1% second-seed spot check at 52 inner steps during each run; QA report, packing, copy to PetaLibrary, scratch released | late January at the earliest, 2–3 weeks | todo |
| 10. After | Re-weighting studies; refit only the galaxies the tool lists; GOODS-N (and GOODS-S) once their catalogues exist and D3's open point is settled | — | — |

Gate A's suites: HANDOFF §3's quick checks plus `test_mass_integrated_likelihood`, `test_dust_prior`,
`test_apply_priors`, `test_read_prior_file`, `test_mass_prior_kinds`, `test_postprocess`,
`test_generate_spectra` and `test_pipeline_status`. Fix what the pilot shows; rerun it if anything in
the fit changed.

## 7. Risks to keep in view

- **Photo-z may stay short of eazy's with physical priors.** The gap is in multi-solution
  posteriors. Refits confirm that a mass prior flat at low mass closes 1.5 of the 4 points;
  the zero points and the error floor are unconfirmed. If the gap remains, Wren chooses
  between shipping and delaying (D1). STATUS §2.4, §3.5.
- **The production mass prior, flat at low mass, helps photo-z and changes the catalogue.** Measured in
  stages 2 and 3: two to three times as many catalogue galaxies at z > 7, with no truth to
  check them; a few more confidently wrong z ≥ 9 picks and faint z < 1 galaxies missed; log M
  up by 0.06–0.13 dex below 10⁹; SFR and SFH posteriors unmeasured. The spec-z sample has
  almost no faint galaxies really at low z. The close-pair test (Z5) finds the photo-z error
  unchanged where it can measure it (F444W 24–27) and cannot measure it fainter (STATUS
  §3.5). Any replacement keeps the high-mass cut-off.
- **High redshift is thinly tested.** Z1 has every available z ≥ 9 spec-z; until the retrained
  emulator with the damping wing (Z4) z ≥ 9 redshifts read high. STATUS §3.6.
- **Tuning priors on the test sample.** Hence the tuning/confirmation split.
- **Fits made before the stored-draw fixes** (R8, R10; `0477777`) store biased draws; anything
  built on them, Z1's MIRI numbers included, inherits it until refitted. STATUS §3.1.
- **Seed noise on two-solution galaxies** exceeds the quoted errors, most in bright galaxies.
  The products will quote it; the bright galaxies are not refitted. It bears on Gate B's
  solution-weight criterion. STATUS §3.2.
- **A narrow solution missed in some seeds (R11)** leaves a fit's p(z) and log Z wrong with no
  sign of it in that fit: about 2% of the fits of the 127 seed-repeat galaxies, catalogue rate
  unknown. No fix for now (Wren, 2026-12-09): each fix costs 2.1–3.3× every fit and cures only
  part, and on two of the four known galaxies finding the solution makes the photo-z worse,
  which is a prior question. STATUS §3.4.
- **Small model changes change the sampling problem.** A free `afe` adds a dimension the 32
  steps were not tuned for, and what `logzsol` means with `afe` ≠ 0 is Joel's to confirm; a
  top-hat moves prior weight from dwarfs to massive galaxies. Neither is adopted without M4's
  report and R4's check.
- **The retrained emulator arrives late or behaves differently.** Gate A slips with it.
  E-FSPS's model has changed since the current network (AGN, dust emission, age bins) and the
  inputs may change with it (STATUS §3.7); prior choices are re-confirmed on the new network
  (Z4). A change after Gate B is a new run.
- **Shared limits.** 2,000 preemptable cores per user; PetaLibrary space is shared with Ikki.
- **The shared filesystem under load.** O3 removed the Z1 slowdown in two 100-element runs. Not
  yet shown: hours-long runs with ~95 elements; shards of hundreds of MB (production reaches
  ~1 GB); a restart with fits already packed; `FIT_BUDGET_S`. The pilot is the first long run.
- **The CPU constraint against queue time.** Narrow lists keep slow types out but jobs may not
  start; S6 sets it per run.
- **Prior files edited under a run.** Nothing merged yet compares a fit's stored prior hash
  with the current file (O1, built on its branch). `production.toml` changed content on
  2026-12-15, so until then every new run takes a new run name (HANDOFF §9). The Z1 results sit under `<RUN>/mass/`; a Z1 task list written now names
  `production` and would refit everything.
- **The schedule has slipped once.** Step 2 comes first because every later Blanca run depends
  on it; of step 2 only O9 (a) remains.
- **More than one session in one worktree.** Agree which files each owns before editing; never
  unpack a new bundle on Blanca while a job runs from the code there.

## 8. Where the review material is

All locations are in STATUS §5, "Where things live".
