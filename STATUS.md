# NSS fitter: current status

**As of 2026-12-14.** The current state of the NSS fitter (blackjax nested slice sampling with
the E-FSPS emulator, branch `nss-efsps`, package `minerva_nss/` at the repository root). The other path, dynesty + Parrot on
branch `speedup-dynesty`, is not covered here. What is left to do, in what order, and every
decision with its date: [`PRODUCTION_PLAN.md`](PRODUCTION_PLAN.md). Setup, code map and
pitfalls: [`HANDOFF.md`](HANDOFF.md). How to fit a galaxy: [`README.md`](README.md) (draft).

This repo is public: MINERVA ids are fine here; photometry and per-galaxy results stay in the
private `nss_private_handoff/` (§5). Keep this file consistent top to bottom.

## 1. Where NSS stands

- **Works today:** with the redshift free, fits find every redshift solution and agree between
  seeds on the 21 hard test galaxies (§2.3). Every prior is in one readable file. Each fit
  postprocesses itself; spectra and the catalogue follow. Jobs restart until every fit is done.
  Results are written on the node's own disk and packed into one file per array element (§4).
  Fits run as queue workers that compile once per process. Two Blanca runs of 2,000 fits passed
  (§2.5).
- **Merged into `nss-efsps` on 2026-12-08:** in one merge commit (`a4b4b59`), S5, asynchronous
  slice chains (`12b3803`); M5, new mass and redshift prior options (`c455cf8`); S2+S3, compile
  once per worker (`aebc1fc`). Then the asynchronous chains inside the fitter, as its default
  (`b37064f`; §2.1, §2.2). Then the restart test on queue workers (`62fffcb`; §2.5, §4) and
  the code of the seed-noise study (`89b825f`; §3.2). On 2026-12-09: the two fixes to the
  stored draws (`0477777`; §4), then the code of the seed-noise study's second round
  (`0fe2101`; §3.2); each of these was tested on Blanca and committed on its own branch first.
  Then the study of narrow solutions that some seeds miss (`bbba4d7`; §3.4), Mac fits only.
  Then the task lists of the stage-2 and stage-3 prior refits with the script that builds them (the M5
  thread; `272562d`; §2.4), which add no fitter code. Then the stored weighted posterior and
  the re-weighting tool (the P1 thread; `9ab8392`; §2.6). On 2026-12-10 the files were
  sorted into folders by role (§4, 'The code was not organised by role'). On 2026-12-14 the
  run files were cleaned up (the O11 thread; `32b113d`, `34b197c`, `d485c1c`): plain names,
  one job per file, shared helpers written once, and what a review found that could go wrong
  fixed. The same day the run code became the package `minerva_nss/` at the repository
  root, with the old pipeline's files in `legacy/old_pipeline/` (`02dafd5`; §4, 'NSS replaces the fit method…';
  HANDOFF §4). A fit computes what it did through all three. On 2026-12-15 the production
  prior file took the mass prior Wren chose, with a fix to the mass integral where the
  photometry prefers no galaxy (`80bb719`, `7c284b4`; §2.1, §3.5; §4, the three entries from 'The production prior file…'),
  and the close-pair photo-z test was added (`4a1ded1`; §3.5). The study of the A_V cap
  against a cap normalised at each mass was added too (`a616d93`; §3.5).
- **Being worked on:** the run manifest with the band sets and the seed rule (O1 thread;
  committed on its branch, `6915ece`, and merged there with the production prior,
  `4f9db68`) and the compact per-fit file (P2 thread; built on its branch, not
  committed). Neither is merged: the per-fit file goes first, then the manifest (§3.9).
- **Open:** photo-z still trails eazy (on the stage-2 set 8.7% outliers with the production
  prior, eazy 6.3%; §2.4); the split between two redshift solutions moves
  from seed to seed by more than any quoted error (§3.2); a narrow solution is found by only
  some seeds in a few galaxies, with no sign of it in a single fit and no fix for now (§3.4);
  NSS reads high at z ≥ 9 until Joel's retrained emulator, which carries the damping wing,
  arrives (§3.6, §3.7); BB-only and MIRI band sets and a random sample are not yet validated;
  the production products and the run driver are not built; the clean-up and the package
  move are not yet compared on Blanca (§3.3). All in §3.

Tests on the three branches merged together (Mac, 2026-12-08, before the merge was committed):
- The unit and numerics suites pass, 14 runs (`check_setup`, `test_read_prior_file`,
  `test_mass_prior_kinds`, `test_apply_priors`, `test_tabulated_mass_prior`, `test_dust_prior`,
  `test_async_update`, `test_compile_once`, `test_pipeline_status`, `test_fit_guards`; prior and
  likelihood on UNCOVER 58858 and UDS 1212906).
- S5's sampler through the compile-once engine with an M5 prior file, four galaxies at z 0.14,
  2.1, 4.0 and 8.5: the same fits as blackjax's (same iterations and log Z, percentiles within
  5e-14 of the posterior width), with 2.4–2.7× fewer evaluations.
- One queue worker over seven fits under four prior files: every fit equals its
  one-galaxy-per-process fit exactly; the engine is reused within a prior and band list and
  rebuilt at each change.
- M5's brute-force mass-integral test: 7 of 8 runs pass (§3.11).
- Logs: private `results/merge_s2s3_s5_m5_20261208/` and `results/merge_s5_m5_20261208/`.

Tests on the asynchronous chains inside the fitter (2026-12-08): §4 "Likelihood evaluations
wasted by slice chains in lockstep"; logs in private `lockstep_s5/wire/`,
`lockstep_s5/blanca_wired/` and `results/merge_s5_wiring_20261208/`.

Tests on the restart test and the seed-noise code merged together (Mac, 2026-12-08): the status
tests, the job script's helper and lock tests, the seed-noise test and the fake-fit restart
rehearsal pass (the coordinator; private `results/merge_o5_r9_20261208/`); the whole restart test
with the real fitter and spectra passes with asynchronous chains, 76 checks in 22 min (the O5
thread; private `results/restart_test_workers/merged_0cdc716/`).

Tests on the stored-draw fixes on the merged code (Mac, 2026-12-08, the coordinator): 17
unit-suite runs pass; three refit galaxies (27%, 74% and none of the posterior left out in Z1)
give the same fit with asynchronous chains, with blackjax's, and on Blanca (same iterations,
log Z and stored draws). Logs: private `results/merge_r8_20261208/`.

Tests on the seed-noise second round's code (Mac, 2026-12-09, the coordinator): both test
files pass, the script that builds the task list reproduces it, and rerunning the analyses of both rounds
reproduces the stored numbers and tables. Logs: private `results/merge_r9_20261209/`.

Tests on the stage-2 and stage-3 task lists (Mac, 2026-12-09, the coordinator): the merge adds
seven files and changes none; the test of the script that builds the lists reproduces them and
`tests/test_read_prior_file.py` loads the new prior file. No fit was run: no fit can change.

Tests on the stored posterior and the re-weighting tool (Mac, 2026-12-09): the P1 thread ran
its three new test files, the seed-noise test and the status tests on the merged tree; the
coordinator ran `test_posterior_store`, `test_reweight`, `test_run_fits`, `test_fit_guards`
and `test_pipeline_status` on the same commit, and one short fit of UNCOVER 58858 whose store
(119 kB) reads back with the percentiles of the fit's own summary. The sampling code is
unchanged, so no fit was re-run on Blanca; the first Blanca run with the store is its check
there (Wren, 2026-12-09: no separate run for it).

Tests on the re-organisation (Mac, 2026-12-10, a sub-agent and then the coordinator): every
test file gives the same result from its new folder as before the move: 24 pass (16 in
`tests/`, the 7 of `studies/`, and the test of the prior-refit task lists);
`tests/test_prior_start.py` ends FAIL with the same numbers as before (§3.11); the two that
need arguments (`test_postprocess.py`, `test_generate_spectra.py`) were not run in full. A
bundle built from the new layout holds the run code, the prior files, `tests/`, `blanca/`,
`studies/` and the 12 catalogue subsets. From the unpacked bundle, without the private
folder as on Blanca: seven tests pass (among them the five that use study code), the
fake-fit rehearsal passes, and short real fits of UNCOVER 58858 and of a MINERVA test galaxy
write stores that read back. The run code changed in two text strings only, so no fit was
run on Blanca; the first Blanca job from a new bundle confirms the layout there.

Tests on the run-code clean-up (Mac, 2026-12-10 to -14; the clean-up thread, then the
coordinator on the merged tree):
- The thread, after its second and third steps: 20 tests in `tests/`, the 8 of `studies/`
  and the test of the prior-refit task lists pass, from the tree and from an unpacked
  bundle without the private folder; `tests/test_prior_start.py` ends FAIL with the same
  numbers as before (§3.11); the fake-fit rehearsal passes. Eleven of the 13 fixes have a
  test that fails on the code before them; the other two are a default and a help text.
- Same seed, code before against code after, identical in every stored number (fit
  summary, samples, all `_post.h5` datasets): UNCOVER 58858 and UDS 1197855 as single fits;
  the spectra of UDS 1197855 (the 10,992-pixel best fit, its percentiles, rest-frame
  magnitudes); and four test galaxies through the whole job script with real fit workers
  and spectra drains (`rehearse.py --mode real`, production settings).
- The coordinator, on the merged tree: UNCOVER 58858 (seed 0, 200 live points) with the
  code before the clean-up (`d96a57d`) and with the merged code gives the same samples,
  the same summary and the same `_post.h5` datasets; only paths, times, the code record,
  the note about spectra and `prior_fingerprint` differ. `test_utils`,
  `test_shard_readers`, `test_refusals_and_records`, `test_read_prior_file`,
  `test_pipeline_status`, `test_reweight`, `test_posterior_store` and `test_fit_guards`
  pass. No old file name is left outside `legacy/`.
- Not run on Blanca: CURC is down 2026-12-14 to -16. The package move's Blanca comparison
  starts from the code before the clean-up, so it checks both (§3.3).

Tests on the package move (Mac, 2026-12-14; the O11 thread, then the coordinator):
- The thread, same seed, the code before (`45f82ba`) against the package: UNCOVER 58858 and
  UDS 1197855 as single fits give the same log Z, samples and `_post.h5` datasets; the
  spectra of UDS 1197855 are the same in all 102 datasets; four test galaxies through the
  whole job script with real fit workers and spectra drains (`rehearse.py --mode real`)
  give the same 27 result files, fit for fit. The fit summaries differ only in times,
  paths, memory, the code record and `prior_fingerprint`.
- The production prior's sha256 is unchanged, `show_prior` gives the same text and plot, and
  `check_setup` passes. A plain install in a fresh environment carries all the code, the 17
  prior files and the 3 data files, and gives the seven short commands.
- All 31 test files (22 in `tests/`, the 8 of `studies/`, the test of the prior-refit task
  lists), from the tree and from an unpacked bundle without the private folder: 30 pass,
  and `tests/test_prior_start.py` ends FAIL with the same numbers as before (§3.11).
- The coordinator, on the thread's tree: UNCOVER 58858 (seed 0, 200 live points) from
  `45f82ba` and from the package gives the same log Z, samples and `_post.h5` datasets,
  and the summaries differ only as above; no data or result file is tracked beyond the
  three data files and the tests' references; the import path is set only for
  efsps-photfit and E-FSPS. On the merged tree: `test_utils`, `test_shard_readers`,
  `test_refusals_and_records`, `test_read_prior_file`, `test_apply_priors`,
  `test_pipeline_status`, `test_reweight`, `test_posterior_store` and `test_fit_guards`
  pass, `check_setup` passes and the smoke fit of HANDOFF §3 runs.
- Not run on Blanca: CURC is down. The comparison is prepared (§3.3).

Tests on the production prior change (Mac, 2026-12-15; the merged tree, by the coordinator):
- `check_setup` and twelve tests pass: `test_read_prior_file`, `test_apply_priors`,
  `test_mass_prior_kinds`, `test_reweight`, `test_mass_integrated_likelihood`,
  `test_dust_prior`, `test_compile_once`, `test_utils`, `test_pipeline_status`,
  `test_refusals_and_records`, the re-weighting study's test and the test of the retired
  task lists' builder; `studies/test_close_pairs.py` passes its 24 checks.
- UNCOVER 58858 at the same seed (200 live points): under `prod_20261116.toml` the fit is
  identical to the fit before the change (log Z 456.9756, every stored array); under the
  production prior it is identical on the thread's commit and on the merged tree (log Z
  458.4519).
- In the mass-integral test the bound-peaked check judges nothing on its default galaxy
  (0 of 4,262 such points within 40 nats of the best fit; §3.11); the faint cases move
  log Z by 5e-5 and 8e-5 nats.

## 2. Current settings and numbers

The measurements in §2.2–§2.6 and §3.1–§3.4 were made with the production prior of their
time, Leja+20 at every mass (now `prod_20261116.toml`), unless a row names another prior.
Where priors are compared, that one is called "Leja+20 at every mass" and "production" is
today's (§2.1).

### 2.1 Production settings

| What | Setting |
|---|---|
| Model | efsps-photfit model (Joel Leja), E-FSPS emulator w256 (about ±2.5%), 26 free parameters, AGN free, [α/Fe] fixed at 0 |
| Sampler | blackjax nested slice sampling: 1000 live points, 100 deleted per iteration, 32 inner slice steps |
| Start | the best 1000 of 10⁶ prior draws; positions of those plus the next 10,000 are stored (`--keep-discards`); the other 989,000 are represented by 10,000 of them picked in proportion to their weight (`--resample-dropped`) |
| Stored posterior | 2,000 weighted points per fit (`--save-draws 2000`), each kept with chance ∝ weight^0.7 so that low-weight tails survive for re-weighting; all parameters, log L and a weight; 0.12 MB (Wren chose both numbers, 2026-12-09; §2.6). Read it only with `posterior_store.load_draws` |
| Stellar mass | integrated out of the likelihood on a tabulated mass prior, then drawn back for every posterior sample |
| Prior file | `minerva_nss/prior_files/production.toml` (sha256 `85fa9631…`) |
| Redshift and mass priors | z uniform on [0.001, 15] (the emulator covers 0.01–15); the Leja+20 mass function, held at its z = 0.2 and z = 3 forms, above 10⁹ M☉ and flat in log M below it (formed mass; Wren, 2026-12-14, for now; §3.5); log M 6–12.5. With the A_V cap, the prior on log M a fit uses is not flat below 10⁹ (§3.5) |
| Dust and AGN priors | dust2 flat below a low-mass A_V cap (0.5 mag at log M ≤ 7, 1 mag at 8, none from 9); dust emission as production; AGN fraction flat in log up to 0.1, then a 0.25-dex half-Gaussian tail |
| SFH and nebular | 10 SFH bins, ratios clipped to ±4; nebular parameters free |
| Guards | at most 5000 iterations and 5400 s of sampling; each fit ends with a status (ok, timed_out, capped, nonfinite, bad_input) |
| Network precision | float64 today. Production runs the hidden layers in float32, switched at Gate A with the new emulator (Wren, 2026-12-14; plan S4): 8–9% faster in the one measurement (§2.2); Gate B measures the gain per CPU type and the agreement with float64 by redshift |
| Sampler strategy | asynchronous slice chains (`--strategy async`, the default since 2026-12-08, queue workers too): blackjax's slice algorithm and random numbers, each chain moving on when it is ready; the same fits, 1.5–2× faster (§2.2). blackjax's own chains in lockstep stay selectable (`--strategy blackjax`) |
| Job layout | task lines `CATALOG ID PRIOR SEED`; 21 cores per job (20 fits + load balancer); queue workers of at most 10 fits; spectra in the same pool, at most 4 at once |
| Job limits | 40 GB; 8 h; no fit starts within 1800 s of the time-limit signal; finished fits packed every 600 s |
| Where results go | node-local disk during the job; one shard per element, `RESULTS_ROOT/<RUN>/shards/<first>-<last>.tar` + `.idx.json` |
| CPU types | `epyc9354\|gold5418y\|5418y\|milan\|icelake\|rome\|cascadelake`; Gold 6130 and E5-2680 v4 (1.7–1.85× slower) stay out |
| Seed | production runs seed 0 |

### 2.2 Cost per fit and memory (one core per fit)

| Quantity | Value | Measured on |
|---|---|---|
| Whole fit process, median | 8.0 min (sampling 6.6 min) | job 30166511, 2,000 production-length fits, mixed CPU types; one process per fit (before S2+S3 and S5) |
| Fixed part of a fit | 174 s of a 477 s median fit (36%): compile 40 s, prior start 89 s, the rest 48 s | same job |
| With queue workers (S2+S3) | 0.83 of the old process time (369 → 308 s mean); same results | jobs 30186452/3, one EPYC 9354 node, 114 paired fits, about 4 fits per worker |
| Same, at production's 10 fits per worker | about 0.79 (about 290 s); fixed share about 17% | estimate |
| Asynchronous chains (S5), one process per fit | 1.81× faster whole fit; 1.65× less total core time; 2.63× fewer likelihood evaluations | job 30172392 (20 pairs, one EPYC 9354 core); job 30174500 (840 fits, 8 CPU types); both before compile-once |
| Asynchronous chains in queue workers (the production layout) | whole fit 1.99× faster on EPYC 9354 (median 300 → 156 s; sampling 2.57×); 1.53× on Xeon Gold 6230 (659 → 415 s; sampling 1.95×); EPYC 7452 had no same-CPU pair | jobs 30190295/30190304 (114 benchmark galaxies, 114 same-seed pairs on EPYC 9354); jobs 30190308/30190309 (21 × 20; 210 same-CPU pairs on Gold 6230) |
| Per CPU type, time per iteration against EPYC 9354 | EPYC 7542 1.36, Gold 5418Y 1.36, Gold 6258R 1.50, Gold 6230 1.98 | weekend run, 1616 fits on full nodes |
| Median fit at benchmark scale | 8.5 min without MIRI, 9.3 with; EPYC 9354 5.4–5.9, Gold 6230 9.3–10.3, Gold 6130 10.0–11.4 | Z1 runs, 9,642 + 6,871 fits |
| Whole runs in the production layout, mixed CPU types | 4.9 core-min per fit (stage 2), 3.9 (stage 3, fainter galaxies), 4.7 with MIRI (×1.02 of the same fit without) | jobs 30199982, 30199983, 30200034: 36,739 fits, 185 elements, 2.9k core-hours (sacct, read by the M5 thread; not rechecked) |
| Postprocessing | 2.7 s median, 6.1 s max | job 30166511 |
| Spectra | 15.6 s per galaxy median | load test, job 30165525 |
| float32 network | ×0.914 per iteration, total wall ×0.92; same log Z, z50 and log M within seed noise | jobs 29643430/2, Gold 6230, 20 fits of one galaxy |
| Memory per fit (queue workers) | 1.48 GB median, 1.77 max (1.68 max with one catalogue per job) | jobs 30186454/5, 840 fits |
| Memory per spectra process | up to 3.09 GB | same jobs |
| Job peak, 20 fits plus spectra | 30.1 and 31.9 GB of the 40 GB; in stage 2, 34.5 GB median and 37.4 GB at most over its elements (§3.11) | job 30186455, EPYC 9354; job 30199982 (sacct, the M5 thread) |
| Interruptions on the preemptable queue | one per about 18–21 element-hours; about 0.9% of an element's core time | every task-list `.out` (88 interruptions) |

Production estimates are planning numbers in PRODUCTION_PLAN §1, rescaled on 2026-12-08 from
the two queue-worker rows above (Wren, 2026-12-08: only once results with the new code were
back from Blanca).

### 2.3 Convergence across seeds

Test set: 21 galaxies × 20 seeds, chosen to be hard: 9 UDS galaxies (1174326, 1113001,
1169924, 1212906, 1192179, 1198917, 1241601, 1197855, 1152437; z 0.44–6.1) and 12 COSMOS
galaxies with a strong second redshift solution (ids in private `bimodal_cosmos_test12.csv`).
The acceptance criteria are the plan's decision "Convergence acceptance".

| Measure | Value | Measured on |
|---|---|---|
| R̂, median parameter, median galaxy | 1.004 | current code and prior: job 30186455 (420 fits, EPYC 9354), identical to the code before S2+S3 (job 30186454) |
| Hardest galaxy, COSMOS 2137258 | worst R̂ 1.048; solution-weight scatter 0.16 | same |
| Worst parameter's R̂ ≤ 1.027 | 19 of 21 galaxies | weekend run, 420 fits, production prior before the low-mass A_V node |
| log Z scatter between seeds / quoted error, median | 1.82 | same |
| R̂, median parameter, median galaxy [worst] | 1.004 [1.013] | 32-step scan, previous prior, 420 fits |
| R̂, worst parameter, median galaxy [worst] | 1.008 [1.029] | same |
| Solution-weight scatter, two-solution galaxies, median [worst] | 0.037 [0.12]; 91% at or below the 0.10 criterion | same |
| Galaxies with any R̂ ≥ 1.01 / ≥ 1.02 | 6 / 3 | same |

Why 32 inner steps: in the scan over 16, 25, 32, 52 and 78 steps, cost per fit goes as
(k + 8.6) and seed scatter as 1/√k down to about 32; below that the hardest galaxies break
(k = 16: R̂ up to 1.075). k = 25 is 17% cheaper with a worse tail. Per-seed posteriors and SFHs
agree by eye at 32. One two-solution galaxy shows seed noise larger than this (§3.2).

### 2.4 Photo-z on the Z1 benchmark

Z1: every DJA v4.5 grade-3 spec-z on a `use_phot = 1` MINERVA source in UDS, COSMOS and EGS
(9,642 galaxies; 335 at z ≥ 7, 42 at z ≥ 9, 8 at z > 11), split by id hash into a tuning half
and a confirmation half. Fitted at the production setting of the time (mass prior: Leja+20 at every mass) without MIRI (9,642) and with MIRI
(6,871 with a usable MIRI band; "combined" takes the MIRI fit where it exists). eazy's run
used no magnitude prior and fitted MIRI, so it compares with NSS combined. **All numbers come
from Z1's stored draws, made before the stored-draw fixes (§3.1); the last row has the 1,223
affected fits refitted (§4).**

| Sample (outliers \|dz\|/(1+z) > 0.15; σ_NMAD) | NSS without MIRI | NSS combined | eazy |
|---|---|---|---|
| Validation sample, 8,384 (≥ 2 ACS and ≥ 6 medium bands) | 10.31%; 0.0166 | 9.73% | 6.74%; 0.0137 |
| Clean sample, 9,436 | 11.05% | 10.39% | 6.99% |
| Single-solution galaxies (77% of the 9,436) | 2.7% | | 3.1% |
| Multi-solution galaxies | 39% | | 20% |
| Validation sample, the 1,223 affected fits refitted (job 30192167) | 10.27%; σ_NMAD unchanged | | |

- **By redshift:** at z ≥ 9 NSS reads high, median dz/(1+z) +0.023 (eazy −0.013; §3.6).
  eazy on the clean sample: z 7–9 14.5%, z 9–11 3 of 34, z > 11 1 of 8. NSS's own rates per
  bin are in private `benchmark/v45/` (`assess_z1.py`), not in this file.
- **Where the gap is:** entirely in multi-solution posteriors. NSS errs low five times as
  often as high. The largest class is Lyα ↔ Balmer break confusion (367 of the 864 outliers on
  the 8,384); 784 of the 864 have the true z in the posterior, so it is priors and model, not
  discovery.
- Production dynesty on UDS + COSMOS: 12.1%, against NSS 12.7% (without MIRI), 11.9% (combined).

**Mass and redshift priors, refitted (stage 2, 2026-12-09).** 4,362 Z1 galaxies, each fitted
under five priors on the fixed code, without MIRI, same seed (job 30199982, 24,295 fits, all
ok). Outliers and σ_NMAD come from the 4,163 of the tuning half; the z ≥ 9 and faint counts
from all 4,362. Checked by the coordinator from the fit files.

| Prior | Outliers | σ_NMAD | Real z ≥ 9 missed, of 38 | Wrong photo-z ≥ 9 picks (confidently wrong) | Faint true z < 1 missed, of 75 |
|---|---|---|---|---|---|
| Leja+20 at every mass (the UNCOVER prior: z uniform, Leja+20 normalised at each z; production until 2026-12-15) | 10.26% | 0.0165 | 4 | 15 of 51 (3) | 3 |
| **production:** Leja+20, flat below 10⁹ | 8.72% | 0.0166 | 3 | 18 of 57 (6) | 5 |
| Leja+20, flat below the knee | 8.67% | 0.0165 | 3 | 21 of 61 (7) | 7 |
| uniform log M (`tophat.toml`) | 8.72% | 0.0165 | 2 | 20 of 61 (7) | 7 |
| Leja+20 × galaxy counts in z | 10.67% | 0.0167 | 5 | 8 of 44 (2) | 1 |
| Leja+20 at every mass + the n(z) table of Wang+23 (the full Prospector-β prior; the counts fits re-weighted) | 11.63% | 0.0171 | 5 | 6 of 40 (2) | 3 |
| eazy (no prior; MIRI where it has it; 4,151 have a fit) | 6.34% | 0.0135 | 4 | 5 of 37 | 7 of 74 |

- **Seed noise:** Leja+20 at every mass at seed 0 against seed 1 flips 10 of 1,000 random z < 7 galaxies
  and 4 of 134 at z ≥ 7, so 2σ on a change in the number of outliers is 13 galaxies (0.32
  points). The flat priors' 64–66 fewer outliers and the n(z) table's 57 more are far outside
  it; the counts prior's 17 more is just outside.
- **Where the gain is:** at true z 1.5–7 and fainter than F444W = 26. Below z 1.5 and brighter
  than 26 the change is inside seed noise. z 9–11 and z > 11 hold 16 and 5 tuning-half
  galaxies, too few to read.
- **Confidently wrong** means the true redshift holds under 10% of the posterior. Almost all
  missed z ≥ 9 galaxies and all missed faint z < 1 galaxies are double-peaked, with the truth
  as the second peak.
- **Typical z ≥ 9 failures, the same under every prior:** missed z ≥ 9 galaxies are fitted as
  low-mass, mostly low-dust galaxies at z 1.5–3.5; wrong z ≥ 9 picks are real z 6.7–8.5
  galaxies placed at z 9–12 (14 of the 15 under Leja+20 at every mass). The flat priors add 1 to 3 interlopers
  from z 2–3.5.
- **MIRI** (uniform log M refitted with MIRI, job 30200034; 3,101 pairs): 8.2% with, 8.3%
  without (50 fixed, 47 broken); re-weighted to Leja+20 at every mass 9.3% and 9.5%. No net gain, and
  the ranking of the priors is the same.
- **Re-weighting had predicted the refits:** outliers refitted against predicted 10.26/10.43,
  8.72/8.79, 8.67/8.74, 8.72/8.77 and 10.67/10.81; the per-galaxy outlier status agrees for
  99.0–99.7% (the M5 thread; not rechecked).
- On the same 4,163, catalogue production Prospector (dynesty + Parrot; 2,783 have a fit):
  10.74%, σ_NMAD 0.0197.

**The same priors on the catalogue (stage 3).** 1,611 random `use_phot = 1` galaxies without a
spec-z, weighted to the 710,166-galaxy catalogue (job 30199983, 8,375 fits). There is no truth
here: it measures how much the prior decides.

| Prior | Photo-z moved by > 0.15 (1 + z) against Leja+20 at every mass | Share at photo-z > 7 | Disagrees with eazy by > 0.15 (1 + z) |
|---|---|---|---|
| Leja+20 at every mass | 0.4% (another seed) | 1.7% | 48.0% |
| **production:** Leja+20, flat below 10⁹ | 31% | 3.5% | 43.8% |
| Leja+20, flat below the knee | 32–33% | 5.2% | 43.7% |
| uniform log M | 33% | 5.1% | 44.0% |
| Leja+20 × galaxy counts in z | 15–16% | 0.8% | 49.7% |

- The moves under the flat priors are essentially all upward, and 95% are fainter than
  F444W = 27. "Moved" is ±1.4 points; the range is the M5 thread's version (median of the
  stored draws) against the coordinator's (stored medians).
- **Against eazy** (1,561 of the 1,611 have an eazy redshift; ±1.5 points, the difference
  between flat below 10⁹ and Leja+20 at every mass −4.2 ± 1.3): the flat priors agree more at eazy z > 1
  and less at z < 1 (39% disagreeing rises to 51%). eazy puts 4.9% of the catalogue at z > 7;
  of flat below 10⁹'s 3.6% eazy also has 2.3 at z > 7, of the other two flat priors' 5.1–5.2%
  only 2.5.
- **Stellar mass at unchanged redshift:** flat below 10⁹ raises log M by 0.13 dex below 10⁸
  and 0.06 dex at 10⁸–10⁹ and leaves it alone above; uniform log M adds about 0.05 dex above
  10⁹ as well.

**Not refitted** (re-weighting of Z1's stored draws on the 8,384):
- Leja+20 flat below its completeness limit: 8.86%, like the other flat priors. Prospector-β
  with Tacchella+18 above z 3 finds only 18 of 38 real z ≥ 9 galaxies. COSMOS2020 instead of
  Leja+20 gives the same numbers in every row; with galaxy counts in z it loses real z ≥ 9
  galaxies (24–26 of 38).
- Re-weighted to the full catalogue's F444W distribution: 23.2% (Leja+20 at every mass), 18.4% (uniform
  log M), 11.9% (eazy). The spec-z sample has only 28 galaxies at F444W > 28 and z < 1.5.
- Other levers: NSS's own per-band zero points about 1 point (most of the σ_NMAD gain); a
  2–3% error floor 0.3–0.6.
- An earlier Blanca refit of 57 chosen galaxies × 12 priors (job 30174552, 741 fits): each
  prior's own fit matches the fit under Leja+20 at every mass re-weighted to it as closely as
  two seeds of that prior match (median gap between redshift CDFs 0.04 against 0.044).

### 2.5 Scale tests passed

| Test | Jobs | Fits | Result |
|---|---|---|---|
| End to end: fit, postprocessing, catalogue | weekend run | 1,616 | all done; 48 catalogues, every row filled |
| Z1 benchmark | 29896834, 29897295; resubmitted 29921052/4 | 9,642 + 6,871 | all ok; exposed the filesystem slowdown (§4) |
| Load test, short fits, 100 elements | 30165525 | 2,000 | all ok with spectra; three problems found and fixed |
| Second run, production-length fits | 30166511 | 2,000 | all ok; no warnings; 3 real preemptions requeued and finished |
| S5 against blackjax, 21 × 20 | 30174500 | 840 | all 420 same-seed pairs agree |
| Asynchronous chains against blackjax in queue workers: 114 benchmark galaxies, and 21 × 20 | 30190295/30190304, 30190308/30190309 | 1,068 | all 534 same-seed pairs agree |
| M5 refit | 30174552 | 741 | all ok |
| S2+S3 timing and 21 × 20 convergence | 30186452–30186455 | 228 + 840 | all pairs identical within the plan's limits |
| Restart test with chaos, one-process-per-fit layout | 29641695, 29666545 | 9 in the first | PASS (before shards and queue workers) |
| Restart test with chaos, queue workers (one element, 5 cores, CASA's own node) | 30189730 | 20 | PASS, 72 checks; 1 h 36 min |
| Refit of Z1 fits with the stored-draw fixes | 30192167 | 1,223 | all ok; same iterations and log Z as Z1 |
| Seed-repeat run, 127 galaxies × 10 seeds | 30192265 | 1,270 | all ok |
| Seed repeats at 2,000 live points, 27 galaxies × 10 seeds | 30194011 | 270 | all ok; 1 h 29 min |
| Prior refits: stage 2, stage 3 and the MIRI set | 30199982, 30199983, 30200034 | 24,295 + 8,375 + 4,069 | all ok, none timed out; 185 elements, 2.9k core-hours |

Not yet shown on Blanca: hours-long runs with about 95 elements at once; shards of hundreds of
MB; the start-up check on a shard that already holds fits; a restart with fits already packed;
`FIT_BUDGET_S` in action (no element came near its limit).

### 2.6 Re-weighting a finished fit to another prior

`python -m minerva_nss.products.reweight RESULTS --prior minerva_nss/prior_files/NEW.toml` applies a new redshift or mass prior to finished
fits from their stored posterior and writes the re-weighted percentiles and solution shares,
the effective sample size (ESS) and a list of fits to refit. Tested on the stage-2 and stage-3
fits, where every galaxy also has its own fit under the new prior (§2.4): 87,180 re-weightings
on the spec-z set and 32,220 on the catalogue set, every ordered pair of the five priors.

- **Rule (the P1 thread):** re-weight when f = ESS after / ESS before is at least 0.5; refit
  below. A second diagnostic, the Pareto tail index, is reported but adds nothing once f is
  known.
- **Refits the rule asks for** (checked by the coordinator from the cached draws, by another
  route):

| Prior change | Spec-z set | Catalogue set (weighted) |
|---|---|---|
| all 20 changes | 0.6% | 5.7% |
| Leja+20 at every mass → flat below 10⁹ (production) | 0.1% | 1.5% |
| Leja+20 at every mass → uniform log M | 1.0% | 9.1% |
| flat below 10⁹ → Leja+20 at every mass | 0.3% | 2.4% |
| flat below 10⁹ → uniform log M | 0.7% | 3.1% |
| flat below 10⁹ → Leja+20 × galaxy counts | 1.2% | 7.8% |

- **High redshift is the weak spot:** on the catalogue set, above photo-z 4, 20–31% of all
  changes need a refit (flat below 10⁹ → Leja+20 at every mass: 8–13% at photo-z 4–7, 3% at 7–9 and
  26% at 9–11, where the set has 11 galaxies; to the counts prior 34–98%). On the spec-z
  set, at most 13% at z 9–11 (4 of 30, for one change into the counts prior).
- **How well a trusted re-weighting does** (against the new prior's own fit, with a second
  seed of the same galaxies as the yardstick): at f ≥ 0.5 the 90th percentile of the shift
  in median log M is 0.039 dex against 0.041 between seeds on the spec-z set (9,760 cases),
  and 0.038 against 0.039 on the catalogue set (1,241). Below 0.5 it is 0.070 against 0.054
  (140 cases) and 0.113 against 0.044 (39).
- **Where the 0.5 comes from** (all re-weightings of galaxies with more than one redshift
  solution, in bins of f; a second seed moves a solution's share by more than 15 points in
  3% of such galaxies on the spec-z set and 1% on the catalogue set, and median log M by
  0.055 and 0.044 dex at the 90th percentile):

| f | Spec-z set: share moved > 15 points | log M shift (90th pct) | Catalogue set: share moved > 15 points | log M shift (90th pct) |
|---|---|---|---|---|
| below 0.2 | 24% (17 cases) | 0.39 dex | 2% (202) | 0.18 dex |
| 0.2–0.35 | 14% (51) | 0.30 | 1% (450) | 0.07 |
| 0.35–0.5 | 10% (320) | 0.26 | 1% (981) | 0.05 |
| 0.5–0.65 | 3% (1,179) | 0.10 | 1% (2,132) | 0.05 |
| 0.65–0.8 | 3% (2,795) | 0.07 | 1% (4,421) | 0.04 |
| above 0.8 | 3–4% (13,217) | 0.06 | 1% (10,378) | 0.04 |

  On the spec-z set the errors step up below 0.5; on the catalogue set they look near the
  seed level down to 0.2. The table is a rough guide only: its rows are compared with seed
  pairs of other galaxies, and the rows below 0.5 are the galaxies most sensitive to the
  prior. Like for like (galaxies with both a refit and a second seed, as above), below 0.5
  a re-weighted fit differs from a refit by 0.07 dex in log M at the 90th percentile against
  0.05 from a second seed on the spec-z set (140 rows), and by 0.11 against 0.04 on the
  catalogue set (39 rows). So below 0.5 re-weighting is worse than a refit on both sets, a
  lower threshold for the faint catalogue is not established, and 0.5 stays (confirmed by
  Wren, 2026-12-09).
  The threshold is `--min-ess-frac` of `reweight.py`.
- **Limits:** re-weighting cannot add a redshift solution the fit never found, and f does not
  flag that. The study used the 4,000 equal-weight draws those fits stored; on 58 Mac cases
  with both, f is the same for the new store (median ratio 1.01; the P1 thread, not
  rechecked). The tool refuses, and lists for a refit: wider bounds, a freed parameter,
  redshift fixed ↔ free, a changed SFH or metallicity prior, another emulator. A new band
  set changes the likelihood and is always a refit.
- Private: `results/p1_reweight_store/P1_report_2026-12-09.md`; the coordinator's check in
  `results/p1_reweight_store/coordinator_check/`.

## 3. Open issues

### 3.1 Fits made before the stored-draw fixes
- **What:** every fit made before `0477777` stores draws that weight the prior-start draws 1.3×
  too high, and some also leave out part of the posterior (§4, two entries). Their log Z is
  right; their stored draws, percentiles, z50 and p(z) are not, and re-weighting them
  inherits it.
- **Evidence:** of the 9,642 Z1 fits without MIRI, 1,223 hold more than 1% of the posterior in
  the prior start; these are refitted (job 30192167). Not refitted: the other 8,419, whose
  stored share shifts by less than a point; the 6,871 Z1 fits with MIRI; the 741 M5 refits;
  the load tests.
- **Owner:** the coordinator. **Next:** stage 2 and 3 ran on the fixed code (their production
  fits reproduce Z1's log Z for all 4,362). Refit the Z1 MIRI
  fits that hold more than 1% in the prior start before the MIRI numbers of §2.4 are used
  again; check `prior_start.log10_weight_fraction_dropped_discards` in an old fit's JSON
  before trusting its draws.

### 3.2 Seed noise on two-solution galaxies
- **What:** on a galaxy with two redshift solutions, the split of weight between them changes
  from seed to seed by more than any quoted error suggests. No error is quoted on the split;
  the quoted log Z error is that of a perfect sampler and leaves out the slice chains'
  imperfect mixing. The noise grows with total S/N: in bright galaxies with two solutions the
  split moves about twice as much.
- **Evidence:**
  - Seed-repeat run on Blanca: 127 spec-z galaxies × 10 seeds, job 30192265, all 1,270 fits
    fine, on the code with both stored-draw fixes (§4), before their commit. The sample was
    picked for two-solution galaxies, so its own outlier fraction (33–38% per seed) is not a
    catalogue number.
  - **Size:** a solution of share p moves by a·√(p(1−p)), with a = 0.12 at total S/N < 50 and
    0.28 at S/N ≥ 50. 92% of galaxies meet the 0.10 criterion of §2.3, but at S/N ≥ 50 only 19
    of 27 two-solution galaxies do. There, in 6% of fits the split moves by more than 0.2, and
    in 1% (two fits of COSMOS 2187194, a missed solution: §3.4) a seed lands in the other
    solution; below S/N 50, 0.6% and 0.1%. Total S/N predicts the noise (rank correlation
    +0.58); redshift does not.
  - **Flips** of the preferred solution: 10 of 28 galaxies with a minor share of 35–50%, 2 of 39
    at 5–20%.
  - **Photo-z statistics** move by about a third of their sampling error or less in every z
    bin. In the run's main sample (93 galaxies) the outlier fraction changes by 1.4% between
    seeds against a sampling error of 5.0%; at z 7–9, 6–8 outliers of 20; at z 9–11 and above
    z 11 no seed changes any. Carried over to Z1 with the fitted model (the thread's
    prediction): 0.11 points RMS against a sampling error of 0.33; at z 7–9 0.9 against 2.1;
    at z 9–11 0.4 against 3.8.
  - **log Z** scatters 1.5× its quoted error in the median: 1.35× at S/N < 50, 2.1× at
    S/N ≥ 50 (2.6× at S/N 50–100); one-solution galaxies alike (§3.8).
  - **COSMOS 2264892** is seed noise of the bright-galaxy size (0.58 ± 0.14 over 10 seeds).
    139 of 151 M5 refit gaps lie within production's own 10-seed range. COSMOS 2187194 and
    EGS 3428557 are not seed noise (§3.4).
  - **Second round** (job 30194011: the 27 bright two-solution galaxies × 10 seeds at 2,000
    live points): 2.1× the time per fit, 0.79× the spread (95% range 0.70–0.86; 1/√2 is
    0.71), 23 of 27 meet 0.10 against 18. Three pooled seeds at 1,000 cost 3× and give 0.58×,
    24 of 27: as good per core-hour, and seeds that disagree show the failures. log Z scatter
    stays 2× the quoted error. z 7–9 has three galaxies (0.82, 0.30, 0.72); z 9–11 only
    2187194; none above 11.
  - Earlier evidence from the second load test (870 galaxies × 2 seeds) agrees: 0.145 on
    average, 9% beyond 0.10.
  - Recomputed by the coordinator from the fit files (private `seed_noise/coordinator_check/`,
    `coordinator_check_round2/`), except the prediction for Z1 and the M5 refit gaps.
- **Decided by Wren (2026-12-09):** the products quote the noise; the fits stay as they are.
  - A weight error per redshift solution, a·√(p(1−p)) with the two values of a above,
    described as an RMS with a heavy tail.
  - A "preferred solution uncertain" flag: minor solutions ≥ 35%, or S/N ≥ 50 with a second
    solution ≥ 5%.
  - The quoted log Z error × 1.5, × 2.5 at S/N ≥ 50.
  - No refit of bright two-solution galaxies now. If the bright fits give trouble: three
    pooled seeds, not 2,000 live points; first size their share of the catalogue.
- **Owner:** none; the R9 thread is finished (code `89b825f` and `0fe2101`, files in HANDOFF
  §4; private `seed_noise/REPORT.md`). **Next:** the three products are built with the
  collected products (plan P4); Gate B's solution-weight criterion is stated as a share of
  galaxies (R4, R5).

### 3.3 The run code: not yet compared on Blanca, and what is left over
- **What:** the run code is the package `minerva_nss/` at the repository root (§4, 'NSS replaces
  the fit method…'; HANDOFF §4). Left over:
  - The clean-up of the run files and the package move are checked on the Mac only. The
    Blanca comparison is prepared: the first 20 galaxies of the convergence task list
    (the production prior of those bundles, Leja+20 at every mass; seed 0, with spectra), fitted from a bundle of the code before the
    clean-up (`d96a57d`) and from a bundle of the package (`02dafd5`), both at once on
    CASA's own node, about 30 min, then compared number by number on the Mac. CURC is down
    until 2026-12-16.
  - `pipeline_status.py` (1,250 lines) reports where fits stand, packs results and repairs
    at start-up, in one file; the approved layout leaves it whole.
  - Five tests of the run code use study code (`tests/test_async_update.py`,
    `test_lockstep_wiring.py`, `test_posterior_store.py`, `test_mass_prior_kinds.py`,
    `test_dust_prior.py`), so the Blanca bundle ships `studies/` as well.
  - Four scripts hold fixed paths on Wren's Mac (`legacy/make_csv.py`,
    `make_inputs/dja_specz_catalog.py`, `blanca/runs/benchmark/make_benchmark_sample.py`,
    `blanca/runs/benchmark/make_specz_sample.py`), as does `blanca/README.md`;
    `legacy/blanca/prior_refits/m5_refit57_tasks.txt` has no script that builds it.
  - Analysis scripts in the private folder were written before the package and name the old
    places, file names and import lines (HANDOFF §4 lists old and new). Each needs its
    import lines changed when it is next used.
  - Left as they are by the clean-up: `generate_spectra.py` opens a fit's file three times
    (to check, read and write; one pass would change the order of writes a requeue relies
    on); `pipeline_status.classify` and `_h5_checks` and `postprocess.main` are
    long because they list cases; the code that reads fits made before prior files and the
    exact mass-prior path stay (Wren, 2026-12-10: keep both for now). The run code is not
    shorter: 11,070 lines in 23 files against 10,800 in 24 before the clean-up, because the
    shared reader, the refusals and the comments added about what the copies and the
    history took out.
  - Open: whether the NSS code is still to be ported into a fork of efsps-photfit (§3.11),
    now that it is a package of its own.
- **Owner:** the coordinator; the O11 thread holds the Blanca commands. **Next:** Wren runs
  the Blanca comparison when CURC is back (2026-12-17). New files follow the rules of
  PRODUCTION_PLAN §4.7.

### 3.4 A narrow solution is found by only some seeds
- **What:** in a few galaxies a narrow redshift solution is found by some seeds and not by
  others. New live points are copies of survivors in the same solution, so a solution held by
  a handful of live points can lose them all and is then gone. That happens at the hand-over
  from the prior start, or in the middle of the run. Nothing in a single fit shows it; only
  another seed does, by a best log L higher by more than about 2 nats.
- **Evidence** (R11 thread: Mac reruns that reproduce the Blanca fits, with the live points
  followed at every iteration; headline numbers rechecked by the coordinator; private
  `results/r11_missed_solutions/REPORT.md`):
  - COSMOS 2187194 (z_spec 9.29): its z 3.4 solution gets 0–3 of the 1,000 live points at the
    start. Found in 2 of 10 seeds; in 5 of 10 at 2,000 live points (2.1× the time); in 8 of 10
    with a start of 10⁷ prior draws (about 3.3× the time, peak memory 0.8 → 3.5 GB per fit).
  - EGS 3428557 (z_spec 8.80): 73–100 live points start near its z 9.58 peak and all die
    mid-run in 4 of 10 seeds. Found in 9 of 10 at 2,000 live points; 64 slice steps do not
    help (6 of 10).
  - 4 of the 127 seed-repeat galaxies show it, in about 2% of their fits: these two, EGS
    3285197 (a z 2.49 solution in 2 of 10 seeds) and COSMOS 2182782 (which may be plain seed
    noise). Over 10 seeds the best log L differs by a median of 0.47 nats; only 3428557
    (17.7), 2187194 (10.0) and 3285197 (4.3) exceed 3. The sample was picked for two
    solutions, so this is not a catalogue rate; that needs a second seed on a random sample.
  - Finding the solution does not help the photo-z. It makes 2187194 and 2182782 outliers (a
    dusty log M 8.9 galaxy at z 3.4; a z 0.77 dwarf with an AGN), each with higher evidence
    than the right redshift. That is a prior question (§3.5).
- **Decided by Wren (2026-12-09):** no fix for now: no sampler change and no larger start.
- **Owner:** none; R11 is finished (`bbba4d7`). **Next:** the M5 thread reports these
  galaxies under each stage-2 prior (2182782 is in none of its lists); the product
  documentation says that a single fit can miss a narrow solution (plan P6). Only if missed
  solutions turn up often, two untested options:
  - after each fit, a short optimisation from the best prior-start draws of each redshift
    group the fit dropped, and a refit when one beats the fit's best log L by about 2 nats (a
    few per cent of a fit; how often it flags a normal galaxy is not known);
  - if bright two-solution galaxies are refitted with three pooled seeds (§3.2), a flag on
    pools whose seeds differ by more than 2 nats in best log L.

### 3.5 Photo-z gap to eazy, and the mass prior
- **What:** NSS trails eazy (§2.4). The mass prior is a lever: the production prior, flat at
  low mass, removes 1.5 of the 4 points between Leja+20 at every mass and eazy. The cost is
  a few more confidently wrong z ≥ 9 picks, a few more faint z < 1 galaxies missed, and a
  catalogue with two to three times as many galaxies at z > 7, which nothing can check.
- **The production mass prior (Wren, 2026-12-14, for now): Leja+20 made flat in log M
  below 10⁹**, in formed mass. It is the content of `production.toml` (§4). It has the
  whole outlier gain, changes the catalogue least of the three flat priors (3.5% at z > 7
  against 5.1–5.2%, more of it confirmed by eazy) and leaves masses above 10⁹ alone. The
  two priors weighted by galaxy numbers are out: more outliers than Leja+20 at every mass
  and one more real z ≥ 9 galaxy missed. The emulator is being retrained with the damping
  wing, which may fix part of the high-redshift problems (Wren, 2026-12-14); the prior is
  measured again on it, and the other candidates' files stay until then. The write-up for
  Joel is a private doc of Wren's; its figures and scripts are in private
  `benchmark/v45/m5/coordinator_check/`.
- **What it does to single galaxies** (56 real galaxies fitted under both priors at the same
  seed, 200 live points, Mac; the prior thread's numbers, not rechecked): each fit under the
  production prior equals the fit under Leja+20 at every mass re-weighted to it. At total
  S/N < 5 (31 galaxies) the median redshift rises by 1–2 in every redshift bin, because
  there the redshift is set mostly by the prior. Bright spec-z galaxies stay where their
  data put them: at z 7–9 three of four within 0.03, at z 9–11 one unchanged and one moving
  from 8.70 to 9.52 (spec-z 9.96), at z > 11 both within 0.09.
- **Prior names in the finished runs:** the stage-2 and stage-3 fits keep the names of their
  time. There `production` is Leja+20 at every mass (`prod_20261116.toml`) and
  `leja20_flat_below_1e9` is today's production. Every fit stores its prior's content and
  sha256, and `legacy/blanca/prior_refits/README.md` has the map. A new run takes a new run
  name (HANDOFF §9).
- **The A_V cap changes the mass prior a fit uses.** The cap removes dusty low-mass
  combinations and does not give their weight back to that mass. With it the prior on log M
  peaks at 10⁹ and is about 5× lower toward 10⁶ (`show_prior.py` plots the file's prior in
  grey and the one a fit uses in red). This was so under Leja+20 at every mass too, hidden
  by its rise toward low mass, and it may be part of why the cap works against the dwarf
  trap. The share of the `dust2` prior that survives the cap is 0.178 at log M ≤ 7, 0.293
  at 8 and 1 from 9 (`studies/av_cap_normalisation.py prior`).
- **The cap stays as it is, not normalised at each mass (Wren, 2026-12-15; plan M6).**
  Normalising it would give a fit the file's mass prior exactly, by raising the prior of
  low-mass, low-dust solutions up to 5.6×. Measured by re-weighting the stage-2, stage-3
  and dust-set fits (every galaxy kept more than half of its effective sample size, so no
  refit was needed; the thread's numbers, the survival shares checked by the coordinator):
  - Spec-z set: 9.8% outliers against 8.8% as fitted; σ_NMAD 0.0166 against 0.0165. 53
    galaxies break and 10 are fixed; the broken ones are faint (most F444W > 26) at true
    z 1.5–7 and move to a low-mass, low-dust solution near z ≈ 2.
  - z 7–9 (113): 16.8% both. z 9–11 (16): 2 outliers against 1. z > 11 (5): 1 both. Real
    z ≥ 9 galaxies found, of 38: 34 against 35 at seed 0, 35 both at seed 1; their share
    of posterior at the true z drops by about 0.02.
  - Better with the normalised cap: wrong z ≥ 9 picks (14 against 18) and faint true z < 1
    galaxies missed (2 against 6 of 75).
  - The dwarf trap does not reopen: no trap galaxy of the 48-galaxy set moves by more
    than 0.03, because the trap's solutions are dusty and the cap still removes them.
  - Catalogue sample (no truth): 13% of photo-zs move, all downward; the share at z > 7
    halves (3.7% → 1.9%).
  So the mass prior a fit uses is the file's times the survival share, and part of what
  the flat-below-10⁹ prior gained depends on it: the normalised cap gives back about two
  thirds of that gain. Private: `results/m6_av_cap/`.
- **Limits:** the catalogue result has no truth; the spec-z set is unlike the catalogue
  (total S/N < 20: 6% against 58%; log M < 8: 17% against 64%); the z ≥ 9 counts are small;
  one seed per prior; SFR and SFH posteriors have not been looked at; everything was measured
  on the current emulator.
- **Still open after the prior:** [OIII] ↔ [OII] line confusion, which the likelihood prefers
  (most wrong z ≥ 9 picks; an unchecked reading of them); z 5.5–7 and F444W > 28; the zero
  points and the error floor, not confirmed by refit.
- **The close-pair test at the faint end, without spec-zs** (Quadri & Williams 2010; plan
  Z5): `studies/close_pairs.py`, with 24 synthetic checks. Wren: an overall validation, not
  a condition for the prior, with no Blanca run of its own. Run on the catalogue's production
  Prospector chains of COSMOS and EGS, re-weighted from their own prior to flat below 10⁹
  (the Z5 thread's numbers, not rechecked; its note is in private `results/z5_close_pairs/`):
  - The photo-z error (the core of a core + wide Gaussian fit) is the same under both priors
    where the pairs can measure it, at F444W 24–27 around F444W < 24 partners:
    0.029 ± 0.006 against 0.033 ± 0.005. On the spec-z galaxies it is the same at every
    magnitude. Fainter than 27 the pairs cannot separate a core.
  - Faint companions of z > 5 galaxies land at z > 5 more often than the same moves given
    to random galaxies would (2.6σ). Around z ≲ 4 partners flat below 10⁹ loses about 8%
    of the companions, far fewer than random moves would.
  - The pairs cannot give absolute outlier fractions at the faint end. The test is a
    relative check of candidate priors on re-weighted finished fits (about 12 min per field
    per prior).
- **Further tests of the choice** (the M5 thread's note for Joel, private
  `benchmark/v45/m5/K_writeup.html`; not checked by the coordinator): against published
  luminosity functions at z > 6, a mass function measured with JWST, the photometry below
  the Lyman break at z 4–7 and a dust limit for dwarfs. Wren made her choice with that note
  in hand.
- **Owner:** Wren (the choice). **Next:** the prior is measured again on the retrained
  emulator at Gate B. Plan Z3, Z4, M4.

### 3.6 NSS reads high at z ≥ 9
- **What:** the emulator's training spectra use Madau (1995) IGM only, with no Lyα damping wing.
- **Evidence:** median dz/(1+z) +0.023 at z ≥ 9 (about +0.25 in z at z ≈ 10). A per-band
  correction to Asada+24 halves it (+0.010) and tightens z 5.5–7 (σ_NMAD 0.0146 → 0.0128), by
  re-weighting.
- **Owner:** Joel. The damping wing went into E-FSPS on 2026-12-08 (`igm_damping`, merged
  from Wren's fork), so it reaches the fits with the retrained emulator; the refits with our
  own per-band correction are dropped (Wren, 2026-12-09). **Next:** the z ≥ 9 bias measured
  again on the new network at Gate B. Plan Z4, J1.

### 3.7 Emulator error on realistic star-formation histories
- **What:** the network was trained on SFR ratios uniform in ±4 and rarely saw smooth,
  prior-like histories.
- **Evidence:** error 0.048 mag per band (68%) on our test vectors, against 0.012 on its own
  held-out set; the `phot_check` in each `_post.h5` measures it. Spectra and rest-frame colours
  use exact E-FSPS and are right.
- **Owner:** Joel retrains with mixture training draws (about 0.02 mag expected); he
  confirmed it to Wren on 2026-12-09, date not set. Since the current network was trained,
  E-FSPS's model itself has changed (AGN torus dimming and templates, dust self-absorption,
  age bins read from the checkpoint, Wolf-Rayet bins merged, emulators per age bin), and its
  changelog says fits before and after are not comparable where dust emission or the AGN is
  on. **To ask Joel:** the date; whether the 29 inputs and 42 bands stay. **Next:** the new
  network at Gate A; our spectra code runs on an E-FSPS of 2026-11-06 and has to follow.
  Plan D7, J1.

### 3.8 Validation coverage
- Convergence and discovery were tested on hand-picked hard galaxies with the full non-MIRI
  band set. Not yet tested: BB only, BB+MB+MIRI, and a representative random sample (plan R4,
  R5, Gate B).
- log Z seed scatter is about 1.8× the quoted error at 32 steps: inflate the quoted error or
  ignore log Z downstream (plan R6).
- No high-precision reference for a few galaxies: needed for the width criterion, and to settle
  whether old 130-step runs sat 0.15–0.6 nats low on four galaxies (plan R6).
- Owner: none until Gate B.

### 3.9 Products, driver and manifest not built
- About 0.8 MB per fit (1.08 MB before the stored posterior shrank the draws file from 0.38
  to 0.12 MB; target about 0.3 MB); no p(z) product, solution table or quality and
  multi-modality flags in the catalogue; no column documentation (plan P2–P6).
- No band-set switch (BB-only fits impossible); `EXTRA` replaces the default flags instead of
  adding to them (78 Z1 MIRI fits ran without MIRI that way); no run manifest, so editing a
  prior file does not invalidate finished fits made under it; `catalog_runs.sbatch` knows only
  UDS and COSMOS and rebuilds everything (plan O1, O2, P5).
- In COSMOS and EGS the catalogues name the UVIS bands `f275wu` and `f336wu`. The reader
  has no band under those names and drops them with F098M, although the emulator has F275W
  and F336W: every NSS fit there so far ran without UVIS (the O1 thread's finding; the
  coordinator checked the COSMOS header). F275W has data for about 43% of `use_phot = 1`
  galaxies in the two fields, at S/N > 3 for about 2%; F336W for 6% in COSMOS (the
  thread's counts). The band lists on the O1 branch map them, so fits there gain those
  bands with its merge. COSMOS's F475W is the ACS filter and is fitted with the UVIS F475W
  curve (pivot 4773 against 4747 Å), the emulator having no ACS F475W.
- Not built: the copy of finished shards to `/pl/active/suess-minerva/`, the space check
  before submit; not known whether `/pl/active` is visible inside a job (plan O3, O9).
- Done: the stored weighted posterior and the re-weighting tool (P1; §2.6). Built on their
  own branches, tested on the Mac and not merged (the threads' reports, not checked): the
  band-set switch, the run manifest, the seed rule and an `EXTRA` that adds to the defaults
  (O1 thread, `6915ece`); a per-fit file of about 240 kB (P2 thread, not committed). Owner of the rest: none yet (step 5).

### 3.10 Slow CPU types
- The Gold 6230 ran 1.98× the EPYC 9354 at full node load, against 1.36× with 8 fits per node;
  unexplained. Gold 6130 is 1.26× the Gold 6230 at the same clock. An AVX2 cap and the
  hyperthreading setup are untested. Owner: none (plan S1, step 4).

### 3.11 Smaller open findings
- Job memory is close to the 40 GB asked: elements of 20 fits peaked at 34.5 GB median and
  37.4 GB at most in stage 2 (job 30199982; file cache included; 28.7–33.5 GB in the Z1
  refit), and a fit at up to 2.2 GB. No job ran out. Wren, 2026-12-14: 40 GB stays (plan
  S6).
- blackjax is biased on a curved 26-dimension toy at 32 inner steps (log Z +0.75 ± 0.08 nats;
  fine at 130). The real-galaxy tests passed at 32, so this is a caution.
- `analyze_rhat.find_solutions` compares only neighbouring peaks and can merge two solutions
  (UDS 1201575, z 8.5 and 11.1); solution weights from it may undercount. Fixed in
  `studies/lockstep_compare.py`, not in `studies/analyze_rhat.py` (plan R2 needs it).
- `tests/test_mass_integrated_likelihood.py` judges the points where the likelihood times
  the mass prior peaks at a prior bound only within 40 nats of the galaxy's best fit (Wren,
  2026-12-15; with 26 free parameters 2 in 10⁷ of a posterior lies further down). On its two
  test galaxies no such point is that near the best fit (the nearest is 105 nats down), so
  this check judges nothing there and only prints the error: 0.059 nats on UDS 1201575
  (z 8.5) and 0.007 on the default galaxy. A galaxy with such points near its best fit is
  still to be found for it.
- The brute-force mass-integral test with the COSMOS2020 file on 1212906 ended FAIL before
  the 40-nat rule (all 52 bound-peaked prior draws lie in the deep tail); not run since.
  Not run with the other candidate prior files.
- `tests/test_prior_start.py` ends `RESULT: FAIL` on the committed code, with the same toy
  numbers as on 2026-11-09 (HANDOFF §5): it marks the standard start losing the narrow mode,
  which is what the prior start fixes, and a log Z scatter of 2.0–3.0× the quoted error on
  the two-mode toys with the prior start. Its pass rule needs a look (plan R7).
- The mass integral on real faint galaxies (56 galaxies at z 0–15, 31 of them with total
  S/N < 5, against brute force; the prior thread's numbers, Mac, not rechecked). At
  S/N ≥ 5 every posterior point is within 0.0035 nats at every redshift, z 7–9, 9–11 and
  > 11 included. At S/N < 5, 11 of the 31 galaxies have posterior points 0.01–0.19 nats
  off. Almost all come from the A_V cap's edge in mass (about 0.065 dex wide between log M
  8 and 9), which the mass grid does not resolve on a faint galaxy; the worst one comes from
  the narrow mass range the SFH prior allows near log M 9. Correcting a posterior for it
  moves log Z by at most 0.002 nats and no parameter. Wren, 2026-12-15: at S/N < 5 the
  limit is judged on the posterior (log Z within 0.01 nats, no parameter's mean by more
  than 0.05 of its width); 0.01 nats per point stays at S/N ≥ 5. Left: BB-only fits (they
  need the band-set switch) and a larger faint sample on the retrained emulator (plan R7);
  with the cap as it is, a mass grid that follows the cap's edge is not needed (the error
  at the posterior is 0.002 nats at most).
  The deep-tail aliasing is left alone: no posterior affected, fixing it costs +85% or more.
- At 200 live points a fit's quoted log Z error (±0.22) understates its seed scatter (1.2
  nats across three seeds of one bright galaxy; the prior thread). Production runs 1000
  live points (§2.3).
- With the A_V cap on, the top-hat's effective log M prior is not flat (dusty solutions at low
  mass are down-weighted, about 3× below 10⁸ M☉); M4's report must say so. The same holds for
  the production prior (§3.5).
- Catalogue HST F125W and F160W are 0.05–0.10 mag fainter than the neighbouring NIRCam bands
  predict, in every field; which telescope is right is a catalogue question for Wren. Not acted
  on in the fits.
- Not run: M2's brute-force test with the top-hat; M3's tests with `afe` free.
- For Joel: when `afe` ≠ 0, is `logzsol` total Z or [Fe/H] in E-FSPS? The metallicity prior
  assumes total Z; it matters only if [α/Fe] is freed (plan M3). Porting the NSS code into a
  fork of efsps-photfit under `wrensuess` has not started (§3.3).
- `blanca/tasklist_layout.sbatch` prints "--mem 40G" as fixed text in its memory line and in
  its message about using memory for the node's local disk, also when the job asked for
  another amount (found by the O5 thread; the printed text only).
- RSS units in the fit JSON are not yet checked. The Z1 results sit under `<RUN>/mass/`; a Z1 task list written now (prior
  `production`) must not be paired with them.

## 4. Fixed issues

**Redshift solutions lost early in the run.**
- (a) The z ≈ 6 EELG 1152437 lost its correct solution in about 45% of runs: the solution held
  about 0.4% of the prior volume (about 4 of 1000 live points) for a while and died out by chance.
- (b) Start from 10⁶ prior draws, delete the worst without replacement, and begin nested sampling
  from the best 1000; this passes the bottleneck with about 10⁵ effective live points. 20 of 20
  seeds right (11 of 20 before), no harm to the other 8 galaxies, evidence unbiased on toys.
  Running full fits in redshift windows was rejected: each window costs about a full fit.
- (c) `8d11645` (2026-11-09).

**Parameters disagreed between seeds (single-solution repeatability).**
- (a) At 130 inner steps, parameter medians moved about 0.2 posterior half-widths between seeds
  and log Z scattered 1–5× its quoted error; more steps helped slowly.
- (b) The inner chains hardly moved (new points kept 0.8–0.9 correlation with their start),
  because mass is pinned along a curved brightness ridge. Integrating stellar mass out of the
  likelihood (exactly, on a mass grid, then drawing it back per sample) gives the same posterior
  and evidence with much better mixing and 30–45% fewer iterations; 32 steps then suffice
  (§2.3). Tried and rejected: a linear log-mass coordinate (chain memory barely changed);
  physical-parameter coordinates without removing mass (no gain); a local 100-neighbour
  covariance (only about 1.7× more room). The clustering kernel was set aside: it does not
  address these failures.
- (c) `7dede63` (2026-11-11).

**Two redshift solutions got inconsistent weights.**
- (a) In 1241601 (z ≈ 2.9 with a real z ≈ 0.3 solution) runs weighted the two anywhere from 10%
  to 90%: once solutions separate, each new point grows from its own solution, so the split
  drifts at random, in clumps when new points are near-clones.
- (b) Fixed by the same change: with mass integrated out the chains mix, and 1241601's weight
  scatter fell from 0.22 to 0.02 (52 steps); at 32 steps 91% of two-solution galaxies meet the
  0.10 criterion (45% before). PolyChord-style allocation of new points by cluster volume was the
  fallback and has not been needed. Seed noise on some two-solution galaxies remains (§3.2).
- (c) `7dede63` (2026-11-11).

**Mass integral wrong for faint galaxies and for peaks at the mass bounds.**
- (a) For faint galaxies (total S/N ≲ 5) the integral missed most of its mass (posterior log M
  off by up to 0.75 dex); where the likelihood peaked outside [7, 12.5] it came out up to 6 nats
  low or −inf.
- (b) The integral is now the fine window around the likelihood peak plus the rest of the mass
  range on the coarse grid with a cheap flux-linear likelihood, each coarse cell integrated as an
  exponential; outside the bounds the window starts at the bound and spans 12 nats, with an
  analytic slope. Within 1.6e-3 nats of brute force at S/N 5 and 3, bright galaxies unchanged to
  13 digits, cost 0–7%. Tried and not adopted: a finer fine grid (161 or 401 points, 1.85× or
  4.4× the fit time); putting the prior's nodes into the grid (worse); the exact likelihood on
  the coarse grid (1.4–2.5× cost).
- (c) `9378612` (2026-11-13).

**Low-z dusty-dwarf trap.**
- (a) Production put real z > 5.5 galaxies at z ≈ 0.2 as dusty, old dwarfs (log M 6–7.7); the 10⁶
  mass floor reopened part of the trap in NSS.
- (b) A dust2 prior that stays flat below a low-mass A_V cap: 1 mag below log M 8, rising to no
  cap at 9; then a node at A_V 0.5 for log M ≤ 7. z > 5.5 galaxies with most weight at z < 1: 33
  → 11; no low-z collateral. Rejected: caps depending on SFR (they let low-mass dusty solutions
  through); A_V 0.3 at the low node (cuts into real dwarfs); a ramp to log M 10 (real dusty
  galaxies live at 10⁸–10¹⁰).
- (c) `6482a98` (2026-11-12); low-mass node `f31bd5a` (2026-11-16).

**Low-z AGN interlopers.**
- (a) With the AGN fraction free, galaxies can be fitted as low-z solutions with a high AGN
  fraction (production put 49 UDS galaxies there).
- (b) Production's prior "flat1_s025": flat in log fagn up to 0.1, a 0.25-dex half-Gaussian tail
  above. On 40 bright failures it fixed 22 in both repeats and broke 1 of 39 controls. A harsher
  tail (0.1 dex) fixed no more and broke a real AGN (UDS 1241214).
- (c) `6482a98` (2026-11-12).

**Memory per fit.**
- (a) Peak memory was 1.6–2.0 GB per fit while the data held was 0.15–0.35 GB; glibc kept what
  the compiles freed, and end-of-run arrays added a spike.
- (b) The memory helpers in `fit_engine.py` trim after the prior start and the compile and map large arrays after
  the loop: peak 1.69 → 1.31 GB, outputs bitwise identical, no slowdown, on every CPU type. Not
  adopted: glibc environment settings (about 5% slower); XLA's legacy fusion emitters (halve
  compile memory but each iteration about 6% slower). Compile-once did not lower per-fit memory.
- (c) `6482a98` (2026-11-12).

**Fits that never ended or ended dishonestly.**
- (a) No iteration or time cap; a loop that never ended if every live point had log L = −inf;
  `timed_out` fits counted as done; JSONs that could hold NaN.
- (b) Every fit has a status, NaN-safe termination, caps (5000 iterations, 5400 s), atomic
  NaN-free JSONs; only per-object input failures are `bad_input`, recorded once.
- (c) `8442ac2` (2026-11-19).

**Restart logic that miscounted failures, and no provenance.**
- (a) The load balancer's exit status was ignored, there was no stop when most fits of a pass
  failed, status scans were quadratic, a status check by hand deleted live temporary files, the
  same run could be submitted twice, and every Blanca product read code version "unknown".
- (b) Failures judged from each task's own exit file, a circuit breaker, truthful exit codes,
  deep `_post.h5` checks with a hang guard, a read-only linear status scan, a per-element lock;
  `provenance.py` writes code and library versions, host, CPU, Slurm ids and checksums into every
  product. Blanca restart test with chaos PASS (job 29666545).
- (c) `8442ac2` (2026-11-19); the first restart logic `4f7d337` (2026-11-16).

**Slowdown on the shared filesystem, and time-limit requeues that got stuck.**
- (a) In the Z1 runs (166 elements in one `/scratch/alpine` folder) postprocessing rose from 3–5 s
  to 10–30 min per fit and spectra about 10×; 52 elements hung in a file operation and ended
  TIMEOUT instead of requeueing.
- (b) Every per-fit file is written to the node's own disk and finished fits are packed every
  10 min into one append-only tar per element, with an index that is the commit record; long
  steps run in the background so the time-limit trap acts; a watchdog requeues a stuck shell;
  broken nodes are excluded after a start-up I/O check; an atomic lock stops duplicate
  submissions. Load test and second run: postprocessing 2.7 s, spectra 15.6 s per galaxy.
  Superseded on the way: ten spectra processes after the fits (`4f7d337`), which the
  filesystem slowed the same way.
- (c) `20b31e2` (2026-12-07).

**The load test's three problems.**
- (a) The array's last element (job id = array id) got no time limit and was requeued by its
  watchdog; spectra processes starting together crashed on arviz's shared stamp file; memory
  peaks (spectra 3.2 GB, fits 1.57 GB) exceeded what the 32 GB request assumed.
- (b) Every Slurm call names the single element and the watchdog never arms without a limit;
  each spectra process gets its own cache folder; jobs ask for 40 GB, at most 4 spectra at once.
  All three held in the second run.
- (c) `20b31e2` (2026-12-07).

**Priors spread over five places.**
- (a) A fit's prior came from efsps defaults, presets, the dust cap, efsps's tables and command
  flags; nothing showed the final prior, postprocessing rebuilt from defaults, the A_V cap applied
  only through `run_fits.py`, and `legacy/combine_windows.py` used efsps's n(z) instead of the fit's
  prior.
- (b) One TOML prior file per run, checked, hashed and shown by `read_prior_file.py`, stored with every
  fit; every rebuild uses the stored copy; the cap is applied inside the mass integral, and paths
  that cannot apply it refuse a capped file. `production.toml` reproduces the previous code within
  the plan's limits; six full fits identical.
- (c) `ddb1a2b` (2026-12-07).

**High fixed cost per fit.**
- (a) Every galaxy recompiled the fitter (its photometry was compiled in as constants): 174 s of
  a 477 s median fit was outside sampling.
- (b) Queue workers keep their compiled fitter and the emulator outputs of the 10⁶ prior draws;
  the photometry is passed as data padded to a fixed band count, with band sums in units of each
  band's error so padded bands are exact zeros. 0.83 of the old time per fit, identical results.
  Tried and replaced: a mask over the padded bands, which made each iteration 13% slower on
  Blanca (the Mac showed only a few percent).
- (c) `aebc1fc` (2026-12-08).

**Spec-z truth gave one spectrum to several sources.**
- (a) The catalogue's z_spec match handed one spectrum to several neighbours.
- (b) `make_inputs/dja_specz_catalog.py` assigns each DJA v4.5 grade-3 spectrum to one MINERVA source by the
  segmentation map at the spectrum position, never by photo-z, with Wren's rules for shreds,
  blends, distant owners and `use_phot = 0`. The truth lives in a separate file; catalogue copies
  keep every value unchanged.
- (c) `c61fa3b` (2026-11-22); unchanged copies `e9c240d` (2026-11-22).

**MIRI not read from the current catalogues.**
- (a) The reader found no MIRI columns in the `_mophongo` catalogues.
- (b) MIRI from the mophongo columns where `flag_mophongo` = 0, error max(mophongo, aperture);
  the rule is recorded per fit and reruns keep the fit's band set.
- (c) `652a242` (2026-11-22).

**Spectra fainter than the network, and the wrong IMF table.**
- (a) E-FSPS spectra were 0.09 mag fainter than the network at z 0.05; surviving mass used a
  Kroupa table though the library is Chabrier.
- (b) Spectra use WMAP9 distances, as the training set did; Joel confirmed our setup reproduces
  the training spectra to ≤ 0.002 mag, and the rest is the network's own error (§3.7). Surviving
  mass uses a Chabrier table built with python-fsps (0.007–0.021 dex below Kroupa).
- (c) `5bb6b66` (2026-11-16).

**Stored draws left out part of the posterior.**
- (a) Only 11,000 of the 10⁶ prior-start draws kept their positions. The rest counted in log Z
  but were missing from the stored draws, so percentiles, z50 and p(z) leaned to the
  higher-likelihood solution. 368 of 9,642 Z1 fits left out more than 1%, 13 more than half;
  UDS 1061292 left out 46%.
- (b) The left-out draws are now represented by 10,000 of them, picked in proportion to their
  weight and rebuilt from the fit's seed (`--resample-dropped`, default 10000; 0 is the old
  behaviour). Sampling and log Z are unchanged; the fit JSON records the share left out and
  the share still unrepresented (0). Cost: about 2.4 s of CPU per fit. On 1061292 the
  percentiles match a fit that keeps every draw within 1.2% of the 16–84 width (33% before).
  Blanca refit of 1,223 Z1 fits (job 30192167): every fit has Z1's iterations and log Z; where
  Z1 left out more than 10%, percentiles move by a median 0.12–0.36 of the width, at most 4.8
  (UDS 1104868, a second solution Z1's draws lacked). Photo-z is unchanged: outliers 864 →
  861 of 8,384, σ_NMAD 0.0165; z 7–9 48 → 47 of 259, z 9–11 4 → 3 of 31, z > 11 1 of 7. It
  is a correctness fix, not a photo-z gain. In the same change `--mass-prior exact` is
  refused for the COSMOS2020 and `flat_below` priors, where it ran the table and recorded
  "exact". Rejected: keeping more draws (the left-out weight is spread thinly over 989,000
  draws) and keeping all 10⁶ (2.1× the time, ~10 GB per fit).
- (c) `0477777` (2026-12-08).

**Stored weights favoured the prior-start draws.**
- (a) Each stored draw's weight was the average of its 100 Monte Carlo weights taken on a log
  scale. For draws from the nested-sampling phase that is 0.27 nats below their expected
  weight, while the prior-start draws carried theirs, so prior-start draws counted 1.3× too
  much in every fit. log Z was not affected. In Z1 the stored prior-start share was off by
  more than 1 point in 883 of 9,642 fits, at most 6.7 points. Found by the tests of the fix
  above; the two biases pull in opposite directions, so they are fixed together.
- (b) The weight is now the mean of the Monte Carlo weights. On toys with known posteriors
  the stored draws agree with the truth within 1.6 standard errors (up to 19 before). On real
  fits the stored prior-start share equals its share of log Z (three refit galaxies, to
  1e-4). Six galaxies at z 0.13–8.5 with almost nothing in the prior start are
  unchanged.
- (c) `0477777` (2026-12-08), with the fix above.

**Restart test did not fit the queue workers.**
- (a) The Blanca restart test with chaos (failures injected into a running job) acted on
  single fit processes, one per galaxy, which no longer exist since fits run as queue workers
  that each take many galaxies. It had not been run on the merged code.
- (b) The stages now act on workers: a worker is frozen the moment it claims a fit, so that
  fit is certainly in flight when a failure is injected, and is then let go, killed or left
  hung. Every stage waits for events, not times, and names its reason if it cannot act; the
  checker then fails. New cases: a worker killed mid-fit while fits wait in the queue (only
  its fit is charged, the queued fits are taken by other workers), a hung worker that only
  the time-limit signal ends, and a missing catalogue (Mac, real fitter: the circuit breaker
  trips, nothing is charged). The test needs fewer fit slots than fits (5 cores, 4 slots, 20
  task lines), or no worker takes a second fit. Blanca job 30189730 passed (72 checks, 1 h
  36 min): every failure did what it should, one fit failure recorded (the killed worker's
  fit, refitted), and the time-limit signal and the watchdog requeued on real Slurm. On the
  Mac the whole test also passes with the asynchronous chains (76 checks, 22 min). Not
  covered: a full disk, the limit on requeues, and two or more elements on `preemptable`
  (plan step 5). The one-process-per-fit version is kept on branch
  `restart-test-one-process-per-fit` (`f78b679`, on Wren's Mac, not pushed).
- (c) `62fffcb` (2026-12-08).

**Likelihood evaluations wasted by slice chains in lockstep.**
- (a) blackjax advances its slice chains in lockstep, each step waiting for the slowest chain:
  only about 35% of the likelihood evaluations it computed were needed by any chain.
- (b) Asynchronous slice chains (`async_update.async_strategy`): the same blackjax slice
  algorithm and random numbers, each chain moving on as soon as it is ready. The fits are the
  same, with 2.6× fewer evaluations. In queue workers on Blanca, 534 same-seed pairs (114
  benchmark galaxies; 21 galaxies × 20 seeds) have the same iterations, log Z within 5e-13
  nats and equal solution weights, and whole fits are 1.99× faster on EPYC 9354 and 1.53× on
  Xeon Gold 6230 (§2.2). The fitter builds either strategy in `async_update.nss_algorithm`; the
  strategy is part of the engine key, so a worker never reuses an engine compiled for the other
  one, and each fit's JSON records it. `run_fits.py` defaults to `--strategy async`;
  `--strategy blackjax` runs blackjax's own. `studies/diagnose_nss.py` and `studies/profile_nss.py` keep
  blackjax as their default, because their reference numbers are blackjax's. Costed and
  dropped: several candidate points per slice step, the scheme first planned, would compute
  4–9× more evaluations, not fewer.
- (c) `12b3803` (2026-12-08, the strategy); `b37064f` (2026-12-08, inside the fitter and the
  default).

**The code was not organised by role.**
- (a) The code folder (then `nss/`) held 85 Python files at its top, of which 24 were the run code; the rest were
  tests, validation studies, scripts that make input files and old helpers, so a new user
  could not see what production needs. Also in it: 255 tracked logs and results of old
  reference runs, the task lists of finished runs loose in `blanca/`, and the 12 private
  catalogue subsets (git-ignored, never committed, but inside the public repository's folder).
- (b) One move, by the map Wren approved on 2026-12-09. Tests went to `tests/`, validation
  studies with their tests to `studies/`, scripts that make input files to `make_inputs/`,
  the task lists of finished runs with the scripts that build them to `blanca/runs/<run>/`,
  superseded code to `legacy/`. The old logs and results left the tree (git history keeps
  them; the four reference files the tests read are in `tests/`). The private subsets went
  to `nss_private_handoff/catalogs/`, where tests read them and `blanca/make_bundle.sh` takes
  them from; the bundle still puts them beside the code. The run code did not move, and no
  prior file was touched. Tests: §1. Left over: §3.3.
- (c) `d96a57d` (2026-12-10).

**The run files did several jobs each, repeated code, and could go wrong in ways a review found.**
- (a) A review by reading (2026-12-10) found the 24 run files untidy inside. The fitter's
  file held the sampler loop, the command line and the worker; the prior-file reader also
  held the show, compare and plot commands; packed results were read by three pieces of
  code that behaved differently on a damaged file; weighted percentiles, safe file writes
  and the commit look-up were each written two to four times; a retired sampler and
  measurement-only code sat among the run code; comments carried history and plan labels.
  It also listed 13 things that could go wrong, none seen in a run. Among them: applying a
  new prior to a folder of fits put bad-input fits on the refit list; an unreadable shard
  index stopped the catalogue; for a catalogue id on two rows the photometry came from one
  row and the redshift from the other; spectra made from a Blanca bundle would have
  recorded the E-FSPS commit as unknown; a text in every `_post.h5` still said spectra
  could not be made.
- (b) A clean-up in three steps, by Wren's instructions of 2026-12-10 (PRODUCTION_PLAN §3).
  Plain file names, and small files merged into their users (old and new names: HANDOFF
  §4). The retired sampler went to `legacy/`, the measurement-only copy of blackjax's
  update to `studies/lockstep_tools.py`. The sampling core is `sampler.py`, the prior
  display `show_prior.py`, and the shared helpers are written once, in `utils.py`. One
  reader of packed results, `shards.read_fits`, serves the status tool, the catalogue and
  the re-weighting tool: it keeps the newest copy of a fit, falls back to an intact earlier
  copy, and reports a damaged shard instead of stopping. Long functions are split into
  named parts, and comments describe the code as it is. All 13 findings are fixed, eleven
  with a test that fails on the code before. A catalogue id on more than one row is now
  refused and the fit recorded as bad input (Wren, 2026-12-10; no MINERVA catalogue or
  test subset repeats an id). What a fit computes is unchanged: the same seed gives
  identical fits, draws and spectra before and after (tests: §1). Two things written with
  a fit do differ. Weighted percentiles of values that many samples share (the 16-bit
  stored draws) now order ties by weight, so the result no longer depends on the sort. Such
  a percentile moves by a few storage steps at most (one step is 1/65,535 of the
  parameter's range): in the case examined, from 1.9 steps off the value from all samples
  to 0.4. And the `prior_fingerprint` text in a fit's JSON differs from older fits
  of the same prior, because it includes the file a class lives in: compare priors across
  the clean-up by the prior's sha256, not by that field. Left over: §3.3.
- (c) `32b113d`, `34b197c`, `d485c1c` (2026-12-10 to -14), merged as `45f82ba`.

**NSS replaces the fit method but lived in a sub-folder, as a flat list of files.**
- (a) The NSS code sat in the folder `nss/`, beside the 19 files of the dynesty + Parrot
  pipeline at the repository root, none of which it uses. Its 22 run files were one flat
  list; ten of them set the import path by hand, and scripts ran only from inside that
  folder. One file held four jobs (applying a prior file, the mass priors, the mass
  functions, the A_V cap), and the name of the prior file's reader did not say what it is.
- (b) One move, by the layout Wren approved on 2026-12-14. The run code is the package
  `minerva_nss/` at the repository root, in folders by job: `fit/`, `priors/`,
  `prior_files/`, `products/`, `production_run/` and `data/` (HANDOFF §4). The reader of
  the prior file is `read_prior_file.py`, and the four-job file is split into
  `apply_priors.py` and `mass_and_redshift_priors.py`. Tests, studies, input scripts, the
  Blanca files and legacy code are folders at the root beside the docs, and the old
  pipeline's files are in `legacy/old_pipeline/`. Commands run from the root as
  `python -m minerva_nss.<folder>.<file>`: nothing needs installing, the job scripts set
  `PYTHONPATH`, and `pip install -e . --no-deps` adds short commands. What a fit computes
  is unchanged: the same seed gives identical fits, draws and spectra before and after,
  alone and through the job script, and the production prior's sha256 is the same (tests:
  §1). Two things written with a fit differ: `prior_fingerprint` (as after the clean-up;
  compare priors by sha256) and the recorded path of the prior file, now
  `minerva_nss/prior_files/<name>.toml`. Left over: §3.3.
- (c) `02dafd5` (2026-12-14) and the merge commit after it.

**The production prior file did not hold the mass prior Wren chose.**
- (a) Wren chose Leja+20 made flat below 10⁹ on 2026-12-14 (§3.5); `production.toml` still
  held Leja+20 at every mass, and the chosen prior existed under a candidate's name.
- (b) `production.toml` holds the chosen prior (`flat_below = 9.0` on `logmass`; sha256
  `85fa9631…`, the content the stage-2 runs fitted as `leja20_flat_below_1e9`), and that
  candidate file is removed so that the prior has one name. The earlier content is
  `prod_20261116.toml` (`8bcec39d…`), not for new fits. Every other prior file's header
  says what differs from production now. The finished prior-refit task lists and their
  builder are in `legacy/blanca/prior_refits/`, with a README that maps their prior names to
  today's files; the re-weighting study maps them by the sha256 each fit stored.
  `show_prior.py`'s plot is labelled. No Blanca run: stage 2 fitted 4,362 galaxies with
  this content (§2.4).
- (c) `80bb719` (2026-12-15).

**The mass integral was wrong where the photometry prefers no galaxy.**
- (a) For some parameter combinations the best-fitting amplitude of the model is zero or
  negative: the data prefer no flux, the likelihood has no peak in mass and falls from the
  lowest mass. The integral then spread its 41 fine points over the whole mass range, 0.16
  dex apart, and missed a fall that takes about 0.1 dex: up to 0.78 nats off. Faint
  galaxies are there (99% of the prior volume of UDS 1025093, total S/N 2.4). No posterior
  had moved by more than 0.003 nats in log Z.
- (b) The 41 points span the masses where the likelihood is 0.02 to 12 nats below its top,
  from the quadratic in the amplitude that the tails already use; no extra cost. The error
  there is 0.12 nats at most, 0.010 without the A_V cap; what is left is the cap's edge
  (§3.11). Points with a positive amplitude are untouched: bright galaxies give identical
  fits at the same seed (four at z 0.9–12.7 by the thread, UNCOVER 58858 by the
  coordinator), and 31 faint ones move by at most 0.02 of a posterior width and 0.001 nats
  in log Z. The mass-integral and dust-prior tests compare with a brute force refined
  toward the mass bounds; with it `test_dust_prior.py` passes on faint 1182609.
- (c) `80bb719`; the tests' rules for faint galaxies and bound-peaked points `7c284b4`
  (2026-12-15; §3.11).

**An old fit made under another mass prior could pass as made under the current one.**
- (a) The check that refuses to rebuild an old fit's products under a different prior
  compared the mass function's name and bounds but not its flat-below break, so a fit made
  under Leja+20 at every mass would have been accepted against the production prior.
- (b) The fit record and the check use one tag for the mass prior, which includes the break
  (`PriorConfig.mass_prior_tag`).
- (c) `80bb719` (2026-12-15).

## 5. Where things live

- **Code:** `wrensuess/prospector_minerva`, branch `nss-efsps`: the package `minerva_nss/`
  at the root, everything else in root folders by role (HANDOFF §4); one branch per
  thread while its task is in progress (HANDOFF §7). efsps-photfit at `6d5ab6d`, unmodified.
  Blanca details and commands: `blanca/README.md`.
- **Private results:** `nss_private_handoff/` (`PRIVATE_STATUS.md` has per-galaxy numbers;
  the catalogue subsets `minerva_*.fits` are in `catalogs/`):
  Z1 in `benchmark/v45/` (M5's studies, the dropped-posterior evidence and seed repeats in
  `m5/`), the spec-z truth in `benchmark/specz_v45/`, scale runs in `results/load_test/` and
  `load_test2/`, S2+S3 in `results/s2s3_compile_once/`, S5 in `lockstep_s5/`, M5's refits in
  `results/m5_refit57/`, the stage-2, stage-3 and MIRI prior refits in `results/m5/blanca/`
  (25 GB of fit files, read by the re-weighting study; §3.5 for their prior names), the
  test set of the production prior change in `results/m5_production_prior/`, the
  close-pair test's scripts and note in `results/z5_close_pairs/`, with the
  coordinator's check and the decision figures in `benchmark/v45/m5/coordinator_check/`,
  the stored posterior and re-weighting study in `results/p1_reweight_store/`,
  the stored-draw fixes in `results/r8_dropped_posterior/`, the restart
  test on queue workers in `results/restart_test_workers/`,
  seed noise in `seed_noise/`, the merge tests in `results/merge_*/`. The fit files of the
  finished runs (load tests, S2+S3, S5 and the older studies) were deleted on 2026-12-09;
  their logs, per-fit JSONs and reports remain.
- **On Blanca:** Z1 results in `/scratch/alpine/kasu8993/nss_results/z1_v45_{nomiri,miri}/mass/`;
  production writes to `/scratch/alpine/$USER` (purged 90 days after creation) and keeps
  finished shards in `/pl/active/suess-minerva/` (4.2 TB free, shared with Ikki); `/projects`
  has 27 GB free, code and environments only. Environment
  `/projects/kasu8993/software/anaconda/envs/nss`. Preemptable QoS: 24 h wall limit, 2,000
  cores and 1,000 running jobs per user, 120 s grace on preemption.
- **Node-local disk** (probed on the Intel, AMD and Cascade Lake types): `$SLURM_SCRATCH` on
  every probed node (250 GB–6.8 TB), `/dev/shm` 95–378 GB; create-fsync-rename 3–14× faster
  than `/scratch/alpine`; `/tmp` only 2 GB on EPYC 9354. Not probed: EPYC 7713P/7413, Gold
  5418Y/6342 (the job's start-up check covers them).
- **Shared notes:** [`PRODUCTION_PLAN.md`](PRODUCTION_PLAN.md), [`HANDOFF.md`](HANDOFF.md),
  [`README.md`](README.md); the drafted notes to Joel in private `benchmark/v45/`.
- Full measurement history: this file as of the merge commit `a4b4b59`.
