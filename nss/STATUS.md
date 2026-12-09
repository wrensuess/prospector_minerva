# NSS fitter: current status

**As of 2026-12-09.** The current state of the NSS fitter (blackjax nested slice sampling with
the E-FSPS emulator, branch `nss-efsps`, folder `nss/`). The other path, dynesty + Parrot on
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
- **Being worked on:** the stage-2 and stage-3 photo-z refits, running on Blanca since
  2026-12-09 (M5 thread; §3.5). The weighted-sample store and re-weighting tool (P1 thread;
  §3.9). Details in §3.
- **Open:** photo-z still trails eazy (10.3% outliers against 6.7%); the split between two
  redshift solutions moves from seed to seed by more than any quoted error (§3.2); a narrow
  solution is found by only some seeds in a few galaxies, with no sign of it in a single fit
  and no fix for now (§3.4); NSS reads high at z ≥ 9; the
  emulator is being retrained by Joel; BB-only and MIRI band sets and a random sample are not
  yet validated; the production products and the run driver are not built; the code is not yet
  organised by role (§3.3). All in §3.

Tests on the three branches merged together (Mac, 2026-12-08, before the merge was committed):
- The unit and numerics suites pass, 14 runs (`check_setup`, `test_fit_config`,
  `test_mass_prior_kinds`, `test_nss_priors`, `test_tabulated_mass_prior`, `test_dust_prior`,
  `test_lockstep`, `test_compile_once`, `test_pipeline_status`, `test_fit_guards`; prior and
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
files pass, the builder reproduces the task list, and rerunning the analyses of both rounds
reproduces the stored numbers and tables. Logs: private `results/merge_r9_20261209/`.

## 2. Current settings and numbers

### 2.1 Production settings

| What | Setting |
|---|---|
| Model | efsps-photfit model (Joel Leja), E-FSPS emulator w256 (about ±2.5%), 26 free parameters, AGN free, [α/Fe] fixed at 0 |
| Sampler | blackjax nested slice sampling: 1000 live points, 100 deleted per iteration, 32 inner slice steps |
| Start | the best 1000 of 10⁶ prior draws; positions of those plus the next 10,000 are stored (`--keep-discards`); the other 989,000 are represented by 10,000 of them picked in proportion to their weight (`--resample-dropped`) |
| Stellar mass | integrated out of the likelihood on a tabulated mass prior, then drawn back for every posterior sample |
| Prior file | `priors/production.toml` |
| Redshift and mass priors | z uniform on [0.001, 15] (the emulator covers 0.01–15); Leja+20 mass function held at its z = 0.2 and z = 3 forms; log M 6–12.5 |
| Dust and AGN priors | dust2 flat below a low-mass A_V cap (0.5 mag at log M ≤ 7, 1 mag at 8, none from 9); dust emission as production; AGN fraction flat in log up to 0.1, then a 0.25-dex half-Gaussian tail |
| SFH and nebular | 10 SFH bins, ratios clipped to ±4; nebular parameters free |
| Guards | at most 5000 iterations and 5400 s of sampling; each fit ends with a status (ok, timed_out, capped, nonfinite, bad_input) |
| Network precision | float64; a float32 switch exists, off by default, 8–9% faster (§2.2), waiting on Wren (plan S4) |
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
| Postprocessing | 2.7 s median, 6.1 s max | job 30166511 |
| Spectra | 15.6 s per galaxy median | load test, job 30165525 |
| float32 network | ×0.914 per iteration, total wall ×0.92; same log Z, z50 and log M within seed noise | jobs 29643430/2, Gold 6230, 20 fits of one galaxy |
| Memory per fit (queue workers) | 1.48 GB median, 1.77 max (1.68 max with one catalogue per job) | jobs 30186454/5, 840 fits |
| Memory per spectra process | up to 3.09 GB | same jobs |
| Job peak, 20 fits plus spectra | 30.1 and 31.9 GB of the 40 GB | job 30186455, EPYC 9354 |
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
and a confirmation half. Fitted at the production setting without MIRI (9,642) and with MIRI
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

**Mass-prior options, by re-weighting the stored draws** (same 8,384; basis 10.40%; σ_NMAD
within 0.0007 of each other below z 7):

| Prior | Outliers | σ_NMAD | Real z ≥ 9 found, of 38 | Wrong z ≥ 9 picks | Faint true z < 1 missed, of 75 | Stage 2 |
|---|---|---|---|---|---|---|
| production (Leja+20 at each z, z uniform) | 10.40% | 0.0166 | 33 | 21 | 2 | fitted |
| Leja+20, flat below 10⁹ | 8.73% | 0.0162 | 35 | 27 | 6 | fitted |
| Leja+20, flat below the knee | 8.65% | 0.0163 | 36 | 28 | 6 | fitted |
| uniform log M (`tophat.toml`) | 8.67% | 0.0163 | 36 | 29 | 6 | fitted |
| Leja+20 × galaxy counts in z | 10.71% | 0.0166 | 33 | 15 | 1 | fitted |
| Prospector-β (N(z) table, Leja+20 held above z 3) | 11.53% | 0.0169 | 32 | 10 | 1 | re-weighted |
| Leja+20, flat below its completeness limit | 8.86% | 0.0163 | 35 | 28 | 3 | no |
| Prospector-β with Tacchella+18 above z 3 | 12.02% | 0.0169 | 18 | 1 | 2 | no: loses real z ≥ 9 |

- For uniform log M the re-weighting cannot be trusted for 1,192 of the 8,384, so its row is
  the least certain; the stage-2 refit is its real test (§3.5).
- COSMOS2020 instead of Leja+20 gives the same numbers in every row (10.52% as measured, 8.56–
  8.91% flattened); with galaxy counts in z it loses real z ≥ 9 galaxies (24–26 of 38). These
  conclusions hold on the 8,080 fits that drop no more than 1%.
- Re-weighted to the full catalogue's F444W distribution: 23.2% (current), 18.4% (flat log M),
  11.9% (eazy). The spec-z sample has only 28 galaxies at F444W > 28 and z < 1.5.
- Other levers: NSS's own per-band zero points about 1 point (most of the σ_NMAD gain); MIRI
  0.8; a 2–3% error floor 0.3–0.6. All levers that use no eazy information together: 10.38 →
  7.42% (eazy 6.87%).
- Blanca refit of 57 chosen galaxies × 12 priors plus a second production seed (job 30174552,
  741 fits, all ok): each prior's own fit matches the production fit re-weighted to it, median
  gap between redshift CDFs about 0.04, the same as between two production seeds (0.044).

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

Not yet shown on Blanca: hours-long runs with about 95 elements at once; shards of hundreds of
MB; the start-up check on a shard that already holds fits; a restart with fits already packed;
`FIT_BUDGET_S` in action (no element came near its limit).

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
- **Owner:** the coordinator. **Next:** stage 2 and 3 run on the fixed code. Refit the Z1 MIRI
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

### 3.3 The code is not organised by role
- **What:** `nss/` mixes the fitter (22 of its 78 Python files) with tests, studies, builders
  and data, so a new user cannot see what production needs. Three committed files hold paths
  to folders on Wren's Mac (`make_csv.py`, `blanca/make_benchmark_sample.py`,
  `blanca/README.md`), and `blanca/m5_refit57_tasks.txt` has no builder.
- **Owner:** the coordinator. **Next:** additions follow the rules of PRODUCTION_PLAN §4.7;
  the map of where things should go, and the move, are plan O11.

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

### 3.5 Photo-z gap to eazy, and the stage-2 refits
- **What:** NSS trails eazy (§2.4). Re-weighting finds levers (mass prior, zero points, MIRI,
  error floor, damping wing) that refits have not yet confirmed. Also open within it: the
  [OIII] ↔ [OII] (×1.34) line confusions are preferred by the likelihood; z 5.5–7 and F444W > 28
  stay hard after every lever.
- **Stage 2 (Wren's choice of priors):** production; Leja+20 flat below 10⁹; Leja+20 flat below
  the knee; Leja+20 × galaxy counts; uniform log M. Prospector-β proper differs from Leja+20 ×
  galaxy counts only in the redshift prior and is obtained by re-weighting those fits. Uniform
  log M is the candidate re-weighting could not be trusted for in 1,192 of the 8,384 (mostly
  real z 1–2.5), so the refit is its real test.
- **The set, from the M5 thread's report (checked by it, not by the coordinator):** 4,362
  galaxies: 4,163 from the tuning half, from which every ranking number comes, and 199
  confirmation-half galaxies at z ≥ 7 or faint at z < 1, used only for the two vetoes. Thin
  bins in the tuning half: z < 0.5 (41), z 9–11 (16), z > 11 (5), faint z < 1 (39). 24,295
  fits. The Prospector-β re-weighting is confirmed
  trustworthy: same mass prior, a weight that depends on z alone, between 0.67 and 1.8, and
  every galaxy keeps at least 86% of its sample.
- **Approved by Wren, 2026-12-08:** the full tuning half is kept; a set flat in redshift would
  halve the cost but keep only about 40% of the galaxies the priors change. The set matches the
  spec-z sample but not the catalogue: total S/N < 20 is 58% of the catalogue and 6% of the
  set; log M < 8 is 64% against 17% (M5 thread). So stage 2 says little about faint, low-mass
  galaxies; that is stage 3's job.
- **Stage 3, the random photometric sample (M5 thread's design, not checked by the
  coordinator):** 1,611 `use_phot = 1` galaxies without a spec-z, 50 per cell of F444W × eazy
  redshift, plus 100 with no F444W flux and 50 where eazy failed. Each carries a weight back
  to the catalogue; weighted, the sample has the catalogue's medians (F444W 28.2, S/N 16,
  log M 7.6) and its shares of S/N < 20 (59% against 58%) and log M < 8 (66% against 64%).
  There is no truth: it measures how far each prior moves the answers for faint, low-mass
  galaxies, against the seed-to-seed scatter. 8,375 fits (five priors at seed 0; production
  at seed 1 on 320 galaxies).
- **Cost (the M5 thread's estimate, 2026-12-08, arithmetic checked by the coordinator):** with
  queue workers and asynchronous chains a fit takes 0.40–0.54 of its Z1 time (§2.2). Stage 2:
  about 1.4k–1.8k core-hours. Stage 3: about 0.5k–0.6k. Together 32,670 fits, about 2.2k
  core-hours and 2.5–4.5 days of wall time on the cores Z1 had; time waiting in the queue does
  not shrink. Not measured; stage 3's faint galaxies may cost less.
- **Owner:** the M5 thread. **Next:** Wren submitted the runs on Blanca on 2026-12-09 (stage
  2 job 30199982, stage 3 job 30199983), with 4,069 top-hat fits that include MIRI (job
  30200034, her request). The task lists are on the thread's branch, not yet merged. Then the
  analysis, with the galaxies of §3.4 by name; the damping-wing refits and the effect on mass
  posteriors. Plan Z3, Z4, M4.

### 3.6 NSS reads high at z ≥ 9
- **What:** the emulator's training spectra use Madau (1995) IGM only, with no Lyα damping wing.
- **Evidence:** median dz/(1+z) +0.023 at z ≥ 9 (about +0.25 in z at z ≈ 10). A per-band
  correction to Asada+24 halves it (+0.010) and tightens z 5.5–7 (σ_NMAD 0.0146 → 0.0128), by
  re-weighting.
- **Owner:** Joel's call (retrain with a damping-wing input, or our correction); the note is
  drafted (private `note_joel_dampingwing_flatM.md`), Wren to send. **Next:** refit with the
  correction on the 57-galaxy list, then the tuning half. Plan Z4, J1.

### 3.7 Emulator error on realistic star-formation histories
- **What:** the network was trained on SFR ratios uniform in ±4 and rarely saw smooth,
  prior-like histories.
- **Evidence:** error 0.048 mag per band (68%) on our test vectors, against 0.012 on its own
  held-out set; the `phot_check` in each `_post.h5` measures it. Spectra and rest-frame colours
  use exact E-FSPS and are right.
- **Owner:** Joel retrains with mixture training draws (about 0.02 mag expected) once E-FSPS is
  final; request drafted, Wren to confirm it was sent. **Next:** the new network at Gate A.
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
- About 1.08 MB per fit (target about 0.3 MB); no p(z) product, solution table or
  quality and multi-modality flags in the catalogue; a format change forces refits because no
  weighted samples are kept; no reader or column documentation (plan P1–P6).
- No band-set switch (BB-only fits impossible); `EXTRA` replaces the default flags instead of
  adding to them (78 Z1 MIRI fits ran without MIRI that way); no run manifest, so editing a
  prior file does not invalidate finished fits made under it; `catalog_runs.sbatch` knows only
  UDS and COSMOS and rebuilds everything (plan O1, O2, P5).
- Not built: the copy of finished shards to `/pl/active/suess-minerva/`, the space check
  before submit; not known whether `/pl/active` is visible inside a job (plan O3, O9).
- Owner: P1, the P1 thread (started 2026-12-09; design approved by Wren). The rest: none yet
  (steps 4–5).

### 3.10 Slow CPU types
- The Gold 6230 ran 1.98× the EPYC 9354 at full node load, against 1.36× with 8 fits per node;
  unexplained. Gold 6130 is 1.26× the Gold 6230 at the same clock. An AVX2 cap and the
  hyperthreading setup are untested. Owner: none (plan S1, step 4).

### 3.11 Smaller open findings
- Job memory is close to the 40 GB asked: elements of 20 fits peaked at 28.7–33.5 GB in the Z1
  refit (job 30192167; file cache included) and a fit at up to 1.85 GB, against 1.57 GB in the
  load test. No job ran out. Read the peaks from the stage-2 and stage-3 run and decide before
  the pilot whether 40 GB stays (plan S6).
- blackjax is biased on a curved 26-dimension toy at 32 inner steps (log Z +0.75 ± 0.08 nats;
  fine at 130). The real-galaxy tests passed at 32, so this is a caution.
- `analyze_rhat.find_solutions` compares only neighbouring peaks and can merge two solutions
  (UDS 1201575, z 8.5 and 11.1); solution weights from it may undercount. Fixed in
  `lockstep_compare.py`, not in `analyze_rhat.py` (plan R2 needs it).
- `test_mass_marginal.py` fails on UDS 1201575 (z 8.5): 0.059 nats against its 0.01 limit, on
  the committed code too (plan R7).
- In the M5 brute-force test, 1212906 with the COSMOS2020 file ends FAIL because all 52
  bound-peaked prior draws lie in the deep tail, which the test reports but does not judge; no
  disagreement measured. Not run: the other nine M5 files, and z > 6.1.
- `test_dust_prior.py`'s prior-draw check fails on faint 1182609 (5–6e-3 nats against 1e-3),
  identically without the low-mass node: a limit of the mass integral on faint galaxies at
  prior draws.
- The mass integral on real faint galaxies (total S/N < 5) and BB-only fits is unchecked (plan
  R7). The deep-tail aliasing is left alone: no posterior affected, fixing it costs +85% or more.
- With the A_V cap on, the top-hat's effective log M prior is not flat (dusty solutions at low
  mass are down-weighted, about 3× below 10⁸ M☉); M4's report must say so.
- Catalogue HST F125W and F160W are 0.05–0.10 mag fainter than the neighbouring NIRCam bands
  predict, in every field; which telescope is right is a catalogue question for Wren. Not acted
  on in the fits.
- Waiting on Wren: the float32 default (S4); her look at `fit_config.py show` for
  `production.toml` (M1). Not run: M2's brute-force test with the top-hat; M3's tests with
  `afe` free.
- For Joel: when `afe` ≠ 0, is `logzsol` total Z or [Fe/H] in E-FSPS? The metallicity prior
  assumes total Z; it matters only if [α/Fe] is freed (plan M3). Porting the NSS code into a
  fork of efsps-photfit under `wrensuess` has not started.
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
- (b) `malloc_tools.py` trims after the prior start and the compile and maps large arrays after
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
  only through `nss_jax.py`, and `combine_windows.py` used efsps's n(z) instead of the fit's
  prior.
- (b) One TOML prior file per run, checked, hashed and shown by `fit_config.py`, stored with every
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
- (b) `dja_specz_catalog.py` assigns each DJA v4.5 grade-3 spectrum to one MINERVA source by the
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
- (b) Asynchronous slice chains (`lockstep_strategy.async_strategy`): the same blackjax slice
  algorithm and random numbers, each chain moving on as soon as it is ready. The fits are the
  same, with 2.6× fewer evaluations. In queue workers on Blanca, 534 same-seed pairs (114
  benchmark galaxies; 21 galaxies × 20 seeds) have the same iterations, log Z within 5e-13
  nats and equal solution weights, and whole fits are 1.99× faster on EPYC 9354 and 1.53× on
  Xeon Gold 6230 (§2.2). The fitter builds either strategy in `fit_engine.nss_algorithm`; the
  strategy is part of the engine key, so a worker never reuses an engine compiled for the other
  one, and each fit's JSON records it. `nss_jax.py` defaults to `--strategy async`;
  `--strategy blackjax` runs blackjax's own. `diagnose_nss.py` and `profile_nss.py` keep
  blackjax as their default, because their reference numbers are blackjax's. Costed and
  dropped: several candidate points per slice step, the scheme first planned, would compute
  4–9× more evaluations, not fewer.
- (c) `12b3803` (2026-12-08, the strategy); `b37064f` (2026-12-08, inside the fitter and the
  default).

## 5. Where things live

- **Code:** `wrensuess/prospector_minerva`, branch `nss-efsps`, folder `nss/`; one branch per
  thread while its task is in progress (HANDOFF §7). efsps-photfit at `6d5ab6d`, unmodified.
  Blanca details and commands: `nss/blanca/README.md`.
- **Private results:** `nss_private_handoff/` (`PRIVATE_STATUS.md` has per-galaxy numbers):
  Z1 in `benchmark/v45/` (M5's studies, the dropped-posterior evidence and seed repeats in
  `m5/`), the spec-z truth in `benchmark/specz_v45/`, scale runs in `results/load_test/` and
  `load_test2/`, S2+S3 in `results/s2s3_compile_once/`, S5 in `lockstep_s5/`, M5's refits in
  `results/m5_refit57/`, the stored-draw fixes in `results/r8_dropped_posterior/`, the restart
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
