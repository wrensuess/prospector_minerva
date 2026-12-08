# MINERVA SED fitting: project status report

**As of 2026-12-08.** This is the whole-project picture: both fitting paths, what they cost,
how robust they are, and what has been measured and decided. For setup, the code map and
pitfalls, read [`HANDOFF.md`](HANDOFF.md); a new user starts with the user guide
[`README.md`](README.md) (draft). **What is left to do before and during production, in what
order, with Wren's decisions, is in [`PRODUCTION_PLAN.md`](PRODUCTION_PLAN.md)** (order
re-stated 2026-12-07, updated 2026-12-08); §6 below keeps the measurements behind it. Update
this file when the picture changes, keep the date current, and keep the whole file consistent:
a change in one place is carried through every section it touches (Wren, 2026-11-16).

**Committed 2026-12-07 (the commit after `ddb1a2b`, 'Run at scale'):** running at scale (§6 item 22; built and tested on the
Mac; two Blanca runs of 100 elements the same day, made from the then uncommitted code: the
load test, job 30165525, with short fits, found three problems, fixed; the second run, job
30166511, with production-length fits, passed with the fixes), `check_setup.py` (the set-up
check of README §2) and that day's document updates. Wren chose to test on Blanca before
committing (§5) and gave the go-ahead once both runs had passed.

**Merged into `nss-efsps` 2026-12-08 in one merge commit, each tested (on Blanca) and committed
first on its own branch:**
- **S5, the lockstep waste** (`12b3803`; §6 item 17): asynchronous slice chains, the same
  blackjax slice algorithm with the same random numbers, run so each chain moves on as soon as
  it is ready. Same fits (all 420 same-seed pairs of a 21 × 20 Blanca run agree), 2.63× fewer
  likelihood evaluations, 1.81× faster whole fits on one EPYC 9354 core and 1.65× less total
  core time in the production layout. **Adopted by Wren, 2026-12-08**; not yet wired into the
  fitter: it runs only through the wrapper `lockstep_fit.py` (§6 item 17).
- **M5, mass and redshift prior options** (`c455cf8`; §6 item 6c): the COSMOS2020 mass
  function, a mass function flat below a break, and a redshift prior weighted by galaxy counts,
  with eleven prior files; the production prior is unchanged. **Wren chose the priors for the
  stage-2 refits** (2026-12-08; §6 item 6c).
- **S2+S3, compile once per worker process** (`aebc1fc`; §6 item 10): fits now run as queue
  workers, each process taking galaxies one after another and keeping its compiled fitter and
  the emulator outputs of its 10⁶ prior draws; the one-galaxy command line is unchanged. On one
  EPYC 9354 node, 114 paired fits: identical results, 0.83 of the old process time per fit
  (about 0.79 expected at production's 10 fits per worker, an estimate). On 21 galaxies × 20
  seeds all 420 same-seed pairs are identical, so convergence is unchanged. Job memory peak
  31.9 GB of the 40 GB with spectra.

Tests re-run on the merged code before the merge commit, 2026-12-08 (Mac): `check_setup`,
`test_fit_config`, `test_mass_prior_kinds`, `test_nss_priors`, `test_tabulated_mass_prior`,
`test_dust_prior`, `test_lockstep`, `test_pipeline_status`, `test_fit_guards` and the prior and
likelihood numerics on UNCOVER 58858 and UDS 1212906 all PASS. The one combination neither
branch had tested, S5's strategy with M5's priors: four galaxies at z 0.14, 2.1, 4.0 and 8.5
with `cosmos2020_counts_flat_below_completeness.toml`, same seed with blackjax and with the
asynchronous strategy, give the same iterations and log Z and percentiles within 8e-14 of the
posterior width, with 2.55× fewer evaluations. The brute-force mass-integral test with two of
M5's prior files on four galaxies (z 0.14–6.1): 7 of 8 runs PASS; the eighth had no point to
test in one of its checks (PRODUCTION_PLAN M5's row). No file is changed by more than one
of the three branches. Logs are private:
`nss_private_handoff/results/merge_s5_m5_20261208/`.

Tests on all three branches merged together, 2026-12-08 (Mac), before the merge commit: the
suites above and `test_compile_once.py` all PASS (14 runs). Four galaxies at z 0.14, 2.1, 4.0
and 8.5 under `cosmos2020_counts_flat_below_completeness.toml`, one galaxy per process, give
the same fits as in the S5 and M5 test above (same iterations, log Z within 1.1e-13 nats,
percentiles within 4e-14 of the posterior width), with blackjax and with the asynchronous
strategy: compile-once changes nothing under an M5 prior, and S5's strategy works through the
new engine (same fits as blackjax, 2.4–2.7× fewer evaluations). One queue worker over seven fits
(those four, and UDS 1212906 under `leja20_flat_below_knee`, `leja20_flat_below_completeness`
and `production`): every fit equals its one-galaxy-per-process fit exactly (same iterations,
log Z and every percentile identical). The worker reused its compiled engine and its prior
draws' outputs for galaxies with the same prior and band list (0–1 compiles) and built a new
engine at each change of prior or band list. Logs are private:
`nss_private_handoff/results/merge_s2s3_s5_m5_20261208/` (`compare.txt`).

**Found 2026-12-07/08, open:** the stored draws of some fits leave out part of the posterior
(§4 item 4, §6 item 4b; Wren chose the fix, a weighted resample, being built by the S2+S3 thread); seed noise on a
two-solution galaxy larger than the quoted evidence error (§4 item 2, §6 item 4c); smaller
items (§4 item 5, §6 item 4d). **The Blanca restart test has not passed on the code as
merged** (§6 item 22): the newer chaos monkey, written by another session for one fit per
process and not committed, has to be ported to queue workers first; owner since 2026-12-08:
a new thread, "NSS restart test on queue workers" (Wren, 2026-12-08; branch cut from `aebc1fc`).

**Next:** the restart-test thread ports the chaos monkey to queue workers (~half a day of agent
work), rehearses on the Mac and prepares the Blanca run on the merged code (~1–1.5 h on
bgpu-casa1) for Wren to start; the S2+S3 thread builds the dropped-posterior fix Wren chose,
the weighted resample (§6 item 4b), then its Blanca refit of the 368 affected Z1 fits, which she
starts; the S5 thread, after the merge commit, wires the asynchronous slice chains into the
fitter (§6 item 17); the M5 thread designs the stage-2 refits with the five priors Wren chose
(§6 item 6c); then the order of PRODUCTION_PLAN §6.

This repo is public. MINERVA catalogue ids are fine here (Wren, 2026-11-09). MINERVA
photometry and per-fit result files stay in the private handoff folder, which also has the
detailed per-galaxy numbers (`PRIVATE_STATUS.md`).

**Test set:** 9 MINERVA UDS galaxies (catalogue n3.0_v1.2):
- 1174326 (z≈0.44)
- 1113001 (z≈1.5)
- 1169924 (z≈1.5, no spec-z)
- 1212906 (z_spec 2.09)
- 1192179 (z≈2.3, dusty)
- 1198917 (z≈2.7)
- 1241601 (z≈2.9, second genuine low-z solution)
- 1197855 (z≈3.9)
- 1152437 (z≈6.1 EELG)

## 1. Goal and constraints

- **Goal:** fit every MINERVA galaxy with `use_phot = 1` on CU Blanca, accurately and fast, in
  three band sets (BB only, BB+MB, BB+MB+MIRI). Counted 2026-11-16 on the current UDS, COSMOS
  and EGS catalogues: 719,808 galaxies, and **1.63M fits for the three runs** (a galaxy whose
  band set does not change between runs is not refit); GOODS-N and perhaps GOODS-S come later
  (PRODUCTION_PLAN §1). Production gives each fit **exactly one core**, so every timing here
  is single-core.
- **Real galaxies out to z ≈ 11 are very important** (Wren, 2026-11-16): tests report z 7–9,
  9–11 and > 11 separately, and nothing is adopted that lowers the recovery of real z ≥ 9
  galaxies.
- **Photo-z target** (Wren, 2026-11-16): σ_NMAD and outlier fraction similar to eazy's, the
  two weighed at least equally (2026-11-24); individual redshifts are not expected to match a
  template code's.
- **Robustness comes before speed** (Wren): sampler settings are the smallest at which repeated
  seeds give the same answer. Slightly longer fits are fine; untrustworthy fits are not.
- **What "fast" means:** every minute per fit is ~8.3k core-hours per 500k fits, so ~27k
  core-hours over the 1.63M production fits.

## 2. Two paths

| | A. dynesty + Parrot | B. NSS + E-FSPS |
|---|---|---|
| Model | production Prospector-beta model, Parrot emulator, 18 free parameters, AGN pinned off | efsps-photfit model (Joel Leja), E-FSPS emulator (w256), Prospector-beta priors (z, mass and dust-emission priors matched to production since 2026-11-13, §6 item 6b), 26 free parameters, AGN free |
| Sampler | dynesty (rwalk, multi-ellipsoid) | blackjax nested slice sampling (NSS), pure JAX |
| Where | `prospector_minerva`, branch `speedup-dynesty` (pushed, 6c08ce9); production is `dev_curc` | `prospector_minerva`, branch `nss-efsps`, folder `nss/` |
| Status | exact speed-ups done; robustness at production settings is poor | main effort; redshift discovery and convergence solved on the test sets (§4); photo-z on the Z1 benchmark 10.3% outliers (σ_NMAD 0.0166) against eazy's 6.7% (0.0137), the gap entirely in multi-solution posteriors, with levers found by re-weighting that refits must confirm, all from stored draws that for 3.6% of the validation fits leave out more than 1% of the posterior (§6 items 6c, 4b); the prior file built and committed 2026-12-07 (§6 item 21), with M5's mass and redshift options merged 2026-12-08; running at scale built 2026-12-07 and passed two Blanca runs of 100 elements the same day, the second with production-length fits; the restart test on the merged code next (§6 item 22); S5 (lockstep waste) measured, merged and adopted 2026-12-08, not yet wired into the fitter (§6 item 17); S2+S3 (compile once per worker process, 0.83 of the old time per fit, same results) merged 2026-12-08 (§6 item 10); the rest of production engineering open (PRODUCTION_PLAN) |

**These are different models.** Path B would produce a new catalogue, not a faster copy of the
production one. So the cost comparison below is between pipelines, not a like-for-like speed-up.

## 3. Cost per fit and per 500k fits (one Blanca core)

The "per 500k fits" column is a yardstick for comparing pipelines, kept from when 500k was
the expected size; production is 1.63M fits (§1), 3.3× these numbers.

| Pipeline | Per fit | Core-hours per 500k fits | Robustness on the 9 test galaxies |
|---|---|---|---|
| A, production code (`dev_curc`) | ~60–90 min (Wren's figure: 1–1.5 h) | ~600k core-h | runs lock onto different solutions; 1192179 (dusty, z≈2.3) is at the wrong z in most runs |
| A, speed-up branch, nlive 1600 | 4–6× cheaper per call (identical outputs); ~20–55 min | ~250k | same problems |
| A, speed-up branch, nlive 3200 | ~60–90 min | ~600k | better; 1192179 is still wrong in ~35% |
| B, exact mass prior, 52 inner steps | ~64 min | — | — |
| B, tabulated prior, 52 steps | 8 min | ~70k | not converged |
| B, tabulated, 130 steps | 24 min | ~200k | 1152437 (z≈6) is at the wrong z in 45% of runs |
| B, tabulated, 130 steps, 10⁶ prior start | ~19 min (estimated) | ~160k | all 9 at the right z in every run; medians move ~0.2 posterior half-widths between seeds |
| **B, tabulated, 10⁶ prior start, mass integrated out, 32 steps (current default, 2026-11-11)** | **4.7 min on EPYC 9354, 6.9 on Gold 5418Y (fast types only)** | **~40–60k** | 21 galaxies (12 with several redshift solutions): every seed finds every solution; median R̂ 1.004 (worst parameter 1.008); weight std ≤ 0.10 in 10 of 11 multi-solution galaxies; per-seed posteriors and SFHs agree by eye (§4) |

- Path B timings are medians over Blanca CPU types: 26–48 ms per (iteration × inner step);
  EPYC 9354 is fastest at ~24, Gold 6130 and E5-2680 v4 slowest at ~51–58.
- **The prior-start row is an estimate.** Its raw median (23.4 min) equals the standard start's
  (23.9 min), because its jobs happened to land on slower CPUs. The ~0.8× comes from 20–30%
  fewer iterations at an unchanged cost per step on the one shared CPU type (EPYC 9354, +5%).
  A matched run on the dedicated node bgpu-casa1 would measure it directly.
- **Production estimate (2026-11-16):** the weekend run of 1616 fits on all allowed CPU types
  had a median of 8.2 min per fit, slower than the fast-type row above because 39% of its fits
  ran on Gold 6230 nodes at 1.98× (§6 item 6b). At that median the 1.63M production fits cost
  ~220k core-hours (~135k at the fast types' ~5 min). Preemptable jobs are capped at 2,000
  cores per user: ~14,000 fits per hour, ~5 days of continuous full-cap running.
- **Fixed cost per fit (measured 2026-12-07 on the second Blanca run, job 30166511, 2,000
  production-length fits; §6 item 10):** 174 s of a 477 s median fit, 36% (compile 40 s,
  prior start 89 s, everything else outside sampling 48 s). That is more than the ~58–70 s
  (13–15%) estimated from the 2026-11-16 logs. S2+S3 (merged 2026-12-08, §6 item 10) cuts it:
  0.83 of the old process time per fit on EPYC 9354 (114 paired fits, jobs 30186452/30186453;
  about 0.79, ~290 s, and a fixed share of about 17% expected at production's 10 fits per
  worker, an estimate). The production estimate above has not been rescaled for it.
- **Interruptions on the preemptable QoS (used to choose S2+S3's layout, §6 item 10):** from
  every task-list `.out` we have (Z1 with and without MIRI, the weekend run, both load tests),
  88 interruptions in 1,540–1,810 element-hours, i.e. one per ~18–21 element-hours; the worst
  run, Z1 without MIRI, had one per 14–17. One interruption costs an element ~200 core-min (the
  fits in flight plus the finished ones not yet packed), ~0.9% of its core time; with queue
  workers a restart costs ~0.1% more. So interruptions do not limit how many fits a worker runs; load balance
  does, which is why S2+S3 uses queue workers. Script: private
  `results/s2s3_compile_once/preempt_stats2.py`.
- **S5 (§6 item 17; merged and adopted by Wren 2026-12-08, not yet wired into the fitter):** in
  the production layout S5 measured 1.65× less total core time for the same fits (before the
  compile-once change). Applied, it would bring the estimates above down by that factor (~220k
  → ~135k core-hours); none of them is rescaled for it yet.

## 4. Robustness: what's fixed, what isn't

**Fixed (on the 9-galaxy test set):**
- **Redshift discovery.** 1152437, the z≈6 EELG, lost its correct solution early in ~45% of
  runs. The
  cause was a volume bottleneck: the solution holds ~0.4% of the constrained prior volume for a
  while (≈4 of 1000 live points) and dies out by chance.
  - The 10⁶ prior start (draw 10⁶ prior points, delete the worst without replacement, start
    NSS from the best 1000) passes that point with ~10⁵ effective live points.
  - Result: 20/20 seeds right, against 11/20 before. No harm to the other 8 galaxies.
  - Toy tests confirm the evidence stays unbiased.

**Not fixed:**
1. **Single-solution repeatability.** At 130 inner steps, logZ scatter between seeds is
   1–5× its quoted error, and parameter medians move ~0.2 posterior half-widths (worst
   parameter ~0.35).
   - It improves with inner steps but hasn't plateaued by 260.
   - Acceptance criteria are now set (§5, 2026-11-09). Dynesty at nlive 3200 managed ~0.1–0.3
     half-widths (R̂ ≈ 1.005–1.04).
   - **Phase 1 (2026-11-09, `analyze_convergence.py` on the 1080 existing summaries,
     `sim_ideal_ns.py`; numbers on right-solution runs only, bimodal 1241601 left out, so lower
     than the 0.22 quoted above, which pooled everything):**
     - At the default (k=130, 1e6 start), the median parameter's S is 0.17 (R̂ 1.014). 43% of
       (galaxy, parameter) pairs pass R̂ < 1.01, and 13% are above the warning level. At
       k=260: 0.11, with 75% passing and no warnings.
     - **It depends on the galaxy, not the parameter.** In 1192179 (dust2 2.6), 1198917
       (fagn ≈ 1.3) and 1212906, nearly every parameter scatters (S ≈ 0.23–0.25; each run is
       worth ~25–30 independent draws, against Kish ESS ~7000). 1152437, 1169924 and 1197855
       pass easily (0.07–0.10).
     - **Broad parameters are not the problem:** S is unrelated to posterior/prior width
       (Spearman +0.01). But tails move more than medians: fagn has p50 0.08 and p84 0.48, and
       the SFR ratios have p84 ~0.35.
     - **Noise, not bias:** at k ≥ 130, single-run widths are within 2–3% of k=260, and
       significant mean shifts are at the chance rate. At k=52, runs are 9% too narrow.
     - **Floor:** a perfect sampler with these settings gives S 0.01–0.04 and R ≈ 1,
       including num_delete=100. All the excess comes from imperfect inner chains.
     - **logZ is a separate problem:** R is 2.4–6 even where parameters pass (1197855: S 0.10,
       R 6.0). R improves with a bigger prior start (4.0 → 3.0 at 1e7), which points to the
       early, multimodal-redshift phase. Phase 3's staged insertion-index test checks this.
     - **Redshift-solution weights, all runs kept:** only 1241601 has a second solution in this
       test set. There, the weight off the main solution is 0.10 ± 0.20 between seeds (range
       0–0.74) at the default, and doesn't settle with k. **Criterion (Wren, 2026-11-09): the
       std of a solution's weight across seeds ≤ 0.10** (0.05 is too strict).
     - **How common second solutions are** (`select_bimodal.py`, from the 7 redshift quantiles
       of the production catalogues; private outputs `bimodal_{cosmos,uds}.csv`):
       - COSMOS (212k galaxies): 39% one solution; a second solution of 0.1–2.3% / 2.3–16% /
         16–50% in 13% / 15% / 13%; 21% broad. UDS (216k): 33%, 11% / 16% / 16%, 25% broad.
       - It depends steeply on brightness: ~90–95% have one solution at F444W < 24, but only
         9–14% do above 28.
       - With a strong second solution and a known spec-z, the spec-z lies in the minority
         solution about half the time. So the weights matter.
       - **These undercount.** Production dynesty locks onto one solution: it puts 1241601
         at z ≈ 1.56 with no second solution, where NSS finds z 2.8 (spec-z 2.91) plus a real
         z ≈ 0.3 solution. Production and NSS are also different models.
     - **New test set: 12 COSMOS galaxies with a strong (16–50%) second solution in
       production** (`minerva_cosmos_bimodal12.fits`, private; ids in
       `bimodal_cosmos_test12.csv`). Rules (Wren): F444W S/N ≥ 3, use_phot = 1, ≥ 4 MINERVA
       medium bands. All have 9–11 medium bands and 20–24 usable bands, span z ≈ 0.3–6.4,
       and 5 have a spec-z. Numerics tests pass on two of them, and the runner works on
       COSMOS.
     - **COSMOS 20-seed results at the default** (jobs 29426142–53, fast nodes only;
       `analyze_rhat.py` with the new per-solution report, log `analyze_rhat_cosmos12.log`,
       private; caution, found 2026-12-07: its solution finder can merge two solutions when a
       small bump of draws sits between them, so solution weights from it may undercount
       two-solution galaxies, item 5 below):
       - **Several solutions under NSS too:** 10 of 12. The other 2 (2099068, 2088585) have
         one.
       - **Solution-weight criterion (std ≤ 0.10):**
         - passes in 5: 2273446 0.015, 2355389 0.007, 2200517 0.039, 2248619 0.061,
           2243320 0.088;
         - fails in 5: 2057694 0.11, 2276122 0.13, 2076167 0.13, 2137258 0.17,
           2329830 0.28 (0–100% between seeds).
       - **R̂ within the main solution:** below 1.01 for the median parameter in 4 (2355389,
         2248619, 2076167, 2088585), 1.013–1.03 in 6, and failing in 2329830 (1.048) and
         2099068 (1.06). The minority solutions are often worse (R̂ 1.03–1.13).
       - **Against spec-z:**
         - 2099068: NSS gets 2.20 against spec-z 2.10, with one solution (production had
           1.14/3.07).
         - 2276122: the spec-z solution (2.77) holds every run's best point but gets only
           34% of the weight. That's plausibly a volume effect.
         - **2076167: a discovery failure at high z.** The z ≈ 5.8 solution (spec-z 5.84)
           has the best log L (526.5 against 524.0), but 18 of 20 fits give it ≤ 1–2%.
           The 1e6 prior start isn't enough here.
         - 2137258 (spec-z 5.86) and 2355389 (spec-z 4.44): no fit finds a solution near
           the spec-z.
         - **z-window check** (one Mac run per galaxy, window around the spec-z; weight =
           P_window × Z_window against the free runs' Z, as in `combine_windows.py`; logs
           `zwindow_*.log`, private):
           - 2076167: best log L 526.5 at z 5.83 (the best anywhere); expected weight ≈ 5%.
           - 2137258: 595.7 at z 5.88, as good as the best the free runs found (595.1–595.8);
             expected weight ≈ 3%. It is never found, so this is a discovery miss, but a small
             one.
           - 2355389: 470.7 at z 4.41, worse than the free runs' 472.9; expected weight ≈ 0.1%.
             Our model disfavours the spec-z.
           - **So the high-z spec-z solutions fit as well or better, but under our priors they
             hold only a few % of the weight.** The prior mass at z 5.6–6.1 is only 4%, and
             more of parameter space fits well at low z. That's a model and prior question,
             not a convergence one. Production puts ≥16% (2137258) and >50% (2076167) at
             high z. The sampler problem is the per-run noise: 2076167 gets 0% in most runs
             but 57% in one, against an expected ~5%.
       - logZ R is again 2–7× in most of them.
     - **Phase 3 diagnostics (2026-11-09, `diagnose_nss.py`: an instrumented copy of
       blackjax's update strategy, validated on 26-d Gaussian and banana toys; MINERVA outputs
       in `results/diag/`, private):**
       - **The inner chains hardly move on real galaxies.** After 130 steps:
         - each new point keeps a correlation of 0.8–0.9 with its start point in *every*
           parameter (Gaussian toy: 0.01);
         - the distance travelled is 0.02–0.27 of an independent draw (toy: 0.99);
         - each slice step shrinks 4–5.5 times (toy: 1.6) and rarely expands.
         - This holds even for 1197855, which passes R̂. New points are near-clones of their
           start points, so k=130 buys far less than it costs.
       - **The cause is the logmass coordinate.** 96–100% of live points have u_logmass
         within 0.02 of 1, because galaxies sit in the high-mass tail of the mass-function
         prior. There, logmass grows like log(1−u): 0.3–0.5 dex per decade. Late in
         1197855's run, the whole mass posterior is a sliver 1−u ≈ 3e-5 to 1.2e-4. Mass
         correlates with nearly every parameter, so degeneracies that are roughly linear in
         θ become strongly curved in u, and every direction is blocked. The cube walls are
         not the cause: the likelihood stops the step first 79–85% of the time.
       - **Tested and rejected: a linear logmass coordinate** (`linear_mass.py`, with the
         mass-function prior as a log-density; the same prior, validated by
         `test_linear_mass.py`, all PASS). Chain memory at k=130 only went from 0.79–0.85 to
         0.75–0.80 (1197855), and not at all for 1192179. The squeezed u coordinate is not
         the main cause.
       - **The real thin direction is mass along the brightness ridge** (geometry tests on
         live points, log `geometry_1197855.log`, private):
         - The likelihood surface is smooth: 0–2 local maxima along fine line scans.
         - At fixed other parameters, the allowed logmass range is only 0.025–0.03 dex,
           against a live-point spread of 0.10–0.29 dex. Brightness = mass × L/M(age, dust,
           Z, z), so mass is pinned along a curved ridge.
         - Room to the likelihood contour along random covariance directions, bounds not
           counted (near / far; an ellipsoid gives ~0.4 / ~1.4):
           - mass kept: 0.16 / 0.56 (1197855) and 0.08 / 0.30 (1192179);
           - **mass optimized out: 0.85 / 1.97 and 0.45 / 1.60**, as roomy as an ellipsoid.
           - The remaining limit is mostly the parameter bounds (first in 82–88% of steps),
             which slice sampling handles.
         - A local 100-neighbour covariance only gives about 1.7× more room. Physical-θ
           coordinates without removing mass give none.
       - **Candidate fix: integrate mass out exactly, inside the likelihood.**
         L'(rest) = ∫ L(m, rest) p(m|z) p(logzsol|m) p(ratios|z,m) dm, then draw m from the
         same integrand for every posterior sample. This gives the same joint posterior and
         evidence, and every mass-dependent prior stays inside the integral.
         - logmass is not an emulator input (the net predicts flux per 1e10 Msun), so it
           costs one network call plus cheap arithmetic on a mass grid.
         - logzsol and the SFH ratios are then sampled in physical units, their conditional
           priors as densities.
         - The ratio prior clips at ±4: 0.2–0.5% of each ratio's prior sits on the bound.
           That stays exact if the sampler moves the *unclipped* ratio
           y = expected(z,m) + t-offset, with its truncated-t density inside the integral and
           clip(y, −4, 4) passed to the emulator.
         - **Built (2026-11-10): `mass_marginal.py`, tests in `test_mass_marginal.py` (PASS
           on 1197855 and 1192179).**
           - Same theta from the same prior draw to 4e-16. The SFH ratios differ by 3.6e-6,
             which is the expected-ratio table: E_j(s) on the shifted age
             s = log10 age(z) + delta_t_dex(m), ≤ 3.5e-6 dex from the current chain;
             approved by Wren.
           - The metallicity and ratio-offset densities match their inverse CDFs.
           - Mass integral: analytic peak (the flux is linear in 10^m), 41 points over
             ±8σ, Newton-shifted for the prior's slope. Accurate to ≤ 4e-4 nats at real live
             points and ≤ 6e-3 at prior draws within 1000 nats of the best.
           - Where the mass prior at the likelihood peak is < e^-100 of its maximum (deep
             mass-function tail), errors reach several nats; no real posterior affected. For
             faint galaxies (total S/N ≲ 5) the integral missed most of its mass; fixed
             2026-11-13. Both in §6, item A1.
           - Cost ≈ 3× the standard likelihood per call (Mac, multi-threaded; one core still
             to measure).
         - **Mixing with mass integrated out** (diagnose_nss.py --mass-coord marginal; k=130):
           - **Memory of the start after 130 steps: 0.27–0.50 (1197855) and 0.26–0.54
             (1192179), against 0.79–0.91 in the standard 26-d runs.**
           - Distance travelled 0.40–0.50 of an independent draw (was 0.06–0.27).
           - 2.4–2.6 shrinks per slice (was 3.4–5.5).
           - Insertion index uniform; no stuck chains.
           - **Memory after only 32 steps (0.57–0.83) ≈ the standard sampler after 130.**
           - **30–45% fewer iterations** (116 vs 201; 148 vs 212), because the mass
             information no longer has to be compressed through.
           - Rough cost per fit ∝ k × iterations × cost per call: at about the standard
             sampler's mixing, k ≈ 32–40 → (40 × 0.6 × 3) / 130 ≈ 0.55 of today's cost. At
             equal cost (k ≈ 70), much better mixing. To be measured on one core.
           - What's left: the prior-dominated parameters (dust emission, gas, AGN) keep ~0.5
             memory at 130 and decay slower than the SFH ratios. Steps are now mostly
             limited by the parameter bounds.
           - **In the runner (2026-11-10):** `nss_jax.py --mass-coord marginal`, and
             `MASSCOORD=marginal` in `fullfit_layout.sbatch` (output directories end `_mm`).
             Mass is drawn back for every posterior sample. A full Mac fit of 1197855 at k=52
             agrees with the 20 standard seeds:
             - logZ 537.61, against 536.92 ± 0.78 (k=130) and 536.87 ± 0.55 (k=260);
             - medians and 16/84% within about one seed-scatter for z, mass, Z, dust2 and SFH;
             - 114 iterations, against 212 standard.
           - **Blanca test (submitted 2026-11-10, bundle md5 39d3ad8e…):** 9 UDS + 12 COSMOS
             galaxies × k = 32, 52, 78 × 20 seeds, 1e6 prior start, fast nodes only. Judge on
             R̂ (all fits and per solution), solution weights, logZ against the standard runs,
             and one-core wall time per fit. The job script now calls the env's python
             directly instead of `module load anaconda`.
           - **Blanca results (2026-11-10; `compare_massmarg.py`, log
             `compare_massmarg.log`, private): 21 galaxies × k = 32/52/78 × 20 seeds,
             against standard k=130 (1e6 start).** 1152437 k=52 has 18 seeds: two were
             killed when the job ran out of memory (rerun later and merged; see the k = 16 and 25
             check below).

             | median over galaxies [worst] | standard k=130 | marg k=32 | marg k=52 | marg k=78 |
             |---|---|---|---|---|
             | R̂, median parameter | 1.013 [1.179] | 1.004 [1.013] | 1.002 [1.009] | 1.001 [1.007] |
             | R̂, worst parameter | 1.031 [1.338] | 1.008 [1.029] | 1.004 [1.017] | 1.003 [1.011] |
             | solution-weight std (multi-solution galaxies) | 0.113 [0.28] | 0.037 [0.12] | 0.021 [0.10] | 0.018 [0.08] |
             | share with weight std ≤ 0.10 | 45% | 91% | 92% | 100% |
             | logZ R (scatter / quoted) | 3.2 [10.7] | 1.8 [3.4] | 1.3 [3.0] | 1.5 [2.7] |
             | iterations | 164 | 116 | 116 | 116 |
             | cost per fit vs standard (same galaxy and CPU) | 1 | 0.52 | 0.73 | 1.03 |

           - Hardest galaxies: 1241601's weight std goes 0.22 → 0.02 at k=52, R̂ 1.34 → 1.008;
             2329830's goes 0.28 → 0.07. The worst at k=52 is 2137258 (weight std 0.10, R̂
             1.017).
           - **k=32 vs k=52, per parameter** (all 26 parameters, R̂ ≥ 1.01 counted; "shift" =
             std of the 20 run means / pooled posterior std; the ideal-sampler floor is
             ~0.03):

             | | k=32 | k=52 | k=78 |
             |---|---|---|---|
             | galaxies with any R̂ ≥ 1.01 / ≥ 1.02 | 6 / 3 | 3 / 0 | 2 / 0 |
             | parameter–galaxy pairs ≥ 1.01 | 42 | 11 | 3 |
             | worst shift, median galaxy [worst] | 0.14 [0.27] | 0.11 [0.21] | 0.09 [0.19] |

             - k=32: 1198917, 1212906, 1241601, 2099068, 2137258 and 2273446. Mostly
               logmass and logsfr_ratios_1/2 (also dust2, logzsol), so not only the broad dust
               parameters. Worst: 2273446 logmass 1.029 (shift 0.27), 1198917
               logsfr_ratios_1 1.027.
             - k=52: 1212906 (logsfr_ratios_1 1.011), 2273446 (logmass 1.012), 2137258 (9
               parameters, worst logzsol 1.017).
             - Paired wall time on EPYC 9354: k=32 costs 0.66–0.70 of k=52 in all 16
               galaxies with both on that CPU type, so a third less, not the 32/52 = 0.62 of
               the step count.
             - **Per-seed posteriors** (`plot_k_compare.py`; PDF in the private
               `logs/k_compare/`): p(z), the SFH of each redshift solution, and histograms
               of every other parameter, per seed and setting. Every seed finds every
               solution at all three k. The R̂ exceedances at k=32 don't show up as visibly
               different posteriors: e.g. 1198917 (logsfr_ratios_1 R̂ 1.027 at k=32) has
               per-seed median SFHs inside the pooled 16–84% at every k. Weights in 2137258
               (std over seeds): z≈0.81 0.69±0.12 / 0.71±0.10 / 0.69±0.08 at k=32/52/78.
             - **Scaling with k** (scratch fit over the 21 galaxies, k = 32/52/78):
               - Seed scatter of run medians (in posterior half-widths) falls as ~k^−0.5, so
                 its variance goes as 1/k. Median galaxy, median parameter: 0.080 / 0.063 /
                 0.052.
               - Cost per fit ∝ k + 8.6. A fixed overhead worth ~9 steps fits the paired
                 ratios (32→52: 0.67 predicted and measured; 52→78: 1.43 predicted, 1.41
                 measured). Iterations are constant (median 116) across k.
               - Weight std falls only weakly (median slope −0.12): mostly the floor set by
                 the finite number of draws. Worst galaxy (2137258) ~k^−0.5.
             - **A principled k** (proposed, untested below 32):
               - Sampler scatter s inflates the effective error bar by √(1+s²): s = 0.14
                 adds 1%, s = 0.2 adds 2%. Pick the tolerance, then
                 k_min = k_ref (s_ref / s_tol)².
               - PolyChord's guidance for the same kind of sampler (slice steps along random
                 directions): ~d repeats for posteriors, ~5d for evidences. d = 25 once mass
                 is integrated out. Below ~d, a chain can't have moved along every
                 direction, so the k^−0.5 law shouldn't be trusted there.
               - Both point to k ≈ 25: the extrapolated scatter is ~0.09 for the median
                 galaxy and ~0.2 for the worst. Cost ≈ 0.83 of k=32. Needs a Blanca check
                 before adoption.
             - **Blanca check at k = 16 and 25 (2026-11-11; logs
               `compare_massmarg_k16_78.log`, `k_scaling_k16_78.log`; plots
               `k_compare/k16_k25_k32_k52_params.pdf`, all private).** Same 21 galaxies × 20
               seeds. The seed-17/18 rerun is merged, so 1152437 k=52 now has 20 seeds.

               | | k=16 | k=25 | k=32 | k=52 | k=78 |
               |---|---|---|---|---|---|
               | galaxies with any R̂ ≥ 1.01 / ≥ 1.02 / ≥ 1.05 | 12 / 7 / 2 | 8 / 5 / 0 | 6 / 3 / 0 | 3 / 0 / 0 | 2 / 0 / 0 |
               | worst R̂ [galaxy] | 1.075 [1152437] | 1.037 [2273446] | 1.029 | 1.017 | 1.011 |
               | scatter of run means / posterior std, median galaxy (median param) | 0.116 | 0.097 | 0.089 | 0.066 | 0.056 |
               | same, worst param: median galaxy [worst galaxy] | 0.18 [0.38] | 0.15 [0.39] | 0.14 [0.27] | 0.11 [0.22] | 0.09 [0.19] |
               | weight std, median [worst] | 0.042 [0.14] | 0.038 [0.11] | 0.037 [0.12] | 0.032 [0.10] | 0.028 [0.08] |
               | logZ R, median | 2.1 | 1.8 | 1.8 | 1.3 | 1.5 |
               | paired cost vs k=32 (EPYC 9354) | 0.63 | 0.83 | 1 | 1.51 | 2.14 |
               | model (k+8.6)/40.6 | 0.61 | 0.83 | 1 | 1.49 | 2.13 |

               - The cost model holds. The 1/√k law holds for the median galaxy down to k=16:
                 0.097 measured at k=25, 0.098 predicted from k ≥ 32.
               - The tail breaks below ~d, as expected. At k=25 the worst galaxy's scatter is
                 0.39, against ~0.30 extrapolated from k=32. At k=16, 7 galaxies reach R̂ ≥ 1.02.
               - Visible in the plots:
                 - k=16: 1198917's dust2, logmass and nebular parameters scatter between
                   seeds.
                 - k=25: one seed of 2273446 puts extra weight in a low-mass tail (logmass
                   7.8–8.5); a milder version appears at k=32.
                 - SFHs agree at every k, including k=16.
               - Peak RSS per fit is median 1.7 GB, max 2.3 GB, at every k. The update_info fix
                 didn't change the peak; something else sets it, probably the prior start.
                 `fullfit_layout.sbatch` now asks for `--mem=48G` (20 fits; 30G ran out).
           - **logZ:** within the standard runs' own scatter for most galaxies. In 1192179,
             1197855, 1241601 and 2276122 the mass-marginal value is 0.15–0.6 nats higher
             (2.2–2.7 SE). For 1192179 and 1241601, standard k=260 moves toward it, so the
             poorly mixed standard runs probably sit low. Not proven; a high-precision
             reference would settle it.
           - Absolute one-core time on EPYC 9354 (20-fit layout): standard k=130 ~7 min,
             marg k=52 ~7 min, marg k=32 ~4.7 min. These medians mix galaxies; use the paired
             ratios above. Slow CPU types were not tested.
           - The memory fix in nss_jax.py (no longer storing the slice brackets) was not yet
             in these runs. Results are bit-identical with it.
           - A bug found and fixed on the way: the diagnostic runner drew prior points in 25
             instead of 26 dimensions, JAX clamped the index, and two parameters were
             identical (singular covariance). `x_from_u` now refuses wrong-length input.
       - **What sets the weights between high- and low-z solutions** (`evidence_budget.py` on
         windowed fits of 2076167, 2137258 and 2248619; log `evidence_budget.log`, private).
         log(weight_high / weight_low) splits into a z-prior term, a fit term <log L>, a
         prior-volume cost per parameter, and a correlation term:
         - **The z ≈ 6 solution always fits better:** <log L> +1.7 to +3.6.
         - **It always pays more prior volume:** −3.7 to −5.4 nats, and loses overall
           (weights 2–17%).
         - **Mass is the largest single term: +1.4 to +2.9 nats.** The z ≈ 6 solutions have
           logM 9.0–9.7, at or above the 97.5th percentile of the z ≈ 6 mass-function prior
           (median 7.44). The mean log prior density is −2.7 to −4.6, against −1.0 to −1.5 for
           the low-z solutions, which also have broader mass posteriors.
         - Next: dust2 (+1.1 to +1.6), because the high-z solution needs dust tightly near
           zero while the dusty low-z interloper fits over a broad dust range. Then the p(z)
           prior (−0.8 to −0.9 nats; 4% of the prior mass at z 5.6–6.1), then
           delta_gas_logqion (+0.6), logsfr_ratios_1 and dust_index.
         - 2076167's low-z solution uses an AGN (fagn ≈ 0.85, costing 1.45 nats): the free-AGN
           low-z interloper again.
         - **So the place to look is the high-z mass-function prior** (Tacchella+18 at
           z ≥ 4: fixed Schechter parameters, no uncertainties, pre-JWST). Even a modest
           10⁹ M☉ galaxy at z ≈ 6 (2137258; EAZY ≈ 9.2) sits at its 97.5th percentile. This
           is *not* a detection problem: selection depends only on the observed fluxes, which
           every solution reproduces, so it cancels in a single galaxy's posterior. The
           question is whether the prior's relative abundance of z ≈ 6 galaxies and low-z
           interlopers is right. Production uses the same Prospector-beta prior, so the
           production/NSS difference in weights is more likely dynesty locking onto one
           solution. Proposal: §6, item 6.
       - **Solution weights (1241601):** chains cross between redshift solutions 4–13% of the
         time early on, then 0–1% after about iteration 60. From then until the losing
         solutions die out (by about iteration 90), each solution's live-point count drifts
         at random. With near-clone new points it drifts in clumps. This confirms the
         mechanism behind the weight scatter. **Wren (2026-11-09): most real
       galaxies probably have more than one solution, so they can't be left out.** So the test set
       (1 bimodal galaxy in 9) is unrepresentative. Solution-weight scatter is a main
       criterion, not a side issue. This reopens the clustering decision of 2026-11-09:
       PolyChord-style allocation of new points by cluster volume is the known fix.
     - **Rank-normalized R̂** (`analyze_rhat.py` on all 54 runs' `draws.npz`, every fit kept;
       log `analyze_rhat.log`, private). It agrees with the median-scatter numbers
       (R̂ ≈ √(1+S²)). Per galaxy, median / worst parameter:
       - At the default (k=130, 1e6 start):
         - at or just over the threshold: 1152437 1.002/1.010, 1169924 1.004/1.011,
           1197855 1.004/1.011;
         - about half the parameters pass: 1174326 1.010/1.032, 1113001 1.011/1.031;
         - fail: 1212906 1.025/1.042, 1198917 1.026/1.154, 1192179 1.034/1.106 (46% of its
           parameters above the 1.04 warning level);
         - 1241601 1.18/1.34, with solution weights 0.87 ± 0.22 (criterion ≤ 0.10).
       - At k=260 (standard start), every single-solution galaxy has median ≤ 1.009 and worst
         ≤ 1.034, with no warnings. 1241601 is still at 1.12 (weights ± 0.21).
       - **1241601 has three solutions:** z ≈ 2.8 (spec-z 2.91), 0.31, and 1.58 (where
         production puts it). Inside the z ≈ 2.8 solution, R̂ is still 1.05–1.43, because
         fits split weight differently between z ≈ 2.7 and 2.88. So multimodality also
         happens on scales smaller than the ±0.3(1+z) window, and R̂ within the main solution
         catches it.
2. **Two genuine redshift solutions get inconsistent weights.** 1241601 (z≈2.9) has a second,
   real low-z solution (z≈0.3), and runs weight the two anywhere from 10% to 90%. After two solutions
   separate, each new point is grown from a point in its own solution, so the split of live
   points between them drifts at random.
   - PolyChord-style allocation by cluster volume is the known fix.
   - More live points also help.
   - **Seed noise larger than the quoted error (found 2026-12-08, one galaxy so far; §6 item
     4c).** COSMOS 2264892 (z_spec 6.88, solutions near z 6.7 and 9.5): over five production
     seeds the share of the posterior on the correct solution ranged 0.47–0.70, and log Z
     differed by up to 0.6 between seeds against a quoted error of 0.08. These fits dropped none
     of the posterior, so this is separate from item 4. Two of the five seeds ran on Blanca,
     three on the Mac. It bears on the acceptance criteria (§5), where solution-weight scatter
     between seeds is a main criterion. No owner yet.
3. **Hand-picked test sets.** Discovery and convergence were tested on 9, then 21, hard
   galaxies with the full non-MIRI band set; 1152437 needed a start of 10⁵–10⁶, and some of
   the production galaxies will need more. A representative two-seed sample and the BB-only
   and MIRI band sets are untested (§6 item 4; PRODUCTION_PLAN tasks R4, R5).
4. **Stored posterior draws can leave out part of the posterior (found 2026-12-07; §6 item
   4b; PRODUCTION_PLAN R8).** The fit starts from 10⁶ prior draws and keeps the positions of
   the best 1,000 (the live points) and of the next 10,000 (`--keep-discards`, default
   10,000). The other ~989,000 count in log Z, which is right, but their positions are thrown
   away, so the stored draws, percentiles, z50, p(z) and ESS are normalised over the kept
   points only. The code's comment says the dropped weight "must be negligible", but nothing
   checks it; each fit JSON records it (`prior_start.log10_weight_fraction_dropped_discards`)
   and nothing reads it. Of all 9,642 Z1 fits without MIRI, 368 (3.8%) drop more than 1% of
   the posterior, 128 (1.3%) more than 10%, 13 more than half. Not fixed.
5. **Smaller open findings (2026-12-07/08; §6 item 4d):**
   - blackjax itself is biased on a curved ("banana") 26-dimension toy at 32 inner steps:
     log Z +0.75 ± 0.08 nats; fine at 130 (S5's toy tests, `logs/test_lockstep_toys_k32.log`
     and `_k130.log`). Production uses 32. The real-galaxy convergence tests passed at 32
     (above), so this is a caution about the toy, not a measured failure on galaxies.
   - `analyze_rhat.find_solutions` compares only neighbouring peaks, so a small bump of draws
     between two redshift solutions makes it count them as one (UDS 1201575, solutions near
     z 8.5 and 11.1). Solution weights quoted here from that function may undercount
     two-solution galaxies. `lockstep_compare.py` has a fixed copy; `analyze_rhat.py` is not
     fixed yet.

## 5. Decisions made

| Date | Decision |
|---|---|
| 2026-10-08 | Tabulated mass prior adopted (≤4e-6 dex from exact; 5–10× faster fits). |
| 2026-10-09 | The emulator is always w256 (±2.5%); w64 is never used for real data. |
| 2026-10-09 | Full NSS runs in redshift windows: rejected (each window costs ~1 full fit). |
| 2026-11-09 | Clustering kernel set aside. It doesn't address the failures we have: the redshift losses happen before the live points form clusters, and single-solution fits have one cluster. |
| 2026-11-09 | 10⁶ prior start adopted as the default (`nss_jax.py --n-prior-start`; 0 = standard start). |
| 2026-11-11 | **Mass integrated out of the likelihood** (`mass_marginal.py`, `--mass-coord marginal`) adopted as the default. Mathematically the same prior, implemented differently; this is allowed when it speeds sampling (Wren). The only approximation, the tabulated expected SFH ratios, was approved ("you should tabulate it"). Mass is still in the model: it sets the SFH-ratio and metallicity priors and enters the redshift prior, and is drawn back for every posterior sample. |
| 2026-11-11 | **Soft-ceiling dust2 prior, mass only, adopted as the NSS default** (Wren): today's flat dust2 prior below a ceiling of A_V = 1 mag at log M < 8, rising to 4 (no change) at log M 9; σ 0.2 penalty above. Only removes the low-z dusty-dwarf trap; no measurable effect on 35 non-trap test galaxies (§6 item 5b). |
| 2026-11-11 | **32 inner steps** as the default for mass-marginal NSS (Wren). 20-seed Blanca tests at 16/25/32/52/78 on 21 galaxies: 32 is the smallest setting where the hard galaxies still follow the 1/√k scatter law; 25 is 17% cheaper with a worse tail, 16 breaks (R̂ up to 1.075). The strict "R̂ < 1.01 for every parameter" is missed in 6 of 21 galaxies (worst 1.029), but per-seed posteriors and SFHs agree by eye, the standard Wren applies. `nss_jax.py` and `fullfit_layout.sbatch` defaults are now n_live 1000, num_delete 100, 32 steps, tabulated prior, mass integrated out. |
| 2026-11-11 | Results come back from Blanca by `rsync` pulled from the Mac, never `tar czf` on the login node. |
| 2026-11-16 | **Dust ceiling gets a low-mass node** (Wren; §6 items 5b, 6b): A_V 0.5 (dust2 0.46) at log M ≤ 7, linear to A_V 1 at 8, then to no ceiling at 9 as before. Closes the dwarf trap that the 10⁶ floor reopened (reweighting: z > 5.5 majority at z < 1 17 → 11, no low-z collateral). The n(z) / high-z taper results are recorded in item 6b but NOT implemented: a bigger test comes first (Wren). |
| 2026-11-13 | **z, mass and dust-emission priors matched to production** (Wren; §6 item 6b): z uniform (was efsps's n(z)), Leja+20-only mass function, `const_phi=True` (was Leja+20 → Tacchella+18), mass floor 10⁶ (was 10⁷), q_PAH / U_min / γ truncated normals as in production (were uniform / log-uniform). Implemented and tested here; re-validated on Blanca in the weekend run of 2026-11-13 (§6 item 6b). The fagn prior flat1_s025 stays and becomes the production default too (Ikki's `dev_curc` AGN prior was a test). |
| 2026-11-09 | Convergence acceptance (single-solution galaxies, 20 seeds, judged on the median over galaxies; the worst galaxy is a warning, since 20 seeds measure scatter to ~16%). **Parameters:** Gelman–Rubin R̂ < 1.01 for every parameter (Vehtari+2021), i.e. median scatter between seeds ≤ 0.14 posterior half-widths, since R̂ ≈ √(1+S²). A parameter above 2× that threshold (S > 0.28) is a warning. Use rank-normalized R̂ where draws exist, so broad, skewed or edge-piled posteriors (dust2, dust_index) are judged fairly. **Width:** one run's 16–84 width within 10% of a reference posterior (long run or NUTS, not the pooled seeds). **logZ:** seed scatter ≤ 1.5× quoted to start, ideally lower (implementation error well below statistical); otherwise inflate the quoted error by the measured factor. **Plus:** no catastrophic failures (wrong-z or wrong-solution runs). Goal: generally quite good with no big obvious failure modes, not perfect. |
| 2026-11-16 | **Production decisions** (Wren; full text in PRODUCTION_PLAN §3). Selection: everything with `use_phot = 1`. Three runs: BB only (HST + JWST wide + F410M), BB+MB (every other NIRCam medium band), BB+MB+MIRI (mophongo fluxes, error never below the aperture catalogue's for now); unchanged band sets are not refit, but every band-set catalogue is complete on its own. Photo-z target: statistics similar to eazy's, no eazy-agreement flag or hybrid redshift. Real z ≥ 9 galaxies must not lose recovery, so the redshift taper of §6 item 6b is not a candidate as tested. Stored products must allow prior re-weighting. Speed work approved: many galaxies per process, float32 network if it gains on one core, a time-boxed lockstep prototype. Joel retrains the emulator (mixture training draws) before production. Results go on `/scratch/alpine`, finished shards to `/pl/active/suess-minerva/`, nothing under `/projects`. |
| 2026-11-23 | **Fits write node-local and each element packs into one file on `/scratch`** (Wren, after the Z1 runs; PRODUCTION_PLAN §4.3, O3): losing up to ~10 min of finished work per requeue is acceptable if postprocessing and total time drop substantially. Built 2026-12-07 (§6 item 22); two Blanca runs of 100 elements the same day passed, the second with production-length fits. |
| 2026-11-23 | **Prior-file format** (Wren; PRODUCTION_PLAN D8, §4.6): grouped by physics, physical units (the A_V cap in magnitudes), node vectors, no jargon, redshift fixed or free in the file. Built that way (committed 2026-12-07; §6 item 21). D8 itself (TOML, the top-hat's form, the free `afe` range, the flags removed) was confirmed by Wren as built on 2026-12-07; adopting the top-hat or a free `afe` follows M4's report. |
| 2026-11-24 | **Photo-z validation sample** (Wren): the clean Z1 sample restricted to galaxies with ≥ 2 valid ACS bands and ≥ 6 valid medium bands (8,384 of 9,436). **σ_NMAD is reported and weighed with the outlier fraction in every comparison, at least equally.** |
| 2026-12-07 | **When a code change gives "the same" results** (Wren; PRODUCTION_PLAN D9): meaningfully the same, not identical bit for bit. Limits: prior transform, parameters to 1 part in 10¹⁰; log-likelihood within 1e-8 nats; a full fit at the same seed, logZ within 0.01 nats and every percentile within 1% of its posterior width. These may be too strict: a result that misses a limit narrowly goes to Wren, not straight to "fail". Earlier measurements recorded as bitwise equal stay as recorded. |
| 2026-12-07 | **Order of work** (Wren agreed to PRODUCTION_PLAN §6): running at scale first, then the photo-z refits, then the rest. **Runs use up to the 2,000 preemptable cores at once.** |
| 2026-12-07 | **Test on Blanca before committing** (Wren): a bundle does not need a commit, and every fit records the commit it was built on plus the modified files. So the scale work, the load test's three fixes, `check_setup.py` and the document updates stayed uncommitted until both Blanca runs had passed; both did, and the work was committed the same day (the commit after `ddb1a2b`, 'Run at scale'). |
| 2026-12-07 | **Job memory 40 GB** (Wren, after the load test, §6 item 22): measured on Blanca, a spectra process peaks at 2.8 GB median, 3.2 max (2.5 had been assumed), a fit at 1.40 median, 1.57 max (1.37 assumed); worst case on paper 4 × 3.2 + 16 × 1.57 = 37.8 GB against the 32 GB requested (nothing was killed). `tasklist_layout.sbatch` and `fullfit_layout.sbatch` now ask for 40 GB; at most 4 spectra at once stays. Each element prints the peak memory Slurm charged it: in the second Blanca run (job 30166511, production-length fits) 26.6 GB median, 28.6 max. With queue workers (S2+S3, merged 2026-12-08; §6 item 10) the job peak with spectra was 30.1 and 31.9 GB (job 30186455, two elements of 20 fits at once, EPYC 9354); 40 GB stays. |
| 2026-12-07 | **Tests before commits on every branch** (Wren): each thread's branch is tested, on Blanca where the task needs it, before it is committed; then a status report and her go-ahead. S5, M5 and S2+S3 were committed that way and merged on 2026-12-08. |
| 2026-12-07 | **The dropped-posterior fix (§4 item 4, §6 item 4b) goes to the S2+S3 thread** (Wren): a separate change with its own tests and commit, after S2+S3's compile-once Blanca runs pass. It changes results, so it lands before the validation gate and before the photo-z confirmation refits are judged (PRODUCTION_PLAN R8). S2+S3's Blanca runs passed and S2+S3 is merged (2026-12-08), so R8 is that thread's next change. |
| 2026-12-07 | **Compile once per process as queue workers** (Wren's choice of layout for S2+S3, §6 item 10): each worker process takes fits one after another from a queue, at most `WORKER_FITS` (10); each fit keeps its own files, log, status, time guard and exit code. Committed (`aebc1fc`) and merged 2026-12-08. |
| 2026-12-08 | **S5 adopted** (Wren): the asynchronous slice chains (§6 item 17) become the fitter's sampler. Not yet done: wiring them into `nss_jax.py` / `fit_engine.py` and a Blanca run inside queue workers (the S5 thread, after the merge commit); then they become the production default. |
| 2026-12-08 | **The restart test on queue workers goes to a new thread** (Wren), "NSS restart test on queue workers" (branch cut from `aebc1fc`): it ports the step-2 session's restart-test edits to queue workers, rehearses on the Mac and prepares the Blanca run for her to start (§6 item 22). The S2+S3 thread works on the dropped-posterior fix (§6 item 4b). **S5, M5 and S2+S3 go into `nss-efsps` in one merge commit**, after the tests on the merged code pass. |
| 2026-12-08 | **R8's fix: the weighted resample** (Wren), chosen from four options the S2+S3 thread presented (a weighted resample; keeping 100k–200k draws; keeping all 10⁶, ruled out at 2.1× the time and ~10 GB per fit on the Mac; a flag only): of the prior-start draws whose positions are not stored, 10,000 are picked at random with probability proportional to their share of the posterior and added to the stored set; they are rebuilt from the fit's seed, so no likelihood is computed again, and log Z and the sampling are unchanged. With it, a warning when more than 1% of the posterior is still left out, and the guard that refuses `--mass-prior exact` for priors whose mass prior is already a table. Tested with a Blanca refit of the 368 Z1 fits without MIRI that leave out more than 1% (§6 item 4b). |
| 2026-12-08 | **Priors for the stage-2 refits** (Wren): production; Leja+20 flat below 10⁹; Leja+20 flat below the knee; Leja+20 × galaxy counts; uniform log M (`priors/tophat.toml`) (§6 item 6c). In her words, "we need to make sure that we have a set that spans redshift for testing these". |
| 2026-12-08 | **Prospector-β by re-weighting** (Wren): asked whether the stage-2 refits should use Leja+20 × galaxy counts or Prospector-β proper, she wrote "let's run both (but they're similar enough we can just reweight fits, right, not re-run?)". Stage 2 fits the five priors; Prospector-β proper differs from Leja+20 × galaxy counts only in the redshift prior and is obtained by re-weighting those fits, once the M5 thread has checked that this re-weighting can be trusted (§6 item 6c). |
| standing | One core per fit; robustness before speed; every test spans redshift, uses real galaxies and reports by z bin; never commit to Joel's or Emilie's repos (fork first). |

## 6. Outstanding items to get NSS into production

Convergence (the old item 1) is solved for now: with mass integrated out and 32 steps, the
21-galaxy tests meet the criteria in spirit (§4, §5); two cautions found since are open
(items 4c and 4d). What's left, grouped; within each group,
most important first. **The ordered task list, with done-criteria, gates and dates, is
PRODUCTION_PLAN §5–§6**; each item below names its task there where one exists, and this
section stays the record of what was measured.

**A. Correctness checks still open (before production)**

1. **Mass-integral accuracy in `mass_marginal.py`. FIXED 2026-11-13 for faint galaxies and
   for peaks below logM 7; the deep-tail aliasing stays (no posterior affected).** Summary:
   the integral was badly wrong for faint galaxies (total S/N ≲ 5; posterior logM shifted
   by up to 0.75 dex), fixed below at ~0–7% per row. The original A1 report was about points
   where the mass prior at the likelihood peak is below e^−100 of its maximum. Three causes
   there, all in `_fine()`:
   - *The fine grid aliases against the prior's kinks.* The tabulated mass prior is piecewise
     linear, with a kink every 0.01 dex. A uniform trapezoid is very accurate on a smooth peak
     but not across kinks, and the error grows with the prior's log slope at the peak. At 2000
     prior draws of 1197855: ≤ 6.6e-3 nats where log q at the peak is above −100, up to 0.32
     below that. 161 fine points give 0.04 and 401 give 2e-3; putting the prior's nodes into
     the grid makes it worse (0.49).
   - *The likelihood peak lies outside the prior's support.* When the Newton-shifted centre is
     below 7.0, the window is clipped to a sliver at the bound and the integral comes out up
     to 6 nats low. When the peak lies above where q ends (above 12.5, or where the high-mass
     prior underflows to zero or a ratio constraint ends q, at 9.7–12.5), the window sits
     where q = 0: −inf (32 of 2000 draws) or −17 nats. The true integral then comes from low
     masses, where the model flux is negligible, L is flat, and the rising mass function
     peaks L q at 7.0. All of these draws are more than 1000 nats below the best one.
   - *Very poor fits* (log L′ below about −500): the emulator variance grows with the
     amplitude, so the analytic peak is off by 8–12σ. Errors reach 20–37 nats at such
     draws of 1192179 and 1174326 (log L′ −1793 and −3637), all far below the best.
   - The 2.1e-2 nats in the dust-prior test (side note under item 5) is not a regression:
     section 4 of `test_dust_prior.py` lacks the tail cut that `test_mass_marginal.py` uses.
     The dust prior adds no error. The comment in `test_mass_marginal.py` that blames its own
     brute force for the tail errors is wrong.
   - **Real posteriors are not affected.** Tested on dust48 ('none', seed 0, 48 galaxies ×
     4000 draws):
     - Method: the draws were inverted to x, and the fast integral was compared with a
       converged reference at every risky draw (7698: within 0.01 dex of a bound, window at a
       bound, peak at the window edge) and at 200 random draws per galaxy. The posteriors were
       then reweighted by the difference.
     - Worst error: 1.9e-4 nats at random draws and 0.014 at risky ones.
     - Effect on the posteriors: |ΔlogZ| ≤ 8e-5, weight at z_ref and at z < 1 changes by
       ≤ 2e-5, logM median and 16th percentile by ≤ 5e-4 and 1.5e-3 dex.
     - No hidden failures: no window collapses (the narrowest at a floor draw is 0.03 dex),
       and no draws pile up at exactly 10^7 across all 576 dust48 fits (7 of 2.3M draws
       within 1e-5 dex of it, against ≈ 8 expected). The worst fit has χ² = 106, far from the
       poor-fit regime.
     - Not covered: specval and the dust-prior settings. The dust prior adds no integral
       error, so these should behave the same.
   - **What the fixes cost.** Fit time grows almost in proportion to the per-row cost: Mac fits
     of 1197855 with 41 / 161 / 401 fine points took 220 / 407 / 976 s, with the same logZ
     and z weights. So 161 points ≈ 1.85× a fit and 401 ≈ 4.4×. A window from the exact
     log(L q), which would fix all three causes, costs ~1.8–3.9× per row and still needs
     tuning. Log-linear interpolation of the prior costs nothing but changes the model.
   - **Edge guard with an analytic slope: IMPLEMENTED 2026-11-12 (committed in `9378612`)** in
     `mass_marginal.py` (`_fine()`, `EDGE_NATS = 12`). When the centre
     lies outside [7, 12.5], the window starts at the bound and spans 12 nats of log(L q).
     The slope comes from the closed form of d log L/dm, which matches a finite difference
     to 4e-8, plus the end-cell slope of log q from the coarse grid.
     - Every draw whose centre is inside [7, 12.5] is bit-identical to before.
     - Floor (7.0), at prior draws of 5 test galaxies (z 0.44–6.1) where L and L q both peak
       there: before, 3.5–6.8 nats low (median); now 0.007–0.010 nats, all of them.
     - Top (12.5): the prior there is at e^−400 and falls ~9 nats per 0.01-dex cell, so the
       aliasing (first cause) dominates. Median error 7.8 → 0.03 nats and points off by more
       than 1 nat 36 → 1 (1192179). The guard is better at 58 of 71 points there, but the
       worst gets worse (0.26 → 1.2 nats): its window is sometimes wider, so it aliases more.
     - Cost: +0.25% flops; the timing is within noise.
     - It does not fix the case where q ends below the likelihood peak (still −inf, far below
       the best).
     - Tests (logs `logs/test_*_lowsnr*.log`, run on the final code): `test_mass_marginal.py` PASS on 1174326,
       1212906, 1192179, 1197855 and 1152437. Its new section 3b compares the integral with a
       brute force refined toward both bounds, wherever L and L q both peak at a bound; the
       deep tail is reported, not tested, as in section 3. `test_dust_prior.py` (now with the
       tail cut) and `test_nss_priors.py` PASS; both need `PYTHONPATH=$EFSPS_PARENT`, since
       they import `photometry` before `nss_efsps`.
   - **Faint galaxies (total S/N ≲ 5): found 2026-11-12, FIXED 2026-11-13.** At fixed x, L(m) has a
     plateau at low mass, where the model flux is negligible, only ~(S/N)²/2 nats below its
     peak. The mass function rises toward low mass, so at low S/N most of ∫L q comes from
     7–9, while the fine window sits around the L peak and misses it. The integral then comes
     out low (this predates the guard; the old code is the same or worse).
     - Test: photometry of 1113001, 1197855 and 1174326 scaled to logM 12, errors inflated.
       Points drawn from the posterior, total S/N = sqrt(Σ f²/σ²) with the error floor:
       - S/N ≥ 7: ≤ 1e-3 nats, posterior logM unchanged.
       - S/N ≈ 5: a few points off by 10–66 nats.
       - S/N 2.2–3.7: median 0.8–3.3 nats off, max 8–73; posterior logM median shifted
         0.3–0.75 dex, 16th percentile up to 1.2 dex.
     - Why the tests never saw it: specval and dust48 all have total S/N ≥ 10.6 (1st
       percentile). The comparison catalogue goes down to S/N ≈ 3 (Wren).
     - **Fix (in `mass_marginal.py`):** the integral is now the fine window (41 masses around
       the L peak, as before) plus the rest of [7, 12.5] on the 111 coarse masses, ending at
       the window's own end values. q is already on the coarse masses (for log g). There the
       model flux is far from the peak, so the emulator-error term in the variance is dropped
       and log L = logl0 + A S_fy − A² S_ff / 2 (A = 10^(m−10) μ; S_fy, S_ff: two band sums
       `_fine` already computes; logl0 per galaxy): a few multiplies per mass. Exact as A → 0,
       where faint galaxies' integrals live. Each coarse cell is integrated as exp(linear in
       m), exact for a steep fall-off (needed for the first cell past an edge-guarded window,
       which spans only 12 nats; a plain trapezoid there added up to 0.03 nats) and the same
       as the trapezoid on the flat plateau. `sample_logmass` draws a cell from the window and
       the rest together.
       - Tests (`test_mass_marginal.py` section 3c; logs `logs/test_*_lowsnr*.log`): each test
         galaxy's errors inflated to total S/N 5 and 3, 100 points where that posterior lies.
         On 1174326, 1212906, 1192179, 1197855 and 1152437 (z 0.44–6.1): integral within
         1.6e-3 nats of a refined brute force (one point 6.7e-3); the window alone would be off
         by up to 3–37 nats, and at S/N 3 typically 30–80% of the integral lies outside it.
         Masses from `sample_logmass` against the brute-force distribution at fixed x: KS
         0.008–0.024 (4000 draws; 95% noise 0.021). All other sections unchanged and PASS;
         `test_dust_prior.py` and `test_nss_priors.py` PASS.
       - Low z (added 2026-11-13): PASS on 2204022 (COSMOS, z_spec 0.123, dwarf) and 1215494
         (UDS, z_spec 0.143, dusty), from the dust48 set. Faint at S/N 5 / 3: integral within
         1.2e-3 / 3.4e-3 nats, where the window alone would be off by up to 2–15 nats (at S/N
         3 a median 51% and 97% of the integral lies outside it); sampled masses KS
         0.007–0.022. 1215494 also has 36 peaks at the 12.5 bound outside the deep tail
         (≤ 6.7e-3 nats), a case the other galaxies don't reach.
       - Bright galaxies unchanged: a whole fit of 1197855 gives logZ 537.37 ± 0.08 and the same
         z weights as before, to 13 digits.
       - Cost: 0–7% per row against the previous code (8-process proxy: batch 100 114–118 vs
         111–119 µs; batch 20000 124–131 vs 116–121 µs).
       - Why a first, exact-L version cost 1.4–2.5×: per row, the emulator is ~30–45 µs and the
         per-mass work of the integral ~75 µs. The exact L at a mass loops over all 28 bands
         (a division and a log each), so L at 56–111 more masses doubled that work. Flop
         counts hid this: the emulator's matrix products are most of the flops but the
         cheapest per flop.
       - Side effect, deep tail only (reported, not tested): the very-poor-fit errors
         change, 37 → 9 nats on 1174326 and 20 → 22 on 1192179, far below the best fit.
     - Also fixed: the guard's window could start below 7.0 when the peak is above 12.5 and
       very broad (needs per-x width > ~0.34 dex, S/N ≈ 2); it is now clipped to [7, 12.5].
   - **Next:** none needed before production. Optionally, count clipped windows in the summary
     JSON, and check a few real faint galaxies from the comparison catalogue (S/N ~3) once
     they're fit. Leave the aliasing alone:
     no posterior is affected, and fixing it costs +85% fit time or more. Scripts and results:
     `nss_private_handoff/a1_mass_integral/`.
2. **A high-precision reference for a few galaxies** (e.g. mass-marginal, 260 steps, more live
   points). It settles two things at once:
   - the logZ offsets: 1192179, 1197855, 1241601 and 2276122 come out 0.15–0.6 nats higher
     than the standard 130-step runs. Standard 260-step runs move toward the new values, so
     the old runs probably sat low, but that isn't proven;
   - the width criterion (one run's 16–84% within 10% of a reference posterior), never checked
     for mass-marginal runs.
3. **logZ error bars.** At 32 steps the seed scatter of logZ is ~1.8× the quoted error (median
   over the 21 test galaxies; on one two-solution galaxy far more, item 4c). Either inflate the quoted logZ error by that factor, or ignore it if logZ isn't used
   downstream.
4. **Broader validation: 50–100 galaxies** across redshift and type (EELGs, dusty, quiescent,
   faint, spec-z as truth), 3–5 seeds each, at the production setting. Measure failure rates;
   compare with spec-z and the production catalogue. The 21 test galaxies were chosen to be
   hard, so they say little about typical failure rates. Partly done by the 1052-galaxy
   spec-z run (item 6b: one seed, full band set). Still open, and now planned at production
   scale: ~2,000 random galaxies × 2 seeds in each band set (PRODUCTION_PLAN task R5), the
   21 × 20 convergence set in each band set (R4), and a standing spec-z benchmark (Z1, fitted
   without and with MIRI 2026-11-22/24; results in item 6c).
4b. **Stored draws that leave out part of the posterior. FOUND 2026-12-07 (by M5), OPEN;
   PRODUCTION_PLAN R8.** What happens: §4 item 4. Size:
   - all 9,642 Z1 fits without MIRI: 368 (3.8%) drop more than 1% of the posterior, 128 (1.3%)
     more than 10%, 13 more than half;
   - the 8,384 of the validation sample: 304 drop more than 1% (102 more than 10%); they hold
     about 211 of the 872 outliers (24%, at the 10.40% of the re-weighting basis of item 6c)
     and 8 of the 21 wrong z ≥ 9 picks. Leaving them out, production has 8.18% outliers and
     σ_NMAD 0.0157, against 10.40% and 0.0166 with all 8,384. How many of those outliers become
     right when nothing is dropped is not known until refits; leaving fits out is not the same
     as fixing them. Part of the gap to eazy may come from this;
   - one example, UDS 1061292 (z_spec 5.37; production drops 46%): with every point kept
     (`--keep-discards 999000`) log Z is unchanged, the weight above z 4.5 moves 0.39 → 0.43,
     and re-weighting from one prior to another then matches the refits, which it does not with
     the cut draws.
   - Everything built on the Z1 stored draws carries this caveat (item 6c: the photo-z gap, the
     re-weighting levers, "784 of the 864 have the true z in the posterior"). M5's prior
     conclusions hold on the 8,080 unaffected fits.
   - Cost of keeping everything: about 2.2× the time on the Mac; memory on Blanca unmeasured
     (job limit 40 GB for 20 fits; with queue workers the job peak is already 30–32 GB with
     spectra, item 10).
   - **Owner and order (Wren, 2026-12-07; §5):** the S2+S3 thread, as a separate change with its
     own tests and commit, after its compile-once Blanca runs pass. They passed and S2+S3 is
     merged (2026-12-08, item 10), so this is that thread's current change. Done means: stored draws
     and percentiles represent the whole posterior, at a cost measured on one Blanca core; the
     dropped share is checked, with a status or warning above a threshold that
     `pipeline_status.py` shows; tests across redshift, including fits that drop a lot today and
     fits that drop nothing. It lands before the validation gate and before the photo-z
     confirmation refits are judged. The same change adds the `--mass-prior exact` guard
     (item 6c).
   - **Fix chosen by Wren, 2026-12-08: the weighted resample**, from four options the S2+S3
     thread presented (a weighted resample; keeping 100k–200k draws; keeping all 10⁶, ruled out
     at 2.1× the time and ~10 GB per fit on the Mac; a flag only): of the prior-start draws
     whose positions are not stored, 10,000 are picked at random with probability proportional
     to their share of the posterior and added to the stored set; they are rebuilt from the
     fit's seed, so no likelihood is computed again, and log Z and the sampling are unchanged;
     about 1% more time and about 10 MB per fit (the thread's estimates). With it come a warning
     when more than 1% of the posterior is still left out, and the guard that refuses
     `--mass-prior exact` for priors whose mass prior is already a table.
   - **State:** being built on branch `claude/nss-r8-dropped-posterior` (cut from `aebc1fc`)
     with Mac tests (a toy that drops about half, UDS 1061292 against M5's keep-everything fits,
     six galaxies z 0.12–8.5, the unit suites); then a Blanca refit of the 368 Z1 fits without
     MIRI that leave out more than 1% (of all 9,642; about 40 core-hours, an estimate), which
     Wren starts; nothing committed or run on Blanca yet. The refit of the 368 replaces the
     earlier proposal to refit the ~300 affected fits (the 304 of the validation sample are part
     of the 368).
   - Private: `nss_private_handoff/benchmark/v45/m5/evidence/keepall_uds1061292/`,
     `benchmark/v45/m5/J3_clean_numbers.txt`.
4c. **Seed noise on two-solution galaxies. FOUND 2026-12-08, OPEN, no owner yet.** §4 item 2:
   on COSMOS 2264892 the share on the correct solution ranged 0.47–0.70 over five production
   seeds and log Z by up to 0.6 against a quoted 0.08. Measured on this one galaxy only; it
   affects any per-galaxy check made from a single seed and bears on the solution-weight
   criterion (§5; PRODUCTION_PLAN R4, R5). Private:
   `nss_private_handoff/benchmark/v45/m5/evidence/seed_repeats_cosmos2264892/`.
4d. **Smaller open findings (2026-12-07/08):**
   - blackjax's bias on the curved 26-dimension toy at 32 inner steps (§4 item 5). Open.
   - `analyze_rhat.find_solutions` merging two solutions (§4 item 5): to fix in
     `analyze_rhat.py`, as already done in `lockstep_compare.py`; PRODUCTION_PLAN R2's check
     depends on it. Open.
   - `test_mass_marginal.py` fails on UDS 1201575 (z 8.5) on the committed code too (0.059
     nats against its 0.01-nat limit). Open; not caused by S5 or M5 (mass
     integral, item 1; PRODUCTION_PLAN R7).

**B. Model decisions (with Wren, Ikki and Joel)**

5. **AGN prior. DECIDED 2026-11-11; IMPLEMENTED here 2026-11-11 (committed in `6482a98`).**
   `nss_priors.py`; `nss_efsps.build()` applies it by default (until the prior file, through
   `nss_jax.py --fagn-prior`, default `flat1_s025`, recorded as `fagn_prior`; in the working
   copy of 2026-12-07 it is the `fagn` line of `priors/production.toml` and the flag is gone,
   item 21). Tests: `test_nss_priors.py` PASS (ppf
   vs numerical inverse ≤ 4e-9 dex, vs the prospector `FastFlatGaussTail` ≤ 5e-12 dex for
   u < 1−1e-6, NumPy vs JAX 9e-16 dex, P(fagn > 0.1) = 0.0726); all numerics suites PASS with
   it (prior and loglike, exact and tabulated, on 58858 and 1212906; mass-marginal on
   1197855). The tail is written in complement form, so it doesn't lose precision at u → 1.
   Still to do: rerun the AGN test set in `photometry.py`. Wren adopted "flat1_s025" as the
   production prior:
   - x = log10 fagn on [−5, log10 3] (same range as efsps now);
   - flat for x ≤ −1, then a half-Gaussian tail with σ = 0.25 dex;
   - P(fagn > 0.1) = 7.3%.

   Inverse CDF, with m_flat = 4, m_tail = σ√(π/2)·erf((log3+1)/(σ√2)), norm = m_flat + m_tail:
   - u ≤ m_flat/norm: x = −5 + u·norm;
   - otherwise: x = −1 + σ√2·erfinv((u·norm − m_flat)/(σ√(π/2))).

   Reference code is in the prospector worktree `prospector_minerva_fagn` (branch fagn-prior,
   uncommitted): `FastFlatGaussTail` in `fagn_priors.py`, used by Ikki's production
   `params_prosp_parrot_AGNfree.py`.

   Validation was a free-z refit of 49 UDS galaxies that production put at low z with high
   fagn, plus 39 bright right-z controls, 2 repeats each:
   - It fixed 22/40 bright ones in both repeats and broke 1/39 controls.
   - Harsher tails (σ 0.1) fixed no more and broke a real AGN (UDS 1241214).

5b. **Dust prior against the low-z dwarf trap. ADOPTED 2026-11-11 and the NSS default; low-mass node (A_V 0.5 at log M ≤ 7) added 2026-11-16 for the 10⁶ floor (item 6b).** Production
   puts z_spec > 5.5 galaxies at z ≈ 0.2 as dusty (dust2 1.2–3.4), old, log M 6–7.7 dwarfs.
   Candidate fix: a dust2 prior conditional on mass and SFR₁₀₀, after Nagaraj+22 (ApJ 932, 54)
   Fig. 7, calibrated on secure-z production fits, applied inside the mass integral
   (`mass_marginal.py`). A 48-galaxy test set (dwarf traps, dusty quiescent, SMG-like, real low-z dwarfs,
   controls); plan, sample and figures are private (`../dust_prior/`). Note: efsps's dust2 prior
   is uniform on [0, 4] and its mass floor is 10⁷; production uses TruncNormal(0.3, 1) and 10⁶.
   Most production trap solutions sit below 10⁷, so NSS behaviour on them must be measured first.
   Variants to test (Wren, 2026-11-11): dust2 given mass only, SFR only, and mass + SFR; no
   redshift dependence for now. Wren wants the prior as close to flat as possible, so the form is
   a soft ceiling: today's flat prior × a half-Gaussian penalty only above d_max(M, SFR), with
   d_max 0.8 at low mass / low SFR, ramping to 4 (no prior) by log M 10 / log SFR 0.
   **Implemented 2026-11-11 (committed in `6482a98`):** `dust_prior.py`; `MassMarginal(dust_prior=...)` adds
   ln w inside the mass integral (SFR₁₀₀ = 10^m · f(ratios, z), ported from efsps
   `sfh_quantities`); `nss_jax.py --dust-prior {none,mass,sfr,mass_sfr}` (default none at the
   time; since the prior file the cap is the `av_cap` line, item 21, and the SFR kinds are gone
   from the code), `--save-draws N`. `test_dust_prior.py` PASS: SFR₁₀₀ JAX vs efsps ≤ 7e-13 dex, ln w JAX vs
   NumPy ≤ 6e-14, no-penalty ceiling bitwise identical to no prior, error the penalty adds to the
   mass integral ≤ 3e-7 nats. ln C = −1.08 / −0.88 / −0.83 (mass / sfr / mass_sfr): the ceiling
   removes 53–72% of the prior volume (most prior mass is at low mass), a constant offset in logZ.
   Blanca test: 48 galaxies × {none, mass, sfr, mass_sfr} × 3 seeds (`blanca/dust_tasks.txt`,
   `blanca/tasklist_layout.sbatch`, array 0–28, fast nodes, results/dust48/).
   **Results (2026-11-11, 576/576 fits OK; private: `dust_prior/analyze_dust48.py`, `dust48_*.csv`,
   `dust48_results.png`):**
   - Without a dust prior NSS already escapes much of the trap: 6 of the 11 z > 5.5 galaxies that
     production put at z < 0.6 get ≥ 0.9 weight at z_spec (mean 0.69); production had 0.
   - Mean weight at z_spec for the 11, none / mass / sfr / mass_sfr: 0.69 / **0.88** / 0.83 / 0.82.
     Mass only is best: 1184059 0.19 → 0.81 (0.44 with an SFR term), 1201575 0.21 → 1.00
     (0.77–0.82), 1187083 (z 3.2) 0.73 → 0.93 (0.74–0.77). The SFR ramp lets low-mass dusty
     solutions with log SFR −1 to 0 through (1184059's z ≈ 1.1, log M 7.6, dust2 1.4 solution).
   - No collateral in any variant: the 35 non-trap galaxies (real low-z dwarfs incl. the dustiest,
     dusty quiescent, SMG-like, controls) keep their z weights, and their posterior medians move
     ≤ 0.2 half-widths (median 0.01–0.05), inside the seed scatter (0.05–0.08). Reported logZ is
     unchanged for them (w = 1 where their posterior is).
   - Not fixed, and not the dust prior's job: 2132888 leaves z 0.24 but lands at z ≈ 5.3, not 7.12
     (Hα ↔ [OIII]); 1210695 goes to a massive dusty z ≈ 2 solution; SMG-like 1088165 (z 4.09) and
     2243143 (3.16) split weight with z ≈ 2.6–2.7 solutions in every setting.
   - Wall time unchanged (median 302–341 s per fit across settings).
   **Adopted setting (Wren, 2026-11-11):** mass only; ceiling A_V = 1 mag (dust2 0.92) below
   log M 8, rising linearly to 4 (no change) at log M 9; tail σ 0.2; today's flat prior everywhere
   below the ceiling (in the prior file: `av_cap`, item 21). Wren narrowed the ramp from 8–10
   to 8–9 because real dusty galaxies exist at 10^8–10 and the goal is only the trap. Chosen by reweighting the no-prior posteriors (checked
   against the 8–10 refits to ±0.05): mean trap weight at z_spec 0.79 (0.65 without; 0.82 for
   the tested 8–10, 0.80 ceiling 0.8); the cost of 1 mag vs 0.8 is 1184059 (0.75 → 0.58). No
   non-trap galaxy affected (≤ 0.1% of any right-z posterior pays > 0.5 nat). It became
   `dust_prior.CEILING`, with `nss_jax.py --dust-prior` defaulting to `mass` and `DUST` in
   `fullfit_layout.sbatch` (all replaced by the prior file's `av_cap` on
   2026-12-07, item 21; the cdf mass coordinate refuses a file with the cap on). ln C = −0.89.
   Tests PASS
   (`test_dust_prior.py`, `test_mass_marginal.py`; private logs `test_dust_prior_1197855_adopted.log`).
   Not yet run on Blanca at the adopted setting. **Validation prepared 2026-11-11** (bundle md5
   20e6087c…): (1) the 48 test galaxies at the adopted setting, 3 seeds (144 fits,
   `blanca/dust48_adopted_tasks.txt`, RUN dust48_adopted, CHUNK 72, array 0–1); (2) every secure
   spec-z galaxy the prior could affect, UDS + COSMOS, with and without the prior, seed 0: 195 at
   z_spec < 1 with production log M < 9.5, 417 at z_spec > 5.5, 61 at z_spec 3–5.5 that production
   put at z < 1 and log M < 8 (673 galaxies, 1346 fits, `minerva_{uds,cosmos}_specval.fits`
   (private), `blanca/specval_tasks.txt`, RUN specval, CHUNK 100, array 0–13). `nss_jax.py
   --no-full-npz` skips the 14 MB sample file (tasklist_layout default). Pass criteria: z_spec > 5.5
   at z < 1 essentially gone with the prior (any left explained by another failure);
   ≥ 99% of the low-z galaxies change weight at z_spec by < 0.05, none by > 0.1; the z 3–5.5 group
   reported, not judged. With one seed, check galaxies that move against the no-prior draws
   reweighted by w (no seed noise), and rerun movers with more seeds if needed.
   **Validation results (2026-11-11; 1490/1490 fits OK; private `dust_prior/analyze_validation.py`,
   `.log`, `validation_specval.csv`, `validation_specval.png`):**
   - The 48 at the adopted setting (3 seeds): mean trap weight at z_spec 0.65 → 0.81 (reweighting
     predicted 0.79; 1184059 refit 0.75 vs predicted 0.58, the rest within 0.03). The 35 non-traps:
     z_spec weight changes ≤ 0.01; log M and dust2 medians move ≤ 0.2 half-widths (seed floor 0.06–0.08).
   - **PASS, z_spec > 5.5 (417):** majority weight at z < 1 goes 33 → 11 (production: 33). The 11 left
     have z ≈ 0.8, log M 7.1–7.7 solutions with dust2 0.4–1.0 (one 1.4 at 10^8.7): not the dusty dwarf.
     Five galaxies lose > 0.1 at z_spec, but to neighbouring high-z solutions, with none of their
     no-prior draws penalised and no change under reweighting: one-seed sampler noise (2171172:
     0.95 → 0.24, weight moved above z_spec), not the prior.
   - **PASS, real z < 1, log M < 9.5 (195):** every galaxy changes its weight at z_spec by < 0.05
     (max 0.041); the prior's own effect (reweighting) is ≤ 0.017.
   - z 3–5.5 trapped by production (61): majority at z_spec 16 → 18; mostly not a dust problem.
   - **New, separate issue:** on z_spec > 5.5 NSS trails production and eazy at the faint end
     (majority weight at the right z, adopted: 0.88 / 0.74 / 0.59 / 0.32 for F444W < 26 / 26–27 /
     27–28 / > 28; production 0.85 / 0.85 / 0.81 / 0.62; eazy 0.94 / 0.90 / 0.87 / 0.82). The lost
     weight is mostly at z 1–3 (18.5% of all weight; 73 galaxies with > 50% there): solutions at median
     z 1.4, log M 7.8, dust2 0.5, log SFR −1.1 — Lyman/Balmer break confusion, not dust. Related to
     item 6 (high-z priors), not yet diagnosed.
     - **The priors explain only part of it** (`dust_prior/reweight_zmass_prior.py`, private). NSS and
       production do NOT share redshift and mass priors: production `PhiSFH` has z uniform on
       [0.001, 20] and Leja+20 frozen above z = 3 (`const_phi=True`) over 10⁶–10^12.5; NSS (efsps
       NZSFH) has the Prospector-β number-density p(z) and Tacchella+18 above z ≈ 4 over 10⁷–10^12.5.
       NSS's priors favour a z 1.4, log M 7.8 solution over a z 6–8, log M 9 one by 1.7–4 nats more.
       Reweighting the NSS posteriors to production's z, mass and dust2 priors raises the z > 5.5
       majority-right fraction 0.65 → 0.73 (F444W < 26 / 26–27 / 27–28 / > 28: 0.93 / 0.82 / 0.68 /
       0.40, against production 0.85 / 0.85 / 0.81 / 0.62). The rest of the faint-end gap is
       unexplained (candidates, untested: the model itself — E-FSPS with free nebular parameters vs
       Parrot — and dynesty locking onto one solution in production).
   - Wall time per fit median 5.8 min (90% 8.5) on the fast types.
   Side note for item A1: at 1197855 prior draws the existing mass-integral error reached
   2.1e-2 nats in this test (60 draws), above the 6e-3 recorded earlier. Not a regression:
   this test lacks the tail cut (item A1). **Later:** a q_PAH prior tied to
   metallicity or mass (the trap puts PAH 3.3 µm on [OIII]/Hα), tested separately.
6. **High-z mass prior.** High-z spec-z solutions lose weight mainly to the mass-function
   prior at z ≈ 6 (then dust2 and p(z)); production dynesty hides this by locking onto single
   solutions.
   - **FUTURE DIRECTION (Wren, 2026-11-09; she'll come back to it): a high-z mass prior that
     doesn't kill known-right solutions.**
     - **Goal (Wren):** the prior must not fully suppress solutions we know are right, such as
       the spec-z ≈ 5.85 solutions of COSMOS 2076167 and 2137258 (2–7% weight now). "The universe
       looks different than we thought it did in 2018". It must still strongly downweight things
       like z = 11, logM = 11. There are no good JWST-era mass functions yet.
     - **Why the obvious tweaks don't work:** Gaussian smearing (σ = 0.3 dex) or raising M*
       by 0.5 dex gains logM ≈ 9 at z ≈ 6 only about 0.2 nats (log density −4.3 → −4.1). The
       penalty comes from the steep faint end (α ≈ −1.6 puts most prior mass near the lower
       bound) and from the extra mass the high-z solution needs, not from the exponential
       cutoff. A "detection-aware" prior is the wrong fix (§4).
     - **Proposal:**
       - **A mixture:** p(logM | z) = (1 − ε) T18 + ε F, with F flat in logM from the lower
         bound up to a cap M_max(z). A solution then pays at most about log(ε / width) instead
         of an unbounded tail penalty.
       - **The cap keeps the guardrail.** Make M_max(z) physical, e.g. the baryon budget of
         the rarest halo expected in the survey volume (halo mass function × f_b), or simply a
         hand-set line (≈ 11.5 at z 6 falling to ≈ 10 at z 11). Above the cap only T18 remains.
       - **Where ε applies:** ε > 0 only at z ≳ 4 (or ≳ 3). Below that, Leja+20 is
         data-based, so leaving ε = 0 there keeps the prior identical to production.
       - **Revise p(z) together with the mass prior, not as an extra.** p(z) is NOT flat. It is
         Prospector-beta's `pdf_of_z_l20t18.txt` ("probability of observing a galaxy at z"),
         which is presumably built from the same Leja+20 / T18 abundances. That's unverified: ask
         Joel how it was made and for what depth. As a normalized density it is 0.22 at z 1,
         0.12 at z 3, 0.17 at z 4, 0.075 at z 6, 0.016 at z 8 and 0.001 at z 10, so z ≈ 6 sits at
         about 1/3 of z ≈ 1. It cost the z ≈ 6 solutions about 0.8 nats. It rests on the same 2018
         abundances, so a mass-prior floor without a consistent p(z) change would be
         inconsistent. Also check the bump at z = 4 (0.12 at z 3 → 0.17 at z 4), probably the
         L20 → T18 seam.
     - **How to choose ε:** on a secure spec-z sample across z (e.g. DJA graded spectra in
       ~/Projects/minerva, matched to MINERVA), counting both failure types: true high-z
       suppressed, and true low-z given spurious high-z weight. Not on these two galaxies alone.
     - **Cheap first step (no refitting):** reweight existing posterior samples by
       π_new / π_old. This is valid because the floor only adds probability where the old prior
       already had some. Do it for the windowed fits (`results/zwindow/`, `evidence_budget.py`)
       and get the solution weights of 2076167 and 2137258 against ε in minutes. Only the final
       choice needs reruns, plus the prior and loglike numerics tests, since the tabulated
       table rows change.
     - **Caveats:** check the spec-z grades of 2076167 and 2137258 first. 2248619 (no spec-z)
       is not evidence; Wren doubts it's high-z. This departs from Prospector-beta and from
       production, so agree it with Joel and Ikki with numbers in hand. Never change Joel's
       repo; the change goes in our tabulated prior or a fork.
     - **Superseded in part by item 6b (2026-11-13):** the NSS default is now production's
       prior, so above z = 3 the mass function is Leja+20 frozen at z = 3 (not T18) and p(z) is
       flat. The numbers above (T18 penalty, the n(z) cost of ~0.8 nats) describe the old
       efsps prior; redo them on the new one before designing a high-z floor.
     - **Z1 (item 6c, 2026-12-02):** a flat log M prior at every z, the far end of the mixture
       above, is the largest photo-z lever found by re-weighting the benchmark draws; refits
       and a check of the mass posteriors are pending. On 2026-12-07 the Tacchella+18 mass
       function above z = 3 was re-weighted too and is ruled out (it loses real z ≥ 9
       galaxies); "Leja+20 where measured, flat below" is the other candidate (item 6c), and
       since M5 (merged 2026-12-08) the prior file can express it, with COSMOS2020 (Weaver+23)
       as a second mass function; Wren chose the stage-2 priors on 2026-12-08 (item 6c).
6b. **Production-matched z, mass and dust-emission priors. IMPLEMENTED and committed
   2026-11-13; re-validated on Blanca in the weekend run (results below).** Wren asked for NSS's priors to match the
   production dynesty fits (`params_prosp_parrot_AGNfree.py`, `params_parrot_phisfh`, on
   `dev_curc`) wherever the models share a parameter. In `nss_priors.apply_nss_priors`, called
   by `nss_efsps.build()`; efsps stays unmodified.
   - **z:** uniform on [0.01, 15]. Production's `PhiSFH` draws z from `FastUniform(1e-3, 20)`:
     it loads the n(z) table but never uses it. The emulator's trained range sets [0.01, 15].
   - **Mass function:** Leja+20 only (`const_phi=True`), clamped to its z = 0.2 and z = 3 forms,
     as in production. efsps used Leja+20 → Tacchella+18 above z = 3.
   - **Mass floor:** 10⁶ (efsps 10⁷); the mass grid keeps 0.01-dex steps (651 points), and the
     mass integral's coarse grid keeps 0.05 dex (131 points; `mass_marginal.COARSE_DX`).
     Under this prior P(logM < 7 | z = 0.3) = 0.67, as in production.
   - **Dust emission:** q_PAH TruncNormal(2, 2) on [0.47, 4.58] (production [0, 7] cut to the
     emulator); U_min TruncNormal(1, 10) on [0.1, 25]; γ TruncNormal(−2, 1) in log γ on
     production's [−4, 0], i.e. γ from 1e-4 to 1 (efsps had 1e-3–0.15). The emulator takes γ
     linearly on [0, 1]; how densely its training set covers γ near 1 is unchecked.
   - **Not changed:** fagn (flat1_s025, which becomes the production default too), dust2 (flat +
     soft ceiling, item 5b), the SFH (10 bins, ratios clipped to the emulator's ±4; production
     has 7 bins, ±5) and the free nebular parameters (production fixes gas_logu).
   - **Switches:** `build(..., z_prior="nz", const_phi=False, mass_min=7.0,
     duste_prior="efsps")` restored efsps's prior, bitwise (`test_nss_priors.py` section 6).
     Since the prior file (2026-12-07; item 21) that is `priors/efsps_original.toml`
     (`nss_jax.py --priors`), and this production prior is `priors/production.toml`.
   - **Tests (Intel Mac, 2026-11-13, logs `logs/test_*_prodprior*.log`):** PASS:
     `test_nss_priors` (new section 6: bounds, uniform z, duste vs scipy truncnorm ≤3e-14, JAX ≤7e-15,
     efsps settings reproduce efsps bitwise), `test_tabulated_mass_prior` (now also floor 6),
     `test_jax_prior` (exact and tabulated, 58858 and 1212906; section 4b now tests the old efsps
     joint prior), `test_jax_loglike` (exact and tabulated), `test_mass_marginal` on 1197855,
     1212906, 1174326, 1192179, 1152437, 1215494, 2204022, and `test_linear_mass`.
     - `test_mass_marginal` section 3 now uses the edge-refined brute force: under Leja+20 frozen
       at z = 3, prior draws at z ≈ 12 can peak at the 12.5 bound only ~50 nats down the prior,
       rising ~2400 nats/dex, and the uniform brute grid was itself off by 0.15 nats there (fast
       integral vs refined brute: 6.8e-3 and 6.1e-3, as for the existing edge check).
     - `test_dust_prior` PASS after relaxing one tolerance (Wren, 2026-11-13): on trap-like points
       the penalty adds up to 1.8e-3 nats (old prior 1e-7), so that check's tolerance is now 5e-3
       (prior draws keep 1e-3). Cause: the L q peak at log M ≈ 8.0, the ceiling ramp's kink, inside
       the 41-point fine window; a finer coarse grid changes nothing. Only on points the penalty
       already pushes down by 5–30 nats. Not fixed in code: putting the kinks (log M 8, 9) into
       the fine grid as nodes would remove it if it ever matters.
   - **What had to be re-validated on Blanca (done in the weekend run below, except the
     9-galaxy set on its own, which is part of the 21):** everything validated before
     2026-11-13 ran on the old prior. The dust ceiling was tuned with a 10⁷ floor, and 11 of 13 production trap solutions
     sit below 10⁷, so rerun the dust48 trap set and the spec-z validation (item 5b), the 21
     convergence galaxies at 32 steps (§4), and the 9-galaxy test set.
   - **Weekend run prepared 2026-11-13** (all defaults, i.e. this prior + dust ceiling `mass`,
     with postprocessing at the end of every fit and the catalogues built after; 1616 fits;
     `tasklist_layout.sbatch` then `catalog_runs.sbatch` with a dependency):
     - `specz1k_pp`: **expanded spec-z set, 1052 galaxies, seed 0** (`blanca/make_specz_sample.py`;
       `minerva_{uds,cosmos}_specz1k.fits` and `specz1k/specz1k_sample.csv`, private). All 673
       of the earlier specval set (fit-for-fit comparison with the old prior) plus 379 random
       non-duplicate spec-z galaxies stratified in z_spec (the old set had none at z 1–3):
       30 / 40 / 60 / 60 / 70 / 60 / 50 at z 0–0.5 / 0.5–1 / 1–1.5 / 1.5–2 / 2–3 / 3–4 / 4–5.5,
       plus all 9 left above 5.5. 11 are `spec_suspect` (flagged, kept).
     - `dust48_pp`: the 48 dust test galaxies × 3 seeds (144).
     - `conv21_pp`: the 21 convergence galaxies (the 9 UDS test galaxies + the 12 COSMOS
       bimodal ones) × 20 seeds (420).
     - Mac smoke test of the exact per-fit command + the catalogue job: 2 fits, postprocessing
       1.6–2.5 s, both catalogues built. On UDS 1033615 (z_spec 7.21) the iteration count is
       unchanged (61) vs the old prior, but weight moves: z 7–8 0.33 → 0.51, and 0.26 now at
       z 10–12 (none before), the effect of uniform z plus Leja+20 frozen at z = 3.
   - **Weekend run RESULTS (2026-11-16; 1616/1616 fits, every one postprocessed, every catalogue
     row filled; private `prodprior_weekend/`: `analyze_specz1k.py` + `.log`, `analyze_dust48.log`,
     `rhat_new.log` vs `rhat_old_k32.log`, `diag_highz.log`, `analyze_catalog_timing.log`).** Old
     prior = the same galaxies' earlier fits (same dust ceiling, seed 0).
     - **Overall (1041 spec-z, 11 suspect left out):** NSS f_out 16.6% (NMAD 0.020) vs production
       dynesty 16.1% (0.021) vs eazy 8.4% (0.016). NSS ≤ production at z < 3 (0–7% vs 0–14%) and at
       z 3–4 (38% vs 46%); worse above 5.5 (27% vs 20%). z_spec inside the 68% interval 63%
       (production ~56%), 95%: 89%.
     - **z_spec > 5.5 (417), old → new:** majority right 272 → 288, f_out 34% → 27%; F444W 26–27 /
       27–28 / > 28: 0.74 / 0.59 / 0.33 → 0.78 / 0.64 / 0.37 (production 0.85 / 0.80 / 0.63). The
       faint-end gap mostly remains.
     - **New failure 1, overshoot to z > 9:** 55 of 403 galaxies at z_spec 5.5–9 put > 0.1 at
       z > 9 (old prior: 3), 12 a majority; some bright (COSMOS 2075640, F444W 25.5, z_spec 6.76:
       0.98 → 0.17 at z_spec, median z 9.46; production 6.82). The z > 9 solution sits at
       (1+z)/(1+z_spec) ≈ 1.30–1.35 at the same mass: [OIII] ↔ [OII] (5007/3727 = 1.34). The old
       prior charged several nats for z ≈ 9.5 (n(z) and T18); the production prior charges
       nothing. Production has the same prior but dynesty locks onto one solution.
     - **New failure 2, the dwarf trap partly back:** z_spec > 5.5 with majority at z < 1: 11 → 17
       (production 33). 5 of the 17 are the classic PAH trap at z 0.12–0.28, log M 6.1–6.7 (only
       reachable with the 10⁶ floor), dust2 at the ceiling (0.9–1.1), q_PAH ≈ 3.2. Trap set
       (dust48, 13 traps, 3 seeds): mean weight at z_spec 0.81 → 0.71, majority right 11 → 11;
       leaks to z < 1 (0.005 → 0.054) and z > 9 (0.001 → 0.057).
     - **No collateral at low z:** real z_spec < 1 dwarfs (195) 0.987 → 0.983 at z_spec, 3 drop
       > 0.1 (faint dwarfs); dust48 non-traps unchanged within seed noise. z_spec < 4: no weight
       at z > 5 except UDS 1051264 (z_spec 3.53; production and eazy also put it at z ≈ 12).
     - **Convergence (21 galaxies × 20 seeds):** median R̂ ~1.004 as before; 19 of 21 worst
       R̂ ≤ 1.027. COSMOS 2137258 worse (median 1.033, worst 1.064; solution weights scatter
       0.15 between seeds over z 0.8 / 2.5 / 5.9). logZ scatter/quoted median 1.82 (old 1.74).
       Weights move to high z: 2076167 (spec-z ≈ 5.85, known right) 0.04 → 0.84 at z 5–8;
       2248619 (no spec-z) 0.12 → 0.50; 2088585 and 2355389 ~0.2 each at z > 5.
     - **Cost:** iterations ×1.03 fit for fit (10–90% 0.88–1.14). Median 8.2 min/fit across CPU
       types, 234 core-h for 1616 fits, no preemptions. **Per iteration vs EPYC 9354: EPYC 7542
       1.36×, Gold 5418Y 1.36×, Gold 6258R 1.50×, Gold 6230 1.98×** (634 fits, 39%), not the
       ~1.35× of the one-core timings: check the Gold 6230 at full node load (AVX-512 downclock?
       `XLA_FLAGS=--xla_cpu_max_isa=AVX2`) before relying on cascadelake.
     - Catalogue z_50 = the draws' median (median |d| 0.001; one bimodal UDS galaxy 1.6).
     - **Open decision (Wren):** keep production's prior as is, or add back high-z evolution
       (z > 9 overshoot) and/or the 10⁷ floor (dwarf trap). Reweighting the new draws to those
       variants gives the numbers without refitting.
     - **Reweighting results (2026-11-16; private `prodprior_weekend/reweight_variants.py`, `.log`,
       `reweight_specz1k.csv`; the `cur` row reproduces the refits exactly).** Variants: (A) the
       mass function switches to Tacchella+18 above z = 3 (const_phi=False), z still uniform;
       (B05 / B03) dust ceiling A_V 0.5 / 0.3 at log M ≤ 7, linear to A_V 1 at 8, then as now;
       (F7) reference, the 10⁷ floor.

       | | all f_out | z>5.5 f_out | z>5.5 maj right | z>5.5 maj z<1 | z5.5–9 >0.1 at z>9 | maj z>9 | traps w (z<1) | 2076167 z5–8 |
       |---|---|---|---|---|---|---|---|---|
       | cur | 16.6% | 26.6% | 288 | 17 | 55 | 12 | 0.71 (0.054) | 0.84 |
       | A | 17.7% | 29.3% | 278 | 20 | 26 | 4 | 0.68 (0.128) | 0.37 |
       | B05 | 16.1% | 25.9% | 292 | 11 | 57 | 14 | 0.75 (0.009) | 0.84 |
       | B03 | 15.9% | 25.7% | 294 | 9 | 57 | 15 | 0.75 (0.008) | 0.84 |
       | F7 | 16.2% | 26.4% | 293 | 7 | 57 | 14 | 0.75 (0.009) | 0.85 |
       | A+B05 | 16.6% | 27.1% | 286 | 13 | 29 | 5 | 0.78 (0.014) | 0.37 |

       - **(A) Tacchella at high z: net worse.** It halves the z > 9 overshoot, but z > 5.5 loses
         (49 galaxies drop > 0.1 at z_spec, 24 gain), the low-z trap grows (z<1 weight on the
         traps 0.054 → 0.128), the known-right 2076167 falls 0.84 → 0.37 and SMG 1088165 drops
         0.35. 5 galaxies have ESS < 200 under A (unreliable there; the verdict doesn't rest on them).
       - **(B05) closes the dwarf trap at the 10⁶ floor with no collateral:** z > 5.5 majority at
         z < 1 17 → 11 (= old prior), 17 galaxies gain > 0.1 at z_spec and none lose; real low-z
         unchanged (no drop > 0.1; 35 dust48 non-traps unchanged). Real low-z galaxies whose right-z
         solution has log M < 7.5 (9) have right-z dust2 97.5th percentile ≤ 0.69 (median 0.43;
         the 3 below log M 7: ≤ 0.39), so A_V 0.5 (dust2 0.46) at log M ≤ 7 rising to 0.92 at 8
         clears them; A_V 0.3 (0.28) does barely better and would cut into them.
       - **Neither lever fixes the z > 9 overshoot.** The old prior's n(z) is the other candidate
         lever (testable by reweighting the same way).
     - **n(z) redshift priors, reweighted (2026-11-16, same script and log).** Method check:
       reweighting the new draws to the full OLD prior reproduces the old refits of the same 673
       galaxies (weight at z_spec 0.731 vs 0.725; majority right 487 vs 484; z > 5.5 majority at z < 1
       10 vs 11). Variants: NZ20 / NZ18 = the l20 (Leja-only) / l20t18 (old) number-density p(z)
       instead of uniform z; T8 / T9 (exploratory) = uniform up to z 8 / 9, then l20t18's own decline
       (continuous there); all with B05 unless noted. z ≥ 9 = the 14 spec-z galaxies at z_spec ≥ 9.

       | | all f_out | z>5.5 f_out | z>5.5 maj right | maj z<1 | >0.1 at z>9 | maj z>9 | z≥9 maj right | traps w | 2076167 |
       |---|---|---|---|---|---|---|---|---|---|
       | cur | 16.6% | 26.6% | 288 | 17 | 55 | 12 | 12 | 0.71 | 0.84 |
       | B05 | 16.1% | 25.9% | 292 | 11 | 57 | 14 | 12 | 0.75 | 0.84 |
       | NZ20+B05 | 17.0% | 26.6% | 288 | 12 | 47 | 7 | 13 | 0.76 | 0.68 |
       | NZ18+B05 | 18.3% | 30.9% | 281 | 14 | 12 | 1 | 9 | 0.81 | 0.68 |
       | **T8+B05** | **15.1%** | **23.7%** | **304** | 11 | 18 | 2 | 11 | 0.80 | 0.84 |
       | T9+B05 | 15.5% | 24.7% | 303 | 11 | 42 | 2 | 11 | 0.79 | 0.84 |
       | OLD (reference) | 18.7% | 32.1% | 275 | 10 | 6 | 0 | 8 | 0.81 | 0.26 |

       (production dynesty: all 16.1%, z > 5.5 20.1%; eazy 8.4% / 11.5%.)
       - **The n(z) tables fix the overshoot only by suppressing all of high z:** NZ18 cuts it to
         12 / 1, but z > 5.5 loses (281 majority right), real z ≥ 9 drop 12 → 9, 2076167 0.84 →
         0.68. NZ20 is nearly flat above z 6 and barely helps.
       - **T8+B05 is best on almost every count:** all f_out 15.1% (below production's 16.1%),
         z > 5.5 majority right 304 (+16 over B05), faint end F444W 27–28 / > 28 0.70 / 0.39, overshoot
         57 → 18 (majority 14 → 2), traps 0.80, 2076167 kept. Cost: z ≥ 9 majority right 12 → 11
         (1173365 0.72 → 0.22 and 1219317 0.49 → 0.09; eazy also misses 1173365, 2187194 was
         already wrong). Caveats: the taper start was chosen with this sample in view; 14 galaxies
         at z ≥ 9 is little to judge the cost on; the spec-z set over-represents z > 5.5; and it
         departs from production's uniform z. Confirm by refitting before adopting.
     - **Decided 2026-11-16 (Wren):** B05 ADOPTED (`dust_prior.CEILING` got the node at log M 7:
       `M0` 7, `d_vlo` A_V 0.5, and the 2026-11-11 ceiling was kept as `CEILING_20261111`; in
       the prior files these are the `av_cap` lines of `production.toml` and
       `prod_20261113.toml`). The n(z) prior and the high-z taper are NOT implemented. Uniform z stays the NSS default, so the
       z > 9 overshoot is still open. **Since 2026-11-16 (Wren: real galaxies out to z ≈ 11 are
       very important) T8 and T9 are not candidates as tested:** by z50 T8+B05 loses 2 of the 14
       real z ≥ 9 galaxies. The overshoot is to be attacked through nebular/line priors and the
       Lyα damping wing instead, on a larger benchmark split into tuning and confirmation halves
       (PRODUCTION_PLAN tasks Z1–Z4).
     - **The gap to eazy, re-measured 2026-11-16** (same 1041 galaxies; the by-bin tables are in
       PRODUCTION_PLAN §2). The sample over-represents z > 5.5 and includes 61 galaxies chosen
       because production failed, so "NSS ≤ production at z 3–4" above is a selection effect: on
       the 60 randomly drawn galaxies at z 3–4 the outlier rates are NSS 8.3%, production 5.0%,
       eazy 3.3%. Weighted back to the parent spec-z pool (4561): NSS 8.1 ± 1.2%, eazy 5.0%; NSS
       matches eazy below z = 3. 163 of the 173 NSS outliers have ≥ 1% of their posterior at the
       spec-z (108 have > 10%) and the best likelihood there is within ~1 nat of the best
       elsewhere: priors and model, not the sampler. (An earlier "172 of the 173 have a grade-3 DJA
       spectrum" was wrong: the Z1 re-check on 2026-11-17 finds 90 with DJA v3, 98 with v4.2.) At z ≥ 9 NSS is biased +0.04 (eazy −0.005).
       - Tests (Mac; `logs/test_dust_prior_lowmassnode*.log`): `test_dust_prior.py` PASS on 1197855
         (new section 2b: ceiling nodes, unchanged above log M 8 and for the sfr / mass_sfr kinds
         and the old configs; trap-like error added 1.7e-3 nats). ln C (mass) −1.08 → −1.40.
       - On 1182609 (a faint z 6.6 trap galaxy, new to this test) the "prior draws" check fails for
         all three kinds (error added 5–6e-3 nats vs tolerance 1e-3), and **identically with the
         2026-11-11 ceiling** (`logs/test_dust_prior_oldceiling_1182609.log`): a pre-existing
         limit of the mass integral on faint galaxies at prior draws (existing integral error
         there 9e-3), not caused by the node. Its trap-like check passes (7.6e-4). Open, minor.
6c. **Photo-z on the Z1 benchmark (fits 2026-11-22/24, analysis to 2026-12-02, mass-prior and
   HST/JWST checks 2026-12-07, M5's prior options and refits 2026-12-07/08; PRODUCTION_PLAN
   Z1–Z4, M4, M5).** Aggregate numbers only; per-galaxy tables, scripts and figures are private
   (`nss_private_handoff/benchmark/v45/`). **Every result below comes from the stored draws,
   which for 304 of the 8,384 validation fits leave out more than 1% of the posterior (item
   4b); part of the gap to eazy may come from that.** The fits use the production setting of 2026-11-16
   (`priors/production.toml` in today's terms: the prior with the A_V cap, 32 steps), made
   before the prior file existed, on every Z1b spec-z galaxy (item 20).
   - **Runs:** complete, 9,642 galaxies without MIRI and 6,871 with (`--include-miri`, galaxies
     with ≥ 1 usable MIRI band). 78 of the MIRI fits (one resubmitted element) ran without MIRI,
     because the resubmission command left out `EXTRA="--no-full-npz --include-miri"`.
   - **Clean sample (9,436):** outlier fraction NSS without MIRI 11.05%, NSS combined (the MIRI
     fit where it exists) 10.39%, eazy 6.99%. Production dynesty, which exists for UDS and
     COSMOS: 12.1% against NSS 12.7% (without MIRI) and 11.9% (combined) on the same galaxies.
   - **Validation sample (Wren, 2026-11-24):** the clean galaxies with ≥ 2 valid ACS bands and
     ≥ 6 valid medium bands, 8,384 of the 9,436. NSS 10.31% (σ_NMAD 0.0166), combined 9.73%,
     eazy 6.74% (0.0137). eazy's MINERVA run used no magnitude prior (`APPLY_PRIOR = n`),
     templates `agn_blue_sfhz_13`, and fitted the MIRI bands, so it is compared with NSS
     combined.
   - **Where the gap is:** entirely in multi-solution posteriors. Single-solution galaxies
     (77%): NSS 2.7%, eazy 3.1% on the 9,436 (2.6% and 3.0% on the 8,384); multi-solution: 39%
     against 20%. NSS errs low about five times as often as high (876 low, 167 high among the
     1,043 outliers without MIRI on the 9,436). The classes of item 6b are re-drawn: the "low-z trap"
     merges into Lyα ↔ Balmer break confusion, the largest class (367 of the 864 outliers on the
     8,384). 784 of the 864 have the true z in the posterior: priors and model, not discovery.
   - **Levers, by re-weighting the stored draws** (no refits; chosen on the tuning half,
     checked on the confirmation half):
     - every n(z) or p(z | F444W) prior, eazy- or production-derived, is neutral or worse;
     - **a flat log M prior on [6, 12.5] with uniform z (`priors/tophat.toml`) is the largest
       single lever:** about −1.8 points (8,384: 10.4 → 8.7%; fixes 173, breaks 28, 4 of them at
       z < 1); σ_NMAD barely moves. Mechanism: the mass function normalised at each z, with mass
       integrated out, acts as a hidden magnitude prior that favours the low-mass, low-z
       solution of a faint galaxy;
     - **mass-prior alternatives (2026-12-07, same 8,384; σ_NMAD the same for all, within
       0.0007 below z 7):**

       | Mass prior | Outliers | Fixed / broken vs current | Faint (F444W > 26) true z < 1 outliers, of 75 | Real z ≥ 9 found, of 38 |
       |---|---|---|---|---|
       | current (Leja+20 at each z) | 10.40% | — | 2 | 33 |
       | flat log M | 8.67% | 173 / 28 | 6 | 36 |
       | Leja+20 above its completeness limit, flat below | 8.86% | 152 / 23 | 3 | 35 |
       | Leja+20 above 10⁸, flat below | 9.26% | 102 / 6 | 2 | 33 |
       | Leja+20 above 10⁹, flat below | 8.73% | 166 / 26 | 6 | not counted |
       | mass function evolving above z = 3 (Tacchella+18) | 10.87% | 35 / 74 | — | 27: ruled out |

       Re-weighted to the full catalogue's F444W distribution, flat log M still helps: outliers
       23.2% (current), 18.4% (flat), 11.9% (eazy); σ_NMAD 0.0244 / 0.0226 / 0.0164. So the gain
       is not an artefact of the spec-z sample, but the sample cannot test faint galaxies that
       really are at low z: 28 at F444W > 28 and z < 1.5, against ~135,000 such catalogue
       sources. Candidates for the refits: flat log M, and "the mass function where measured,
       flat below"; Wren chose on 2026-12-08 (M5 bullet below). Wren's remark: the mass function is
       there to down-weight very massive high-z solutions, so any replacement should keep the
       high-mass cut-off. The prior file can express "flat below" since M5 (next bullet);
     - **M5's prior options (committed `c455cf8`, merged 2026-12-08; PRODUCTION_PLAN M5).** Prior
       files may set `mass_function = "leja20"` or `"cosmos2020"` (Weaver+23), `flat_below =
       "completeness"`, `"knee"` or a fixed log mass (e.g. 9), and zred `prior =
       "galaxy_counts"` (comoving volume times the mass function integrated over the fit's mass
       range); eleven files `priors/leja20_*.toml` and `priors/cosmos2020*.toml`. The production
       prior is unchanged (same hash, same draws). Re-weighted on the same 8,384 (no refits):
       which mass function hardly matters (Leja+20 10.40%, COSMOS2020 10.52%; σ_NMAD 0.0166
       both); flat below the completeness limit, the knee or 10⁹ gives 8.6–8.9% (σ_NMAD
       0.0162–0.0163); weighting z by galaxy counts hurts (10.7–12.7%, σ_NMAD 0.0166–0.0173),
       mainly through the fall in counts above z ≈ 3, and loses real z ≥ 9 galaxies (with
       COSMOS2020, 24–26 of 38 found, against 33). These conclusions hold on the 8,080 fits that
       drop no more than 1% of the posterior (item 4b). **Blanca refit (job 30174552):** the 57
       galaxies of the refit list × 12 priors plus a second production seed, 741 fits, all ok.
       Each prior's own fit matches the production fit re-weighted to that prior for the typical
       galaxy: median gap between the two redshift CDFs ≈ 0.04 for every prior, the same as
       between two production seeds (0.044). A few galaxies per prior fall outside that band:
       1–5 of 52 for the mass-only priors, 2–8 of 45–51 for the counts-weighted ones (two
       production seeds differ by more than 0.05 in z50 for 3 of 52). 14 distinct galaxies were
       flagged; only COSMOS 2264892 was checked with repeat seeds (seed noise, item 4c); the
       other 13 are assumed to be seed noise. The 57 are a chosen set, so their outlier counts
       are not a rate. **Priors for the stage-2 refits, chosen by Wren 2026-12-08:** production;
       Leja+20 flat below 10⁹; Leja+20 flat below the knee; Leja+20 × galaxy counts; uniform log
       M (`priors/tophat.toml`); uniform log M is the candidate for which re-weighting could not
       be trusted for 1,192 of the 8,384 Z1 validation galaxies (mostly real z 1–2.5), so the
       refit is its real test. Prospector-β proper (the
       shipped N(z) table with its completeness cut in mass, Leja+20 held above z 3) is not
       refitted: it differs from Leja+20 × galaxy counts (`priors/leja20_counts.toml`, counts
       taken from the 10⁶ mass floor) only in the redshift prior, so it is obtained by
       re-weighting those fits (Wren, 2026-12-08). Not yet confirmed: the M5 thread checks that
       this re-weighting can be trusted (the same p(M | z) in both, its trust check on the
       stage-2 set, possibly a direct refit of the 57 galaxies) before it is relied on. Her
       requirement: the refit set spans redshift. The M5 thread designs the galaxy set (shown to
       her per redshift bin before anything is submitted) and the run; recommended by the
       coordinator, not decided: run it on code with item 4b's fix. **Known gap:** `--mass-prior
       exact` is refused only for the top-hat; with the COSMOS2020 or any `flat_below` prior the
       mass prior is already a table, so `exact` would silently run the table and record
       "exact". Do not use it with those priors; the guard comes with item 4b's fix. Private:
       `benchmark/v45/m5/`, `results/m5_refit57/`;
     - NSS's own per-band zero points: ~1 point, and most of the σ_NMAD gain; MIRI 0.8; a lower
       error floor (2–3%) 0.3–0.6; the emulator error term and eazy's template error function:
       no effect;
     - all levers that use no eazy information together: 10.38 → 7.42% (eazy 6.87%).
   - **z ≥ 9:** NSS reads high, median dz/(1+z) +0.023 (about +0.25 in z at z ≈ 10); production
     does too; eazy −0.013. Cause: the emulator's training spectra use Madau (1995) IGM only,
     with no Lyα damping wing. A per-band correction to Asada+24 (assuming a flat continuum
     across each band) halves the bias (+0.010) and tightens z 5.5–7 (σ_NMAD 0.0146 → 0.0128).
   - **Left after every lever:** z 5.5–7 and F444W > 28; the [OIII] ↔ [OII] (×1.34) line
     confusions are genuinely preferred by the likelihood.
   - **Zero points:** eazy's and NSS's per-band offsets agree band to band (r = 0.84). A
     model-free comparison of flat-spectrum galaxies finds the catalogue's NIRCam
     short-wavelength fluxes high relative to WFC3/IR at matched wavelength: F125W − F115W
     +0.08–0.09 mag in UDS, +0.04–0.06 in COSMOS, +0.05–0.07 in EGS; F160W − F150W +0.055 in UDS,
     +0.03–0.04 in COSMOS and EGS.
   - **HST against JWST, checked again 2026-12-07:** each catalogue HST magnitude against the
     value expected from the two neighbouring JWST bands (27,629 galaxies for F125W and 37,982 for F160W over the three fields, S/N > 20,
     mag < 25). HST is fainter in every case (mag, UDS / COSMOS / EGS):

     | Band | Straight line between the JWST bands | Shape of eazy's best-fit model |
     |---|---|---|
     | F125W | +0.088 / +0.066 / +0.076 | +0.099 / +0.079 / +0.089 |
     | F160W | +0.064 / +0.052 / +0.057 | +0.071 / +0.057 / +0.065 |

     The straight-line recipe applied to model spectra is off by only −0.01 mag, so the offset is
     not an artefact of the recipe. eazy's own zero-point corrections agree: JWST F115W, F150W,
     F200W × 0.93–0.955, HST F125W, F160W × 1.00–1.02. Only the relative offset is known, not
     which telescope is right: a catalogue question for Wren (§7); not acted on in the fits.
   - **Not yet done:** the stage-2 refits with the five priors Wren chose (M5 bullet above),
     judged only after item 4b's fix (the 57-galaxy refit
     list, private `benchmark/v45/diag/refit_candidates.csv`, has been refitted with M5's
     priors, above; the damping-wing correction is still to be refitted on it); what the new
     mass prior does to mass posteriors; a test on a random photometric sample (the spec-z sample has only 28 galaxies at F444W > 28 with
     z < 1.5, exactly those a flat mass prior could push high). With the A_V cap on, the
     top-hat's effective log M prior is not flat (item 21). A
     note to Joel on the damping wing and the mass prior is drafted (private
     `note_joel_dampingwing_flatM.md`; §7).

**C. Production engineering**

7. **Bring memory down. PROFILED 2026-11-11** (Blanca job 29475943, Gold 5418Y, 16 fits of
   1212906 and 1152437 at the defaults; kit `blanca/memprof/`; outputs private,
   `nss_private_handoff/results/memprof/`). Peak RSS ~1.6–2.0 GB per fit, but the data the
   fit actually holds is only 0.15–0.35 GB (0.6 GB at the end). The rest:
   - **The JAX/XLA compile of the NSS step** (~28 s, also ~6–8% of fit time): ~0.85 GB in use
     at its peak, which sets a per-fit floor of ~1.25 GB private memory. Compiling the
     prior-start batch function adds ~0.35 GB transiently.
   - **glibc keeps what the compiles free:** ~0.8 GB held free for the rest of the fit.
   - **End of the run** (`log_weights`, mass draws, theta): the large arrays grow the heap
     on top of that, +0.3–0.5 GB. This is the per-fit peak in every base run, and it scales
     with iterations.
   - Not the cause: the prior start's 20,000-row batches (0.93 GB transient, below the compile
     peak; 5,000-row batches save nothing on Linux), the kept discards (2 MB), the 10⁶ log L
     values (8 MB), `update_info` at k=32 (0.1 MB per iteration). Shared libraries: 0.16 GB,
     counted once per node.
   - glibc settings (`MALLOC_ARENA_MAX=2`, fixed 1 MiB mmap threshold, 32 MiB trim threshold)
     remove the end spike: per-fit peak 1.85 → 1.54 GB (`time -v`), outputs bitwise identical,
     but fits are ~5% slower (+1 to +12%, paired).
   - Job level: the memory cgroup peaked at 20.4 GB for 16 fits (1.27 GB per fit), set by the
     simultaneous compiles at job start. 20 seeds of one galaxy also finish together, so their
     end spikes stack (this is what ran past 30G).
   - **FIXED 2026-11-11 (committed in `6482a98`): `malloc_tools.py`**, called from
     `nss_jax.run_nss_core`: malloc_trim after the prior start and after the step compile;
     large allocations mmapped after the NSS loop. glibc only; `NSS_MALLOC_TUNING=0` turns
     it off; summaries record `malloc_tuning` and `xla_flags`.
     - **Blanca job 29478805** (Gold 5418Y; 1212906 and 1152437 × seeds 0, 1; same node and
       seeds as the reference without the fix; dust prior `mass`, the new default):
       - **outputs bitwise identical in 4/4 fits;**
       - time per iteration ×1.000 (0.993–1.006);
       - peak private memory 1.69 → 1.31 GB, `time -v` 1.81 → 1.43 GB;
       - during the NSS loop 1.32 → 0.72 GB; end of run 1.69 → 1.13 GB.
     - The per-fit peak is now the step compile (1.31 GB), at job start, when all fits
       compile at once. So a 20-fit job needs ~27 GB: `fullfit_layout.sbatch` and
       `tasklist_layout.sbatch` now ask for `--mem=32G` (was 48G). (Since 2026-12-07 40G:
       spectra share the pool and the load test measured fits at up to 1.57 GB; item 22, §5.)
     - **Every CPU type checked** (jobs 29479115–29479120, 2026-11-11; fix vs no fix, same
       galaxies and seeds, 8 fits per node). On all six types: outputs bitwise identical
       (4/4 each), time per iteration unchanged (medians ×0.98–1.007), and the peak is the
       step compile. Median peak private memory with the fix (without):
       Gold 6130 1.30 (1.80), Gold 6230 1.20 (1.58), Gold 6342 1.30 (1.83),
       E5-2680 v4 1.32 (1.86), EPYC 7452 1.23 (1.81), EPYC 7413 1.37 (1.73) GB.
       The highest single fit: 1.37 GB (EPYC 7413; `time -v` 1.49). The AVX2-only chips
       compile to no more memory than the AVX-512 ones. 20 × 1.37 = 27.4 GB, so 32G holds on
       every type (~4.5 GB headroom).
   - **XLA flags (same job, each on top of the fix):**
     - codegen split count 1, 256-bit vectors, no expensive LLVM passes: bitwise identical,
       no change in memory or speed (the Mac's 30% slowdown for no-expensive-passes doesn't
       happen on Linux).
     - AVX2 cap: 1e-13-level differences, no memory change.
     - **Legacy fusion emitters (`--xla_cpu_use_fusion_emitters=false`):** halves the step
       compile's memory. Peak 1.31 → 0.87 GB private (`time -v` 0.99 GB); compile 19% faster.
       Results differ at the 1e-13 level (same iterations and logZ; percentiles move ~1e-13
       half-widths). But each iteration is ~6% slower (+1 to +10%; on the placements where
       other fits ran ~10% fast, it is still no faster than the reference), so likely ~9%.
       Not adopted: at production scale that costs more than the memory is worth, unless memory
       turns out to be the binding constraint.
     - Timing noise: fits on some cores of the same node ran ~10% faster (prior start 55 vs
       95 s), so paired ratios are good to ~±5%.
   - Under 1 GB without a slowdown: a persistent compilation cache with the photometry passed
     as arguments rather than constants (with item 10). It would also save the ~28 s compile
     per fit (~6–8% of fit time). (Item 10, merged 2026-12-08, passes the photometry as an
     argument and compiles once per worker process, which removes the compile for every fit
     after a worker's first; per-fit memory did not fall: 1.48 GB median, 1.77 max on Blanca.)
   - **In production use (dust-prior validation, 2026-11-11, 1490 fits on the fast node types,
     malloc tuning on):** no failures; peak RSS per fit median 1.42 GB, max 1.55, against median
     1.71 / max 2.07 in the earlier dust48 run without it (different galaxies, not paired).
8. **Postprocessing: built 2026-11-13 and working end to end; not yet in its production
   form (compact format, re-weighting store, catalogue builder at scale: last bullet of this
   item).** Per-fit step + catalogue ran end to end on Blanca in the weekend
   run (item 15); the spectra step ran on one Blanca core (2.5% of a fit per galaxy) and, since
   the scale work (item 22, committed 2026-12-07), runs inside each job's pool of 20 cores as fits
   finish, at most 4 at once; jobs retry and requeue until every fit is done.
   - **At the end of every fit** (`nss_jax.py`; `--no-postprocess` turns it off),
     `postprocess_nss.py` writes ONE file, `<id>_<tag>_post.h5` (~300 KB), before the
     `.json`. It replaces the dynesty pipeline's per-galaxy `perc`/`unw`/`spec` files.
     - Percentiles (0.1–99.9, as `postprocess_parrot.py`) come from the full weighted NSS
       posterior: all 26 parameters, log fagn/agn_tau/duste_gamma, surviving stellar mass,
       MWA, SFR and sSFR over 10/30/100 Myr, SFH(t) on the old 100-point grid, and model
       photometry.
     - Cumulative formed-mass history on the same grid (mass formed before each lookback
       time, in Msun and as a fraction of the total), exact from the step SFH. It replaces
       the old `mformed_t` (formed mass of the bin containing t, which depends on bin width
       and was never collected; Wren, 2026-11-13).
     - 1,000 equal-weight draws of all of these, with each draw's own mass, its likelihood
       at that mass (efsps-photfit `FitModel.loglike`; the fit's own logl is the
       mass-integrated L′), its 10 per-bin SFRs and the bins' edges.
     - Best fit = the highest-likelihood sample; chi² uses the fit's own variance (Wren,
       2026-11-13). Observed photometry and the fit summary are stored too.
   - **One script after that:** `make_catalog_nss.py` reads each file once (process pool)
     and writes `quant_`, `sfh_`, `chains_` and `spec_<prior>.h5` (old dataset names, plus
     the E-FSPS parameters, logZ and `ok`) and the FITS catalogue with the old column names
     (+ logZ, logZ_err). Unreadable files, duplicate ids (the newest file wins) and files
     with a different band set are listed, never silent.
   - **Tests** (`test_postprocess_nss.py`; logs in the private folder): 8 production-setting
     fits on the Mac (MINERVA UDS z_spec 0.068, 0.14, 0.445, 2.09, 3.97, 6.12; one fixed-z;
     UNCOVER 58858 with mu). All PASS: per-draw likelihood = FitModel.loglike to 1e-12;
     percentiles = efsps weighted quantiles to 1e-13; stellar mass, SFR and MWA = efsps
     `derived_quantities` (float32); SFR by brute-force integration to 1e-6; SFH(t) =
     `postprocess_parrot.stepInterp` to 1e-15; cumulative formed mass = an independent
     piecewise-linear reference to 1e-14; draw medians within Monte Carlo error. The
     catalogue matches the per-galaxy files to float32, with unfitted rows masked.
     Collected files ~110 KB per galaxy, measured on 1,500 galaxies; nearly all of it is
     the 1,000 draws in `chains` (35 columns). That's about the same per galaxy as the
     dynesty spsv1.0 UDS files (chains 14.2 GB + spec 3.5 GB + quant/sfh 0.4 GB). The
     draws' per-bin SFRs and edges stay out of the collected files: they follow exactly
     from chains (`postprocess_nss.sfh_bins_from_chains`, equal to 1.5e-6). Spectra, once
     added, will grow spec_ like the old modspec_map did (11,149 pixels vs FSPS's 5,994).
   - **Cost** (Mac, one thread): 1.1–1.5 s per fit; ~70 MB peak extra memory. **On one
     Blanca core (weekend run, 1616 fits, the fits' own logs):** median 3.5 s (10–90%
     2.3–5.2 s, max 10 s), i.e. 0.6% of the fit's wall + compile time (90% 1.2%, max 1.8%).
     **At scale it is not:** in the Z1 benchmark runs (2026-11-22/23, 166 elements writing to one
     `/scratch/alpine` folder per run) the median rose to 10–30 min while most elements ran, max
     57 min, ~1.5k core-hours in all (item 20; PRODUCTION_PLAN §2 "Fast", tasks O3, O10, S6).
   - **Re-tested 2026-11-16 with the code as committed** (the same 8 Mac fits, rerun from their
     full `.npz`): postprocessing, `test_postprocess_nss.py` (all 8 PASS), spectra,
     `test_spectra_nss.py` (PASS) and `make_catalog_nss.py` (the UNCOVER galaxy is listed as
     a different band set and the fixed-z refit as a duplicate, as they should be).
   - **Spectra and rest-frame colours: built 2026-11-13** (`spectra_nss.py`), as a separate
     restartable pass, NOT inside each fit (Wren's call, 2026-11-13): E-FSPS `SpecModel`
     takes ~1.1 GB just to build and ~1.4–1.8 GB to run, which on top of each fit's ~1.4 GB
     would break the 20-fits-per-node memory budget.
     - One process per Blanca job, after the fits, as first built (`tasklist_layout.sbatch`,
       `SPECTRA=1` default; since item 22 several such processes inside the fits' pool):
       builds SpecModel once, adds to each `_post.h5` the spectrum percentiles and
       best-fit spectrum (10,992 pixels, observed f_nu per rest pixel, as
       `postprocess_parrot`'s modspec), rest-frame U V J u g i / g z / NUV r J magnitudes per
       draw, their percentiles and best-fit values under the old names, and a check of
       SpecModel photometry against the network the fit used.
     - Preemptable-safe: galaxies with spectra are skipped (without loading SpecModel when
       none is left), files are replaced atomically, stray temporary copies are removed.
       `make_catalog_nss.py` lists galaxies still without spectra (`missing_spectra.txt`);
       `spectra_nss.py --list` catches them up on any node.
     - Library: `c3k_hr-mist-afe` from E-FSPS commit cc1b132 (the photometric training
       set's), shipped as a 241 MB weights-only copy (`--make-slim`; the full one is 18 GB).
       Settings: every emulator input free, efsps-photfit's fixed values, Kriek & Conroy 2013
       dust (`dust_type` 4, KC03-style; E-FSPS's default power law, `dust_type` 0, is off by
       >1 mag), dust emission, nebular emission, AGN torus, IGM.
     - Emission lines: E-FSPS evaluates a Gaussian per (draw, pixel, line), ~85% of its time
       and most of its memory. With `eline_sigma` fixed (100 km/s) the profiles are the same
       for every draw, so `efsps_fast_lines.py` builds them once and uses a matrix product:
       same spectra to 1e-6, half the time. E-FSPS itself is unmodified.
     - Rest-frame filters: sedpy's (prosp env, 0.4.1) integration tabulated on the library
       grid (`make_restframe_filters.py` → `restframe_filters_c3k_hr.npz`): equal to sedpy
       `getSED` to 7e-15 mag.
     - **SpecModel vs the emulator: RESOLVED (Joel, 2026-11-16).** With Planck18 distances,
       SpecModel was fainter than the network by 0.09 mag at z 0.05, falling to 0 by z ≈ 4;
       WMAP9 distances (E-FSPS's default when the training set was made) halve that, so
       `spectra_nss.py` uses WMAP9. Joel ran our 22 test vectors: our SpecModel (WMAP9)
       reproduces the training-set E-FSPS to ≤ 0.002 mag on all 22, so the setup is right. The
       remaining ~0.05 mag is the **network's own error on realistic SFHs**: it was trained on
       SFR ratios uniform in ±4 and rarely saw smooth, prior-like histories; on our vectors
       its error is 0.048 mag (68%) per band, against 0.012 on its uniform held-out set. So
       spectra and rest-frame colours (exact E-FSPS) are right, and the network photometry
       the fits use carries that error. **The fix is a retrain (Joel, 2026-11-16):** mixture
       training draws instead of flat ones, ~0.02 mag expected, before the production run
       (§7); the fits change with it, so the validation gate runs on the new network
       (PRODUCTION_PLAN D7, task J1).
       The per-galaxy `phot_check` in each `_post.h5` (−0.005 to +0.052 mag median on the
       test galaxies) measures exactly this network error.
     - **IMF: Chabrier everywhere (Wren, 2026-11-16).** The training library is `imf_type` 1
       (Chabrier; Joel, 2026-11-13), so spectra are Chabrier. The surviving stellar mass uses
       a Chabrier table built with python-fsps (`build_survival_table.py --imf-type 1` →
       `surviving_fraction_mist_chabrier.npz`; `postprocess_nss.SURV_TABLE`;
       FORMAT_VERSION 3), not efsps-photfit's Kroupa table. The fit itself uses no
       IMF-dependent quantity (the mass prior is on formed mass). Independent check
       (2026-11-16): for 20 random 10-bin step SFHs the table agrees with python-fsps'
       own tabular-SFH surviving mass at `imf_type=1` to 3e-5 (median 5e-6). Chabrier
       surviving mass is 0.007–0.021 dex below the Kroupa table's. (The same check of
       efsps-photfit's Kroupa table against the local python-fsps `imf_type=2` gives up to
       3%: built with a different python-fsps/SPS_HOME, presumably. Irrelevant now; worth
       telling Joel.)
     - Tests (`test_spectra_nss.py`, 8 galaxies, all PASS): spectra = unpatched E-FSPS to
       1e-6; best-fit rest mags = sedpy getSED exactly; percentiles = the draws'; restarts
       (killed while computing / while writing: file untouched; stray copy removed next run).
     - Cost (Mac, multi-threaded): ~11 s to start (build + compile), ~5.5 s per galaxy
       (1,001 spectra, rest mags, percentiles, file rewrite), peak 1.6 GB for the process.
       Rerun 2026-11-16: 8 galaxies in 136 s wall, 19 s to start, but 447 s CPU (it uses
       several threads).
     - **One Blanca core (2026-11-16; jobs 29634675/6, 50 weekend specz1k files each, logs in
       private `results/blanca/pp_weekend/spectime_*.out`):** 0 failed. Start 26 s (build +
       compile). **Per galaxy 7.6 s on EPYC 9354 and 16.4 s on Gold 6230** (2.15×, close to
       the fits' 1.98×), i.e. **2.5% of a fit's time on both** (weekend median fit 5.15 / 10.86
       min). Peak RSS 2.5 GB (Linux, so real). `phot_check` −0.023 to +0.043 mag, the
       network error Joel measured. A JAX FutureWarning (float64 → float32 scatter inside
       E-FSPS) is harmless at the pinned jax 0.10.2.
     - **Layout problem this exposed, FIXED 2026-11-16:** one spectra process for the
       element's 100 galaxies after the fits held all 21 cores for 13–27 min with 20 idle
       (+20–35% node time instead of +2.5%). `tasklist_layout.sbatch` then ran `NSPEC` (10)
       spectra processes at once under `mpirun lb` (10 × 2.5 GB fits the 32 GB; ~2–3 min
       for 100 galaxies on a quiet filesystem; in the Z1 runs 0.7–8 min per galaxy per
       process, i.e. 7–80 min for 100, slowed by the shared filesystem like postprocessing;
       PRODUCTION_PLAN S6). **Replaced 2026-12-07 (item 22):** spectra now run inside the
       element's 20-wide pool as soon as each fit finishes, at most 4 at once, on the node's
       own disk. In the Blanca load test (2026-12-07, item 22) a spectra process peaked at
       2.8 GB median, 3.2 max, and took 15.6 s per galaxy median; the job asks for 40 GB since
       then (4 × 3.2 + 16 fits × 1.57 = 37.8 GB worst case on paper; §5). Per-galaxy files
       grow to ~680 KB (spectrum percentiles); the collected `spec_` file gets only the
       best-fit spectrum (`modspec_map`, as before), ~45 KB per galaxy.
     - Blanca setup (once): efsps env, E-FSPS source and the slim library; see
       `blanca/README.md`, "Spectra inputs".
   - **Restarts until done (2026-11-16, Wren: "if processes are interrupted, they will
     re-start until all the fits are cleanly run and post-processed").** Each task-list
     element loops until every one of its fits has a valid json, a valid `_post.h5` of the
     current format and spectra, judged from the files only (`pipeline_status.py`): passes of
     fits (or postprocessing reruns from the full `.npz` a failed postprocessing keeps), then
     parallel spectra; Slurm requeues it on preemption; it requeues itself on USR1 10 min
     before the time limit (`MAX_REQUEUE` 20); every write is atomic (`nss_jax.py` json now
     too), stale temporary files are removed; a stage that runs to its end without its output
     is counted, and after 3 such failures the fit is given up, listed, and the element exits
     1, so nothing loops forever. The `.out` now appends across restarts. Tests:
     `test_pipeline_status.py` (every damaged-file state, failure counting, give-up, exit
     codes: PASS); a Mac rehearsal of the job script itself with fake `mpirun lb`/`scontrol`
     and `blanca/chaos_monkey.sh` (5 real fits: preempted mid-fit, a truncated json, a deleted
     `_post.h5` rerun from its `.npz`, a deleted `_post.h5` + `.npz` refitted, stale temporary
     files removed, a fit and a spectra process SIGKILLed, the time-limit signal; restarts 0 →
     1 → 2, then 5/5 done: `check_restart_test.py` PASS); **on Blanca (2026-11-16, job
     29641695 on bgpu-casa1, 9 fits, `CHAOS=1`): `check_restart_test.py` PASS, 18/18.**
     Requeued with 4 fits done and 5 running; the 4 damages; a fit and a spectra process
     SIGKILLed; USR1 → self-requeue (Slurm restarts a requeued job after ~2 min); restart 2
     found 1 fit and 8 spectra missing and ended DONE 9. `scontrol` works inside the job
     (found before `module purge`). (blanca/README.md, "Restart test".) Committed 2026-11-16
     (`4f7d337`). A review the same day found what this does not yet cover at production
     scale (PRODUCTION_PLAN task O0): the exit status of `mpirun lb` is ignored, there is no
     stop when most fits of a pass fail, status scans are quadratic in files per directory,
     a hand-run status check during a run removes live temporary files, and nothing prevents
     submitting the same run twice.
   - **Not ready for production scale (review of 2026-11-16; PRODUCTION_PLAN tasks P1–P6,
     O1–O3):** ~1.08 MB and 4 files per fit (~1.8 TB and 6.5M files for 1.63M fits, against
     4.2 TB free in the permanent store; since item 22 the files are packed into one tar per
     array element, but not made smaller), where ~0.3 MB would do; no p(z) product,
     redshift-solution table or quality flags in the catalogue; the code version reads
     "unknown" in every Blanca product (fixed by O4, item 20); `catalog_runs.sbatch` handles
     only UDS and COSMOS (still so) and fails above ~50k files (fixed in item 22: it reads the
     shards and counts with `pipeline_status.py`); a format change forces refits because no samples are kept; no
     band-set switch (the reader found no MIRI columns in the current `_mophongo` catalogues
     until the MIRI reader rule of 2026-11-22, item 20).
   - The python-fsps stale-redshift bug no longer applies: nothing calls python-fsps.
   - Production jobs still pass `--no-full-npz`; if postprocessing fails, the fit writes
     the full `.npz` anyway, so `postprocess_nss.py --npz` can rerun it.
9. **Port into a fork of efsps-photfit** (under `wrensuess`; never commit to Joel's repo).
10. **A driver that runs many galaxies per process** (PRODUCTION_PLAN tasks S2, S3). **DONE:
    built 2026-12-07, tested on the Mac and on Blanca; committed (`aebc1fc`), merged into
    `nss-efsps` 2026-12-08.**
    - **Before:** the fixed cost per fit, measured on the second Blanca run (job 30166511,
      2,000 production-length fits), was 174 s of a 477 s median fit, 36%: compile 40 s, prior
      start 89 s, everything else outside sampling 48 s. That is more than the ~58–70 s (13–15%)
      estimated from the 2026-11-16 logs, because the photometry was compiled in as constants
      and every galaxy recompiled.
    - **What it does:** fits run as queue workers (`nss_jax.py --worker`, run by
      `blanca/tasklist_layout.sbatch`; layout chosen by Wren 2026-12-07, §5). Each worker
      process takes galaxies one after another from the pass's queue folder, at most
      `WORKER_FITS` (10), and keeps its compiled fitter (`fit_engine.py`), so only its first
      galaxy pays the compile. The photometry is passed in as data padded to a fixed band count,
      and every array the sampler touches has a fixed shape, so a last, shorter chunk no longer
      recompiles (S2). The emulator outputs of the 10⁶ prior draws (214 MB at 28 bands) do not
      depend on the galaxy at a fixed seed, so they are kept and reused for the next galaxy at
      the same seed; the mass integral, which needs the photometry, is recomputed per galaxy,
      so the reuse saves only the emulator's share of the prior start (~25–35% of it). Another
      band list (another catalogue) or a prior with a per-galaxy fixed z gets a new compiled
      engine, at most one per process. Each fit keeps its own files, log, status, time guard and
      exit code; a killed worker charges only the fit it was running, and a preemption charges
      nothing. The band sums of the likelihood are taken in units of each band's error, so
      padded bands are exact zeros with no mask. The one-galaxy command line is unchanged.
    - **Mac** (six galaxies z 0.12–8.5, production settings, seed 0, the code before
      (`20b31e2`, one process each) against one worker for all six): the same iterations and
      live points, logZ equal, every percentile within 8e-14 of the 16–84 width. The first
      galaxy compiles in 33 s; each later galaxy on the same engine ≤ 0.9 s; a COSMOS galaxy
      (new engine) 30 s. Tests: `test_compile_once.py` (~10 min) and the unit suites, PASS.
    - **Blanca, round 1** (jobs 30172284/30172285, one EPYC 9354 node, 114 fits each way):
      identical results, but sampling was 13% slower per iteration, so the net gain was only 3%.
      The cause was a sum over the padded bands with a mask; fixed by the unit-of-error sums
      above. The Mac had shown only a few percent of this; one Blanca core is the yardstick.
    - **Blanca, round 2, timing** (job 30186452, the code before (`20b31e2`), one process per
      fit, against job 30186453, queue workers; same node blanca-g6-u22, EPYC 9354, same time;
      114 UDS benchmark galaxies each, no spectra): all 114 pairs status ok with the same
      iterations, logZ within 2.3e-13 nats.

      | Per fit, new against old | Measured |
      |---|---|
      | process time | 369 → 308 s mean, **0.83** |
      | compile | 32 s before; 0 for every fit after a worker's first (11 s averaged over all fits here) |
      | prior start | 0.68 when the cached prior-draw outputs are reused (85 fits), 0.87 when not (29) |
      | sampling per iteration | 0.99 (16–84%: 0.97–1.01) |
      | start-up, postprocessing and writing | 26 → 4 s |

      Workers averaged ~4 fits each in this test (29 workers, 1–7 fits). **Estimate, not
      measured:** at production's 10 fits per worker, about 0.79 of the old time (~290 s per
      fit), and the fixed share of a fit falls from 36% to about 17%.
    - **Blanca, round 2, convergence** (21 galaxies × 20 seeds, production prior, spectra on;
      job 30186454, old, on Gold 6238R and job 30186455, new, on EPYC 9354; two array elements
      each, no preemptions, all 840 fits done with spectra): all 420 same-seed pairs status ok,
      the same iterations in 420 of 420, |ΔlogZ| ≤ 4.6e-13 nats, every stored percentile within
      4.4e-12 of the 16–84 width, redshift-bin weights within 2.5e-13 (§5's limits: 0.01 nats,
      1%). The two `analyze_rhat.py` logs are byte-identical, so R̂ and solution weights are
      unchanged: median R̂ 1.004; COSMOS 2137258 is still the hard case (worst R̂ 1.048,
      solution-weight scatter 0.16), as before the change. The per-fit wall times of these two
      jobs are on different CPU types and are not a speed comparison.
    - **Memory on Blanca with workers** (the 21 × 20 jobs): per fit 1.48 GB median, 1.77 GB max
      (one fit per process: 1.34, 1.52). The 1.77 GB is on workers that built a second engine
      when switching from UDS to COSMOS galaxies; one catalogue per job, as in production, gives
      1.68 GB max. Spectra processes up to 3.09 GB. Job peak (cgroup, page cache included), 20
      fits at once plus spectra: new 30.1 and 31.9 GB, old 22.3 and 22.9 GB, of `--mem 40G`;
      40G stays. Timing pair, no spectra: 25.1 GB old, 31.6 GB new.
    - The prior-draw cache hits only at the same seed: 62 hits of 420 fits in the 20-seed set.
      Production runs seed 0, so every fit after a worker's first hits.
    - **Not done:** the restart test on Blanca with workers (item 22; owner since 2026-12-08 the
      restart-test thread). Next for the same thread:
      the dropped-posterior fix (item 4b), as a separate change.
    - Private: `nss_private_handoff/results/s2s3_compile_once/` (the Blanca analysis in
      `analysis/`: `s3_timing_r2_output.txt`, `s3_timing_blanca_r2.png`, `conv21_r2_output.txt`,
      `conv21_r2_blanca.png`, `conv21_rhat_{old,new}.log`).
11. **Checkpointing: not planned.** Since 2026-11-16 a requeued job reruns only its unfinished
    fits (item 8), so a preemption loses at most part of one fit per core.
12. **Redshift-mode flags and provenance** in the outputs: solutions found and their weights,
    code and emulator versions, settings (PRODUCTION_PLAN tasks R2, O4, P4).
13. **CPU types.** **First timings, 2026-11-11** (the memprof jobs above; production
    defaults, one core per fit, but only 8 fits on each node, so a full node may be slower).
    Median ms per NSS iteration, and the ratio to Gold 5418Y (job 29478805):
    Gold 5418Y 2211 (1.00), EPYC 7413 2273 (1.03), Gold 6342 2437 (1.10),
    EPYC 7452 2952 (1.34), Gold 6230 3003 (1.36), Gold 6130 3790 (1.71),
    E5-2680 v4 4085 (1.85). The prior start scales about the same way (53–104 s).
    EPYC 9354 not in this set. **Allowed now (2026-11-12, Wren):** EPYC 9354, Gold 5418Y,
    plus EPYC 7413 and Gold 6342 (within ~10% of the fast types). **EPYC 7452 and Gold 6230
    (~1.35×) are also decent: more nodes beats per-fit speed, so since 2026-11-13 they are in
    the default (Wren).** Blanca tags: `milan` is only the two EPYC 7413 nodes (EPYC 7713 nodes
    are tagged `epyc7713`/`epyc7713p`); `icelake` is three Gold 6342 nodes and one untimed
    32-core node. `tasklist_layout.sbatch` default:
    `epyc9354|gold5418y|5418y|milan|icelake|rome|cascadelake`. Gold 6130 and
    E5-2680 v4 (1.7–1.85×) stay out. Still to do:
    - time a full node (21 tasks) per type (PRODUCTION_PLAN task S1): in the weekend run the
      Gold 6230 was 1.98× the EPYC 9354 at full load, not the 1.36× above (item 6b);
    - the Gold 6130 slowness: 1.26× the Gold 6230 here at the same clock (earlier, 51 ms
      against 31 ms per call for the Gold 6150, where clock speed explains only 1.3× of the
      1.6×). Test an AVX2 cap (`XLA_FLAGS=--xla_cpu_max_isa=AVX2`) and the hyperthreading
      setup. This serves the "no slow node types" goal.
14. **A production spot check** (part of every production run, PRODUCTION_PLAN §6): refit a
    random ~1% of galaxies with a second seed at 52 steps and compare. It's the only way to catch, in production, galaxies harder than the 21
    tested.
15. ~~**An end-to-end test on ~1000 galaxies** through fit, postprocessing and catalogue.~~
    **Done: the weekend run (2026-11-13; Wren, 2026-11-16: it counts).** 1616/1616 fits
    finished, 0 without `_post.h5`, 0 postprocessing errors, 0 preemption restarts; 48
    catalogues built (1616 rows filled of 1616; 0 failed files, 0 duplicates; 1–17 s each);
    catalogue z_50 = the draws' median (median |d| 0.001). It ran FORMAT_VERSION 2: Kroupa
    surviving mass (0.007–0.021 dex above Chabrier) and no spectra step. Its stellar masses
    should not be used as final; redshifts and everything else are unaffected.
16. ~~Commit and push.~~ Done 2026-11-11: the convergence work and the mass-marginal default
    are committed and pushed to `origin/nss-efsps` on wrensuess/prospector_minerva (public),
    up to `d94c518`.

**D. Speed-ups (approved by Wren 2026-11-16; PRODUCTION_PLAN tasks S3–S5)**

17. **blackjax lockstep waste (S5). DONE AND MEASURED; committed (`12b3803`, new files only),
    merged into `nss-efsps` 2026-12-08; ADOPTED by Wren 2026-12-08 (§5); not yet wired into the
    fitter.** The 100
    chains run in lockstep, each pass waiting for the slowest, and only 35–38% of the
    likelihood evaluations computed are used (measured on four galaxies, z 0.1–8.5; 70–80% of
    the waste is waiting while slices shrink).
    - **The planned scheme was dropped:** several candidate points per slice step, taking the
      first valid one, would compute 4–9× more evaluations, not fewer (plain rejection needs
      4–11 draws per step where shrinking needs 2.3–3.6).
    - **Built instead: asynchronous slice chains** (`lockstep_strategy.async_strategy`): the
      same blackjax slice algorithm with the same random numbers, run so each chain advances as
      soon as it is ready instead of all 100 waiting for the slowest. Each chain visits the same
      points, so the fits are the same.
    - **Toys** (26 dimensions, 10 seeds, `test_lockstep.py`): at 130 inner steps both
      strategies are unbiased and identical; at 32 identical, with blackjax's own bias on the
      curved toy (§4 item 5).
    - **Blanca, 21 galaxies × 20 seeds, both strategies (job 30174500; 840 fits, 8 CPU
      types):** all 420 same-seed pairs agree (log Z within 1.1e-13 nats, same iterations,
      percentiles within 6e-12 of the posterior width; §5's limits are 0.01 nats and 1%); seed
      scatter, redshift-solution weights and R̂ identical; 2.63× fewer likelihood evaluations.
    - **Speed:** paired test on one EPYC 9354 core (job 30172392, 20 pairs): whole fit 1.81×
      faster (16–84% 1.75–2.01; sampling alone 2.59×). In the production layout (20 fits per
      node, the 21 × 20 run): 1.65× in total core time, from 1.47× on EPYC 7542 to 1.75× on
      EPYC 9354; 9% of pairs under 1.4×, the shortest fits, where the fixed cost (item 10)
      dominates.
    - The plan's adoption rule (≥ 1.4× on one Blanca core, convergence unchanged) is met, and
      Wren adopted S5 on 2026-12-08 (§5).
    - **Not yet done:** it runs only through the wrapper `lockstep_fit.py`; it is not wired into
      `nss_jax.py` / `fit_engine.py` (the sampler is built in one place since S2+S3,
      `fit_engine.nss_algorithm`, item 10), and it has not been run inside queue workers on
      Blanca. `diagnose_nss.py` and `profile_nss.py` read per-chain information that the new
      strategy does not return, so they need the new strategy's own recorder of what each chain
      did. Both measured gains (1.81× whole fit in the paired test, 1.65× total core time in the
      21 × 20 run) are from before the compile-once change; the S5 thread expects about 2× once
      the fixed part is cut (an estimate, not measured). No cost estimate in this file is
      rescaled for it (§3).
    - Private: `nss_private_handoff/lockstep_s5/`.
18. **Network in float32: switch built 2026-11-16 (committed 2026-11-19, off by default); 8–9% faster
    on one Blanca core.** The weights are float32 on file (the network was trained with x64 off;
    we up-cast them), so float32 hidden layers reproduce the training arithmetic.
    `jax_model.JaxLogLike(model, emu_dtype="float32")` or `NSS_EMU_DTYPE=float32`. Mac tests
    on six galaxies, z 0.12–8.5, prior draws over z 0.01–15: with the switch off everything is
    bitwise equal to the committed code; with it on the network output differs by 1e-6 mag
    median and ≤ 3e-4 mag in every z bin (emulator error 0.02–0.05 mag), log L at posterior
    draws by ≤ 5e-3 nats, no finite/non-finite flips. Costs: no bitwise equality with float64
    fits or the numpy reference, ~1e-4 nats of fine-scale noise in log L. Mac speed (which
    does not count) only 3–15% in wall time. **Matched one-core timing on bgpu-casa1
    (2026-11-16, jobs 29643430 float64 and 29643432 float32; Gold 6230, 20 fits per node,
    1197855 seeds 0–19): time per iteration ×0.914 paired by seed (16–84% 0.85–0.94), total
    wall ×0.92 (median 676 → 620 s); 125 iterations in both, logZ 538.35 ± 0.11 against
    538.30 ± 0.14, z50 and log M unchanged.** One galaxy and one CPU type. Proposed as the
    default from the configuration freeze on (PRODUCTION_PLAN task S4); Wren to confirm.
    These fits ran at 4.2 s per iteration, 1.4× the 3.0 s measured with 8 fits on a Gold 6230
    node (item 13): the full-node slowdown again.
19. **25 inner steps** would save another 17%, with a somewhat worse tail (§4). Revisit after
    the broader validation.
20. **Robustness and spec-z work of 2026-11-17/22 (R1, O0, O4 committed 2026-11-19; Z1 tools,
    the benchmark builder and the spec-z script committed in `c61fa3b`, the MIRI reader rule in
    `652a242`; data private; Blanca restart test PASS; details in
    PRODUCTION_PLAN tasks R1, O4, O0, Z1, Z1b).** Pre-commit re-run of
    every unit test on the working tree, 2026-11-19: all PASS (test_prior_start's toy "FAIL"
    lines are the standard start's known mode loss, identical to the committed log);
    postprocessing re-tested after the last edit (10 fits, all PASS); the pipeline code Blanca
    ran is byte-identical to the working tree.
    - Fit guards (R1): every fit JSON has `status` ok / timed_out / capped / nonfinite /
      bad_input; NaN-safe termination; defaults `--max-iterations 5000`, `--max-seconds 5400`;
      postprocessing only for ok; atomic, fsynced, NaN-free JSONs. `test_fit_guards.py` PASS
      (re-run independently); default path bitwise identical to the committed code.
    - Provenance (O4): code commit and dirty flag (git or `BUNDLE_INFO.txt`), library versions,
      host, CPU, Slurm ids, catalogue and emulator checksums in every JSON, `_post.h5` and
      catalogue header; catalogue gets `fit_status`, `ess`, `timed_out`.
    - Restart logic (O0): per-task exit codes, circuit breaker, truthful job exit codes,
      deep `_post.h5` checks, read-only status by hand, linear scan, `RESULTS_ROOT`, lock.
      `test_pipeline_status.py` PASS (re-run independently); Mac chaos rehearsal 31/31.
    - Spec-z truth (Z1b): DJA v4.5 grade-3 redshifts attached to the segment with most F444W
      flux within 0.10" of the spectrum (a centroid within 0.10" wins; no photo-zs in any
      decision); one source per spec-z, shreds included (the piece with most slit light,
      meeting 2026-11-18); owner more than 2" away → unassigned; possible blend = another
      segment with ≥ 20% of the aperture light; owner with `use_phot = 0` → unassigned
      (Wren 2026-11-19): 9,642 MINERVA sources, all `use_phot = 1` (71 possible blends; 335 at
      z ≥ 7, 42 at z ≥ 9); the catalogue's current z_spec has 195 extra copies on neighbours,
      8 on the wrong source, 14 different z; 1,263 new. Reproduces all of Wren's current
      verdicts (3 via by-eye overrides; COSMOS 2211016's z = 0.903 confirmed 2026-11-19; EGS
      3371994 superseded, `use_phot = 0`). Script in the repo as `dja_specz_catalog.py`
      (reproduces the private outputs byte for byte). List of spectra in the F444W area with
      no owner (1,276 spectra, 786 targets, mostly EGS `use_phot = 0`):
      `unassigned_in_f444w.csv`. Private: `nss_private_handoff/benchmark/specz_v45/`.
    - Benchmark sample (Z1), rebuilt on that truth 2026-11-19/22: 9,642 galaxies, all
      `use_phot = 1`; clean (no possible blend, no conflicting spectra, blend check possible;
      Wren 2026-11-22) 9,436; the FITS subsets keep the catalogue's values, z_spec included, and
      the truth is only in `benchmark_sample.csv`; eazy on clean 7.0% outliers, NMAD 0.014 (6.3% / 0.013 on those
      clean in the old sample too). `blanca/make_benchmark_sample.py`, `photoz_metrics.py`
      (`test_photoz_metrics.py` PASS). Fits: without MIRI (9,642, ~1.35k core-hours planned)
      and with MIRI (6,871 with usable MIRI, ~0.95k core-hours planned), submitted 2026-11-22
      (jobs 29896834, 29897295, results on `/scratch/alpine`). Fits ran at the planned speed
      (median 8.5 / 9.3 min), every one `ok`, but postprocessing
      and spectra slowed ~100× and ~10× while most elements ran (likely GPFS contention in the
      one shared run folder), so elements overran the 2 h limit and lost their in-flight fits
      at each requeue, and 52 ended as TIMEOUT without requeueing; those were resubmitted with
      an 8 h limit (jobs 29921052, 29921054), which completed both runs (9,642 and 6,871 fits;
      78 MIRI fits ran without MIRI, item 6c). Full account and the fixes: PRODUCTION_PLAN §2
      "Fast", O3, O9, O10, S6. Assessed with private `assess_z1.py`; results in item 6c. MIRI
      reader rule (D3: mophongo columns, `flag_mophongo` = 0, e = max(e, e_ap)) added
      2026-11-22; postprocessing reruns keep the fit's band set.
      Private: `nss_private_handoff/benchmark/v45/`.
    - Blanca restart test with chaos (job 29666545, 2026-11-17): **PASS**. Restarts 0–3, circuit
      breaker, preemption, damaged outputs, SIGKILLed fit, mpirun and spectra kills, USR1
      requeue; the BAD_INPUT task (R1) recorded once and not retried; exit 0. The first check
      failed only on a checker double count (one galaxy both preempted and SIGKILLed); with the
      fixed checker, re-run on the same results, every check passes. `chaos_monkey.sh` now
      SIGKILLs a fit the preemption did not hit (takes effect in the next bundle); since S2+S3
      (merged 2026-12-08, item 10) it stops, then SIGKILLs, a fit worker in the middle of a fit
      (item 22).

**E. Model configuration (raised by Wren 2026-11-23; PRODUCTION_PLAN goal 8, D8, tasks M1–M4)**

21. **One human-readable prior file per run. Built 2026-11-23 to 2026-12-07,
    committed 2026-12-07** (PRODUCTION_PLAN §4.6, M1–M3). Before it, a fit's prior came from
    five places (efsps-photfit's `config.PARAMETER_TABLE`, the presets in `nss_priors.py`,
    `dust_prior.CEILING`, efsps's `NZSFH` with the hard-coded Gallazzi+05 and SFH tables, and
    the `nss_jax.py` flags `--fagn-prior` and `--dust-prior`), then clipping to the emulator's
    range; nothing showed the final prior, the fit JSON recorded only the overrides, and
    postprocessing and spectra rebuilt the model from defaults.
    - **What exists now:** `fit_config.py` loads, checks, hashes and shows `priors/<name>.toml`,
      in the format Wren set on 2026-11-23 (§5): sections by physics, `[redshift]`, `[stars]`,
      `[dust]`, `[agn]`, `[nebular]`; the low-mass A_V cap as
      `av_cap = { mass_nodes, av_max, width }` in magnitudes of A_V next to `dust2` (or
      `"none"`); the top-hat as `logmass = { prior = "uniform", bounds = [...] }`; redshift fixed
      or free in the file (`zred = { fixed = 2.31 }` or `{ fixed = "catalog", column = "z_spec" }`).
      A file the code cannot honour is refused with a message naming the line. Files:
      `production.toml` (the default), the candidates `tophat.toml` and `afe_free.toml` (not
      adopted; M4), and the earlier settings `efsps_original.toml` and `prod_20261113.toml`;
      since M5 (merged 2026-12-08; item 6c) also the mass-function options `mass_function`
      (`"leja20"`, `"cosmos2020"`), `flat_below` and zred `prior = "galaxy_counts"`, with the
      eleven candidate files `leja20_*.toml` and `cosmos2020*.toml` (none adopted).
    - `nss_jax.py --priors FILE`; `--fagn-prior` and `--dust-prior` are removed. The fit JSON
      stores the full prior, its sha256 (independent of comments) and the final
      emulator-clipped bounds. Task lists are `CATALOG ID PRIOR SEED`, results under
      `<RUN>/<PRIOR>/`. Postprocessing, spectra, `analyze_convergence.py`, `evidence_budget.py`
      and `combine_windows.py` rebuild the model from the prior stored with the fit. A fit made
      before the prior file needs `--priors FILE`; the file is checked against the old JSON's
      recorded dust, AGN and override settings and refused on a contradiction, and a rebuild is
      refused if the fit was made with another emulator file (the md5 in its JSON).
    - **Review of 2026-12-07** (two code reviews and test runs), found and fixed: the A_V cap was
      applied only when fitting through `nss_jax.py` (now `MassMarginal` takes it from the
      model; the paths that cannot apply it refuse a capped prior file: `--mass-coord cdf`,
      `diagnose_nss.py` without `--mass-coord marginal`, `fullfit_layout.sbatch` with
      `MASSCOORD` other than `marginal`); `nss_efsps.py`'s own command-line runner is retired
      (its `build` and `summarise` stay; fits run with `nss_jax.py`); `combine_windows.py`
      weighted redshift windows with efsps's n(z) instead of the fit's own z prior; a mistake in
      `test_dust_prior.py`.
    - **Against the committed code (`652a242`):** `test_fit_config.py` holds `production.toml`
      to a reference made with that commit (`test_data/`, UNCOVER 58858, free z and fixed z 0.1,
      2, 6, 10.5): prior transforms, log L and the mass integral's log g identical, the
      mass-integrated log L′ with the cap within 1 part in 10¹². The one known difference: the
      cap width is now written 0.2172 mag and divided by 1.086, i.e. 0.19999999999999998 instead
      of 0.2 in dust2, which changes the penalty by ≤ 7 parts in 10¹⁶. `efsps_original.toml`
      gives efsps's own transform exactly. The acceptance limits are Wren's of 2026-12-07 (§5).
    - **Mac tests, 2026-12-07** (galaxies at z 0.44, 2.1, 4.0 and 6.1 where a test
      takes a galaxy): `test_fit_config`, `test_nss_priors`, `test_dust_prior`,
      `test_tabulated_mass_prior`, `test_jax_prior`, `test_jax_loglike`, `test_mass_marginal`,
      `test_linear_mass`, `test_fit_guards`, `test_pipeline_status`, `test_photoz_metrics` PASS.
      `test_postprocess_nss` and `test_spectra_nss` PASS on the six new fits of the next
      bullet. One limit in `test_postprocess_nss` was loosened (Wren, 2026-12-07): the median
      cumulative formed mass may rise with lookback time by up to 1 part in 10⁴ of its maximum
      (was 10¹²). The percentiles are interpolated between weighted samples, so tiny rises
      occur: 1.4e-5 on 1212906, the largest of the six, and the same with the committed code
      (`652a242`).
    - **Before/after comparison of six full fits** (production settings, z 0.12–8.5, same seed,
      the previous commit `652a242` against this code; judged by §5's limits of 2026-12-07): identical in all six (2026-12-07, Mac): the same number of iterations, logZ equal to the last digit and every percentile unchanged.
    - **Known, not yet done:** nothing compares a finished fit's prior hash with the current
      prior file, so editing a prior file does not invalidate finished fits in a run folder (the
      run manifest, PRODUCTION_PLAN O1). The top-hat combined with the A_V cap is not flat in
      the *effective* log M prior (the cap acts through the likelihood weight; ~3× lower below
      10⁸), which M4's report must state. M2's brute-force mass-integral test with the top-hat,
      and M3's tests, smoke fits and convergence check with `afe` free, are not run.
      `blanca/make_dust_tasks.py` keeps its old name though it now writes prior names. The Z1
      results on `/scratch` and in the private folder sit under `<RUN>/mass/` with the old task
      lists; a Z1 list written now (PRIOR `production`) must not be paired with those result
      folders, or every fit would be redone. (The two regenerated lists were deleted on
      2026-12-07 with Wren's agreement; they are rewritten when Z3 needs them.)
    - D8 (TOML, the top-hat flat in log M on [6, 12.5], `afe` uniform on [−0.2, 0.6] when free,
      the flags removed) was confirmed by Wren as built on 2026-12-07; adopting the
      top-hat or a free `afe` still follows M4's report, for which Z1's re-weighting (item 6c)
      is the first half.

**F. Running at scale (PRODUCTION_PLAN step 2: O3, O10, S6's time limit and spectra)**

22. **Node-local work and one packed file per array element. Built 2026-12-07, tested on the
    Mac; two Blanca runs of 100 elements the same day: the load test (short fits) found three
    problems, fixed; the second run (production-length fits) passed with the fixes;
    committed 2026-12-07 (the commit after `ddb1a2b`, 'Run at scale').** The answer to the Z1 runs' filesystem slowdown
    (item 8, item 20). Details and commands: `blanca/README.md` ("Where results go",
    "Restarts and retries", "Load test", "Second run"); the shard format: `shards.py`'s docstring.
    - **Where files go:** each element works on the node's own disk (`$SLURM_SCRATCH`; where
      that is unset or unusable, `/dev/shm`, with a `!!` line in the `.out`; if neither works or
      the start-up I/O check fails, the element requeues itself with that node excluded). It packs
      finished fits every 10 min, after each pass and at the end into one append-only tar plus a
      JSON index per element, `RESULTS_ROOT/<RUN>/shards/<first>-<last>.tar` and `.idx.json`.
      The index is the commit record (offset, size and checksum of each member); a repair step
      at each start cuts off a half-written append and re-checks every member.
    - **Readers:** `pipeline_status.py` and `make_catalog_nss.py` read the fits in the shards in
      place (`tar -xf` also gives the old per-file layout back); runs made before shards are
      still readable. A fit packed before its spectra is brought back to the node's disk to get
      them.
    - **Requeue:** an atomic lock against duplicate submissions (exit 7); a watchdog requeues an
      element whose shell is stuck 5 min before the limit; a node with no usable local disk is
      excluded; the time-limit handler packs before requeueing; the
      requeue counter cannot reset; an element whose lines overlap an existing shard with other
      bounds refuses to start (exit 9: never change CHUNK within a run).
    - **Time and memory:** 8 h time limit; no fit starts later than `FIT_BUDGET_S` (1800 s)
      before the time-limit signal (still a guess: in neither Blanca run did an element come
      near the limit); spectra run in the same 20-wide pool, at most `SPEC_WIDTH` (4) at once; job
      memory 40 GB since 2026-12-07 (was 32 GB; see the load test below and §5).
      Postprocessing and spectra log compute, write, fsync and rename times separately.
    - **Independent review before any cluster run:** three defects (a read error that went away
      on retry could drop good fits; the lock was not atomic; the packer read the whole task
      list, 360 MB for 720k lines) and smaller ones; all fixed, each with a test that fails on
      the old code. Pack peak memory is now 35 MB on the Mac.
    - **Tested on the Mac, all PASS:** `test_pipeline_status.py` (~1 min; 230,000 fits in 1,150
      shards read in 3.5 s); `blanca/rehearsal/rehearse.py` in chaos mode (~3–4 min: kills,
      preemption between packs, duplicate submission, a stuck shell, no local disk);
      `blanca/rehearsal/lock_race.sh` (~20 s); `blanca/rehearsal/helpers_test.sh` (~2 s); real
      fits with spectra through the job script (only Slurm faked); `make_catalog_nss.py` on the
      shards. Fit numerics unchanged: at the same seed, identical numbers, draws and products.
    - **Blanca load test, 2026-12-07 (job 30165525).** 100 elements, 2,000 fits of 200 live
      points (the first 2,000 lines of the spec-z list with seeds 0 and 1), run from
      uncommitted code (the bundle records `ddb1a2b` plus the modified files).
      - Result: 2,000 of 2,000 fits done, status ok, all with spectra; every stored file
        passes its checksum (checked again on the Mac); every element exit 0; 100 shards,
        2.07 GB in all.
      - Node types: Gold 6230 (36 elements), Gold 5418Y (17), EPYC 7452 (11), EPYC 9354
        (10), EPYC 7702 (10), EPYC 7542 (8), Gold 6258R (6), Gold 6238R (2).

      | Step | Median | Max |
      |---|---|---|
      | whole test (first start 12:24, last end 13:01) | 36 min | |
      | one element (EPYC 9354 3.6 min to Gold 6230 7.2 min) | 6.5 min | 9.6 min |
      | one pack to the shared disk | 3.8 s | 13.4 s |
      | postprocessing per fit (of which writing 0.02 s, sync 0.00 s) | 0.68 s | 4.4 s |
      | fit summary and draws written | 0.00–0.02 s | 0.09 s |
      | spectra per galaxy | 15.6 s | |
      | start-up check (writes three small files to the shared disk) | 3.5 s | 21.5 s |

      - **Conclusion:** the Z1 slowdown (postprocessing ~100×, spectra ~10×) did not appear,
        and its cause, several small files per fit in one shared folder, is removed. The
        shared disk itself was slow (the start-up check), the fits did not feel it.
      - **Not shown:** sustained load (elements lasted 4–10 min and the run 36 min, so far
        fewer than ~95 elements packed at once); shards larger than ~20 MB; the start-up check
        on a shard that already holds fits; real preemption (none happened).
    - **Three problems the load test found, fixed, tested on the Mac and confirmed in the
      second run below:**
      - The last element of an array has the array's own job id. Asking the queue for its
        time left returned a line for every queued element, so it got no time limit and its
        watchdog requeued it three times in its first minutes (no fits lost; it ran normally
        once the others had started; in a long run it would have requeued up to its limit of
        20). Now every queue, requeue and exclude call names the single element (`<array
        id>_<task>`), a missing or odd answer falls back to start + wall time, the watchdog
        never arms without a time limit, and the lock's "is the holder alive" check uses the
        same form. A rehearsal case reproduces the failure on the old script (9 watchdog
        requeues) and passes now.
      - 8 spectra processes in two elements crashed at start: arviz writes a daily stamp file
        under the home folder at import, and processes starting together collided. Others
        took their galaxies; nothing lost. Now each spectra process has its own cache folder
        on the node's disk, and one that dies prints a `!!` line in the element's `.out`.
      - Memory, measured on Blanca: spectra process 2.8 GB median, 3.2 max (2.5 assumed); fit
        1.40 median, 1.57 max (1.37 assumed); worst case on paper 4 × 3.2 + 16 × 1.57 =
        37.8 GB against the 32 GB requested. Nothing was killed. Job memory raised to 40 GB
        (Wren, 2026-12-07; §5); at most 4 spectra at once stays; each element now prints the
        peak memory Slurm charged it.
    - **Mac tests after the fixes, all PASS:** `test_pipeline_status.py`, `lock_race.sh`,
      `helpers_test.sh` (21 checks, 13 of them time-left answers), the chaos rehearsal
      (~3 min), the load rehearsal, real fits with spectra.
    - **Second Blanca run, 2026-12-07 (job 30166511).** The same 2,000 task lines with the
      production sampler settings (1000 live points), from a bundle built after the three
      fixes (code not yet committed at the time).
      - Result: 2,000 of 2,000 fits ok, all with spectra; every stored file passes its
        checksum (checked again on the Mac); every element exit 0; no warning line of any kind
        in any log. 100 shards, 2.1 GB (22 MB each; 73 fits packed twice, first without then
        with spectra).

      | Step | Median | Spread |
      |---|---|---|
      | whole run (first start 13:47, last end 14:19; up to 57 elements at once) | 32 min | |
      | one element | 11.8 min | middle 90% 8.5–20, max 30.7 |
      | one element by CPU type | EPYC 9354 9.9 min (45 elements), Gold 6230 16.5 (14) | EPYC 7452, Gold 6238R 17.5–18.1 (few elements) |
      | sampling per fit | 6.6 min | 95%: 11.5, max 28.5 |
      | whole fit process | 8.0 min | |
      | postprocessing per fit (writing 0.02 s, max 0.53; sync 0.00 s) | 2.7 s | max 6.1 s |
      | fit summary written | 0.00 s | max 0.03 s |
      | one pack to the shared disk (178 packs) | 1.0 s | max 4.3 s |
      | start-up check (three small files on the shared disk) | 1.6 s | max 3.6 s |

      - **The three fixes on real Slurm:** the last element (job id = array id) had a real
        time limit and was not requeued, and no element had a blank one; no spectra process
        crashed (no traceback in 500+ spectra logs); memory Slurm charged each job (its peak,
        file cache included) 26.6 GB median, 28.6 max of the 40 GB; per process, spectra
        2.85 GB median, 3.18 max, a fit 1.46 median, 1.72 max.
      - **Real preemption, for the first time:** 3 elements (21, 56, 59; all on one Gold 6230
        node, each ~80 s into its first pass) got SIGTERM, were requeued by Slurm, started
        again 9–15 min later on other nodes and finished with exit 0. Nothing had been packed
        yet, so a restart with fits already in the shard is still not shown on Blanca.
      - **Conclusion:** the Z1 slowdown is gone at this scale with production-length fits.
      - **Still not shown:** hours-long runs with ~95 elements at once; shards of hundreds of
        MB (many appends); the start-up check on a shard that already holds fits; the
        kill-and-restart cases; `FIT_BUDGET_S` (no element came near its time limit).
    - **Committed** after both runs, with Wren's go-ahead (2026-12-07).
    - **Fit workers since S2+S3 (merged 2026-12-08; item 10):** each pass writes one queue item
      per fit, and its fits are run by queue workers (`nss_jax.py --worker`), at most
      `WORKER_FITS` (10) per worker process; the first wave of workers takes staggered numbers
      of fits and spectra drains alternate with workers, so spectra keep pace. A worker killed
      in the middle of a fit charges only that fit; fits it had not taken stay in the queue. The
      chaos monkey, the restart checker and the Mac rehearsal follow this layout (the rehearsal
      passed with fake workers and, `--mode real`, with real ones, 8 fits, 2026-12-07). The
      scale runs above were made with one process per fit.
    - **Restart test: not passed on the code as merged.** A separate session has uncommitted
      restart-test edits in the `nss-efsps` worktree (2026-12-07: `blanca/README.md`,
      `chaos_monkey.sh`, `check_restart_test.py`, `rehearsal/rehearse.py`,
      `restart_test_tasks.txt`, `tasklist_layout.sbatch`), written for one fit per process: a
      start gate per fit, finding fits by process name, freezing and killing single fits. The
      S2+S3 commit changed all of those files but `restart_test_tasks.txt` for queue workers. So
      the newer chaos monkey has to be ported to queue workers (~half a day of agent work) and
      the restart test run once on Blanca on the merged code (~1–1.5 h on bgpu-casa1). The
      result of the restart-test jobs submitted 2026-12-07 with the old layout (30166994,
      30166982) is not recorded with the coordinator. **Owner since 2026-12-08:** a new thread, "NSS restart test on queue workers" (Wren, 2026-12-08; branch cut from `aebc1fc`),
      which ports those edits to queue workers, rehearses on the Mac and prepares the Blanca run
      for Wren to start.
    - **Next:** that port and the restart test with `CHAOS=1` on the merged code, by the
      restart-test thread. Then the order of PRODUCTION_PLAN §6 as before.

**Fixed cost per fit:** measured on the second Blanca run at 174 s of a 477 s median fit
(36%: compile 40 s, prior start 89 s, other 48 s; item 10), not the ~20 s of prior draws and
~26 s of start-up and compile assumed earlier. S2+S3 (item 10, merged 2026-12-08) cuts the
process time per fit to 0.83 of the old (EPYC 9354, 114 paired fits); at production's 10 fits
per worker the fixed share is expected to fall to about 17% (an estimate).

**Cost at 32 steps:** ~40–60k core-hours per 500k fits on the fast node types (production
dynesty: ~600k), i.e. ~135k for the 1.63M production fits, or ~220k at the 8.2 min median over
all allowed types (§3). Items 10, 17 and 18 and the Gold 6230 fix (item 13) are the levers;
item 17 (S5, adopted 2026-12-08, not yet wired in) is measured at 1.65× in total core time and
item 10 (S2+S3, merged) at 0.83 of the old time per fit, but these totals have not yet been
rescaled for either (§3).

## 7. Open items for other people

- **Ikki (production, `dev_curc`):**
  - add `#SBATCH --hint=nomultithread`: on hyperthreaded nodes 20 fits otherwise share ~11
    cores and run ~2× slower;
  - the python-fsps stale-redshift bug: the first `predict` after a redshift change returns
    stale output, and postprocessing calls it once per posterior sample;
  - why `target_n_effective` is 20000;
  - which config made the production SPS catalogue (AGN free, maybe MIRI).
- **Joel:**
  - before porting the NSS code into efsps-photfit, fork it under `wrensuess`. We depend on
    commit `6d5ab6d` (v0.2.1), unmodified;
  - **retrain the emulator before production** (2026-11-16), once Emilie's E-FSPS is final,
    with mixture training draws instead of flat ones (his estimate ~0.02 mag; the current
    network is off by 0.048 mag on realistic SFHs, item 8). He asks for 3–5 days' notice; we
    need it at Gate A, which as re-stated on 2026-12-07 is not before early January
    (PRODUCTION_PLAN §6). Our requests are PRODUCTION_PLAN task J1 (message drafted; Wren to
    confirm it was sent).
  - **the Lyα damping wing and the mass prior** (item 6c; note drafted, private
    `note_joel_dampingwing_flatM.md`; Wren to confirm it was sent): the emulator's training
    spectra have no damping wing, so NSS reads high at z ≥ 9; retrain with a damping-wing
    input, or apply our per-band correction to the network output? And is there a reason to
    keep the per-z-normalised mass function for photo-z fits, rather than flat log M (or the
    mass function where measured, flat below; Wren: any replacement keeps the high-mass
    cut-off)?
  - **when `afe` ≠ 0, is `logzsol` total Z or [Fe/H] in E-FSPS?** The Gallazzi+05 prior on
    `logzsol` assumes total Z; this matters only if [α/Fe] is freed (PRODUCTION_PLAN D8c, M3).
- **Wren:**
  - the AGN prior: adopted 2026-11-11 (flat1_s025, §6 item 5); implemented in NSS and committed
    2026-11-12, together with the adopted dust prior (§6 item 5b);
  - **a later discussion of model + priors (Wren, 2026-11-12):** why NSS trails production on faint
    z > 5.5 galaxies (§6 item 5b, "New, separate issue"). NSS and production differed in redshift,
    mass and dust2 priors and in the model (E-FSPS with free nebular physics vs Parrot), not only the
    sampler; the priors explained about a third of the faint-end gap. Since 2026-11-13 the z and
    mass priors match production (§6 item 6b), so a rerun shows how much of the gap remains. A
    clean best-χ² comparison of the two solutions per galaxy was proposed but not run. The Z1
    benchmark (item 6c) has since compared the two on the same galaxies: production 12.1%
    outliers against NSS 12.7% (11.9% with MIRI) on UDS+COSMOS, and found replacing the per-z
    mass prior by flat log M the largest single lever (by re-weighting; refits pending).
  - ~~confirm D8~~ **done 2026-12-07:** Wren confirmed the prior file as built (PRODUCTION_PLAN
    D8) and asked that the user guide state the options for the AGN and dust priors and why
    they are not flat (README §4). Adoption of the top-hat or a free `afe` follows M4's report;
  - ~~confirm the order of work~~ **done 2026-12-07:** Wren agreed to PRODUCTION_PLAN §6's order
    (running at scale next; up to the 2,000-core preemptable limit at once);
  - ~~run the Blanca load test~~ **done 2026-12-07** (job 30165525, item 22): passed with
    short fits; three problems found and fixed (tested on the Mac); job memory raised to
    40 GB (her decision, §5);
  - ~~the second Blanca run~~ **done 2026-12-07** (job 30166511, item 22): production-length
    fits, all ok, the three fixes held, job memory at most 28.6 GB of 40;
  - ~~go-ahead to commit and push~~ **done 2026-12-07** ("Yes, commit and push"): the scale
    work with the three fixes, `check_setup.py` and the document updates are committed;
  - ~~S2+S3's second Blanca round~~ **done 2026-12-08** (item 10): identical results, 0.83 of
    the old time per fit; committed and merged with her go-ahead;
  - **then the restart test on the merged code** (item 22; she starts the Blanca run that the
    restart-test thread prepares, after it has ported the chaos monkey to queue workers;
    ~1–1.5 h on bgpu-casa1);
  - ~~choose the mass prior(s) for the next stage of refits~~ **done 2026-12-08** (item 6c):
    production, Leja+20 flat below 10⁹, Leja+20 flat below the knee, Leja+20 × galaxy counts,
    uniform log M; Prospector-β proper by re-weighting the Leja+20 × galaxy counts fits, once
    checked; **still hers:** approving the galaxy set (it must span redshift);
  - ~~adopt S5 or not~~ **done 2026-12-08: adopted** (item 17, §5); the S5 thread wires it
    into the fitter after the merge commit;
  - ~~the dropped-posterior fix~~ **chosen 2026-12-08: the weighted resample** (item 4b);
    she starts its Blanca refit of the 368 affected Z1 fits once the S2+S3 thread has it ready;
  - the seed-noise finding (item 4c) has no owner yet;
  - **HST against JWST** (item 6c): catalogue F125W and F160W are 0.05–0.10 mag fainter than the
    neighbouring NIRCam bands predict, in every field; which telescope is right is a catalogue
    question;
  - **send the two notes to Joel** (the J1 retrain request and the damping-wing / mass-prior
    note), or confirm they were sent.

## 8. Where things live

- **Code:** `wrensuess/prospector_minerva`, branches `nss-efsps` (this folder) and
  `speedup-dynesty`, plus one branch per thread while its task is in progress (HANDOFF §7).
  efsps-photfit at `6d5ab6d`.
- **Private data and results:** `nss_private_handoff/` (MINERVA test subset, per-galaxy
  results, `PRIVATE_STATUS.md`). On Blanca, the test runs so far:
  `/projects/kasu8993/nss_blanca/nss_test/{results,logs,blanca/*.out}`. `/projects` has 27 GB
  free (2026-11-16), so production writes to `/scratch/alpine/$USER` (purged 90 days after a
  file is created) and keeps finished shards and catalogues in `/pl/active/suess-minerva/`
  (4.2 TB free, shared with Ikki); PRODUCTION_PLAN D6. Since the Z1 runs (2026-11-23) the plan
  is one packed file per element on `/scratch`, with fits writing to node-local disk (O3;
  built 2026-12-07, §6 item 22): a run's results are `RESULTS_ROOT/<RUN>/shards/`. The load
  test's shards and `.out` files (job 30165525) are in private `results/load_test/`, the second
  run's (job 30166511) in `results/load_test2/`.
  The Z1 benchmark results: `/scratch/alpine/kasu8993/nss_results/z1_v45_{nomiri,miri}/mass/`
  (made before the prior file; `mass` was the old task lists' dust column), copies in private
  `results/`; their analysis in private `benchmark/v45/`.
  Since 2026-12-07/08: S5's Blanca results and analysis in private `lockstep_s5/`; M5's
  re-weighting, the dropped-posterior evidence and the seed repeats in private
  `benchmark/v45/m5/`, its 741 refits (job 30174552) in `results/m5_refit57/`; S2+S3's
  measurements and Blanca analysis (jobs 30166511, 30172284/5, 30186452–30186455) in
  `results/s2s3_compile_once/`.
- **Plan:** [`PRODUCTION_PLAN.md`](PRODUCTION_PLAN.md). **User guide:** [`README.md`](README.md)
  (draft, 2026-12-07; prior options and fit workers updated 2026-12-08).
- **Environments:** Linux and Apple silicon use the pip recipe in HANDOFF §3; an Intel Mac uses
  the conda-forge recipe there. Blanca: `/projects/kasu8993/software/anaconda/envs/nss`.
- **Old-Mac only, not on the current machine:** the dynesty speed-up worktree and its
  `speedup_runs/` test data, and the per-fit NSS sample files (also on Blanca).
