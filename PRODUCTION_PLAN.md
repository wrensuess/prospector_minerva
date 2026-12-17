# NSS production-readiness plan

What is left, in what order, and how each piece is judged done. Measurements and the
current configuration are in [`STATUS.md`](STATUS.md); setup, the code map and the working
rules are in [`HANDOFF.md`](HANDOFF.md).

## Where we are

- **Current:** steps 1 and 2 of §5 are done. Step 3: the
  prior refits are done and the prior chosen for now is in `priors_production.toml`.
  Step 4: the run config with the band sets (O1) and the compact per-fit file (P2, P3) are
  merged; its Blanca parts are left. Step 5: the driver (O2), the catalogue builder (P5)
  and the per-fit diagnostics (R2) are merged, and the driver ran 60 fits on Blanca.
- **Next, in order:**
  1. On Blanca, both under way: the comparison of the package move (O11), and two
     submissions of one run config compared, with the per-fit file's size over many fits
     (R3). Then S1 and O3's copy.
  2. The rest of step 5: the collected products (P4), flagging suspect fits from the
     diagnostics (R12), the team documentation (P6), the runbook (O6), skipping unchanged
     band sets (S7).
  3. Gate A when Joel's emulator arrives.
- **Waiting on Wren:** the rest of the two Blanca runs above; whether the benchmark is
  fitted with broad bands only now or at Gate B (Z1).
- **Waiting on Joel:** the retrained emulator, needed at Gate A. The date, and whether its
  inputs change, are open (J1).

## 1. What production has to deliver

1. **Reliable** fits: robust to several redshift solutions, consistent if a catalogue is
   re-run.
2. **Fast** fits: hundreds of thousands of galaxies per run on Blanca, one core each.
3. **Photo-z statistics similar to eazy's**: σ_NMAD and outlier fraction, weighed at least
   equally. Individual redshifts need not match.
4. **Real galaxies out to z ≈ 11.** Every validation reports z 7–9, 9–11 and > 11
   separately; nothing is adopted that lowers the recovery of real z ≥ 9 galaxies.
5. **Products** made efficiently, stored compactly and easy for the team to use; each
   band-set catalogue complete on its own.
6. **Prior re-weighting from the stored products**, with the galaxies to refit named where
   re-weighting is not enough.
7. **Easy for a postdoc to run.**
8. **Every prior of a fit visible in one place** and changeable by a person.

### Scale

| Field | Catalogue | `use_phot = 1` | ≥ 1 MB band | any MIRI mophongo flux |
|---|---|---|---|---|
| UDS | n3.0_m3.1_v1.2.1 | 229,769 | 216,107 | 107,925 |
| COSMOS | n3.0_m3.0_v1.0.1 | 219,770 | 148,816 | 181,238 |
| EGS | n2.0_m2.1_v1.3.1 | 270,269 | 156,938 | 96,639 |
| **Total** | | **719,808** | 521,861 | 385,802 |

- **Three runs** of everything with `use_phot = 1`: BB only, BB+MB, BB+MB+MIRI. A galaxy
  whose band set does not change between runs is not refit, so **1.63M fits**. GOODS-N
  later, perhaps GOODS-S.
- **Cost (estimate, not measured at scale):** about 4 min per fit; roughly 110k core-hours
  over all allowed CPU types, 55k on the fast types (STATUS §2.2).
- **Throughput:** 2,000 preemptable cores per user, about 28,000 fits per hour: ~2.5 days
  of continuous running for 1.63M fits, more with preemptions and queue waits.
- **Storage:** 0.26 MB per fit, 0.42 TB for 1.63M fits; the permanent home has 4.2 TB free.
  The release files come to about 30 GB per field (STATUS §2.1).

## 2. Tasks by goal

| Goal | Done | In progress | Not started |
|---|---|---|---|
| Reliable | R1, R2, R8, R9, R10, R11 | R3, R7 | R4–R6, R12 |
| Fast | S2, S3, S5 | S4, S6 | S1, S7 |
| Photo-z | Z1b, Z5, M5, M6 | Z1, Z3, J1, M4 | Z2, Z4 |
| Products | P1, P2, P3, O4 | P4, P5, P6 | — |
| Re-weighting | P1, P3 | — | — |
| Easy to run | O0, O1, O4, O9, O10 | O2, O3, O5, O11, P5, P6 | O6 |
| Priors visible and changeable | M1, M2, M5, M6 | M3, M4 | — |

## 3. How results are judged

- **Band sets.** BB = every HST band, the JWST wide bands and F410M. MB = the other NIRCam
  medium bands. MIRI = the mophongo fluxes where `flag_mophongo_<band>` = 0, with error
  max(mophongo, aperture). The lists are in `read_photometry.py`. Open, for GOODS-N only:
  its pre-MINERVA F182M, F210M and F335M.
- **Same results.** A change meant not to alter the science must give meaningfully the
  same results: prior transform to 1 part in 10¹⁰; log-likelihood within 1e-8 nats; a full
  fit at the same seed with log Z within 0.01 nats and every percentile within 1% of its
  posterior width. A narrow miss goes to Wren.
- **Convergence acceptance.** On single-solution galaxies, 20 seeds, judged on the median
  over galaxies (the worst galaxy is a warning): rank-normalised R̂ < 1.01 for every
  parameter; one run's 16–84% width within 10% of a reference posterior; log Z seed
  scatter ≤ 1.5× the quoted error, else the error is inflated; the std of a redshift
  solution's weight across seeds ≤ 0.10; no wrong-z or wrong-solution runs. In practice:
  per-seed posteriors and SFHs agree by eye.
- **Photo-z.** Outlier fraction (|Δz|/(1+z) > 0.15) and σ_NMAD side by side, weighted to
  the parent spec-z pool, by z bin (7–9, 9–11, > 11 separate) and magnitude, with eazy
  alongside. Wren judges from the benchmark.
- **Everything that changes fit numbers lands before Gate A.** The validation (Gate B)
  runs once, on the frozen configuration.

## 4. Tasks

Size in brackets, for open tasks: S ≤ 1 day, M 2–4 days, L ≥ 1 week of agent work, without
Blanca turnaround. Wren or the postdoc runs every Blanca command.

### R. Reliability of each fit

| ID | Task | Done when | Status | Numbers |
|---|---|---|---|---|
| R1 | Guards: caps, NaN-safe end, a `status` per fit | — | ✓ done (`8442ac2`) | STATUS §4 |
| R2 | Per-fit diagnostics in the JSON: insertion-rank test, slice summary, redshift-solution table, using the stored posterior's solution finder [M] | solution weights on the 21 convergence galaxies match the sound finder's; insertion ranks uniform on the toy | ✓ done (`3be4b95`); the one-core cost is read off the next Blanca run | STATUS §2.1, §4 |
| R3 | Seed rule in the run config; library versions and CPU recorded per fit [S] | two submissions of one run config on one CPU type agree for 20 galaxies within §3's limits | doing: merged (`6915ece`); the Blanca check is left | STATUS §2.1 |
| R4 | Convergence in each band set: 21 galaxies × 20 seeds [M + Blanca] | §3's acceptance reported per band set | todo (Gate B) | — |
| R5 | Two-seed test on ~2,000 random `use_phot = 1` galaxies per band set [M + Blanca] | seed-pair differences in z, solution weight and log M reported by magnitude; Wren sets the pass line | todo (Gate B) | — |
| R6 | High-precision reference for ~5 galaxies (one at z > 7); the log Z error factor in the products [S + Blanca] | width criterion checked; factor in the catalogue header | todo (Gate B) | STATUS §3.2 |
| R7 | Mass integral on real faint galaxies and BB-only fits [S] | against brute force on ≥ 20 real galaxies with total S/N < 5: correcting the posterior moves log Z by < 0.01 nats and no parameter's mean by > 0.05 of its width | doing: done for BB+MB (`80bb719`); left: a faint BB-only sample, and a larger faint sample on the new emulator | STATUS §3.11 |
| R8 | Stored draws that cover the whole posterior | — | ✓ done (`0477777`) | STATUS §4 |
| R9 | Seed noise on two-solution galaxies: quoted in the products, no refit | — | ✓ done (`89b825f`, `0fe2101`); its three product columns come with P4 | STATUS §3.2 |
| R10 | Stored draws weighted by their expected volume | — | ✓ done (`0477777`) | STATUS §4 |
| R11 | Narrow solutions found by only some seeds: measured, no fix for now | — | ✓ done (`bbba4d7`) | STATUS §3.4 |
| R12 | Flag suspect fits from the per-fit diagnostics: a run-wide reader beside `pipeline_status.py` that lists outliers in the insertion-rank test, the slice chains' memory and shrinks per step, and the solution table; compares the solution tables of the 1% second-seed spot check; then flag columns for P4 [M + Blanca] | thresholds set from the first Blanca run whose JSONs hold the diagnostics; a missed narrow solution and a broken sampler are flagged in a test; Wren has looked at the pilot's flagged fits | todo (step 5; thresholds after that Blanca run) | STATUS §3.4, §3.11 |

### Z. Photo-z and the emulator

| ID | Task | Done when | Status | Numbers |
|---|---|---|---|---|
| Z1 | Standing benchmark: every Z1b spec-z on a `use_phot = 1` source, tuning and confirmation halves, one frozen metrics script, all three band sets [M + Blanca] | the script reproduces the 2026-11-16 numbers; 9,642 galaxies fitted in 3 band sets (~4.0k core-hours) | doing: two band sets fitted; the BB-only fits are left, now or at Gate B (Wren's call) | STATUS §2.4 |
| Z1b | Spec-z truth from DJA, one source per spectrum | — | ✓ done (`c61fa3b`) | STATUS §4 |
| Z2 | Per-outlier diagnosis: best χ² at the spec-z against the chosen z, for z 5.5–7 and F444W > 28 [M] | table per failure class: truth fits better / equal / worse | todo (step 3) | STATUS §3.5 |
| Z3 | Levers on photo-z, chosen on the tuning half and confirmed by refit on the other: mass priors (done), per-band zero points, a lower error floor [L] | the chosen set confirmed by refit, no z or magnitude bin worse, z ≥ 9 recovery not reduced | doing: the mass prior is chosen for now (`80bb719`); zero points and error floor not refitted | STATUS §2.4, §3.5 |
| Z4 | The z ≥ 9 bias and the chosen prior measured again on the retrained emulator, which carries the Lyα damping wing [M + Blanca] | the prior stays only if it still helps without lowering z ≥ 9 recovery | waiting on the emulator (Gate B) | STATUS §3.6, §3.7 |
| Z5 | Close-pair photo-z test for the faint end | — | ✓ done (`4a1ded1`); rerun per prior as needed, ~12 min per field | STATUS §3.5 |
| J1 | Requests to Joel for the retrain (list below) [S] | new emulator md5 in the run config; numerics tests pass on it | doing: retrain confirmed; open: the date, whether the 29 inputs and 42 bands stay, his view of the flat low-mass prior | STATUS §3.7 |

**Asked of Joel (J1):** one mixture component drawn from the Prospector-β SFH prior;
coverage to z 15; an emulator error term matching the new training; duste_gamma sampled up
to 1; one cosmology for distances and ages (Planck18 preferred); the HST bands UVIS F275W,
UVIS F336W and ACS F475W. To stay the same: the 29 parameters and ranges, the 42 bands,
Chabrier IMF, w256, the file layout.

### M. Model and priors: one prior file per run

| ID | Task | Done when | Status | Numbers |
|---|---|---|---|---|
| M1 | Prior file, loader, `show`, every rebuild from the stored prior | — | ✓ done (`ddb1a2b`) | STATUS §4 |
| M2 | Top-hat mass prior, flat in log M on [6, 12.5] (`priors_tophat.toml`) | — | ✓ done (`ddb1a2b`); adoption is M4 | STATUS §3.11 |
| M3 | Fix or free any parameter from the file; first [α/Fe] (`priors_afe_free.toml`) [S] | the prior, likelihood, postprocessing and spectra tests pass with `afe` free; smoke fits across z | doing: built; the tests with `afe` free are left | STATUS §3.11 |
| M4 | Science check before adopting M2 or M3 [S + Blanca] | report to Wren; adoption is hers | doing: photo-z by z bin, faint low-z galaxies and the shift in log M measured; left: SFR and SFH posteriors, `afe` | STATUS §2.4, §3.5 |
| M5 | Mass and redshift prior options; the one chosen for now is `priors_production.toml` | — | ✓ done (`c455cf8`, `80bb719`) | STATUS §2.4, §3.5 |
| M6 | The A_V cap and the mass prior a fit uses; the cap stays as it is | — | ✓ done (`a616d93`) | STATUS §3.5 |

### S. Speed

| ID | Task | Done when | Status | Numbers |
|---|---|---|---|---|
| S1 | Why Gold 6230 is 1.98× slower at full load: a full node per type, with and without an AVX2 cap [S + Blanca] | per-type table; flag adopted or type dropped | todo (step 4, Blanca) | STATUS §3.10 |
| S2 | Fixed chunk shapes, so the last chunk does not recompile | — | ✓ done (`aebc1fc`) | STATUS §2.2 |
| S3 | Many galaxies per process (queue workers) | — | ✓ done (`aebc1fc`) | STATUS §2.2 |
| S4 | Network hidden layers in float32, ~8% [S] | on at Gate A; Gate B reports the gain per CPU type and the agreement with float64 by z bin | built, off; switched on at Gate A | STATUS §2.2 |
| S5 | Asynchronous slice chains, the fitter's default | — | ✓ done (`12b3803`, `b37064f`) | STATUS §2.2 |
| S6 | Job-level waste: time limits, spectra in the fit pool, settings per CPU type and queue [S] | idle core-time per element < 5% in the pilot | doing: limits and spectra built (`20b31e2`); the settings per CPU type and queue are left | STATUS §2.5 |
| S7 | Skip refits for unchanged band sets, 25% of fits [S] | the driver skips them; the collector copies every product with a source-run column | todo (step 5) | — |

### O. Operations

| ID | Task | Done when | Status | Numbers |
|---|---|---|---|---|
| O0 | Restart logic: the review's faults fixed | — | ✓ done (`8442ac2`) | STATUS §4 |
| O1 | Run config with the prior-hash check; `--band-set` | — | ✓ done (`6915ece`); first run on Blanca with the driver's 60 fits | STATUS §2.1, §4 |
| O2 | The driver `nss_run.py`: `init` from the run's `config.toml`, then `submit`, `status`, `collect`, `reweight`, `qa`; safe to run again after any interruption [M–L] | a field launched, interrupted and finished with only `submit` and `status` | doing: merged (`70ee2c8`); 60 fits launched, cancelled and finished that way on Blanca; a full field is left | STATUS §2.5, §3.9 |
| O3 | Node-local writing, one shard per element; copy to `/pl/active`; space check [M–L] | status of a 230k run in seconds; nothing under `/projects`; finished shards copied | doing: built, two Blanca runs passed (`20b31e2`); the copy and the space check are left | STATUS §2.5, §3.9 |
| O4 | Bundle and provenance in every JSON and product | — | ✓ done (`8442ac2`) | STATUS §4 |
| O5 | Chaos test on `preemptable`: preemption, `mpirun` death, full disks, truncated files, duplicate submission, the requeue limit [M + Blanca] | `RESULT: PASS` on Blanca with ≥ 2 elements | doing: the one-element test passed (`62fffcb`); ≥ 2 elements at step 5 | STATUS §2.5 |
| O6 | Runbook, one page of exact commands, and a dry run [S] | the postdoc runs the pilot from the runbook alone | todo (step 5) | — |
| O9 | Blanca facts: (a) is `/pl/active` visible inside a job; (b) node-local disk per CPU type; (c) the largest job array allowed [S + Blanca] | all recorded in STATUS §5 | ✓ done: (a) visible and writable inside a job; (b) probed for most types, the job's start-up check covers the rest; (c) 1,000 elements accepted, 2,000 refused | STATUS §5 |
| O10 | A time-limit requeue that cannot get stuck | — | ✓ done (`20b31e2`) | STATUS §4 |
| O11 | Code organised by role, the run code a package at the root [M–L + Blanca] | a same-seed fit on Blanca is unchanged | doing: done on the Mac (`02dafd5`); the Blanca comparison is left, about 30 min | STATUS §3.3, §4 |

### P. Products

| ID | Task | Done when | Status | Numbers |
|---|---|---|---|---|
| P1 | Weighted posterior per fit and the re-weighting tool | — | ✓ done (`9ab8392`) | STATUS §2.6 |
| P2 | One compact per-fit file, 0.26 MB | — | ✓ done (`6419c7e`) | STATUS §2.1, §4 |
| P3 | Postprocessing regenerable from the stored posterior | — | ✓ done (`6419c7e`); regenerated percentiles differ by up to 12% of their width, so a file keeps its full-posterior ones | STATUS §4 |
| P4 | Collected products per field and band set: catalogue with quality and seed-noise columns, p(z) on a common grid, a redshift-solution table, draws, SFHs, spectra; the run name in every file name [M] | built for the pilot; reviewed by Wren | doing: the catalogue and combined files are merged with P2; left: the quality and seed-noise columns, p(z), the solution table, run names | STATUS §2.1, §3.2 |
| P5 | Catalogue builder: any field, incremental, resumable; selects fits by its catalogue [M] | a 230k field built in one job; killed and resumed in a test | doing: merged, killed and resumed in a test (`2f02cc2`); a full field in one job on Blanca is left | STATUS §2.2, §4 |
| P6 | Team documentation, a small reader module, an example notebook [S–M] | a team member loads p(z) and an SFH from the README alone | doing: the example script and notebook are merged with P2; left: columns and units, the reader module | STATUS §2.1 |

## 5. Order of work and gates

| Step | Work | Estimate | Status |
|---|---|---|---|
| 1. Prior file | M1, M2, M3's code | — | ✓ done |
| 2. Running at scale | O3, O10, S6's limits, the one-element restart test (O5), O9 | — | ✓ done |
| 3. Photo-z confirmation | The prior refits and the choice of prior (Z3, M5), Z5, Z2, M3's tests | — | doing: Z2 and M3's tests are left |
| 4. Foundations | P1–P3, O1, O11, M6, R3, R7, S1, O3's copy | — | doing: the Blanca parts are left (O11's comparison, R3's check, S1, O3's copy) |
| 5. Driver and products | O2, P4, P5, P6, O6, R2, R12, S7, the rest of S6, O5 with ≥ 2 elements | ~1½–2 weeks + Blanca chaos test | doing: O2, P5 and R2 merged; P4, P6, O6, R12 and S7 are left |
| 6. **Gate A, configuration freeze** | Joel's emulator swapped in; float32 on (S4); the HST bands mapped if the emulator has them; one commit the run config names; every numerics suite passes | not before early January | todo |
| 7. **Gate B, validation per band set** | R4, R5, R6, the Z1 benchmark with Z4, O5, S4's float32 against float64; ~54k fits, ~7k core-hours. Wren decides pass | ~1 week | todo |
| 8. **Gate C, pilot** | ~10,000 random `use_phot = 1` galaxies per field, BB+MB, run by the postdoc from the runbook, with one re-weighting demo | ~1 week | todo |
| 9. Production | One field and band set at a time: BB+MB, BB only, BB+MB+MIRI; a 1% second-seed spot check as a run of its own; QA, copy to PetaLibrary | late January at the earliest, 2–3 weeks | todo |
| 10. After | Re-weighting studies; refits of the galaxies the tool lists; GOODS-N and GOODS-S | — | — |

Before Gate A two test pass rules need a look: `test_prior_start` ends FAIL, and
`test_postprocess` misses one limit narrowly (STATUS §3.11).

## 6. Risks

- **Photo-z may stay short of eazy's with physical priors.** The gap is in multi-solution
  posteriors; the flat low-mass prior closes 1.5 of the 4 points. If it remains, Wren
  chooses between shipping and delaying (STATUS §2.4, §3.5).
- **The flat low-mass prior changes the catalogue:** two to three times as many galaxies
  at z > 7 with no truth to check them, and log M up by 0.06–0.13 dex below 10⁹; SFR and
  SFH posteriors are unmeasured (STATUS §3.5).
- **High redshift is thinly tested,** and z ≥ 9 redshifts read high until the retrained
  emulator (STATUS §3.6).
- **The retrained emulator arrives late or behaves differently.** Gate A slips with it,
  and the prior choice is confirmed again on it (STATUS §3.7).
- **Fits made before the stored-draw fixes** store biased draws; Z1's MIRI numbers inherit
  it until refitted (STATUS §3.1).
- **Seed noise on two-solution galaxies** exceeds the quoted errors, most in bright
  galaxies; it bears on Gate B's solution-weight criterion (STATUS §3.2).
- **A narrow solution missed in some seeds** leaves a fit's p(z) wrong with no sign of it:
  about 2% of seed-repeat fits, catalogue rate unknown (STATUS §3.4).
- **The shared filesystem under load.** Not yet shown: hours-long runs with ~95 elements,
  shards of ~0.3 GB, a restart with fits already packed. The pilot is the first long run.
- **Shared limits:** 2,000 preemptable cores per user; PetaLibrary space is shared; a
  narrow CPU list keeps slow types out but jobs may wait.
- **A run folder belongs to one run config.** Results made under another run config, or
  before run configs, are refused and the job stops; every run takes a new name
  (HANDOFF §7).
