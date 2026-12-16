"""Test of r11_missed_solutions.py (validation study R11) on one galaxy at a small setting
(n_live 50, num_delete 10, 4 inner steps, 2000 prior-start draws, 40 iterations; a few minutes):

 1. track = plain fit: a `track` run and a plain run_fits.fit_one run of the same galaxy, seed
    and settings give the same log Z (every digit), log Z error, iterations, prior-start
    threshold, and the same stored samples (u, log L, weights);
 2. the track file: one live set per iteration plus the start, the live counts per z window
    (plus the rest) sum to n_live every iteration, the deletion threshold never goes down, and
    num_delete dead points per iteration;
 3. census: its threshold equals the plain fit's prior-start threshold, and the z of its best
    n_live equal the z of the fit's first live set (the track file's z0);
 4. summary runs and writes its plot.

Default galaxy: UNCOVER 58858 of uncover_test.csv (in the repo). Outputs go to a temporary
folder (removed unless --keep).

    python studies/test_r11_missed_solutions.py [--catalog CAT --id ID] [--keep]
Ends RESULT: PASS or RESULT: FAIL.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time

import numpy as np

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the repository root
from minerva_nss.fit import fit_engine   # noqa: E402
from minerva_nss.fit import run_fits     # noqa: E402
from minerva_nss.utils import DATA_DIR   # noqa: E402
import r11_missed_solutions as r11       # noqa: E402

N_LIVE, NUM_DELETE, N_PRIOR = 50, 10, 2000
SEED = 1
SMALL = ["--n-live", str(N_LIVE), "--num-delete", str(NUM_DELETE), "--num-inner-steps", "4",
         "--n-prior-start", str(N_PRIOR), "--max-iterations", "40", "--strategy", "blackjax",
         "--seed", str(SEED), "--no-postprocess"]
WINDOWS = "0:2,2:4.5"
fails = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    if not ok:
        fails.append(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", default=os.path.join(DATA_DIR, "uncover_test.csv"))
    ap.add_argument("--id", default="58858")
    ap.add_argument("--keep", action="store_true", help="keep the temporary folder")
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="test_r11_")
    t0 = time.time()
    gal = ["--catalog", a.catalog, "--id", a.id]

    # plain fit, on its own engine registry (nothing shared with the track run)
    plain_dir = os.path.join(tmp, "plain")
    args = run_fits.build_parser().parse_args(gal + SMALL + ["--out", plain_dir, "--tag", "plain"])
    plain = run_fits.fit_one(args, t_fit0=time.time(), elapsed_from="test",
                            engines=fit_engine.EngineRegistry())
    # the same fit through track (wrapping fit_engine.ENGINES, unused so far in this process)
    track_dir = os.path.join(tmp, "track")
    tpath = r11.main(["track"] + gal + SMALL + ["--out", track_dir, "--tag", "tracked",
                                               "--track-out", track_dir])
    gid = plain["id"]
    with open(os.path.join(track_dir, f"{gid}_tracked_bb_mb.json")) as f:
        tracked = json.load(f)

    print("1. track run = plain fit")
    for k in ("logZ", "logZ_err", "iterations", "max_logL", "status"):
        check(f"1 {k}", plain[k] == tracked[k], f"plain {plain[k]!r}, track {tracked[k]!r}")
    thr_plain = plain["prior_start"]["threshold_logL"]
    check("1 prior-start threshold", thr_plain == tracked["prior_start"]["threshold_logL"],
          f"{thr_plain!r} vs {tracked['prior_start']['threshold_logL']!r}")
    npz_p = np.load(os.path.join(plain_dir, f"{gid}_plain.npz"))
    npz_t = np.load(os.path.join(track_dir, f"{gid}_tracked_bb_mb.npz"))
    for k in ("u", "logl", "w", "logz_draws"):
        check(f"1 samples {k}", np.array_equal(npz_p[k], npz_t[k]), f"shape {npz_p[k].shape}")

    print("2. the track file")
    t = np.load(tpath)
    its = int(t["iterations"])
    check("2 iterations", its == plain["iterations"], f"{its}")
    check("2 live sets", t["live_z"].shape == (its + 1, N_LIVE), f"{t['live_z'].shape}")
    counts = r11.window_counts(t["live_z"], r11.parse_windows(WINDOWS))
    check("2 counts sum to n_live", bool(np.all(counts.sum(axis=1) == N_LIVE)),
          f"windows {WINDOWS} + rest; start {counts[0].tolist()}, end {counts[-1].tolist()}")
    check("2 deletion threshold non-decreasing", bool(np.all(np.diff(t["del_logL"]) >= 0)),
          f"{t['del_logL'][0]:.2f} -> {t['del_logL'][-1]:.2f}")
    check("2 start threshold", float(t["threshold"]) == thr_plain, f"{float(t['threshold'])!r}")
    check("2 dead points", t["dead_z"].size == its * NUM_DELETE == t["dead_logL_birth"].size,
          f"{t['dead_z'].size}")
    check("2 z in prior range", bool(np.all(np.isfinite(t["live_z"])) and t["live_z"].min() >= 0),
          f"{t['live_z'].min():.3f}-{t['live_z'].max():.3f}")

    print("3. census")
    cdir = os.path.join(tmp, "census")
    r11.main(["census"] + gal + ["--seeds", str(SEED), "--n-live", str(N_LIVE),
                                 "--n-prior-start", str(N_PRIOR), "--out", cdir,
                                 "--windows", WINDOWS])
    c = np.load(os.path.join(cdir, f"{gid}_seed{SEED}_census.npz"))
    check("3 threshold = fit's", float(c["threshold"]) == thr_plain,
          f"{float(c['threshold']):.6f} vs {thr_plain:.6f}")
    check("3 N draws", c["z"].size == N_PRIOR == c["logL"].size, f"{c['z'].size}")
    zc = np.sort(c["z"][c["order"][:N_LIVE]])
    zf = np.sort(t["z0"].astype(np.float32))
    check("3 best n_live z = fit's first live set z", np.array_equal(zc, zf),
          f"max diff {np.max(np.abs(zc - zf)):.3g}")

    print("4. summary")
    r11.main(["summary", "--track", tpath, "--windows", WINDOWS])
    png = os.path.splitext(tpath)[0] + ".png"
    check("4 plot written", os.path.exists(png), png)

    if a.keep:
        print(f"outputs kept in {tmp}")
    else:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"{time.time() - t0:.0f} s")
    print("RESULT:", "PASS" if not fails else f"FAIL ({', '.join(fails)})")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
