"""Builder of a Blanca run input: the task list of round two of the seed-noise study.

Round two repeats round one's fits (same catalogues, ids, prior and seeds 0-9) for the bright
two-solution galaxies only, at n_live 2000 instead of the production setting. The n_live is NOT
in the task list: it is given at submission through EXTRA (EXTRA="--no-full-npz --n-live 2000"
with tasklist_layout.sbatch), so the lines are round one's lines unchanged.

Selection: the galaxies of round one's per-galaxy table (galaxies.csv, written by
analyze_seed_noise.py; private, so its path is required) with n_sol >= --min-sol (pooled
solutions over round one's seeds) and snr_tot >= --min-snr. The lines of round one's task list
whose id (2nd column) is among them are kept in their order.

Inputs
  --galaxies      round one's galaxies.csv (private; required)
  --tasks-in      round one's task list (default seed_noise_tasks.txt next to this script)
Outputs
  --out           the round-two task list (default seed_noise_nlive2000_tasks.txt next to this
                  script)
  --out-galaxies  optional private table of the chosen galaxies (field, id, stratum, z_spec,
                  snr_tot, w_minor, w_correct_std, n_flip); no default

Command (from any working directory; with the defaults it rebuilds the committed
nss/blanca/runs/seed_noise/seed_noise_nlive2000_tasks.txt, 27 galaxies x 10 seeds = 270 lines):
  python nss/blanca/runs/seed_noise/make_seed_noise_round2_tasks.py \\
      --galaxies <private>/seed_noise/blanca_run/analysis/galaxies.csv \\
      --out-galaxies <private>/seed_noise/blanca_run/round2_galaxies.csv
"""
import argparse
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
GAL_COLS = ["field", "id", "stratum", "z_spec", "snr_tot", "w_minor", "w_correct_std", "n_flip"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--galaxies", required=True, help="round one's galaxies.csv (private)")
    ap.add_argument("--tasks-in", default=os.path.join(HERE, "seed_noise_tasks.txt"))
    ap.add_argument("--out", default=os.path.join(HERE, "seed_noise_nlive2000_tasks.txt"))
    ap.add_argument("--out-galaxies", default=None, help="private table of the chosen galaxies")
    ap.add_argument("--min-sol", type=int, default=2, help="minimum n_sol")
    ap.add_argument("--min-snr", type=float, default=50.0, help="minimum snr_tot")
    a = ap.parse_args(argv)

    gal = pd.read_csv(a.galaxies)
    assert not gal.duplicated("id").any(), "an id appears twice in the galaxy table (matching is by id)"
    pick = gal[(gal.n_sol >= a.min_sol) & (gal.snr_tot >= a.min_snr)]
    ids = set(pick.id.astype(int))

    with open(a.tasks_in) as fh:
        lines = fh.read().splitlines(keepends=True)
    keep = [ln for ln in lines if ln.split() and int(ln.split()[1]) in ids]
    found = {int(ln.split()[1]) for ln in keep}
    missing = sorted(ids - found)
    assert not missing, f"chosen galaxies with no line in {a.tasks_in}: {missing}"

    with open(a.out, "w") as fh:
        fh.writelines(keep)
    if a.out_galaxies:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_galaxies)), exist_ok=True)
        pick[GAL_COLS].to_csv(a.out_galaxies, index=False)

    per = pd.Series([ln.split()[0] for ln in keep]).value_counts().sort_index()
    print(f"# galaxies with n_sol >= {a.min_sol} and snr_tot >= {a.min_snr:g}: {len(pick)} of {len(gal)}")
    print(f"# lines: {len(keep)} of {len(lines)} in {a.tasks_in}")
    print("# lines per catalogue file: " + ", ".join(f"{c} {n}" for c, n in per.items()))
    print(f"# wrote {a.out}" + (f" and {a.out_galaxies}" if a.out_galaxies else ""))


if __name__ == "__main__":
    main()
