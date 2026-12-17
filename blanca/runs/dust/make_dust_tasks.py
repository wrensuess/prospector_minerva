"""Task list for tasklist_layout.sbatch: every galaxy in the given MINERVA subset catalogues x
prior files x seeds, one line per fit:
    CATALOG ID PRIOR SEED
PRIOR names a prior file minerva_nss/prior_files/priors_<PRIOR>.toml (read_prior_file.py). Lines are
shuffled (fixed seed) so every chunk of tasklist_layout.sbatch mixes galaxies and settings.

  python blanca/runs/dust/make_dust_tasks.py [--settings production,prod_20261113] [--seeds 0,1,2] CATALOG ...
e.g. (run from the repository root)
  the 48 dust-test galaxies in production (144 fits):
    python blanca/runs/dust/make_dust_tasks.py --settings production minerva_uds_dust27.fits \
        minerva_cosmos_dust21.fits > blanca/dust48_tasks.txt
Until 2026-11-23 the third column was the dust2 ceiling kind (run_fits.py --dust-prior none, mass,
sfr, mass_sfr); the task lists of that time (dust_tasks.txt, dust48_adopted_tasks.txt,
specval_tasks.txt, ...) are history. Rerunning such a setting needs a prior file for it.
"""
import argparse
import os
import sys

import numpy as np
from astropy.io import fits

ap = argparse.ArgumentParser()
ap.add_argument("--settings", default="production",
                help="comma-separated prior-file names (minerva_nss/prior_files/priors_<name>.toml)")
ap.add_argument("--seeds", default="0,1,2", help="comma-separated")
ap.add_argument("catalogs", nargs="+")
a = ap.parse_args()
a.settings = a.settings.split(",")
here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")   # repo root
sys.path.insert(0, here)
from minerva_nss.utils import PRIOR_FILES_DIR, prior_file_name   # noqa: E402
missing = [p for p in a.settings if not os.path.exists(os.path.join(PRIOR_FILES_DIR, prior_file_name(p)))]
if missing:
    raise SystemExit(f"no prior file minerva_nss/prior_files/priors_<name>.toml for {missing}")
a.seeds = [int(v) for v in a.seeds.split(",")]
lines = [f"{cat} {int(i)} {d} {s}" for cat in a.catalogs for i in fits.open(cat)[1].data["id"]
         for d in a.settings for s in a.seeds]
rng = np.random.default_rng(11)
for k in rng.permutation(len(lines)):
    print(lines[k])
print(f"{len(lines)} tasks", file=sys.stderr)
