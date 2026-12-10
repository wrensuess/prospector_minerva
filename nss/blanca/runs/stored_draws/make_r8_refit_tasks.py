"""Task list for the R8 refit (PRODUCTION_PLAN R8 and R10): the Z1 fits without MIRI whose
stored draws the two fixes change, refitted with the production prior at the same seed.

A fit is picked when its Z1 run ended "ok" and more than --threshold (default 1%) of its posterior
lies in the prior start (exp(logZ_discard_phase - logZ) from the fit's JSON). That covers both
fixes: the weight fix (R10) moves the stored weight of the prior-start draws, and every fit that
leaves out more than 1% of its posterior (R8) has at least that much in the prior start.

Inputs (private, read only; given on the command line):
  --z1-tasks  the Z1 no-MIRI task list (benchmark_tasks.txt: CATALOG ID TAG SEED per line)
  --z1-dir    the folder of the Z1 no-MIRI fits (<ID>_<TAG>_seed<SEED>.json)
Output:
  --out       the task list, one line per fit: CATALOG ID production SEED, sorted by
              (catalogue, id) so each array element of tasklist_layout.sbatch sees mostly one
              catalogue. Catalogue names are relative to nss_test/, as in the other task lists.

    python blanca/runs/stored_draws/make_r8_refit_tasks.py --z1-tasks BENCH/benchmark_tasks.txt \
        --z1-dir RESULTS/z1_v45_nomiri/mass --out blanca/runs/stored_draws/r8_refit_tasks.txt

Made blanca/runs/stored_draws/r8_refit_tasks.txt (1,223 fits: UDS 632, COSMOS 359, EGS 232) on 2026-12-08.
"""
import argparse
import json
import math
import os
from collections import Counter


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--z1-tasks", required=True)
    p.add_argument("--z1-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--threshold", type=float, default=0.01,
                   help="pick fits with more than this share of the posterior in the prior start")
    a = p.parse_args(argv)

    picked, why = [], Counter()
    with open(a.z1_tasks) as fh:
        tasks = [line.split() for line in fh if line.strip()]
    for cat, gid, tag, seed in tasks:
        path = os.path.join(a.z1_dir, f"{gid}_{tag}_seed{seed}.json")
        if not os.path.exists(path):
            why["no json"] += 1
            continue
        with open(path) as fh:
            j = json.load(fh)
        if j.get("status") != "ok":
            why[f"status {j.get('status')}"] += 1
            continue
        share = math.exp(j["prior_start"]["logZ_discard_phase"] - j["logZ"])
        if share > a.threshold:
            picked.append((cat, int(gid), seed))
        else:
            why["below threshold"] += 1
    picked.sort()
    with open(a.out, "w") as fh:
        for cat, gid, seed in picked:
            fh.write(f"{cat} {gid} production {seed}\n")
    fields = Counter(c.split("_")[1] for c, _, _ in picked)
    print(f"{len(tasks)} Z1 tasks; picked {len(picked)} ({dict(fields)}); not picked: {dict(why)}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
