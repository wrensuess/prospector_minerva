"""Run a production fit (run_fits.py, unchanged) with one of the update strategies (async_update.py, studies/lockstep_tools.py)
strategies in place of blackjax's, and record what every slice chain did.

  python studies/lockstep_fit.py --strategy async --levels 100 50 25 -- \\
      --catalog minerva_uds_test15.fits --id 1197855 --tag async --out <dir> [run_fits args]

--strategy blackjax   run_fits.py with blackjax's own update (no recording): the reference
--strategy lockstep   lockstep_tools.lockstep_strategy: blackjax's algorithm, copied, with
                      per-chain counters (--slice-grid N also measures the share of each
                      first slice step's bracket inside the slice, for costing other schemes)
--strategy async      async_update.async_strategy (--levels: batch
                      widths for packing the last chains; default 100 50 25)

Everything after "--" goes to run_fits.py's own argument parser, so the fit (prior file,
prior start, mass integrated out, postprocessing, the summary JSON) is the production one,
except that run_fits.py's --strategy is set to blackjax unless given there (the strategies
above are injected into blackjax.nss; run_fits.py's own default is async).
Writes <out>/<id>_<tag>_counts.npz next to the fit's files (not for blackjax):
  n_left, n_right, n_shrink   (iterations, num_delete, inner steps) evaluations per chain
                              and slice step: left / right stepping out (initial end
                              included), shrinking
  insertion                   (iterations, num_delete) rank of each new point among the
                              survivors
  passes, widths              async only: loop passes per batch width
  slice_frac, bracket_width   lockstep with --slice-grid only
  lockstep_cost, async_cost_<levels>, used   per iteration, evaluations computed by
                              blackjax's lockstep / by the async strategy / needed
"""
import argparse
import os
import sys

import numpy as np

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main():
    if "--" not in sys.argv:
        raise SystemExit("usage: lockstep_fit.py --strategy S [--levels ...] -- <run_fits args>")
    cut = sys.argv.index("--")
    own, rest = sys.argv[1:cut], sys.argv[cut + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", choices=["blackjax", "lockstep", "async"], required=True)
    ap.add_argument("--levels", type=int, nargs="+", default=[100, 50, 25])
    ap.add_argument("--slice-grid", type=int, default=0)
    a = ap.parse_args(own)
    # where run_fits.py will write (same defaults as its parser)
    fp = argparse.ArgumentParser(add_help=False)
    fp.add_argument("--id")
    fp.add_argument("--out", default="results")
    fp.add_argument("--tag", default="jax")
    fp.add_argument("--band-set", default=None)
    fp.add_argument("--strategy", default=None)
    f, _ = fp.parse_known_args(rest)
    if f.strategy is None:                       # run_fits.py defaults to async: pin blackjax
        rest = rest + ["--strategy", "blackjax"]
        f.strategy = "blackjax"
    if a.strategy != "blackjax" and f.strategy != "blackjax":
        raise SystemExit("lockstep_fit.py injects its own strategy into blackjax.nss: leave "
                         "run_fits.py's --strategy at blackjax (or run python -m "
                         "minerva_nss.fit.run_fits --strategy async directly)")

    import blackjax
    from minerva_nss.fit import run_fits
    from minerva_nss.fit.async_update import async_strategy
    from lockstep_tools import async_cost, lockstep_cost, lockstep_strategy, used_evals
    import jax

    records = []

    def recorder(info):
        records.append(jax.tree.map(np.asarray, info))

    if a.strategy != "blackjax":
        orig = blackjax.nss

        def patched(logprior_fn, loglikelihood_fn, num_inner_steps, num_delete, **kw):
            # the same caps as blackjax's own kernel (blackjax.nss defaults 10 and 100)
            caps = dict(max_expansions=kw.get("max_steps", 10),
                        max_shrinkage=kw.get("max_shrinkage", 100))
            if a.strategy == "lockstep":
                st = lockstep_strategy(logprior_fn, loglikelihood_fn, recorder=recorder,
                                       slice_grid=a.slice_grid, **caps)
            else:
                st = async_strategy(logprior_fn, loglikelihood_fn, levels=a.levels,
                                    recorder=recorder, **caps)
            return orig(logprior_fn=logprior_fn, loglikelihood_fn=loglikelihood_fn,
                        num_inner_steps=num_inner_steps, num_delete=num_delete,
                        update_strategy=st, **kw)

        blackjax.nss = patched
        print(f"[lockstep_fit] strategy {a.strategy}"
              + (f", levels {a.levels}" if a.strategy == "async" else "")
              + (f", slice grid {a.slice_grid}" if a.slice_grid else ""), flush=True)

    sys.argv = ["run_fits.py"] + rest
    run_fits.main()

    if a.strategy == "blackjax" or not records:
        return
    keys = records[0].keys()
    out = {k: np.stack([r[k] for r in records]) for k in keys}
    for k in ("n_left", "n_right", "n_shrink"):
        out[k] = out[k].astype(np.int16)
    nl, nr, ns = out["n_left"], out["n_right"], out["n_shrink"]
    out["used"] = np.array([used_evals(nl[i], nr[i], ns[i]) for i in range(len(nl))])
    if a.strategy == "async":
        # the async strategy skips a bracket end that is never expanded (j or k = 0);
        # blackjax evaluates it anyway: its counts are at least 1 on each side
        nl, nr = np.maximum(nl, 1), np.maximum(nr, 1)
        out["used_blackjax"] = np.array([used_evals(nl[i], nr[i], ns[i])
                                         for i in range(len(nl))])
    out["lockstep_cost"] = np.array([lockstep_cost(nl[i], nr[i], ns[i]) for i in range(len(nl))])
    if a.strategy == "async":
        out["async_computed"] = (out["passes"] * out["widths"]).sum(axis=1)
    out["strategy"] = a.strategy
    tag = run_fits.one_galaxy_tag(f.tag, run_fits._band_set(f))   # the fit's own file names
    path = os.path.join(f.out, f"{run_fits._norm_id(f.id)}_{tag}_counts.npz")
    np.savez_compressed(path, **out)
    used, lock = out["used"].sum(), out["lockstep_cost"].sum()
    msg = (f"[lockstep_fit] {len(nl)} iterations: evaluations needed by the chains {used:,}; "
           f"blackjax lockstep would compute {lock:,} ({used / lock:.0%} used)")
    if a.strategy == "async":
        comp = out["async_computed"].sum()
        msg += f"; async computed {comp:,} ({used / comp:.0%} used, {lock / comp:.2f}x fewer)"
    print(msg + f" -> {path}", flush=True)


if __name__ == "__main__":
    main()
