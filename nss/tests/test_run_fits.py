"""Tests of run_fits.py and the sampler it runs (sampler.py). Mainly the known-answer test of
--resample-dropped (sampler.prior_start / _nss_run): the prior start's
dropped discards (the draws outside the best n_live + keep_discards) represented in the
posterior by weighted resampling.

Two toys on the 5-d unit cube, each normalised so the evidence is exactly Z = 1 (logZ = 0),
run at the production prior start (N = 1e6, n_live 1000, keep_discards 10000: only the best
1.1% of the prior draws keep positions), where much of the posterior lies in the dropped
discards, so M = 0 overweights the high peak:
  plateau  a peak (product of truncated normals, sigma 0.05 at u = 0.7), weight 0.6, on a flat
           plateau over the whole cube, weight 0.4. One mode in the NSS phase, so the run itself
           is unbiased and the stored posterior is judged against the exact one.
  twomode  a narrow high peak (sigma 0.02 at 0.7) and a broad low mode (sigma 0.15 at 0.4),
           weight 0.5 each (only ~3% of the live set is in the narrow peak at handover). M =
           10000 is judged against a keep-everything run at the same seed (--keep-discards
           N - n_live), and against the exact posterior as in 4.

  1. regenerated positions: every resampled point's position, re-evaluated, gives its stored
     log L, and is one of the draws of a keep-everything prior start (same key);
  2. M >= number dropped ("all"): the posterior equals the keep-everything run's (same samples
     and weights, up to order);
  3. per seed, M = 0 and M = 10000: iterations, logZ draws, and the rows they share identical
     (the resampling uses its own stream);
  4. plateau: over seeds, M = 10000 matches the exact posterior (peak weight, mean and
     16/50/84th percentiles of u_0) within 3 standard errors of the seed scatter, with the sampler's
     weights (each sample: the mean of its Monte Carlo weights, its expected volume element, as
     the discard phase's). M = 0 is far off; so is averaging the
     mean of the log weights instead (~0.27 nats lower for the NSS-phase points, which
     overweights the discard phase; recomputed here from the same run, see run);
  5. twomode: M = 10000 minus keep-everything, per seed, is zero within 3 standard errors;
     M = 10000 matches the exact posterior as in 4;
  6. the --mass-prior exact refusal on stub configs (top hat, cosmos2020, flat_below), and the
     option's default and its pass-through to worker mode.

    python tests/test_run_fits.py [--seeds 10] [--out JSON] [--plot PNG]
Ends RESULT: PASS or RESULT: FAIL.
"""
import argparse
import contextlib
import io
import json
import os
import sys

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from scipy import stats                                                      # noqa: E402
from scipy.special import ndtr, logsumexp                                    # noqa: E402

import run_fits                                                               # noqa: E402
import sampler                                                                # noqa: E402
from sampler import run_nss_core, prior_start                                 # noqa: E402

D = 5
#: (weight, centre, sigma) per component; sigma None = flat over the cube
TOYS = {"plateau": ((0.6, 0.7, 0.05), (0.4, None, None)),
        "twomode": ((0.5, 0.7, 0.02), (0.5, 0.4, 0.15))}
N_TOTAL, N_LIVE, KEEP, M = 1_000_000, 1000, 10000, 10000
KEYS = ("peak", "mean", "q16", "q50", "q84")

fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        fails.append(name)


def _comp_consts(toy):
    out = []
    for wt, mu, s in TOYS[toy]:
        if s is None:
            out.append((None, None, np.log(wt)))
        else:
            mass = ndtr((1 - mu) / s) - ndtr((0 - mu) / s)
            out.append((mu, s, np.log(wt) - D * (np.log(np.sqrt(2 * np.pi) * s) + np.log(mass))))
    return out


def make_loglike(toy):
    comps = _comp_consts(toy)

    def comp(u, mu, s, c):
        if s is None:
            return jnp.full(u.shape[:-1], c)
        return -0.5 * jnp.sum((u - mu) ** 2, axis=-1) / s ** 2 + c

    def loglike(u):
        return jnp.logaddexp(*(comp(u, *k) for k in comps))

    def is_peak(u):
        u = jnp.asarray(u)
        return np.asarray(comp(u, *comps[0]) > comp(u, *comps[1]))

    return loglike, is_peak


def _marg(toy):
    """The exact 1-d marginal's components: (weight, frozen scipy distribution)."""
    return [(wt, stats.uniform(0, 1) if s is None else
             stats.truncnorm((0 - mu) / s, (1 - mu) / s, loc=mu, scale=s))
            for wt, mu, s in TOYS[toy]]


def exact(toy):
    """The exact posterior of u_0 (mean, 16/50/84th percentiles) and the peak's weight by
    responsibility (the mass where the first component's term is larger; from 4e6 exact draws,
    as that boundary is not a coordinate cut)."""
    mg = _marg(toy)
    mean = sum(w * t.mean() for w, t in mg)
    grid = np.linspace(0, 1, 200001)
    cdf = sum(w * t.cdf(grid) for w, t in mg)
    q = np.interp([0.16, 0.5, 0.84], cdf, grid)
    rng = np.random.default_rng(1)
    n = 4_000_000
    k = rng.random(n) < mg[0][0]
    u = np.empty((n, D))
    for j, (_, t) in enumerate(mg):
        sel = k if j == 0 else ~k
        u[sel] = t.rvs(size=(sel.sum(), D), random_state=rng)
    _, is_peak = make_loglike(toy)
    wp = float(np.mean(np.concatenate([is_peak(u[i:i + 500000]) for i in range(0, n, 500000)])))
    return dict(peak=wp, mean=float(mean), q16=q[0], q50=q[1], q84=q[2])


def wquant(x, w, qs=(0.16, 0.5, 0.84)):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    c /= c[-1]
    return np.interp(qs, c, x[o])


def summary_of(res, is_peak, wkey="w"):
    w = res[wkey] / res[wkey].sum()
    u0 = res["u"][:, 0]
    q = wquant(u0, w)
    ps = res["prior_start"]
    return dict(peak=float(w[is_peak(res["u"])].sum()), mean=float(np.sum(w * u0)),
                q16=q[0], q50=q[1], q84=q[2], logZ=float(np.mean(res["logz_draws"])),
                drop=10 ** ps["log10_weight_fraction_dropped_discards"],
                unrep=ps["weight_fraction_unrepresented"], n_res=ps["n_dropped_resampled"],
                iterations=res["iterations"])


def run(loglike, seed, m, n_total=N_TOTAL, n_live=N_LIVE, keep=KEEP):
    """run_nss_core at the toy settings. Also res["w_geo"]: the same posterior with each NSS-phase
    point weighted by the mean of the log of its Monte Carlo weights instead of the mean of the
    weights (the sampler's). A diagnostic of the weight-combination step only (read through a
    wrapper of log_weights_fixed that returns its result unchanged); the X_h scaling's own
    scatter (0.03 in log) is left out of it."""
    cap = {}
    orig = sampler.log_weights_fixed

    def hook(*a, **k):
        out = orig(*a, **k)
        cap["lw"] = np.asarray(out)
        return out
    sampler.log_weights_fixed = hook
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            res = run_nss_core(loglike, D, n_live, 100, 3 * D, seed, n_prior_start=n_total,
                               keep_discards=keep, log_every=10 ** 9, resample_dropped=m)
    finally:
        sampler.log_weights_fixed = orig
    lw = cap["lw"]
    gap = logsumexp(lw, axis=1) - np.log(lw.shape[1]) - lw.mean(axis=1)
    nk = res["prior_start"]["n_discards_with_positions"]
    with np.errstate(divide="ignore"):
        la = np.log(res["w"])
    la[nk:nk + gap.size] -= gap
    w = np.exp(la - la.max())
    res["w_geo"] = w / w.sum()
    res["jensen_gap"] = float(np.sum(res["w"][nk:nk + gap.size] * gap) / res["w"][nk:nk + gap.size].sum())
    return res


def identical(r0, r1):
    """M = 0 run r0 and M > 0 run r1: same iterations, logZ draws, shared rows, and the shared
    rows' weights the same up to the overall normalisation."""
    n0 = r0["u"].shape[0]
    same = (r0["iterations"] == r1["iterations"]
            and np.array_equal(r0["logz_draws"], r1["logz_draws"])
            and np.array_equal(r0["u"], r1["u"][:n0]) and np.array_equal(r0["logl"], r1["logl"][:n0]))
    pos = r0["w"] > 0
    rat = r1["w"][:n0][pos] / r0["w"][pos]
    return bool(same and np.allclose(rat, rat[0], rtol=1e-10, atol=0))


def test_positions(loglike):
    f = jax.jit(jax.vmap(loglike))
    key = jax.random.PRNGKey(5)
    n_total, n_live, keep, batch = 50000, 100, 1000, 20000      # last batch partial (10000 rows)

    def ev(b, u):
        return f(u)
    ps = prior_start(None, D, n_live, n_total, key, batch, keep, batch_eval=ev,
                     resample_dropped=2000)
    full = prior_start(None, D, n_live, n_total, key, batch, n_total - n_live, batch_eval=ev)
    ll = np.asarray(f(jnp.asarray(ps["res_u"])))
    check("1a resampled positions re-evaluate to their stored log L",
          np.allclose(ll, ps["res_l"], rtol=0, atol=1e-9) and ps["res_how"] == "resampled",
          f"max |dlogL| {np.max(np.abs(ll - ps['res_l'])):.1e}, {ps['res_u'].shape[0]} points")
    pos = {tuple(r) for r in full["kept_u"]}
    last = {tuple(r) for r in np.asarray(jax.random.uniform(jax.random.fold_in(key, 2), (batch, D),
                                                            dtype=jnp.float64))[:10000]}
    n_last = sum(tuple(r) in last for r in ps["res_u"])
    check("1b every resampled position is a draw of the keep-everything prior start (some from "
          "the partial last batch)", all(tuple(r) in pos for r in ps["res_u"]) and n_last > 0,
          f"{n_last} from the last batch")
    w_full = np.logaddexp.reduce(full["kept_logw"][full["kept_l"] < ps["kept_l"].min()])
    check("1c dropped weight = the keep-everything run's weight below the kept set",
          abs(w_full - ps["logw_dropped"]) < 1e-9,
          f"{w_full:.12f} vs {ps['logw_dropped']:.12f}")
    a = prior_start(None, D, n_live, n_total, key, batch, keep, batch_eval=ev)
    same = all(np.array_equal(a[k], ps[k]) for k in ("live_u", "kept_u", "kept_l", "kept_logw")) \
        and all(a[k] == ps[k] for k in ("logz_disc", "logw_dropped", "threshold", "logx_expected"))
    check("1d M = 0 and M = 2000: live set, kept discards, logZ of the discards identical", same)
    check("1e M = 0: nothing resampled", a["res_u"].shape == (0, D) and a["res_how"] == "none")


def test_all(loglike):
    n_total, n_live, keep = 20000, 200, 10000                     # 9800 dropped <= M
    r_all = run(loglike, 3, M, n_total, n_live, keep)
    r_keep = run(loglike, 3, 0, n_total, n_live, n_total - n_live)
    ok = r_all["prior_start"]["dropped_represented_by"] == "all"

    def canon(r):
        o = np.lexsort(r["u"].T[::-1])
        return r["u"][o], r["logl"][o], r["w"][o]
    a, b = canon(r_all), canon(r_keep)
    ok &= a[0].shape == b[0].shape and np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    dw = np.max(np.abs(a[2] - b[2])) / b[2].max() if ok else np.inf
    check("2  M >= dropped: same samples and weights as keeping every discard",
          ok and dw < 1e-12 and np.array_equal(r_all["logz_draws"], r_keep["logz_draws"]),
          f"{a[0].shape[0]} samples, max |dw| / max w {dw:.1e}")


def mean_se(v):
    v = np.asarray(v, float)
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--out", default=None)
    p.add_argument("--plot", default=None)
    args = p.parse_args()
    loglike, _ = make_loglike("twomode")
    test_positions(loglike)
    test_all(loglike)

    out, hist = {}, {}
    ident = True
    for toy in TOYS:
        loglike, is_peak = make_loglike(toy)
        ex = exact(toy)
        print(f"[{toy}] exact posterior: peak weight {ex['peak']:.4f}; u_0 mean {ex['mean']:.4f}, "
              f"16/50/84 {ex['q16']:.4f}, {ex['q50']:.4f}, {ex['q84']:.4f}", flush=True)
        base = (0, M, "keepall") if toy == "twomode" else (0, M)
        # str keys: "0", "10000", "keepall" = the sampler's posterior weights; "... geo" = the same
        # with the other averaging (mean of the log weights) for the NSS-phase points (run's diagnostic)
        variants = tuple(str(v) for v in base) + tuple(f"{v} geo" for v in base)
        rows = {v: [] for v in variants}
        gaps = []
        for s in range(args.seeds):
            rs = {0: run(loglike, s, 0), M: run(loglike, s, M)}
            if "keepall" in variants:
                rs["keepall"] = run(loglike, s, 0, keep=N_TOTAL - N_LIVE)
            same = identical(rs[0], rs[M])
            ident &= same
            for v in base:
                rows[str(v)].append(summary_of(rs[v], is_peak))
                rows[f"{v} geo"].append(summary_of(rs[v], is_peak, "w_geo"))
            gaps.append(rs[M]["jensen_gap"])
            if s == 0:
                hist[toy] = {v: (rs[v]["u"][:, 0], rs[v]["w"], rs[v]["w_geo"]) for v in base}
            print(f"[{toy}] seed {s}: {rs[0]['iterations']} it, logZ {rows['0'][-1]['logZ']:+.4f}, "
                  f"dropped {100 * rows['0'][-1]['drop']:.1f}%; NSS-phase weight gap arithmetic - "
                  f"geometric {gaps[-1]:.3f}; peak weight "
                  + ", ".join(f"{v} {rows[v][-1]['peak']:.4f}" for v in variants)
                  + f"; M=0 vs M={M} sampling identical {same}", flush=True)
            del rs
        o = {"exact": ex, "nss_weight_gap_mean": float(np.mean(gaps))}
        for v in variants:
            o[str(v)] = {k: dict(zip(("mean", "se"), mean_se([r[k] for r in rows[v]])))
                         for k in KEYS + ("logZ", "drop", "unrep")}
            for k in KEYS:
                m_, se = o[str(v)][k]["mean"], o[str(v)][k]["se"]
                o[str(v)][k]["z_vs_exact"] = (m_ - ex[k]) / se if se > 0 else float("inf")
            print(f"[{toy}] M = {v:12s}: " + "; ".join(
                f"{k} {o[str(v)][k]['mean']:.4f} +- {o[str(v)][k]['se']:.4f} ({o[str(v)][k]['z_vs_exact']:+.1f} SE "
                "from exact)" for k in KEYS) + f"; unrepresented {100 * o[str(v)]['unrep']['mean']:.1f}%",
                flush=True)
        if "keepall" in variants:
            o["diff_vs_keepall"] = {}
            for k in KEYS:
                d = np.array([a[k] - b[k] for a, b in zip(rows[str(M)], rows["keepall"])])
                m_, se = mean_se(d)
                o["diff_vs_keepall"][k] = dict(mean=m_, se=se, max_abs=float(np.abs(d).max()))
            print(f"[{toy}] M = {M} minus keep-everything, per seed: " + "; ".join(
                f"{k} {o['diff_vs_keepall'][k]['mean']:+.5f} +- {o['diff_vs_keepall'][k]['se']:.5f} "
                f"(max |.| {o['diff_vs_keepall'][k]['max_abs']:.5f})" for k in KEYS), flush=True)
        lz = o["0"]["logZ"]
        check(f"4/5 [{toy}] logZ unbiased (true 0)", abs(lz["mean"]) < 3 * lz["se"] + 1e-3,
              f"{lz['mean']:+.4f} +- {lz['se']:.4f}")
        out[toy] = o
    check(f"3  M = 0 vs M = {M}, every toy and seed: iterations, logZ draws, shared rows identical",
          ident)
    pl = out["plateau"]
    a = pl[str(M)]
    check(f"4a [plateau] M = {M}: peak weight, mean and 16/50/84th percentiles of u_0 within 3 SE "
          "of exact", all(abs(a[k]["z_vs_exact"]) < 3 for k in KEYS),
          ", ".join(f"{k} {a[k]['z_vs_exact']:+.1f}" for k in KEYS))
    g = pl[f"{M} geo"]
    check(f"4c [plateau] M = {M} with the old weight averaging (mean of the log weights, "
          f"{pl['nss_weight_gap_mean']:.3f} nats lower for the NSS phase) is biased: peak weight > "
          "3 SE below exact (the reason for the weight fix)", g["peak"]["z_vs_exact"] < -3,
          f"peak weight {g['peak']['mean']:.4f} vs exact {pl['exact']['peak']:.4f}; "
          + ", ".join(f"{k} {g[k]['z_vs_exact']:+.1f}" for k in KEYS) + " SE")
    check("4b [plateau] M = 0 is biased (peak weight > 3 SE above exact; the reason for this fix)",
          pl["0"]["peak"]["z_vs_exact"] > 3, f"{pl['0']['peak']['z_vs_exact']:+.1f} SE")
    dk = out["twomode"]["diff_vs_keepall"]
    # zero within 3 SE, or below 0.002 in u_0 / mode weight (the resampling noise floor with
    # M = 10000 is ~1e-3; the SE of a near-zero difference can be tiny)
    check(f"5  [twomode] M = {M} = keep-everything within 3 SE (or 0.002) per quantity",
          all(abs(dk[k]["mean"]) < max(3 * dk[k]["se"], 0.002) for k in KEYS),
          ", ".join(f"{k} {dk[k]['mean']:+.4f}" for k in KEYS))
    a = out["twomode"][str(M)]
    check(f"5b [twomode] M = {M}: within 3 SE of exact",
          all(abs(a[k]["z_vs_exact"]) < 3 for k in KEYS),
          ", ".join(f"{k} {a[k]['z_vs_exact']:+.1f}" for k in KEYS))

    test_guard()
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=1, default=float)
    if args.plot:
        plot(args.plot, hist, out)
    print("RESULT:", "PASS" if not fails else f"FAIL ({', '.join(fails)})")


def test_guard():
    class Cfg:
        mass_kind = "mass_function"

        def __init__(self, **kw):
            self.__dict__.update(kw)

        def label(self):
            return "stub prior"

    def refused(cfg, how="exact"):
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                run_fits._refuse_exact_mass_prior(cfg, how)
        except SystemExit:
            return True
        return False
    check("6a exact refused: top hat", refused(Cfg(mass_kind="uniform")))
    check("6b exact refused: mass_function cosmos2020", refused(Cfg(mass_function="cosmos2020")))
    check("6c exact refused: flat_below", refused(Cfg(flat_below=8.0)))
    check("6d exact allowed: leja20 without the new fields, and with mass_function leja20",
          not refused(Cfg()) and not refused(Cfg(mass_function="leja20", flat_below=None)))
    check("6e tabulated never refused", not any(refused(c, "tabulated") for c in (
        Cfg(mass_kind="uniform"), Cfg(mass_function="cosmos2020"), Cfg(flat_below=8.0))))
    a = run_fits.build_parser().parse_args(["--catalog", "x", "--id", "1"])
    b = run_fits.build_parser().parse_args(["--worker", "--queue", "q", "--pass-dir", "p",
                                           "--worker-id", "w", "--resample-dropped", "0"])
    check("6f --resample-dropped: default 10000; given to a worker, kept in its per-fit options",
          a.resample_dropped == 10000 and argparse.Namespace(**vars(b)).resample_dropped == 0)


def plot(path, hist, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    bins = np.linspace(0, 1, 101)
    x = 0.5 * (bins[1:] + bins[:-1])
    style = {0: ("C3", "M = 0 (old)"), M: ("C0", f"M = {M} (new)"), "keepall": ("C2", "keep all")}
    for row, toy in zip(axes, TOYS):
        dens = sum(w * t.pdf(x) for w, t in _marg(toy))
        for a, log in zip(row, (False, True)):
            a.plot(x, dens, "k-", lw=2.5, alpha=0.6, label="exact")
            for v, (u0, w, wa) in hist[toy].items():
                hh, _ = np.histogram(u0, bins, weights=w / w.sum(), density=True)
                a.step(x, hh, where="mid", color=style[v][0], label=style[v][1] + " seed 0",
                       ls="--" if v == "keepall" else "-")
                if v == M:
                    hh, _ = np.histogram(u0, bins, weights=wa / wa.sum(), density=True)
                    a.step(x, hh, where="mid", color="C1", lw=1,
                           label=style[v][1] + ", old weight averaging")
            a.set_xlabel("u_0")
            a.set_ylabel("posterior density")
            if log:
                a.set_yscale("log")
                a.set_ylim(1e-2, None)
        o = out[toy]
        t = (f"{toy}: peak weight exact {o['exact']['peak']:.3f}; M=0 {o['0']['peak']['mean']:.3f}; "
             f"M={M} {o[str(M)]['peak']['mean']:.3f}" + (f"; keep all {o['keepall']['peak']['mean']:.3f}"
                                                          if "keepall" in o else "")
             + f"; M={M} old avg. {o[f'{M} geo']['peak']['mean']:.3f}"
             + f"\n(mean of seeds); dropped {100 * o['0']['drop']['mean']:.0f}%")
        row[0].set_title(t, fontsize=9, loc="left")
        row[0].legend(fontsize=8)
    fig.suptitle("prior start 1e6, n_live 1000, keep 10000: stored posterior of u_0", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    main()
