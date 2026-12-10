"""Tests for the A_V cap (dust_prior.py, MassMarginal(dust_cap=...), prior file entry av_cap).

1. ln w: JAX vs numpy for the production cap, the 2026-11-11 cap (prod_20261113.toml) and a
   four-node test cap, at random (dust2, M) including every node; the cap's values at the nodes
   (A_V 0.5 / 1 / 4.344 mag at log M 7 / 8 / 9 = dust2 0.46 / 0.92 / 4); flat outside the end
   nodes; above log M 8 production equals the 2026-11-11 cap; the 2026-11-11 cap by interp
   equals the explicit ramp of commit 652a242; ln w against 652a242's (width 0.2 in dust2, here
   0.2172 mag / 1.086 = 0.19999999999999998): max relative difference reported.
2. With a cap at the top of the dust2 range (no penalty anywhere), loglike is identical to
   the run without the cap (bitwise), at prior draws.
3. Mass integral with the penalty against brute force (0.0005-dex grid over the whole range), at
   prior draws and at constructed trap-like points (z ~ 0.15-0.3, dust2 1-2.5, low mass): the
   error the penalty ADDS (fast and brute force, each with minus without the penalty); the existing
   integral error without the penalty is reported alongside (STATUS.md §4, "Mass integral wrong").
4. ln C = ln E_prior[w] from prior draws (the global constant in logZ), and the fraction of
   prior volume penalised.
5. The cap travels with the model: MassMarginal(model) applies the cap of the prior the model was
   built from (bitwise the same as passing it), dust_cap="none" turns it off, a model without a
   prior is refused; the paths that cannot apply the cap refuse a prior with av_cap on
   (nss_jax.run_nss_jax with mass_coord "cdf", nss_efsps.run_nss, diagnose_nss.py --mass-coord
   cdf) and nss_efsps.py's command line is retired.

  EFSPS_PARENT=... python tests/test_dust_prior.py [--catalog minerva_uds_test9.fits --id 1197855]
Ends "RESULT: PASS" or "RESULT: FAIL ...".
"""
import argparse
import os
import sys

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # nss/: the run code, priors/, uncover_test.csv
CATS = os.path.join(os.environ["NSS_PRIVATE"], "catalogs") if os.environ.get("NSS_PRIVATE") else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")   # the private minerva_*.fits subsets: $NSS_PRIVATE/catalogs on the Mac, the top of nss_test/ in a Blanca bundle
import dust_prior as DPR
import fit_config

FAILS = []
#: the caps under test, from the prior files (their numbers live nowhere else), in dust2 units
PROD = fit_config.load(os.path.join(HERE, "priors", "production.toml")).dust_cap()
OLD = fit_config.load(os.path.join(HERE, "priors", "prod_20261113.toml")).dust_cap()
#: a four-node test cap (any number of nodes is allowed)
FOUR = {"mass_nodes": (6.5, 7.2, 8.4, 10.0), "dust2_max": (0.3, 0.5, 1.5, 4.0), "dust2_width": 0.15}


def check(name, ok, detail):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAILS.append(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", default=os.path.join(CATS, "minerva_uds_test9.fits"))
    ap.add_argument("--id", default="1197855")
    ap.add_argument("--n-acc", type=int, default=60)
    ap.add_argument("--n-prior", type=int, default=200000)
    a = ap.parse_args()
    rng = np.random.default_rng(3)

    from photometry import read_photometry
    from nss_efsps import build
    from tabulated_mass_prior import use_tabulated_mass_prior
    from mass_marginal import MassMarginal
    model = use_tabulated_mass_prior(build(read_photometry(a.catalog, [a.id])[0]))

    # 1. ln w and the cap's shape
    print("1. ln w: JAX vs numpy; the cap's nodes")
    n = 200000
    dd = rng.uniform(0, 4, n)
    MM = np.concatenate([rng.uniform(5.5, 12.5, n - 9), [6.5, 7.0, 7.2, 8.0, 8.4, 9.0, 10.0, 7.999, 9.001]])
    for lab, cap in (("production", PROD), ("2026-11-11", OLD), ("four-node", FOUR)):
        r_np = DPR.lnw_np(dd, MM, cap)
        r_jx = np.asarray(jax.jit(lambda d_, m_: DPR.lnw_jax(d_, m_, cap))(dd, MM))
        check(f"ln w {lab}: JAX vs numpy", np.max(np.abs(r_np - r_jx)) < 1e-12 and np.all(r_jx <= 0),
              f"max |d| {np.max(np.abs(r_np - r_jx)):.1e}; penalised fraction of these points {np.mean(r_jx < 0):.3f}")
    av = 1 / 1.086
    Mn = np.array([5.5, 6.0, 7.0, 7.5, 8.0, 8.5, 9.0, 11.0])
    got = DPR.ceiling_np(Mn, PROD)
    exp = np.interp(Mn, [7.0, 8.0, 9.0], [0.5 * av, av, 4.0])
    check("production nodes (A_V 0.5 at log M <= 7, 1 at 8, dust2 4 at 9)", np.allclose(got, exp, rtol=0, atol=1e-14),
          "dust2 cap at log M " + ", ".join(f"{m:g}: {c:.3f}" for m, c in zip(Mn, got)))
    hi = MM >= 8.0
    old_c, new_c = DPR.ceiling_np(MM, OLD), DPR.ceiling_np(MM, PROD)
    check("above log M 8 production = the 2026-11-11 cap", np.max(np.abs(old_c[hi] - new_c[hi])) < 1e-12,
          f"max |d| {np.max(np.abs(old_c[hi] - new_c[hi])):.1e}; below log M 8 production is lower "
          f"everywhere: {bool(np.all(new_c[~hi] <= old_c[~hi] + 1e-15))}")
    ramp = av + (4.0 - av) * np.clip((MM - 8.0) / (9.0 - 8.0), 0.0, 1.0)      # 652a242's two-node ramp
    d = np.abs(old_c - ramp)
    check("2026-11-11 cap by interp = 652a242's explicit ramp", d.max() < 1e-14,
          f"max |d| {d.max():.1e} (bitwise at {np.mean(d == 0):.4f} of the points)")
    for lab, cap, ref_c in (("production", PROD, np.interp(MM, [7.0, 8.0, 9.0], [0.5 / 1.086, av, 4.0])),
                            ("2026-11-11", OLD, ramp)):
        x = dd - ref_c
        ref = np.where(x > 0, -0.5 * (x / 0.2) ** 2, 0.0)                  # 652a242: width 0.2
        new = DPR.lnw_np(dd, MM, cap)
        pen = ref < 0
        rel = np.max(np.abs(new[pen] - ref[pen]) / np.abs(ref[pen]))
        check(f"ln w {lab} vs 652a242 (width 0.2172/1.086 vs 0.2)", rel < 1e-14,
              f"max rel |d| {rel:.1e}; dust2 width {cap['dust2_width']!r}")
    x0 = DPR.ceiling_np(np.array([3.0, 6.0, 10.5, 14.0]), FOUR)       # below 6.5, above 10
    check("flat outside the end nodes", np.array_equal(x0, [0.3, 0.3, 4.0, 4.0]), f"{x0}")

    # 2. no-penalty cap == no cap
    print("2. cap at the top of the range == no cap")
    mm0 = MassMarginal(model, dust_cap="none")
    u = rng.uniform(size=(3000, model.n_dim))
    x, m = mm0.x_from_u(u)
    l0 = np.asarray(mm0.batch_loglike(jnp.asarray(x)))
    mmk = MassMarginal(model, dust_cap=dict(PROD, dust2_max=(4.0, 4.0, 4.0)))
    lk = np.asarray(mmk.batch_loglike(jnp.asarray(x)))
    same = np.array_equal(l0, lk) or np.array_equal(np.nan_to_num(l0, neginf=-1e300), np.nan_to_num(lk, neginf=-1e300))
    check("no-penalty cap bitwise", same, f"max |d| {np.nanmax(np.abs(np.where(np.isfinite(l0), l0 - lk, 0))):.1e}")

    # 3. integral accuracy
    print("3. mass integral with the penalty vs brute force")
    grid = jnp.linspace(mm0.m_lo, mm0.m_hi, 11001)
    wlog = jnp.log(mm0._trap_w(grid))
    xs_prior = x[:a.n_acc]
    xt = x[a.n_acc:2 * a.n_acc].copy()                         # trap-like points
    from efsps_photfit.emulator import REF_LOGMASS
    zcol = mm0.x_z
    zq = np.asarray([float(mm0.pt.z_ppf(jnp.asarray(v))) for v in np.linspace(0, 1, 20001)])
    target_z = rng.uniform(0.15, 0.3, a.n_acc)
    xt[:, zcol] = np.interp(target_z, zq, np.linspace(0, 1, 20001))
    kd = [k for k, c, kind, lo, hi, args in mm0.simple if c == model.col["dust2"]][0]
    xt[:, kd] = rng.uniform(1.0, 2.5, a.n_acc) / 4.0           # dust2 uniform on [0, 4]
    for kind in ("A_V cap",):
        mmk = MassMarginal(model, dust_cap=PROD)
        f_q = jax.jit(lambda xx, g: mmk.log_q(xx, g))
        f_l = jax.jit(lambda xx, g: mmk.log_like_m(xx, g))
        f_w = jax.jit(lambda xx, g: mmk.dust_lnw(mmk.theta(xx, jnp.asarray(REF_LOGMASS)), g))
        for lab, xs in [("prior draws", xs_prior), ("trap-like", xt)]:
            ll_fast = np.asarray(mmk.batch_loglike(jnp.asarray(xs)))
            ll_nod = np.asarray(mm0.batch_loglike(jnp.asarray(xs)))
            err, err0, dpen, tail = [], [], [], []
            for xx, lf, l0_ in zip(xs, ll_fast, ll_nod):
                xx = jnp.asarray(xx)
                q = f_q(xx, grid); l = f_l(xx, grid); w = f_w(xx, grid)
                lg = float(jax.scipy.special.logsumexp(q + wlog))
                lb = float(jax.scipy.special.logsumexp(q + l + w + wlog)) - lg
                lb0 = float(jax.scipy.special.logsumexp(q + l + wlog)) - lg
                if np.isfinite(lb) and lb0 > np.max(ll_nod) - 1000:
                    err.append(abs((lf - l0_) - (lb - lb0)))      # error added by the penalty
                    err0.append(abs(l0_ - lb0))                    # existing integral error
                    dpen.append(lf - l0_)
                    # deep mass-prior tail at the peak (as in test_mass_marginal.py): the existing
                    # error there is larger, up to ~0.3 nats (STATUS.md §4, "Mass integral wrong")
                    tail.append(float(q[jnp.nanargmax(q + l)] - jnp.max(q)) < -100)
            err, err0, dpen, tail = np.array(err), np.array(err0), np.array(dpen), np.array(tail, bool)
            e0 = err0[~tail] if len(err0) else err0
            # trap-like points: 5e-3 (Wren, 2026-11-13). With the 10^6 mass floor their L q can peak
            # at log M ~ 8.0, the ceiling ramp's kink, inside the 41-point fine window; the trapezoid
            # across the kink adds up to ~2e-3 nats, on points the penalty pushes down 5-30 nats
            tol = 5e-3 if lab == "trap-like" else 1e-3
            check(f"{kind}, {lab}", len(err) > 0 and err.max() < tol,
                  f"{len(err)} points within 1000 nats; error ADDED by the penalty max {err.max() if len(err) else np.nan:.1e} nats "
                  f"(existing integral error without it, max {e0.max() if len(e0) else np.nan:.1e}, "
                  f"{tail.sum()} deep-tail points excluded: max {err0[tail].max() if tail.any() else np.nan:.1e}); "
                  f"penalty applied (median, min) {np.median(dpen) if len(dpen) else np.nan:.2f}, {dpen.min() if len(dpen) else np.nan:.2f}")

    # 4. ln C
    print("4. ln C = ln E_prior[w] (global constant in logZ), from standard prior draws")
    th = model.prior_transform(rng.uniform(size=(a.n_prior, model.n_dim)))
    mc, dc = th[:, model.col["logmass"]], th[:, model.col["dust2"]]
    w = np.exp(DPR.lnw_np(dc, mc, PROD))
    se = w.std() / np.sqrt(w.size) / w.mean()
    print(f"   ln C = {np.log(w.mean()):+.4f} (+-{se:.4f}); prior volume penalised > 2 nats "
          f"{np.mean(w < np.exp(-2)):.3f}, any {np.mean(w < 1):.3f}")
    # 5. the cap travels with the model
    print("5. the A_V cap travels with the model")
    import copy
    import subprocess
    mmd = MassMarginal(model)
    ld = np.asarray(mmd.batch_loglike(jnp.asarray(x[:500])))
    lp_ = np.asarray(MassMarginal(model, dust_cap=PROD).batch_loglike(jnp.asarray(x[:500])))
    check("MassMarginal(model) applies the prior file's cap", mmd.dust_cap == DPR.check_cap(PROD)
          and np.array_equal(ld, lp_, equal_nan=True) and not np.array_equal(ld, l0[:500], equal_nan=True),
          f"cap {mmd.dust_cap}; bitwise = dust_cap=PROD; differs from no cap at "
          f"{np.mean(ld != l0[:500]):.3f} of the points")
    check("dust_cap=\"none\" turns it off", mm0.dust_cap is None, f"cap {mm0.dust_cap}")
    bare = copy.copy(model)
    del bare.nss_prior_config
    try:
        MassMarginal(bare)
        check("a model without a prior config is refused", False, "accepted")
    except ValueError as e:
        check("a model without a prior config is refused", "av_cap" in str(e), str(e)[:90])
    from nss_jax import run_nss_jax
    import nss_efsps
    for lab, f in (("nss_jax.run_nss_jax(mass_coord=\"cdf\")",
                    lambda: run_nss_jax(model, 10, 1, 1, 0, mass_coord="cdf")),
                   ("nss_efsps.run_nss", lambda: nss_efsps.run_nss(model, 10, 1, 1, 0))):
        try:
            f()
            check(f"{lab} refuses av_cap", False, "accepted")
        except ValueError as e:
            check(f"{lab} refuses av_cap", "av_cap" in str(e), str(e)[:90])
    for lab, cmd, needle in (("nss_efsps.py (retired)", ["nss_efsps.py", "--catalog", a.catalog, "--id", a.id], "nss_jax.py"),
                             ("diagnose_nss.py --mass-coord cdf", [os.path.join("studies", "diagnose_nss.py"), "--catalog", a.catalog, "--id", a.id,
                                                                    "--mass-coord", "cdf"], "av_cap")):
        r = subprocess.run([sys.executable, os.path.join(HERE, cmd[0])] + cmd[1:], capture_output=True, text=True)
        check(f"{lab} refuses", r.returncode != 0 and needle in r.stderr,
              (r.stderr.strip().splitlines() or ["(no stderr)"])[-1][:120])
    print("\nRESULT:", "PASS" if not FAILS else "FAIL " + ", ".join(FAILS))


if __name__ == "__main__":
    main()
