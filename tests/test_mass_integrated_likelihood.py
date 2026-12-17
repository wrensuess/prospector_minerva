"""Tests for mass_integrated_likelihood.py (mass integrated out of the likelihood; the same prior).

1. same point: a standard 26-d prior draw u -> (x, m) -> theta(x, m) equals the standard
   transform theta(u), including the clipped SFH ratios;
2. densities: p(Z | m) and the ratio offset density match 1 / (d ppf / du) of the standard
   transforms (finite differences), and each integrates to 1;
3. integral accuracy: log g(x) and log L'(x) against a brute-force 0.0005-dex mass grid over
   the whole prior range, at prior draws and at late live points of a real run; and at prior
   draws where L q peaks at a prior bound (7.0 or 12.5), against the brute force refined
   geometrically toward both bounds, judged within 40 nats of the galaxy's best fit; and for
   the same galaxy made faint (errors inflated to total S/N ~5 and ~3), at points where its
   posterior lies, judged by what correcting the posterior for the integral's error would
   change (log Z, the parameters' means), including the masses drawn by sample_logmass against
   the brute-force mass distribution at fixed x;
4. cost: time per likelihood row, against the standard 26-d likelihood.

  EFSPS_PARENT=... python tests/test_mass_integrated_likelihood.py --catalog minerva_uds_test9.fits --id 1197855 \
      [--live <diag_*.npz from diagnose_nss.py>] [--priors FILE] [--band-set bb|bb_mb|bb_mb_miri]
"""
import argparse
import os
import sys
import time

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from minerva_nss.utils import BAND_SET_NAMES
CATS = os.path.join(os.environ["NSS_PRIVATE"], "catalogs") if os.environ.get("NSS_PRIVATE") else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")   # the private minerva_*.fits subsets: $NSS_PRIVATE/catalogs on the Mac, the top of nss_test/ in a Blanca bundle


def check(name, ok, detail):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return ok


def refined_grid(m_lo, m_hi, n=11001):
    """The brute-force mass grid: n uniform points over [m_lo, m_hi] plus 4000 geometric points
    within 0.05 dex of each bound (down to 1e-12 dex; a peak or a fall at a bound can be far
    narrower than the uniform step), with the log of its trapezoid weights."""
    geo = np.logspace(-12, np.log10(0.05), 4000)
    g = np.unique(np.concatenate([np.linspace(m_lo, m_hi, n), m_lo + geo, m_hi - geo]))
    h = np.diff(g)
    wn = np.zeros(g.size)
    wn[:-1] += h / 2
    wn[1:] += h / 2
    return jnp.asarray(g), jnp.log(jnp.asarray(wn))


def brute(mm, x, n=11001, chunk=1101, edge_refine=False):
    """log g and log integral L q on a uniform n-point grid (trapezoid); edge_refine: on
    refined_grid."""
    grid = jnp.linspace(mm.m_lo, mm.m_hi, n)
    w = jnp.log(mm._trap_w(grid))
    if edge_refine:
        grid, w = refined_grid(mm.m_lo, mm.m_hi, n)
        n = grid.size
    lg, li, lqpk = [], [], []
    f_q = jax.jit(lambda xx, g: mm.log_q(xx, g))
    f_l = jax.jit(lambda xx, g: mm.log_like_m(xx, g))
    for xx in x:
        xx = jnp.asarray(xx)
        q = jnp.concatenate([f_q(xx, grid[i:i + chunk]) for i in range(0, n, chunk)])
        l = jnp.concatenate([f_l(xx, grid[i:i + chunk]) for i in range(0, n, chunk)])
        lg.append(float(jax.scipy.special.logsumexp(q + w)))
        li.append(float(jax.scipy.special.logsumexp(q + l + w)))
        k = int(jnp.nanargmax(q + l))
        lqpk.append(float(q[k] - jnp.max(q)))       # prior density at the peak, vs its own max
    lg, li = np.array(lg), np.array(li)
    brute.log_q_at_peak = np.array(lqpk)
    return lg, li - lg


def best_loglike(mm, x, n_start=32, steps=400):
    """The highest log L' found: over the prior draws x, then a short gradient climb (Adam,
    kept inside the unit cube) from the best n_start of them. A lower bound on the best fit's."""
    f = jax.jit(mm.batch_loglike)
    ll = np.concatenate([np.asarray(f(jnp.asarray(x[i:i + 5000]))) for i in range(0, len(x), 5000)])
    X = jnp.asarray(x[np.argsort(-np.where(np.isfinite(ll), ll, -np.inf))[:n_start]])
    grad = jax.jit(jax.grad(lambda X_: jnp.sum(mm.batch_loglike(X_))))
    best, m1, m2 = f(X), jnp.zeros_like(X), jnp.zeros_like(X)
    for k in range(1, steps + 1):
        g = jnp.nan_to_num(grad(X))
        m1, m2 = 0.9 * m1 + 0.1 * g, 0.999 * m2 + 0.001 * g ** 2
        Xn = jnp.clip(X + 1e-3 * (m1 / (1 - 0.9 ** k)) / (jnp.sqrt(m2 / (1 - 0.999 ** k)) + 1e-12),
                      1e-9, 1 - 1e-9)
        ln = f(Xn)
        up = ln > best
        X, best = jnp.where(up[:, None], Xn, X), jnp.where(up, ln, best)
    return max(float(jnp.max(best)), float(np.nanmax(ll)))


def brute_cdf(mm, xx, n=11001, chunk=1101):
    """CDF of L q in m at one x, on refined_grid."""
    g = np.asarray(refined_grid(mm.m_lo, mm.m_hi, n)[0])
    f_q = jax.jit(lambda x_, g_: mm.log_q(x_, g_))
    f_l = jax.jit(lambda x_, g_: mm.log_like_m(x_, g_))
    xx = jnp.asarray(xx)
    t = np.concatenate([np.asarray(f_q(xx, jnp.asarray(g[i:i + chunk])) + f_l(xx, jnp.asarray(g[i:i + chunk])))
                        for i in range(0, g.size, chunk)])
    p = np.exp(t - np.nanmax(t))
    c = np.concatenate([[0.0], np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(g))])
    return g, c / c[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", default=os.path.join(CATS, "minerva_uds_test9.fits"))
    ap.add_argument("--id", default="1197855")
    ap.add_argument("--live", default=None, help="diag npz: late live points to test at")
    ap.add_argument("--n-acc", type=int, default=100)
    ap.add_argument("--priors", default=None,
                    help="prior file (default minerva_nss/prior_files/priors_production.toml)")
    ap.add_argument("--band-set", choices=BAND_SET_NAMES, default="bb_mb",
                    help="the bands read from the catalogue (default bb_mb)")
    a = ap.parse_args()
    from minerva_nss.fit.build_model import build
    from minerva_nss.fit.read_photometry import read_photometry
    from minerva_nss.priors.mass_and_redshift_priors import use_tabulated_mass_prior
    from minerva_nss.fit.mass_integrated_likelihood import MassMarginal
    from minerva_nss.fit.jax_prior_transform import truncnorm_ppf, truncated_t2_ppf
    model = build(read_photometry(a.catalog, [a.id], band_set=a.band_set)[0], priors=a.priors)
    print(model.nss_prior_config.summary_line())
    use_tabulated_mass_prior(model)
    mm = MassMarginal(model, dust_cap="none")       # the brute force has no A_V cap
    pt = mm.pt
    res = []
    print(f"[{a.id}] mass integrated out: {mm.n_dim} sampled parameters; coarse grid "
          f"{mm.mc.size} x {float(mm.mc[1] - mm.mc[0]):.4f} dex, fine grid {mm.n_fine}")

    # 1. same point
    rng = np.random.default_rng(5)
    u = rng.uniform(size=(50000, model.n_dim))
    x, m = mm.x_from_u(u)
    th_u = np.asarray(pt.batch(jnp.asarray(u)))
    th_x = np.asarray(mm.batch_theta(jnp.asarray(x), jnp.asarray(m)))
    d = np.abs(th_u - th_x)
    rc = np.asarray(mm.c_r)
    other = np.setdiff1d(np.arange(model.n_dim), rc)
    res.append(check("same theta from u and (x, m)", d[:, other].max() < 1e-9 and d[:, rc].max() < 1e-5,
                     f"max |dtheta| = {d[:, other].max():.1e} (SFH ratios {d[:, rc].max():.1e}: the "
                     f"expected-ratio table); x inside the cube: {np.all((x >= 0) & (x <= 1))}"))
    lp = np.asarray(mm.batch_logprior(jnp.asarray(x[:5000])))
    res.append(check("finite marginal prior at prior draws", np.all(np.isfinite(lp)),
                     f"{np.sum(~np.isfinite(lp))} of 5000 non-finite"))

    # 1b. the tabulated expected SFH ratios against the current (exact) chain
    zz = np.concatenate([np.asarray(pt.batch(jnp.asarray(u[:2000])))[:, model.col["zred"]],
                         [0.01, 0.15, 0.1501, 1.0, 3.0, 6.0, 9.99, 10.0, 12.0, 15.0]])
    mgrid = jnp.concatenate([jnp.linspace(mm.m_lo, mm.m_hi, int(round((mm.m_hi - mm.m_lo) / 0.01)) + 1),
                             jnp.array([8.999, 9.0, 9.001, 11.999, 12.0, 12.001])])
    ex = jax.jit(jax.vmap(lambda z0: jax.vmap(lambda m0: pt.expected_ratios(z0, m0)[mm.r_j])(mgrid)))
    tb = jax.jit(jax.vmap(lambda z0: mm.exp_ratios_tab(mm.log10_age(z0), mgrid)))
    de = np.abs(np.asarray(ex(jnp.asarray(zz))) - np.asarray(tb(jnp.asarray(zz))))
    res.append(check("tabulated expected ratios vs the current chain", de.max() < 1e-5,
                     f"max |d| = {de.max():.1e} dex over {zz.size} z x {mgrid.size} masses "
                     f"(incl. the kinks at logM 9 and 12 and the z_eff clamps)"))

    # 2. densities vs 1 / (d ppf / du)
    us = np.linspace(0.002, 0.998, 499)
    worst_z, worst_t, worst_nz, worst_nt = 0.0, 0.0, 0.0, 0.0
    for mval in (8.0, 9.3, 10.5, 11.7):
        loc = float(jnp.interp(mval, pt.mm_x, pt.mm_p50))
        sig = float(jnp.interp(mval, pt.mm_x, pt.mm_p84) - jnp.interp(mval, pt.mm_x, pt.mm_p16))
        lo, hi = mm.zsol_lo, mm.zsol_hi
        h = 1e-6
        zz = np.asarray(truncnorm_ppf(jnp.asarray(us), loc, sig, lo, hi))
        dz = (np.asarray(truncnorm_ppf(jnp.asarray(us + h), loc, sig, lo, hi)) -
              np.asarray(truncnorm_ppf(jnp.asarray(us - h), loc, sig, lo, hi))) / (2 * h)
        a_ = jax.scipy.special.ndtr((lo - loc) / sig); b_ = jax.scipy.special.ndtr((hi - loc) / sig)
        pdf = np.exp(-0.5 * ((zz - loc) / sig) ** 2) / (np.sqrt(2 * np.pi) * sig * float(b_ - a_))
        worst_z = max(worst_z, np.max(np.abs(pdf * dz - 1)))
        g = np.linspace(lo, hi, 200001)
        pg = np.exp(-0.5 * ((g - loc) / sig) ** 2) / (np.sqrt(2 * np.pi) * sig * float(b_ - a_))
        worst_nz = max(worst_nz, abs(np.trapezoid(pg, g) - 1))
    oo = np.asarray(truncated_t2_ppf(jnp.asarray(us), mm.hw, mm.ts))
    do = (np.asarray(truncated_t2_ppf(jnp.asarray(us + h), mm.hw, mm.ts)) -
          np.asarray(truncated_t2_ppf(jnp.asarray(us - h), mm.hw, mm.ts))) / (2 * h)
    pdf_t = np.exp(mm._log_t2_norm - 1.5 * np.log(2 * mm.ts ** 2 + oo ** 2))
    worst_t = np.max(np.abs(pdf_t * do - 1))
    g = np.linspace(-mm.hw, mm.hw, 400001)
    worst_nt = abs(np.trapezoid(np.exp(mm._log_t2_norm - 1.5 * np.log(2 * mm.ts ** 2 + g ** 2)), g) - 1)
    res.append(check("p(Z | m) = 1 / (dZ/du)", worst_z < 1e-5, f"max relative error {worst_z:.1e}"))
    res.append(check("p(Z | m) integrates to 1", worst_nz < 1e-8, f"{worst_nz:.1e}"))
    res.append(check("ratio offset density = 1 / (do/du)", worst_t < 1e-5,
                     f"max relative error {worst_t:.1e}"))
    res.append(check("ratio offset density integrates to 1", worst_nt < 1e-8, f"{worst_nt:.1e}"))

    # 3. integral accuracy against brute force
    sets = [("prior draws", x[:a.n_acc])]
    if a.live:
        r = np.load(a.live)
        it = int(r["iterations"])
        U = np.concatenate([r["start_pos"][j] for j in (int(0.5 * it), int(0.8 * it), it - 2)])
        U = U[rng.choice(len(U), min(a.n_acc, len(U)), replace=False)].astype(float)
        sets.append(("late live points", mm.x_from_u(U)[0]))
    for lab, xs in sets:
        lp, ll = (np.asarray(v) for v in mm.batch_both(jnp.asarray(xs)))
        # edge-refined: since the production prior (2026-11-13: Leja+20 frozen at z = 3 above z = 3)
        # prior draws at z ~ 12 can have L q peaking at the 12.5 bound only ~50 nats down the prior,
        # rising ~2400 nats/dex; the uniform 6e-4-dex grid is then off by ~0.15 nats itself
        bg, bl = brute(mm, xs, edge_refine=True)
        # accuracy where it can matter: within 1000 nats of the best fit (a run's threshold
        # passes far above anything lower in its first iteration), and not deep in the mass
        # prior's tail (prior density at the peak below e^-100 of its maximum). There the
        # prior's log slope is steep, and the 41-point fine grid aliases against the kinks of
        # its piecewise-linear density (every 0.01 dex): up to ~0.3 nats. The brute force, with
        # 20 points per prior cell, is converged; no real posterior is affected (STATUS.md
        # §4, "Mass integral wrong")
        tail = brute.log_q_at_peak < -100
        rel = np.isfinite(bl) & (bl > np.nanmax(bl) - 1000) & ~tail
        if tail.any():
            dt = np.abs(ll[tail] - bl[tail])
            dt = dt[np.isfinite(dt)]
            print(f"      {tail.sum()} points with the mass prior below e^-100 of its peak at the "
                  f"likelihood peak (deep tail): max |d| {dt.max() if dt.size else 0:.2f} nats "
                  f"(reported, not tested)")
        dg, dl = np.abs(lp - bg), np.abs(ll[rel] - bl[rel])
        res.append(check(f"log g vs brute force ({lab})", dg.max() < 1e-3,
                         f"max |d| {dg.max():.1e} nats, median {np.median(dg):.1e}"))
        res.append(check(f"log L' vs brute force ({lab}, within 1000 nats of the best)",
                         dl.max() < 1e-2 and np.median(dl) < 1e-3,
                         f"{rel.sum()} points: max |d| {dl.max():.1e} nats, median "
                         f"{np.median(dl):.1e}; log L' range {np.min(bl[rel]):.1f}..{np.max(bl[rel]):.1f}"))
        far = ~rel & np.isfinite(bl)
        if far.any():
            fin = np.isfinite(ll[far])
            print(f"      {far.sum()} points more than 1000 nats below the best (brute log L' "
                  f"{bl[far].min():.0f}..{bl[far].max():.0f}): fast value finite for {fin.sum()}, "
                  f"max |d| there {np.max(np.abs(ll[far][fin] - bl[far][fin])) if fin.any() else 0:.1e}")
        bad = ~np.isfinite(ll) & np.isfinite(bl)
        res.append(check(f"fast -inf only far below the best ({lab})",
                         not bad.any() or bl[bad].max() < np.nanmax(bl) - 1000,
                         f"{bad.sum()} points with fast -inf, brute log L' up to "
                         f"{bl[bad].max() if bad.any() else float('nan'):.0f}"))

    # 3b. L q peaking at a prior bound because the likelihood alone peaks beyond it (L and L q
    # both peak at the same end of the coarse grid): the fine grid starts at the bound and spans
    # EDGE_NATS of log(L q) from its analytic slope there. (Not tested here: L q peaking at m_lo
    # while L peaks far above, beyond where q ends, so the integral comes from the low-mass
    # plateau where the model flux is negligible. The fine window misses it, and the integral
    # is -inf; all such points seen so far are > 1000 nats below the best: STATUS.md §4, "Mass integral wrong".)
    xe = x[:20000]
    f_c = jax.jit(jax.vmap(lambda xx: jnp.stack([mm.log_q(xx, mm.mc), mm.log_like_m(xx, mm.mc)])))
    tc = np.concatenate([np.asarray(f_c(jnp.asarray(xe[i:i + 2000]))) for i in range(0, len(xe), 2000)])
    tl = tc[:, 1]
    tc = tc[:, 0] + tc[:, 1]
    tc = np.where(np.isfinite(tc), tc, -np.inf)
    kmax, kl = np.argmax(tc, axis=1), np.argmax(np.where(np.isfinite(tl), tl, -np.inf), axis=1)
    top = tc[np.arange(len(tc)), kmax]
    pinned = np.isfinite(top) & (kmax == kl) & ((kmax == 0) | (kmax == mm.mc.size - 1))
    xs = xe[pinned][:a.n_acc]
    if len(xs):
        ll = np.asarray(mm.batch_loglike(jnp.asarray(xs)))
        _, bl = brute(mm, xs, edge_refine=True)
        d = np.abs(ll - bl)
        # as in 3: the deep mass-prior tail (at 12.5 the cutoff falls ~9 nats per 0.01-dex prior
        # cell) is reported, not tested
        tail = brute.log_q_at_peak < -100
        if tail.any():
            dt = d[tail]
            print(f"      {tail.sum()} of these in the deep mass-prior tail: max |d| "
                  f"{dt[np.isfinite(dt)].max() if np.isfinite(dt).any() else np.inf:.2f} nats, median "
                  f"{np.median(dt):.1e} (reported, not tested)")
        # judged only within 40 nats of the best fit: with 26 free parameters about 4% of a
        # posterior lies more than 20 nats below its best, 2e-7 more than 40 below. Points
        # further down carry no weight; their error is printed, not judged
        best = best_loglike(mm, x)
        near = ~tail & (bl > best - 40.0)
        far = ~tail & ~near
        if far.any():
            print(f"      {far.sum()} points more than 40 nats below the best ({best:.1f}): max |d| "
                  f"{d[far].max():.1e} nats, median {np.median(d[far]):.1e}, at "
                  f"{best - bl[far][np.argmax(d[far])]:.0f} nats below (reported, not judged)")
        res.append(check("log L' vs refined brute force (L q peaking at a prior bound, within 40 "
                         "nats of the best)",
                         np.all(np.isfinite(ll[~tail])) and (not near.any() or d[near].max() < 2e-2),
                         f"{near.sum()} of {pinned.sum()} such points in {len(xe)} prior draws"
                         + (f" ({np.sum(near & (kmax[pinned][:a.n_acc] == 0))} at m_lo): max |d| "
                            f"{d[near].max():.1e} nats, median {np.median(d[near]):.1e}"
                            if near.any() else " (none so near the best: nothing to judge)")))
    else:
        print(f"      no prior draw of {len(xe)} has L q peaking at a prior bound (not tested)")

    # 3c. faint galaxies: the same photometry, errors inflated to total S/N ~5 and ~3 (total
    # S/N = sqrt(sum f^2 / var), with the error floor). As m drops, the model flux goes to zero
    # and L levels off only ~(S/N)^2/2 nats below its peak, while the mass function rises: much
    # of the integral can lie below the fine window. It is covered by the coarse grid. Tested at
    # points where the faint galaxy's posterior lies (prior draws resampled by L'). Judged by
    # what the integral's error would change: re-weighting those points by exp(brute - fast)
    # must move log Z by < 0.01 nats and every sampled parameter's mean by < 0.05 sd; the
    # per-point error is printed.
    v = model.valid
    fv, ev = model.f_obs[v], model.e_obs[v]
    floor = float(model.lk["flux_floor_frac"])
    snr_k = lambda k: float(np.sqrt(np.sum(fv ** 2 / ((k * ev) ** 2 + (floor * fv) ** 2))))
    xt = x[:50000]
    for target in (5.0, 3.0):
        k_lo, k_hi = 1.0, 1e8
        for _ in range(200):
            k_mid = np.sqrt(k_lo * k_hi)
            k_lo, k_hi = (k_mid, k_hi) if snr_k(k_mid) > target else (k_lo, k_mid)
        mod_f = build(read_photometry(a.catalog, [a.id], band_set=a.band_set)[0], priors=a.priors)
        use_tabulated_mass_prior(mod_f)
        mod_f._var_obs = (k_hi * ev) ** 2 + (floor * fv) ** 2
        mmf = MassMarginal(mod_f, dust_cap="none")
        llf = np.asarray(mmf.batch_loglike(jnp.asarray(xt)))
        w = np.exp(np.where(np.isfinite(llf), llf - np.nanmax(llf), -np.inf))
        w /= w.sum()
        sel, cnt = np.unique(rng.choice(len(xt), 4000, p=w), return_counts=True)
        sel, cnt = sel[:a.n_acc], cnt[:a.n_acc]
        xs = xt[sel]

        def parts(xc):
            z, exp_c, log_g, lq_c = mmf._prior_part(xc)
            mf, wf, tot, rest = mmf._fine(xc, z, exp_c, lq_c)
            return jax.scipy.special.logsumexp(tot + jnp.log(wf)) - log_g
        win = np.asarray(jax.jit(jax.vmap(parts))(jnp.asarray(xs)))     # the window alone
        _, bl = brute(mmf, xs, edge_refine=True)
        d, d_win = np.abs(llf[sel] - bl), np.abs(win - bl)
        out = 1.0 - np.exp(win - llf[sel])                                 # fraction outside it
        r = bl - llf[sel]
        w0 = cnt / cnt.sum()
        w1 = w0 * np.exp(r - r.max())
        w1 /= w1.sum()
        dlogz = float(np.log(np.sum(w0 * np.exp(r - r.max()))) + r.max())
        mu0 = w0 @ xs
        sd0 = np.sqrt(np.maximum(w0 @ (xs - mu0) ** 2, 1e-300))
        shift = float(np.max(np.abs(w1 @ xs - mu0) / sd0))
        res.append(check(f"posterior corrected by refined brute force (faint: total S/N "
                         f"{snr_k(k_hi):.1f}, errors x{k_hi:.0f})",
                         np.all(np.isfinite(llf[sel])) and abs(dlogz) < 1e-2 and shift < 0.05,
                         f"{len(xs)} posterior points: log Z moves {dlogz:+.1e} nats, parameter "
                         f"means up to {shift:.3f} sd; per point max |d| {d.max():.1e} nats, "
                         f"median {np.median(d):.1e}. Integral outside the window: median "
                         f"{np.median(out):.2f}, max {out.max():.2f}; the window alone would be off "
                         f"by up to {d_win.max():.2f} nats (median {np.median(d_win):.1e})"))
        # masses drawn by sample_logmass vs the brute-force distribution at fixed x, at the 4
        # points with the most integral outside the window (KS distance, 4000 draws each)
        ks = []
        for i in np.argsort(-out)[:4]:
            g, cdf = brute_cdf(mmf, xs[i])
            keys = jax.random.split(jax.random.PRNGKey(int(i)), 4000)
            ms = np.sort(np.asarray(jax.vmap(mmf.sample_logmass, in_axes=(0, None))(keys, jnp.asarray(xs[i]))))
            c_true = np.interp(ms, g, cdf)
            e = np.arange(1, ms.size + 1) / ms.size
            ks.append(max(np.max(np.abs(e - c_true)), np.max(np.abs(e - 1.0 / ms.size - c_true))))
        res.append(check(f"sampled logmass vs brute force (faint, S/N {snr_k(k_hi):.1f})",
                         max(ks) < 0.04,
                         f"KS distance at the 4 points with the most integral outside the window: "
                         f"{', '.join(f'{v_:.3f}' for v_ in ks)} (4000 draws each; 95% noise 0.021)"))

    # 4. cost per row
    from minerva_nss.fit.likelihood import JaxLogLike
    ll26 = JaxLogLike(model)
    for nb in (100, 1000):
        ub, xb = jnp.asarray(u[:nb]), jnp.asarray(x[:nb])
        f26 = jax.jit(jax.vmap(ll26)); f25 = mm.batch_both
        jax.block_until_ready(f26(ub)); jax.block_until_ready(f25(xb))
        t0 = time.time(); [jax.block_until_ready(f26(ub)) for _ in range(5)]; t26 = (time.time() - t0) / 5 / nb
        t0 = time.time(); [jax.block_until_ready(f25(xb)) for _ in range(5)]; t25 = (time.time() - t0) / 5 / nb
        print(f"      batch {nb:5d}: standard {t26 * 1e6:7.1f} us/row, mass-marginal (prior + like) "
              f"{t25 * 1e6:7.1f} us/row, ratio {t25 / t26:.1f}x  (multi-threaded Mac)")
    print("\nRESULT:", "PASS" if all(res) else "FAIL")


if __name__ == "__main__":
    main()
