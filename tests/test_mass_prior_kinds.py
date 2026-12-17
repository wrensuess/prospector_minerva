"""Tests of the mass-function shapes and the galaxy-count redshift prior (prior files'
logmass mass_function = "cosmos2020" / flat_below = ..., zred prior = "galaxy_counts";
mass_and_redshift_priors.py, mass_and_redshift_priors.ShapedMassPrior,
mass_and_redshift_priors.GalaxyCountsRedshiftPrior).

 1. the production prior: priors_production.toml's content hash and content (Leja+20, flat in log M
    below 10^9; uniform z) and the class its model gets; the previous production prior
    (priors_prod_20261116.toml) is unchanged: its content hash, the classes and provenance its model
    gets, and its numpy and JAX transforms bitwise against the stored reference of the code
    before prior files (test_data/prior_ref_production_652a242.npz, free z);
 2. for production, prod_20261116 and every candidate mass prior file
    (minerva_nss/prior_files/priors_leja20_*.toml, minerva_nss/prior_files/priors_cosmos2020*.toml):
    at z 0.5, 3, 8 and 12, the numpy and JAX ln p(log M | z) (TabulatedMassPrior.log_pdf vs
    linear_mass.LinearMass.log_mass_prior, the formula MassMarginal uses too) and mass inverse
    CDFs agree; the whole numpy and JAX transforms agree on 20000 draws; JAX mass draws follow
    the table density (KS); for galaxy_counts the numpy and JAX z inverse CDFs agree, JAX z draws
    follow p(z) (KS), and redshift windows tile the prior (read_prior_file.window_prior_mass);
 3. the densities are the intended ones: Leja+20 shapes and the "volume" p(z) against
    prior_candidates.py (joint ln p(z, M) up to a constant on its (ZT, MG) grid, < 1e-4; the
    "volume" mass integral done on a 0.0005-dex grid);
    COSMOS2020 against Weaver+23's formula written out here at the bin centres, and its
    completeness limit at z 0.35 and 3; between z nodes, the table's interpolation error
    against the exact normalised density (KS distance, as test_tabulated_mass_prior.py).
The mass integral against brute force: test_mass_integrated_likelihood.py --priors FILE. The refusals:
test_read_prior_file.py section 3.

    EFSPS_PARENT=... python tests/test_mass_prior_kinds.py
Ends RESULT: PASS or RESULT: FAIL.
"""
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
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the repository root
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "studies"))   # studies this test imports
sys.path.insert(0, os.environ.get("EFSPS_PARENT", "/Users/wren/Projects/MINERVA/efsps-photfit"))
from minerva_nss.priors import read_prior_file as FC   # noqa: E402
from minerva_nss.utils import DATA_DIR, PRIOR_FILES_DIR, prior_file_name   # noqa: E402

PRIORS = PRIOR_FILES_DIR
UNCOVER = os.path.join(DATA_DIR, "uncover_test.csv")
REF = os.path.join(HERE, "tests", "test_data", "prior_ref_production_652a242.npz")
PRODUCTION_SHA256 = "85fa963178a46214a3b7437227d2efa4a8c23874fe2b4be6ee9a25fbc23c508c"
PREVIOUS = "prod_20261116"            # the previous production prior (Leja+20 at every mass)
PREVIOUS_SHA256 = "8bcec39dbec1f925193bfa680a074640998745e457802b59b0c0c36d0b2a0716"
CANDIDATES = ("leja20_flat_below_completeness", "leja20_flat_below_knee",
              "cosmos2020", "cosmos2020_flat_below_completeness", "cosmos2020_flat_below_knee",
              "cosmos2020_flat_below_1e9", "leja20_counts", "leja20_counts_flat_below_completeness",
              "cosmos2020_counts", "cosmos2020_counts_flat_below_completeness")
Z_TEST = (0.5, 3.0, 8.0, 12.0)
TOL = 1e-9            # numpy vs JAX: parameter values (dex, z) and ln densities
FAILS = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)
    if not ok:
        FAILS.append(name)


def pl_cdf(x, nodes, pdf):
    """CDF at x of the density linear between nodes (pdf at the nodes), normalised."""
    h = np.diff(nodes)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (pdf[1:] + pdf[:-1]) * h)])
    i = np.clip(np.searchsorted(nodes, x, side="right") - 1, 0, h.size - 1)
    t = np.clip(x - nodes[i], 0.0, h[i])
    s = (pdf[i + 1] - pdf[i]) / h[i]
    return np.clip((cum[i] + pdf[i] * t + 0.5 * s * t * t) / cum[-1], 0.0, 1.0)


def mass_row(mp, z):
    """The table's density at z on the mass grid (one z)."""
    ra, rb, wa, wb = mp.rows_and_weights(np.array([z]))
    return wa[0] * mp.pdf_table[ra[0]] + wb[0] * mp.pdf_table[rb[0]]


def main():
    t_all = time.time()
    from scipy.stats import kstest
    from minerva_nss.fit.read_photometry import read_photometry
    from minerva_nss.fit.build_model import build
    from minerva_nss.priors.mass_and_redshift_priors import use_tabulated_mass_prior, TabulatedMassPrior, ShapedMassPrior
    from minerva_nss.fit.jax_prior_transform import JaxPriorTransform
    from linear_mass import LinearMass
    from minerva_nss.priors.mass_and_redshift_priors import UniformRedshiftPrior, GalaxyCountsRedshiftPrior
    from minerva_nss.priors import mass_and_redshift_priors as MF
    import prior_candidates as PC
    from efsps_photfit import priors as EP
    phot = read_photometry(UNCOVER, ["58858"])[0]
    cfgs = {f: FC.load(os.path.join(PRIORS, prior_file_name(f))) for f in ("production", PREVIOUS) + CANDIDATES}

    # ---- 1. production; the previous production unchanged -----------------------------------
    print("1. production; the previous production unchanged")
    P = cfgs["production"]
    check("priors_production.toml content hash", P.sha256 == PRODUCTION_SHA256, P.sha256)
    check("production content: Leja+20 flat below 10^9, uniform z",
          P.content["stars"]["logmass"] == {"prior": "mass_function", "bounds": [6.0, 12.5],
                                            "mass_function": "leja20", "flat_below": 9.0}
          and P.content["redshift"]["zred"] == {"prior": "uniform", "bounds": [0.001, 15.0]}
          and P.flat_below == 9.0 and P.const_phi is True)
    m = use_tabulated_mass_prior(build(phot, priors=P))
    check("production model: ShapedMassPrior, uniform z",
          type(m.mprior) is ShapedMassPrior and isinstance(m.zprior, UniformRedshiftPrior))
    P = cfgs[PREVIOUS]
    check(f"{prior_file_name(PREVIOUS)} content hash", P.sha256 == PREVIOUS_SHA256, P.sha256)
    check(f"{PREVIOUS} content: logmass and zred entries as before",
          P.content["stars"]["logmass"] == {"prior": "mass_function", "bounds": [6.0, 12.5],
                                            "mass_function": "leja20"}
          and P.content["redshift"]["zred"] == {"prior": "uniform", "bounds": [0.001, 15.0]}
          and P.flat_below is None and P.const_phi is True)
    m = build(phot, priors=P)
    check(f"{PREVIOUS} model: efsps's own MassPrior, uniform z, provenance as before",
          type(m.mprior) is EP.MassPrior and isinstance(m.zprior, UniformRedshiftPrior)
          and m.nss_prior_overrides["logmass"] == ("mass_function_leja20", (6.0, 12.5))
          and m.nss_prior_overrides["zred"] == ("uniform", (0.01, 15.0)))
    m = use_tabulated_mass_prior(m)
    ref = np.load(REF)
    u = ref["free_u"]
    a1, b1 = m.prior_transform(u), np.asarray(JaxPriorTransform(m).batch(jnp.asarray(u)))
    check(f"{PREVIOUS} draws bitwise as the stored reference ({u.shape[0]} draws, free z)",
          type(m.mprior) is TabulatedMassPrior and np.array_equal(a1, ref["free_th_np"])
          and np.array_equal(b1, ref["free_th_jx"]))

    # ---- 2. numpy vs JAX, draws -------------------------------------------------------------
    print("2. numpy vs JAX, and draws against the density, per prior file")
    rng = np.random.default_rng(11)
    models = {}
    for f, cfg in cfgs.items():
        t0 = time.time()
        m = use_tabulated_mass_prior(build(phot, priors=cfg))
        models[f] = m
        pt = JaxPriorTransform(m)
        lm = LinearMass(m)
        mp = m.mprior
        lo, hi = mp.lo, mp.hi
        want_cls = ShapedMassPrior if (cfg.mass_function == "cosmos2020" or cfg.flat_below is not None) \
            else TabulatedMassPrior
        zk = cfg.z_kind
        check(f"{f}: mass prior {want_cls.__name__}, z prior {zk}",
              type(mp) is want_cls and isinstance(m.zprior, GalaxyCountsRedshiftPrior if zk == "galaxy_counts"
                                                  else UniformRedshiftPrior))
        mm = np.concatenate([mp.grid, rng.uniform(lo, hi, 3000), [lo, hi]])
        lp_jx = jax.jit(jax.vmap(lm.log_mass_prior, in_axes=(0, None)))
        ppf_jx = jax.jit(jax.vmap(pt.mass_ppf, in_axes=(0, None)))
        uu = np.concatenate([rng.random(20000), [0.0, 1e-300, 1e-15, 0.5, 1 - 1e-9, 1 - 1e-16, 1.0]])
        dl, dp, dfe, ks_p = 0.0, 0.0, 0.0, []
        same_fin = True
        for zz in Z_TEST:
            a = mp.log_pdf(mm, zz)
            b = np.asarray(lp_jx(jnp.asarray(mm), zz))
            fin = np.isfinite(a)
            same_fin &= np.array_equal(fin, np.isfinite(b))
            dl = max(dl, float(np.max(np.abs(a[fin] - b[fin]))))
            a = mp.ppf(uu, np.full(uu.size, zz))
            b = np.asarray(ppf_jx(jnp.asarray(uu), zz))
            # ordinary u: the masses; u within 1e-9 of 0 or 1, where the CDF is flat to machine
            # precision: in probability (as test_jax_prior_transform.py's tail check), |dF| <= 1e-13
            ordy = (uu > 1e-9) & (uu < 1 - 1e-9)
            row = mass_row(mp, zz)
            dF = np.abs(pl_cdf(a[~ordy], mp.grid, row) - pl_cdf(b[~ordy], mp.grid, row))
            dp = max(dp, float(np.max(np.abs(a[ordy] - b[ordy]))))
            dfe = max(dfe, float(dF.max()))
            ks = kstest(b[:20000], lambda x: pl_cdf(x, mp.grid, mass_row(mp, zz)))
            ks_p.append(ks.pvalue)
        check(f"{f}: ln p(log M | z) numpy = JAX at z {', '.join(f'{z:g}' for z in Z_TEST)}",
              same_fin and dl < TOL, f"max |d| {dl:.1e} over {mm.size} masses")
        check(f"{f}: mass inverse CDF numpy = JAX", dp < TOL and dfe < 1e-13,
              f"max |d| {dp:.1e} dex; at u within 1e-9 of 0 / 1, max |dF| {dfe:.1e}")
        check(f"{f}: JAX mass draws follow the density (KS, 20000 per z)", min(ks_p) > 1e-3,
              "p " + ", ".join(f"{p:.2f}" for p in ks_p))
        u = rng.random((20000, m.n_dim))
        a1, b1 = m.prior_transform(u), np.asarray(pt.batch(jnp.asarray(u)))
        check(f"{f}: whole transform numpy = JAX (20000 draws)", np.max(np.abs(a1 - b1)) < TOL,
              f"max |d| {np.max(np.abs(a1 - b1)):.1e}")
        if zk == "galaxy_counts":
            zp = m.zprior
            zn = np.asarray(jax.jit(jax.vmap(pt.z_ppf))(jnp.asarray(uu)))
            dz = np.max(np.abs(zp.ppf(uu) - zn))
            check(f"{f}: z inverse CDF numpy = JAX", dz < TOL, f"max |d| {dz:.1e}")
            ks = kstest(zn[:20000], lambda x: pl_cdf(x, zp.z_nodes, zp.pdf_nodes))
            check(f"{f}: JAX z draws follow p(z) (KS, 20000)", ks.pvalue > 1e-3,
                  f"D {ks.statistic:.4f}, p {ks.pvalue:.2f}; median z {np.median(zn):.2f}")
            tiles = [(0.01, 1.234), (1.234, 6.0), (6.0, 15.0)]
            ws = [FC.window_prior_mass({"prior": cfg.with_redshift(window=t).record()}, what="w.json")
                  for t in tiles]
            tot = sum(w["P"] for w in ws)
            # a window's own density is the full one, renormalised
            mw = build(phot, priors=cfg.with_redshift(window=tiles[1]))
            zq = np.linspace(1.3, 5.9, 50)
            dd = np.max(np.abs(mw.zprior.pdf(zq) * ws[1]["P"] - zp.pdf(zq)))
            check(f"{f}: windows tile the z prior; a window's density is the full one",
                  abs(tot - 1.0) < 1e-12 and len({w["full"] for w in ws}) == 1 and dd < 1e-12,
                  "P = " + ", ".join(f"{w['P']:.4f}" for w in ws) + f", sum - 1 = {tot - 1:.1e}; "
                  f"density max |d| {dd:.1e}")
        print(f"      ({time.time() - t0:.0f} s)")

    # ---- 3. the densities are the intended ones ---------------------------------------------
    print("3. densities against their definitions")
    ZT, MG = PC.ZT, PC.MG
    zin = (ZT >= 0.01) & (ZT <= 15.0)
    shape = {None: "leja20", "completeness": ("hybrid", "completeness"), "knee": ("hybrid", "knee"),
             9.0: ("hybrid", 9.0)}
    for f, cfg in cfgs.items():
        if cfg.mass_function != "leja20":
            continue
        m = models[f]
        sh = shape[cfg.flat_below]
        lpm_ref = PC.ln_pm_table(sh)
        lpm = m.mprior.log_pdf(MG[None, :], ZT[:, None])
        note = ""
        if cfg.z_kind == "galaxy_counts":
            # prior_candidates' "volume" p(z) = dV/dz x the integral of its ln_shape over
            # [M_LO, M_HI]; integrated here on a 0.0005-dex grid (its own p_z uses 0.005 dex,
            # whose trapezoid error, up to 1.7e-4 across flat_below's kink, is reported)
            mf_ = np.linspace(PC.M_LO, PC.M_HI, 13001)
            cnt = np.array([np.trapezoid(np.exp(PC.ln_shape(sh, zz, mf_)), mf_) for zz in ZT[zin]])
            lpz_ref = np.log(cnt * PC.dvdz(ZT[zin]))
            lpz = np.log(m.zprior.pdf(ZT[zin]))
            d0 = lpz - np.log(PC.p_z("volume", ZT[zin], sh))
            note = f"; vs prior_candidates.p_z itself (0.005-dex mass grid): {np.ptp(d0):.1e}"
        else:
            lpz_ref = lpz = np.zeros(zin.sum())
        j = (lpz[:, None] + lpm[zin]) - (lpz_ref[:, None] + lpm_ref[zin])
        j -= np.median(j)
        check(f"{f}: joint ln p(z, M) = prior_candidates' {'volume x ' if cfg.z_kind == 'galaxy_counts' else ''}"
              f"{sh} up to a constant", np.abs(j).max() < 1e-4,
              f"max |d| {np.abs(j).max():.1e} on {zin.sum()} z x {MG.size} masses{note}")
    # COSMOS2020: Weaver+23's formula at the bin centres, written out here
    zc = MF.C20_ZC
    mm = np.linspace(6.0, 12.5, 651)
    worst = 0.0
    for i, z0 in enumerate(zc):
        ms, a1_, p1, a2, p2 = MF.C20[i, 2:]
        x = mm - ms
        ph = np.log(10) * np.exp(-10 ** x) * 10 ** x * 1e-3 * (p1 * 10 ** (a1_ * x) + p2 * 10 ** (a2 * x))
        worst = max(worst, np.max(np.abs(np.log10(MF.phi("cosmos2020", z0, mm)) - np.log10(ph))))
    mid = MF.phi("cosmos2020", 0.5 * (zc[3] + zc[4]), 10.0)
    lin = 10 ** (0.5 * (np.log10(MF.phi("cosmos2020", zc[3], 10.0)) + np.log10(MF.phi("cosmos2020", zc[4], 10.0))))
    check("COSMOS2020 phi = Weaver+23 Table C.1 formula at every bin centre; log phi linear between",
          worst < 1e-12 and abs(np.log10(mid / lin)) < 1e-12, f"max |d log10 phi| {worst:.1e}")
    held = np.allclose(MF.phi("cosmos2020", [0.0, 0.2], mm[None, :].T).T, MF.phi("cosmos2020", 0.35, mm)) and \
        np.allclose(MF.phi("cosmos2020", [8.0, 15.0], mm[None, :].T).T, MF.phi("cosmos2020", 7.0, mm))
    c = MF.cosmos2020_completeness(np.array([0.1, 0.35, 3.0, 9.0]))
    check("COSMOS2020 held at z 0.35 / 7; completeness 10^8.0 at z 0.35, 10^9.05 at z 3 (held "
          "outside 0.2-7.5)", held and abs(c[1] - 7.996) < 1e-3 and abs(c[2] - 9.0506) < 1e-3
          and c[0] == MF.cosmos2020_completeness(0.2) and c[3] == MF.cosmos2020_completeness(7.5),
          f"{np.round(c, 4).tolist()}")
    b = MF.break_mass("leja20", "completeness", np.array([0.1, 0.175, 1.0, 3.0, 5.0]))
    k = MF.break_mass("leja20", "knee", np.array([0.1, 1.0, 5.0]))
    check("Leja+20 completeness (Table 1 nodes, held outside) and knee (= prior_candidates.mstar)",
          np.allclose(b, [8.58, 8.58, 9.07, 10.15, 10.15]) and np.allclose(k, PC.mstar(np.array([0.1, 1.0, 5.0]))),
          f"{b.tolist()}, knee {np.round(k, 3).tolist()}")
    # between z nodes: the table's linear-in-z interpolation against the exact normalised density
    print(f"  between z nodes (the one approximation, as {PREVIOUS}'s table; the Leja+20 table is held "
          "to KS 1e-6 (test_tabulated_mass_prior.py), the flat-below and COSMOS2020 shapes, on the "
          "same 0.01 z step, to 1e-5: their density changes faster with z):")
    for f in (PREVIOUS, "production", "leja20_flat_below_completeness", "leja20_flat_below_knee",
              "cosmos2020", "cosmos2020_flat_below_completeness", "cosmos2020_flat_below_knee",
              "cosmos2020_flat_below_1e9"):
        cfg, mp = cfgs[f], models[f].mprior
        zn = np.unique(np.concatenate([mp.z_nodes, [3.0]]))
        zmid = 0.5 * (zn[1:] + zn[:-1])
        zmid = zmid[zmid < 7.5]
        ex = MF.phi(cfg.mass_function, zmid[:, None], mp.grid[None, :], cfg.flat_below)
        ks, dm = 0.0, 0.0
        uo = rng.uniform(1e-6, 1 - 1e-6, 2000)
        for i, zz in enumerate(zmid):
            c_tab = pl_cdf(mp.grid, mp.grid, mass_row(mp, zz))
            c_ex = pl_cdf(mp.grid, mp.grid, ex[i])
            ks = max(ks, np.max(np.abs(c_tab - c_ex)))
            m_ex = EP.inverse_cdf_piecewise_linear(uo, mp.grid, ex[i])
            dm = max(dm, np.max(np.abs(mp.ppf(uo, np.full(uo.size, zz)) - m_ex)))
        tol_ks = 1e-6 if f == PREVIOUS else 1e-5
        check(f"{f}: table vs exact at {zmid.size} mid-node z: KS <= {tol_ks:g}, masses at the "
              "same ordinary u <= 1e-4 dex", ks <= tol_ks and dm <= 1e-4,
              f"KS max {ks:.1e}, |dlogM| max {dm:.1e} dex")
    print(f"\n{time.time() - t_all:.0f} s")
    print("RESULT:", "PASS" if not FAILS else "FAIL " + ", ".join(FAILS))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
