"""Tests of compile-once (fit_engine.py, the photometry as an argument, run_fits.py --worker).

 a. the likelihoods with the photometry as an argument (likelihood.PhotArgs) equal the code before
    it (the pre-PhotArgs arithmetic, kept below as old_*, with today's mass window) and the numpy reference
    (efsps FitModel.loglike), on prior draws of galaxies across z with different band sets:
    JaxLogLike (log L) and MassMarginal (log g, log L', the per-mass log L, the mass draws);
 b. an engine built for galaxy A, given galaxy B's photometry, gives B's own numbers (MassMarginal
    built for B) to ~1e-12 relative;
 c. the prior start with the prior-draw cache equals the one without (live set, threshold,
    discard-phase evidence, kept discards), on two galaxies, 1e5 draws;
 d. the prior fingerprint: two UDS galaxies share an engine; a COSMOS galaxy (another band
    list) and a prior with zred = { fixed = "catalog", column = "z_spec" } do not;
 e. no recompile: in a short worker run, the 2nd and 3rd galaxy on one engine compile nothing
    (XLA compiles counted per fit, mass draws, theta and postprocessing included);
 g. the end of the run with fixed shapes (fit_engine.log_weights_fixed, finalise_np, split_keys)
    equals blackjax's log_weights / finalise and jax.random.split, on toy runs (finite log L,
    log L = -inf for part of the prior, NaN);
 f. the worker end to end on a small queue: rc files, skips after --latest-start, --max-fits,
    a bad id (bad_input, rc 0), a missing catalogue (rc 1, the worker goes on), spectra-queue
    entries, per-fit logs (affinity line first, peak memory last), and outputs with the same
    files and JSON keys as the one-galaxy command line, with the same numbers;
 h. the worker's failure paths, without fits: a fit log that cannot be opened (rc 1, traceback
    in the worker's log, the worker goes on), a claim whose rename fails for another reason
    than the item being gone (raises, never spins; Q/.taken recreated once), a spectra-queue
    entry that cannot be written (logged, never an exception), and the threefry guard.

Needs the private MINERVA subsets in $NSS_PRIVATE/catalogs (minerva_uds_specz1k.fits, minerva_uds_benchmark.fits,
minerva_cosmos_benchmark.fits) and uncover_test.csv. ~10 min on the Intel Mac.

    python tests/test_compile_once.py [--out SCRATCH_DIR] [--parts abcdefgh] [--n 1000]
Ends RESULT: PASS or RESULT: FAIL.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the repository root
CATS = os.path.join(os.environ["NSS_PRIVATE"], "catalogs") if os.environ.get("NSS_PRIVATE") else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")   # the private minerva_*.fits subsets: $NSS_PRIVATE/catalogs on the Mac, the top of nss_test/ in a Blanca bundle
from minerva_nss.fit import fit_engine as FE                                       # noqa: E402
from minerva_nss.fit.async_update import nss_algorithm                             # noqa: E402
from efsps_photfit.emulator import ARSINH_A, ARSINH_B, REF_LOGMASS                 # noqa: E402
from minerva_nss.fit.likelihood import JaxLogLike, phot_args                       # noqa: E402
from minerva_nss.fit.mass_integrated_likelihood import MassMarginal                # noqa: E402
from minerva_nss.utils import DATA_DIR, PRIOR_FILES_DIR, fit_stem                  # noqa: E402
from minerva_nss.fit.build_model import build                                      # noqa: E402
from minerva_nss.fit.read_photometry import read_photometry                        # noqa: E402
from minerva_nss.priors.mass_and_redshift_priors import use_tabulated_mass_prior   # noqa: E402
from test_jax_prior_transform import loglike_safe                                  # noqa: E402

PY = sys.executable
#: (catalogue, id, what): z_spec 0.14, 6.1, 8.5, 2.1, 4.0, 0.12; 58858 has mu = 1.58
GALAXIES = [("minerva_uds_specz1k.fits", "1215494", "UDS z 0.14"),
            ("minerva_uds_specz1k.fits", "1152437", "UDS z 6.1"),
            ("minerva_uds_specz1k.fits", "1201575", "UDS z 8.5"),
            ("minerva_uds_benchmark.fits", "1212906", "UDS z 2.1"),
            ("minerva_uds_benchmark.fits", "1197855", "UDS z 4.0"),
            ("minerva_cosmos_benchmark.fits", "2204022", "COSMOS z 0.12"),
            (os.path.join(DATA_DIR, "uncover_test.csv"), "58858", "UNCOVER mu 1.58")]
SAME_TOL = 1e-12          # old vs new arithmetic, engine A vs engine B: relative to max(1, |x|)
NUMPY_TOL = 1e-8          # vs the numpy reference (test_jax_loglike.py's tolerance)
fails = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    if not ok:
        fails.append(name)
    return ok


def rel(a, b):
    """max |a - b| / max(1, |a|) over entries finite in both; and whether the -inf sets agree."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    fin = np.isfinite(a) & np.isfinite(b)
    same = np.array_equal(np.isfinite(a), np.isfinite(b))
    r = np.abs(a[fin] - b[fin]) / np.maximum(1.0, np.abs(a[fin]))
    return (float(r.max()) if r.size else 0.0), same


def load(cat, gid, priors=None):
    phot = read_photometry(os.path.join(CATS, cat), [gid])[0]
    model = build(phot, priors=priors)
    use_tabulated_mass_prior(model)
    return phot, model


# ------------------------------------------------------------------ the code before PhotArgs
# Verbatim from commit 20b31e2 (likelihood.py JaxLogLike.loglike_theta / __call__, mass_integrated_likelihood.py
# MassMarginal._fine / logprior_and_loglike / sample_logmass), with self -> ll / mm. They read the
# model's own photometry from the attributes the classes still keep (_valid, _sigma_mag, _fv,
# _var_obs, mu, _logl0, _A_c).
def old_loglike_theta(ll, theta):
    f_net = ll.f_net(theta)[ll._valid]
    scale = 10.0 ** (theta[ll._c_mass] - REF_LOGMASS) * ll.mu
    sig = (ll._sigma_mag / ARSINH_A) * jnp.sqrt(f_net ** 2 + 4.0 * ARSINH_B ** 2) * scale
    fm = f_net * scale
    var = ll._var_obs + sig ** 2
    r2 = (ll._fv - fm) ** 2 / var
    return -0.5 * jnp.sum(r2 + jnp.log(2.0 * np.pi * var))


def old_call(ll, u):
    inside = jnp.all((u >= 0.0) & (u <= 1.0))
    v = old_loglike_theta(ll, ll.pt(jnp.clip(u, 0.0, 1.0)))
    return jnp.where(inside & jnp.isfinite(v), v, -jnp.inf)


def old_fine(self, xc, z, exp_c, lq_c):
    N_SIG, MIN_HALF, EDGE_NATS, FALL_START = 8.0, 0.02, 12.0, 0.02
    ll = self.ll
    th = self.theta(xc, jnp.asarray(REF_LOGMASS, dtype=xc.dtype))
    f = ll.f_net(th)[ll._valid]
    sig0 = (ll._sigma_mag / ARSINH_A) * jnp.sqrt(f ** 2 + 4.0 * ARSINH_B ** 2)
    S_fy = jnp.sum(f * ll._fv / ll._var_obs)
    S_ff = jnp.sum(f ** 2 / ll._var_obs)
    A0 = S_fy / S_ff
    var1 = ll._var_obs + (sig0 * jnp.abs(A0)) ** 2
    info = jnp.sum(f ** 2 / var1)
    A1 = jnp.sum(f * ll._fv / var1) / info
    ok = A1 > 0
    A1s = jnp.where(ok, A1, 1.0)
    m_pk = jnp.log10(A1s / ll.mu) + REF_LOGMASS
    s_m = 1.0 / (jnp.sqrt(info) * A1s * np.log(10.0))
    dm = self.mc[1] - self.mc[0]
    slope_c = jnp.diff(lq_c) / dm
    slope_c = jnp.where(jnp.isfinite(slope_c), slope_c, 0.0)
    slope = jnp.interp(m_pk, 0.5 * (self.mc[1:] + self.mc[:-1]), slope_c)
    shift = jnp.clip(s_m ** 2 * slope, -0.5, 0.5)
    centre = m_pk + shift
    half = jnp.maximum(N_SIG * s_m + jnp.abs(shift), MIN_HALF)
    a = jnp.where(ok, jnp.clip(centre - half, self.m_lo, self.m_hi), self.m_lo)
    b = jnp.where(ok, jnp.clip(centre + half, self.m_lo, self.m_hi), self.m_hi)
    S_ffp = jnp.maximum(S_ff, 1e-300)
    S1 = jnp.minimum(S_fy, 0.0)
    A_top = jnp.maximum(S_fy, 0.0) / S_ffp
    m_a = jnp.log10((A_top + 2.0 * FALL_START / (jnp.sqrt(S1 ** 2 + 2.0 * S_ffp * FALL_START) - S1)) / ll.mu) + REF_LOGMASS
    m_b = jnp.log10((A_top + 2.0 * EDGE_NATS / (jnp.sqrt(S1 ** 2 + 2.0 * S_ffp * EDGE_NATS) - S1)) / ll.mu) + REF_LOGMASS
    centre = jnp.where(ok, centre, m_a)
    half = jnp.where(ok, half, 0.5 * (m_b - m_a))
    a = jnp.where(ok, a, jnp.clip(m_a, self.m_lo, self.m_hi))
    b = jnp.where(ok, b, jnp.clip(m_b, self.m_lo, self.m_hi))
    lo_out, hi_out = centre < self.m_lo, ok & (centre > self.m_hi)
    s_e = 10.0 ** (jnp.where(lo_out, self.m_lo, self.m_hi) - REF_LOGMASS) * ll.mu
    v_e = ll._var_obs + (sig0 * s_e) ** 2
    r_e = ll._fv - f * s_e
    dlogl = np.log(10.0) * s_e * jnp.sum(f * r_e / v_e + sig0 ** 2 * s_e * (r_e ** 2 / v_e - 1.0) / v_e)
    k = jnp.where(lo_out, -1.0, 1.0) * (dlogl + jnp.where(lo_out, slope_c[0], slope_c[-1]))
    w_edge = jnp.where(k > 0, jnp.clip(EDGE_NATS / jnp.maximum(k, 1e-30), 1e-7, 2.0 * half), 2.0 * half)
    a = jnp.where(lo_out, self.m_lo, jnp.where(hi_out, jnp.maximum(self.m_hi - w_edge, self.m_lo), a))
    b = jnp.where(lo_out, jnp.minimum(self.m_lo + w_edge, self.m_hi), jnp.where(hi_out, self.m_hi, b))
    b = jnp.maximum(b, a + 1e-9)
    mf = a + (b - a) * jnp.linspace(0.0, 1.0, self.n_fine)
    wf = self._trap_w(mf)
    exp_f = self.exp_ratios_tab(self.log10_age(z), mf)
    scale = (10.0 ** (mf - REF_LOGMASS) * ll.mu)[:, None]
    var = ll._var_obs[None, :] + (sig0[None, :] * scale) ** 2
    r2 = (ll._fv[None, :] - f[None, :] * scale) ** 2 / var
    l_f = -0.5 * jnp.sum(r2 + jnp.log(2.0 * np.pi * var), axis=1)
    tot = l_f + self._log_q_given(xc, z, mf, exp_f)
    tc = lq_c + self._logl0 + self._A_c * S_fy - 0.5 * self._A_c ** 2 * S_ff
    if self.dust_cap is not None:
        tot = tot + self.dust_lnw(th, mf)
        tc = tc + self.dust_lnw(th, self.mc)
    rest = ((jnp.minimum(self.mc, a), jnp.where(self.mc < a, tc, tot[0])),
            (jnp.maximum(self.mc, b), jnp.where(self.mc > b, tc, tot[-1])))
    return mf, wf, tot, rest


def old_lp_ll(self, x):
    inside = jnp.all((x >= 0.0) & (x <= 1.0))
    xc = jnp.clip(x, 0.0, 1.0)
    z, exp_c, log_g, lq_c = self._prior_part(xc)
    mf, wf, tot, rest = old_fine(self, xc, z, exp_c, lq_c)
    log_i = jax.scipy.special.logsumexp(
        jnp.concatenate([tot + jnp.log(wf)] + [self._cells(m, t, True)[2] for m, t in rest]))
    lp = jnp.where(inside & jnp.isfinite(log_g), log_g, -jnp.inf)
    lv = jnp.where(inside & jnp.isfinite(log_g) & jnp.isfinite(log_i), log_i - log_g, -jnp.inf)
    return lp, lv


def old_sample_logmass(self, key, x):
    xc = jnp.clip(x, 0.0, 1.0)
    z, exp_c, _, lq_c = self._prior_part(xc)
    mf, _, tot, rest = old_fine(self, xc, z, exp_c, lq_c)
    left, width, lw = (jnp.concatenate(v) for v in
                       zip(*[self._cells(mf, tot)] + [self._cells(m, t, True) for m, t in rest]))
    k1, k2 = jax.random.split(key)
    i = jax.random.categorical(k1, lw)
    return left[i] + width[i] * jax.random.uniform(k2, dtype=x.dtype)


# ------------------------------------------------------------------ a + b
def test_ab(n):
    print(f"a/b. likelihoods with the photometry as an argument, {n} prior draws per galaxy")
    shared = {}           # band list -> (MassMarginal, JaxLogLike, jitted p-functions) of the first galaxy
    rng = np.random.default_rng(11)
    for cat, gid, what in GALAXIES:
        if not os.path.exists(os.path.join(CATS, cat)):
            check(f"a {gid}", False, f"{cat} not in {CATS}")
            continue
        t0 = time.time()
        phot, model = load(cat, gid)
        ph = phot_args(model)
        nb, nv = len(model.bands), int(model.valid.sum())
        u = rng.uniform(size=(n, model.n_dim))
        # JaxLogLike: old arithmetic, the constant API, the p-function, numpy
        ll = JaxLogLike(model)
        j_old = np.asarray(jax.jit(jax.vmap(lambda uu: old_call(ll, uu)))(jnp.asarray(u)))
        j_api = np.asarray(ll.batch(jnp.asarray(u)))
        mm = MassMarginal(model)                          # the prior file's A_V cap, as fits
        key = tuple(model.bands)
        if key not in shared:
            mmA = mm
            shared[key] = (gid, mmA, mmA.ll,
                           jax.jit(jax.vmap(mmA.ll.loglike_p, in_axes=(0, None))),
                           jax.jit(jax.vmap(mmA.logprior_and_loglike_p, in_axes=(0, None))),
                           jax.jit(jax.vmap(mmA.features)),
                           jax.jit(jax.vmap(mmA.logprior_and_loglike_f, in_axes=(0, 0, None))),
                           jax.jit(jax.vmap(mmA.sample_logmass_p, in_axes=(0, 0, None))),
                           jax.jit(jax.vmap(lambda x_, m_, p_: mmA.log_like_m_p(x_, m_[None], p_)[0],
                                            in_axes=(0, 0, None))))
        gA, mmA, llA, jp, mp, feat, mpf, drawp, llm = shared[key]
        j_p = np.asarray(jp(jnp.asarray(u), ph))
        th = model.prior_transform(u)
        j_np = loglike_safe(model, th)
        r1, s1 = rel(j_old, j_api)
        r2, s2 = rel(j_old, j_p)
        r3, s3 = rel(j_np, j_p)
        eng = "own" if gA == gid else f"engine of {gA}"
        check(f"a {gid} ({what}, {nv}/{nb} bands) JaxLogLike: old = API = phot-arg ({eng}) = numpy",
              r1 <= SAME_TOL and r2 <= SAME_TOL and r3 <= NUMPY_TOL and s1 and s2 and s3,
              f"max rel old-API {r1:.1e}, old-phot-arg {r2:.1e}, numpy {r3:.1e}; "
              f"{np.mean(j_old == j_p) * 100:.0f}% bitwise old = phot-arg")
        # MassMarginal
        x, m = mm.x_from_u(u)
        X = jnp.asarray(x)
        lp_old, ll_old = (np.asarray(v) for v in jax.jit(jax.vmap(lambda xx: old_lp_ll(mm, xx)))(X))
        lp_api, ll_api = (np.asarray(v) for v in mm.batch_both(X))
        lp_p, ll_p = (np.asarray(v) for v in mp(X, ph))
        lp_f, ll_f = (np.asarray(v) for v in mpf(X, feat(X), ph))
        r = [rel(ll_old, ll_api), rel(ll_old, ll_p), rel(ll_p, ll_f), rel(lp_old, lp_p)]
        ok = all(v[0] <= SAME_TOL and v[1] for v in r)
        check(f"a {gid} MassMarginal log L', log g: old = API = phot-arg ({eng}) = via features",
              ok, f"max rel log L' old-API {r[0][0]:.1e}, old-phot-arg {r[1][0]:.1e}, "
              f"phot-arg-features {r[2][0]:.1e}; log g {r[3][0]:.1e}; "
              f"{np.mean(ll_old == ll_p) * 100:.0f}% bitwise; {np.sum(~np.isfinite(ll_p))} -inf")
        # per-mass log L at each draw's own mass = the numpy reference at the same theta(x, m)
        # (theta(x, m) differs from theta(u) by the tabulated expected SFH ratios, ~1e-5 dex)
        lm = np.asarray(llm(X, jnp.asarray(m), ph))
        th_x = np.asarray(mm.batch_theta(X, jnp.asarray(m)))
        r4, s4 = rel(loglike_safe(model, th_x), lm)
        check(f"a {gid} MassMarginal log L(m, x) (phot-arg, {eng}) = numpy FitModel.loglike",
              r4 <= NUMPY_TOL and s4, f"max rel {r4:.1e}")
        # mass draws, the same keys
        keys = jax.random.split(jax.random.PRNGKey(5), n)
        d_old = np.asarray(jax.jit(jax.vmap(lambda k_, x_: old_sample_logmass(mm, k_, x_)))(keys, X))
        d_p = np.asarray(drawp(keys, X, ph))
        dd = float(np.nanmax(np.abs(d_old - d_p)))
        check(f"a {gid} mass draws: old = phot-arg ({eng}), same keys", dd <= 1e-9,
              f"max |d logmass| {dd:.1e} dex")
        # b: engine A (another galaxy's MassMarginal) vs this galaxy's own, explicitly
        if gA != gid:
            rb, sb = rel(ll_api, ll_p)
            check(f"b {gid} on the engine of {gA}: = its own MassMarginal", rb <= SAME_TOL and sb,
                  f"max rel log L' {rb:.1e}")
        print(f"     ({time.time() - t0:.0f} s)", flush=True)


# ------------------------------------------------------------------ c
def test_c(n_total=100_000):
    print(f"c. prior start with and without the prior-draw cache, {n_total} draws")
    from minerva_nss.fit.sampler import prior_start
    gals = [("minerva_uds_benchmark.fits", "1212906"), ("minerva_uds_benchmark.fits", "1197855")]
    models = [load(c, g)[1] for c, g in gals]
    k0 = jax.random.split(jax.random.PRNGKey(0))[1]
    kw = dict(n_live=200, num_delete=20, num_inner_steps=32, prior_batch=20000)

    def run(reg, model):
        eng, how = reg.get(model, "marginal", **kw)
        s = eng.sampler(phot_args(model))
        ev, _ = s.prior_evaluator(k0, n_total, 20000)
        ps = prior_start(None, eng.d_u, 200, n_total, k0, 20000, 2000, batch_eval=ev)
        s.prior_done()
        ps["live_x"] = s.to_x(ps["live_u"])
        ps["kept_x"] = s.to_x(ps["kept_u"])
        return ps, how, s.cache_info["cache"], eng

    reg = FE.EngineRegistry()
    psA, howA, cA, eng = run(reg, models[0])
    psB, howB, cB, _ = run(reg, models[1])
    psA2, howA2, cA2, _ = run(reg, models[0])
    check("c the 2nd and 3rd prior start reuse the engine and the cache",
          (howA, cA, howB, cB, howA2, cA2) == ("new", "miss", "reused", "hit", "reused", "hit"),
          f"{howA}/{cA}, {howB}/{cB}, {howA2}/{cA2}; cache {eng.cache_mb():.0f} MB for {n_total} draws "
          f"x {eng.n_bands} bands (1e6 draws: {eng.cache_mb() * 1e6 / n_total:.0f} MB)")
    # another prior start (other draws) on the same engine: the old cache is freed before the
    # new one fills, so a process never holds two
    mb_full = eng.cache_mb()
    s = eng.sampler(phot_args(models[1]))
    ev, _ = s.prior_evaluator(k0, 40000, 20000)
    freed = eng._fcache is None and s.cache_info["cache"] == "miss"
    prior_start(None, eng.d_u, 200, 40000, k0, 20000, 2000, batch_eval=ev)
    s.prior_done()
    check("c a miss frees the old cache before filling the new one (one cache per engine)",
          freed and abs(eng.cache_mb() - mb_full * 40000 / n_total) < 1e-6,
          f"old cache gone at the miss: {freed}; cache now {eng.cache_mb():.1f} MB (40000 draws)")
    for lab, model, cached in (("1212906 (again, cached)", models[0], psA2), ("1197855", models[1], psB)):
        unc, how, c, _ = run(FE.EngineRegistry(), model)        # a fresh engine: no cache
        diffs = {k: (np.array_equal(np.asarray(unc[k]), np.asarray(cached[k])) if isinstance(unc[k], np.ndarray)
                     else unc[k] == cached[k])
                 for k in ("live_u", "live_x", "threshold", "kept_u", "kept_x", "kept_l", "kept_logw",
                           "logz_disc", "logw_dropped", "logx_expected")}
        check(f"c {lab}: cached prior start = uncached (bitwise)", c == "miss" and all(diffs.values()),
              ", ".join(k for k, v in diffs.items() if not v) or "live set, threshold, discard evidence, "
              "kept discards identical")
    # against the code before the split (one fused function of u, as run_nss_core compiled it)
    mm = MassMarginal(models[1])
    fused = jax.jit(jax.vmap(lambda u: mm.loglike(mm._x_from_u(u)[0])))
    ref = prior_start(fused, mm.n_full, 200, n_total, k0, 20000, 2000)
    same_live = np.array_equal(ref["live_u"], psB["live_u"])
    dthr = abs(ref["threshold"] - psB["threshold"])
    dz = abs(ref["logz_disc"] - psB["logz_disc"])
    check("c 1197855: = the fused pre-split evaluation (same live set; threshold, log Z of the discards "
          "within 1e-8 nats)", same_live and dthr < 1e-8 and dz < 1e-8,
          f"live set {'identical' if same_live else 'DIFFERS'}, |d threshold| {dthr:.1e}, "
          f"|d log Z_disc| {dz:.1e}")


# ------------------------------------------------------------------ d
def test_d(out):
    print("d. prior fingerprint and engine reuse")
    from minerva_nss.fit.sampler import prior_start
    reg = FE.EngineRegistry(max_engines=8)
    kw = dict(n_live=200, num_delete=20, num_inner_steps=32, prior_batch=20000)
    a = load("minerva_uds_benchmark.fits", "1212906")[1]
    b = load("minerva_uds_specz1k.fits", "1152437")[1]
    c = load("minerva_cosmos_benchmark.fits", "2204022")[1]
    fa, fb, fc = (FE.prior_fingerprint(m, "marginal") for m in (a, b, c))
    ea, ha = reg.get(a, "marginal", **kw)
    eb, hb = reg.get(b, "marginal", **kw)
    ec, hc = reg.get(c, "marginal", **kw)
    check("d two UDS galaxies share an engine", fa == fb and eb is ea and (ha, hb) == ("new", "reused"),
          f"fingerprints {fa[:12]} / {fb[:12]}; {ha}, {hb}")
    check("d a COSMOS galaxy does not", fc != fa and ec is not ea and hc == "new",
          f"bands {len(c.bands)} vs {len(a.bands)}; fingerprint {fc[:12]}; {hc}")
    # a catalogue redshift: zred = { fixed = "catalog", column = "z_spec" }
    from minerva_nss.priors import read_prior_file
    text = open(os.path.join(PRIOR_FILES_DIR, "priors_production.toml")).read()
    lines = [ln for ln in text.splitlines() if ln.startswith("zred =")]
    assert len(lines) == 1
    path = os.path.join(out, "zcat_test.toml")
    with open(path, "w") as fh:
        fh.write(text.replace(lines[0], 'zred = { fixed = "catalog", column = "z_spec" }'))
    cfg = read_prior_file.load(path)
    ms = []
    for cat, gid in (("minerva_uds_benchmark.fits", "1212906"), ("minerva_uds_benchmark.fits", "1197855")):
        phot = read_photometry(os.path.join(CATS, cat), [gid])[0]
        m = build(phot, priors=cfg.resolve_redshift(os.path.join(CATS, cat), gid))
        use_tabulated_mass_prior(m)
        ms.append(m)
    f1, f2 = (FE.prior_fingerprint(m, "marginal") for m in ms)
    e1, h1 = reg.get(ms[0], "marginal", **kw)
    e2, h2 = reg.get(ms[1], "marginal", **kw)
    check("d catalogue-z prior: each galaxy its own engine (and not the free-z one)",
          len({f1, f2, fa}) == 3 and e1 is not e2 and e1 is not ea and (h1, h2) == ("new", "new"),
          f"z {ms[0].fixed['zred']:.3f} / {ms[1].fixed['zred']:.3f}; fingerprints {f1[:12]} / {f2[:12]}; "
          f"{h1}, {h2}")
    # the same catalogue-z galaxy again: reused (same z, same fingerprint)
    phot = read_photometry(os.path.join(CATS, "minerva_uds_benchmark.fits"), ["1212906"])[0]
    m3 = build(phot, priors=cfg.resolve_redshift(os.path.join(CATS, "minerva_uds_benchmark.fits"), "1212906"))
    use_tabulated_mass_prior(m3)
    e3, h3 = reg.get(m3, "marginal", **kw)
    check("d the same catalogue-z galaxy rebuilt: reused", e3 is e1 and h3 == "reused", h3)
    # a catalogue-z engine stores no prior-draw cache (it could never be hit)
    s1 = e1.sampler(phot_args(ms[0]))
    k0 = jax.random.split(jax.random.PRNGKey(0))[1]
    ev, _ = s1.prior_evaluator(k0, 40000, 20000)
    prior_start(None, e1.d_u, 200, 40000, k0, 20000, 2000, batch_eval=ev)
    s1.prior_done()
    check("d catalogue-z prior: no prior-draw cache stored",
          FE.z_per_galaxy(ms[0]) and not FE.z_per_galaxy(a) and s1.cache_info["cache"] == "off"
          and e1.cache_mb() == 0.0, f"cache {s1.cache_info['cache']}, {e1.cache_mb()} MB")
    # the fingerprint ignores the photometry and nothing else: change a prior table entry
    a2 = load("minerva_uds_benchmark.fits", "1212906")[1]
    import copy                                  # the prior tables are shared between models:
    a2.mprior = copy.deepcopy(a2.mprior)         # change a copy
    a2.mprior.pdf_table = a2.mprior.pdf_table.copy()
    a2.mprior.pdf_table[100, 300] = np.nextafter(a2.mprior.pdf_table[100, 300], np.inf)
    f_tab = FE.prior_fingerprint(a2, "marginal")
    a3 = load("minerva_uds_benchmark.fits", "1212906")[1]
    a3.ratios = copy.deepcopy(a3.ratios)
    sp = a3.ratios._age._fwd                     # a scipy CubicSpline (attributes in __slots__)
    c_ = np.array(sp.c)
    c_[0, 0] = np.nextafter(c_[0, 0], np.inf)
    sp.c = c_
    f_spl = FE.prior_fingerprint(a3, "marginal")
    check("d the fingerprint is repeatable, and a one-ulp change in a prior table or in the "
          "age-of-universe spline changes it", FE.prior_fingerprint(a, "marginal") == fa
          and len({f_tab, f_spl, fa}) == 3,
          f"table {f_tab != fa}, spline {f_spl != fa} (spline c set: {bool(np.array_equal(sp.c, c_))})")
    # one engine per process: a new one replaces the old (whose cache is freed)
    r2 = FE.EngineRegistry()
    e_a, _ = r2.get(a, "marginal", **kw)
    e_a._fcache = ("x", [np.zeros(3)])           # stands in for a stored cache
    e_c, hc2 = r2.get(c, "marginal", **kw)
    _, h = r2.get(a, "marginal", **kw)
    check(f"d at most {FE.MAX_ENGINES} engine per process; the old one dropped, its cache freed",
          FE.MAX_ENGINES == 1 and len(r2) == 1 and e_a._fcache is None and e_a._c == {}
          and (hc2, h) == ("new", "new"),
          f"{len(r2)} engine(s); old engine's cache freed {e_a._fcache is None}; the first again: {h}")


# ------------------------------------------------------------------ g
def test_g():
    print("g. log weights, finalise and key splits with fixed shapes = blackjax / jax")
    from blackjax.ns.utils import finalise, log_weights
    d = 4

    def gauss(u):
        return -0.5 * jnp.sum((u - 0.5) ** 2) / 0.05 ** 2

    def half_inf(u):                         # -inf on half the prior: deaths at -inf
        return jnp.where(u[0] < 0.5, -jnp.inf, gauss(u))

    def some_nan(u):
        return jnp.where(u[1] < 0.02, jnp.nan, gauss(u))

    for name, f, n_it in (("Gaussian", gauss, 60), ("-inf on half the prior", half_inf, 40),
                          ("NaN on 2% of the prior", some_nan, 20)):
        algo = nss_algorithm(FE.cube_logprior, f, 8, 10)
        key = jax.random.PRNGKey(3)
        state = jax.jit(algo.init)(jax.random.uniform(key, (100, d), dtype=jnp.float64))
        step = jax.jit(algo.step)
        dead = []
        for i in range(n_it):
            state, info = step(jax.random.fold_in(key, i), state)
            dead.append(info._replace(update_info=None))
        kw = jax.random.PRNGKey(9)
        fin = finalise(state, dead, update_info=False)
        ref = np.asarray(log_weights(kw, fin, shape=100))
        pos, lgl, lgb = FE.finalise_np(state, dead)
        new = FE.log_weights_fixed(kw, lgl, lgb, shape=100)
        same_fin = (np.array_equal(pos, np.asarray(fin.particles.position))
                    and np.array_equal(lgl, np.asarray(fin.particles.loglikelihood), equal_nan=True)
                    and np.array_equal(lgb, np.asarray(fin.particles.loglikelihood_birth), equal_nan=True))
        bit = np.array_equal(ref, new, equal_nan=True)
        fin_ = np.isfinite(ref) & np.isfinite(new)
        dmax = float(np.max(np.abs(ref[fin_] - new[fin_]))) if fin_.any() else 0.0
        same_inf = np.array_equal(np.isfinite(ref), np.isfinite(new))
        check(f"g {name}: finalise_np = finalise; log_weights_fixed = log_weights "
              f"({lgl.size} points, padded to {FE._capacity(lgl.size)})",
              same_fin and same_inf and dmax <= 1e-12,
              f"bitwise {bit}, max |d log w| {dmax:.1e}, same non-finite set {same_inf}, "
              f"{np.sum(~np.isfinite(lgl))} non-finite log L")
    k = jax.random.PRNGKey(4)
    ok = all(np.array_equal(FE.split_keys(k, n), np.asarray(jax.random.split(k, n)))
             for n in (1, 17, 16384, 20001))
    check("g split_keys(key, n) = jax.random.split(key, n)", ok, "n = 1, 17, 16384, 20001")


# ------------------------------------------------------------------ e + f
#: short fits that end with status ok (so they are postprocessed and queued for spectra)
SHORT = ["--n-live", "100", "--num-delete", "10", "--num-inner-steps", "16", "--n-prior-start", "20000",
         "--max-seconds", "900"]


def run(cmd, log, env=None):
    t0 = time.time()
    r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, env=env)
    with open(log, "w") as fh:
        fh.write(" ".join(cmd) + "\n" + r.stdout + r.stderr)
    return r.returncode, time.time() - t0, r.stdout + r.stderr


def put(q, cat, gid, prior, seed, outdir):
    stem = fit_stem(gid, prior, seed, "bb_mb")          # the worker's default band set
    with open(os.path.join(q, "." + stem), "w") as fh:
        fh.write(f"{os.path.join(CATS, cat)} {gid} {prior} {seed} {outdir}\n")
    os.rename(os.path.join(q, "." + stem), os.path.join(q, stem))
    return stem


def strict_json(path):
    def bad(c):
        raise ValueError(f"non-JSON token {c}")
    with open(path) as fh:
        return json.load(fh, parse_constant=bad)


def test_ef(out):
    print("e/f. worker: no recompile after the first galaxy, and the contract")
    root = os.path.join(out, "worker")
    shutil.rmtree(root, ignore_errors=True)
    q, pd, qs, res = (os.path.join(root, d) for d in ("Q", "PD", "QS", "res"))
    for d in (q, pd, qs, res):
        os.makedirs(d)
    good = ["1212906", "1197855", "1215494"]          # UDS, one band list (z 2.1, 4.0, 0.14)
    stems = [put(q, "minerva_uds_benchmark.fits" if g != "1215494" else "minerva_uds_specz1k.fits",
                 g, "production", 0, res) for g in good]
    bad = put(q, "minerva_uds_benchmark.fits", "999999999", "production", 0, res)
    nocat = put(q, "no_such_catalog.fits", "1212906", "production", 1, res)
    # claim order: 1197855 (first by name), then the items of its engine (catalogue and prior):
    # 1212906, 999999999; then by name: the missing catalogue, 1215494; 999999998 is left
    other = put(q, "minerva_uds_specz1k.fits", "999999998", "production", 0, res)
    cmd = [PY, "-u", "-m", "minerva_nss.fit.run_fits", "--worker", "--queue", q, "--pass-dir", pd,
           "--worker-id", "w1", "--max-fits", "5", "--spec-queue", qs, "--save-draws", "400"] + SHORT
    rc, wall, txt = run(cmd, os.path.join(root, "w1.log"))
    lines = [ln for ln in txt.splitlines() if ln.startswith("[worker w1] ") and " rc " in ln]
    print("\n".join("     " + ln for ln in lines))
    check("f worker exit 0 after --max-fits 5", rc == 0 and len(lines) == 5, f"exit {rc}, {len(lines)} "
          f"fits, {wall:.0f} s")
    claimed = open(os.path.join(pd, "w1.claimed")).read().split()
    left = sorted(n for n in os.listdir(q) if not n.startswith("."))
    check("f claims: 5 claimed (PD/w1.claimed), the 6th left in the queue",
          len(claimed) == 5 and left == [other] and sorted(os.listdir(os.path.join(q, ".taken"))) == sorted(claimed),
          f"claimed {claimed}, left {left}")
    rcs = {s: open(os.path.join(pd, f"{s}.rc")).read() if os.path.exists(os.path.join(pd, f"{s}.rc")) else None
           for s in stems + [bad, nocat]}
    check("f rc files: 0 for the fits and the bad id, 1 for the missing catalogue",
          all(rcs[s] == "0\n" for s in stems + [bad]) and rcs[nocat] == "1\n", str(rcs))
    sb = strict_json(os.path.join(res, f"{bad}.json"))
    check("f bad id -> status bad_input json", sb.get("status") == "bad_input" and "logZ" not in sb,
          f"{sb.get('status')}: {sb.get('reason')}")
    spec = sorted(n for n in os.listdir(qs) if not n.startswith("."))
    ok_spec = spec == sorted(stems) and all(
        open(os.path.join(qs, s)).read().strip() == os.path.join(res, f"{s}_post.h5") for s in spec)
    check("f spectra queue: the three fits' _post.h5, nothing for bad_input / failure", ok_spec, str(spec))
    logs_ok = []
    for s in stems + [bad, nocat]:
        lg = open(os.path.join(res, f"{s}.log")).read().splitlines()
        logs_ok.append(lg[0].startswith("affinity") and lg[-1].startswith("[worker] peak memory this fit: "))
    check("f per-fit logs: affinity line first, peak memory last", all(logs_ok), str(logs_ok))
    tb = open(os.path.join(res, f"{nocat}.log")).read()
    check("f the failed fit's traceback is in its log", "Traceback" in tb and "no_such_catalog" in tb, "")
    # e: compiles
    order = [ln.split()[2] for ln in lines]
    fits = [s for s in order if s in stems]          # the three galaxies in the order fitted
    js = [strict_json(os.path.join(res, f"{s}.json")) for s in fits]
    comp = [j["engine"]["xla_compiles_this_fit"] for j in js]
    wl = {ln.split()[2]: ln for ln in lines}
    comp_w = [int(wl[s].split("XLA compiles ")[1].split(",")[0]) for s in fits]
    eng = [(j["engine"]["reused"], j["engine"]["prior_draw_cache"]) for j in js]
    check("e 2nd and 3rd galaxy on one engine: 0 XLA compiles (whole fit, postprocessing included)",
          comp[1] == 0 and comp[2] == 0 and comp_w[1] == 0 and comp_w[2] == 0
          and eng == [(False, "miss"), (True, "hit"), (True, "hit")],
          f"fit order {[s.split('_')[0] for s in order]}; compiles per galaxy fit (json: build to json) "
          f"{comp}, (worker: whole item) {comp_w}; engine reused / cache {eng}; "
          f"compile_s {[round(j['compile_s'], 2) for j in js]}")
    check("f status and peak memory in the json", all(j["status"] in ("ok", "timed_out") and
                                                      j.get("peak_memory_mb", 0) > 0 for j in js),
          f"{[(j['status'], round(j['peak_memory_mb'])) for j in js]}; {js[0].get('peak_memory_how')}")

    # --latest-start in the past: skip, no rc, exit 0
    rc2, _, txt2 = run([PY, "-u", "-m", "minerva_nss.fit.run_fits", "--worker", "--queue", q,
                        "--pass-dir", pd, "--worker-id", "w2", "--latest-start", str(time.time() - 10)] + SHORT, os.path.join(root, "w2.log"))
    check("f past --latest-start: PD/STEM.skip, no rc, queue emptied, exit 0",
          rc2 == 0 and os.path.exists(os.path.join(pd, f"{other}.skip"))
          and not os.path.exists(os.path.join(pd, f"{other}.rc"))
          and not [n for n in os.listdir(q) if not n.startswith(".")], f"exit {rc2}")
    rc3, _, _ = run([PY, "-u", "-m", "minerva_nss.fit.run_fits", "--worker", "--queue", q,
                     "--pass-dir", pd, "--worker-id", "w3"], os.path.join(root, "w3.log"))
    check("f empty queue: exit 0 at once", rc3 == 0, f"exit {rc3}")
    rc4, _, t4 = run([PY, "-m", "minerva_nss.fit.run_fits", "--worker", "--queue", q,
                      "--pass-dir", pd, "--worker-id", "w4", "--id", "1"], os.path.join(root, "w4.log"))
    check("f --id with --worker refused", rc4 == 2 and "must not be given" in t4, f"exit {rc4}")

    # the same fit by the one-galaxy command line: same files, same JSON keys, same numbers
    cli = os.path.join(root, "cli")
    s1 = fits[1]                      # the 2nd galaxy fitted: reused engine and prior-draw cache
    cat1 = "minerva_uds_specz1k.fits" if s1.startswith("1215494") else "minerva_uds_benchmark.fits"
    rc5, _, _ = run([PY, "-m", "minerva_nss.fit.run_fits", "--catalog", os.path.join(CATS, cat1),
                     "--id", s1.split("_")[0], "--tag", "production_seed0", "--seed", "0",
                     "--priors", "minerva_nss/prior_files/priors_production.toml",
                     "--out", cli, "--save-draws", "400"] + SHORT, os.path.join(root, "cli.log"))
    fw = sorted(n for n in os.listdir(res) if n.startswith(s1) and not n.endswith(".log"))
    fc = sorted(os.listdir(cli))
    jw, jc = strict_json(os.path.join(res, f"{s1}.json")), strict_json(os.path.join(cli, f"{s1}.json"))
    check("f worker fit = one-galaxy CLI: same files, same JSON keys",
          rc5 == 0 and fw == fc and set(jw) == set(jc), f"worker {fw}, cli {fc}; keys only in one: "
          f"{sorted(set(jw) ^ set(jc))}")
    if jw.get("status") == "ok" and jc.get("status") == "ok" and jw["iterations"] == jc["iterations"]:
        dz = abs(jw["logZ"] - jc["logZ"])
        dp = max(abs(np.asarray(jw["percentiles"][k]) - np.asarray(jc["percentiles"][k])).max()
                 for k in jw["percentiles"])
        check("f ... and the same numbers (reused engine + cache vs a fresh process)",
              dz == 0 and dp == 0, f"|d logZ| {dz:.1e}, max |d percentile| {dp:.1e}")
    else:
        check("f ... and the same numbers", False,
              f"status {jw.get('status')} / {jc.get('status')}, iterations {jw.get('iterations')} / "
              f"{jc.get('iterations')}")


# ------------------------------------------------------------------ h
def test_h(out):
    print("h. worker failure paths (no fits) and the threefry guard")
    import contextlib
    import io
    import threading
    from minerva_nss.fit import run_fits as NJ
    base = os.path.join(out, "h")
    shutil.rmtree(base, ignore_errors=True)
    os.makedirs(base)

    def bounded(f, timeout=20):                  # f() in a thread: a spin shows as a timeout
        box = {}

        def go():
            try:
                box["ret"] = f()
            except BaseException as e:            # noqa: BLE001
                box["exc"] = e
        th = threading.Thread(target=go, daemon=True)
        th.start()
        th.join(timeout)
        return ("spinning" if th.is_alive() else None), box

    # 3. claims: .taken missing at the rename -> recreated once, claimed
    q = os.path.join(base, "q1")
    os.makedirs(q)
    open(os.path.join(q, "A"), "w").write("c 1 production 0 /x\n")
    taken = os.path.join(q, ".taken")
    with contextlib.redirect_stdout(io.StringIO()):
        NJ._rename_claim(q, "A", taken)
    check("h claim with Q/.taken missing: recreated once, claimed",
          os.path.exists(os.path.join(taken, "A")) and not os.path.exists(os.path.join(q, "A")))
    # an item gone before the rename (another worker): skipped, queue then empty -> None
    open(os.path.join(q, "B"), "w").write("c 2 production 0 /x\n")
    read0 = NJ._read_item

    def vanish(path):
        f = read0(path)
        if os.path.basename(path) == "B" and os.path.exists(path):
            os.remove(path)                       # "another worker" takes it
        return f
    NJ._read_item = vanish
    try:
        st, box = bounded(lambda: NJ._claim(q, None))
    finally:
        NJ._read_item = read0
    check("h an item taken by another worker is skipped (ENOENT on the item)",
          st is None and box.get("ret", "x") is None and "exc" not in box, f"{st or box}")
    # EACCES on the rename (read-only queue dir): raises, does not spin
    q2 = os.path.join(base, "q2")
    os.makedirs(os.path.join(q2, ".taken"))
    open(os.path.join(q2, "C"), "w").write("c 3 production 0 /x\n")
    os.chmod(q2, 0o555)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            st, box = bounded(lambda: NJ._claim(q2, None))
    finally:
        os.chmod(q2, 0o755)
    check("h a rename failing with EACCES raises (the worker exits non-zero), no spin",
          st is None and isinstance(box.get("exc"), PermissionError), f"{st or repr(box.get('exc'))}")

    # 2. the fit's log cannot be opened (OUTDIR/STEM.log is a directory): rc 1, traceback, go on
    q3, pd = os.path.join(base, "q3"), os.path.join(base, "pd")
    os.makedirs(q3)
    od = os.path.join(base, "fits")
    os.makedirs(os.path.join(od, "1_production_bb_mb_seed0.log"))
    put(q3, os.path.join(base, "no_such.fits"), "1", "production", 0, od)
    put(q3, os.path.join(base, "no_such.fits"), "2", "production", 0, od)
    args = NJ.build_parser().parse_args(["--worker", "--queue", q3, "--pass-dir", pd,
                                         "--worker-id", "wh", "--max-fits", "5"])
    err, outp = io.StringIO(), io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(outp):
        rc_w = NJ.worker_main(args)
    rcs = {n: open(os.path.join(pd, n)).read().strip() for n in sorted(os.listdir(pd)) if n.endswith(".rc")}
    check("h a fit log that cannot be opened: rc 1, traceback in the worker's log, the worker goes on",
          rc_w == 0 and rcs == {"1_production_bb_mb_seed0.rc": "1", "2_production_bb_mb_seed0.rc": "1"}
          and "IsADirectoryError" in err.getvalue() and "cannot open the fit's log" in outp.getvalue(),
          f"worker exit {rc_w}; rc files {rcs}")

    # 5. the spectra-queue entry cannot be written: logged, rc unaffected (no exception)
    od5 = os.path.join(base, "fits5")
    os.makedirs(od5)
    open(os.path.join(od5, "9_production_seed0.json"), "w").write("{}")
    open(os.path.join(od5, "9_production_seed0_post.h5"), "w").write("x")
    blocker = os.path.join(base, "a_file")
    open(blocker, "w").close()
    info, err = {}, io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            NJ._queue_spectra(os.path.join(blocker, "qs"), "9_production_seed0", od5, info)
        raised = None
    except Exception as e:                        # noqa: BLE001
        raised = e
    check("h a spectra-queue entry that cannot be written: logged, no exception (rc stays 0)",
          raised is None and "spectra" not in info and "spectra queue entry not written" in
          info.get("error", "") and "Traceback" in err.getvalue(), f"{raised!r}; {info}")

    # 6. the threefry guard
    jax.config.update("jax_threefry_partitionable", False)
    try:
        FE.Engine(None, "marginal", 200, 20, 32, 20000)
        msg = None
    except RuntimeError as e:
        msg = str(e)
    finally:
        jax.config.update("jax_threefry_partitionable", True)
    check("h engine build refuses jax_threefry_partitionable = False", msg is not None
          and "threefry_partitionable" in msg, msg or "no error")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", default=None, help="scratch folder (default: a new temporary one)")
    p.add_argument("--parts", default="abcdefgh")
    p.add_argument("--n", type=int, default=1000, help="prior draws per galaxy in part a")
    a = p.parse_args()
    out = os.path.abspath(a.out or tempfile.mkdtemp(prefix="test_compile_once_"))
    os.makedirs(out, exist_ok=True)
    print(f"outputs in {out}; jax {jax.__version__}")
    t0 = time.time()
    if "a" in a.parts or "b" in a.parts:
        test_ab(a.n)
    if "c" in a.parts:
        test_c()
    if "d" in a.parts:
        test_d(out)
    if "g" in a.parts:
        test_g()
    if "e" in a.parts or "f" in a.parts:
        test_ef(out)
    if "h" in a.parts:
        test_h(out)
    print(f"({time.time() - t0:.0f} s)")
    print(f"RESULT: {'PASS' if not fails else 'FAIL ' + ', '.join(fails)}")


if __name__ == "__main__":
    main()
