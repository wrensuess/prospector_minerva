"""NSS with stellar mass integrated out of the likelihood, exactly: same model, same prior,
same posterior and evidence; 25 sampled parameters instead of 26.

Why: the photometry pins the flux normalization, i.e. mass x L/M(age, dust, Z, z), to a few
hundredths of a dex. In the 26-d space the likelihood region is a thin sheet curved along
that ridge, and the slice chains barely move (different seeds then disagree). With mass
integrated out, the remaining 25-d region is as roomy as an ellipsoid of the live covariance.

The joint prior is the efsps-photfit (Prospector-beta) one, unchanged:
    pi(z) p(m | z) p(Z | m) prod_j p(r_j | z, m) pi(rest)
  p(m | z)    the tabulated mass-function prior (mass_and_redshift_priors.TabulatedMassPrior): the
              piecewise-linear density its inverse CDF inverts
  p(Z | m)    truncated normal, loc / scale from the mass-metallicity table at m
  r_j         = clip(y_j, lo_r, hi_r), with the UNCLIPPED y_j = expected_j(z, m) + o_j and
              o_j a Student-t(nu=2, scale s) truncated to |o_j| <= hw. y_j is sampled
              (not r_j), so the prior's point masses at the clip bounds are kept exactly.
Sampling coordinates x (25-d, unit cube): zred and every mass-independent parameter keep
their standard unit-cube coordinate (inverse CDF); logzsol and y_j are linear in their
physical range (y_j over [min expected_j - hw, max expected_j + hw]).

For each x:
    q(m; x)     = p(m | z) p(Z | m) prod_j p(y_j | z, m) x (constant Jacobians)
    log prior   = log g(x),   g(x) = integral q(m; x) dm               (the marginal prior)
    log like    = log integral L(m, x) q(m; x) dm - log g(x)
L(m, x) needs the emulator once: logmass is not an emulator input (it predicts flux per
1e10 Msun), so only the flux scale 10^(m - REF) changes with m. The m integrals use a
coarse grid over the whole prior range (the prior integral), and for the likelihood integral
a fine grid (the "window") around the likelihood's peak in mass, plus the coarse grid for the
rest of the range (trapezoid; tests/test_mass_integrated_likelihood.py measures the error
against brute force).
The rest matters for faint galaxies: as m drops the model flux goes to zero and L levels off
only ~(S/N)^2/2 nats below its peak, while the mass function rises, so at total S/N <~ 5 most
of the integral can lie below the window. The mass posterior is recovered by drawing m from
L(m, x) q(m; x) for each posterior sample (sample_logmass).

    mm = MassMarginal(model)              # model with the tabulated mass prior
    mm.loglike(x), mm.logprior(x)         # for blackjax.nss
    mm.x_from_u(u)                        # standard 26-d prior draws -> (x, logmass)
    mm.theta(x, logmass)                  # -> 26-d theta
    mm.sample_logmass(key, x)             # one posterior draw of logmass given x

Photometry as an argument (likelihood.PhotArgs, so one compiled function serves every galaxy
with the same band list and prior): mm.loglike_p(x, phot), mm.logprior_and_loglike_p,
mm.sample_logmass_p(key, x, phot), mm.log_like_m_p(x, m, phot). The methods above are these with
the model's own photometry (mm.phot). For the prior start, the emulator output does not depend on
the galaxy (logmass is not a network input): mm.features(x) -> f (flux per 1e10 Msun in every band
of the band list), then mm.logprior_and_loglike_f(x, f, phot) is the same number as
mm.logprior_and_loglike_p(x, phot) (the same arithmetic, the network run elsewhere).

The A_V cap (a soft ceiling on dust2 that depends on mass; apply_priors.check_cap / lnw_jax) comes
with the model: by default MassMarginal(model) applies the cap of the prior the model was built
from (model.nss_prior_config.dust_cap(), the prior file's av_cap), so every caller fits the same
prior. dust_cap="none" turns it off explicitly (tests only); a dict (dust2 units,
apply_priors.CAP_KEYS) replaces it. The factor w(dust2; m) multiplies L q inside the mass integral
(it depends on m through the cap). It is part of the likelihood, so the prior draws and log g do
not include it; logZ includes the global constant ln C = ln E_pi[w]. Without a cap w = 1 and
none of this is computed.
"""
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import ndtr

from efsps_photfit.emulator import ARSINH_A, ARSINH_B, REF_LOGMASS
from minerva_nss.fit.likelihood import JaxLogLike
from minerva_nss.fit.jax_prior_transform import truncated_t2_ppf, simple_ppf

COARSE_DX = 0.05        # dex: the coarse grid over the whole prior range, for the prior integral
                        # g(x) and the expected SFH ratios (interpolated to the fine grid); 111
                        # points over 7-12.5, 131 over 6-12.5
N_FINE = 41             # the likelihood integral, over +-N_SIG sigma around the peak in mass
N_SIG = 8.0
MIN_HALF = 0.02         # dex; the fine grid never spans less than +-MIN_HALF
EDGE_NATS = 12.0        # peak beyond a prior bound: the fine grid spans this drop of log(L q)
                        # from the bound (trapezoid bias ~0.0075 nats; truncation < e^-12)
FALL_START = 0.02       # no positive peak amplitude: the fine grid spans the fall of log L from
                        # FALL_START to EDGE_NATS nats below its top
N_S_TABLE = 20001       # expected-ratio table in the shifted age s (~1.4 dex: ~7e-5 dex steps)


def model_dust_cap(model, dust_cap=None):
    """The A_V cap to apply (dust2 units) or None: dust_cap None -> the cap of the prior the
    model was built from (model.nss_prior_config.dust_cap()); "none" -> no cap; a dict -> it."""
    if dust_cap is None:
        cfg = getattr(model, "nss_prior_config", None)
        if cfg is None:
            raise ValueError("the model carries no prior config (build it with build_model.build), "
                             "so its A_V cap (av_cap) is unknown; pass dust_cap explicitly, or "
                             "dust_cap=\"none\" for no cap")
        return cfg.dust_cap()
    if isinstance(dust_cap, str):
        if dust_cap != "none":
            raise ValueError(f"dust_cap: a cap dict, None (the model's) or \"none\", not {dust_cap!r}")
        return None
    return dust_cap


class MassMarginal:
    def __init__(self, model, n_coarse=None, n_fine=N_FINE, dust_cap=None):
        self.ll = JaxLogLike(model)
        pt = self.pt = self.ll.pt
        if not pt.m_tab:
            raise ValueError("needs the tabulated mass prior (use_tabulated_mass_prior).")
        col = model.col
        if "logzsol" not in col or pt.ratio_cols.size == 0:
            raise ValueError("expects free logzsol and SFH ratios.")
        self.n_full = model.n_dim
        self.im = col["logmass"]
        self.keep = np.array([c for c in range(model.n_dim) if c != self.im])   # x[k] <-> theta[keep[k]]
        self.n_dim = self.keep.size
        xi = {c: k for k, c in enumerate(self.keep)}
        self.x_z = xi[col["zred"]] if "zred" in col else None
        self.c_z = col.get("zred")
        self.c_zsol = col["logzsol"]
        self.x_zsol = xi[self.c_zsol]
        self.zsol_lo, self.zsol_hi = (float(v) for v in model.bounds["logzsol"])
        self.c_r = pt.ratio_cols                              # theta columns of the ratios
        self.x_r = np.array([xi[c] for c in self.c_r])
        self.r_j = pt.ratio_j
        self.r_lo, self.r_hi = pt.ratio_lo, pt.ratio_hi
        self.hw, self.ts = pt.hw, pt.ts
        tab = np.asarray(pt.ratio_table)[:, self.r_j]          # expected ratios on z_eff nodes
        self.y_lo = jnp.asarray(tab.min(axis=0) - self.hw)
        self.y_hi = jnp.asarray(tab.max(axis=0) + self.hw)
        self.simple = [(xi[c], c, kind, lo, hi, args) for c, kind, lo, hi, args in pt.simple]
        self.m_lo, self.m_hi = float(model.mprior.lo), float(model.mprior.hi)
        mg = np.asarray(model.mprior.grid)
        self.m_dx = float(mg[1] - mg[0])                       # the mass prior's node spacing
        if not np.allclose(np.diff(mg), self.m_dx) or abs(mg[0] - self.m_lo) > 1e-12:
            raise ValueError("expects the mass prior on a uniform grid starting at its lower bound")
        if n_coarse is None:
            n_coarse = int(round((self.m_hi - self.m_lo) / COARSE_DX)) + 1
        self.mc = jnp.linspace(self.m_lo, self.m_hi, n_coarse)
        self.wc = self._trap_w(self.mc)
        # outside the window, log L as a quadratic in the amplitude A (see _integrand): its constant
        # (PhotArgs.logl0), and A on the coarse grid, 10^(m - REF) (galaxy-independent, numpy)
        # times mu (the galaxy's)
        self.phot = self.ll.phot                               # the model's own photometry
        self._logl0 = float(self.phot.logl0)
        self._A_c_unit = jnp.asarray(10.0 ** (np.asarray(self.mc) - REF_LOGMASS))
        self._A_c = self._A_c_unit * self.phot.mu
        self.n_fine = int(n_fine)
        self.log_jac = float(np.log(self.zsol_hi - self.zsol_lo)
                             + np.sum(np.log(np.asarray(self.y_hi - self.y_lo))))
        # t2 normalization: D = hw / sqrt(2 s^2 + hw^2) (CDF mass inside +-hw)
        self._log_t2_norm = float(np.log(self.ts ** 2)
                                  - np.log(self.hw / np.sqrt(2 * self.ts ** 2 + self.hw ** 2)))
        self._build_ratio_table()
        # the A_V cap: the model's prior file's unless dust_cap is given; the apply_priors module
        # (kept as self._dpr) checks it and evaluates ln w (dust_lnw)
        dust_cap = model_dust_cap(model, dust_cap)
        self.dust_cap = None
        if dust_cap is not None:
            from minerva_nss.priors import apply_priors as DPR
            if "dust2" not in col:
                raise ValueError("the A_V cap needs a free dust2")
            self.dust_cap = DPR.check_cap(dust_cap)
            self.c_dust2 = col["dust2"]
            self._dpr = DPR
        self.batch_loglike = jax.jit(jax.vmap(self.loglike))
        self.batch_logprior = jax.jit(jax.vmap(self.logprior))
        self.batch_both = jax.jit(jax.vmap(self.logprior_and_loglike))
        self._batch_x_from_u = jax.jit(jax.vmap(self._x_from_u))
        self.batch_theta = jax.jit(jax.vmap(self.theta))

    # ------------------------------------------------------------------ expected-ratio table
    def _build_ratio_table(self, n_s=N_S_TABLE):
        """The expected SFH ratios depend on (z, m) only through the shifted age
        s = log10 age(z) + delta_t_dex(m) (efsps_photfit.sfh ExpectedRatios.z_eff: shift, clip,
        invert age -> z_eff, clamp to Z_SHIFT_CLAMP, interpolate the log z_eff table). Tabulate
        E_j(s) once with that same chain, on a uniform s grid between the ages at the clamp
        redshifts (E is constant outside); tests/test_mass_integrated_likelihood.py measures the
        error."""
        pt = self.pt
        from efsps_photfit import sfh as S
        zlo, zhi = S.Z_SHIFT_CLAMP
        s0, s1 = np.log10(pt.age_zmax), np.log10(pt.age_zmin)
        s = jnp.linspace(s0, s1, n_s)

        def exact(si):
            shifted = jnp.clip(10.0 ** si, 0.1, pt.age0 - 0.1)
            ze = pt.z_of_age(shifted)
            ze = jnp.where(shifted <= pt.age_zmax, zhi,
                           jnp.where(shifted >= pt.age_zmin, zlo, ze))
            lz = jnp.log(jnp.clip(ze, zlo, zhi))
            return jax.vmap(lambda col: jnp.interp(lz, pt.log_zeff, col),
                            in_axes=1)(pt.ratio_table)[self.r_j]

        self._s0, self._ds = float(s0), float((s1 - s0) / (n_s - 1))
        self._n_s = int(n_s)
        self._etab = jax.jit(jax.vmap(exact))(s)                   # (n_s, n_r)

    def log10_age(self, z):
        return jnp.log10(self.pt.age(z))

    def exp_ratios_tab(self, log10_age_z, m):
        """Tabulated expected ratios for a vector of m at one z: (M,) -> (M, n_r)."""
        from minerva_nss.fit.jax_prior_transform import delta_t_dex
        s = log10_age_z + delta_t_dex(m)
        t = jnp.clip((s - self._s0) / self._ds, 0.0, self._n_s - 1.0)
        i = jnp.clip(jnp.floor(t).astype(jnp.int32), 0, self._n_s - 2)
        w = (t - i)[:, None]
        return (1.0 - w) * self._etab[i] + w * self._etab[i + 1]

    @staticmethod
    def _trap_w(g):
        h = g[1] - g[0]
        return jnp.full(g.shape, h).at[0].set(h / 2).at[-1].set(h / 2)

    # ------------------------------------------------------------------ coordinates
    def _z(self, x):
        if self.x_z is None:
            return jnp.asarray(self.pt.z_fixed, dtype=x.dtype)
        return self.pt.z_ppf(x[self.x_z])

    def zsol(self, x):
        return self.zsol_lo + (self.zsol_hi - self.zsol_lo) * x[self.x_zsol]

    def y(self, x):
        return self.y_lo + (self.y_hi - self.y_lo) * x[self.x_r]

    def theta(self, x, logmass):
        """26-d theta for the network and the outputs (mass-independent given x and m)."""
        th = jnp.zeros(self.n_full, dtype=x.dtype)
        z = self._z(x)
        if self.c_z is not None:
            th = th.at[self.c_z].set(z)
        th = th.at[self.im].set(logmass)
        th = th.at[self.c_zsol].set(self.zsol(x))
        th = th.at[self.c_r].set(jnp.clip(self.y(x), self.r_lo, self.r_hi))
        for k, c, kind, lo, hi, args in self.simple:
            th = th.at[c].set(simple_ppf(kind, x[k], lo, hi, args))
        return th

    def _x_from_u(self, u):
        if u.shape[-1] != self.n_full:          # JAX would clamp out-of-range indices silently
            raise ValueError(f"x_from_u needs {self.n_full}-d standard cube draws, got {u.shape[-1]}")
        pt = self.pt
        z = pt.z_fixed if self.c_z is None else pt.z_ppf(u[self.c_z])
        m = pt.mass_ppf(u[self.im], z)
        th = pt(u)                                              # standard transform
        off = truncated_t2_ppf(u[self.c_r], self.hw, self.ts)
        y = self.exp_ratios_tab(self.log10_age(z), jnp.atleast_1d(m))[0] + off
        x = u[self.keep]
        x = x.at[self.x_zsol].set((th[self.c_zsol] - self.zsol_lo) / (self.zsol_hi - self.zsol_lo))
        x = x.at[self.x_r].set((y - self.y_lo) / (self.y_hi - self.y_lo))
        return x, m

    def x_from_u(self, u):
        """Standard 26-d unit-cube prior draws -> (x, logmass): the same prior draw."""
        x, m = self._batch_x_from_u(jnp.asarray(np.asarray(u, dtype=float)))
        return np.asarray(x), np.asarray(m)

    # ------------------------------------------------------------------ densities
    def log_q(self, x, m):
        """log q(m; x) on a vector of m (prior part, including the constant Jacobians)."""
        pt = self.pt
        z = self._z(x)
        ra, rb, wa, wb = pt.tab_rows_and_weights(z)
        pdf = wa * pt.tab_pdf[ra] + wb * pt.tab_pdf[rb]
        norm = wa * pt.tab_cum[ra, -1] + wb * pt.tab_cum[rb, -1]
        lp_m = jnp.log(jnp.interp(m, pt.m_grid, pdf)) - jnp.log(norm)
        # p(Z | m): truncated normal (jax_prior_transform.JaxPriorTransform.__call__)
        zs = self.zsol(x)
        loc = jnp.interp(m, pt.mm_x, pt.mm_p50)
        sig = jnp.interp(m, pt.mm_x, pt.mm_p84) - jnp.interp(m, pt.mm_x, pt.mm_p16)
        a = ndtr((self.zsol_lo - loc) / sig)
        b = ndtr((self.zsol_hi - loc) / sig)
        t = (zs - loc) / sig
        lp_z = -0.5 * t ** 2 - 0.5 * np.log(2 * np.pi) - jnp.log(sig) - jnp.log(b - a)
        # p(y_j | z, m): truncated t2 around the expected ratios
        exp_r = jax.vmap(lambda mm: pt.expected_ratios(z, mm)[self.r_j])(m)      # (M, n_r)
        o = self.y(x)[None, :] - exp_r
        lp_y = self._log_t2_norm - 1.5 * jnp.log(2 * self.ts ** 2 + o ** 2)
        lp_y = jnp.where(jnp.abs(o) <= self.hw, lp_y, -jnp.inf).sum(axis=1)
        return lp_m + lp_z + lp_y + self.log_jac

    def log_like_m(self, x, m):
        """log L(m, x) on a vector of m: one emulator call."""
        return self.log_like_m_p(x, m, self.phot)

    def log_like_m_p(self, x, m, phot):
        """log L(m, x) on a vector of m for the galaxy of phot (PhotArgs)."""
        th = self.theta(x, jnp.asarray(REF_LOGMASS, dtype=x.dtype))
        fs, cs = self._scaled(self.ll.f_net(th), phot)
        return self._band_logl(fs, cs, 10.0 ** (m - REF_LOGMASS) * phot.mu, phot)

    def _scaled(self, f, phot):
        """The network flux f (B,) in units of the observed error, fs = f / sqrt(var_obs), and the
        emulator variance per unit amplitude A in units of var_obs, cs = sig0^2 / var_obs, with
        sig0 = (sigma_mag / ARSINH_A) sqrt(f^2 + 4 ARSINH_B^2): the model flux at amplitude A
        is f A, its variance sig0^2 A^2. Both are 0 on the bands the galaxy does not use (f is
        set to 0 there, so not even an inf output of an unused band enters)."""
        f = jnp.where(phot.mask, f, 0.0)
        cs = (self.ll._sigma_mag_all / ARSINH_A) ** 2 * (f ** 2 + 4.0 * ARSINH_B ** 2) * phot.isig ** 2
        return f * phot.isig, cs

    @staticmethod
    def _band_logl(fs, cs, A, phot):
        """log L at amplitudes A (n,) (A = 10^(m - REF) mu), from _scaled's fs and cs (B,):
        -1/2 sum over the used bands of r^2/var + ln(2 pi var), var = var_obs + sig0^2 A^2,
        r = fv - f A. (n,)

        In units of the observed error: phot.lognorm - 1/2 sum of t/d + ln d, with
        t = (snr - fs A)^2 = r^2 / var_obs and d = 1 + cs A^2 = var / var_obs; an unused band has
        t = 0 and d = 1, exact zeros without a mask. The bands go in groups of 4 (bands k,
        k + K, k + 2K, k + 3K; K = B/4 rounded up, padded with t = 0, d = 1), each with one
        division and one log: t1/d1 + ... + t4/d4 = [(t1 d2 + t2 d1) d34 + (t3 d4 + t4 d3) d12]
        / (d12 d34) and ln d1 + ... + ln d4 = ln(d12 d34), d12 = d1 d2, d34 = d3 d4 (d >= 1; no
        overflow below d ~ 1e77). The same sums to rounding (~1e-15 relative), with a quarter of
        the divisions and logs, which dominate the cost of this grid. No mask on purpose: then
        XLA fuses the divisions and logs into the band-sum reduction, while a jnp.where mask
        makes it compute them in a separate, slower pass over all B bands."""
        A = A[:, None]
        t = (phot.snr[None, :] - fs[None, :] * A) ** 2
        d = 1.0 + cs[None, :] * A ** 2
        pad = (-d.shape[1]) % 4
        if pad:
            t = jnp.concatenate([t, jnp.zeros((t.shape[0], pad), t.dtype)], axis=1)
            d = jnp.concatenate([d, jnp.ones((d.shape[0], pad), d.dtype)], axis=1)
        k = d.shape[1] // 4
        t1, t2, t3, t4 = (t[:, i * k:(i + 1) * k] for i in range(4))
        d1, d2, d3, d4 = (d[:, i * k:(i + 1) * k] for i in range(4))
        d12, d34 = d1 * d2, d3 * d4
        p = d12 * d34
        num = (t1 * d2 + t2 * d1) * d34 + (t3 * d4 + t4 * d3) * d12
        return phot.lognorm - 0.5 * jnp.sum(num / p + jnp.log(p), axis=1)

    def features(self, x):
        """The galaxy-independent part of the likelihood at x: the network's flux per 1e10 Msun
        in every band of the band list, at theta(clip(x), REF_LOGMASS); (B,)."""
        xc = jnp.clip(x, 0.0, 1.0)
        return self.ll.f_net(self.theta(xc, jnp.asarray(REF_LOGMASS, dtype=xc.dtype)))

    # ------------------------------------------------------------------ fast path
    def _log_q_given(self, x, z, m, exp_r):
        """log q(m; x) on a vector of m, with the expected ratios exp_r (M, n_r) given."""
        pt = self.pt
        ra, rb, wa, wb = pt.tab_rows_and_weights(z)
        pdf = wa * pt.tab_pdf[ra] + wb * pt.tab_pdf[rb]
        norm = wa * pt.tab_cum[ra, -1] + wb * pt.tab_cum[rb, -1]
        lp_m = jnp.log(jnp.interp(m, pt.m_grid, pdf)) - jnp.log(norm)
        zs = self.zsol(x)
        loc = jnp.interp(m, pt.mm_x, pt.mm_p50)
        sig = jnp.interp(m, pt.mm_x, pt.mm_p84) - jnp.interp(m, pt.mm_x, pt.mm_p16)
        a = ndtr((self.zsol_lo - loc) / sig)
        b = ndtr((self.zsol_hi - loc) / sig)
        t = (zs - loc) / sig
        lp_z = -0.5 * t ** 2 - 0.5 * np.log(2 * np.pi) - jnp.log(sig) - jnp.log(b - a)
        o = self.y(x)[None, :] - exp_r
        lp_y = self._log_t2_norm - 1.5 * jnp.log(2 * self.ts ** 2 + o ** 2)
        lp_y = jnp.where(jnp.abs(o) <= self.hw, lp_y, -jnp.inf).sum(axis=1)
        return lp_m + lp_z + lp_y + self.log_jac

    def _prior_part(self, xc):
        """z, expected ratios on the coarse grid, log g (the marginal prior)."""
        z = self._z(xc)
        exp_c = self.exp_ratios_tab(self.log10_age(z), self.mc)
        lq_c = self._log_q_given(xc, z, self.mc, exp_c)
        log_g = jax.scipy.special.logsumexp(lq_c + jnp.log(self.wc))
        return z, exp_c, log_g, lq_c

    def _peak(self, fs, cs, phot):
        """The likelihood's peak in mass, analytically: the model flux is linear in
        A = 10^(m - REF) mu, so A is the weighted least-squares amplitude (two passes, the
        emulator variance evaluated at the first estimate) and sigma_A comes from its Fisher
        information. Band sums in units of the observed error (_scaled; exact zeros on unused
        bands): with q = var_obs / var = 1 / (1 + cs A^2), f^2/var = fs^2 q and f fv/var = fs snr q.
        Returns the first pass's sums S_fy = sum fs snr and S_ff = sum fs^2 (used again for the
        tails), whether the amplitude is positive (ok), the peak mass and its sigma."""
        S_fy = jnp.sum(fs * phot.snr)
        S_ff = jnp.sum(fs ** 2)
        A0 = S_fy / S_ff
        q1 = 1.0 / (1.0 + cs * A0 ** 2)
        info = jnp.sum(fs ** 2 * q1)
        A1 = jnp.sum(fs * phot.snr * q1) / info
        ok = A1 > 0
        A1s = jnp.where(ok, A1, 1.0)
        m_pk = jnp.log10(A1s / phot.mu) + REF_LOGMASS
        s_m = 1.0 / (jnp.sqrt(info) * A1s * np.log(10.0))
        return S_fy, S_ff, ok, m_pk, s_m

    def _centred_window(self, m_pk, s_m, ok, lq_c):
        """The window +-N_SIG sigma around the peak of L q, clipped to [m_lo, m_hi] (the whole
        range if the amplitude is not positive; _fall_window replaces it then). The prior can be
        steep where L peaks (deep in the mass-function tail): centre on L q with one Newton step,
        shift = s_m^2 d log q / dm, and widen by the shift. Also returns the centre, the half
        width and d log q / dm on the coarse grid's cells."""
        dm = self.mc[1] - self.mc[0]
        slope_c = jnp.diff(lq_c) / dm
        slope_c = jnp.where(jnp.isfinite(slope_c), slope_c, 0.0)
        slope = jnp.interp(m_pk, 0.5 * (self.mc[1:] + self.mc[:-1]), slope_c)
        shift = jnp.clip(s_m ** 2 * slope, -0.5, 0.5)
        centre = m_pk + shift
        half = jnp.maximum(N_SIG * s_m + jnp.abs(shift), MIN_HALF)
        a = jnp.where(ok, jnp.clip(centre - half, self.m_lo, self.m_hi), self.m_lo)
        b = jnp.where(ok, jnp.clip(centre + half, self.m_lo, self.m_hi), self.m_hi)
        return centre, half, a, b, slope_c

    def _fall_window(self, S_fy, S_ff, ok, centre, half, a, b, phot):
        """The window when the weighted least-squares amplitude is not positive (ok False: the
        photometry prefers no galaxy, as for faint ones at some z): log L then has no peak in m
        and falls from its top at low mass. From the quadratic in A (_integrand), the window
        spans the masses where log L is FALL_START to EDGE_NATS nats below its top, the top at
        A_top = max(S_fy / S_ff, 0); centre is the window's start (below m_lo: _edge_window
        takes over), half its half width. The whole range on N_FINE points would leave most of
        a fall within ~0.1 dex of m_lo between two points. Otherwise unchanged."""
        S_ff = jnp.maximum(S_ff, 1e-300)
        S1 = jnp.minimum(S_fy, 0.0)                       # slope of log L in A at A_top
        A_top = jnp.maximum(S_fy, 0.0) / S_ff
        fall = lambda t: A_top + 2.0 * t / (jnp.sqrt(S1 ** 2 + 2.0 * S_ff * t) - S1)   # noqa: E731
        m_of = lambda A: jnp.log10(A / phot.mu) + REF_LOGMASS                           # noqa: E731
        m_a, m_b = m_of(fall(FALL_START)), m_of(fall(EDGE_NATS))
        centre = jnp.where(ok, centre, m_a)
        half = jnp.where(ok, half, 0.5 * (m_b - m_a))
        a = jnp.where(ok, a, jnp.clip(m_a, self.m_lo, self.m_hi))
        b = jnp.where(ok, b, jnp.clip(m_b, self.m_lo, self.m_hi))
        return centre, half, a, b

    def _edge_window(self, centre, half, a, b, ok, slope_c, fs, cs, phot):
        """The window when the peak lies beyond m_lo or m_hi, or the fall of a likelihood
        without a positive peak amplitude starts below m_lo: it starts at that bound and spans
        EDGE_NATS of log(L q), from its rate of fall k = |d log(L q)/dm| there (d log L/dm in
        closed form, d log q/dm from the coarse grid's end cell). Clipping the +-N_SIG window to
        the bound would leave only a sliver of it inside the range, and the integral up to 6
        nats low. Otherwise (a, b) unchanged; never empty."""
        lo_out, hi_out = centre < self.m_lo, ok & (centre > self.m_hi)
        s_e = 10.0 ** (jnp.where(lo_out, self.m_lo, self.m_hi) - REF_LOGMASS) * phot.mu
        q_e = 1.0 / (1.0 + cs * s_e ** 2)                   # var_obs / v_e
        rho = phot.snr - fs * s_e                           # r_e / sqrt(var_obs)
        dlogl = np.log(10.0) * s_e * jnp.sum(q_e * (fs * rho + cs * s_e * (rho ** 2 * q_e - 1.0)))
        k = jnp.where(lo_out, -1.0, 1.0) * (dlogl + jnp.where(lo_out, slope_c[0], slope_c[-1]))
        w_edge = jnp.where(k > 0, jnp.clip(EDGE_NATS / jnp.maximum(k, 1e-30), 1e-7, 2.0 * half), 2.0 * half)
        a = jnp.where(lo_out, self.m_lo, jnp.where(hi_out, jnp.maximum(self.m_hi - w_edge, self.m_lo), a))
        b = jnp.where(lo_out, jnp.minimum(self.m_lo + w_edge, self.m_hi), jnp.where(hi_out, self.m_hi, b))
        return a, jnp.maximum(b, a + 1e-9)

    def _integrand(self, xc, z, th, fs, cs, phot, a, b, lq_c, S_fy, S_ff):
        """log(L q) (times the A_V cap's w) on n_fine masses across the window [a, b] with their
        trapezoid weights, and on the coarse grid below and above it, ending at the window's
        own end values. Outside the window log L is a quadratic in A: the model flux there is
        far from the peak, mostly far below the noise, so the emulator's variance term is
        dropped and
            log L = logl0 + A S_fy - A^2 S_ff / 2,  S_fy = sum f d / v, S_ff = sum f^2 / v
        (_peak's first-pass sums). Exact as A -> 0, where faint galaxies' integrals live; above
        the window it decays faster than the exact L, where L q is negligible anyway."""
        mu = phot.mu
        mf = a + (b - a) * jnp.linspace(0.0, 1.0, self.n_fine)
        wf = self._trap_w(mf)
        # from the s table at the fine masses themselves (delta_t_dex has kinks at m = 9, 12)
        exp_f = self.exp_ratios_tab(self.log10_age(z), mf)
        l_f = self._band_logl(fs, cs, 10.0 ** (mf - REF_LOGMASS) * mu, phot)
        tot = l_f + self._log_q_given(xc, z, mf, exp_f)
        # the rest of the range, on the coarse grid (q is already there from the prior part)
        A_c = self._A_c_unit * mu
        tc = lq_c + phot.logl0 + A_c * S_fy - 0.5 * A_c ** 2 * S_ff
        if self.dust_cap is not None:
            tot = tot + self.dust_lnw(th, mf)
            tc = tc + self.dust_lnw(th, self.mc)
        rest = ((jnp.minimum(self.mc, a), jnp.where(self.mc < a, tc, tot[0])),
                (jnp.maximum(self.mc, b), jnp.where(self.mc > b, tc, tot[-1])))
        return mf, wf, tot, rest

    def _fine(self, xc, z, exp_c, lq_c, phot=None, f=None):
        """log(L q) on a fine grid of n_fine masses over a window around the peak of L q in
        mass (_peak, _centred_window; _fall_window if the peak amplitude is not positive;
        _edge_window if the peak or the fall lies beyond a bound), and on the
        coarse grid over the rest of [m_lo, m_hi] (_integrand): (mf, wf, tot, rest), rest the
        (m, log(L q)) below and above the window, integrated by _cells.

        phot: the galaxy (PhotArgs: its isig and snr are 0 on the bands it does not use, and f is
        set to 0 there, so those bands add exact zeros to every band sum, with no mask in the
        sums); None means this model's own galaxy (self.phot).
        f: the network output at theta(xc, REF_LOGMASS) (features), if already computed."""
        if phot is None:
            phot = self.phot
        th = self.theta(xc, jnp.asarray(REF_LOGMASS, dtype=xc.dtype))
        if f is None:
            f = self.ll.f_net(th)
        fs, cs = self._scaled(f, phot)
        S_fy, S_ff, ok, m_pk, s_m = self._peak(fs, cs, phot)
        centre, half, a, b, slope_c = self._centred_window(m_pk, s_m, ok, lq_c)
        centre, half, a, b = self._fall_window(S_fy, S_ff, ok, centre, half, a, b, phot)
        a, b = self._edge_window(centre, half, a, b, ok, slope_c, fs, cs, phot)
        return self._integrand(xc, z, th, fs, cs, phot, a, b, lq_c, S_fy, S_ff)

    @staticmethod
    def _cells(m, t, exponential=False):
        """Cells of log-integrand t on nondecreasing nodes m: (left edge, width, log of the
        cell's integral); zero-width cells get -inf. Trapezoid, or with exponential=True the
        integral of exp(t linear in m) across the cell, exact for a steep fall-off (the first cell
        past an edge-guarded window, which spans only EDGE_NATS) and ~the trapezoid where t is
        flat. A cell with one end at -inf falls back to the trapezoid (q's support ends in it)."""
        h = m[1:] - m[:-1]
        pos = h > 0
        lh = jnp.log(jnp.where(pos, h, 1.0))
        t0, t1 = t[:-1], t[1:]
        trap = jnp.logaddexp(t0, t1) - np.log(2.0)
        if exponential:
            hi = jnp.maximum(t0, t1)
            fin = jnp.isfinite(t0) & jnp.isfinite(t1)
            d = jnp.where(fin, jnp.abs(t0 - t1), 0.0)
            frac = jnp.where(d > 1e-8, -jnp.expm1(-d) / jnp.where(d > 1e-8, d, 1.0), 1.0 - 0.5 * d)
            trap = jnp.where(fin, hi + jnp.log(frac), trap)
        return m[:-1], h, jnp.where(pos, lh + trap, -jnp.inf)

    def dust_lnw(self, th, m):
        """ln w of the A_V cap on a vector of masses m, at theta th (any logmass; dust2 is
        mass-independent given x)."""
        return self._dpr.lnw_jax(th[self.c_dust2], m, self.dust_cap)

    def logprior_and_loglike(self, x):
        return self.logprior_and_loglike_p(x, self.phot)

    def logprior_and_loglike_p(self, x, phot):
        """(log g, log L') at x for the galaxy of phot (PhotArgs)."""
        return self.logprior_and_loglike_f(x, None, phot)

    def logprior_and_loglike_f(self, x, f, phot):
        """logprior_and_loglike_p with the network output f = features(x) given (None: run
        the network here)."""
        inside = jnp.all((x >= 0.0) & (x <= 1.0))
        xc = jnp.clip(x, 0.0, 1.0)
        z, exp_c, log_g, lq_c = self._prior_part(xc)
        mf, wf, tot, rest = self._fine(xc, z, exp_c, lq_c, phot, f)
        log_i = jax.scipy.special.logsumexp(
            jnp.concatenate([tot + jnp.log(wf)] + [self._cells(m, t, True)[2] for m, t in rest]))
        lp = jnp.where(inside & jnp.isfinite(log_g), log_g, -jnp.inf)
        ll = jnp.where(inside & jnp.isfinite(log_g) & jnp.isfinite(log_i), log_i - log_g,
                       -jnp.inf)
        return lp, ll

    def logprior(self, x):
        inside = jnp.all((x >= 0.0) & (x <= 1.0))
        log_g = self._prior_part(jnp.clip(x, 0.0, 1.0))[2]
        return jnp.where(inside & jnp.isfinite(log_g), log_g, -jnp.inf)

    def loglike(self, x):
        return self.logprior_and_loglike(x)[1]

    def loglike_p(self, x, phot):
        return self.logprior_and_loglike_p(x, phot)[1]

    def sample_logmass(self, key, x):
        """One draw of logmass from L(m, x) q(m; x): a cell (window or the rest of the range) by
        its integral, then uniform within the cell."""
        return self.sample_logmass_p(key, x, self.phot)

    def sample_logmass_p(self, key, x, phot):
        """sample_logmass for the galaxy of phot (PhotArgs)."""
        xc = jnp.clip(x, 0.0, 1.0)
        z, exp_c, _, lq_c = self._prior_part(xc)
        mf, _, tot, rest = self._fine(xc, z, exp_c, lq_c, phot)
        left, width, lw = (jnp.concatenate(v) for v in
                           zip(*[self._cells(mf, tot)] + [self._cells(m, t, True) for m, t in rest]))
        k1, k2 = jax.random.split(key)
        i = jax.random.categorical(k1, lw)
        return left[i] + width[i] * jax.random.uniform(k2, dtype=x.dtype)
