"""Pure-JAX log-likelihood of the unit cube for one galaxy:

    loglike(u) = FitModel.loglike(FitModel.prior_transform(u))     (u inside the cube)
               = -inf                                              (u outside)

Built FROM the numpy FitModel and its PhotEmulator (weights already sorted to the
photometry's bands, emulator sigma, valid-band mask, observed variance), so every input is
shared with the numpy reference; only the arithmetic is re-written. The network forward
pass is the same as E-FSPS origin/PhotModel (efsps/models/photmodel.py); the likelihood
follows efsps_photfit/model.py (model_fluxes, loglike) line for line.

    ll = JaxLogLike(model)
    ll(u)          # (n_dim,) -> scalar; jit/vmap-able
    ll.batch(u)    # (N, n_dim) -> (N,), jitted vmap

Photometry as an argument (one compiled likelihood for every galaxy with the same band list and
prior; nss_jax.py --worker):
    phot = phot_args(model)          # PhotArgs: this galaxy's photometry, a pytree of arrays
    ll.loglike_p(u, phot)            # = ll(u) for the galaxy phot was made from
    ll.loglike_theta_p(theta, phot)
The arrays have one entry per band of the catalogue's band list (len(model.bands), B); a band
the galaxy does not use has mask False, fv 0 and var_obs 1, and its terms are replaced by exact
zeros before every band sum. Everything that does not depend on the galaxy (the network for the
band list, the emulator sigma per band, the prior tables) stays compiled in. ll(u), ll.batch and
ll.loglike_theta are unchanged (the model's own photometry, summed over its used bands only).
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from efsps_photfit.emulator import ARSINH_A, ARSINH_B, ARSINH_MU0, REF_LOGMASS
from jax_prior import JaxPriorTransform


# a Python float, not a numpy float64 scalar: the same value, but it keeps x's dtype (a numpy
# scalar would silently promote float32 activations back to float64)
_SQRT_2_OVER_PI = float(np.sqrt(2.0 / np.pi))


def _gelu_tanh(x):
    """emulator.gelu_tanh, same order of operations (= jax.nn.gelu approximate=True)."""
    return 0.5 * x * (1.0 + jnp.tanh(_SQRT_2_OVER_PI * (x + 0.044715 * x ** 3)))


EMU_DTYPES = ("float64", "float32")


class PhotArgs(NamedTuple):
    """One galaxy's photometry for the likelihoods, padded to the catalogue's band list (B bands,
    len(model.bands)); float64 arrays, mask bool. Built by phot_args(model).

    isig, snr and lognorm are fv and var_obs worked out once per galaxy (numpy), so the compiled
    marginal likelihood (mass_marginal) works in units of the observed error: it multiplies
    where it would divide by var_obs, takes no log of var_obs, and needs no mask in its band
    sums: an unused band has isig = snr = 0, so each of its terms is an exact zero."""
    fv: jax.Array          # (B,) observed flux, maggies (0 where mask is False)
    var_obs: jax.Array     # (B,) e_obs^2 + (flux_floor_frac f_obs)^2 (1 where mask is False)
    mask: jax.Array        # (B,) bool: the band is used (FitModel.valid)
    mu: jax.Array          # () magnification
    logl0: jax.Array       # () -1/2 sum over used bands of fv^2/var_obs + ln(2 pi var_obs)
    #                        (mass_marginal: log L of a zero model flux)
    isig: jax.Array        # (B,) 1/sqrt(var_obs) on the used bands, 0 elsewhere
    snr: jax.Array         # (B,) fv/sqrt(var_obs) on the used bands, 0 elsewhere
    lognorm: jax.Array     # () -1/2 sum over used bands of ln(2 pi var_obs)


def phot_args(model):
    """PhotArgs of a built FitModel: its own valid bands, fluxes, variances and mu, exactly the
    values FitModel.loglike uses (model._fv, model._var_obs on model.valid)."""
    v = np.asarray(model.valid, bool)
    fv_valid = np.asarray(model._fv, np.float64)
    vo_valid = np.asarray(model._var_obs, np.float64)
    fv, vo, isig, snr = np.zeros(v.size), np.ones(v.size), np.zeros(v.size), np.zeros(v.size)
    fv[v] = fv_valid
    vo[v] = vo_valid
    isig[v] = 1.0 / np.sqrt(vo_valid)
    snr[v] = fv_valid * isig[v]
    # the same numpy expression as MassMarginal's constant always was (bitwise)
    logl0 = float(-0.5 * np.sum(fv_valid ** 2 / vo_valid + np.log(2.0 * np.pi * vo_valid)))
    lognorm = float(-0.5 * np.sum(np.log(2.0 * np.pi * vo_valid)))
    f64 = jnp.float64
    return PhotArgs(fv=jnp.asarray(fv, f64), var_obs=jnp.asarray(vo, f64), mask=jnp.asarray(v),
                    mu=jnp.asarray(float(model.mu), f64), logl0=jnp.asarray(logl0, f64),
                    isig=jnp.asarray(isig, f64), snr=jnp.asarray(snr, f64),
                    lognorm=jnp.asarray(lognorm, f64))


class JaxLogLike:
    def __init__(self, model, emu_dtype=None):
        """emu_dtype: precision of the network's hidden layers. "float64" (default) is the
        numpy reference's arithmetic, bit for bit. "float32" is the precision the network was
        trained in (its weights are float32 on file): inputs are normalised in float64, cast,
        run through the layers in float32, and the output is cast back before the float64
        likelihood. OPT-IN, for timing: it differs from float64 by ~1e-6 mag (3e-4 at worst),
        ~1e-4 nats in log L at posterior draws (PRODUCTION_PLAN.md task S4), so fits are not
        bitwise equal to float64 ones. None reads the environment variable NSS_EMU_DTYPE."""
        import os
        self.pt = JaxPriorTransform(model)
        emu = model.emu
        if emu.dtype != np.float64:
            raise ValueError("the numpy reference runs the network in float64; so does this.")
        emu_dtype = emu_dtype or os.environ.get("NSS_EMU_DTYPE") or "float64"
        if emu_dtype not in EMU_DTYPES:
            raise ValueError(f"emu_dtype / NSS_EMU_DTYPE must be one of {EMU_DTYPES}, got {emu_dtype!r}")
        self.emu_dtype = emu_dtype
        self._f32 = emu_dtype == "float32"
        if self._f32:
            print("[jax_model] network hidden layers in float32 (NSS_EMU_DTYPE / emu_dtype): "
                  "not bitwise equal to float64 fits", flush=True)
        wd = jnp.float32 if self._f32 else jnp.float64
        self._W = [jnp.asarray(w, wd) for w in emu._W]
        self._B = [jnp.asarray(b, wd) for b in emu._B]
        self._in_mu = jnp.asarray(emu._in_mu)
        self._in_sig = jnp.asarray(emu._in_sig)
        self._out_mu = jnp.asarray(emu._out_mu)
        self._out_sig = jnp.asarray(emu._out_sig)

        # emulator input row: fixed values, then the free columns scattered in
        fixed = np.zeros(emu.n_param)
        emu_cols, theta_cols = [], []
        for j, p in enumerate(emu.parameters):
            if p in model.col:
                emu_cols.append(j)
                theta_cols.append(model.col[p])
            else:
                fixed[j] = model.fixed[p]
        self._fixed = jnp.asarray(fixed)
        self._emu_cols = np.asarray(emu_cols, int)
        self._theta_cols = np.asarray(theta_cols, int)
        self._c_mass = model.col["logmass"]
        self.mu = float(model.mu)

        v = model.valid
        self.n_bands = int(np.asarray(v).size)                  # B: the catalogue's band list
        # galaxy-independent: the emulator sigma of every band of the band list
        self._sigma_mag_all = jnp.asarray(model.sigma_mag)
        # the model's own photometry (the constant-photometry API: ll(u), batch, loglike_theta)
        self._valid = np.flatnonzero(v)
        self._sigma_mag = jnp.asarray(model.sigma_mag[v])
        self._fv = jnp.asarray(model._fv)
        self._var_obs = jnp.asarray(model._var_obs)
        self.phot = phot_args(model)

        self.batch = jax.jit(jax.vmap(self.__call__))

    def f_net(self, theta):
        """emulator.predict_maggies for one row -> maggies per 1e10 Msun, all bands."""
        x = self._fixed.at[self._emu_cols].set(theta[self._theta_cols])
        x = (x - self._in_mu) / self._in_sig
        if self._f32:
            x = x.astype(jnp.float32)
        for W, B in zip(self._W[:-1], self._B[:-1]):
            x = _gelu_tanh(x @ W + B)
        x = x @ self._W[-1] + self._B[-1]
        if self._f32:
            x = x.astype(jnp.float64)
        mag = self._out_sig * x + self._out_mu
        return 2.0 * ARSINH_B * jnp.sinh(-(mag - ARSINH_MU0) / ARSINH_A)

    def loglike_theta_p(self, theta, phot):
        """log L at theta for the galaxy of phot (PhotArgs): efsps FitModel.loglike, with the
        unused bands' terms replaced by exact zeros before the sum."""
        f_net = self.f_net(theta)
        scale = 10.0 ** (theta[self._c_mass] - REF_LOGMASS) * phot.mu
        sig = (self._sigma_mag_all / ARSINH_A) * jnp.sqrt(f_net ** 2 + 4.0 * ARSINH_B ** 2) * scale
        fm = f_net * scale
        var = phot.var_obs + sig ** 2
        r2 = (phot.fv - fm) ** 2 / var
        return -0.5 * jnp.sum(jnp.where(phot.mask, r2 + jnp.log(2.0 * np.pi * var), 0.0))

    def loglike_p(self, u, phot):
        """log L of the unit-cube row u for the galaxy of phot (-inf outside the cube)."""
        inside = jnp.all((u >= 0.0) & (u <= 1.0))
        ll = self.loglike_theta_p(self.pt(jnp.clip(u, 0.0, 1.0)), phot)
        return jnp.where(inside & jnp.isfinite(ll), ll, -jnp.inf)

    # the constant-photometry API keeps its own arithmetic (a sum over the used bands only),
    # bitwise as before PhotArgs (test_fit_config.py compares it bitwise with a stored
    # reference); the phot-arg version above sums over the band list with exact zeros, the same
    # numbers to ~1e-15 relative (test_compile_once.py)
    def loglike_theta(self, theta):
        f_net = self.f_net(theta)[self._valid]
        scale = 10.0 ** (theta[self._c_mass] - REF_LOGMASS) * self.mu
        sig = (self._sigma_mag / ARSINH_A) * jnp.sqrt(f_net ** 2 + 4.0 * ARSINH_B ** 2) * scale
        fm = f_net * scale
        var = self._var_obs + sig ** 2
        r2 = (self._fv - fm) ** 2 / var
        return -0.5 * jnp.sum(r2 + jnp.log(2.0 * np.pi * var))

    def __call__(self, u):
        inside = jnp.all((u >= 0.0) & (u <= 1.0))
        ll = self.loglike_theta(self.pt(jnp.clip(u, 0.0, 1.0)))
        return jnp.where(inside & jnp.isfinite(ll), ll, -jnp.inf)
