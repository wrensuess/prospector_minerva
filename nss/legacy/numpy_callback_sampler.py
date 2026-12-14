"""RETIRED: the first NSS sampler of this project (it lived in nss_efsps.py, now build_model.py).

blackjax nested slice sampling over the unit cube with the efsps NumPy likelihood called through
jax.pure_callback, every batched call counted. It cannot apply the prior file's A_V cap, does not
store the prior with the fit, and is not maintained: fits are run with run_fits.py.
"""
import os
import sys
import time

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
import blackjax
from blackjax.ns.utils import finalise, log_weights

sys.path.insert(0, os.environ.get("EFSPS_PARENT", "/Users/wren/Projects/MINERVA/efsps-photfit"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from efsps_photfit.emulator import EmulatorRefusal                 # noqa: E402


class CallbackLikelihood:
    """Unit-cube rows -> efsps log-likelihood, in numpy batches. Counts the work."""

    def __init__(self, model):
        self.model = model
        self.n_calls = 0
        self.n_rows = 0          # rows handed to numpy (inside the cube)
        self.n_rows_outside = 0  # rows outside the cube: -inf without evaluation
        self.seconds = 0.0

    def _one(self, theta_row):
        try:
            return float(self.model.loglike(theta_row[None, :])[0])
        except EmulatorRefusal:
            return -np.inf

    def __call__(self, u):
        t0 = time.perf_counter()
        u = np.asarray(u, dtype=float)
        shape = u.shape[:-1]
        u = u.reshape(-1, u.shape[-1])
        out = np.full(u.shape[0], -np.inf)
        inside = np.all((u >= 0.0) & (u <= 1.0), axis=1)
        if inside.any():
            theta = self.model.prior_transform(u[inside])
            try:
                ll = self.model.loglike(theta)
            except EmulatorRefusal:
                ll = np.array([self._one(t) for t in theta])
            out[inside] = np.where(np.isfinite(ll), ll, -np.inf)
        self.n_calls += 1
        self.n_rows += int(inside.sum())
        self.n_rows_outside += int((~inside).sum())
        self.seconds += time.perf_counter() - t0
        return out.reshape(shape)


def run_nss(model, n_live, num_delete, num_inner_steps, seed, termination=-3.0,
            max_seconds=np.inf, log_every=50):
    if model.nss_prior_config.dust_cap() is not None:
        raise ValueError(f"{model.nss_prior_config.label()} sets av_cap (the A_V cap), which this "
                         "numpy-callback runner cannot apply: use nss_jax.py")
    cb = CallbackLikelihood(model)
    d = model.n_dim

    def loglike(u):
        return jax.pure_callback(cb, jax.ShapeDtypeStruct(u.shape[:-1], jnp.float64), u,
                                 vmap_method="broadcast_all")

    def logprior(u):
        return jnp.where(jnp.all((u >= 0.0) & (u <= 1.0)), 0.0, -jnp.inf)

    algo = blackjax.nss(logprior_fn=logprior, loglikelihood_fn=loglike,
                        num_inner_steps=num_inner_steps, num_delete=num_delete)
    key = jax.random.PRNGKey(seed)
    key, k0 = jax.random.split(key)
    state = algo.init(jax.random.uniform(k0, (n_live, d), dtype=jnp.float64))
    step = jax.jit(algo.step)

    dead, it, t0 = [], 0, time.time()
    timed_out = False
    while not (state.integrator.logZ_live - state.integrator.logZ < termination):
        key, sub = jax.random.split(key)
        state, info = step(sub, state)
        dead.append(info)
        it += 1
        if it % log_every == 0:
            print(f"  it {it:6d}  logZ {float(state.integrator.logZ):9.2f}  "
                  f"max logL {float(state.particles.loglikelihood.max()):9.2f}  "
                  f"rows {cb.n_rows:>10d}  {time.time() - t0:7.0f} s", flush=True)
        if time.time() - t0 > max_seconds:
            timed_out = True
            break
    wall = time.time() - t0

    final = finalise(state, dead)
    key, kw = jax.random.split(key)
    logw = np.asarray(log_weights(kw, final, shape=100))         # (N, 100)
    logz_draws = np.asarray(jax.scipy.special.logsumexp(logw, axis=0))
    lw = logw.mean(axis=1)
    lw -= lw.max()
    w = np.exp(lw)
    w /= w.sum()
    u = np.asarray(final.particles.position)
    logl = np.asarray(final.particles.loglikelihood)
    return dict(u=u, logl=logl, w=w, logz_draws=logz_draws, iterations=it, wall_s=wall,
                timed_out=timed_out, cb=cb)
