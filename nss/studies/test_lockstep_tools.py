"""Tests of the measurement tools of the lockstep studies (studies/lockstep_tools.py), on the 26-d
Gaussian and banana toys, 40 NSS iterations from the same start (~1-2 min):

1. the measured copy of blackjax's update (lockstep_strategy) gives blackjax's live points and
   log Z, bit for bit;
2. its per-chain shrink counts equal the async update's (async_update.async_strategy);
3. the async update's evaluations (loop passes x batch width, from its recorder) equal the
   cost model (async_cost), without and with packing (levels 100 50 25).

  python studies/test_lockstep_tools.py
Ends RESULT: PASS or FAIL.
"""
import os
import sys

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
import blackjax

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from async_update import async_strategy                                   # noqa: E402
from diagnose_nss import toy_loglike                                      # noqa: E402
from lockstep_tools import async_cost, lockstep_strategy                  # noqa: E402

D = 26
LEVELS = (100, 50, 25)


def logprior(u):
    return jnp.where(jnp.all((u >= 0.0) & (u <= 1.0)), 0.0, -jnp.inf)


def check_toy(kind, iters=40, seed=3):
    ll = toy_loglike(kind, D)
    recs = {"copy": [], "async": [], "async_pack": []}
    rec = lambda n: (lambda info: recs[n].append(jax.tree.map(np.asarray, info)))
    strats = {"blackjax": None,
              "copy": lockstep_strategy(logprior, ll, recorder=rec("copy")),
              "async": async_strategy(logprior, ll, recorder=rec("async")),
              "async_pack": async_strategy(logprior, ll, levels=LEVELS,
                                           recorder=rec("async_pack"))}
    pos = {}
    for name, st in strats.items():
        kw = {} if st is None else dict(update_strategy=st)
        algo = blackjax.nss(logprior_fn=logprior, loglikelihood_fn=ll, num_inner_steps=32,
                            num_delete=100, **kw)
        key = jax.random.PRNGKey(seed)
        key, k0 = jax.random.split(key)
        state = jax.jit(algo.init)(jax.random.uniform(k0, (1000, D), dtype=jnp.float64))
        step = jax.jit(algo.step)
        for _ in range(iters):
            key, sub = jax.random.split(key)
            state, _ = step(sub, state)
        pos[name] = (np.asarray(state.particles.position),
                     np.asarray(state.particles.loglikelihood), float(state.integrator.logZ))
    same = (all(np.array_equal(a, b) for a, b in zip(pos["copy"][:2], pos["blackjax"][:2]))
            and pos["copy"][2] == pos["blackjax"][2])
    print(f"  {kind:6s} copy: live points and log Z identical to blackjax: {same}")
    ok = same
    for n, lv in (("async", (100,)), ("async_pack", LEVELS)):
        model = [async_cost(r["n_left"], r["n_right"], r["n_shrink"], lv) for r in recs[n]]
        real = [int((r["passes"] * r["widths"]).sum()) for r in recs[n]]
        good = model == real
        print(f"  {kind:6s} {n:10s} evaluations computed = cost model in all {iters} "
              f"iterations: {good}")
        ok &= good
    shr = all(np.array_equal(a["n_shrink"], b["n_shrink"])
              for a, b in zip(recs["copy"], recs["async"]))
    print(f"  {kind:6s} shrink counts per chain and step identical (copy vs async): {shr}")
    return ok & shr


def main():
    ok = True
    for kind in ("gauss", "banana"):
        ok &= check_toy(kind)
    print(f"\nRESULT: {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
