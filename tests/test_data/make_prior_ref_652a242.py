"""Generator of test_data/prior_ref_production_652a242.npz, the stored reference that
test_read_prior_file.py holds prior_files/priors_prod_20261116.toml to (the production prior until
2026-12-15).

It ran ONCE against the code before prior files existed (commit 652a242, exported with
`git archive 652a242 nss | tar -x -C DIR`), whose default prior (build_model.build(phot) with
no options, the tabulated mass prior, MassMarginal(model, dust_prior="mass") with
dust_prior.CEILING) was the production setting. It does not run on later code (that API is
gone); it is kept so the reference can be traced. Only public data: UNCOVER 58858
(uncover_test.csv).

    EFSPS_PARENT=... python tests/test_data/make_prior_ref_652a242.py OLD_NSS_DIR OUT.npz

Contents: for free z and fixed z 0.1, 2, 6, 10.5 (the per-run redshift choice on top of the
prior): u, the numpy transform (tabulated mass prior) and the JAX transform at u, the JAX
log L at u, and MassMarginal's log g and log L' (the dust2 ceiling inside) at the same draws.
"""
import os
import sys

import numpy as np

old, out_path = sys.argv[1], sys.argv[2]
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
os.chdir(old)
sys.path.insert(0, os.environ["EFSPS_PARENT"])
sys.path.insert(0, old)
from read_photometry import read_photometry
from build_model import build
from tabulated_mass_prior import use_tabulated_mass_prior
from jax_prior_transform import JaxPriorTransform
from likelihood import JaxLogLike
from mass_integrated_likelihood import MassMarginal

phot = read_photometry("uncover_test.csv", ["58858"])[0]
out = {}
for lab, fz, n in (("free", None, 200), ("z0.1", 0.1, 50), ("z2", 2.0, 50), ("z6", 6.0, 50),
                   ("z10.5", 10.5, 50)):
    m = use_tabulated_mass_prior(build(phot, fz, None))
    u = np.random.default_rng(2026).random((n, m.n_dim))
    out[lab + "_u"] = u
    out[lab + "_th_np"] = m.prior_transform(u)
    out[lab + "_th_jx"] = np.asarray(JaxPriorTransform(m).batch(jnp.asarray(u)))
    out[lab + "_ll_jx"] = np.asarray(JaxLogLike(m).batch(jnp.asarray(u)))
    mm = MassMarginal(m, dust_prior="mass")
    x, _ = mm.x_from_u(u)
    lp, ll = mm.batch_both(jnp.asarray(x))
    out[lab + "_mm_logg"], out[lab + "_mm_ll"] = np.asarray(lp), np.asarray(ll)
    out[lab + "_names"] = np.array(m.free)
np.savez_compressed(out_path, **out)
print("wrote", out_path, os.path.getsize(out_path), "bytes")
