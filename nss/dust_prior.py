"""The A_V cap: a soft ceiling on dust2 at low stellar mass, against the low-z "dusty dwarf" trap
(design 2026-11-11, Wren; prior file entry av_cap in [dust], fit_config.py).

Production fits put some z > 5.5 galaxies at z ~ 0.2 as log M ~ 6-7.7 dwarfs with dust2 1.2-3.4,
far above any real galaxy at that mass (secure-z production fits: max dust2 0.22 at 10^7.5-8, 0.63
at 10^8-8.5). The goal is ONLY to remove such solutions, so the prior stays exactly the flat dust2
prior below a cap, and is multiplied by a penalty above it:

    ln w(dust2; M) = 0                                   dust2 <= d_max(M)
                   = -(dust2 - d_max)^2 / (2 s^2)        dust2 >  d_max
    d_max(M) = interp(M, mass_nodes, dust2_max)          (flat outside the end nodes, linear
                                                          between: np.interp / jnp.interp)

M = log10 formed mass (efsps logmass). The prior file gives the cap in A_V (mag): av_max and the
width; dust2 (the diffuse tau_V) = A_V / AV_PER_DUST2. fit_config.PriorConfig.dust_cap() hands
the cap over in dust2 units as {"mass_nodes", "dust2_max", "dust2_width"}.

History of the production setting (priors/production.toml):
  ADOPTED 2026-11-11 (Wren): A_V 1 mag at log M <= 8, rising linearly to dust2 4 (= the top of the
  dust2 range: no penalty) at log M 9, width 0.2 in dust2. Chosen on 48 test galaxies (Blanca, 576
  fits, plus reweighting): mean weight at z_spec for 13 trap galaxies 0.65 -> 0.79, no non-trap
  galaxy's posterior moves beyond seed noise. This two-node cap is priors/prod_20261113.toml.
  SFR-based caps were tried and rejected (they let low-mass dusty solutions with log SFR -1..0
  through; Wren 2026-11-11) and are gone from the code.
  LOW-MASS NODE, ADOPTED 2026-11-16 (Wren), for the 10^6 mass floor: with the floor lowered from
  10^7, the trap came back at log M 6.1-6.7 with dust2 at the A_V 1 cap. Node at log M 7:
      A_V 0.5 at log M <= 7, linear to A_V 1 at 8, linear to dust2 4 (A_V 4.344) at 9.
  Reweighting the weekend refits (STATUS.md §4, "Low-z dusty-dwarf trap"): z_spec > 5.5 galaxies
  with most weight at z < 1 17 -> 11, the 13 traps 0.71 -> 0.75 at z_spec, no low-z galaxy or dust48
  non-trap moves; real low-z galaxies with right-z log M < 7.5 need dust2 <= 0.69 there (<= 0.39
  below log M 7).
Since 2026-11-23 the width is given in mag (0.2172 = 1.086 x 0.2), so the dust2 width is
0.2172 / 1.086 = 0.19999999999999998, one ulp from the earlier 0.2; and the two-node cap is
evaluated with interp, not the earlier explicit ramp (equal to ~1 ulp).

The joint prior is pi'(theta) = pi(theta) w(theta) / C with ONE global constant C = E_pi[w], not
renormalised per M: solutions below the cap keep exactly their relative prior weight. In NSS, w
goes into the likelihood (mass_marginal.MassMarginal: inside the mass integral, since it depends
on mass), so prior draws and logprior are unchanged, and the reported logZ is ln C + the evidence
under pi'. ln C is the same for every galaxy (estimated in test_dust_prior.py).
"""
import numpy as np

#: A_V [mag] = AV_PER_DUST2 x dust2 (a code constant, recorded with every fit)
AV_PER_DUST2 = 1.086
#: the keys of a cap in dust2 units (fit_config.PriorConfig.dust_cap)
CAP_KEYS = ("mass_nodes", "dust2_max", "dust2_width")


def check_cap(cap):
    """Refuse a malformed cap (dust2 units); returns it with float tuples."""
    if set(cap) != set(CAP_KEYS):
        raise ValueError(f"dust cap must give exactly {list(CAP_KEYS)}, got {sorted(cap)}")
    nodes = tuple(float(v) for v in cap["mass_nodes"])
    dmax = tuple(float(v) for v in cap["dust2_max"])
    if len(nodes) < 2 or len(nodes) != len(dmax) or any(b <= a for a, b in zip(nodes[:-1], nodes[1:])):
        raise ValueError(f"dust cap: need >= 2 strictly increasing mass_nodes, one dust2_max each; "
                         f"got {nodes}, {dmax}")
    if not float(cap["dust2_width"]) > 0:
        raise ValueError("dust cap: dust2_width must be > 0")
    return {"mass_nodes": nodes, "dust2_max": dmax, "dust2_width": float(cap["dust2_width"])}


# ------------------------------------------------------------------ numpy reference
def ceiling_np(M, cap):
    return np.interp(np.asarray(M, float), cap["mass_nodes"], cap["dust2_max"])


def lnw_np(dust2, M, cap):
    x = np.asarray(dust2, float) - ceiling_np(M, cap)
    return np.where(x > 0, -0.5 * (x / cap["dust2_width"]) ** 2, 0.0)


# ------------------------------------------------------------------ JAX
def ceiling_jax(M, cap):
    import jax.numpy as jnp
    return jnp.interp(M, jnp.array(cap["mass_nodes"]), jnp.array(cap["dust2_max"]))


def lnw_jax(dust2, M, cap):
    import jax.numpy as jnp
    x = dust2 - ceiling_jax(M, cap)
    return jnp.where(x > 0, -0.5 * (x / cap["dust2_width"]) ** 2, 0.0)
