"""Tests of av_cap_normalisation.py on synthetic data with known answers (no fits, no survey
data; the shipped prior files and the package's public test galaxy only). About 15-30 s.

    EFSPS_PARENT=... PYTHONPATH=. python studies/test_av_cap_normalisation.py   -> ends RESULT: PASS or RESULT: FAIL

 1. N(M): the closed form against the numerical integral over dust2 (production's cap and a made-up
    one), the known values at log M 7, 8, 9, and 1 everywhere without a cap;
 2. prior draws through the JAX transform (show_prior._draw, as the fitter draws them): weighted by
    w / N(M) their log M histogram is the file's p(log M); weighted by w alone it is the file's x
    N(M) / C, over all z and in the narrow slice z in [2.95, 3.05] (show_prior's red histogram);
    the mean of w is the z-average of C(z). Tolerances from the draws' Poisson noise;
 3. a two-solution posterior at two masses: under (b) its odds change by exactly N(M2) / N(M1);
    a fit under the target prior has ln r_a = None (no change) and f_a = 1;
 4. the via route's ratio is the mass prior ratio: at fixed z, flat in log M above 10^9 and
    ln p_old(9 | z) - ln p_old(M | z) below (independent of how the target prior is built); r_b
    = r_a / N(M);
 5. f = ESS after / ESS before for a known weight vector (half the points with weight 2: 0.9);
 6. specz and catalog end to end on a plain folder of fake fits (target prior, via prior, a fit
    without a stored prior read with --assume-prior, a fit of another prior left out) and on the
    same fits packed into a shard: the same rows, the routes and the assumed prior recorded, the
    outputs written, and the plotting script runs on them.
"""
import csv
import json
import math
import os
import shutil
import sys
import tempfile
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
if os.environ.get("EFSPS_PARENT"):
    sys.path.insert(0, os.environ["EFSPS_PARENT"])
from minerva_nss.priors import read_prior_file as FC     # noqa: E402
from minerva_nss.products import posterior_store as PS   # noqa: E402
from minerva_nss.products import reweight as RW          # noqa: E402
from minerva_nss.utils import PRIOR_FILES_DIR            # noqa: E402
import av_cap_normalisation as ST                        # noqa: E402

FAILS = []
T0 = time.time()
PROD = FC.load(os.path.join(PRIOR_FILES_DIR, "priors_production.toml"))
OLD = FC.load(os.path.join(PRIOR_FILES_DIR, "priors_prod_20261116.toml"))
OTHER = FC.load(os.path.join(PRIOR_FILES_DIR, "priors_tophat.toml"))


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        FAILS.append(name)


# 1. N(M) -----------------------------------------------------------------------------------
M = np.linspace(5.5, 12.5, 57)
d = np.max(np.abs(ST.cap_survival(M, PROD) - ST.cap_survival_numeric(M, PROD)))
check("1a closed-form N(M) = numerical integral over dust2 (production cap), to 1e-8", d < 1e-8, f"({d:.1e})")
n789 = ST.cap_survival([6.0, 7.0, 8.0, 9.0, 12.0], PROD)
check("1b N = 0.1778 at log M <= 7, 0.2929 at 8, 1 from 9",
      np.allclose(n789, [0.177767, 0.177767, 0.292868, 1.0, 1.0], atol=2e-6), f"({np.round(n789, 6)})")


class FakeCap:
    """A prior with another cap (nodes, ceilings, width) and the production dust2 prior."""
    params, final_bounds = PROD.params, PROD.final_bounds

    @staticmethod
    def dust_cap():
        return {"mass_nodes": (6.5, 7.5, 10.0), "dust2_max": (0.1, 1.5, 3.2), "dust2_width": 0.5}


d2 = np.max(np.abs(ST.cap_survival(M, FakeCap) - ST.cap_survival_numeric(M, FakeCap)))
check("1c closed form = numerical for another cap (a ceiling below the top at every mass)", d2 < 1e-8, f"({d2:.1e})")


class NoCap(FakeCap):
    @staticmethod
    def dust_cap():
        return None


check("1d no cap: N = 1", np.all(ST.cap_survival(M, NoCap) == 1.0))

# 2. prior draws through the JAX transform ----------------------------------------------------
from minerva_nss.priors import show_prior as SP          # noqa: E402
import jax                                               # noqa: E402
jax.config.update("jax_enable_x64", True)                # the prior transform works in float64
import jax.numpy as jnp                                  # noqa: E402
N_DRAW = 300_000
model, pt, th, rng, w = SP._draw(PROD, N_DRAW, 1, None, None)
cm, cz = model.col["logmass"], model.col["zred"]
m, z = th[:, cm], th[:, cz]
mp = RW.mass_prior(PROD)
mlo, mhi = PROD.final_bounds("logmass")
mg = np.linspace(mlo, mhi, 1301)
Ng = ST.cap_survival(mg, PROD)
zlo, zhi = PROD.final_bounds("zred")
zg = np.linspace(zlo, zhi, 301)
pz = np.asarray(RW.z_prior(PROD).pdf(zg), float)
pz /= np.trapezoid(pz, zg)
P = np.array([np.exp(mp.log_pdf(mg, np.full(mg.size, zz))) for zz in zg])   # p(M | z) on the grid
p_file = np.trapezoid(pz[:, None] * P, zg, axis=0)                          # the file's p(log M)
Cz = np.trapezoid(P * Ng, mg, axis=1)
Cbar = np.trapezoid(pz * Cz, zg)
edges = np.arange(6.0, 12.51, 0.25)


def expected_counts(dens, n):
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(mg))])
    return n * np.diff(np.interp(edges, mg, cum))


def chi(x, wts, expect):
    """(chi2 / dof, max |pull|) of a weighted histogram against expected counts, bins with an
    expected count >= 20; errors sqrt(sum w^2)."""
    h, _ = np.histogram(x, edges, weights=wts)
    h2, _ = np.histogram(x, edges, weights=wts ** 2)
    s = expect >= 20
    pull = (h[s] - expect[s]) / np.sqrt(np.maximum(h2[s], 1.0))
    return float(np.mean(pull ** 2)), float(np.max(np.abs(pull)))


wN = w / ST.cap_survival(m, PROD)
c1 = chi(m, wN, expected_counts(p_file, wN.sum()))
check("2a draws weighted by w / N(M) follow the file's p(log M) (chi2/dof < 1.5, max pull < 4.5)",
      c1[0] < 1.5 and c1[1] < 4.5, f"({c1[0]:.2f}, {c1[1]:.2f})")
c2 = chi(m, w, expected_counts(p_file * Ng / Cbar, w.sum()))
check("2b draws weighted by w follow the file's p(log M) x N(M) / C (chi2/dof < 1.5, max pull < 4.5)",
      c2[0] < 1.5 and c2[1] < 4.5, f"({c2[0]:.2f}, {c2[1]:.2f})")
err = np.std(w) / math.sqrt(N_DRAW)
check("2c mean cap weight = z-average of C(z) (within 4 sigma)", abs(w.mean() - Cbar) < 4 * err,
      f"({w.mean():.4f} vs {Cbar:.4f} +- {err:.4f}, ln {math.log(Cbar):.4f})")
# the narrow slice of show_prior: u_z mapped into z in [2.95, 3.05]
ug = np.linspace(0.0, 1.0, 200001)
zgrid = np.asarray(jax.jit(jax.vmap(pt.z_ppf))(jnp.asarray(ug)))
u1, u2 = np.interp([2.95, 3.05], zgrid, ug)
us = rng.random((N_DRAW // 2, model.n_dim))
us[:, cz] = u1 + us[:, cz] * (u2 - u1)
ts = np.asarray(pt.batch(jnp.asarray(us)))
ws = np.exp(ST.lnw_np(ts[:, model.col["dust2"]], ts[:, cm], PROD.dust_cap()))
p3 = np.exp(mp.log_pdf(mg, np.full(mg.size, 3.0)))
C3 = np.trapezoid(p3 * Ng, mg)
c3 = chi(ts[:, cm], ws, expected_counts(p3 * Ng / C3, ws.sum()))
check("2d z in [2.95, 3.05] (show_prior's red histogram): weighted by w = p(log M | 3) x N(M) / C(3)",
      c3[0] < 1.5 and c3[1] < 4.5, f"({c3[0]:.2f}, {c3[1]:.2f}; C(3) = {C3:.4f})")

# 3. two solutions at two masses ------------------------------------------------------------
NAMES = ["zred", "logmass", "dust2"]
n = 2000
vals = np.zeros((2 * n, 3))
vals[:n] = (0.3, 7.5, 2.0)        # a dusty dwarf at low z
vals[n:] = (7.0, 10.0, 0.2)       # a massive galaxy at high z
D = PS.PosteriorDraws(NAMES, vals, np.r_[np.full(n, 0.3), np.full(n, 0.7)] / n)
lr_a, lr_b, pieces = ST.log_ratios(D, PROD, PROD)
wb, info_b = RW.reweight_with_log_ratio(D, lr_b)
odds_a = 0.3 / 0.7
odds_b = wb[:n].sum() / wb[n:].sum()
want = odds_a * ST.cap_survival(10.0, PROD) / ST.cap_survival(7.5, PROD)
check("3a (b) changes the odds of two solutions by exactly N(M_high) / N(M_low) (as 1/N per point)",
      lr_a is None and pieces == [] and abs(odds_b / odds_a - 1 / ST.cap_survival(7.5, PROD)) < 1e-12
      and abs(odds_b - want) < 1e-12, f"(odds {odds_a:.4f} -> {odds_b:.4f}; x {odds_b / odds_a:.4f})")
row = ST.fit_row(D, PROD, PROD, z_spec=7.0)
check("3b fit_row under the target prior: f_a = 1, the stored posterior as it is; p_true and P(z<1) by hand",
      row["f_a"] == 1.0 and abs(row["p_true_a"] - 0.7) < 1e-12 and abs(row["p_z_lt_1_a"] - 0.3) < 1e-12
      and abs(row["p_lowz_dwarf_a"] - 0.3) < 1e-12 and abs(row["p_true_b"] - 1 / (1 + odds_b)) < 1e-12,
      f"({row['f_a']}, {row['p_true_a']:.3f} -> {row['p_true_b']:.4f})")

# 4. the via route --------------------------------------------------------------------------
zz = np.repeat([0.5, 3.0, 8.0], 41)
mm = np.tile(np.linspace(6.0, 12.0, 41), 3)
Dv = PS.PosteriorDraws(["zred", "logmass", "dust2"], np.c_[zz, mm, np.full(zz.size, 1.0)])
lr_a, lr_b, pieces = ST.log_ratios(Dv, OLD, PROD)
mo = RW.mass_prior(OLD)
ok4 = pieces == ["logmass"]
dev = 0.0
for z0 in (0.5, 3.0, 8.0):
    s = zz == z0
    l, mz = lr_a[s], mm[s]
    hi = mz >= 9.0
    ref = l[np.argmin(np.abs(mz - 9.0))]
    lo_expect = mo.log_pdf(np.full((~hi).sum(), 9.0), np.full((~hi).sum(), z0)) - mo.log_pdf(mz[~hi], np.full((~hi).sum(), z0))
    dev = max(dev, np.max(np.abs(l[hi] - ref)), np.max(np.abs(l[~hi] - ref - lo_expect)))
check("4a via route: ln r_a = the mass-prior ratio (flat above 10^9; ln p_old(9|z) - ln p_old(M|z) below)",
      ok4 and dev < 1e-3, f"(pieces {pieces}, max dev {dev:.1e})")
check("4b ln r_b - ln r_a = -ln N(M) exactly",
      np.max(np.abs((lr_b - lr_a) + np.log(ST.cap_survival(mm, PROD)))) < 1e-12)

# 5. f for a known weight vector ------------------------------------------------------------
De = PS.PosteriorDraws(["zred", "logmass"], np.c_[np.ones(1000), np.full(1000, 9.0)])
wk, ik = RW.reweight_with_log_ratio(De, np.r_[np.zeros(500), np.full(500, math.log(2.0))])
check("5 f = ESS after / before = 0.9 for weights 1 and 2 on halves", abs(ik["ess"] / ik["ess_store"] - 0.9) < 1e-12,
      f"({ik['ess'] / ik['ess_store']:.6f})")

# 6. end to end -------------------------------------------------------------------------------
tmp = tempfile.mkdtemp(prefix="test_av_cap_")
plain = os.path.join(tmp, "fits")
os.makedirs(plain)
md5 = FC.emulator_md5()


def fake_fit(gid, tag, cfg, seed, two, record=True):
    rng = np.random.default_rng([int(gid), seed])
    N = 4000
    if two:
        zv = np.r_[rng.normal(0.3, 0.02, N // 2), rng.normal(7.0, 0.1, N - N // 2)]
        mv = np.r_[rng.normal(7.3, 0.2, N // 2), rng.normal(9.6, 0.2, N - N // 2)]
    else:
        zv, mv = rng.normal(2.0, 0.05, N), rng.normal(8.5, 0.3, N)
    vals = np.c_[zv.clip(0.02, 14.9), mv.clip(6.01, 12.49), rng.uniform(0.0, 1.0, N)]
    stem = os.path.join(plain, f"{gid}_{tag}_seed{seed}")
    np.savez_compressed(stem + "_draws.npz", draws=vals.astype(np.float32), names=np.array(NAMES),
                        logZ=np.asarray(-50.0), logZ_err=np.asarray(0.1))
    js = {"status": "ok", "id": gid, "tag": f"{tag}_seed{seed}", "logZ": -50.0, "logZ_err": 0.1,
          "catalog": "/somewhere/minerva_uds_benchmark.fits", "settings": {"seed": seed},
          "mass_prior": "tabulated", "emulator": {"md5": md5},
          "percentiles": {"zred": [float(np.percentile(zv, q)) for q in (16, 50, 84)]}}
    if record:
        js["prior"] = cfg.record()
    with open(stem + ".json", "w") as fh:
        json.dump(js, fh)
    return stem


gids = ["5000001", "5000002", "5000003", "5000004"]
fake_fit(gids[0], "prodA", PROD, 0, True)
fake_fit(gids[0], "oldB", OLD, 0, True)
fake_fit(gids[0], "prodA", PROD, 1, True)
fake_fit(gids[1], "prodA", PROD, 0, False)
fake_fit(gids[1], "oldB", OLD, 0, False)
fake_fit(gids[2], "legacy", None, 0, True, record=False)    # no stored prior: --assume-prior
fake_fit(gids[3], "tophat", OTHER, 0, False)                # another prior: left out
set_csv = os.path.join(tmp, "set.csv")
with open(set_csv, "w", newline="") as fh:
    wr = csv.writer(fh)
    wr.writerow(["field", "id", "z_spec", "mag444", "role", "weight", "mag", "z_eazy", "cls"])
    for i, g in enumerate(gids):
        wr.writerow(["UDS", g, 7.0 if i != 1 else 2.0, 27.0, "core", 10.0, 27.0, 6.9, "trap" if i != 1 else "control"])
args = ["--prior", os.path.join(PRIOR_FILES_DIR, "priors_production.toml"),
        "--via", os.path.join(PRIOR_FILES_DIR, "priors_prod_20261116.toml"),
        "--assume-prior", os.path.join(PRIOR_FILES_DIR, "priors_prod_20261116.toml"), "--jobs", "1"]
out1 = os.path.join(tmp, "out_plain")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    rows1, info1 = ST.main(["specz", plain, "--set", set_csv, "--classes", set_csv, "--out", out1] + args)
by = {(r["id"], r["route"], r["seed"]): r for r in rows1}
check("6a specz: one row per usable fit; routes by stored sha256 (tags ignored); the assumed prior recorded; "
      "the other prior left out",
      len(rows1) == 6 and by[(gids[0], "direct", 0)]["prior_tag"] == "prodA"
      and by[(gids[0], "via", 0)]["pieces"] == "logmass" and by[(gids[2], "via", 0)]["assumed_prior"] == "priors_prod_20261116.toml"
      and not any(r["id"] == gids[3] for r in rows1), f"({sorted(by)})")
r0 = by[(gids[0], "direct", 0)]
check("6b the two-solution fake: (b) moves weight to the low-mass, low-z solution",
      r0["p_z_lt_1_b"] > r0["p_z_lt_1_a"] and r0["f_b"] < 1.0, f"(P(z<1) {r0['p_z_lt_1_a']:.3f} -> {r0['p_z_lt_1_b']:.3f})")
check("6c specz outputs written",
      all(os.path.exists(os.path.join(out1, f)) for f in ("specz_summary.txt", "specz_fits.csv", "specz_galaxies.csv",
                                                          "specz_bins.csv", "specz_flips.csv", "specz_classes.csv")))
cls = info1["classes"]
check("6d classes: the galaxy of another prior only is listed with no stored fit", cls["no_fit"] == [("UDS", gids[3])],
      f"({cls['no_fit']})")
from minerva_nss.production_run import shards as SH   # noqa: E402
sd = os.path.join(tmp, "run", "shards")
os.makedirs(sd)
tarp, idxp = SH.paths(sd, SH.shard_name(1, 20))
stems = sorted(f[:-5] for f in os.listdir(plain) if f.endswith(".json"))
SH.append(tarp, idxp, [(s, {"state": "DONE", "spectra": False, "prior": s.split("_")[1], "logZ": -50.0},
                        [(suf, os.path.join(plain, s + suf)) for suf in (".json", "_draws.npz")]) for s in stems], job="t")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    rows2, _ = ST.main(["specz", sd, "--set", set_csv, "--out", os.path.join(tmp, "out_shard")] + args)
key = lambda r: (r["id"], r["route"], r["seed"], round(r["z50_b"], 9), round(r["f_b"], 9))   # noqa: E731
check("6e the same fits packed in a shard (read in place) give the same rows",
      sorted(map(key, rows1)) == sorted(map(key, rows2)))
out3 = os.path.join(tmp, "out_cat")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    rows3, info3 = ST.main(["catalog", plain, "--set", set_csv, "--out", out3] + args)
check("6f catalog: rows, summary and tables written",
      len(rows3) == 6 and all(os.path.exists(os.path.join(out3, f)) for f in
                              ("catalog_summary.txt", "catalog_fits.csv", "catalog_galaxies.csv", "catalog_mag.csv")))
outp = os.path.join(tmp, "out_prior")
ST.main(["prior", "--prior", os.path.join(PRIOR_FILES_DIR, "priors_production.toml"), "--out", outp])
for f in os.listdir(out3):
    shutil.copy(os.path.join(out3, f), out1)
for f in os.listdir(outp):
    shutil.copy(os.path.join(outp, f), out1)
import plot_av_cap_normalisation as PL   # noqa: E402
made = PL.main(["--in", out1, "--out", os.path.join(tmp, "png")])
check("6g the plotting script makes its six PNGs from the CSVs", len(made) == 6, f"({len(made)})")
shutil.rmtree(tmp, ignore_errors=True)

print(f"\n{len(FAILS)} failed ({time.time() - T0:.0f} s)")
print("RESULT: " + ("FAIL" if FAILS else "PASS"))
sys.exit(1 if FAILS else 0)
