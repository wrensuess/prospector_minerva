"""Tests of reweight.py (applying a new prior file to finished fits by re-weighting their stored
posteriors), on toys with known answers and the shipped prior files (no fits; the public
UNCOVER test galaxy only to build the fitter's own model; ~1 min). Runs from any folder.

    EFSPS_PARENT=... python tests/test_reweight.py        -> ends RESULT: PASS or RESULT: FAIL

 1. known answer: Gaussian likelihood x uniform prior, re-weighted to a Gaussian prior: the
    posterior mean and sd and the evidence ratio against the analytic values, (a) from a toy
    nested-sampling run (exact constrained draws) stored with beta 1 and 0.5, (b) from 4000
    equal-weight draws in the old file format;
 2. identity: the same prior leaves the weights exactly as stored, delta log Z = 0;
 3. the shipped prior files (production, tophat, leja20_counts, prod_20261116,
    leja20_flat_below_knee; prod_20261113 for the A_V cap): plan() names only the pieces that
    differ, and the ratio at synthetic (z, log M, dust2) points equals the ratio of the densities
    of the fitter's own model (build_model.build + use_tabulated_mass_prior: model.mprior.log_pdf,
    model.zprior.pdf; apply_priors.lnw_np); each mass prior is normalised over its bounds at every
    z, each z prior over its range; the 1-D densities equal 1 / (dx/du) of the fitter's own prior
    transform for every kind production uses (uniform, truncnormal, log_truncnormal,
    log_flat_gauss_tail, log_uniform);
 4. refusals: free vs fixed, a fixed value, bounds wider than the fit's, z fixed vs free, z from
    the catalogue, metallicity and SFH priors; narrower bounds are accepted (points outside get
    weight 0);
 5. PSIS k-hat on weights with a known Pareto tail (k = 0.2, 0.5, 0.8, 1.2) and on bounded
    weights;
 6. the command line on a synthetic folder of three fake fits (a stored prior record and a store
    each; one fine, one timed out, one whose posterior the new prior barely overlaps) and on the
    same fits packed into a shard: the table, the refit list in the job scripts' format, the
    --write-weights files; with the stores inside _post.h5 files instead (format 4), the same
    table.
"""
import csv
import json
import math
import os
import sys
import tempfile
import time

import numpy as np

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the repository root
if os.environ.get("EFSPS_PARENT"):                     # efsps-photfit (no default path: set EFSPS_PARENT)
    sys.path.insert(0, os.environ["EFSPS_PARENT"])
from minerva_nss.priors import read_prior_file as FC     # noqa: E402
from minerva_nss.products import posterior_store as PS   # noqa: E402
from minerva_nss.products import reweight as RW          # noqa: E402
from minerva_nss.priors.apply_priors import lnw_np       # noqa: E402
from minerva_nss.utils import DATA_DIR, PRIOR_FILES_DIR, prior_file_name  # noqa: E402

PRIORS = PRIOR_FILES_DIR
UNCOVER = os.path.join(DATA_DIR, "uncover_test.csv")
FAILS = []
T0 = time.time()


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        FAILS.append(name)


def cfg_of(name):
    return FC.load(os.path.join(PRIORS, prior_file_name(name)))


def edited(cfg, section, name, entry):
    """cfg with one entry replaced (a derived config, as a new prior file would give)."""
    c = json.loads(json.dumps(cfg.content))
    c[section][name] = entry
    out = FC.from_content(c, path=os.path.join(PRIORS, "edited.toml"))
    return out


# 1. known answer ------------------------------------------------------------------------
MU_L, S_L = 0.3, 0.1            # likelihood N(x; MU_L, S_L)
LO, HI = -2.0, 2.0              # old prior uniform on [LO, HI]
MU_P, S_P = 0.5, 0.2            # new prior N(MU_P, S_P) truncated to [LO, HI]
s2 = 1 / (1 / S_L ** 2 + 1 / S_P ** 2)
mean_true, sd_true = s2 * (MU_L / S_L ** 2 + MU_P / S_P ** 2), math.sqrt(s2)
# Z = int L pi; L normalised in x: Z_old = 1/(HI-LO) (truncation negligible),
# Z_new = N(MU_L; MU_P, sqrt(S_L^2 + S_P^2)) / (truncation of the new prior, ~1)
from scipy.special import ndtr                                              # noqa: E402
trunc = ndtr((HI - MU_P) / S_P) - ndtr((LO - MU_P) / S_P)
z_new = math.exp(-0.5 * (MU_L - MU_P) ** 2 / (S_L ** 2 + S_P ** 2)) / math.sqrt(
    2 * math.pi * (S_L ** 2 + S_P ** 2)) / trunc
dlogz_true = math.log(z_new * (HI - LO))


def toy_ns(seed, n_live=500):
    """Nested sampling of N(x; MU_L, S_L) x U(LO, HI) with exact constrained-prior draws (1-D:
    the region L > L* is an interval). -> x, weights (L dX), log Z."""
    rng = np.random.default_rng(seed)
    live = rng.uniform(LO, HI, n_live)
    xs, lws = [], []
    logx, lw_max = 0.0, -np.inf
    for i in range(30 * n_live):
        k = np.argmax(np.abs(live - MU_L))
        worst = live[k]
        r = abs(worst - MU_L)
        logl = -0.5 * (r / S_L) ** 2 - math.log(S_L * math.sqrt(2 * math.pi))
        logx_new = logx - 1.0 / n_live
        xs.append(worst)
        lws.append(logl + math.log(math.exp(logx) - math.exp(logx_new)))
        lw_max = max(lw_max, lws[-1])
        logx = logx_new
        live[k] = rng.uniform(max(LO, MU_L - r), min(HI, MU_L + r))
        if logl + logx < math.log(1e-6) + lw_max and i > 5 * n_live:
            break
    ll_live = -0.5 * ((live - MU_L) / S_L) ** 2 - math.log(S_L * math.sqrt(2 * math.pi))
    xs = np.concatenate([xs, live])
    lws = np.concatenate([lws, ll_live + logx - math.log(n_live)])
    w = np.exp(lws - lws.max())
    return xs, w / w.sum()


lr_fn = lambda x: (RW.log_density_simple("truncnormal", (MU_P, S_P), LO, HI, x)          # noqa: E731
                   - RW.log_density_simple("uniform", (), LO, HI, x))
for beta in (1.0, 0.5):
    res = []
    for seed in range(20):
        x, w = toy_ns(seed)
        st = PS.build_store(x[:, None], w, np.zeros(x.size), ["x"], 2000, beta, seed)
        d = PS.load_draws(st)
        wn, info = RW.reweight_with_log_ratio(d, lr_fn(d.column("x")))
        dn = d.with_weights(wn)
        res.append((dn.mean("x"), dn.std("x"), info["dlogZ"], info["ess"]))
    res = np.array(res)
    m, sd, dz, ess = res.mean(0)
    se = res.std(0) / math.sqrt(len(res))
    check(f"1a toy NS stored with beta {beta:g}, re-weighted to the Gaussian prior: mean, sd, "
          "delta log Z (20 runs, within 4 standard errors)",
          abs(m - mean_true) < 4 * se[0] + 1e-4 and abs(sd - sd_true) < 4 * se[1] + 2e-4
          and abs(dz - dlogz_true) < 4 * se[2] + 2e-3,
          f"(mean {m:.4f} vs {mean_true:.4f}, sd {sd:.4f} vs {sd_true:.4f}, dlogZ {dz:.4f} vs "
          f"{dlogz_true:.4f}; ESS {ess:.0f})")
rng = np.random.default_rng(7)
xo = np.clip(MU_L + S_L * rng.standard_normal(4000), LO, HI).astype(np.float32)
tmp = tempfile.mkdtemp()
np.savez_compressed(os.path.join(tmp, "old_draws.npz"), draws=xo[:, None], names=np.array(["x"]),
                    logZ=0.0, logZ_err=0.1)
do = PS.load_draws(os.path.join(tmp, "old_draws.npz"))
wn, info = RW.reweight_with_log_ratio(do, lr_fn(np.asarray(do.column("x"), float)))
dn = do.with_weights(wn)
check("1b 4000 equal-weight draws (old file), re-weighted: mean, sd, delta log Z (MC error)",
      abs(dn.mean("x") - mean_true) < 4 * sd_true / math.sqrt(info["ess"])
      and abs(dn.std("x") - sd_true) < 4 * sd_true / math.sqrt(2 * info["ess"])
      and abs(info["dlogZ"] - dlogz_true) < 0.03,
      f"(mean {dn.mean('x'):.4f}, sd {dn.std('x'):.4f}, dlogZ {info['dlogZ']:.4f} vs "
      f"{dlogz_true:.4f}; ESS {info['ess']:.0f}, k-hat {info['khat']:.2f})")

# 2. identity ---------------------------------------------------------------------------
prod = cfg_of("production")
x, w = toy_ns(0)
th = np.stack([np.clip(np.abs(x) * 3, 0.01, 15), 8 + x, np.abs(x)], axis=1)
dd = PS.load_draws(PS.build_store(th, w, np.zeros(x.size), ["zred", "logmass", "dust2"], 1500, 0.5, 0))
w_id, info_id = RW.reweight_draws(dd, prod, cfg_of("production"))
check("2  identity: same prior -> no pieces, weights exactly as stored, delta log Z 0",
      info_id["pieces"] == [] and np.array_equal(w_id, dd.weights)
      and abs(info_id["dlogZ"]) < 1e-12, f"(dlogZ {info_id['dlogZ']:.1e})")

# 3. the shipped prior files against the fitter's own densities ----------------------------
from minerva_nss.fit.read_photometry import read_photometry                        # noqa: E402
from minerva_nss.fit.build_model import build                                      # noqa: E402
from minerva_nss.priors.mass_and_redshift_priors import use_tabulated_mass_prior   # noqa: E402

phot = read_photometry(UNCOVER, ["58858"])[0]
models, emu = {}, None
NAMES = ("production", "tophat", "leja20_counts", "prod_20261116", "leja20_flat_below_knee",
         "prod_20261113")
cfgs = {n: cfg_of(n) for n in NAMES}
for n in NAMES:
    models[n] = use_tabulated_mass_prior(build(phot, priors=cfgs[n], emu=emu))
    emu = models[n].emu
print(f"   (models built, {time.time() - T0:.0f} s)")
want = {"tophat": ["logmass"], "leja20_counts": ["zred", "logmass"], "prod_20261116": ["logmass"],
        "leja20_flat_below_knee": ["logmass"], "prod_20261113": ["logmass", "av_cap"]}
rng = np.random.default_rng(3)
NP = 3000
zz = np.concatenate([rng.uniform(0.01, 15, NP - 12), [0.01, 0.1, 0.2, 0.5, 3.0, 3.5, 4.0, 8.0, 11.9, 12.0, 14.0, 15.0]])
mm = rng.uniform(6.0, 12.5, NP)
d2 = rng.uniform(0.0, 4.0, NP)
cols = np.stack([zz, mm, d2], axis=1)
P = PS.PosteriorDraws(["zred", "logmass", "dust2"], cols)


def fitter_logpi(n):
    """The fitter's ln p(z) + ln p(log M | z) + ln w_cap at the points (its own objects)."""
    m = models[n]
    lp = np.log(m.zprior.pdf(zz)) + m.mprior.log_pdf(mm, zz)
    cap = cfgs[n].dust_cap()
    return lp + (lnw_np(d2, mm, cap) if cap is not None else 0.0)


ref = fitter_logpi("production")
for n in want:
    pieces = RW.plan(prod, cfgs[n])
    lr, n_out = RW.log_ratio(P, prod, cfgs[n])
    exp_lr = fitter_logpi(n) - ref
    err = np.max(np.abs(lr - exp_lr))
    check(f"3a production -> {n}: only {want[n]} differ; the ratio = the fitter's density ratio",
          pieces == want[n] and n_out == 0 and err < 1e-9, f"(pieces {pieces}; max |diff| {err:.1e} nats)")
# normalisation per z and over z
mg = np.linspace(6.0, 12.5, 65001)
norm_err = 0.0
for n in ("production", "tophat", "prod_20261116", "leja20_flat_below_knee"):
    mp = RW.mass_prior(cfgs[n])
    check(f"3b {n}: reweight builds the fitter's mass table (same class, same numbers)",
          type(mp) is type(models[n].mprior) and np.array_equal(mp.pdf_table, models[n].mprior.pdf_table))
    for z in (0.01, 0.1, 0.2, 0.5, 1.7, 3.0, 3.5, 4.2, 8.0, 12.0, 15.0):
        p = np.exp(mp.log_pdf(mg, np.full(mg.size, z)))
        norm_err = max(norm_err, abs(np.trapezoid(p, mg) - 1))
check("3c every mass prior integrates to 1 over [6, 12.5] at every z tested", norm_err < 1e-6,
      f"(max |integral - 1| {norm_err:.1e})")
zg = np.linspace(0.01, 15, 150001)
zerr = max(abs(np.trapezoid(RW.z_prior(cfgs[n]).pdf(zg), zg) - 1) for n in ("production", "leja20_counts"))
check("3d the z priors (uniform, galaxy_counts) integrate to 1 over the fit's range", zerr < 1e-6,
      f"({zerr:.1e})")
# 1-D kinds against the fitter's prior transform: density = 1 / (dx/du)
m = models["production"]
u = np.linspace(0.02, 0.98, 97)
du = 1e-6
worst = {}
for name in ("dust2", "dust1_fraction", "duste_umin", "duste_gamma", "fagn", "agn_tau", "gas_logu"):
    U = np.full((u.size, m.n_dim), 0.5)
    U2 = U.copy()
    U[:, m.col[name]] = u
    U2[:, m.col[name]] = u + du
    x1 = m._prior_transform_block(U)[:, m.col[name]]
    x2 = m._prior_transform_block(U2)[:, m.col[name]]
    dens = du / (x2 - x1)
    kind, (lo, hi), args = RW._simple_spec(prod, name)
    mine = np.exp(RW.log_density_simple(kind, args, lo, hi, x1))
    ok = np.abs(x2 - x1) > 1e-9 * (hi - lo)          # leave out flat spots of the transform
    worst[f"{name} ({kind})"] = float(np.max(np.abs(mine[ok] / dens[ok] - 1)))
check("3e 1-D densities = 1 / (dx/du) of the fitter's transform (finite difference, < 1e-3)",
      max(worst.values()) < 1e-3, f"({', '.join(f'{k} {v:.0e}' for k, v in worst.items())})")
fl = edited(prod, "agn", "fagn", {"prior": "log_uniform", "bounds": [1e-5, 3.0]})
fx = 10 ** np.random.default_rng(5).uniform(-5, math.log10(3), NP)
PF = PS.PosteriorDraws(["zred", "logmass", "fagn"], np.stack([zz, mm, fx], axis=1))
lrf, _ = RW.log_ratio(PF, prod, fl)
# log-uniform over flat-to-x0-then-tail, both in log10 fagn: below x0 = -1 the ratio is the
# constant norm / (b - a), norm = (x0 - a) + sig sqrt(pi/2) erf((b - x0) / (sig sqrt 2))
a_, b_ = -5.0, math.log10(3.0)
norm = (-1.0 - a_) + 0.25 * math.sqrt(math.pi / 2) * math.erf((b_ + 1.0) / (0.25 * math.sqrt(2)))
lo_part = fx < 0.1
hi_part = np.log10(fx) > -1
check("3f an edited fagn prior (log_uniform): only fagn differs; ratio norm/(b-a) below fagn 0.1, "
      "times exp((log fagn + 1)^2 / (2 0.25^2)) above",
      RW.plan(prod, fl) == ["fagn"]
      and np.allclose(lrf[lo_part], math.log(norm / (b_ - a_)), atol=1e-12)
      and np.allclose(lrf[hi_part], math.log(norm / (b_ - a_)) + 0.5 * ((np.log10(fx[hi_part]) + 1) / 0.25) ** 2,
                      atol=1e-9), f"(ratio below 0.1: {math.exp(lrf[lo_part][0]):.4f})")

# 4. refusals ---------------------------------------------------------------------------


def refused(new, what):
    try:
        RW.plan(prod, new)
    except RW.Refused as e:
        return what.lower() in str(e).lower(), str(e)
    return False, "not refused"


cases = [
    ("free -> fixed", edited(prod, "dust", "dust_index", {"fixed": 0.0}), "dust_index: free"),
    ("a fixed value", edited(prod, "stars", "afe", {"fixed": 0.1}), "afe: fixed at 0"),
    ("wider bounds", edited(prod, "stars", "logmass", {"prior": "mass_function", "bounds": [5.5, 12.5],
                                                       "mass_function": "leja20"}), "not inside"),
    ("z free -> fixed", prod.with_redshift(fixed=2.0), "zred: uniform in the fit"),
    ("z from the catalogue", edited(prod, "redshift", "zred", {"fixed": "catalog", "column": "z_spec"}),
     "catalogue column"),
    ("metallicity prior", edited(prod, "stars", "logzsol", {"prior": "mass_metallicity", "bounds": [-1.5, 0.19]}),
     "logzsol"),
    ("SFH prior", edited(prod, "stars", "logsfr_ratios", {"prior": "sfh_continuity", "bounds": [-5.0, 5.0],
                                                          "t_scale": 0.5}), "logsfr_ratios"),
]
for what, new, msg in cases:
    ok, text = refused(new, msg)
    check(f"4  refused: {what}", ok, f"({text[:110]})")
fixed_old = prod.with_redshift(fixed=2.0)
check("4  accepted: z fixed in both at the same value (no z piece)",
      RW.plan(fixed_old, fixed_old.with_redshift(fixed=2.0)) == [])
narrow = edited(prod, "stars", "logmass", {"prior": "mass_function", "bounds": [7.0, 12.5], "mass_function": "leja20"})
wn, inf_n = RW.reweight_draws(P, prod, narrow)
check("4  accepted: narrower mass bounds; points below the new floor get weight 0",
      inf_n["pieces"] == ["logmass"] and np.all(wn[mm < 7.0] == 0) and np.all(wn[mm > 7.001] > 0),
      f"({inf_n['n_zero']} of {NP} points outside)")

# 5. k-hat ------------------------------------------------------------------------------
rng = np.random.default_rng(11)
res = []
for k in (0.2, 0.5, 0.8, 1.2):
    est = np.median([RW.psis_khat(-k * np.log(rng.uniform(size=20000))) for _ in range(10)])
    res.append((k, est))
check("5a k-hat of Pareto weights (tail shape k) recovers k within 0.1",
      all(abs(e - k) < 0.1 for k, e in res), f"({', '.join(f'{k}: {e:.2f}' for k, e in res)})")
check("5b bounded weights: uniform -> k-hat < 0 ; all equal -> -inf",
      RW.psis_khat(np.log(rng.uniform(0.5, 1, 4000))) < 0 and RW.psis_khat(np.zeros(4000)) == -np.inf)

# 6. the command line on fake fits --------------------------------------------------------
fits = os.path.join(tmp, "fits")
os.makedirs(fits)
rec = prod.record()
md5 = FC.emulator_md5()
lines_expected = []


def fake_fit(gid, status, logm_mu, logm_sd, seed=0):
    rng = np.random.default_rng(int(gid))
    N = 20000
    z = rng.normal(2.0, 0.1, N).clip(0.01, 15)
    m = rng.normal(logm_mu, logm_sd, N).clip(6, 12.5)
    w = np.ones(N)
    th = np.stack([z, m, rng.uniform(0, 0.5, N)], axis=1)
    stem = os.path.join(fits, f"{gid}_production_seed{seed}")
    PS.write_store(stem + "_draws.npz", PS.build_store(th, w, np.zeros(N), ["zred", "logmass", "dust2"],
                                                       2000, 1.0, seed), -50.0, 0.1)
    js = {"status": status, "id": gid, "tag": f"production_seed{seed}", "logZ": -50.0, "logZ_err": 0.1,
          "catalog": "/somewhere/minerva_uds_benchmark.fits", "settings": {"seed": seed},
          "mass_prior": "tabulated", "prior": rec, "emulator": {"md5": md5}}
    with open(stem + ".json", "w") as fh:
        json.dump(js, fh)
    return stem


stems = [fake_fit("1000001", "ok", 9.5, 0.3), fake_fit("1000002", "timed_out", 9.5, 0.3),
         fake_fit("1000003", "ok", 8.0, 1.5)]
out_csv = os.path.join(tmp, "t.csv")
wdir = os.path.join(tmp, "weights")
rows = RW.main([fits, "--prior", os.path.join(PRIORS, "priors_tophat.toml"), "--out-csv", out_csv,
                "--write-weights", wdir])
tab = list(csv.DictReader(open(out_csv)))
refit = open(os.path.join(tmp, "refit_tophat.txt")).read().splitlines()
by = {r["id"]: r for r in tab}
check("6a CLI: one row per fit; the fine fit trusted, the timed-out and the barely-overlapping "
      "one to refit",
      len(tab) == 3 and by["1000001"]["refit"] == "False" and by["1000002"]["refit"] == "True"
      and by["1000003"]["refit"] == "True" and "timed_out" in by["1000002"]["reason"]
      and "ESS" in by["1000003"]["reason"],
      f"(ESS {by['1000001']['ess']} / {by['1000003']['ess']}; reasons: {by['1000002']['reason']!r}, "
      f"{by['1000003']['reason']!r})")
check("6b CLI: refit list in the job scripts' format (CATALOG ID PRIOR SEED)",
      refit == ["minerva_uds_benchmark.fits 1000002 tophat 0", "minerva_uds_benchmark.fits 1000003 tophat 0"],
      f"{refit}")
r1 = by["1000001"]
check("6c CLI: the table's numbers (pieces, z percentiles, delta log Z, new log Z = old + delta)",
      r1["pieces"] == "logmass" and abs(float(r1["z50"]) - 2.0) < 0.02 and r1["n_sol"] == "1"
      and math.isclose(float(r1["logZ_new"]), -50.0 + float(r1["dlogZ"]), abs_tol=1e-4)
      and float(r1["khat"]) < 0.7, f"(z50 {r1['z50']}, dlogZ {r1['dlogZ']}, k-hat {r1['khat']})")
wf = sorted(os.listdir(wdir))
lw = np.load(os.path.join(wdir, wf[0]))["logw"] if wf else None
check("6d --write-weights: one file per re-weighted fit with the new log weights",
      wf == ["1000001_production_seed0_tophat_weights.npz", "1000003_production_seed0_tophat_weights.npz"]
      and lw is not None and lw.shape == (2000,) and abs(np.exp(lw.astype(float)).sum() - 1) < 1e-4, f"{wf}")
# the same fits in a shard
from minerva_nss.production_run import shards as SH   # noqa: E402
sd = os.path.join(tmp, "run", "shards")
os.makedirs(sd)
tarp, idxp = SH.paths(sd, SH.shard_name(1, 3))
SH.append(tarp, idxp, [(os.path.basename(s), {"state": "DONE", "spectra": False, "prior": "production",
                                              "logZ": -50.0},
                        [(suf, s + suf) for suf in (".json", "_draws.npz")]) for s in stems], job="t")
out2 = os.path.join(tmp, "t2.csv")
RW.main([sd, "--prior", os.path.join(PRIORS, "priors_tophat.toml"), "--out-csv", out2, "--from-prior", "production"])
tab2 = list(csv.DictReader(open(out2)))
check("6e CLI on the shard folder (read in place): the same table",
      [(r["stem"], r["ess"], r["refit"], r["z50"]) for r in tab2] == [(r["stem"], r["ess"], r["refit"], r["z50"]) for r in tab])
RW.main([sd, "--prior", os.path.join(PRIORS, "priors_tophat.toml"), "--out-csv", out2, "--from-prior", "tophat"])
check("6f --from-prior selects by the stem's prior tag", len(list(csv.DictReader(open(out2)))) == 0)
# the refit rule: ESS after / before against --min-ess-frac, flipping exactly at the fit's own ratio
f1 = float(r1["ess_frac"])
RW.main([fits, "--prior", os.path.join(PRIORS, "priors_tophat.toml"), "--out-csv", out2,
         "--min-ess-frac", f"{f1 * 1.001:.6g}"])
hi = {r["id"]: r for r in csv.DictReader(open(out2))}
RW.main([fits, "--prior", os.path.join(PRIORS, "priors_tophat.toml"), "--out-csv", out2,
         "--min-ess-frac", f"{f1 * 0.999:.6g}"])
lo = {r["id"]: r for r in csv.DictReader(open(out2))}
check("6g refit flag: ess_frac = ESS / ess_store; refit just above the fit's ratio, trusted just below "
      "(default 0.5)",
      math.isclose(f1, float(r1["ess"]) / float(r1["ess_store"]), rel_tol=1e-4) and RW.MIN_ESS_FRAC == 0.5
      and hi["1000001"]["refit"] == "True" and "ESS after / before" in hi["1000001"]["reason"]
      and lo["1000001"]["refit"] == "False", f"(ess_frac {f1:.3f})")

# a bad-input fit in a folder: left out of the table and the refit list, as in shards
bad = fake_fit("1000004", "bad_input", 9.5, 0.3)
out3 = os.path.join(tmp, "t3.csv")
RW.main([fits, "--prior", os.path.join(PRIORS, "priors_tophat.toml"), "--out-csv", out3])
ids3 = [r["id"] for r in csv.DictReader(open(out3))]
refit3 = open(os.path.join(tmp, "refit_tophat.txt")).read()
check("6h a bad-input fit (folder of files) is left out of the table and the refit list",
      "1000004" not in ids3 and "1000004" not in refit3 and len(ids3) == 3, f"{ids3}")

# format 4: the store inside the _post.h5 (no _draws.npz), as a folder and as a shard
import h5py                                                    # noqa: E402
import shutil                                                  # noqa: E402
fits4 = os.path.join(tmp, "fits4")
os.makedirs(fits4)
for s in stems:
    b = os.path.join(fits4, os.path.basename(s))
    shutil.copy(s + ".json", b + ".json")
    with np.load(s + "_draws.npz") as z, h5py.File(b + "_post.h5", "w") as f4:
        PS.write_store_h5(f4.create_group(PS.H5_GROUP), {k: z[k] for k in z.files},
                          float(z["logZ"]), float(z["logZ_err"]))
out4 = os.path.join(tmp, "t4.csv")
RW.main([fits4, "--prior", os.path.join(PRIORS, "priors_tophat.toml"), "--out-csv", out4])
tab4 = list(csv.DictReader(open(out4)))
sd4 = os.path.join(tmp, "run4", "shards")
os.makedirs(sd4)
tarp4, idxp4 = SH.paths(sd4, SH.shard_name(1, 3))
SH.append(tarp4, idxp4, [(os.path.basename(s), {"state": "DONE", "spectra": False, "prior": "production",
                                                "logZ": -50.0},
                          [(suf, os.path.join(fits4, os.path.basename(s)) + suf)
                           for suf in (".json", "_post.h5")]) for s in stems], job="t")
RW.main([sd4, "--prior", os.path.join(PRIORS, "priors_tophat.toml"), "--out-csv", out4])
tab4s = list(csv.DictReader(open(out4)))
key = lambda tb: [(r["stem"], r["ess"], r["refit"], r["z50"], r["dlogZ"]) for r in tb]
check("6i the store read from the _post.h5 (format 4; folder and shard): the same table",
      key(tab4) == key(tab) and key(tab4s) == key(tab))

print(f"({time.time() - T0:.0f} s)")
print("RESULT: " + ("PASS" if not FAILS else "FAIL"))
sys.exit(1 if FAILS else 0)
