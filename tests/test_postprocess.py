"""Checks postprocess.py outputs (format 4) against independent reference computations, from
the fit's own full sample file. For each <stem>_post.h5 next to <stem>.npz and <stem>.json:

 1. posterior/loglike (each stored row's) == efsps-photfit FitModel.loglike of the row (exact
    code path of the fit's likelihood, run separately; float32 storage);
 2. best fit: the kept sample with the largest FitModel.loglike, and chi2 recomputed from
    scratch (observed error, 5% floor, emulator error);
 3. parameter percentiles: the 50th equals the fit summary's median; 15.9/84.1 equal
    efsps_photfit.fit.weighted_quantiles (float32 storage);
 4. stellar mass, mwa, SFR10, SFR100, sSFR100 of the stored rows == efsps_photfit.fit.
    derived_quantities (to the 16-bit storage step);
 5. SFR over 10, 30, 100 Myr of the draws against a brute-force integral of the step SFH; the
    per-bin SFRs (postprocess.sfh_bins_from_chains) integrate back to the formed mass and their
    bin edges == efsps agebins_batch(z);
 6. SFH(t) percentiles == postprocess_parrot's own stepInterp algorithm (copied below) on the
    full weighted posterior; the cumulative formed-mass history (Msun and fraction) == an
    independent piecewise-linear interpolation of the cumulative bin masses, non-increasing
    with lookback time;
 7. model-flux percentiles == weighted quantiles of FitModel.model_fluxes;
 8. draws (posterior_store.read_draws) vs the weighted posterior: medians agree within 4 Monte
    Carlo sigma;
 9. observed photometry and the valid mask match the catalogue; fixed-z fits store z;
10. provenance: the code version is known;
11. the stored posterior in the file == posterior_store.build_store of the full samples at the
    fit's seed (what run_fits.py builds), and draws/rows == its equal_weight_rows;
12. regeneration (postprocess.regenerate) from the file alone: the posterior, the draws' rows,
    the derived columns and the spectra unchanged; products_from "stored posterior"; the
    16th/50th/84th percentiles within the stored posterior's own noise of the full posterior's;
    regenerating the regenerated file changes no number.

    python tests/test_postprocess.py --catalog CAT --id ID --stem RUN/ID_TAG [--priors FILE]
Ends RESULT: PASS or RESULT: FAIL.
"""
import argparse
import json
import os
import sys
import tempfile

import numpy as np

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.environ.get("EFSPS_PARENT", "/Users/wren/Projects/MINERVA/efsps-photfit"))
import h5py                                                    # noqa: E402
from efsps_photfit.fit import weighted_quantiles, derived_quantities   # noqa: E402
from efsps_photfit.survival import SurvivingFraction           # noqa: E402
from efsps_photfit.sfh import agebins_batch                    # noqa: E402
from minerva_nss.fit.read_photometry import read_photometry   # noqa: E402
from minerva_nss.products.postprocess import fit_bands   # noqa: E402
from minerva_nss.fit.build_model import build                 # noqa: E402
from minerva_nss.products import posterior_store as PS        # noqa: E402
from minerva_nss.products import postprocess as PP            # noqa: E402
from minerva_nss.utils import store_log_columns               # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--catalog", required=True)
p.add_argument("--id", required=True)
p.add_argument("--stem", required=True)
p.add_argument("--priors", default=None,
               help="prior file for fits that store none (made before 2026-11-23); default: the "
                    "prior stored in the fit's json")
args = p.parse_args()

fails = []


def check(name, ok, detail):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        fails.append(name)


from minerva_nss.priors import read_prior_file   # noqa: E402
summ = json.load(open(args.stem + ".json"))
band_set, bands = fit_bands(args.catalog, summ.get("photometry") or {})   # the fit's own bands
phot = read_photometry(args.catalog, [args.id], band_set=band_set, bands=bands)[0]
cfg = read_prior_file.prior_file_for_fit(summ, args.priors, what=args.stem + ".json",   # the fit's own prior
                                catalog=args.catalog, gid=args.id)
model = build(phot, priors=cfg)
fix_z = cfg.fixed.get("zred")                                   # a fixed-redshift fit
d = np.load(args.stem + ".npz")
f = h5py.File(args.stem + "_post.h5", "r")
theta_all, w_all = d["theta"], d["w"] / d["w"].sum()
keep = w_all > 1e-8 * w_all.max()
theta, w = theta_all[keep], w_all[keep] / w_all[keep].sum()
kept_idx = np.flatnonzero(keep)
P = f.attrs["percents"]
store = PS.load_draws(f)                                    # the stored posterior, decoded
rows = f["draws/rows"][:].astype(int)
draws = PS.read_draws(f)
th_draw = store.values[rows]                                # the draws' parameters
z_str = f"z_spec {f.attrs['z_spec']:.3f}" if np.isfinite(f.attrs["z_spec"]) else "no z_spec"
print(f"[{args.id}] {z_str}; {theta.shape[0]} kept samples; fixed z {fix_z}")
check("summary marks postprocess ok", "error" not in summ.get("postprocess", {}),
      str(summ.get("postprocess", {}).get("error", "no error")))
check("format 4", int(f.attrs["format_version"]) == 4 and f.attrs["products_from"] == "full posterior",
      f"{f.attrs['format_version']}, {f.attrs['products_from']}")

# 1. loglike of the stored rows
ll_ref = model.loglike(store.values)
dl = np.max(np.abs(store.column("loglike") - ll_ref) / np.maximum(1.0, np.abs(ll_ref)))
check("1 stored rows' loglike = FitModel.loglike (float32)", dl < 2e-7, f"max rel diff {dl:.2e}")

# 2. best fit
ll_all = model.loglike(theta)
ib = int(np.argmax(ll_all))
b = f["bestfit"]
check("2a best fit = max loglike sample", np.array_equal(b["theta"][:], theta[ib])
      and abs(b.attrs["loglike"] - ll_all[ib]) < 1e-9,
      f"loglike {b.attrs['loglike']:.4f} vs {ll_all[ib]:.4f}")
fm, sig, _ = model.model_fluxes(theta[ib][None])
v = model.valid
var = phot.err[v] ** 2 + (0.05 * phot.flux[v]) ** 2 + sig[0, v] ** 2
chi2 = np.sum((phot.flux[v] - fm[0, v]) ** 2 / var)
check("2b chi2 from scratch", abs(chi2 - b.attrs["chi2"]) < 1e-8 * max(1.0, chi2),
      f"{b.attrs['chi2']:.4f} vs {chi2:.4f}; nbands {b.attrs['nbands']} vs {int(v.sum())}")

# 3. percentiles
worst50, worst, tied = 0.0, 0.0, []
for i, n in enumerate(model.free):
    pp = f[f"percentiles/{n}"][:]
    worst50 = max(worst50, abs(pp[3] - summ["percentiles"][n][1]) / max(1.0, abs(pp[3])))
    if np.unique(theta[:, i]).size < theta.shape[0]:
        tied.append(n)        # repeated values (e.g. at a bound): the two codes order ties differently
        continue
    ref = weighted_quantiles(theta[:, i], w, (0.001, 0.023, 0.159, 0.841, 0.977, 0.999))
    worst = max(worst, np.max(np.abs(pp[[0, 1, 2, 4, 5, 6]] - ref) / np.maximum(1.0, np.abs(ref))))
check("3a medians = fit summary medians (float32)", worst50 < 2e-7, f"max rel diff {worst50:.1e}")
check("3b other percentiles = efsps weighted_quantiles (float32)", worst < 2e-7,
      f"max rel diff {worst:.1e}; parameters with repeated values left out: {tied}")
for ln, lin in (("log_fagn", "fagn"), ("log_agn_tau", "agn_tau"), ("log_duste_gamma", "duste_gamma")):
    ref = weighted_quantiles(np.log10(theta[:, model.col[lin]]), w, (0.5,))[0]
    check(f"3c {ln} median", abs(f[f'percentiles/{ln}'][3] - ref) < 2e-7 * max(1.0, abs(ref)),
          f"{f[f'percentiles/{ln}'][3]:.5f} vs {ref:.5f}")
if fix_z is not None:
    check("9b fixed z stored", np.allclose(f["percentiles/zred"][:], fix_z)
          and np.allclose(draws["zred"], fix_z), f"{f['percentiles/zred'][3]}")

# 4. derived quantities of the stored rows vs efsps-photfit, to half a 16-bit step of each column
from minerva_nss.products.postprocess import SURV_TABLE   # noqa: E402
der = derived_quantities(model, store.values, SurvivingFraction(SURV_TABLE))
pairs = [("stellar_mass", store.column("stellar_mass"), der["logmstar_surviving"]),
         ("log mwa", np.log10(store.column("mwa")), np.log10(der["mwa_gyr"])),
         ("log sfr10", np.log10(store.column("sfr_10myr")), der["logsfr10"]),
         ("log sfr100", np.log10(store.column("sfr_100myr")), der["logsfr100"]),
         ("log ssfr100", np.log10(store.column("ssfr_100myr")), der["logssfr100"])]
for n, a, r in pairs:
    ok = np.isfinite(r)
    step = (r[ok].max() - r[ok].min()) / PS.QMAX
    e = np.max(np.abs(a[ok] - r[ok])) / step
    check(f"4 {n} = efsps derived_quantities", e <= 1.01, f"max |diff| {e:.2f} storage steps")

# 5. SFRs by brute force; mass conservation (per-bin SFRs rebuilt from the draws, as a reader does)
sb, ab = PP.sfh_bins_from_chains(np.stack([draws["zred"], draws["total_mass"]] +
                                          [draws[f"logsfr_ratios_{i}"] for i in range(1, 10)], axis=1),
                                 ["zred", "total_mass"] + [f"logsfr_ratios_{i}" for i in range(1, 10)])
z = draws["zred"]
t0, t1 = 10 ** ab[..., 0], 10 ** ab[..., 1]
mform = (sb * (t1 - t0)).sum(axis=1)
e = np.max(np.abs(np.log10(mform) - draws["total_mass"]))
check("5a per-bin SFRs integrate to the formed mass", e < 1e-6, f"max |dlog M| {e:.1e}")
e = np.max(np.abs(ab - agebins_batch(z)))
check("5c bin edges = efsps agebins_batch(z)", e < 1e-12, f"max |diff| {e:.1e} dex")
for k, T in enumerate((1e7, 3e7, 1e8)):
    tt = (np.arange(200000) + 0.5) * (T / 200000)          # midpoints on [0, T]
    sel = np.arange(0, rows.size, 50)
    brute = np.array([sb[r][np.clip(np.searchsorted(t1[r], tt, side="right"), 0, 9)].mean()
                      for r in sel])
    ours = draws["sfr"][sel, k].astype(float)
    e = np.max(np.abs(np.log10(ours) - np.log10(np.maximum(brute, 1e-300))))
    check(f"5b SFR over {T / 1e6:.0f} Myr vs brute force", e < 3e-4, f"max |dlog SFR| {e:.1e} dex "
          "(16-bit storage)")


# 6. SFH(t) percentiles vs postprocess_parrot's algorithm
def stepInterp(ab, val, ts):                                 # postprocess_parrot.stepInterp
    newval = np.zeros_like(ts) + np.nan
    for i in range(0, len(ab)):
        newval[(ts >= ab[i, 0]) & (ts < ab[i, 1])] = val[i]
    newval[-1] = 0
    return newval


vk = model.values(theta)
zk = np.broadcast_to(np.asarray(vk["zred"], float), (theta.shape[0],))
abk = 10 ** agebins_batch(zk)
from minerva_nss.products.postprocess import sfh_quantities   # noqa: E402
qk = sfh_quantities(vk, theta.shape[0])
grid = f["sfh_grid"][:]
check("6a grid end = oldest edge", np.isclose(np.log10(grid[-1]), np.log10(abk[..., 1].max()), atol=1e-12)
      and np.isclose(grid[0], 10.0), f"agebins_max {f['sfh_grid'].attrs['agebins_max']:.4f}")
old = np.array([stepInterp(abk[r], qk["sfr_bins"][r], grid) for r in range(theta.shape[0])])
old[np.isnan(old)] = 0
ref = np.array([weighted_quantiles(old[:, j], w, P / 100.0) for j in range(grid.size)])
e = np.max(np.abs(f["percentiles/sfh"][:] - ref) / np.maximum(np.abs(ref), 1e-30))
check("6b SFH(t) percentiles = postprocess_parrot stepInterp", e < 2e-7, f"max rel diff {e:.1e}")

# 6d. cumulative formed mass, independently: piecewise linear in t between bin edges
mass_k = qk["sfr_bins"] * (abk[..., 1] - abk[..., 0])
edges = np.concatenate([abk[:, :1, 0], abk[..., 1]], axis=1)           # (N, 11) yr
mcum_edges = np.concatenate([mass_k[:, ::-1].cumsum(axis=1)[:, ::-1], np.zeros((len(w), 1))],
                            axis=1)                                     # mass older than each edge
ref_abs = np.array([np.interp(grid, edges[r], mcum_edges[r], left=mcum_edges[r, 0], right=0.0)
                    for r in range(len(w))])
ref_frac = ref_abs / mcum_edges[:, :1]
for key, ref_s in (("mformed_cum", ref_abs), ("mformed_cum_frac", ref_frac)):
    refp = np.array([weighted_quantiles(ref_s[:, j], w, P / 100.0) for j in range(grid.size)])
    got = f[f"percentiles/{key}"][:]
    e = np.max(np.abs(got - refp) / np.maximum(np.abs(refp), 1e-30 if key == "mformed_cum" else 1e-6))
    med = got[:, 3]
    # weighted percentiles are interpolated, so the median may rise by rounding-size steps
    rise = float(np.max(np.diff(med)) / med.max())
    mono = rise <= 1e-4
    check(f"6d {key} = piecewise-linear reference", e < 2e-7,
          f"max rel diff {e:.1e}; largest rise of the median with t / its maximum: {max(rise, 0.0):.1e} (limit 1e-4); last point {got[-1, 3]:.1e}")
    if not mono:
        fails.append(f"6d {key} monotonic")
fr = f["percentiles/mformed_cum_frac"][:]
check("6e fraction in [0, 1], ~1 at 10 yr", fr.min() >= 0 and fr.max() <= 1 + 2e-7 and fr[0, 3] > 0.99,
      f"median at 10 yr {fr[0, 3]:.6f}")

# 7. model-flux percentiles
fm_all = model.model_fluxes(theta)[0]
ref = np.array([weighted_quantiles(fm_all[:, j], w, P / 100.0) for j in range(fm_all.shape[1])])
e = np.max(np.abs(f["model_flux_percentiles"][:] - ref) / np.abs(ref))
check("7 model-flux percentiles", e < 2e-7, f"max rel diff {e:.1e}")

# 8. draws vs weighted posterior
for n in ("zred", "logmass", "stellar_mass", "dust2"):
    a, ref = draws[n], f[f"percentiles/{n}"][:].astype(float)
    half = 0.5 * (ref[4] - ref[2])
    mc = 1.2533 * max(half, 1e-12) / np.sqrt(a.size)
    dm = abs(np.median(a) - ref[3])
    check(f"8 draws median {n}", dm < 4 * mc + 1e-6, f"|diff| {dm:.4f}, 4 MC sigma {4 * mc:.4f}")

# 9. observed photometry
o = f["obs"]
same = (np.array([x.decode() if isinstance(x, bytes) else x for x in o["bands"][:]]) == np.array(phot.bands)).all()
vv = o["valid"][:].astype(bool)
check("9a obs bands, flux, valid", same and (vv == model.valid).all()
      and np.allclose(o["flux"][:][vv], phot.flux[vv], rtol=0, atol=0),
      f"{int(vv.sum())}/{vv.size} valid")

# 10. provenance (provenance.py): the file says which code made it, never "unknown"
fa = f["fit"].attrs
pp = json.loads(fa["postprocess_provenance"]) if "postprocess_provenance" in fa else {}
code = json.loads(fa["summary_json"]).get("postprocess_code", {})
check("10 provenance attrs, code version known", "provenance" in fa and bool(pp)
      and not str(pp.get("nss_commit", "unknown")).startswith("unknown")
      and not str(code.get("git", "unknown")).startswith("unknown"),
      f"nss {pp.get('nss_commit')} ({pp.get('nss_source')}, dirty {pp.get('nss_dirty')})")

# 11. the stored posterior is what run_fits.py builds from the same samples
di = summ.get("draws") or {}
ref_store = PS.build_store(d["theta"], d["w"], d["logl"], model.free, di.get("n", PS.DEFAULT_N),
                           di.get("beta", PS.DEFAULT_BETA), int(summ["settings"]["seed"]),
                           log_columns=store_log_columns(cfg, model.free))
got_store = PS.store_arrays_h5(f[PS.H5_GROUP])
same = all(np.array_equal(np.asarray(ref_store[k]), np.asarray(got_store[k])) for k in ref_store
           if k != "format")
rows_ref = PS.load_draws(dict(ref_store)).equal_weight_rows(PP.N_DRAWS, [int(summ["settings"]["seed"]),
                                                                          PP.DRAWS_SEED_OFFSET])
check("11 stored posterior = build_store of the full samples; draws/rows = its equal_weight_rows",
      same and np.array_equal(rows_ref, rows), f"{len(store)} rows, own ESS {store.ess():.0f}")

# 12. regeneration from the file alone
f.close()
with tempfile.TemporaryDirectory() as td:
    r1 = os.path.join(td, "regen_post.h5")
    r2 = os.path.join(td, "regen2_post.h5")
    PP.regenerate(args.stem + "_post.h5", r1)
    PP.regenerate(r1, r2)
    with h5py.File(args.stem + "_post.h5", "r") as a, h5py.File(r1, "r") as g, h5py.File(r2, "r") as g2:
        keep_same = all(np.array_equal(a[f"posterior/{k}"][()], g[f"posterior/{k}"][()]) for k in a["posterior"])
        keep_same &= np.array_equal(a["draws/rows"][()], g["draws/rows"][()])
        if "spectra" in a:
            keep_same &= "spectra" in g and np.array_equal(a["spectra/percentiles"][()], g["spectra/percentiles"][()])
        check("12a regenerated: posterior, derived columns, draws (and spectra) unchanged; marked",
              bool(keep_same) and g.attrs["products_from"] == "stored posterior",
              f"products_from {g.attrs['products_from']!r}")
        dev = []
        for n in model.free:
            x, y = a[f"percentiles/{n}"][()], g[f"percentiles/{n}"][()]
            wd = x[4] - x[2]
            if wd > 0:
                dev.append(np.abs(y[[2, 3, 4]] - x[[2, 3, 4]]) / wd)
        dev = np.concatenate(dev)
        # the stored posterior's own noise (7 fits across z): median 0.6-0.9% of the 16-84 width,
        # at most 13%
        check("12b regenerated 16/50/84th within the stored posterior's noise of the full posterior's",
              np.median(dev) < 0.02 and dev.max() < 0.25,
              f"median {100 * np.median(dev):.2f}%, max {100 * dev.max():.1f}% of the 16-84 width")
        idem = all(np.array_equal(g[f"percentiles/{k}"][()], g2[f"percentiles/{k}"][()]) for k in g["percentiles"])
        idem &= np.array_equal(g["model_flux_percentiles"][()], g2["model_flux_percentiles"][()])
        check("12c regenerating the regenerated file changes no number", bool(idem), "")

print(f"RESULT: {'PASS' if not fails else 'FAIL ' + ', '.join(fails)}")
