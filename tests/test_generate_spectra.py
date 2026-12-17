"""Checks generate_spectra.py outputs (per-galaxy *_post.h5 after the spectra step):

 1. spectra: recomputed with UNPATCHED E-FSPS (no fast emission lines) from the same draws
    (posterior_store.read_draws), each at its own z, and rebinned here onto the observed-frame
    grid another way (every library pixel's cell against every bin it overlaps, in frequency),
    the best-fit spectrum and every spectrum percentile agree to the stored rounding (0.1%);
    1c: the stored best fit keeps the flux of the unbinned spectrum over the grid's range;
 2. rest-frame magnitudes of the best fit (rest_*_map) == sedpy.observate.getSED on the
    full-resolution best-fit spectrum (unpatched E-FSPS, rest-frame library grid), deredshifted
    as postprocess_parrot.py does (run in --sedpy-python, the env the dynesty pipeline used), to
    1 mmag; 2b: sedpy on the stored (binned) best-fit spectrum gives every rest-frame band to
    --max-binned-mag of sedpy on the full-resolution one (what a user's own synthetic
    photometry from the stored spectra loses to the binning);
 3. rest-frame percentiles == np.percentile of draws/rest_mags (and the colours), to the
    magnitudes' rounding (0.0005 mag);
 4. SpecModel vs network photometry (phot_check) within --max-offset mag (the network's own
    error; STATUS.md §4, "Spectra fainter than the network"): reported, and a FAIL only beyond
    the threshold;
 5. restartability: a second run skips the file; a run killed mid-galaxy leaves the file intact
    and no temporary file once the next run starts;
 6. plain storage: the wavelength grid is not stored per galaxy, only its sha1, which names the
    observed-frame grid of the data file generate_spectra uses (6a); spectra and rest-frame magnitudes are
    float32 that h5py reads as they are, the spectra rounded to ROUND_BITS mantissa bits (the bits below are zero), the
    spectrum percentiles' attrs percents = SPEC_PERCENTS; after a redo (5), every object and
    attribute that is not a spectra product is as it was (the file is copied object by object).

    python tests/test_generate_spectra.py --libdir SLIM_LIB --dir DIR [--sedpy-python /opt/anaconda3/envs/prosp/bin/python]
Ends RESULT: PASS or RESULT: FAIL.
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the repository root
import h5py                                                     # noqa: E402
from minerva_nss.products import generate_spectra as SN   # noqa: E402
from minerva_nss.products.posterior_store import read_draws   # noqa: E402
from minerva_nss.utils import spectrum_wavelength, wavelength_sha1   # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--libdir", required=True)
p.add_argument("--dir", required=True)
p.add_argument("--sedpy-python", default="/opt/anaconda3/envs/prosp/bin/python")
p.add_argument("--max-offset", type=float, default=0.1)
p.add_argument("--max-binned-mag", type=float, default=2e-3,
               help="check 2b: largest mag difference allowed from binning the stored spectra")
p.add_argument("--skip-restart", action="store_true")
p.add_argument("--priors", default=None,
               help="prior file for _post.h5 files made before prior files (no stored prior)")
args = p.parse_args()
fails = []


def rebin_overlap(f, cell_edges, z, edges):
    """f (n_pix,) per library cell (rest-frame cell_edges, A) at redshift z -> the frequency-
    weighted mean over each observed bin (edges, A): every (cell, bin) overlap, in 1/A."""
    E = 1.0 / edges[::-1]                                       # bin edges in frequency, rising
    c_lo, c_hi = 1.0 / (cell_edges[1:] * (1 + z)), 1.0 / (cell_edges[:-1] * (1 + z))
    nb = E.size - 1
    m0 = np.clip(np.searchsorted(E, c_lo, side="right") - 1, 0, nb)   # first bin a cell touches
    m1 = np.clip(np.searchsorted(E, c_hi, side="left") - 1, -1, nb - 1)   # last
    n = np.maximum(m1 - m0 + 1, 0)
    j = np.repeat(np.arange(f.size), n)
    m = np.repeat(m0, n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
    ov = np.clip(np.minimum(E[m + 1], c_hi[j]) - np.maximum(E[m], c_lo[j]), 0, None)
    mean = np.bincount(m, weights=ov * f[j].astype(float), minlength=nb) / np.diff(E)
    return mean[::-1]                                           # back to rising wavelength


def check(name, ok, detail):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    if not ok:
        fails.append(name)


files = sorted(glob.glob(os.path.join(args.dir, "*_post.h5")))
# E-FSPS exactly as it is, with the fixed values of the fits' own prior
ref = SN.Spectra(args.libdir, SN.fit_fixed(files[0], args.priors), fast_lines=False)
for path in files:
    fx = SN.fit_fixed(path, args.priors)
    check(f"0 {os.path.basename(path)}: SpecModel's fixed values = the fit's prior's", fx == ref.fixed,
          f"{fx}")
SED = """
import sys, json, numpy as np
from sedpy import observate
d = np.load(sys.argv[1])
fl = observate.load_filters(json.loads(sys.argv[2]))
print(json.dumps(observate.getSED(d["wave"], d["flam"], filterlist=fl).tolist()))
"""
for path in files:
    with h5py.File(path, "r") as f:
        print(f"[{os.path.basename(path)}] z_ml {f['bestfit'].attrs['zred']:.3f}; {f.attrs['spectra'][:60]}")
        P = f.attrs["percents"][()]
        PS_ = f["spectra/percentiles"].attrs["percents"][()]
        names = [n for n in ref.free]
        dr = read_draws(f)
        vals = {n: np.asarray(dr[n], float) for n in names}
        lm = np.asarray(dr["logmass"], float)
        bn = json.loads(f["bestfit"].attrs["names"])
        bt = f["bestfit/theta"][()]
        best = {n: np.array([bt[bn.index(n)]]) if n in bn else np.array([vals["zred"][0]]) for n in names}
        bands = [x.decode() if isinstance(x, bytes) else str(x) for x in f["obs/bands"][()]]
        mu = float(f["obs"].attrs["mu"])
        s_best, s_perc = f["spectra/bestfit"][()], f["spectra/percentiles"][()]
        rest_mags = f["draws/rest_mags"][()]
        stored = {k: f[f"percentiles/{k}"][()] for k in ("rest_UVJugi", "rest_UVJugi_colors", "rest_gz",
                                                          "rest_gz_colors", "rest_NUVrJ", "rest_NUVrJ_colors")}
        maps = {k: f[f"percentiles/{k}_map"][()] for k in stored}
        g = f["spectra"]
        pc_med, pc_sig = g.attrs["phot_check_median"], g.attrs["phot_check_sigma"]
        sha, has_grid = str(g.attrs["wavelength_sha1"]), "wavelength_rest" in g
        plain = {k: (f[k].dtype, f[k][()]) for k in ("spectra/percentiles", "spectra/bestfit", "draws/rest_mags")}
    wave = spectrum_wavelength(sha)
    check("6a the grid is not stored per galaxy; its sha1 names the binned grid, in the data folder",
          not has_grid and sha == ref.grid_sha1 and np.array_equal(wave, ref.grid_wave)
          and wave.size == s_best.size, f"sha1 {sha[:12]}, {wave.size} bins")
    # 6. plain float32, rounded
    low = lambda a, bits: int(np.max(a.view(np.uint32)[np.isfinite(a)] & np.uint32((1 << (23 - bits)) - 1)))
    check("6 float32 throughout; spectra rounded to ROUND_BITS bits; rest mags too; percents attr",
          all(dt == np.float32 for dt, _ in plain.values())
          and low(plain["spectra/percentiles"][1], SN.ROUND_BITS["spectra"]) == 0
          and low(plain["spectra/bestfit"][1], SN.ROUND_BITS["spectra"]) == 0
          and low(plain["draws/rest_mags"][1], SN.ROUND_BITS["rest_mags"]) == 0
          and np.array_equal(PS_, SN.SPEC_PERCENTS), f"percents {PS_}")
    tol_spec = 2.0 ** -(SN.ROUND_BITS["spectra"] + 1) + 1e-4      # the rounding + float32 arithmetic
    # 1. unpatched E-FSPS
    allv = {n: np.concatenate([vals[n], best[n]]) for n in names}
    spec, _ = ref.predict(allv, bands)
    scale = 10.0 ** (np.concatenate([lm, [float(bt[bn.index('logmass')])]]) - 10.0) * mu
    so = spec * scale[:, None].astype(np.float32)
    K = len(lm)
    full_best = so[K].astype(float)
    so = np.stack([rebin_overlap(so[i], ref.cell_edges, allv["zred"][i], ref.grid_edges)
                   for i in range(so.shape[0])]).astype(np.float32)
    sig = so[K] > 1e-6 * so[K].max()
    e1 = np.max(np.abs(so[K][sig] - s_best[sig]) / np.abs(s_best[sig]))
    pref = np.percentile(so[:K], PS_, axis=0).T
    sigp = pref > 1e-6 * pref.max()
    e2 = np.max(np.abs(pref[sigp] - s_perc[sigp]) / np.abs(pref[sigp]))
    check("1a best-fit spectrum = unpatched E-FSPS", e1 < tol_spec,
          f"max rel diff {e1:.1e} (pixels above 1e-6 of max; limit {tol_spec:.1e})")
    check("1b spectrum percentiles = unpatched E-FSPS", e2 < tol_spec, f"max rel diff {e2:.1e}")
    zb = float(allv["zred"][K])
    ce = ref.cell_edges * (1 + zb)
    inside = (ce[:-1] >= ref.grid_edges[0]) & (ce[1:] <= ref.grid_edges[-1])
    f_cells = np.sum(full_best[inside] * np.abs(np.diff(1.0 / ce))[inside])
    lo_b = np.searchsorted(ref.grid_edges, ce[:-1][inside][0])       # bins over the same range
    hi_b = np.searchsorted(ref.grid_edges, ce[1:][inside][-1])
    f_bins = np.sum(s_best.astype(float)[lo_b:hi_b] * np.abs(np.diff(1.0 / ref.grid_edges))[lo_b:hi_b])
    check("1c the stored best fit keeps the unbinned spectrum's flux over the grid's range",
          abs(f_bins / f_cells - 1) < 2e-3, f"ratio {f_bins / f_cells:.5f}")
    # 2. sedpy on the best-fit spectrum (postprocess_parrot's deredshift): full resolution, binned
    z = float(allv["zred"][K])

    def sedpy_mags(wave_rest, fnu_obs):
        flam_rest = fnu_obs * SN.AB_FNU * SN.C_AA / (wave_rest ** 2 * (1.0 + z))
        with tempfile.TemporaryDirectory() as td:
            np.savez(os.path.join(td, "s.npz"), wave=wave_rest, flam=flam_rest)
            out = subprocess.run([args.sedpy_python, "-c", SED, os.path.join(td, "s.npz"),
                                  json.dumps(SN.REST_FILTERS)], capture_output=True, text=True)
        return np.array(json.loads(out.stdout.strip().splitlines()[-1]))

    sed_full = sedpy_mags(np.asarray(ref.wave, float), full_best)
    sed_bin = sedpy_mags(wave / (1.0 + z), s_best.astype(float))      # the stored grid deredshifted
    sel = lambda a: np.concatenate([a[:6], a[6:8], [a[8], a[9]]])
    mine = np.concatenate([maps["rest_UVJugi"], maps["rest_gz"], [maps["rest_NUVrJ"][0], maps["rest_NUVrJ"][1]]])
    e3 = np.max(np.abs(mine - sel(sed_full)))
    col = maps["rest_UVJugi_colors"]
    check("2 rest-frame mags of the best fit = sedpy getSED on the full-resolution spectrum", e3 < 1e-3,
          f"max |diff| {e3:.1e} mag; U-V {col[0]:.3f}, V-J {col[1]:.3f}")
    db = np.abs(sed_bin - sed_full)
    worst = int(np.argmax(db))
    check("2b sedpy on the stored spectrum = sedpy at full resolution", db[worst] < args.max_binned_mag,
          f"max |diff| {db[worst] * 1e3:.2f} mmag ({SN.REST_FILTERS[worst]}; limit "
          f"{args.max_binned_mag * 1e3:.1f} mmag)")
    # 3. percentiles of the draws' rest mags
    rp = SN._rest_products(rest_mags.astype(float))
    e4 = max(np.max(np.abs(np.atleast_1d(np.percentile(v, P, axis=0).T) - np.atleast_1d(stored[k])))
             for k, v in rp.items())
    check("3 rest-frame percentiles = np.percentile of the draws", e4 < 6e-4, f"max |diff| {e4:.1e} mag")
    check("4 SpecModel vs network photometry", abs(pc_med) < args.max_offset,
          f"median {pc_med:+.3f} mag, sigma {pc_sig:.3f} (threshold {args.max_offset})")

# 5. restartability, on a copy
if not args.skip_restart:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([HERE] + [x for x in [env.get("PYTHONPATH")] if x])
    with tempfile.TemporaryDirectory() as td:
        src = files[0]
        cp = os.path.join(td, os.path.basename(src))
        shutil.copy2(src, cp)
        cmd = [sys.executable, "-u", "-m", "minerva_nss.products.generate_spectra",
               "--libdir", args.libdir, "--files", cp] \
            + (["--priors", args.priors] if args.priors else [])
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        check("5a second run skips a finished file", "nothing to do" in r.stdout or " 1 already" in r.stdout,
              r.stdout.strip().splitlines()[-1])
        h0 = hashlib.md5(open(cp, "rb").read()).hexdigest()
        for when in ("computing", "writing"):
            # kill (a) while the galaxy is being computed, (b) the moment its temporary copy exists
            proc = subprocess.Popen(cmd + ["--redo"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, env=env)
            t0 = time.time()
            while time.time() - t0 < 300:
                if when == "computing" and time.time() - t0 > 12:          # after start-up, mid-galaxy
                    break
                if when == "writing" and glob.glob(cp + ".spectra_tmp.*"):
                    break
                time.sleep(0.01)
            proc.send_signal(signal.SIGKILL)
            proc.wait()
            h1 = hashlib.md5(open(cp, "rb").read()).hexdigest()
            try:
                with h5py.File(cp, "r") as f:
                    complete = str(f.attrs.get("spectra", "")).startswith(SN.DONE) and "spectra/bestfit" in f
            except Exception as e:
                complete = False
            state = "untouched" if h1 == h0 else ("replaced by a complete new file" if complete else "CORRUPT")
            check(f"5b killed while {when}: file untouched or complete", h1 == h0 or complete,
                  f"{state}; temporary copies left: {len(glob.glob(cp + '.spectra_tmp.*'))}")
            h0 = h1
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        check("5c next run removes the stale temporary copy", not glob.glob(cp + ".spectra_tmp.*"),
              r.stdout.strip().splitlines()[-1])
        subprocess.run(cmd + ["--redo"], capture_output=True, text=True, env=env)

        def others(path):
            out = {}
            with h5py.File(path, "r") as h:
                out.update({f"@{k}": str(v) for k, v in h.attrs.items() if k not in ("spectra",)})

                def visit(n, o):
                    if not SN._is_spectra_part(n):
                        v = o[()] if isinstance(o, h5py.Dataset) else None
                        out[n] = (None if v is None else repr(v.tolist()) if v.dtype == object else v.tobytes(),
                                  {k: str(v) for k, v in o.attrs.items()})
                h.visititems(visit)
            return out
        a_, b_ = others(src), others(cp)
        check("6b after a redo, everything but the spectra products is unchanged", a_ == b_,
              f"{len(a_)} objects and attributes; differing: {sorted(k for k in a_ if a_[k] != b_.get(k))[:5]}")
print(f"RESULT: {'PASS' if not fails else 'FAIL ' + ', '.join(fails)}")
