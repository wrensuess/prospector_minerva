"""Spectra and rest-frame colours for NSS fits, added to their per-galaxy files
(<id>_<tag>_post.h5, postprocess.py). ONE process builds E-FSPS SpecModel once and loops
over many galaxies: run it as the last step of each Blanca job (tasklist_layout.sbatch), not
inside each fit, so SpecModel's ~1-2 GB is paid once per node instead of once per fit.

Restartable: a galaxy whose file already has spectra (attrs["spectra"] starts with "computed")
is skipped; each file is rewritten through a temporary copy and os.replace, so a job killed
mid-write (preemptable queue) leaves the old file intact, and the requeued job redoes only
the galaxies still missing. make_catalog.py lists any galaxy without spectra; run this
script on that list to catch up (any node, preemptable or not).

Model: E-FSPS SpecModel with the stellar library the w256 photometric emulator was trained on
(c3k_hr-mist-afe, E-FSPS commit cc1b132), configured like the emulator's inputs: every
emulator input free except those the FIT's prior fixes, at the fit's values (read from the
prior stored with the fit, read_prior_file.prior_file_for_fit; production: afe 0, gas_logno 0,
gas_logco 0, eline_sigma 100 km/s). One process serves galaxies with the same fixed values
(normally all of a run); a galaxy whose prior fixes other values is refused (FAILED) and needs
its own process. Fits made before prior files existed store no prior and need --priors FILE.
Kriek & Conroy dust (dust_type 4), dust emission, nebular emission, AGN torus (fagn
normalisation), IGM. Luminosity distances: COSMO (WMAP9, E-FSPS's default when the training
set was made). This setup reproduces the training spectra to <= 0.002 mag, so the ~0.02-0.04
mag left between SpecModel and the network (phot_check_dmag) is the network's own error.
Spectra are computed at the network's reference mass (10^10 Msun formed) and scaled by
10^(logmass - 10) x mu per draw, as the photometric model is.

Products, per galaxy, from its 1,000 equal-weight draws (posterior_store.read_draws: rows of the
stored posterior; a spectrum is computed once per distinct row) and its best fit. Every array is
plain float32, readable with h5py alone; the spectra and magnitudes are rounded (fewer mantissa
bits, ROUND_BITS) so that gzip compresses them:
  spectra attrs wavelength_sha1      the observed-frame wavelength grid (A): bins at R 1000 from
                                     0.1 to 30 um, R 100 to 1 cm, from
                                     minerva_nss/data/spectrum_wavelength_<SPECTRUM_GRID>.npz
                                     (make_inputs/make_spectrum_wavelength.py); not stored per
                                     galaxy: utils.spectrum_wavelength(sha1) gives it, and
                                     make_catalog.py writes it into each collected spectra file
  spectra/percentiles (n_bin, 3) f4  observed f_nu (maggies, magnified) per observed-frame bin:
                                     each draw's spectrum at its own z, averaged over each bin
                                     (weighted by frequency, so a bin keeps the flux it holds);
                                     the SPEC_PERCENTS (15.9, 50, 84.1; attrs percents) over the
                                     draws; rounded to <= 0.1% (0.001 mag)
  spectra/bestfit (n_bin,) f4        the same for the best fit, at its z (modspec_map); attrs zred
  spectra/phot_check_dmag (nb,) f4   per band, median over draws of m(SpecModel) - m(network)
                                     for the fit's own bands; attrs median / sigma over all
  draws/rest_mags (K, 10) f4         rest-frame AB mags of the draws (names in attrs), rounded to
                                     <= 0.0005 mag (below mag 64)
  percentiles/rest_UVJugi (6, 7), rest_UVJugi_colors (4, 7) [U-V, V-J, g-i, u-g],
  rest_gz (2, 7), rest_gz_colors (7,), rest_NUVrJ (3, 7), rest_NUVrJ_colors (2, 7) [NUV-r,
  r-J], and *_map for the best fit: postprocess_parrot's names, shapes and filters (sedpy
  bessell_U/V, twomass_J, synthetic_u/g/i, sdss_g0/z0/r0, galex_NUV, integrated exactly as
  sedpy does; restframe_filters_<grid>.npz, make_inputs/make_restframe_filters.py). As there:
  f_lambda deredshifted to the rest frame (lambda / (1 + z), f x (1 + z)), so the magnitudes
  include the distance and only colours are distance-free. These keep the file's 7 percentiles
  (attrs percents), from the unrounded magnitudes.
Only files of postprocess.py's format 4 or later (with the stored posterior) are processed.

    python -m minerva_nss.products.generate_spectra --libdir LIB --dir RESULTS                # every *_post.h5 below RESULTS
    python -m minerva_nss.products.generate_spectra --libdir LIB --files a_post.h5 b_post.h5
    python -m minerva_nss.products.generate_spectra --libdir LIB --list L --progress L.started   # a list of files
    # as the job script (tasklist_layout.sbatch) runs it, as "drains" inside the fits' pool: take
    # galaxies from a queue folder (one file per finished fit) until it is empty, at most --slots
    # drains computing at once (memory); --wait-pass: also wait while the pass's fits still run
    python -m minerva_nss.products.generate_spectra --libdir LIB --queue Q --slots 4 --claimed D --progress D.started [--wait-pass PASS_DIR]
    python -m minerva_nss.products.generate_spectra --make-slim FULL_LIB SLIM_LIB             # weights-only copy (~250 MB)
Environment: E-FSPS importable (EFSPS_SRC, default ../E-FSPS next to efsps-photfit) with its
dependencies (the efsps env, not the nss env); EFSPS_PARENT for efsps-photfit.
"""
import argparse
import glob
import json
import os
import pickle
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from minerva_nss.utils import (DATA_DIR, EFSPS_PARENT, add_efsps_to_path, git_commit, spectrum_wavelength,   # noqa: E402
                               SPEC_PERCENTS, unfinished_stems, wavelength_sha1, write_atomic)
from minerva_nss.provenance import code_version                                                                       # noqa: E402
add_efsps_to_path()
EFSPS_SRC = os.environ.get("EFSPS_SRC", os.path.join(os.path.dirname(os.path.abspath(EFSPS_PARENT)), "E-FSPS"))

COSMO = "WMAP9"
SWITCHES = dict(add_dust=True, add_dust_emission=True, add_neb_emission=True, add_agn=True,
                agn_norm="fagn", add_igm_absorption=True, dust_type=4)
REST_FILTERS = ["bessell_U", "bessell_V", "twomass_J", "synthetic_u", "synthetic_g", "synthetic_i",
                "sdss_g0", "sdss_z0", "galex_NUV", "sdss_r0"]
QPAH_TEMPLATE_MAX = 4.5799       # E-FSPS's q_PAH template grid ends at float32(4.58)
AB_FNU = 3.631e-20               # sedpy ab_gnu, erg/s/cm^2/Hz
C_AA = 2.998e18                  # sedpy lightspeed, A/s
DONE = "computed"
#: float32 mantissa bits kept (of 23): spectra 9 (relative error <= 2^-10, i.e. 0.001 mag),
#: rest-frame magnitudes 16 (<= 0.0005 mag below mag 64); the rest of the bits are zero, which
#: gzip removes
ROUND_BITS = {"spectra": 9, "rest_mags": 16}
SPECTRUM_GRID = "obs_R1000"      # the stored spectra's grid: DATA_DIR/spectrum_wavelength_<SPECTRUM_GRID>.npz
MIN_FORMAT = 4                   # postprocess.py's first format with the stored posterior
GZ = dict(compression="gzip", compression_opts=6, shuffle=True)
# Timing: each galaxy's line reports its read, compute, copy, write, fsync and rename times.


def round_float32(x, keep_bits):
    """x as float32 with its mantissa rounded to keep_bits bits (round half up on the bit
    pattern; 0, inf and NaN stay as they are): relative error <= 2^-(keep_bits + 1)."""
    x = np.array(x, np.float32)
    drop = 23 - int(keep_bits)
    if drop <= 0:
        return x
    i = x.view(np.uint32)
    finite = np.isfinite(x)
    r = (i + np.uint32(1 << (drop - 1))) & np.uint32((0xFFFFFFFF << drop) & 0xFFFFFFFF)
    i[finite] = r[finite]
    return x


def _p(x):
    return np.asarray(x, float)


# ------------------------------------------------------------------ weights-only library copy
def make_slim(src, dst):
    """Copy a library with the multi-GB training-residual tables dropped (what E-FSPS's
    sidecar does): ann/*.pkl hold only what predict() reads. Ship THIS to Blanca."""
    os.makedirs(os.path.join(dst, "ann"), exist_ok=True)
    shutil.copy2(os.path.join(src, "meta_data.pkl"), os.path.join(dst, "meta_data.pkl"))
    for f in sorted(glob.glob(os.path.join(src, "ann", "*_ann.pkl"))):
        with open(f, "rb") as fh:
            d = pickle.load(fh)
        d.pop("residuals", None)
        out = os.path.join(dst, "ann", os.path.basename(f))
        write_atomic(out, pickle.dumps(d, protocol=4))
        print(f"  {os.path.basename(f)}: {os.path.getsize(f) / 1e9:.2f} GB -> "
              f"{os.path.getsize(out) / 1e6:.0f} MB", flush=True)


# ------------------------------------------------------------------ the model
def fit_fixed(path, priors=None):
    """The fixed emulator inputs of the fit behind a _post.h5, from the prior stored with it
    (fit/summary_json); a file without one needs priors (a path) explicitly."""
    import h5py
    from minerva_nss.priors import read_prior_file
    with h5py.File(path, "r") as f:
        summary = json.loads(f["fit"].attrs["summary_json"])
    cfg = read_prior_file.prior_file_for_fit(summary, priors, what=path)
    return {k: float(v) for k, v in cfg.fixed_emulator_values().items()}


# ------------------------------------------------------------------ fast emission lines
# E-FSPS (NebLineEmulator.predict_spec -> get_profiles) evaluates a Gaussian for every (row,
# pixel, line): exp() on an N x 10,992 x 138 array, ~85% of SpecModel's time per spectrum and
# most of its memory (~600 MB at 50 rows). The profiles depend on the row only through
# eline_sigma, so with eline_sigma fixed the (pixel x line) profile matrix is the same for
# every row: it is built once from row 0 by E-FSPS's own get_profiles, then one matrix product
# with the line luminosities gives every row's lines. The same numbers to float32 rounding
# (tests/test_generate_spectra.py checks against unpatched E-FSPS). E-FSPS itself is not
# modified; enable_fast_lines patches its class for the whole process.

def _predict_spec_fixed_sigma(self, theta):
    from efsps.sources.transforms import lsun_per_hz_to_maggies
    _ = self.predict_lines(theta)
    full = self.params
    n = full["eline_sigma"].shape[0]
    # row 0 of every per-row parameter: get_profiles reads eline_sigma only
    self.params = {k: (v[:1] if getattr(v, "ndim", 0) >= 1 and v.shape[0] == n else v)
                   for k, v in full.items()}
    try:
        prof = self.get_profiles()[0]                         # (n_pix, n_lines)
    finally:
        self.params = full
    self.spec_lnu = self.line_luminosities @ prof.T            # (N, n_pix)
    self.spec = lsun_per_hz_to_maggies(self.spec_lnu, zred=self.params["zred"])
    return self.spec


def enable_fast_lines(model):
    """Patch E-FSPS's NebLineEmulator for every model in this process; model must have a fixed
    eline_sigma (the patch would be wrong otherwise). Refused (ValueError) for a model whose
    free parameters cannot be read."""
    free = getattr(model, "free_parameter_order", None)
    if free is None:
        raise ValueError(f"the fast emission lines need a model with free_parameter_order "
                         f"(an E-FSPS SpecModel); got {type(model).__name__}.")
    if "eline_sigma" in list(free):
        raise ValueError("the fast emission lines need a FIXED eline_sigma; it is free in this model.")
    from efsps.emulators.nebular import NebLineEmulator
    NebLineEmulator.predict_spec = _predict_spec_fixed_sigma


def code_record():
    """Which code made the spectra: the E-FSPS source and its commit (its folder is a git
    checkout, also on Blanca), and the nss and efsps-photfit versions (provenance.code_version:
    from git, or from BUNDLE_INFO.txt in a Blanca bundle)."""
    return {"efsps_src": EFSPS_SRC, "efsps_git": git_commit(EFSPS_SRC) or "unknown",
            "code": code_version()}


class Spectra:
    def __init__(self, libdir, fixed, batch=50, cosmo=COSMO, fast_lines=True):
        """fixed: {emulator input: value} the fits hold fixed (fit_fixed); every other
        emulator input is free in SpecModel and read from each galaxy's draws."""
        sys.path.insert(0, EFSPS_SRC)
        import jax
        import jax.numpy as jnp
        from efsps.models import SpecModel, ModelParameter, ParameterSet, priors
        from efsps.observation import Photometry
        from efsps.models.transforms import dust1_fraction_to_dust1
        from efsps_photfit import config as C
        from efsps_photfit.emulator import PhotEmulator
        from minerva_nss.priors.read_prior_file import EMULATOR
        # JAX in double precision, as in the fits
        jax.config.update("jax_enable_x64", True)
        self.jax, self.jnp, self.Photometry = jax, jnp, Photometry
        self.libdir, self.batch, self.cosmo = os.path.abspath(libdir), int(batch), cosmo
        self.emu = PhotEmulator(EMULATOR, expected_md5=list(C.KNOWN_EMULATOR_MD5))
        unknown = sorted(set(fixed) - set(self.emu.parameters))
        if unknown or "zred" in fixed:
            raise ValueError(f"fixed values {sorted(fixed)}: {unknown or ['zred']} cannot be fixed "
                             "in SpecModel here")
        self.fixed = {n: float(fixed[n]) for n in self.emu.parameters if n in fixed}
        lim = dict(zip(self.emu.parameters, np.asarray(self.emu.limits)))
        self.free = [n for n in self.emu.parameters if n not in self.fixed]
        ratios = [n for n in self.free if n.startswith("logsfr_ratios_")]
        pl = [ModelParameter(name="logsfr_ratios", isfree=True, init=[0.0] * len(ratios),
                             prior=priors.MultivariateStudent(
                                 min=float(lim[ratios[0]][0]), max=float(lim[ratios[0]][1]),
                                 mean=[0.0] * len(ratios), df=2.0,
                                 scale=[[1.0 if i == j else 0.0 for j in range(len(ratios))]
                                        for i in range(len(ratios))]))]
        for n in self.free:
            if n in ratios:
                continue
            lo, hi = (float(v) for v in lim[n])
            if n == "duste_qpah":
                hi = min(hi, QPAH_TEMPLATE_MAX)
            pl.append(ModelParameter(name=n, isfree=True, init=0.5 * (lo + hi),
                                     prior=priors.Uniform(min=lo, max=hi)))
        for n, v in self.fixed.items():
            pl.append(ModelParameter(name=n, isfree=False, init=v))
        pl.append(ModelParameter(name="logmass", isfree=False, init=10.0))     # network REF_LOGMASS
        pl.append(ModelParameter(name="dust1", isfree=False, init=0.0,
                                 depends_on=dust1_fraction_to_dust1))
        self.model = SpecModel(ParameterSet(pl), emulator_model_path=self.libdir, cosmo=cosmo,
                               **SWITCHES)
        self.order = list(self.model.free_parameter_order)
        with open(os.path.join(self.libdir, "meta_data.pkl"), "rb") as fh:
            meta = pickle.load(fh)
        self.wave = np.asarray(meta["wavelengths"], float)        # float64; the model runs float32
        if not np.allclose(np.asarray(self.model.spec_wavelengths, float), self.wave, rtol=1e-6, atol=0):
            raise ValueError("SpecModel's wavelength grid differs from the library's meta_data.pkl")
        if fast_lines:
            enable_fast_lines(self.model)
        self.fast_lines = bool(fast_lines)
        self._fns, self._emus = {}, {}
        self.wave_sha1 = wavelength_sha1(self.wave)
        self._spectrum_grid()
        rf = self._rest_filter_file()
        if list(rf["names"]) != REST_FILTERS or int(rf["n_wave"]) != self.wave.size:
            raise ValueError(f"rest-frame filter table does not match this library's grid")
        self.rest_w, self.rest_zero = rf["weights"], rf["zero_counts"]
        self.config = {"library": os.path.basename(self.libdir.rstrip("/")),
                       "stellar_library": str(meta.get("stellar library")),
                       "imf_type": np.asarray(meta.get("imf_type")).tolist(),
                       "cosmo": cosmo, "switches": SWITCHES, "fixed": self.fixed,
                       "fast_lines": self.fast_lines, "emulator_md5": self.emu.md5,
                       **code_record()}

    def _spectrum_grid(self):
        """The stored spectra's observed-frame bins (grid_edges, grid_wave, grid_sha1), and the
        library pixels' edges (cells halfway between pixels) for rebinning onto them."""
        path = os.path.join(DATA_DIR, f"spectrum_wavelength_{SPECTRUM_GRID}.npz")
        d = np.load(path)
        self.grid_edges, self.grid_sha1 = np.asarray(d["edges"], float), str(d["wave_sha1"])
        self.grid_wave = spectrum_wavelength(self.grid_sha1)
        w = self.wave
        mid = np.sqrt(w[1:] * w[:-1])
        self.cell_edges = np.concatenate([[w[0] ** 2 / mid[0]], mid, [w[-1] ** 2 / mid[-1]]])

    def observed(self, spec, z):
        """(n, n_pix) spectra on the library's rest-frame grid (f_nu as observed) at redshifts
        z (n,) -> (n, n_bin): the mean f_nu over each observed-frame bin, weighted by frequency
        (each library pixel holds its value over its cell; a bin outside a spectrum's coverage
        is 0). The integral is taken over frequency from the low-frequency end, in float64."""
        xb = 1.0 / self.grid_edges[::-1]                     # bin edges in frequency (1/A), rising
        out = np.empty((spec.shape[0], self.grid_wave.size), np.float32)
        for i in range(spec.shape[0]):
            xc = 1.0 / (self.cell_edges[::-1] * (1.0 + float(z[i])))   # cell edges, rising
            cum = np.concatenate([[0.0], np.cumsum(spec[i, ::-1].astype(float) * np.diff(xc))])
            out[i] = (np.diff(np.interp(xb, xc, cum)) / np.diff(xb))[::-1]
        return out

    def _rest_filter_file(self):
        for c in sorted(glob.glob(os.path.join(DATA_DIR, "restframe_filters_*.npz"))):
            d = np.load(c)
            if str(d["wave_sha1"]) == self.wave_sha1:
                return d
        raise FileNotFoundError(f"no restframe_filters_*.npz in {DATA_DIR} for this wavelength grid; "
                                f"make one with make_inputs/make_restframe_filters.py")

    def _fn(self, bands):
        key = tuple(bands)
        if key not in self._fns:
            obs = self.Photometry(filternames=list(bands), flux=np.ones(len(bands)),
                                  uncertainty=np.ones(len(bands)))
            model = self.model

            def run(th):
                phot = model.predict(th, observations=[obs])[0]
                return model.spec, phot

            self._fns[key] = self.jax.jit(run)
        return self._fns[key]

    def predict(self, values, bands):
        """values: dict name -> (N,) for every free emulator input (efsps names). Returns
        per-10^10-Msun-formed observed spectra (N, n_pix) and photometry (N, nb), unmagnified."""
        n = len(values["zred"])
        T = np.empty((n, len(self.order)), np.float32)
        for j, name in enumerate(self.order):
            v = _p(values[name])
            T[:, j] = np.minimum(v, QPAH_TEMPLATE_MAX) if name == "duste_qpah" else v
        fn = self._fn(bands)
        spec = np.empty((n, self.wave.size), np.float32)
        phot = np.empty((n, len(bands)), np.float32)
        B = self.batch
        for a in range(0, n, B):
            blk = T[a:a + B]
            m = blk.shape[0]
            if m < B:                                    # one compiled shape: pad the last batch
                blk = np.concatenate([blk, np.repeat(blk[-1:], B - m, axis=0)])
            s, ph = fn(self.jnp.asarray(blk))
            spec[a:a + m] = np.asarray(s)[:m]
            phot[a:a + m] = np.asarray(ph)[:m]
        return spec, phot

    def network(self, values, bands):
        key = tuple(bands)
        if key not in self._emus:
            from efsps_photfit.emulator import PhotEmulator
            from minerva_nss.priors.read_prior_file import EMULATOR
            self._emus[key] = PhotEmulator(EMULATOR, bands=list(bands))
        emu = self._emus[key]
        return emu.predict_maggies(emu.assemble({p: (values[p] if p in values else self.fixed[p])
                                                 for p in emu.parameters}), check=False)

    def rest_mags(self, fnu_obs, z):
        """postprocess_parrot: f_lambda at lambda_obs, deredshifted (lambda / (1+z), f x (1+z)),
        through sedpy's filters. fnu_obs (N, n_pix) maggies per rest pixel."""
        flam_rest = fnu_obs.astype(float) * AB_FNU * C_AA / (self.wave[None, :] ** 2 * (1.0 + _p(z)[:, None]))
        with np.errstate(divide="ignore", invalid="ignore"):
            return -2.5 * np.log10((flam_rest @ self.rest_w.T) / self.rest_zero[None, :])


# ------------------------------------------------------------------ one galaxy
def _rest_products(m):
    """m (N, 10) mags in REST_FILTERS order -> postprocess_parrot's arrays (before percentiles)."""
    U, V, J, u, g, i, g0, z0, nuv, r0 = (m[:, k] for k in range(10))
    return {"rest_UVJugi": np.stack([U, V, J, u, g, i], axis=1),
            "rest_UVJugi_colors": np.stack([U - V, V - J, g - i, u - g], axis=1),
            "rest_gz": np.stack([g0, z0], axis=1),
            "rest_gz_colors": g0 - z0,
            "rest_NUVrJ": np.stack([nuv, r0, J], axis=1),
            "rest_NUVrJ_colors": np.stack([nuv - r0, r0 - J], axis=1)}


def _remove_stale_copies(path):
    """Temporary copies left by a killed earlier run."""
    for stale in glob.glob(path + ".spectra_tmp.*"):
        os.remove(stale)


def _has_spectra(path):
    import h5py
    with h5py.File(path, "r") as f:
        return str(f.attrs.get("spectra", "")).startswith(DONE)


def _check_fixed(sp, path, priors):
    """Refuse a galaxy whose prior fixes other values than this process's SpecModel."""
    fx = fit_fixed(path, priors)
    if fx != sp.fixed:
        raise ValueError(f"the fit's prior fixes {fx}, this process's SpecModel {sp.fixed}: "
                         "run generate_spectra.py separately for these galaxies")


def read_galaxy(sp, path):
    """What the spectra need from a _post.h5: percentiles, the draws' distinct rows of the stored
    posterior (and which row each draw is), their free inputs and logmass, the best fit's, the
    bands, which were fitted and mu."""
    import h5py
    from minerva_nss.products.posterior_store import read_draws
    with h5py.File(path, "r") as f:
        fv = int(f.attrs.get("format_version", -1))
        if fv < MIN_FORMAT:
            raise ValueError(f"format {fv}: spectra are added only to files of format "
                             f"{MIN_FORMAT} or later (postprocess.py); refit, or regenerate it "
                             "with its _draws.npz (postprocess.py --regenerate --draws)")
        percents = f.attrs["percents"][()]
        dr = read_draws(f)
        missing = [n for n in sp.free if n not in dr]
        if missing:
            raise ValueError(f"draws lack {missing}")
        rows = f["draws/rows"][()]
        _, first, inverse = np.unique(rows, return_index=True, return_inverse=True)
        vals = {n: np.asarray(dr[n], float)[first] for n in sp.free}
        lm = np.asarray(dr["logmass"], float)[first]
        bnames = json.loads(f["bestfit"].attrs["names"])
        bt = f["bestfit/theta"][()]
        best = {n: np.array([bt[bnames.index(n)]]) if n in bnames else None for n in sp.free}
        if best["zred"] is None:                               # fixed-redshift fit
            best["zred"] = np.array([float(vals["zred"][0])])
        lm_best = float(bt[bnames.index("logmass")])
        bands = [x.decode() if isinstance(x, bytes) else str(x) for x in f["obs/bands"][()]]
        valid = f["obs/valid"][()].astype(bool)
        mu = float(f["obs"].attrs["mu"])
    return dict(percents=percents, vals=vals, lm=lm, inverse=inverse, best=best, lm_best=lm_best,
                bands=bands, valid=valid, mu=mu)


def compute_spectra(sp, g):
    """Spectra, rest-frame magnitudes and the photometry check of the draws (rows :K) and the
    best fit (row K), and their percentiles. Computed once per distinct stored row, then
    repeated for every draw of that row."""
    uniq = {n: np.concatenate([g["vals"][n], g["best"][n]]) for n in sp.free}
    bands = g["bands"]
    spec, phot = sp.predict(uniq, bands)                       # per 1e10 Msun formed
    net = sp.network(uniq, bands)
    scale = 10.0 ** (np.concatenate([g["lm"], [g["lm_best"]]]) - 10.0) * g["mu"]
    spec_u = spec * scale[:, None].astype(np.float32)
    mags_u = sp.rest_mags(spec_u, uniq["zred"])
    nu = len(g["lm"])
    take = np.concatenate([g["inverse"], [nu]])                # each draw's row, then the best fit
    allv = {n: v[take] for n, v in uniq.items()}
    mags, phot, net = mags_u[take], phot[take], net[take]
    K = take.size - 1
    # SpecModel photometry vs the network the fit used, on the fit's valid, non-faint bands
    with np.errstate(divide="ignore", invalid="ignore"):
        dm = -2.5 * np.log10(phot / net)
    bright = (net > 1e-3 * net.max(axis=1, keepdims=True)) & g["valid"][None, :] & np.isfinite(dm)
    dm_band = np.array([np.median(dm[:K, j][bright[:K, j]]) if bright[:K, j].any() else np.nan
                        for j in range(len(bands))])
    allb = dm[:K][bright[:K]]
    rp = _rest_products(mags[:K])
    rb = _rest_products(mags[K:])
    spec_bin = sp.observed(spec_u, uniq["zred"])[take]         # each at its z, the stored grid
    spec_perc = np.percentile(spec_bin[:K], SPEC_PERCENTS, axis=0).T
    rest_perc = {k: np.percentile(v, g["percents"], axis=0).T for k, v in rp.items()}
    return dict(K=K, allv=allv, spec_bin=spec_bin, mags=mags, dm_band=dm_band, allb=allb,
                rp=rp, rb=rb, spec_perc=spec_perc, rest_perc=rest_perc)


def _is_spectra_part(name):
    """The objects generate_spectra writes: left out when a file is copied to add them again."""
    return (name == "spectra" or name.startswith("spectra/") or name == "draws/rest_mags"
            or name.startswith("percentiles/rest_"))


def _copy_without_spectra(src, dst):
    """Every attribute and object of the open file src into the empty file dst, except the
    spectra parts (a redo writes them again): dst holds no free space, unlike a file edited in
    place. The data are copied as stored (no recompression)."""
    def copy_attrs(a, b):
        for k, v in a.attrs.items():
            b.attrs[k] = v
    copy_attrs(src, dst)
    for k in src:
        if _is_spectra_part(k):
            continue
        if k in ("draws", "percentiles"):
            g = dst.create_group(k)
            copy_attrs(src[k], g)
            for m in src[k]:
                if not _is_spectra_part(f"{k}/{m}"):
                    src.copy(src[k][m], g, name=m)
        else:
            src.copy(src[k], dst, name=k)


def _write_spectra(f, sp, c):
    """Write the spectra products into an open _post.h5 that has none (_copy_without_spectra)."""
    K, rp, allb = c["K"], c["rp"], c["allb"]
    g = f.create_group("spectra")
    nb = ROUND_BITS["spectra"]
    g.attrs["wavelength_sha1"] = sp.grid_sha1     # the grid: utils.spectrum_wavelength(sha1)
    g.create_dataset("percentiles", data=round_float32(c["spec_perc"], nb),
                     chunks=c["spec_perc"].shape, **GZ)               # one chunk: compresses best
    g.create_dataset("bestfit", data=round_float32(c["spec_bin"][K], nb), **GZ)
    g["bestfit"].attrs["zred"] = float(c["allv"]["zred"][K])
    g["percentiles"].attrs["percents"] = SPEC_PERCENTS
    g["percentiles"].attrs["units"] = ("observed f_nu, maggies (magnified), per observed-frame "
                                       "bin (grid: attrs wavelength_sha1 of the group), each "
                                       "draw at its own z; columns: the percentiles in attrs percents")
    for k in ("percentiles", "bestfit"):
        g[k].attrs["precision"] = f"rounded to {nb} mantissa bits: relative error <= 2^-{nb + 1} (0.001 mag)"
    g.create_dataset("phot_check_dmag", data=np.asarray(c["dm_band"], np.float32))
    g.attrs.update({"phot_check_median": float(np.median(allb)) if allb.size else np.nan,
                    "phot_check_sigma": float(0.5 * np.subtract(*np.percentile(allb, [84, 16])))
                    if allb.size else np.nan,
                    "phot_check_note": "m(SpecModel) - m(network), fit's valid non-faint bands",
                    "config": json.dumps(sp.config, default=str)})
    d = f["draws"].create_dataset("rest_mags", data=round_float32(c["mags"][:K],
                                                                  ROUND_BITS["rest_mags"]), **GZ)
    d.attrs["names"] = json.dumps(REST_FILTERS)
    d.attrs["units"] = "rest-frame AB mag, rounded to <= 0.0005 mag (below mag 64)"
    pg = f["percentiles"]
    for k, v in rp.items():
        pg.create_dataset(k, data=np.asarray(c["rest_perc"][k], np.float32))
        pg.create_dataset(k + "_map", data=np.asarray(c["rb"][k][0], np.float32))
    f.attrs["spectra"] = (f"{DONE} {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}: "
                          f"E-FSPS SpecModel, {sp.config['library']}, cosmo {sp.cosmo}")


def write_spectra(path, sp, c):
    """Add the spectra to path through a temporary copy: copy (object by object, into a new file),
    write, fsync, rename; a killed run leaves the old file intact. Returns the times at the end
    of each step."""
    import h5py
    tmp = f"{path}.spectra_tmp.{os.getpid()}"
    try:
        with h5py.File(path, "r") as src, h5py.File(tmp, "w", libver=("v110", "v110")) as f:
            _copy_without_spectra(src, f)                      # postprocess.LIBVER: as written
            t_copy = time.time()
            _write_spectra(f, sp, c)
        t_write = time.time()
        fd = os.open(tmp, os.O_RDONLY)                         # on disk before it becomes real
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        t_fsync = time.time()
        os.replace(tmp, path)
        t_end = time.time()
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return t_copy, t_write, t_fsync, t_end


def process(sp, path, redo=False, priors=None):
    """Spectra for one galaxy, written into its _post.h5 through a temporary copy (fsync, then
    rename). Returns a message with the time spent reading, computing, copying the file, writing,
    fsyncing and renaming, so a job's log shows where the time goes."""
    t0 = time.time()
    _remove_stale_copies(path)
    if _has_spectra(path) and not redo:
        return "skipped"
    _check_fixed(sp, path, priors)
    g = read_galaxy(sp, path)
    t_read = time.time()
    c = compute_spectra(sp, g)
    t_compute = time.time()
    t_copy, t_write, t_fsync, t_end = write_spectra(path, sp, c)
    allb = c["allb"]
    times = (f"read {t_read - t0:.2f} s, compute {t_compute - t_read:.2f} s, copy {t_copy - t_compute:.2f} s, "
             f"write {t_write - t_copy:.2f} s, fsync {t_fsync - t_write:.2f} s, rename {t_end - t_fsync:.3f} s")
    return (f"done (phot check {np.median(allb):+.3f} mag; {times})" if allb.size else f"done ({times})")


# ------------------------------------------------------------------ many galaxies
def new_spectra(args, fixed):
    """The SpecModel of this process, for fits that hold `fixed` fixed."""
    return Spectra(args.libdir, fixed=fixed, batch=args.batch, cosmo=args.cosmo,
                   fast_lines=not args.no_fast_lines)


def _append_line(path, line, sync=False):
    with open(path, "a") as fh:
        fh.write(line + "\n")
        if sync:
            fh.flush()
            os.fsync(fh.fileno())


def spectra_one(sp, path, args, tally, process_fn):
    """One galaxy: note it as started (--progress, on disk first), compute its spectra and print
    its line. A failure is printed and counted in tally, never raised."""
    t = time.time()
    if args.progress:
        _append_line(args.progress, path, sync=True)
    try:
        r = process_fn(sp, path, redo=args.redo, priors=args.priors)
        tally["skip"] += r == "skipped"
        tally["ok"] += r != "skipped"
        print(f"  {os.path.basename(path)}: {r} [{time.time() - t:.1f} s]", flush=True)
    except Exception as e:
        tally["fail"] += 1
        print(f"  {os.path.basename(path)}: FAILED {e!r}\n{traceback.format_exc()}", flush=True)


def _report(tally, t0):
    print(f"generate_spectra: {tally['ok']} done, {tally['skip']} already had spectra, "
          f"{tally['fail']} failed, {time.time() - t0:.0f} s in all", flush=True)


# ------------------------------------------------------------------ queue mode (job script)
POLL_S = 5.0


def _pass_running(pd):
    """Fits and postprocessing reruns of a pass (its w.fit / w.post lists) that have not ended yet
    (no <stem>.rc, no <stem>.skip in the pass folder). The fits are run by fit workers (their
    names in <pass>/workers); once every worker line has ended (<name>.rc each), a fit without an
    exit code (left in the queue, or its worker died between taking it and noting it) will not be
    run in this pass, so it is not waited for."""
    try:
        names = [l.strip() for l in open(os.path.join(pd, "workers")) if l.strip()]
        workers_done = all(os.path.exists(os.path.join(pd, w + ".rc")) for w in names)
    except FileNotFoundError:
        workers_done = False
    return len(unfinished_stems(pd, ("w.post",) if workers_done else ("w.fit", "w.post")))


def _take_slot(qdir, n):
    """One of n spectra slots (a lock held while this process lives), or None if all are taken:
    caps the spectra processes running at once, for memory."""
    import fcntl
    sd = os.path.join(qdir, ".slots")
    os.makedirs(sd, exist_ok=True)
    for k in range(max(1, n)):
        fh = open(os.path.join(sd, f"slot.{k}"), "w")
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fh
        except BlockingIOError:
            fh.close()
    return None


def _before_deadline(args):
    """Before --wait-until (always, without one)."""
    return time.time() < (getattr(args, "wait_until", None) or float("inf"))


def _claim(args, taken, name):
    """Take one queue file by an atomic rename (None if another drain took it first); its
    _post.h5 path, noted in --claimed."""
    mine = os.path.join(taken, f"{name}.{os.getpid()}")
    try:
        os.rename(os.path.join(args.queue, name), mine)
    except FileNotFoundError:
        return None
    path = open(mine).read().strip()
    if args.claimed:
        _append_line(args.claimed, path)
    return path


def drain(args, process_fn=None, make_model=None):
    """--queue mode, as tasklist_layout.sbatch runs it inside the fits' pool: take galaxies from
    the queue folder (one file per galaxy, holding its _post.h5 path; claimed by an atomic
    rename, so two drains never take the same one) and compute their spectra, with at most
    --slots drains of the pass computing at once. A drain without a free slot leaves the queue to
    the next one. With --wait-pass PD (the drains at the end of the pass) an empty queue is
    waited on while fits of the pass are still running. Each claimed path goes to --claimed,
    each started one to --progress (the job charges failures only to started galaxies)."""
    process_fn = process_fn or process
    make_model = make_model or (lambda fixed: new_spectra(args, fixed))
    q, taken = args.queue, os.path.join(args.queue, ".taken")
    os.makedirs(taken, exist_ok=True)
    slot = sp = None
    tally = {"ok": 0, "skip": 0, "fail": 0}
    t0 = time.time()
    while True:
        names = sorted(n for n in os.listdir(q) if not n.startswith("."))
        if not names:
            if args.wait_pass and _pass_running(args.wait_pass) and _before_deadline(args):
                time.sleep(POLL_S)
                continue
            break
        if slot is None:
            slot = _take_slot(q, args.slots)
            if slot is None:
                if not args.wait_pass or not _before_deadline(args):
                    print(f"generate_spectra: all {args.slots} spectra slots busy; {len(names)} galaxies "
                          "left for the next drain", flush=True)
                    break
                time.sleep(POLL_S)
            continue
        path = _claim(args, taken, names[0])
        if path is None:
            continue                                   # another drain took it
        if sp is None:
            fixed0 = fit_fixed(path, args.priors)      # a failure here: no galaxy was started
            sp = make_model(fixed0)
            print(f"generate_spectra: SpecModel ready in {time.time() - t0:.1f} s", flush=True)
        spectra_one(sp, path, args, tally, process_fn)
    _report(tally, t0)


# ------------------------------------------------------------------ files given (command line)
def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--libdir", default=os.environ.get("EFSPS_LIB"))
    p.add_argument("--files", nargs="*", default=[])
    p.add_argument("--list", default=None, help="text file with one _post.h5 path per line")
    p.add_argument("--dir", default=None, help="every *_post.h5 below this directory")
    p.add_argument("--batch", type=int, default=50)
    p.add_argument("--cosmo", default=COSMO)
    p.add_argument("--redo", action="store_true")
    p.add_argument("--progress", default=None,
                   help="append each galaxy's path to this file as it is STARTED (the job script "
                        "charges a failure only to galaxies a failed process had started)")
    p.add_argument("--no-fast-lines", action="store_true")
    p.add_argument("--priors", default=None, metavar="FILE",
                   help="prior file for _post.h5 files whose fit stores no prior (made before "
                        "prior files existed); default: each fit's stored prior. Given with a stored prior, "
                        "it must match it")
    p.add_argument("--make-slim", nargs=2, metavar=("FULL_LIB", "SLIM_LIB"))
    p.add_argument("--queue", default=None,
                   help="job script: take galaxies from this queue folder (see drain())")
    p.add_argument("--claimed", default=None, help="with --queue: append each claimed path here")
    p.add_argument("--slots", type=int, default=4,
                   help="with --queue: spectra processes of a pass computing at once, at most")
    p.add_argument("--wait-pass", default=None, metavar="PASS_DIR",
                   help="with --queue: wait on an empty queue while fits of this pass still run")
    p.add_argument("--wait-until", type=float, default=None, metavar="EPOCH",
                   help="with --wait-pass: stop waiting at this time (s since 1970) even if some "
                        "task of the pass never marks its end")
    return p.parse_args()


def files_to_do(args):
    """The existing files of --files, --list and --dir (once each, temporary copies of a
    killed run removed), without those that already have spectra unless --redo; and how many
    files were given."""
    files = list(args.files)
    if args.list:
        files += [l.strip() for l in open(args.list) if l.strip()]
    if args.dir:
        files += sorted(glob.glob(os.path.join(args.dir, "**", "*_post.h5"), recursive=True))
    files = [f for f in dict.fromkeys(files) if os.path.exists(f)]
    n_given = len(files)
    for f in files:
        _remove_stale_copies(f)
    if not args.redo:                       # don't load SpecModel for galaxies already done
        import h5py
        todo = []
        for f in files:
            try:
                with h5py.File(f, "r") as h:
                    if str(h.attrs.get("spectra", "")).startswith(DONE):
                        continue
            except OSError:
                pass                        # unreadable: let process() report it
            todo.append(f)
        files = todo
    return files, n_given


def _first_fixed(files, priors):
    """SpecModel's fixed values from the fits' own prior: the first file whose prior can be
    read (process() refuses any galaxy whose prior fixes other values). (None, why) if none."""
    fixed0, why = None, ""
    for f in files:
        try:
            fixed0 = fit_fixed(f, priors)
            break
        except Exception as e:
            why = repr(e)
    return fixed0, why


def _fail_all(files, progress, why):
    for path in files:
        if progress:
            _append_line(progress, path)
        print(f"  {os.path.basename(path)}: FAILED no usable stored prior: {why}", flush=True)
    print(f"generate_spectra: 0 done, {len(files)} failed (no prior to configure SpecModel)", flush=True)


def main():
    args = parse_args()
    if args.make_slim:
        make_slim(*args.make_slim)
        return
    if args.queue:
        if not args.libdir:
            raise SystemExit("give --libdir or set EFSPS_LIB")
        return drain(args)
    files, n_given = files_to_do(args)
    if not files:
        print(f"generate_spectra: nothing to do ({n_given} files, all with spectra or none found)", flush=True)
        return
    if not args.libdir:
        raise SystemExit("give --libdir or set EFSPS_LIB")
    t0 = time.time()
    fixed0, why = _first_fixed(files, args.priors)
    if fixed0 is None:
        _fail_all(files, args.progress, why)
        return
    sp = new_spectra(args, fixed0)
    print(f"generate_spectra: SpecModel ready in {time.time() - t0:.1f} s ({sp.config['library']}, "
          f"cosmo {sp.cosmo}); {len(files)} files", flush=True)
    tally = {"ok": 0, "skip": 0, "fail": 0}
    for path in files:
        spectra_one(sp, path, args, tally, process)
    tally["skip"] += n_given - len(files)
    _report(tally, t0)


if __name__ == "__main__":
    main()
