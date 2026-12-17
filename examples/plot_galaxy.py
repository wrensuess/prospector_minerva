# %% [markdown]
# # Plot one galaxy from the MINERVA NSS release files
#
# What you need:
# - the SPS catalogue, `<catalogue>_SPScatalog_<version>.fits`;
# - `quant_<prior>.h5` and `sfh_<prior>.h5`;
# - the part of `chains_<prior>_part<NNN>.h5` and `spec_<prior>_part<NNN>.h5` that holds the
#   galaxy (the catalogue's `part` column says which).
#
# You need numpy, h5py, astropy, matplotlib and sedpy (for the bands' wavelengths). None of the
# fitting code is needed.
#
#     python plot_galaxy.py --dir RELEASE_FOLDER --id 1010284 [--prior nss] [--out galaxy.png]
#
# In a notebook (plot_galaxy.ipynb holds the same cells; make_notebook.py writes it from this
# file), set `RELEASE`, `GALAXY_ID` and `PRIOR` in the next cell instead.

# %%
import argparse
import glob
import os
import sys

import h5py
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from sedpy import observate

RELEASE = "."            # folder with the catalogue and the .h5 files
GALAXY_ID = 1010284
PRIOR = "nss"            # the tag in the file names
OUT = None               # a file name to save the figure, or None to show it
if __name__ == "__main__" and "ipykernel" not in sys.modules:
    ap = argparse.ArgumentParser(description="Plot one galaxy from the MINERVA NSS release files")
    ap.add_argument("--dir", default=RELEASE)
    ap.add_argument("--id", type=int, default=GALAXY_ID)
    ap.add_argument("--prior", default=PRIOR)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    RELEASE, GALAXY_ID, PRIOR, OUT = a.dir, a.id, a.prior, a.out

# %% [markdown]
# ## Find the galaxy
# The catalogue has one row per galaxy of the photometric catalogue; `part` is the part of the
# chains_ and spec_ files that holds it (-1: not fitted). In every .h5 file `objid` gives each
# row's id.

# %%
cat_file = glob.glob(os.path.join(RELEASE, "**", "*_SPScatalog_*.fits"), recursive=True)[0]
cat = fits.getdata(cat_file)
row = cat[cat["id"] == GALAXY_ID][0]
part = int(row["part"])
if part < 0:
    raise SystemExit(f"{GALAXY_ID} was not fitted")
print(f"id {GALAXY_ID}: z = {row['z_50']:.2f} (+{row['z_84'] - row['z_50']:.2f} / "
      f"-{row['z_50'] - row['z_16']:.2f}), log M* = {row['mstar_50']:.2f}, "
      f"fit status {row['fit_status']}, in part {part}")


def galaxy_row(h5):
    """The galaxy's row in an open .h5 file."""
    i = np.flatnonzero(h5["objid"][:] == GALAXY_ID)
    if i.size != 1:
        raise SystemExit(f"{GALAXY_ID} not in {h5.filename}")
    return int(i[0])


# %% [markdown]
# ## Read what the plots need
# Fluxes are in maggies (1 maggie = 3631 Jy). The spectra are observed f_nu on an observed-frame
# wavelength grid (`wavspec`, Angstrom; bins at R ~ 1000 up to 30 micron). The best-fit spectrum
# is at the best fit's redshift (`zred`); the percentiles are taken over the draws, each at its
# own redshift.

# %%
with h5py.File(os.path.join(RELEASE, f"spec_{PRIOR}_part{part:03d}.h5"), "r") as f:
    i = galaxy_row(f)
    bands = [b.decode() for b in f["bands"][:]]
    obs, obs_err = f["obsmag"][i], f["obsmag_unc"][i]               # NaN: band not fitted
    model_best = f["modmag_map"][i]
    model_perc = f["modmag_perc"][i]                                # (bands, 7 percentiles)
    phot_percents = f.attrs["percents"]
    z_best = float(f["zred"][i])
    wave = f["wavspec"][:]
    spec_best = f["modspec_map"][i]
    spec_perc = f["modspec_perc"][i]                                # (bins, 3 percentiles)
    spec_percents = list(f["modspec_perc"].attrs["percents"])
with h5py.File(os.path.join(RELEASE, f"chains_{PRIOR}_part{part:03d}.h5"), "r") as f:
    i = galaxy_row(f)
    labels = [c.decode() for c in f["theta_labels"][:]]
    draws = f["chains"][i]                                          # (1000 draws, columns)
with h5py.File(os.path.join(RELEASE, f"sfh_{PRIOR}.h5"), "r") as f:
    i = galaxy_row(f)
    sfh = f["sfh"][i]                                               # (7 percentiles, 100 times)
    sfh_percents = 100 * f["percentiles"][:]
    lookback = np.logspace(1, f["agebins_max"][i], sfh.shape[1])    # yr
z_draws = draws[:, labels.index("zred")]

# %% [markdown]
# ## Plot: spectrum and photometry, star-formation history, p(z)

# %%
MAGGIE_TO_UJY = 3631e6
lam_eff = np.array([observate.load_filters([b])[0].wave_effective for b in bands])   # Angstrom
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw={"width_ratios": [2.2, 1, 1]})

a = ax[0]
lo, med, hi = (spec_percents.index(p) for p in (15.9, 50.0, 84.1))
show = (wave > 0.8 * lam_eff.min()) & (wave < 1.25 * lam_eff.max())
a.fill_between(wave[show] / 1e4, spec_perc[show, lo] * MAGGIE_TO_UJY, spec_perc[show, hi] * MAGGIE_TO_UJY,
               color="C0", alpha=0.3, lw=0, label="spectrum, 16-84%")
a.plot(wave[show] / 1e4, spec_best[show] * MAGGIE_TO_UJY, color="C0", lw=0.6, label="best-fit spectrum")
p16, p84 = (list(np.round(phot_percents, 1)).index(p) for p in (15.9, 84.1))
a.errorbar(lam_eff / 1e4, model_best * MAGGIE_TO_UJY, fmt="s", mfc="none", color="C1", ms=7,
           label="best-fit photometry")
a.vlines(lam_eff / 1e4, model_perc[:, p16] * MAGGIE_TO_UJY, model_perc[:, p84] * MAGGIE_TO_UJY,
         color="C1", lw=2, alpha=0.5)
det = np.isfinite(obs) & (obs > 2 * obs_err)                    # detected at 2 sigma
lim = np.isfinite(obs) & ~det                                     # the rest: 2-sigma upper limits
a.errorbar(lam_eff[det] / 1e4, obs[det] * MAGGIE_TO_UJY, yerr=obs_err[det] * MAGGIE_TO_UJY, fmt="o",
           color="k", ms=4, label="observed")
up = np.maximum(obs[lim], 0) + 2 * obs_err[lim]
a.errorbar(lam_eff[lim] / 1e4, up * MAGGIE_TO_UJY, yerr=0.4 * up * MAGGIE_TO_UJY, uplims=True, fmt="none",
           color="k", label="observed, 2-sigma upper limit")
a.set(xscale="log", yscale="log", xlabel="observed wavelength [micron]", ylabel="f_nu [uJy]",
      title=f"{GALAXY_ID}: z_best {z_best:.2f}")
top = np.nanmax(np.concatenate([obs[det], up, model_best])) * MAGGIE_TO_UJY
a.set_ylim(top / 1e3, top * 3)
a.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
a.xaxis.set_minor_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}" if f"{v:g}"[0] in "235" else ""))
a.legend(fontsize=8)

a = ax[1]
s16, s50, s84 = (list(np.round(sfh_percents, 1)).index(p) for p in (15.9, 50.0, 84.1))
a.fill_between(lookback / 1e9, sfh[s16], sfh[s84], color="C2", alpha=0.3, lw=0)
a.plot(lookback / 1e9, sfh[s50], color="C2")
a.set(xscale="log", yscale="log", xlabel="lookback time [Gyr]", ylabel="SFR [Msun/yr]",
      title="star-formation history", xlim=(1e-3, lookback[-1] / 1e9 * 1.2))
a.set_ylim(max(sfh[s16].min(), sfh[s50].max() / 1e4) / 2, sfh[s84].max() * 2)

a = ax[2]
a.hist(z_draws, bins=np.linspace(z_draws.min() - 0.1, z_draws.max() + 0.1, 60), density=True,
       color="C3", alpha=0.7)
if row["z_spec"] > 0:
    a.axvline(row["z_spec"], color="k", ls="--", label=f"z_spec {row['z_spec']:.3f}")
    a.legend(fontsize=8)
a.set(xlabel="z", ylabel="p(z)", title="p(z) from the 1,000 draws")
fig.tight_layout()
if OUT:
    fig.savefig(OUT, dpi=120)
    print(f"saved {OUT}")
else:
    plt.show()
