"""Builds the efsps-photfit model of one galaxy (a FitModel: its photometry, the emulator and the
prior of a prior file), as every fit, postprocessing step and test builds it."""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ.get("EFSPS_PARENT", "/Users/wren/Projects/MINERVA/efsps-photfit"))
from efsps_photfit import config as C
from efsps_photfit.emulator import PhotEmulator
from efsps_photfit.model import FitModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_config                                                   # noqa: E402
from fit_config import EMULATOR                                     # noqa: E402
from priors_nss import apply_nss_priors                             # noqa: E402


def build(phot, fix_z=None, z_window=None, priors=None, emu=None):
    """FitModel for one galaxy with the prior of a prior file.

    priors: a path, a fit_config.PriorConfig, or None for priors/production.toml. A catalogue
    redshift must already be resolved (PriorConfig.resolve_redshift, as run_fits.py does).
    fix_z / z_window: a redshift override for analysis scripts, applied to the prior before
    building (PriorConfig.with_redshift), so model.nss_prior_config, and any prior stored from
    it, shows what was used.

    The efsps table comes from the prior through efsps's own config, the parts efsps lacks
    through priors_nss.apply_nss_priors. The prior is checked against this emulator's inputs
    and trained ranges first.

    emu: an already loaded PhotEmulator to reuse (a worker loads one per process); used only
    if it is the production emulator file with exactly the photometry's bands, in order,
    otherwise the emulator is loaded here."""
    if not reusable_emulator(emu, phot.bands):
        emu = PhotEmulator(EMULATOR, bands=phot.bands, expected_md5=list(C.KNOWN_EMULATOR_MD5))
    cfg = fit_config.as_config(priors, limits=fit_config.limits_of(emu))
    if fit_config.limits_of(emu) != cfg.limits:
        raise fit_config.PriorConfigError("the prior config was checked against another "
                                          "emulator's inputs or ranges")
    cfg = cfg.with_redshift(fixed=fix_z, window=z_window)
    model = FitModel(emu, phot.bands, phot.flux, phot.err, phot.mu, table=cfg.efsps_table(),
                     nzsfh=cfg.nzsfh())
    return apply_nss_priors(model, cfg)


def reusable_emulator(emu, bands):
    """True if emu (a PhotEmulator or None) can stand in for a fresh load for this band list:
    the same file (EMULATOR) with a known md5, the same bands in the same order, float64."""
    return (emu is not None and os.path.abspath(emu.path) == os.path.abspath(EMULATOR)
            and emu.md5 in C.KNOWN_EMULATOR_MD5 and list(emu.bands) == list(bands)
            and emu.dtype == np.float64)
