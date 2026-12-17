"""Builds the efsps-photfit model of one galaxy (a FitModel: its photometry, the emulator and the
prior of a prior file), as every fit, postprocessing step and test builds it."""
import os

import numpy as np

from minerva_nss.utils import add_efsps_to_path

add_efsps_to_path()
from efsps_photfit import config as C
from efsps_photfit.emulator import PhotEmulator
from efsps_photfit.model import FitModel

from minerva_nss.priors import read_prior_file                 # noqa: E402
from minerva_nss.priors.read_prior_file import EMULATOR        # noqa: E402
from minerva_nss.priors.apply_priors import apply_nss_priors   # noqa: E402


def build(phot, fix_z=None, z_window=None, priors=None, emu=None):
    """FitModel for one galaxy with the prior of a prior file.

    priors: a path, a read_prior_file.PriorFile, or None for prior_files/priors_production.toml. A catalogue
    redshift must already be resolved (PriorFile.resolve_redshift, as run_fits.py does).
    fix_z / z_window: a redshift override for analysis scripts, applied to the prior before
    building (PriorFile.with_redshift), so model.nss_prior_config, and any prior stored from
    it, shows what was used.

    The efsps table comes from the prior through efsps's own config, the parts efsps lacks
    through apply_priors.apply_nss_priors. The prior is checked against this emulator's inputs
    and trained ranges first.

    emu: an already loaded PhotEmulator to reuse (a worker loads one per process); used only
    if it is the production emulator file with exactly the photometry's bands, in order,
    otherwise the emulator is loaded here."""
    if not reusable_emulator(emu, phot.bands):
        emu = PhotEmulator(EMULATOR, bands=phot.bands, expected_md5=list(C.KNOWN_EMULATOR_MD5))
    cfg = read_prior_file.as_prior_file(priors, limits=read_prior_file.limits_of(emu))
    if read_prior_file.limits_of(emu) != cfg.limits:
        raise read_prior_file.PriorFileError("the prior config was checked against another "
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
