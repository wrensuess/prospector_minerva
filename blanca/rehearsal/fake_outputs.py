"""Outputs shaped like run_fits.py's and generate_spectra.py's, made in a few ms, for the local
rehearsal of the job script (rehearse.py). They pass pipeline_status.py's checks (format
version, draw count, shapes, logZ matching the json); the numbers mean nothing."""
import json
import os
import sys
import zlib

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from minerva_nss.production_run import pipeline_status as PS   # noqa: E402
from minerva_nss.products import posterior_store              # noqa: E402

NAMES = ["zred", "logmass", "dust2"]
NB = 5


def fake_logz(gid):
    return 100.0 + (zlib.crc32(str(gid).encode()) % 1000) / 10.0


def _atomic(path, write):
    tmp = f"{path}.tmp.{os.getpid()}"
    write(tmp)
    fd = os.open(tmp, os.O_RDONLY)
    os.fsync(fd)
    os.close(fd)
    os.replace(tmp, path)


def write_json(path, d):
    def w(tmp):
        with open(tmp, "w") as fh:
            json.dump(d, fh, indent=1)
    _atomic(path, w)


def write_post(path, logz):
    def w(tmp):
        pc = np.array([2.5, 16., 50., 84., 97.5])
        with h5py.File(tmp, "w") as f:
            f.attrs.update({"format_version": PS.FORMAT_VERSION, "logZ": logz, "percents": pc,
                            "spectra": "not computed", "id": "0", "logZ_err": 0.1, "ess": 100.0})
            nrow = 50                                      # the stored posterior's rows, as postprocess writes them
            rng = np.random.default_rng(zlib.crc32(path.encode()))
            store = posterior_store.build_store(rng.uniform(1, 2, (4 * nrow, len(NAMES))), np.ones(4 * nrow),
                                                -1.0 - np.arange(4 * nrow), NAMES, nrow)
            posterior_store.write_store_h5(f.create_group("posterior"), store, logz, 0.1,
                                           {k: np.ones(nrow) for k in posterior_store.DERIVED},
                                           np.arange(nrow, dtype=np.float32) + 1)
            d = f.create_group("draws")
            d.create_dataset("rows", data=np.sort(np.arange(PS.N_DRAWS) % nrow).astype(np.uint16))
            p = f.create_group("percentiles")
            for n in NAMES:
                p.create_dataset(n, data=np.ones(len(pc)))
            b = f.create_group("bestfit")
            b.create_dataset("theta", data=np.ones(len(NAMES)))
            b.attrs["names"] = json.dumps(NAMES)
            b.create_dataset("model_flux", data=np.ones(NB))
            f.create_dataset("model_flux_percentiles", data=np.ones((NB, len(pc))))
            o = f.create_group("obs")
            o.create_dataset("bands", data=np.array([f"b{i}" for i in range(NB)], dtype=h5py.string_dtype()))
            for k in ("flux", "err"):
                o.create_dataset(k, data=np.ones(NB))
            o.create_dataset("valid", data=np.array([1, 1, 1, 0, 1], np.int8))
            f.create_group("fit").attrs["summary_json"] = json.dumps({"logZ": logz, "n_bands_used": 4})
    _atomic(path, w)


def add_spectra(path):
    """What generate_spectra.process does to a _post.h5, in the same way: a temporary copy, the
    spectra datasets added, fsync, rename."""
    import shutil
    tmp = f"{path}.spectra_tmp.{os.getpid()}"
    shutil.copy2(path, tmp)
    try:
        with h5py.File(tmp, "r+") as f:
            npc = len(f.attrs["percents"])
            g = f.create_group("spectra")
            g.attrs["wavelength_sha1"] = "0" * 40
            g.create_dataset("bestfit", data=np.ones(20, np.float32))
            g.create_dataset("percentiles", data=np.ones((20, 3), np.float32))
            g["percentiles"].attrs["percents"] = np.array([15.9, 50, 84.1])
            f["draws"].create_dataset("rest_mags", data=np.ones((PS.N_DRAWS, 10), np.float32))
            f["percentiles"].create_dataset("rest_UVJugi_colors", data=np.ones((4, npc)))
            f.attrs["spectra"] = PS.SPECTRA_DONE + " (rehearsal stub)"
        fd = os.open(tmp, os.O_RDONLY)
        os.fsync(fd)
        os.close(fd)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return "done (stub)"
