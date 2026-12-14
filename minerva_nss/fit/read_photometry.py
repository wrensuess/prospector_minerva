"""One photometry reader for the NSS fits: UNCOVER and MINERVA SUPER catalogues (FITS),
and the efsps-photfit CSV format.

FITS, both surveys (same layout, same units):
  - fluxes f_<band>, errors e_<band> in 10 nJy (AB zero point 28.9); the header unit
    '10**1 nJy' is checked, then converted to maggies;
  - bands via efsps_photfit.catalog.DR3_BAND_MAP (the same names as prospector_minerva's
    utils.filter_dictionary: F606W/F814W are ACS/WFC). A band the emulator lacks (MINERVA's
    F098M) is dropped, printed and listed in meta["dropped_bands"], never silently;
  - MIRI (F560W-F2550W) is EXCLUDED by default, although the emulator has those bands: the
    project's rule is to fit MIRI only when explicitly asked (include_miri=True; run_fits.py
    --include-miri). Excluded MIRI bands are printed and listed in meta["excluded_miri"].
    This matters for the catalogues that carry MIRI columns (e.g. UDS n3.0_m3.1_v1.2.1),
    which would otherwise add MIRI to the fit silently;
  - MIRI when asked: only from the mophongo SUPER catalogues, where f_/e_<band> are the
    mophongo photometry, f_/e_<band>_ap the aperture photometry and flag_mophongo_<band> == 0
    means fitted. A MIRI band counts only where flag_mophongo_<band> == 0, and its error is
    max(e_<band>, e_<band>_ap), because the mophongo errors are underestimated. A catalogue
    without flag_mophongo_<band> for a MIRI band is refused with include_miri (other MIRI
    catalogues have aperture photometry in f_<band>);
  - magnification: the 'mu' column if there is one (UNCOVER), else mu = 1 (MINERVA; UDS is
    not lensed). mu only scales the model fluxes;
  - mask (as prospector_minerva's load_obs, for both surveys): a band counts only if
    err > 0, flux finite, and not (flux < 0 and flux + 5 err < 0); masked bands get
    err = NaN, efsps's "missing".
Not copied from prospector: its error floor max(unc, 0.05 flux). The efsps likelihood adds
5% of the observed flux in quadrature (config.LIKELIHOOD) instead.

CSV: efsps_photfit.catalog.read_csv, unchanged (the format of uncover_test.csv).

Both: an object whose id is on more than one row is refused (REPEATED_ID); a catalogue must
list each object once.

    phot = read_photometry(path, ["1212906"])[0]       # efsps_photfit.catalog.Photometry
"""
import csv
import os
from collections import Counter
from typing import List, Sequence

import numpy as np

from efsps_photfit.catalog import (DR3_BAND_MAP, DR3_FITS_UNIT, FLUX_UNITS, IGNORED_BANDS,
                                   CatalogRefusal, Photometry, _norm_id, read_csv)

#: the end of the refusal of an id on several rows (run_fits records it as bad input)
REPEATED_ID = "a catalogue must list each object once."


def refuse_repeated(path, all_ids, want):
    """CatalogRefusal if an id of `want` (normalised) is on more than one row of `all_ids`."""
    n = Counter(all_ids)
    rep = [i for i in want if n[i] > 1]
    if rep:
        rows = {i: [r for r, v in enumerate(all_ids) if v == i] for i in rep[:5]}
        raise CatalogRefusal(f"{path}: id(s) on more than one row (rows from 0): {rows}; "
                             + REPEATED_ID)


#: JWST/MIRI imaging bands (efsps_photfit.catalog lists them among its JWST bands).
MIRI_BANDS = frozenset(("f560w", "f770w", "f1000w", "f1130w", "f1280w", "f1500w", "f1800w",
                        "f2100w", "f2550w"))

# The objects `ids` of a UNCOVER or MINERVA FITS catalogue, in that order (rules in the module
# docstring). Refuses missing ids, flux columns without errors, unexpected units and invalid mu.
def read_fits(path: str, ids: Sequence[str], verbose: bool = True,
              include_miri: bool = False) -> List[Photometry]:
    from astropy.io import fits
    fac = FLUX_UNITS["10nJy"]
    with fits.open(path, memmap=True) as hdul:
        hdu = hdul[1]
        cols, names = hdu.columns, hdu.columns.names
        shorts, bands, dropped, excluded_miri = [], [], [], []
        for n in names:
            if not n.startswith("f_"):
                continue
            s = n[2:]
            if s in IGNORED_BANDS:
                continue
            if s in MIRI_BANDS and not include_miri:
                excluded_miri.append(s)
                continue
            if s not in DR3_BAND_MAP:
                dropped.append(s)
                continue
            if "e_" + s not in names:
                raise CatalogRefusal(f"{path}: flux column {n} has no error column e_{s}.")
            if s in MIRI_BANDS and "flag_mophongo_" + s not in names:
                raise CatalogRefusal(f"{path}: MIRI band {s} has no flag_mophongo_{s}; MIRI is "
                                     "fitted only from the mophongo SUPER catalogues.")
            for c in [n] + ([f"e_{s}_ap"] if s in MIRI_BANDS and f"e_{s}_ap" in names else []):
                unit = (cols[c].unit or "").strip()
                if unit != DR3_FITS_UNIT:
                    raise CatalogRefusal(f"{path}: column {c} declares unit {unit!r}, not "
                                         f"{DR3_FITS_UNIT!r}; refusing to guess the conversion.")
            shorts.append(s)
            bands.append(DR3_BAND_MAP[s])
        if verbose and dropped:
            print(f"[photometry] {os.path.basename(path)}: no emulator band for {dropped}; "
                  "dropped.", flush=True)
        if verbose and excluded_miri:
            print(f"[photometry] {os.path.basename(path)}: MIRI bands {excluded_miri} "
                  "excluded (fit them only if explicitly asked: include_miri=True / "
                  "--include-miri).", flush=True)
        data = hdu.data
        all_ids = [_norm_id(v) for v in data["id"]]
        index = {v: i for i, v in enumerate(all_ids)}
        want = [_norm_id(i) for i in ids]
        missing = [i for i in want if i not in index]
        if missing:
            raise CatalogRefusal(f"{path}: id(s) {missing[:20]} not found.")
        refuse_repeated(path, all_ids, want)
        has_mu = "mu" in names
        out = []
        for i in want:
            r = index[i]
            row = data[r]
            flux = np.array([row["f_" + s] for s in shorts], dtype=float) * fac
            err = np.array([row["e_" + s] for s in shorts], dtype=float) * fac
            miri_ok = np.ones(len(shorts), bool)
            for k, s in enumerate(shorts):
                if s in MIRI_BANDS:          # only with include_miri (module docstring)
                    if f"e_{s}_ap" in names:
                        err[k] = np.fmax(err[k], float(row[f"e_{s}_ap"]) * fac)
                    fl = float(row["flag_mophongo_" + s])
                    miri_ok[k] = np.isfinite(fl) and fl == 0
            use = (err > 0) & np.isfinite(flux) & miri_ok
            neg = use & (flux < 0) & (flux + 5 * err < 0)
            n_neg = int(neg.sum())
            use &= ~neg
            err = np.where(use, err, np.nan)
            mu = float(row["mu"]) if has_mu else 1.0
            if not np.isfinite(mu) or mu <= 0:
                raise CatalogRefusal(f"{path}: object {i} has no valid magnification mu={mu}.")
            meta = {k: (float(row[k]) if np.issubdtype(np.asarray(row[k]).dtype, np.number)
                        else str(row[k]))
                    for k in ("use_phot", "z_phot", "z_spec", "flag_star", "flag_artifact",
                              "flag_lowsnr", "ra", "dec") if k in names}
            zs = meta.get("z_spec", np.nan)
            zc = zs if (np.isfinite(zs) and zs > 0) else meta.get("z_phot", None)
            meta.update(source=os.path.abspath(path), row=int(r), flux_unit="10nJy",
                        dropped_bands=dropped, masked_negative=n_neg,
                        excluded_miri=list(excluded_miri), include_miri=include_miri,
                        miri_rule=("mophongo, flag_mophongo == 0, e = max(e, e_ap)"
                                   if include_miri else None),
                        mu_source="catalog" if has_mu else "assumed 1 (no mu column)")
            out.append(Photometry(i, list(bands), flux, err, mu, zc, meta))
    return out


def _drop_miri(p: Photometry) -> Photometry:
    """Remove MIRI bands from a Photometry (CSV path), recording them in meta."""
    keep = [k for k, b in enumerate(p.bands)
            if not (b.startswith("jwst_") and b[5:] in MIRI_BANDS)]
    excl = [p.bands[k][5:] for k in range(len(p.bands)) if k not in keep]
    meta = dict(p.meta or {})
    meta.update(excluded_miri=excl, include_miri=False)
    if excl:
        print(f"[photometry] {p.id}: MIRI bands {excl} excluded (fit them only if explicitly "
              "asked: include_miri=True / --include-miri).", flush=True)
    return Photometry(p.id, [p.bands[k] for k in keep], np.asarray(p.flux)[keep],
                      np.asarray(p.err)[keep], p.mu, p.z_catalog, meta)


def read_photometry(path: str, ids: Sequence[str], include_miri: bool = False) -> List[Photometry]:
    """FITS (UNCOVER or MINERVA) via read_fits; CSV via efsps-photfit's read_csv.
    MIRI bands are excluded unless include_miri=True (see the module docstring)."""
    low = path.lower()
    if low.endswith((".fits", ".fit", ".fits.gz")):
        return read_fits(path, ids, include_miri=include_miri)
    if low.endswith(".csv"):
        out = read_csv(path, ids)
        with open(path, newline="") as fh:
            refuse_repeated(path, [_norm_id(r["id"]) for r in csv.DictReader(fh)],
                            [_norm_id(i) for i in ids])
        if not include_miri:
            return [_drop_miri(p) for p in out]
        if any(b.startswith("jwst_") and b[5:] in MIRI_BANDS for p in out for b in p.bands):
            raise CatalogRefusal(f"{path}: MIRI bands are fitted only from a MINERVA FITS catalogue, "
                                 "whose mophongo flag and aperture error the MIRI rule needs; a CSV "
                                 "has neither.")
        return out
    raise CatalogRefusal(f"{path}: unrecognised catalogue type (need .fits or .csv).")
