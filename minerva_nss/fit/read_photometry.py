"""One photometry reader for the NSS fits: UNCOVER and MINERVA SUPER catalogues (FITS),
and the efsps-photfit CSV format.

Bands. Every catalogue band is in exactly one of four lists, defined below: BB (HST bands and
the JWST wide bands, with F410M), MB (the JWST medium bands), MIRI, and DROPPED (bands the
emulator lacks: F098M, F470N). A band set picks the lists a fit uses:
  bb          BB
  bb_mb       BB + MB (the default)
  bb_mb_miri  BB + MB + MIRI
A catalogue band in none of the four lists is refused (CatalogRefusal, a ValueError naming it):
a new band needs a decision, never a silent drop. DROPPED bands are printed and listed in
meta["dropped_bands"]; bands of the catalogue that the band set leaves out are listed in
meta["left_out_by_band_set"] (and its MIRI bands also in meta["excluded_miri"]).

Band names: the catalogue's short names map to the emulator's band names through
efsps_photfit.catalog.DR3_BAND_MAP (F606W/F814W are ACS/WFC), plus the WFC3/UVIS names with a
trailing "u" (f275wu, f336wu) that MINERVA's COSMOS and EGS catalogues use. A band column is
f_<band> (with its error e_<band>); f_<band>_ap next to f_<band> is that band's aperture
photometry, not a band; f_alma is ignored (efsps_photfit.catalog.IGNORED_BANDS).

FITS, both surveys (same layout, same units):
  - fluxes f_<band>, errors e_<band> in 10 nJy (AB zero point 28.9); the header unit
    '10**1 nJy' is checked, then converted to maggies;
  - MIRI only with band set bb_mb_miri, and only from the mophongo SUPER catalogues, where
    f_/e_<band> are the mophongo photometry, f_/e_<band>_ap the aperture photometry and
    flag_mophongo_<band> == 0 means fitted. A MIRI band counts only where
    flag_mophongo_<band> == 0, and its error is max(e_<band>, e_<band>_ap), because the
    mophongo errors are underestimated. A catalogue without flag_mophongo_<band> for a MIRI
    band is refused with bb_mb_miri (other MIRI catalogues have aperture photometry in
    f_<band>);
  - magnification: the 'mu' column if there is one (UNCOVER), else mu = 1 (MINERVA; UDS is
    not lensed). mu only scales the model fluxes;
  - mask (as prospector_minerva's load_obs, for both surveys): a band counts only if
    err > 0, flux finite, and not (flux < 0 and flux + 5 err < 0); masked bands get
    err = NaN, efsps's "missing".
Not copied from prospector: its error floor max(unc, 0.05 flux). The efsps likelihood adds
5% of the observed flux in quadrature (config.LIKELIHOOD) instead.

CSV: efsps_photfit.catalog.read_csv (the format of uncover_test.csv), then the band set; MIRI
from a CSV is refused (it has no mophongo flag and aperture error).

Both: an object whose id is on more than one row is refused (REPEATED_ID); a catalogue must
list each object once. `bands` (a list of emulator bands) keeps exactly those bands of the band
set, in catalogue order, and refuses one the catalogue's band set does not have: postprocessing
uses it to rebuild an older fit with exactly its bands.

    phot = read_photometry(path, ["1212906"])[0]       # efsps_photfit.catalog.Photometry
    filters, dropped, left_out = catalog_filters(path, "bb_mb")   # header only, no data
"""
import csv
import os
from collections import Counter
from typing import List, Optional, Sequence

import numpy as np

from minerva_nss.utils import BAND_SET_NAMES, add_efsps_to_path
add_efsps_to_path()
from efsps_photfit.catalog import (DR3_BAND_MAP, DR3_FITS_UNIT, FLUX_UNITS,      # noqa: E402
                                   IGNORED_BANDS, CatalogRefusal, Photometry, _norm_id, read_csv)

#: the end of the refusal of an id on several rows (run_fits records it as bad input)
REPEATED_ID = "a catalogue must list each object once."

# ------------------------------------------------------------------ band lists
#: HST bands and the JWST wide bands (with F410M). f275wu/f336wu: MINERVA's names of the
#: WFC3/UVIS bands. f475w maps to the emulator's WFC3/UVIS F475W, the only F475W curve it has
#: (COSMOS's F475W is ACS/WFC).
BB = ("f275w", "f275wu", "f336w", "f336wu", "f475w",
      "f435w", "f606w", "f775w", "f814w", "f850lp",
      "f105w", "f110w", "f125w", "f140w", "f160w",
      "f070w", "f090w", "f115w", "f150w", "f200w", "f277w", "f356w", "f444w", "f410m")
#: JWST/NIRCam medium bands
MB = ("f140m", "f162m", "f182m", "f210m", "f250m", "f300m", "f335m", "f360m", "f430m", "f460m",
      "f480m")
#: JWST/MIRI imaging bands
MIRI = ("f560w", "f770w", "f1000w", "f1130w", "f1280w", "f1500w", "f1800w", "f2100w", "f2550w")
#: catalogue bands the emulator lacks: never fitted
DROPPED = ("f098m", "f470n")
#: the MIRI bands as a set (other code tests membership of a short name)
MIRI_BANDS = frozenset(MIRI)

#: band set -> the lists it fits (names: utils.BAND_SET_NAMES, which fit names use)
BAND_SETS = dict(zip(BAND_SET_NAMES, (("BB",), ("BB", "MB"), ("BB", "MB", "MIRI"))))
DEFAULT_BAND_SET = "bb_mb"
#: how MIRI bands are read (meta["miri_rule"] and the run manifest)
MIRI_RULE = "mophongo, flag_mophongo == 0, e = max(e, e_ap)"
#: why a DROPPED band is not fitted
DROPPED_REASON = "no emulator band"

_LISTS = {"BB": BB, "MB": MB, "MIRI": MIRI}
#: catalogue short name -> its list ("BB", "MB", "MIRI")
BAND_LIST_OF = {s: name for name, bands in _LISTS.items() for s in bands}
#: catalogue short name -> emulator band (a trailing "u" marks WFC3/UVIS: the emulator's
#: wfc3_uvis_* band of the name without it)
EMULATOR_BAND = {s: DR3_BAND_MAP[s[:-1] if s.endswith("wu") else s] for s in BAND_LIST_OF}
#: emulator band -> its list (for catalogues that name bands by their emulator names: CSV)
LIST_OF_EMULATOR_BAND = {EMULATOR_BAND[s]: name for s, name in BAND_LIST_OF.items()}


def check_band_set(band_set):
    """The band set's name, or ValueError for an unknown one."""
    if band_set not in BAND_SETS:
        raise ValueError(f"unknown band set {band_set!r}: one of {', '.join(BAND_SETS)}")
    return band_set


def band_columns(names, band_set=DEFAULT_BAND_SET):
    """The bands of a catalogue with column names `names` under `band_set`, without reading
    data. -> (filters, dropped, left_out):
      filters   [{"column": short name, "emulator_band", "set": "BB" | "MB" | "MIRI"}] of the
                bands the band set fits, in column order;
      dropped   {short name: reason} of the DROPPED bands present;
      left_out  short names of the bands present that the band set leaves out.
    A band column in none of BB, MB, MIRI, DROPPED is refused (CatalogRefusal). Band columns
    are f_<band>, except f_<band>_ap next to f_<band> (aperture photometry) and ignored ones
    (f_alma); <band> may also be an emulator band name (CSV)."""
    use = BAND_SETS[check_band_set(band_set)]
    names = list(names)
    have = set(names)
    filters, dropped, left_out, unknown = [], {}, [], []
    for n in names:
        if not n.startswith("f_"):
            continue
        s = n[2:]
        if s in IGNORED_BANDS or (s.endswith("_ap") and "f_" + s[:-3] in have):
            continue
        if s in DROPPED:
            dropped[s] = DROPPED_REASON
            continue
        if s in BAND_LIST_OF:
            kind, emu = BAND_LIST_OF[s], EMULATOR_BAND[s]
        elif s in LIST_OF_EMULATOR_BAND:
            kind, emu = LIST_OF_EMULATOR_BAND[s], s
        else:
            unknown.append(s)
            continue
        if kind in use:
            filters.append({"column": s, "emulator_band": emu, "set": kind})
        else:
            left_out.append(s)
    if unknown:
        raise CatalogRefusal(f"band column(s) {['f_' + s for s in unknown]} are in none of the band "
                             "lists (BB, MB, MIRI, DROPPED in read_photometry.py): a new band needs "
                             "a decision, refusing rather than dropping it")
    return filters, dropped, left_out


def catalog_columns(path):
    """The column names of a FITS (first table) or CSV catalogue, from its header only."""
    low = path.lower()
    if low.endswith((".fits", ".fit", ".fits.gz")):
        from astropy.io import fits
        with fits.open(path, memmap=True) as hdul:
            return list(hdul[1].columns.names)
    if low.endswith(".csv"):
        with open(path, newline="") as fh:
            return next(csv.reader(fh))
    raise CatalogRefusal(f"{path}: unrecognised catalogue type (need .fits or .csv).")


def catalog_filters(path, band_set=DEFAULT_BAND_SET):
    """band_columns of a catalogue file, from its header only (no data read)."""
    return band_columns(catalog_columns(path), band_set)


def _keep_exact(path, shorts, bands, want):
    """The positions in (shorts, bands) of the emulator bands `want` (catalogue order); refuses
    a band of `want` that is not among `bands`."""
    absent = [b for b in want if b not in bands]
    if absent:
        raise CatalogRefusal(f"{path}: band(s) {absent} asked for are not among this catalogue's "
                             f"bands of the band set ({bands})")
    return [k for k, b in enumerate(bands) if b in set(want)]


def refuse_repeated(path, all_ids, want):
    """CatalogRefusal if an id of `want` (normalised) is on more than one row of `all_ids`."""
    n = Counter(all_ids)
    rep = [i for i in want if n[i] > 1]
    if rep:
        rows = {i: [r for r, v in enumerate(all_ids) if v == i] for i in rep[:5]}
        raise CatalogRefusal(f"{path}: id(s) on more than one row (rows from 0): {rows}; "
                             + REPEATED_ID)


def _report(path, dropped, left_out, band_set):
    name = os.path.basename(path)
    if dropped:
        print(f"[photometry] {name}: no emulator band for {sorted(dropped)}; dropped.", flush=True)
    if left_out:
        print(f"[photometry] {name}: bands {left_out} left out by band set {band_set}.",
              flush=True)


# The objects `ids` of a UNCOVER or MINERVA FITS catalogue, in that order (rules in the module
# docstring). Refuses missing ids, flux columns without errors, unexpected units and invalid mu.
def read_fits(path: str, ids: Sequence[str], verbose: bool = True,
              band_set: str = DEFAULT_BAND_SET,
              bands: Optional[Sequence[str]] = None) -> List[Photometry]:
    from astropy.io import fits
    fac = FLUX_UNITS["10nJy"]
    with fits.open(path, memmap=True) as hdul:
        hdu = hdul[1]
        cols, names = hdu.columns, hdu.columns.names
        filters, dropped, left_out = band_columns(names, band_set)
        shorts = [f["column"] for f in filters]
        ebands = [f["emulator_band"] for f in filters]
        if bands is not None:
            keep = _keep_exact(path, shorts, ebands, bands)
            shorts, ebands = [shorts[k] for k in keep], [ebands[k] for k in keep]
        for s in shorts:
            if "e_" + s not in names:
                raise CatalogRefusal(f"{path}: flux column f_{s} has no error column e_{s}.")
            if s in MIRI_BANDS and "flag_mophongo_" + s not in names:
                raise CatalogRefusal(f"{path}: MIRI band {s} has no flag_mophongo_{s}; MIRI is "
                                     "fitted only from the mophongo SUPER catalogues.")
            for c in ["f_" + s] + ([f"e_{s}_ap"] if s in MIRI_BANDS and f"e_{s}_ap" in names else []):
                unit = (cols[c].unit or "").strip()
                if unit != DR3_FITS_UNIT:
                    raise CatalogRefusal(f"{path}: column {c} declares unit {unit!r}, not "
                                         f"{DR3_FITS_UNIT!r}; refusing to guess the conversion.")
        if verbose:
            _report(path, dropped, left_out, band_set)
        excluded_miri = [s for s in left_out if s in MIRI_BANDS]
        fits_miri = any(s in MIRI_BANDS for s in shorts)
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
                if s in MIRI_BANDS:          # only with band set bb_mb_miri (module docstring)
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
            # numbers and logicals as numbers (COSMOS stores use_phot as a FITS logical column)
            meta = {k: (float(row[k]) if (np.issubdtype(np.asarray(row[k]).dtype, np.number)
                                          or np.asarray(row[k]).dtype == bool)
                        else str(row[k]))
                    for k in ("use_phot", "z_phot", "z_spec", "flag_star", "flag_artifact",
                              "flag_lowsnr", "ra", "dec") if k in names}
            zs = meta.get("z_spec", np.nan)
            zc = zs if (np.isfinite(zs) and zs > 0) else meta.get("z_phot", None)
            meta.update(source=os.path.abspath(path), row=int(r), flux_unit="10nJy",
                        band_set=band_set, dropped_bands=list(dropped),
                        left_out_by_band_set=list(left_out), excluded_miri=excluded_miri,
                        masked_negative=n_neg, miri_rule=MIRI_RULE if fits_miri else None,
                        mu_source="catalog" if has_mu else "assumed 1 (no mu column)")
            if bands is not None:
                meta["bands_requested"] = list(bands)
            out.append(Photometry(i, list(ebands), flux, err, mu, zc, meta))
    return out


def _band_set_of_csv(path, p: Photometry, band_set, bands) -> Photometry:
    """The band set (and `bands`, if given) applied to a Photometry read from a CSV."""
    use = BAND_SETS[band_set]
    kinds = [LIST_OF_EMULATOR_BAND.get(b) for b in p.bands]
    if any(k == "MIRI" for k in kinds) and "MIRI" in use:
        raise CatalogRefusal(f"{path}: MIRI bands are fitted only from a MINERVA FITS catalogue, "
                             "whose mophongo flag and aperture error the MIRI rule needs; a CSV "
                             "has neither.")
    keep = [k for k, kind in enumerate(kinds) if kind in use]
    left = [p.bands[k] for k in range(len(p.bands)) if k not in keep]
    ebands = [p.bands[k] for k in keep]
    if bands is not None:
        sub = _keep_exact(path, ebands, ebands, bands)
        keep = [keep[k] for k in sub]
    meta = dict(p.meta or {})
    meta.update(band_set=band_set, dropped_bands=[], left_out_by_band_set=left,
                excluded_miri=[b for b in left if LIST_OF_EMULATOR_BAND.get(b) == "MIRI"],
                miri_rule=None)
    if bands is not None:
        meta["bands_requested"] = list(bands)
    if left:
        print(f"[photometry] {p.id}: bands {left} left out by band set {band_set}.", flush=True)
    return Photometry(p.id, [p.bands[k] for k in keep], np.asarray(p.flux)[keep],
                      np.asarray(p.err)[keep], p.mu, p.z_catalog, meta)


def read_photometry(path: str, ids: Sequence[str], band_set: str = DEFAULT_BAND_SET,
                    bands: Optional[Sequence[str]] = None) -> List[Photometry]:
    """FITS (UNCOVER or MINERVA) via read_fits; CSV via efsps-photfit's read_csv. The bands are
    those of `band_set` (bb, bb_mb, bb_mb_miri; MIRI only with bb_mb_miri), and exactly
    `bands` of them if given (see the module docstring)."""
    check_band_set(band_set)
    low = path.lower()
    if low.endswith((".fits", ".fit", ".fits.gz")):
        return read_fits(path, ids, band_set=band_set, bands=bands)
    if low.endswith(".csv"):
        band_columns(catalog_columns(path), band_set)      # refuses a band in no list
        out = read_csv(path, ids)
        with open(path, newline="") as fh:
            refuse_repeated(path, [_norm_id(r["id"]) for r in csv.DictReader(fh)],
                            [_norm_id(i) for i in ids])
        return [_band_set_of_csv(path, p, band_set, bands) for p in out]
    raise CatalogRefusal(f"{path}: unrecognised catalogue type (need .fits or .csv).")
