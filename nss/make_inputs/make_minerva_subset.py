"""Write a small MINERVA catalogue with only the requested rows: same columns, same units
(header TUNITs), so read_photometry.read_fits treats it exactly like the full catalogue. For
shipping test galaxies to Blanca without the 345,792-row file.

  python make_inputs/make_minerva_subset.py --out minerva_uds_test9.fits          (the 9 test galaxies)

The 15-galaxy set (the 9 plus the 6 AGN test galaxies), cut from n3.0_m3.1_v1.2.1 but
keeping only the v1.2 columns, i.e. no MIRI bands:
  python make_inputs/make_minerva_subset.py --catalog V121 --ids 9 agn \
      --columns-from minerva_uds_test9.fits --out minerva_uds_test15.fits
"""
import argparse

import numpy as np
from astropy.io import fits

import os

MINERVA_UDS = os.path.expanduser(
    "~/Surveys/MINERVA/UDS/catalogs/n3.0_v1.2/MINERVA-UDS_n3.0_v1.2_ACS+WEBB_Kf444w_SUPER_CATALOG.fits")

#: n3.0_m3.1_v1.2.1 adds MIRI columns (f770w..f1800w, which ARE emulator bands) and leaves
#: every v1.2 column identical, except that a missing z_spec is -99 instead of NaN (checked
#: 2026-11-09 for the 9 test ids). Subsets cut from it for tests use --columns-from
#: minerva_uds_test9.fits, so they keep the v1.2 (no-MIRI) band set.
MINERVA_UDS_V121 = ("/Volumes/DarkPhoenix/Surveys/MINERVA/UDS/catalogs/n3.0_m3.1_v1.2.1/"
                    "MINERVA-UDS_n3.0_m3.1_v1.2.1_ACS+WEBB_Kf444w_SUPER_CATALOG_wMIRI.fits")

#: the prospector-minerva timing/validation set (speedup_runs/blanca_test/make_taskfiles.sh)
MINERVA_TEST_IDS = ["1212906", "1174326", "1113001", "1169924", "1192179", "1198917",
                    "1241601", "1197855", "1152437"]

#: AGN test set (Wren, 2026-11-09). In the production spsv1.0 catalogue (log fagn uniform from
#: -5 to log 3), the first four go to low z with high fagn while eazy and spec-z agree on high z;
#: the last two are controls, at the right z but needing high fagn (logfagn_16 > 0).
MINERVA_AGN_FAIL_IDS = ["1200052", "1252985", "1079135", "1188204"]
MINERVA_AGN_CONTROL_IDS = ["1057478", "1171434"]
MINERVA_AGN_TEST_IDS = MINERVA_AGN_FAIL_IDS + MINERVA_AGN_CONTROL_IDS

ap = argparse.ArgumentParser()
ap.add_argument("--catalog", default=MINERVA_UDS,
                help="catalogue path; 'V121' = the n3.0_m3.1_v1.2.1 wMIRI catalogue")
ap.add_argument("--ids", nargs="+", default=MINERVA_TEST_IDS,
                help="ids; '9' = the 9 test galaxies, 'agn' = the 6 AGN test galaxies")
ap.add_argument("--columns-from", default=None,
                help="keep only this FITS table's columns (in its order)")
ap.add_argument("--out", required=True)
args = ap.parse_args()
if args.catalog == "V121":
    args.catalog = MINERVA_UDS_V121
ids_str = []
for i in args.ids:
    ids_str += MINERVA_TEST_IDS if i == "9" else MINERVA_AGN_TEST_IDS if i == "agn" else [i]

with fits.open(args.catalog, memmap=True) as hdul:
    hdu = hdul[1]
    ids = np.array([int(i) for i in ids_str])
    rows = np.flatnonzero(np.isin(hdu.data["id"], ids))
    found = set(int(v) for v in hdu.data["id"][rows])
    missing = [i for i in ids if int(i) not in found]
    if missing:
        raise SystemExit(f"id(s) {missing} not in {args.catalog}")
    if args.columns_from:
        with fits.open(args.columns_from) as ref:
            keep = ref[1].columns.names
        absent = [c for c in keep if c not in hdu.columns.names]
        if absent:
            raise SystemExit(f"columns {absent} of {args.columns_from} not in {args.catalog}")
        cols = fits.ColDefs([hdu.columns[c] for c in keep])
        sub = fits.BinTableHDU.from_columns(cols, nrows=len(rows))
        for c in keep:
            sub.data[c] = hdu.data[c][rows]
        for k in ("EXTNAME",):
            if k in hdu.header:
                sub.header[k] = hdu.header[k]
        dropped = [c for c in hdu.columns.names if c not in keep]
        sub.header["HISTORY"] = f"columns as in {args.columns_from}; dropped {len(dropped)}"
    else:
        sub = fits.BinTableHDU(data=hdu.data[rows], header=hdu.header)
    sub.header["HISTORY"] = f"subset of {args.catalog}: ids {' '.join(ids_str)}"
    fits.HDUList([fits.PrimaryHDU(header=hdul[0].header), sub]).writeto(args.out, overwrite=True)
print(f"wrote {args.out}: {len(rows)} rows of {args.catalog}")
