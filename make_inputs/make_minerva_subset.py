"""Write a small MINERVA catalogue with only the requested rows: same columns, same units
(header TUNITs), so read_photometry.read_fits treats it exactly like the full catalogue. For
shipping test galaxies to Blanca without the 345,792-row file.

The source is the UDS n3.0_m3.1_v1.2.1 catalogue under $MINERVA_SURVEYS (default
/Volumes/DarkPhoenix/Surveys/MINERVA). It has MIRI columns (f770w..f1800w, which are emulator
bands); the test subsets keep the band set of minerva_uds_test9.fits (no MIRI) with
--columns-from. Apart from the MIRI columns it equals the older n3.0_v1.2 catalogue the 9-galaxy
file was first cut from, except that a missing z_spec is -99 instead of NaN.

  python make_inputs/make_minerva_subset.py --ids 9 --columns-from minerva_uds_test9.fits --out t9.fits
  python make_inputs/make_minerva_subset.py --ids 9 agn --columns-from minerva_uds_test9.fits \
      --out minerva_uds_test15.fits          (the 9 test galaxies plus the 6 AGN test galaxies)
"""
import argparse
import os

import numpy as np
from astropy.io import fits

MINERVA_SURVEYS = os.environ.get("MINERVA_SURVEYS", "/Volumes/DarkPhoenix/Surveys/MINERVA")
MINERVA_UDS = os.path.join(MINERVA_SURVEYS, "UDS/catalogs/n3.0_m3.1_v1.2.1/"
                           "MINERVA-UDS_n3.0_m3.1_v1.2.1_ACS+WEBB_Kf444w_SUPER_CATALOG_wMIRI.fits")

#: the timing and validation set of the dynesty pipeline
MINERVA_TEST_IDS = ["1212906", "1174326", "1113001", "1169924", "1192179", "1198917",
                    "1241601", "1197855", "1152437"]

#: AGN test set. With the production log fagn prior (uniform from -5 to log 3) the first four go
#: to low z with high fagn while eazy and the spec-z agree on high z; the last two are controls,
#: at the right z but needing high fagn (logfagn_16 > 0).
MINERVA_AGN_FAIL_IDS = ["1200052", "1252985", "1079135", "1188204"]
MINERVA_AGN_CONTROL_IDS = ["1057478", "1171434"]
MINERVA_AGN_TEST_IDS = MINERVA_AGN_FAIL_IDS + MINERVA_AGN_CONTROL_IDS

ap = argparse.ArgumentParser()
ap.add_argument("--catalog", default=MINERVA_UDS, help="catalogue path (default the UDS v1.2.1 one)")
ap.add_argument("--ids", nargs="+", default=MINERVA_TEST_IDS,
                help="ids; '9' = the 9 test galaxies, 'agn' = the 6 AGN test galaxies")
ap.add_argument("--columns-from", default=None,
                help="keep only this FITS table's columns (in its order)")
ap.add_argument("--out", required=True)
args = ap.parse_args()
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
