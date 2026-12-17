"""Refusals that must come early and plainly, and what the outputs record (about 30 s; parts 1c
and 1d need $NSS_PRIVATE/catalogs/minerva_uds_test9.fits, otherwise they are skipped):

 1. An id on more than one catalogue row (CSV and FITS): the photometry reader and the
    catalogue-redshift look-up refuse it, and run_fits records it as bad input. A non-numeric
    id in an integer id column is a BadRedshift, not a crash.
 2. A CSV catalogue with MIRI bands and band set bb_mb_miri: refused (the MIRI rule needs the mophongo
    flag and aperture error, which a CSV does not have).
 3. run_fits.fit_one refuses --mass-coord marginal with --mass-prior exact before it reads the
    catalogue (a setup error must not write a bad-input file for the galaxy).
 4. The engine key has named fields, and the fit summary's engine key is written from them.
 5. generate_spectra.enable_fast_lines refuses an object that is not a SpecModel.
 6. generate_spectra.code_record has the E-FSPS commit and the nss / efsps-photfit versions.
 7. postprocess.SPECTRA_STATUS says the spectra are added by generate_spectra.py.
 8. make_catalog finds the 16th/50th/84th percentile columns from the files' percentiles, and a
    file with other percentiles does not share the common layout.
 9. No private efsps-photfit function and no private attribute of the JAX prior transform is
    used across files (apply_priors.py, mass_and_redshift_priors.py,
    mass_integrated_likelihood.py).

    python tests/test_refusals_and_records.py        -> ends RESULT: PASS or RESULT: FAIL
"""
import argparse
import contextlib
import csv
import io
import json
import os
import re
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
from minerva_nss.priors import read_prior_file as FC          # noqa: E402
from minerva_nss.fit.read_photometry import read_photometry   # noqa: E402
from minerva_nss.utils import DATA_DIR                        # noqa: E402
from efsps_photfit.catalog import CatalogRefusal              # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


tmp = tempfile.mkdtemp()
quiet = contextlib.redirect_stdout(io.StringIO())

# 1. repeated ids ------------------------------------------------------------------------------
from minerva_nss.fit import run_fits   # noqa: E402


def refused(fn, kind):
    try:
        with quiet:
            fn()
        return None
    except kind as e:
        return e


rows = list(csv.DictReader(open(os.path.join(DATA_DIR, "uncover_test.csv"))))
gid, other = rows[0]["id"], rows[1]["id"]
pd = os.path.join(tmp, "dup.csv")
with open(pd, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows + [dict(rows[0], z="4.321")])
e1 = refused(lambda: read_photometry(pd, [gid]), CatalogRefusal)
e2 = refused(lambda: FC.catalog_value(pd, gid, "z"), FC.BadRedshift)
with quiet:
    ok_other = read_photometry(pd, [other])[0].id == other and FC.catalog_value(pd, other, "z") > 0
check("1a CSV, an id on two rows: the photometry reader and the redshift look-up refuse it; "
      "other ids are read", e1 is not None and e2 is not None and "each object once" in str(e1)
      and "each object once" in str(e2) and ok_other, f"{e1!r}")
args = run_fits.build_parser().parse_args(
    ["--catalog", pd, "--id", gid, "--priors", "minerva_nss/prior_files/priors_production.toml",
     "--out", tmp])
with quiet:
    run_fits.fit_one(args, t_fit0=0.0, elapsed_from="test")
bad = [os.path.join(tmp, n) for n in os.listdir(tmp) if n.startswith(gid + "_") and n.endswith(".json")]
js = json.load(open(bad[0])) if len(bad) == 1 else {}
check("1b run_fits records a repeated id as bad input (once, not retried), naming the rows",
      js.get("status") == "bad_input" and "each object once" in js.get("reason", ""),
      js.get("reason", f"{bad}"))
for f in bad:
    os.remove(f)
t9 = os.path.join(os.environ.get("NSS_PRIVATE", ""), "catalogs", "minerva_uds_test9.fits")
if os.environ.get("NSS_PRIVATE") and os.path.exists(t9):
    import warnings
    from astropy.io.fits.verify import VerifyWarning
    from astropy.table import Table, vstack
    warnings.simplefilter("ignore", VerifyWarning)    # MINERVA's long header keywords
    t = Table.read(t9)
    fid, fother = str(t["id"][0]), str(t["id"][1])
    p = os.path.join(tmp, "dup.fits")
    vstack([t, t[:1]]).write(p)
    e1 = refused(lambda: read_photometry(p, [fid]), CatalogRefusal)
    e2 = refused(lambda: FC.catalog_value(p, fid, "z_spec"), FC.BadRedshift)
    with quiet:
        ok_other = read_photometry(p, [fother])[0].id == fother
    check("1c FITS (MINERVA), an id on two rows: both readers refuse it; other ids are read",
          e1 is not None and e2 is not None and run_fits._per_object_refusal(e1) and ok_other,
          f"{e1!r}")
    e3 = refused(lambda: FC.catalog_value(t9, "abc", "z_spec"), Exception)
    check("1d a non-numeric id in an integer id column: BadRedshift (not found), not a crash",
          isinstance(e3, FC.BadRedshift), repr(e3))
else:
    print("  skip 1c, 1d: $NSS_PRIVATE/catalogs/minerva_uds_test9.fits not found")

# 2. CSV + MIRI --------------------------------------------------------------------------------
pm = os.path.join(tmp, "miri.csv")
with open(pm, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]) + ["f_f770w", "e_f770w"])
    w.writeheader()
    for r in rows:
        w.writerow({**r, "f_f770w": "100.0", "e_f770w": "10.0"})
try:
    with quiet:
        read_photometry(pm, [rows[0]["id"]], band_set="bb_mb_miri")
    got = None
except CatalogRefusal as e:
    got = e
with quiet:
    no_miri = read_photometry(pm, [rows[0]["id"]])[0]
check("2a a CSV with a MIRI band and band set bb_mb_miri: refused; with bb_mb it is left out",
      got is not None and "MIRI" in str(got) and "jwst_f770w" not in no_miri.bands, repr(got))

# 3. fit_one: refusal before the catalogue is read --------------------------------------------
args = run_fits.build_parser().parse_args(
    ["--catalog", os.path.join(tmp, "no_such_catalogue.fits"), "--id", "1",
     "--priors", "minerva_nss/prior_files/priors_efsps_original.toml",
     "--mass-coord", "marginal", "--mass-prior", "exact", "--out", tmp])
try:
    with quiet:
        run_fits.fit_one(args, t_fit0=0.0, elapsed_from="test")
    got = None
except BaseException as e:                     # noqa: BLE001
    got = e
check("3a --mass-coord marginal with --mass-prior exact: refused before the catalogue is read",
      isinstance(got, SystemExit) and "needs --mass-prior tabulated" in str(got)
      and not [n for n in os.listdir(tmp) if n.endswith(".json")], repr(got))

# 4. engine key ----------------------------------------------------------------------------------
from minerva_nss.fit import fit_engine as FE    # noqa: E402
from minerva_nss.fit.build_model import build   # noqa: E402
with quiet:
    model = build(read_photometry(os.path.join(DATA_DIR, "uncover_test.csv"), ["58858"])[0])
key = FE.engine_key(model, "marginal", 100, 10, 32, 1000)
check("4a the engine key has named fields (strategy, emulator md5, ...)",
      key.strategy == "async" and key.n_live == 100 and key.emulator_md5 == model.emu.md5
      and key == tuple(key) and "strategy" in key._asdict(), f"{key._fields}")

# 5. fast lines ----------------------------------------------------------------------------------
from minerva_nss.products import generate_spectra as GS   # noqa: E402
try:
    GS.enable_fast_lines(argparse.Namespace())
    got = None
except Exception as e:                         # noqa: BLE001
    got = e
check("5a enable_fast_lines refuses an object that is not a SpecModel (ValueError)",
      isinstance(got, ValueError), repr(got))

# 6. spectra provenance -------------------------------------------------------------------------
rec = GS.code_record()
check("6a the spectra record the E-FSPS commit and the nss / efsps-photfit versions",
      {"efsps_src", "efsps_git", "code"} <= set(rec) and "git" in rec["code"]
      and "efsps_commit" in rec["code"], f"{ {k: rec[k] for k in ('efsps_git',)} }")

# 7. spectra status in a fresh _post.h5 ---------------------------------------------------------
from minerva_nss.products import postprocess as PP   # noqa: E402
check("7a postprocess.SPECTRA_STATUS: not computed yet, added by generate_spectra.py",
      not PP.SPECTRA_STATUS.startswith(GS.DONE) and "generate_spectra.py" in PP.SPECTRA_STATUS,
      PP.SPECTRA_STATUS)

# 8. catalogue percentile columns ---------------------------------------------------------------
from minerva_nss.products import make_catalog as MC   # noqa: E402
ok = MC.percentile_columns(PP.PERCENTS) == (2, 3, 4)
try:
    MC.percentile_columns([5, 50, 95])
    refused = False
except SystemExit:
    refused = True
r1 = {"bands": ["a"], "chains": np.zeros((3, 2)), "chain_cols": ["x", "y"], "percents": PP.PERCENTS}
r2 = dict(r1, percents=np.array([5.0, 16.0, 50.0, 84.0, 95.0]))
check("8a the _16/_50/_84 columns come from the files' percentiles; others refused; part of the layout",
      ok and refused and MC.layout_key(r1) != MC.layout_key(r2))

# 9. no private names across files ---------------------------------------------------------------
src_p = (open("minerva_nss/priors/apply_priors.py").read()
         + open("minerva_nss/priors/mass_and_redshift_priors.py").read())
src_m = open("minerva_nss/fit/mass_integrated_likelihood.py").read()
priv_p = re.findall(r"\bP\._[a-z]\w*", src_p)
priv_m = re.findall(r"\bpt\._[a-z]\w*", src_m)
check("9a no private efsps-photfit function in apply_priors.py or mass_and_redshift_priors.py, "
      "no private attribute of the JAX prior transform in mass_integrated_likelihood.py",
      not priv_p and not priv_m, f"{priv_p} {priv_m}")

print(f"\nRESULT: {'FAIL' if FAILS else 'PASS'}" + (f" ({len(FAILS)} failed: {FAILS})" if FAILS else ""))
