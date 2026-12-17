"""Tests of the band sets (read_photometry.py), the run config (production_run/run_config.py)
and run_fits.py --config-used, on small made-up catalogues in a temporary folder; no fit is run
(about 1 min):

 1. the band lists: BB, MB, MIRI, DROPPED exactly as defined; every efsps-photfit band name in a
    list; the WFC3/UVIS names f275wu, f336wu map to wfc3_uvis_f275w/f336w, f475w to the UVIS
    curve; the band sets' names are utils.BAND_SET_NAMES;
 2. band columns: a column in no list refused; aperture columns (f_<band>_ap) are not bands; MIRI
    only with bb_mb_miri; bb leaves the medium bands out; the reader's meta records the band set
    and what it left out; `bands` keeps exactly those bands and refuses an absent one; a logical
    use_phot column (COSMOS) reads as 1 / 0, in the reader as in the config; a CSV
    follows the band set; postprocessing reruns read an older json's bands as the old reader did;
 3. the three production catalogues' headers give the expected band lists per band set, and the
    UDS benchmark subset's bb_mb bands are the UDS BB + MB bands (only when $MINERVA_SURVEYS and
    $NSS_PRIVATE are there; otherwise SKIP);
 4. the config: hash stable and independent of `written`, an edited one refused on load;
    write's refusals (another seed, a prior name ending in a band set's name, an id not in the
    catalogue, use_phot != 1, a dirty tree without --allow-dirty); the production prior's hash
    is the one a fit stores as prior.file_sha256 (computed from the file, never written here);
 5. run_fits --config-used refuses before any work, writing nothing: an option that differs, the
    band set, another catalogue, other band columns, an edited prior file, another seed, other
    code / efsps-photfit / emulator / libraries / NSS_EMU_DTYPE, an edited config,
    --include-miri; use_phot != 1 is bad input, recording the config and the band set;
 6. the worker with --config-used: an item named without the band set, an item at another seed
    (rc 1, the worker goes on) and a use_phot = 0 galaxy (bad input, rc 0); a conflicting option
    stops the worker before any claim;
 7. check_fit_record on fit JSONs and shard index entries; check_tasklist; check_catalog;
    the check command; the settings command; the job's start check (check --job: the catalogues'
    sha256 once per run, a worker option the config fixes otherwise);
 8. the spot check: ~1% of 100k ids, stable, independent of order; its task list and config
    (seed 1, run <run>_seed1, spot_check_of).

    python tests/test_run_config.py        -> ends RESULT: PASS or RESULT: FAIL
"""
import contextlib
import copy
import csv
import glob
import io
import json
import os
import random
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
from minerva_nss import utils as U                                       # noqa: E402
from minerva_nss.fit import read_photometry as RP                        # noqa: E402
from minerva_nss.production_run import run_config as RC                # noqa: E402
from minerva_nss.provenance import code_version                         # noqa: E402
from efsps_photfit.catalog import DR3_BAND_MAP, CatalogRefusal           # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


def raises(fn, kind=Exception):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn()
        return None
    except kind as e:
        return e


tmp = tempfile.mkdtemp(prefix="test_run_config_")

# 1. band lists ------------------------------------------------------------------------------
print("1. band lists")
check("1a BB, MB, MIRI, DROPPED as defined",
      RP.BB == ("f275w", "f275wu", "f336w", "f336wu", "f475w", "f435w", "f606w", "f775w", "f814w",
                "f850lp", "f105w", "f110w", "f125w", "f140w", "f160w", "f070w", "f090w", "f115w",
                "f150w", "f200w", "f277w", "f356w", "f444w", "f410m")
      and RP.MB == ("f140m", "f162m", "f182m", "f210m", "f250m", "f300m", "f335m", "f360m",
                    "f430m", "f460m", "f480m")
      and RP.MIRI == ("f560w", "f770w", "f1000w", "f1130w", "f1280w", "f1500w", "f1800w",
                      "f2100w", "f2550w")
      and RP.DROPPED == ("f098m", "f470n"))
check("1b every efsps-photfit band name is in BB, MB or MIRI, and every list band maps to one of "
      "its emulator bands", set(DR3_BAND_MAP) <= set(RP.BAND_LIST_OF)
      and set(RP.EMULATOR_BAND.values()) == set(DR3_BAND_MAP.values()))
check("1c UVIS: f275wu, f336wu -> wfc3_uvis_f275w, wfc3_uvis_f336w; f475w -> wfc3_uvis_f475w",
      RP.EMULATOR_BAND["f275wu"] == "wfc3_uvis_f275w" and RP.EMULATOR_BAND["f336wu"] == "wfc3_uvis_f336w"
      and RP.EMULATOR_BAND["f475w"] == "wfc3_uvis_f475w" and RP.BAND_LIST_OF["f275wu"] == "BB")
check("1d band sets: bb = BB, bb_mb = BB + MB, bb_mb_miri = BB + MB + MIRI; names = utils'",
      RP.BAND_SETS == {"bb": ("BB",), "bb_mb": ("BB", "MB"), "bb_mb_miri": ("BB", "MB", "MIRI")}
      and tuple(RP.BAND_SETS) == U.BAND_SET_NAMES and RP.DEFAULT_BAND_SET == "bb_mb")

# 2. band columns and the reader --------------------------------------------------------------
print("2. band columns and the reader")
from astropy.table import Table   # noqa: E402

UNIT = "10**1 nJy"
BANDS = ["f275wu", "f435w", "f140m", "f444w", "f098m", "f770w"]


def fake_catalog(path, ids, use_phot, extra_band=None, use_phot_dtype=np.int64):
    """A MINERVA-like FITS catalogue: BANDS (+ extra_band), the MIRI band's aperture and
    mophongo flag columns, use_phot (use_phot_dtype: bool as in COSMOS, a FITS logical column)
    and z_spec; fluxes 100 +- 10 (10 nJy)."""
    t = Table()
    t["id"] = np.array(ids, dtype=np.int64)
    t["use_phot"] = np.array(use_phot, dtype=use_phot_dtype)
    t["z_spec"] = np.full(len(ids), 1.5)
    for b in BANDS + ([extra_band] if extra_band else []):
        t["f_" + b] = np.full(len(ids), 100.0)
        t["f_" + b].unit = UNIT
        t["e_" + b] = np.full(len(ids), 10.0)
        t["e_" + b].unit = UNIT
    for c in ("f_f770w_ap", "e_f770w_ap"):
        t[c] = np.full(len(ids), 12.0)
        t[c].unit = UNIT
    t["flag_mophongo_f770w"] = np.zeros(len(ids), dtype=np.int64)
    t.write(path, overwrite=True)
    return path


cdir = os.path.join(tmp, "catalogs")
os.makedirs(cdir)
CAT_IDS = [101, 102, 103, 104, 105]
cat = fake_catalog(os.path.join(cdir, "minerva_uds_fake.fits"), CAT_IDS, [1, 1, 0, 1, 1])
names = RP.catalog_columns(cat)
e = raises(lambda: RP.band_columns(names + ["f_f999w", "e_f999w"]), CatalogRefusal)
check("2a a band column in no list is refused, naming it", isinstance(e, ValueError)
      and "f_f999w" in str(e), repr(e))
f_bb, d_bb, l_bb = RP.band_columns(names, "bb")
f_mb, d_mb, l_mb = RP.band_columns(names, "bb_mb")
f_mi, d_mi, l_mi = RP.band_columns(names, "bb_mb_miri")
check("2b bb: BB only (f275wu f435w f444w); f098m dropped; f140m and f770w left out; no _ap band",
      [f["column"] for f in f_bb] == ["f275wu", "f435w", "f444w"] and d_bb == {"f098m": "no emulator band"}
      and l_bb == ["f140m", "f770w"], f"{f_bb} {d_bb} {l_bb}")
check("2c MIRI only with bb_mb_miri",
      "f770w" not in [f["column"] for f in f_mb] and l_mb == ["f770w"]
      and [f["column"] for f in f_mi if f["set"] == "MIRI"] == ["f770w"] and l_mi == [])
quiet = contextlib.redirect_stdout(io.StringIO())
with quiet:
    p_mb = RP.read_photometry(cat, ["101"])[0]
    p_mi = RP.read_photometry(cat, ["101"], band_set="bb_mb_miri")[0]
    p_ex = RP.read_photometry(cat, ["101"], band_set="bb_mb_miri",
                              bands=["jwst_f444w", "acs_wfc_f435w"])[0]
check("2d reader: bb_mb bands and meta (band set, dropped, left out, no MIRI rule)",
      p_mb.bands == ["wfc3_uvis_f275w", "acs_wfc_f435w", "jwst_f140m", "jwst_f444w"]
      and p_mb.meta["band_set"] == "bb_mb" and p_mb.meta["dropped_bands"] == ["f098m"]
      and p_mb.meta["left_out_by_band_set"] == ["f770w"] and p_mb.meta["excluded_miri"] == ["f770w"]
      and p_mb.meta["miri_rule"] is None and p_mb.meta["use_phot"] == 1, f"{p_mb.bands} {p_mb.meta}")
check("2e reader: bb_mb_miri adds MIRI with the rule (error max(mophongo, aperture))",
      p_mi.bands[-1] == "jwst_f770w" and p_mi.meta["miri_rule"] == RP.MIRI_RULE
      and np.isclose(p_mi.err[-1], p_mi.err[0] * 1.2))
e = raises(lambda: RP.read_photometry(cat, ["101"], bands=["jwst_f770w"]), CatalogRefusal)
check("2f bands=: exactly those, in catalogue order; one outside the band set is refused",
      p_ex.bands == ["acs_wfc_f435w", "jwst_f444w"] and e is not None, repr(e))
cat_l = fake_catalog(os.path.join(tmp, "minerva_cosmos_logical.fits"), [201, 202], [True, False],
                     use_phot_dtype=bool)
with quiet:
    u_l = [RP.read_photometry(cat_l, [i])[0].meta["use_phot"] for i in ("201", "202")]
check("2i a logical use_phot column (COSMOS) reads as 1 / 0 in the reader and in the config",
      u_l == [1.0, 0.0] and RC.catalog_selection(cat_l)[0] == {"201": 1.0, "202": 0.0},
      f"{u_l} {RC.catalog_selection(cat_l)}")
rows = list(csv.DictReader(open(os.path.join(U.DATA_DIR, "uncover_test.csv"))))
with quiet:
    c_bb = RP.read_photometry(os.path.join(U.DATA_DIR, "uncover_test.csv"), [rows[0]["id"]],
                              band_set="bb")[0]
check("2g CSV: the band set leaves the medium bands out",
      not any(b in ("jwst_f140m", "jwst_f480m") for b in c_bb.bands)
      and "jwst_f444w" in c_bb.bands and "jwst_f480m" in c_bb.meta["left_out_by_band_set"])
from minerva_nss.products.postprocess import fit_bands   # noqa: E402
old_mb, old_mi = fit_bands(cat, {"include_miri": False}), fit_bands(cat, {"include_miri": True})
with quiet:
    p_old = RP.read_photometry(cat, ["101"], band_set=old_mb[0], bands=old_mb[1])[0]
check("2h postprocessing reruns: a json with a band set reads it whole; one from before band sets "
      "reads the old reader's bands (bb_mb or bb_mb_miri by include_miri, from the header: masked "
      "bands kept, the UVIS 'u' columns left out)",
      fit_bands(cat, {"band_set": "bb"}) == ("bb", None)
      and old_mb == ("bb_mb", ["acs_wfc_f435w", "jwst_f140m", "jwst_f444w"])
      and old_mi == ("bb_mb_miri", ["acs_wfc_f435w", "jwst_f140m", "jwst_f444w", "jwst_f770w"])
      and p_old.bands == old_mb[1], f"{old_mb} {old_mi} {p_old.bands}")

# 3. the production catalogues ------------------------------------------------------------------
print("3. the production catalogues' headers")
EXPECT = {
    "UDS": ("f435w f606w f775w f814w f850lp f105w f125w f140w f160w f090w f115w f150w f200w f277w "
            "f356w f410m f444w", "f770w f1280w f1500w f1800w", {"f098m"}),
    "COSMOS": ("f275wu f336wu f435w f475w f606w f814w f850lp f105w f125w f140w f160w f070w f090w "
               "f115w f150w f200w f277w f356w f410m f444w",
               "f770w f1000w f1280w f1500w f1800w f2100w", {"f098m"}),
    "EGS": ("f275wu f435w f606w f814w f105w f125w f140w f160w f070w f090w f115w f150w f200w f277w "
            "f356w f410m f444w", "f560w f770w f1000w f1280w f1500w f1800w f2100w",
            {"f098m", "f470n"}),
}
surveys = os.environ.get("MINERVA_SURVEYS", "")
for field, (bb, miri, dropped) in EXPECT.items():
    found = sorted(glob.glob(os.path.join(surveys, field, "catalogs", "*",
                                          "*SUPER_CATALOG_mophongo.fits"))) if surveys else []
    if not found:
        print(f"  skip 3 {field}: no $MINERVA_SURVEYS/{field}/catalogs/*/*SUPER_CATALOG_mophongo.fits")
        continue
    ok, why = True, []
    for path in found:
        for bs in U.BAND_SET_NAMES:
            fl, dr, lo = RP.catalog_filters(path, bs)
            got = {k: {f["column"] for f in fl if f["set"] == k} for k in ("BB", "MB", "MIRI")}
            want_bb, want_mi = set(bb.split()), set(miri.split())
            exp = {"BB": want_bb, "MB": set(RP.MB) if bs != "bb" else set(),
                   "MIRI": want_mi if bs == "bb_mb_miri" else set()}
            left = (set(RP.MB) if bs == "bb" else set()) | (want_mi if bs != "bb_mb_miri" else set())
            if got != exp or set(dr) != dropped or set(lo) != left:
                ok = False
                why.append(f"{os.path.basename(path)} {bs}: {got} {dr} {lo}")
    check(f"3a {field}: BB {len(bb.split())}, MB 11, MIRI {len(miri.split())}, dropped "
          f"{sorted(dropped)}, per band set", ok, "; ".join(why)[:400])
bench = os.path.join(os.environ.get("NSS_PRIVATE", ""), "catalogs", "minerva_uds_benchmark.fits")
if os.environ.get("NSS_PRIVATE") and os.path.exists(bench):
    from astropy.io import fits
    gid = str(fits.getdata(bench, 1)["id"][0])
    with quiet:
        ph = RP.read_photometry(bench, [gid])[0]
    want = [RP.EMULATOR_BAND[s] for s in EXPECT["UDS"][0].split()] + [RP.EMULATOR_BAND[s] for s in RP.MB]
    check("3b the UDS benchmark subset's bb_mb bands: the 28 UDS BB + MB bands (no UVIS, no MIRI)",
          sorted(ph.bands) == sorted(want) and len(ph.bands) == 28, f"{ph.bands}")
else:
    print("  skip 3b: $NSS_PRIVATE/catalogs/minerva_uds_benchmark.fits not found")

# 4. the config ---------------------------------------------------------------------------------
print("4. the config")
from minerva_nss.priors import read_prior_file   # noqa: E402


def tasklist(name, lines):
    path = os.path.join(tmp, name)
    with open(path, "w") as fh:
        fh.write("".join(" ".join(map(str, ln)) + "\n" for ln in lines))
    return name


TL = tasklist("tasks.txt", [("catalogs/minerva_uds_fake.fits", i, "production", 0)
                            for i in (101, 102, 104)])
SAMPLER = {"n_live": 100, "num_delete": 10, "num_inner_steps": 16, "n_prior_start": 20000}
with quiet:
    conf = RC.build_config(TL, "bb_mb", "results", base=tmp, sampler=SAMPLER, allow_dirty=True,
                           command="test 1")
    man2 = RC.build_config(TL, "bb_mb", "results", base=tmp, sampler=SAMPLER, allow_dirty=True,
                           command="test 2")
MAN = os.path.join(tmp, "config_used.json")
RC.write_config(conf, MAN)
d = conf["defines"]
check("4a hash: sha256 of `defines`, the same for the same run written twice (written differs)",
      conf["sha256"] == man2["sha256"] == RC.config_sha256(conf)
      and conf["written"]["command"] != man2["written"]["command"], conf["sha256"])
check("4b layout: run <field>_<band set>, the catalogue's selection, filters, dropped, left out; "
      "seed rule; the sampler's network precision; products",
      d["run"] == "uds_bb_mb" and d["catalogs"][0]["field"] == "UDS"
      and d["catalogs"][0]["selection"] == {"column": "use_phot", "equals": 1, "rows_selected": 4}
      and d["catalogs"][0]["rows"] == 5 and d["catalogs"][0]["dropped"] == {"f098m": "no emulator band"}
      and d["catalogs"][0]["left_out_by_band_set"] == ["f770w"] and d["seed"]["seed"] == 0
      and d["seed"]["spot_check"]["fraction"] == 0.01 and d["sampler"]["network_precision"] == "float64"
      and d["sampler"]["n_live"] == 100 and d["sampler"]["mass_coord"] == "marginal"
      and d["products"]["save_draws"] == 2000 and d["products"]["full_npz"] is False
      and d["band_set"] == {"name": "bb_mb", "miri_rule": None}, json.dumps(d["catalogs"][0])[:300])
cfg = read_prior_file.as_prior_file(os.path.join(U.PRIOR_FILES_DIR, "priors_production.toml"))
check("4c the prior's hash is the file's content hash, which a fit stores as prior.file_sha256",
      d["priors"]["production"]["sha256"] == cfg.file_sha256 == cfg.record()["file_sha256"]
      and d["priors"]["production"]["file"] == "minerva_nss/prior_files/priors_production.toml")
loaded = RC.load(MAN)
w = json.load(open(MAN))
w["written"]["host"] = "elsewhere"
json.dump(w, open(os.path.join(tmp, "m_written.json"), "w"))
w["defines"]["sampler"]["n_live"] = 101
json.dump(w, open(os.path.join(tmp, "m_edited.json"), "w"))
e = raises(lambda: RC.load(os.path.join(tmp, "m_edited.json")), RC.ConfigError)
check("4d load: verified; `written` is not hashed; an edited `defines` is refused",
      loaded["sha256"] == conf["sha256"] and RC.load(os.path.join(tmp, "m_written.json"))
      and e is not None and "edited" in str(e), repr(e))
refusals = {
    "another seed": tasklist("t_seed.txt", [("catalogs/minerva_uds_fake.fits", 101, "production", 3)]),
    "a prior name ending in a band set": tasklist("t_prior.txt", [("catalogs/minerva_uds_fake.fits",
                                                                    101, "production_bb", 0)]),
    "an id not in the catalogue": tasklist("t_absent.txt", [("catalogs/minerva_uds_fake.fits", 999,
                                                             "production", 0)]),
    "use_phot != 1": tasklist("t_usephot.txt", [("catalogs/minerva_uds_fake.fits", 103,
                                                 "production", 0)]),
}
got = {k: raises(lambda t=t: RC.build_config(t, "bb_mb", "results", base=tmp, allow_dirty=True),
                 RC.ConfigError) for k, t in refusals.items()}
check("4e write refuses: " + ", ".join(refusals), all(v is not None for v in got.values()),
      "; ".join(f"{k}: {v}" for k, v in got.items())[:500])
if code_version()["dirty"]:
    e = raises(lambda: RC.build_config(TL, "bb_mb", "results", base=tmp), RC.ConfigError)
    check("4f write refuses a tree with local changes without --allow-dirty",
          e is not None and "--allow-dirty" in str(e), repr(e))
else:
    print("  skip 4f: the code tree is clean (nothing to refuse)")

# 5. run_fits --config-used -------------------------------------------------------------------------
print("5. run_fits --config-used refusals")
from minerva_nss.fit import run_fits   # noqa: E402


def variant(name, edit):
    """A copy of the config with `edit` applied to `defines`, re-hashed (a consistent config
    that says something else)."""
    m = copy.deepcopy(conf)
    edit(m["defines"])
    m["sha256"] = RC.config_sha256(m)
    path = os.path.join(tmp, name)
    RC.write_config(m, path)
    return path


def fit(argv, out):
    """run_fits.main(argv + --out out) -> (exit message or None, files written in out)."""
    os.makedirs(out, exist_ok=True)
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            run_fits.main(argv + ["--out", out])
        msg = None
    except SystemExit as e:
        msg = str(e.code)
    return msg, sorted(os.listdir(out))


one = ["--config-used", MAN, "--catalog", cat]
cases = {
    "an option that differs (--n-live)": (one + ["--id", "101", "--n-live", "999"], "--n-live"),
    "a product option that differs (--save-draws)": (one + ["--id", "101", "--save-draws", "5"],
                                                     "--save-draws"),
    "another band set": (one + ["--id", "101", "--band-set", "bb"], "--band-set"),
    "another seed": (one + ["--id", "101", "--seed", "5"], "--seed"),
    "a catalogue not in the config": (
        ["--config-used", MAN, "--id", "101", "--catalog",
         fake_catalog(os.path.join(cdir, "minerva_uds_other.fits"), CAT_IDS + [106], [1] * 6)],
        "not in the config"),
    "other band columns": (["--config-used", variant("m_filters.json", lambda d: d["catalogs"][0]
                                                     ["filters"].pop()), "--catalog", cat, "--id", "101"],
                           "band columns"),
    "an edited prior file": (["--config-used", variant("m_prior.json", lambda d: d["priors"]["production"]
                                                       .update(sha256="0" * 64)), "--catalog", cat,
                              "--id", "101"], "prior file was edited"),
    "another code commit": (["--config-used", variant("m_code.json", lambda d: d["code"].update(
        minerva_nss="0" * 40)), "--catalog", cat, "--id", "101"], "code commit"),
    "another efsps-photfit commit": (["--config-used", variant("m_efsps.json", lambda d: d["code"].update(
        efsps_photfit="0" * 40)), "--catalog", cat, "--id", "101"], "efsps-photfit commit"),
    "another emulator": (["--config-used", variant("m_emu.json", lambda d: d["emulator"].update(
        md5="0" * 32)), "--catalog", cat, "--id", "101"], "emulator"),
    "other library versions": (["--config-used", variant("m_lib.json", lambda d: d["libraries"].update(
        jax="0.0.0")), "--catalog", cat, "--id", "101"], "library versions"),
    "an edited config": (["--config-used", os.path.join(tmp, "m_edited.json"), "--catalog", cat,
                          "--id", "101"], "edited"),
    "--include-miri": (one + ["--id", "101", "--include-miri"], "use --band-set bb_mb_miri"),
}
for k, (argv, want) in cases.items():
    msg, files = fit(argv, os.path.join(tmp, "out_" + str(abs(hash(k)))))
    check(f"5 refused before any work, nothing written: {k}",
          msg is not None and want in msg and msg.startswith("REFUSED") and files == [],
          f"{msg!r} {files}")
os.environ["NSS_EMU_DTYPE"] = "float32"
try:
    msg, files = fit(one + ["--id", "101"], os.path.join(tmp, "out_dtype"))
finally:
    del os.environ["NSS_EMU_DTYPE"]
check("5 refused before any work, nothing written: NSS_EMU_DTYPE float32 (config float64)",
      msg is not None and "network precision" in msg and files == [], f"{msg!r} {files}")
out_bad = os.path.join(tmp, "out_usephot")
msg, files = fit(one + ["--id", "103"], out_bad)
js = json.load(open(os.path.join(out_bad, files[0]))) if files else {}
check("5 use_phot = 0: bad input <id>_production_bb_mb_seed0.json with the config and band set",
      msg is None and files == ["103_production_bb_mb_seed0.json"] and js.get("status") == "bad_input"
      and "use_phot" in js.get("reason", "") and js.get("config_used") == {"sha256": conf["sha256"],
                                                                           "run": "uds_bb_mb"}
      and js["photometry"]["band_set"] == "bb_mb"
      and js["prior"]["file_sha256"] == d["priors"]["production"]["sha256"]
      and RC.check_fit_record(conf, js) is None, f"{msg!r} {files} {js.get('reason')}")

# 6. the worker -----------------------------------------------------------------------------------
print("6. the worker with --config-used")
q, pd, res = (os.path.join(tmp, "worker", x) for x in ("Q", "PD", "res"))
for x in (q, pd, res):
    os.makedirs(x)


def put(stem, gid, seed):
    with open(os.path.join(q, stem), "w") as fh:
        fh.write(f"{cat} {gid} production {seed} {res}\n")
    return stem


old = put("101_production_seed0", 101, 0)                     # named without the band set
seed5 = put(U.fit_stem(102, "production", 5, "bb_mb"), 102, 5)
usephot0 = put(U.fit_stem(103, "production", 0, "bb_mb"), 103, 0)
wargs = [sys.executable, "-m", "minerva_nss.fit.run_fits", "--worker", "--queue", q, "--pass-dir",
         pd, "--worker-id", "w", "--config-used", MAN]
import subprocess   # noqa: E402
r = subprocess.run(wargs + ["--n-live", "999"], capture_output=True, text=True, cwd=HERE)
check("6a a conflicting option stops the worker before any claim",
      r.returncode != 0 and "--n-live" in r.stderr and len(os.listdir(q)) == 3,
      f"exit {r.returncode}: {r.stderr.strip()[-200:]}")
r = subprocess.run(wargs, capture_output=True, text=True, cwd=HERE)
rc_w = r.returncode
rcs = {n[:-3]: open(os.path.join(pd, n)).read().strip() for n in os.listdir(pd) if n.endswith(".rc")}
logs = {s: open(os.path.join(res, s + ".log")).read() for s in (old, seed5)}
jw = json.load(open(os.path.join(res, usephot0 + ".json")))
check("6b items: misnamed and other seed refused (rc 1, the worker goes on), use_phot = 0 bad input "
      "(rc 0, with the config)",
      rc_w == 0 and rcs == {old: "1", seed5: "1", usephot0: "0"}
      and "not named as its fit's files" in logs[old] and "seed 5" in logs[seed5]
      and jw["status"] == "bad_input" and jw["config_used"]["sha256"] == conf["sha256"],
      f"{rcs}; {jw.get('reason')}")

# 7. the checks ---------------------------------------------------------------------------------
print("7. the checks")
psha = d["priors"]["production"]["sha256"]
good_js = {"status": "ok", "config_used": {"sha256": conf["sha256"], "run": "uds_bb_mb"},
           "photometry": {"band_set": "bb_mb"}, "prior": {"file_sha256": psha}}
good_ix = {"config_used": conf["sha256"], "band_set": "bb_mb", "prior_sha256": psha}
recs = {
    "json ok": (good_js, None),
    "index entry ok": (good_ix, None),
    "no config": (dict(good_js, config_used=None), "without a config"),
    "made before run configs": ({k: v for k, v in good_ix.items() if k != "config_used"}, "without"),
    "another config": (dict(good_ix, config_used="f" * 64), "made under config"),
    "another band set": (dict(good_js, photometry={"band_set": "bb"}), "band set"),
    "another prior": (dict(good_ix, prior_sha256="0" * 64), "prior hash"),
    "bad input without a prior": ({"status": "bad_input", "config_used": good_js["config_used"],
                                   "photometry": {"band_set": "bb_mb"}}, None),
}
res7 = {k: RC.check_fit_record(conf, r) for k, (r, _) in recs.items()}
check("7a check_fit_record: fit JSONs and index entries; the right reason each",
      all((res7[k] is None) if want is None else (res7[k] is not None and want in res7[k])
          for k, (_, want) in recs.items()), str(res7))
check("7b check_fit_records names the refused ones",
      len(RC.check_fit_records(conf, {k: r for k, (r, _) in recs.items()})) == 5)
TL2 = tasklist("tasks_edited.txt", [("catalogs/minerva_uds_fake.fits", 101, "production", 0),
                                    ("catalogs/elsewhere.fits", 1, "production", 0),
                                    ("catalogs/minerva_uds_fake.fits", 102, "tophat", 0),
                                    ("catalogs/minerva_uds_fake.fits", 104, "production", 1)])
r_ok, r_bad = RC.check_tasklist(conf, base=tmp), RC.check_tasklist(conf, os.path.join(tmp, TL2))
check("7c check_tasklist: the config's passes; another lists hash, lines, catalogue, prior, seed",
      r_ok == [] and len(r_bad) == 5, "; ".join(r_bad)[:400])
check("7d check_catalog: the config's passes (deep); another file is not in it",
      RC.check_catalog(conf, cat, deep=True) == []
      and "not in the config" in RC.check_catalog(conf, os.path.join(cdir, "minerva_uds_other.fits"))[0])
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc_c = RC.main(["check", "--config-used", MAN, "--base", tmp])
check("7e the check command: RESULT: PASS for the run as written", rc_c == 0
      and "RESULT: PASS" in buf.getvalue(), buf.getvalue()[-300:])
check("7f fit_stem_for", RC.fit_stem_for(conf, "310145", "production", 0) == "310145_production_bb_mb_seed0")
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc_s = RC.main(["settings", "--config-used", MAN])
check("7g settings: run, results_root, task list, band set, spectra, sha256, one per line",
      rc_s == 0 and buf.getvalue().split("\n")[:6] == ["uds_bb_mb", "results", TL, "bb_mb", "1", conf["sha256"]],
      buf.getvalue())
stamp = os.path.join(tmp, "state", "catalogs_sha256_checked")


def job_check(*opts):
    b = io.StringIO()
    with contextlib.redirect_stdout(b):
        rc = RC.main(["check", "--job", "--config-used", MAN, "--base", tmp, "--stamp", stamp, *opts])
    return rc, b.getvalue()


j1, j2, j3 = job_check("--worker-options=--no-full-npz"), job_check("--worker-options=--no-full-npz"), \
    job_check("--worker-options=--no-full-npz --n-live 30")
check("7h check --job: passes; the catalogues' sha256 once (then a stamp holding the config's "
      "sha256); a worker option the config fixes otherwise fails it",
      j1[0] == 0 and "sha256 (first check of this run)" in j1[1] and open(stamp).read().strip() == conf["sha256"]
      and j2[0] == 0 and "checked once already" in j2[1]
      and j3[0] == 1 and "--n-live 30 differs from the config's 100" in j3[1], (j1[1] + j3[1])[-600:])

# 8. the spot check -------------------------------------------------------------------------------
print("8. the spot check")
ids = [str(i) for i in range(1, 100001)]
pick = RC.spot_check_ids("UDS", ids)
sh = ids[:]
random.Random(4).shuffle(sh)
check("8a ~1% of 100k ids, stable, independent of order, depends on the field",
      0.0085 < len(pick) / len(ids) < 0.0115 and sorted(RC.spot_check_ids("UDS", sh), key=int) == pick
      and RC.spot_check_ids("UDS", ids) == pick and RC.spot_check_ids("EGS", ids) != pick,
      f"{len(pick)} picked")
spot_ids = [int(i) for i in pick[:3]]
sdir = os.path.join(tmp, "spot")
os.makedirs(os.path.join(sdir, "catalogs"))
scat = fake_catalog(os.path.join(sdir, "catalogs", "minerva_uds_fake.fits"),
                    spot_ids + [1, 2, 3], [1] * 6)
not_picked = [i for i in (1, 2, 3) if RC.spot_check_value("UDS", str(i)) >= 0.01]
with open(os.path.join(sdir, "tasks.txt"), "w") as fh:
    fh.write("".join(f"catalogs/minerva_uds_fake.fits {i} production 0\n"
                     for i in spot_ids + not_picked))
with quiet:
    main_m = RC.build_config("tasks.txt", "bb", "results", base=sdir, allow_dirty=True)
    spot_m = RC.build_spot_check(main_m, "tasks_seed1.txt", base=sdir, num_inner_steps=52,
                                 allow_dirty=True)
lines = open(os.path.join(sdir, "tasks_seed1.txt")).read().split("\n")[:-1]
sd = spot_m["defines"]
check("8b spot check: the picked galaxies at seed 1; its config: run <run>_seed1, seed 1, "
      "52 inner steps, spot_check_of the main config, same band set",
      lines == [f"catalogs/minerva_uds_fake.fits {i} production 1" for i in spot_ids]
      and sd["run"] == "uds_bb_seed1" and sd["seed"]["seed"] == 1 and sd["seed"]["spot_check"] is None
      and sd["sampler"]["num_inner_steps"] == 52 and sd["spot_check_of"] == main_m["sha256"]
      and sd["band_set"]["name"] == "bb" and sd["tasklist"]["lines"] == len(spot_ids),
      f"{lines} {sd['run']}")

if not FAILS: shutil.rmtree(tmp, ignore_errors=True)
print(f"\nRESULT: {'FAIL' if FAILS else 'PASS'}" + (f" ({len(FAILS)} failed: {FAILS})" if FAILS else ""))
