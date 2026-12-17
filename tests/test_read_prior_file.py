"""Tests of read_prior_file.py (prior files) and show_prior.py.

 1. the shipped prior files load; their hashes (production's, and the previous production's,
    priors_prod_20261116.toml, unchanged); show_prior.py's show and diff run;
 2. the hash ignores comments, whitespace, section and key order and 0 vs 0.0, changes when any
    number changes; stored records round-trip (from_record); a tampered record, or one made
    with other code constants, is refused;
 3. every refusal: one case each (sections, names, kinds, arguments, bounds, fixed values, the
    chained parameters, number_density without the mass function or with cosmos2020,
    galaxy_counts without the mass function, flat_below (unknown word, a number outside the
    logmass bounds, not a word or number, on leja20_tacchella18 or the top-hat), av_cap, the mass grid step,
    invalid TOML, a fit JSON without a stored prior, run_fits.py with av_cap and --mass-coord
    cdf or the top-hat and --mass-prior exact, a catalogue redshift that is absent, missing or
    invalid -> bad_input, MassMarginal with a malformed cap);
 4. supported edits load and build: afe free (27 free), gas_logn fixed (25 free), av_cap off,
    zred fixed at a value or each galaxy's catalogue value (stored with the column and value),
    a programmatic redshift window; a fit JSON made before prior files is checked against the
    given file (its fagn_prior, dust_prior, dust_prior_cfg, nss_prior_overrides): contradictions
    refused, missing information a warning; z_window_of gives the final (emulator-clipped) zred
    range, window_prior_mass the window's share of the full z prior (uniform and n(z)), and
    refuses a fixed-z fit; a fit made with another emulator file (md5) is not rebuilt;
 5. priors_efsps_original.toml through build_model.build gives efsps's own FitModel transform BITWISE
    (free z and fixed z);
 6. priors_prod_20261116.toml (the production prior until priors_production.toml's Leja+20 flat below 10^9)
    reproduces the stored reference made by the code before prior files
    (test_data/prior_ref_production_652a242.npz, commit 652a242 with its default flags;
    test_data/make_prior_ref_652a242.py): numpy and JAX transforms, JAX log L and MassMarginal's
    log g bitwise; MassMarginal's log L' with the A_V cap within 1e-12 relative (the cap's
    dust2 width is now 0.2172 mag / 1.086 = 0.19999999999999998, one ulp from 0.2); free z and
    fixed z 0.1, 2, 6, 10.5, on UNCOVER 58858 (public). --strict requires bitwise everywhere;
 7. the top-hat mass prior (minerva_nss/prior_files/priors_tophat.toml): the numpy inverse CDF is
    lo + u (hi - lo) to rounding at any z; JAX equals numpy; prior draws are flat in log M at
    z 0.5, 3, 8 and 12 (KS distance to uniform).

    EFSPS_PARENT=... python tests/test_read_prior_file.py [--strict]
Ends RESULT: PASS or RESULT: FAIL.
"""
import argparse
import copy
import json
import os
import re
import subprocess
import sys
import tempfile
import time

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the repository root
from minerva_nss.priors import read_prior_file as FC   # noqa: E402
from minerva_nss.priors import show_prior              # noqa: E402
from minerva_nss.utils import DATA_DIR, PRIOR_FILES_DIR, prior_file_name, prior_name   # noqa: E402

PRIORS = PRIOR_FILES_DIR
PROD_FILE = os.path.join(PRIORS, "priors_production.toml")
PREV_FILE = os.path.join(PRIORS, "priors_prod_20261116.toml")     # the previous production prior
REF = os.path.join(HERE, "tests", "test_data", "prior_ref_production_652a242.npz")
UNCOVER = os.path.join(DATA_DIR, "uncover_test.csv")
FAILS = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)
    if not ok:
        FAILS.append(name)


def from_text(text):
    with tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False) as fh:
        fh.write(text)
    try:
        return FC.load(fh.name)
    finally:
        os.remove(fh.name)


def refused(name, text, *needles, exc=FC.PriorFileError):
    """The edit must be refused with a message containing every needle."""
    try:
        from_text(text)
    except exc as e:
        msg = str(e)
        ok = all(n in msg for n in needles)
        check(f"refuse {name}", ok, msg.split(".toml: ", 1)[-1][-150:] if ok else
              f"message lacks {needles}: {msg}")
        return
    except Exception as e:                                           # the wrong refusal
        check(f"refuse {name}", False, f"{type(e).__name__}: {e}")
        return
    check(f"refuse {name}", False, "was accepted")


def sub_line(text, name, new):
    """Replace the line of entry `name` (new=None deletes it)."""
    pat = re.compile(rf"^{re.escape(name)}\s*= .*$", re.M)
    assert len(pat.findall(text)) == 1, name
    return pat.sub("" if new is None else new, text)


def section(text, sec):
    """(start, end) of a section's body in the text."""
    a = text.index(f"\n[{sec}]\n") + len(f"\n[{sec}]\n")
    m = re.search(r"^\[", text[a:], re.M)
    return a, (a + m.start() if m else len(text))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true", help="section 6 must be bitwise everywhere")
    a = ap.parse_args()
    t_all = time.time()
    text = open(PROD_FILE).read()

    # ---- 1. shipped files ---------------------------------------------------------------
    print("1. shipped prior files")
    cfgs = {}
    for f in sorted(prior_name(p) for p in os.listdir(PRIORS) if p.endswith(".toml")):
        c = FC.load(os.path.join(PRIORS, prior_file_name(f)))
        cfgs[f] = c
        check(f"{prior_file_name(f)} loads", True, f"{c.summary_line()}; sha256 {c.sha256}")
    P = cfgs["production"]
    check("priors_production.toml content hash unchanged",
          P.sha256 == "85fa963178a46214a3b7437227d2efa4a8c23874fe2b4be6ee9a25fbc23c508c", P.sha256)
    check("production: 26 free, 3 fixed + afe, A_V cap with 3 nodes, Leja+20 flat below 10^9",
          len(P.free_names()) == 26 and len(P.fixed) == 4 and P.av_cap["mass_nodes"] == [7.0, 8.0, 9.0]
          and P.mass_function == "leja20" and P.flat_below == 9.0)
    PREV = cfgs["prod_20261116"]
    check("priors_prod_20261116.toml content hash unchanged",
          PREV.sha256 == "8bcec39dbec1f925193bfa680a074640998745e457802b59b0c0c36d0b2a0716", PREV.sha256)
    lines = []
    show_prior.show(P, out=lines.append)
    check("show prints every entry, by section", all(any(l.strip().startswith(n) for l in lines)
                                                    for n in FC.SECTION_OF) and
          all(any(l.strip() == f"[{s}]" for l in lines) for s in FC.SECTIONS) and any("dust2 max" in l for l in lines))
    for a_, b_, what in (("prod_20261113", "prod_20261116", "av_cap"), ("prod_20261116", "production", "logmass")):
        lines = []
        nd = show_prior.diff(cfgs[a_], cfgs[b_], out=lines.append)
        check(f"diff {a_} vs {b_}: only {what}", nd == 1 and any(what in l for l in lines))

    # ---- 2. hash -------------------------------------------------------------------------
    print("2. hash")
    blocks = {}
    for s in FC.SECTIONS:
        a_, b_ = section(text, s)
        body = [l.split("#")[0].rstrip() for l in text[a_:b_].splitlines()]
        body = [l for l in body if l.strip()]
        # reorder keys inside inline tables, write some floats as integers, reverse the lines
        body = [re.sub(r"\{ prior = (\"[a-z_]+\"), bounds = (\[[^\]]+\])(.*) \}", r"{ bounds = \2\3, prior = \1 }", l)
                for l in reversed(body)]
        body = [l.replace("[0.0, 4.0]", "[0, 4]").replace("[-5.0, 5.0]", "[-5, 5]") for l in body]
        blocks[s] = body
    variant = "\n".join(f"[{s}]\n" + "\n".join(blocks[s]) + "\n" for s in reversed(list(FC.SECTIONS)))
    v = from_text(variant)
    check("no comments, sections and lines reversed, keys swapped, 4.0 -> 4: same hash",
          v.sha256 == P.sha256, f"{v.sha256[:16]} vs {P.sha256[:16]}")
    for lab, new in (("fagn sigma 0.25 -> 0.26", text.replace("x0 = -1.0, sigma = 0.25", "x0 = -1.0, sigma = 0.26")),
                     ("av_max 0.5 -> 0.5000000000000001", text.replace("av_max = [0.5,", "av_max = [0.5000000000000001,")),
                     ("logmass floor 6 -> 6.5", text.replace("bounds = [6.0, 12.5]", "bounds = [6.5, 12.5]"))):
        check(f"hash changes: {lab}", from_text(new).sha256 != P.sha256)
    rec = P.record()
    rt = FC.from_record(json.loads(json.dumps(rec)))
    check("stored record round-trips (same hash, same content)", rt.sha256 == P.sha256 and rt.content == P.content)
    for lab, mod, needle in (("tampered content", lambda r: r["content"]["dust"]["dust2"]["bounds"].__setitem__(1, 3.0), "hashes to"),
                             ("other code constants", lambda r: r["code_constants"].__setitem__("mass_grid_step", 0.02), "code constants")):
        bad = copy.deepcopy(rec)
        mod(bad)
        try:
            FC.from_record(bad)
            check(f"stored record with {lab} refused", False, "accepted")
        except FC.PriorFileError as e:
            check(f"stored record with {lab} refused", needle in str(e), str(e)[:100])

    # ---- 3. refusals ----------------------------------------------------------------------
    print("3. refusals")
    refused("unknown section", text + "\n[extras]\nfoo = { fixed = 1.0 }\n", "extras", "unknown section")
    refused("unknown parameter", text.replace("afe = { fixed = 0.0 }", "afe = { fixed = 0.0 }\nalpha_fe = { fixed = 0.0 }"),
            "alpha_fe", "unknown parameter")
    refused("parameter in the wrong section", sub_line(text, "afe", "").replace("[agn]\n", "[agn]\nafe = { fixed = 0.0 }\n"),
            "afe", "belongs in [stars]")
    refused("parameter in two sections", text.replace(
        "agn_tau = ", "dust2 = { prior = \"uniform\", bounds = [0.0, 4.0] }\nagn_tau = ", 1), "dust2",
        "appears in [dust] and [agn]")
    refused("missing emulator input", sub_line(text, "gas_logn", None), "gas_logn", "missing")
    refused("missing logmass", sub_line(text, "logmass", None), "logmass", "missing")
    refused("missing av_cap", sub_line(text, "av_cap", None), "av_cap", "missing")
    a_, b_ = section(text, "agn")
    refused("missing section", text[:a_ - len("[agn]\n")] + text[b_:], "fagn", "agn_tau", "missing")
    refused("unknown kind", sub_line(text, "dust2", 'dust2 = { prior = "gaussian", bounds = [0.0, 4.0] }'),
            "dust2", "unknown prior kind")
    refused("chained kind on an ordinary parameter", sub_line(text, "dust2", 'dust2 = { prior = "mass_metallicity", bounds = [0.0, 4.0] }'),
            "dust2", "only for", "logzsol")
    refused("ordinary kind on logzsol", sub_line(text, "logzsol", 'logzsol = { prior = "uniform", bounds = [-1.98, 0.19] }'),
            "logzsol", "chained", "mass_metallicity")
    refused("ordinary kind on logsfr_ratios", sub_line(text, "logsfr_ratios", 'logsfr_ratios = { prior = "truncnormal", bounds = [-5.0, 5.0], mu = 0.0, sigma = 1.0 }'),
            "logsfr_ratios", "sfh_continuity")
    refused("ordinary kind on logmass", sub_line(text, "logmass", 'logmass = { prior = "log_uniform", bounds = [6.0, 12.5] }'),
            "logmass", "mass_function")
    refused("ordinary kind on zred", sub_line(text, "zred", 'zred = { prior = "truncnormal", bounds = [0.001, 15.0], mu = 2.0, sigma = 1.0 }'),
            "zred", "number_density")
    refused("unknown argument", text.replace("x0 = -1.0, sigma = 0.25", "x0 = -1.0, sigma = 0.25, sig = 1"),
            "fagn", "unknown argument", "sig")
    refused("argument for an argument-free kind", sub_line(text, "dust2", 'dust2 = { prior = "uniform", bounds = [0.0, 4.0], mu = 1 }'),
            "dust2", "unknown argument")
    refused("missing argument", sub_line(text, "duste_umin", 'duste_umin = { prior = "truncnormal", bounds = [0.1, 25.0], mu = 1.0 }'),
            "duste_umin", "sigma")
    refused("missing mass_function choice", sub_line(text, "logmass", 'logmass = { prior = "mass_function", bounds = [6.0, 12.5] }'),
            "logmass", "mass_function")
    refused("unknown mass_function choice", text.replace('mass_function = "leja20"', 'mass_function = "baldry12"'),
            "logmass", "baldry12")
    refused("missing t_scale", text.replace(", t_scale = 0.3", ""), "logsfr_ratios", "t_scale")
    refused("t_scale <= 0", text.replace("t_scale = 0.3", "t_scale = 0.0"), "logsfr_ratios", "t_scale")
    refused("asymmetric SFH bounds", text.replace("bounds = [-5.0, 5.0], t_scale", "bounds = [-4.0, 5.0], t_scale"),
            "logsfr_ratios", "symmetric")
    refused("missing bounds", sub_line(text, "dust2", 'dust2 = { prior = "uniform" }'), "dust2", "bounds")
    refused("neither prior nor fixed", sub_line(text, "dust2", 'dust2 = { bounds = [0.0, 4.0] }'), "dust2", "prior")
    refused("fixed with extra keys", sub_line(text, "afe", 'afe = { fixed = 0.0, bounds = [-0.2, 0.6] }'), "afe", "only `fixed`")
    refused("column without the catalogue", sub_line(text, "zred", 'zred = { fixed = 2.0, column = "z_spec" }'), "zred", "column")
    refused("catalogue without a column", sub_line(text, "zred", 'zred = { fixed = "catalog" }'), "zred", "column")
    refused("fixed string other than catalog", sub_line(text, "zred", 'zred = { fixed = "z_spec" }'), "zred", "catalog")
    refused("fixed value outside the emulator range", sub_line(text, "afe", "afe = { fixed = 0.9 }"),
            "afe", "outside the emulator", "[-0.2, 0.6]")
    refused("fixed zred outside the emulator range", sub_line(text, "zred", "zred = { fixed = 20.0 }"), "zred", "outside")
    refused("fixed value not a number", sub_line(text, "afe", 'afe = { fixed = "solar" }'), "afe", "number")
    refused("empty bounds", sub_line(text, "dust2", 'dust2 = { prior = "uniform", bounds = [1.0, 1.0] }'), "dust2", "empty bounds")
    refused("reversed bounds", sub_line(text, "dust2", 'dust2 = { prior = "uniform", bounds = [4.0, 0.0] }'), "dust2", "empty bounds")
    refused("bounds outside the emulator range", sub_line(text, "dust_index", 'dust_index = { prior = "uniform", bounds = [0.5, 1.0] }'),
            "dust_index", "do not overlap")
    refused("log kind with bound <= 0", sub_line(text, "agn_tau", 'agn_tau = { prior = "log_uniform", bounds = [0.0, 150.0] }'),
            "agn_tau", "positive")
    refused("sigma <= 0", text.replace("mu = 1.0, sigma = 0.3", "mu = 1.0, sigma = 0.0"), "dust1_fraction", "sigma")
    refused("x0 outside the log bounds", text.replace("x0 = -1.0", "x0 = 1.0"), "fagn", "x0")
    refused("fixed logmass", sub_line(text, "logmass", "logmass = { fixed = 10.0 }"), "logmass", "free")
    refused("fixed logzsol", sub_line(text, "logzsol", "logzsol = { fixed = 0.0 }"), "logzsol", "MassMarginal")
    refused("fixed SFH ratios", sub_line(text, "logsfr_ratios", "logsfr_ratios = { fixed = 0.0 }"), "logsfr_ratios", "MassMarginal")
    tophat_text = sub_line(text, "logmass", 'logmass = { prior = "uniform", bounds = [6.0, 12.5] }')
    refused("number_density with the top-hat mass prior",
            sub_line(tophat_text, "zred", 'zred = { prior = "number_density", bounds = [0.001, 15.0] }'),
            "number_density", "mass_function")
    lm = lambda extra: sub_line(text, "logmass", 'logmass = { prior = "mass_function", bounds = [6.0, 12.5], '   # noqa: E731
                                + extra + " }")
    counts = lambda t: sub_line(t, "zred", 'zred = { prior = "galaxy_counts", bounds = [0.001, 15.0] }')  # noqa: E731
    refused("galaxy_counts with the top-hat mass prior", counts(tophat_text), "galaxy_counts", "mass_function")
    refused("unknown flat_below word", lm('mass_function = "leja20", flat_below = "turnover"'),
            "logmass", "turnover", "knee", "completeness")
    refused("flat_below number below the logmass bounds", lm('mass_function = "cosmos2020", flat_below = 5.5'),
            "logmass", "flat_below", "outside the logmass bounds")
    refused("flat_below number above the logmass bounds", lm('mass_function = "leja20", flat_below = 13.0'),
            "logmass", "outside the logmass bounds")
    refused("flat_below not a word or a number", lm('mass_function = "leja20", flat_below = true'),
            "logmass", "flat_below", "number")
    refused("flat_below on leja20_tacchella18", lm('mass_function = "leja20_tacchella18", flat_below = "knee"'),
            "logmass", "leja20_tacchella18", "no flat_below")
    refused("flat_below on the top-hat", sub_line(text, "logmass", 'logmass = { prior = "uniform", bounds = [6.0, 12.5], '
                                                               'flat_below = 9.0 }'), "logmass", "flat_below")
    refused("number_density with cosmos2020", sub_line(lm('mass_function = "cosmos2020"'), "zred",
                                                       'zred = { prior = "number_density", bounds = [0.001, 15.0] }'),
            "number_density", "cosmos2020", "galaxy_counts")
    refused("unknown mass_function with galaxy_counts", counts(lm('mass_function = "weaver23"')),
            "logmass", "weaver23", "cosmos2020")
    refused("logmass bounds not a whole number of grid steps", text.replace("bounds = [6.0, 12.5]", "bounds = [6.0, 12.505]"),
            "logmass", "grid")
    refused("av_cap with a fixed dust2", sub_line(text, "dust2", "dust2 = { fixed = 0.5 }"), "dust2", "av_cap")
    cap = lambda s_: sub_line(text, "av_cap", "av_cap = " + s_)                      # noqa: E731
    refused("av_cap with one node", cap("{ mass_nodes = [8.0], av_max = [1.0], width = 0.2172 }"), "av_cap", "at least 2")
    refused("av_cap lengths differ", cap("{ mass_nodes = [7.0, 8.0], av_max = [1.0], width = 0.2172 }"), "av_cap", "av_max")
    refused("av_cap nodes not increasing", cap("{ mass_nodes = [8.0, 7.0], av_max = [1.0, 2.0], width = 0.2172 }"),
            "av_cap", "increase strictly")
    refused("av_cap equal nodes", cap("{ mass_nodes = [8.0, 8.0], av_max = [1.0, 2.0], width = 0.2172 }"),
            "av_cap", "increase strictly")
    refused("av_cap negative A_V", cap("{ mass_nodes = [7.0, 8.0], av_max = [-1.0, 2.0], width = 0.2172 }"), "av_cap", ">= 0")
    refused("av_cap width <= 0", cap("{ mass_nodes = [7.0, 8.0], av_max = [1.0, 2.0], width = 0.0 }"), "av_cap", "width")
    refused("av_cap missing width", cap("{ mass_nodes = [7.0, 8.0], av_max = [1.0, 2.0] }"), "av_cap", "width")
    refused("av_cap unknown key", cap("{ mass_nodes = [7.0, 8.0], av_max = [1.0, 2.0], width = 0.2172, kind = \"sfr\" }"),
            "av_cap", "kind")
    refused("av_cap other string", cap('"off"'), "av_cap", "none")
    refused("invalid TOML", text.replace("[agn]", "[agn", 1), "not valid TOML")
    try:
        FC.prior_file_for_fit({"id": "1", "logZ": 0.0}, None, what="old.json")
        check("refuse a fit JSON without a stored prior (no --priors)", False, "accepted")
    except FC.PriorFileError as e:
        check("refuse a fit JSON without a stored prior (no --priors)", "--priors" in str(e), str(e)[:110])
    old_fit = {"id": "1", "settings": {"fix_z": 2.5, "z_window": None}}
    c_old = FC.prior_file_for_fit(old_fit, PROD_FILE)
    check("accept it with --priors, the fit's own fix_z applied", c_old.fixed.get("zred") == 2.5 and
          c_old.file_sha256 == P.sha256)
    try:
        FC.prior_file_for_fit({"prior": P.record()}, os.path.join(PRIORS, "priors_prod_20261113.toml"), what="new.json")
        check("refuse --priors that differs from the stored prior", False, "accepted")
    except FC.PriorFileError as e:
        check("refuse --priors that differs from the stored prior", "differs" in str(e), str(e)[:110])
    tmp = tempfile.mkdtemp()
    for lab, extra, needle in (("A_V cap with --mass-coord cdf", ["--mass-coord", "cdf"], "mass-coord marginal"),
                               ("top-hat with --mass-prior exact", ["--priors", os.path.join(PRIORS, "priors_tophat.toml"),
                                                                    "--mass-prior", "exact"], "--mass-prior tabulated")):
        t0 = time.time()
        r = subprocess.run([sys.executable, "-m", "minerva_nss.fit.run_fits", "--catalog", UNCOVER,
                            "--id", "58858", "--out", tmp] + extra, capture_output=True, text=True,
                           cwd=HERE)
        check(f"run_fits.py refuses the {lab}", r.returncode != 0 and needle in r.stderr and "REFUSED" in r.stderr,
              (r.stderr.strip().splitlines() or ["(no stderr)"])[-1][:140] + f" [{time.time() - t0:.0f} s]")
    # catalogue redshifts: a copy of uncover_test.csv with 25665's z set to -99 (the sentinel)
    cat_text = open(UNCOVER).read().splitlines()
    rows = [cat_text[0]] + [r if not r.startswith("25665,") else
                            ",".join(f if i != 2 else "-99" for i, f in enumerate(r.split(","))) for r in cat_text[1:]]
    bad_cat = os.path.join(tmp, "uncover_badz.csv")
    open(bad_cat, "w").write("\n".join(rows) + "\n")
    zcat = from_text(sub_line(text, "zred", 'zred = { fixed = "catalog", column = "z" }'))
    for lab, args_, exc, needle in (("absent column", (bad_cat, "58858", "z_spec"), FC.PriorFileError, "no column"),
                                    ("sentinel value -99", (bad_cat, "25665", "z"), FC.BadRedshift, "missing or invalid"),
                                    ("absent id", (bad_cat, "1", "z"), FC.BadRedshift, "not found")):
        cz = zcat if args_[2] == "z" else from_text(sub_line(text, "zred", f'zred = {{ fixed = "catalog", column = "{args_[2]}" }}'))
        try:
            cz.resolve_redshift(args_[0], args_[1])
            check(f"catalogue redshift, {lab}: refused", False, "accepted")
        except exc as e:
            check(f"catalogue redshift, {lab}: refused ({exc.__name__})", needle in str(e), str(e)[-90:])
    zfile = os.path.join(tmp, "zcat.toml")
    open(zfile, "w").write(sub_line(text, "zred", 'zred = { fixed = "catalog", column = "z" }'))
    r = subprocess.run([sys.executable, "-m", "minerva_nss.fit.run_fits", "--catalog", bad_cat,
                        "--id", "25665", "--priors", zfile, "--tag", "badz", "--out", tmp],
                       capture_output=True, text=True, cwd=HERE)
    js = os.path.join(tmp, "25665_badz_bb_mb.json")   # run_fits.py's default band set
    st = json.load(open(js)) if os.path.exists(js) else {}
    check("run_fits.py: invalid catalogue redshift -> status bad_input, exit 0",
          r.returncode == 0 and st.get("status") == "bad_input" and "-99" in st.get("reason", ""),
          st.get("reason", r.stderr[-150:]))

    # ---- 4/5/6/7 need models ---------------------------------------------------------------
    from minerva_nss.fit.read_photometry import read_photometry
    from minerva_nss.fit.build_model import build
    from minerva_nss.priors.mass_and_redshift_priors import use_tabulated_mass_prior
    from minerva_nss.fit.jax_prior_transform import JaxPriorTransform
    from minerva_nss.fit.likelihood import JaxLogLike
    from minerva_nss.fit.mass_integrated_likelihood import MassMarginal
    from efsps_photfit.model import FitModel, table_for_run
    from efsps_photfit import config as C
    phot = read_photometry(UNCOVER, ["58858"])[0]

    print("4. supported edits")
    afe = cfgs.get("afe_free") or from_text(sub_line(text, "afe", 'afe = { prior = "uniform", bounds = [-0.2, 0.6] }'))
    m = build(phot, priors=afe)
    th = m.prior_transform(np.random.default_rng(0).random((2000, m.n_dim)))
    ca = m.col["afe"]
    check("afe free: builds, 27 free parameters, afe uniform on [-0.2, 0.6]",
          m.n_dim == 27 and th[:, ca].min() >= -0.2 and th[:, ca].max() <= 0.6 and abs(th[:, ca].mean() - 0.2) < 0.02,
          f"n_dim {m.n_dim}; afe mean {th[:, ca].mean():.3f}")
    fx = from_text(sub_line(text, "gas_logn", "gas_logn = { fixed = 2.0 }"))
    m = build(phot, priors=fx)
    check("gas_logn fixed at 2: builds, 25 free", m.n_dim == 25 and m.fixed["gas_logn"] == 2.0)
    off = from_text(sub_line(text, "av_cap", 'av_cap = "none"'))
    check("av_cap = \"none\" loads", off.dust_cap() is None)
    fz = from_text(sub_line(text, "zred", "zred = { fixed = 2.31 }"))
    m = build(phot, priors=fz)
    check("zred fixed at 2.31: 25 free, zred fixed", m.n_dim == 25 and m.fixed["zred"] == 2.31 and "zred" not in m.col)
    zr = zcat.resolve_redshift(UNCOVER, "58858")
    m = build(phot, priors=zr)
    rec = zr.record(m)
    check("zred from the catalogue: fixed at 58858's z, stored with column and value, file hash kept",
          abs(m.fixed["zred"] - 3.88860391183613) < 1e-12 and rec["zred_from_catalog"]["column"] == "z"
          and rec["file_sha256"] == zcat.sha256 and rec["sha256"] != zcat.sha256
          and FC.from_record(json.loads(json.dumps(rec))).sha256 == zr.sha256,
          f"z = {m.fixed['zred']}")
    mw = build(phot, z_window=(6.0, 15.0), priors=P)
    check("programmatic window: zred bounds narrowed in the stored prior",
          tuple(mw.bounds["zred"]) == (6.0, 15.0) and
          mw.nss_prior_config.content["redshift"]["zred"]["bounds"] == [6.0, 15.0])
    mp = use_tabulated_mass_prior(build(phot, priors=P))
    capd = P.dust_cap()
    try:
        MassMarginal(mp, dust_cap={k: v for k, v in capd.items() if k != "dust2_width"})
        check("MassMarginal refuses a malformed cap", False, "accepted")
    except ValueError as e:
        check("MassMarginal refuses a malformed cap", "dust2_width" in str(e), str(e)[:100])
    rec = P.record(mp)
    check("record(model): final bounds after emulator clipping, code constants",
          rec["final_bounds"]["duste_qpah"] == [0.47, 4.58] and rec["final_bounds"]["zred"] == [0.01, 15.0]
          and rec["code_constants"] == {"mass_grid_step": 0.01, "av_per_dust2": 1.086})

    # a fit made with another emulator file (the md5 in its JSON) is not rebuilt
    check("record(model) round-trips", FC.from_record(json.loads(json.dumps(rec))).sha256 == P.sha256)
    same = {"prior": json.loads(json.dumps(rec)), "emulator": {"md5": FC.emulator_md5()}}
    check("rebuild with the fit's own emulator accepted", FC.prior_file_for_fit(same).sha256 == P.sha256)
    try:
        FC.prior_file_for_fit(dict(same, emulator={"md5": "0" * 32}), what="other.json")
        check("rebuild with another emulator file refused", False, "accepted")
    except FC.PriorFileError as e:
        check("rebuild with another emulator file refused",
              "another emulator" in str(e) and "0" * 32 in str(e), str(e)[:120])

    # fits made before prior files: what their JSON recorded is checked against --priors FILE
    import warnings
    av = 1 / FC.AV_PER_DUST2
    old = {"id": "1", "settings": {"fix_z": None, "z_window": None}, "fagn_prior": "flat1_s025",
           "emulator": {"md5": FC.emulator_md5()},
           "dust_prior": "mass",
           "dust_prior_cfg": {"d_lo": av, "d_hi": 4.0, "s": 0.2, "M1": 8.0, "M2": 9.0, "S1": -1.0,
                              "S2": 0.0, "M0": 7.0, "d_vlo": 0.5 * av},
           "nss_prior_overrides": {"fagn": ["logflat_gausstail", [-1.0, 0.25]],
                                   "duste_qpah": ["truncnormal", [2.0, 2.0]],
                                   "duste_umin": ["truncnormal", [1.0, 10.0]],
                                   "duste_gamma": ["logtruncnormal", [-2.0, 1.0]],
                                   "logmass": ["mass_function_leja20", [6.0, 12.5]],
                                   "zred": ["uniform", [0.01, 15.0]]}}
    two = copy.deepcopy(old)
    for k in ("M0", "d_vlo"):
        del two["dust_prior_cfg"][k]
    nocap, lu = copy.deepcopy(old), copy.deepcopy(old)
    nocap["dust_prior"] = "none"
    del nocap["dust_prior_cfg"]
    lu["fagn_prior"] = "loguniform"
    del lu["nss_prior_overrides"]["fagn"]
    OLD13 = os.path.join(PRIORS, "priors_prod_20261113.toml")
    for lab, summ, pf, needle in (("an old production fit, priors_prod_20261116.toml", old, PREV_FILE, None),
                                  ("an old production fit, priors_production.toml", old, PROD_FILE, "nss_prior_overrides"),
                                  ("an old two-node fit, priors_prod_20261113.toml", two, OLD13, None),
                                  ("an old two-node fit, priors_prod_20261116.toml", two, PREV_FILE, "dust_prior_cfg"),
                                  ("an old three-node fit, priors_prod_20261113.toml", old, OLD13, "dust_prior_cfg"),
                                  ("an old fit with no A_V cap, priors_prod_20261116.toml", nocap, PREV_FILE, "dust_prior"),
                                  ("an old log-uniform fagn fit, priors_prod_20261116.toml", lu, PREV_FILE, "fagn_prior"),
                                  ("an old fit with efsps's own priors, priors_efsps_original.toml", nocap,
                                   os.path.join(PRIORS, "priors_efsps_original.toml"), "fagn_prior")):
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            try:
                FC.prior_file_for_fit(summ, pf, what="old.json")
                got = None
            except FC.PriorFileError as e:
                got = str(e)
        if needle is None:
            check(f"accept {lab}", got is None and not wl, got or "; ".join(str(w.message) for w in wl))
        else:
            check(f"refuse {lab}, naming {needle}", got is not None and f"recorded: {needle}" in got,
                  (got or "accepted")[-130:])
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        FC.prior_file_for_fit(old_fit, PROD_FILE, what="old.json")
    check("an old fit JSON without the information to check: accepted with warnings",
          len(wl) == 4 and all("cannot confirm" in str(w.message) for w in wl),
          "; ".join(str(w.message)[-60:] for w in wl))

    # redshift windows: the final zred range, and its share of the full z prior
    rec_w = mw.nss_prior_config.record(mw)
    rec_f = zr.record(build(phot, priors=zr))
    wp_full = FC.window_prior_mass({"prior": rec}, what="free.json")
    wp_win = FC.window_prior_mass({"prior": rec_w}, what="window.json")
    check("z_window_of: final (emulator-clipped) zred range; window fit: its window; fixed z: None",
          FC.z_window_of({"prior": rec}) == (0.01, 15.0) and FC.z_window_of({"prior": rec_w}) == (6.0, 15.0)
          and FC.z_window_of({"prior": rec_f}) is None
          and FC.z_window_of({"settings": {"z_window": [0.0, 2.0]}}) == (0.01, 2.0),
          f"{FC.z_window_of({'prior': rec})}, {FC.z_window_of({'prior': rec_w})}")
    check("window_prior_mass, uniform z: the window's fraction of the full range",
          wp_full["P"] == 1.0 and abs(wp_win["P"] - 9.0 / 14.99) < 1e-15 and wp_full["full"] == wp_win["full"],
          f"full {wp_full['P']}, [6, 15] {wp_win['P']:.6f}; full prior {wp_win['full']}")
    from efsps_photfit.priors import RedshiftPrior
    zn = RedshiftPrior(0.01, 15.0, const_phi=False).z_nodes
    tiles = [(zn[0], zn[60]), (zn[60], zn[150]), (zn[150], zn[-1])]
    ps = [FC.window_prior_mass({"prior": cfgs["efsps_original"].with_redshift(window=t).record()},
                               what="nz.json")
          for t in tiles]
    tot = sum(p_["P"] for p_ in ps)
    check("window_prior_mass, n(z) (efsps_original): node-aligned windows tile the prior",
          abs(tot - 1.0) < 1e-9 and all(0 < p_["P"] < 1 for p_ in ps) and len({p_["full"] for p_ in ps}) == 1,
          "P = " + ", ".join(f"{p_['P']:.4f}" for p_ in ps) + f", sum {tot:.12f}")
    try:
        FC.window_prior_mass({"prior": rec_f}, what="fixedz.json")
        check("window_prior_mass refuses a fixed-z fit", False, "accepted")
    except FC.PriorFileError as e:
        check("window_prior_mass refuses a fixed-z fit", "no redshift window" in str(e), str(e)[:100])

    print("5. priors_efsps_original.toml == efsps-photfit's own FitModel transform, bitwise")
    E = cfgs["efsps_original"]
    for lab, fzv in (("free z", None), ("fixed z 7.5", 7.5)):
        me = build(phot, fzv, None, priors=E)
        raw = FitModel(me.emu, phot.bands, phot.flux, phot.err, phot.mu,
                       table=table_for_run(C.PARAMETER_TABLE, fzv, None))
        u = np.random.default_rng(5).random((5000, me.n_dim))
        a1, b1 = me.prior_transform(u), raw.prior_transform(u)
        check(f"efsps_original, {lab}: {u.shape[0]} draws bitwise", me.free == raw.free and np.array_equal(a1, b1),
              f"max |d| {np.max(np.abs(a1 - b1)):.1e}")

    print("6. priors_prod_20261116.toml vs the stored reference of the code before prior files (652a242)")
    ref = np.load(REF)
    worst = {}
    for lab, fzv in (("free", None), ("z0.1", 0.1), ("z2", 2.0), ("z6", 6.0), ("z10.5", 10.5)):
        m = use_tabulated_mass_prior(build(phot, fzv, None, priors=PREV))
        u = ref[lab + "_u"]
        ok_names = list(m.free) == list(ref[lab + "_names"])
        got = {"th_np": m.prior_transform(u),
               "th_jx": np.asarray(JaxPriorTransform(m).batch(jnp.asarray(u))),
               "ll_jx": np.asarray(JaxLogLike(m).batch(jnp.asarray(u)))}
        mm = MassMarginal(m, dust_cap=PREV.dust_cap())
        x, _ = mm.x_from_u(u)
        lp, ll = mm.batch_both(jnp.asarray(x))
        got["mm_logg"], got["mm_ll"] = np.asarray(lp), np.asarray(ll)
        parts, okall = [], ok_names
        for k, g in got.items():
            r_ = ref[f"{lab}_{k}"]
            same = np.array_equal(g, r_, equal_nan=True)
            fin = np.isfinite(r_)
            d = np.abs(g - r_)[fin]
            rel = d / np.maximum(np.abs(r_[fin]), 1e-300)
            da, dr = (float(d.max()), float(rel.max())) if d.size else (0.0, 0.0)
            worst[k] = max(worst.get(k, (0, 0)), (da, dr))
            tol = 0.0 if (a.strict or k != "mm_ll") else 1e-12
            ok = np.array_equal(np.isfinite(g), fin) and (same or dr <= tol)
            okall &= ok
            parts.append(f"{k} {'bitwise' if same else f'abs {da:.1e} rel {dr:.1e}'}")
        check(f"{lab:6s} ({u.shape[0]} draws): " + ", ".join(parts), okall)
    print("  max |diff| (abs, rel) per quantity: " + "; ".join(f"{k} {v[0]:.1e}, {v[1]:.1e}" for k, v in worst.items()))

    print("7. the top-hat mass prior (minerva_nss/prior_files/priors_tophat.toml)")
    T = cfgs["tophat"]
    mt = use_tabulated_mass_prior(build(phot, priors=T))
    lo, hi = mt.bounds["logmass"]
    rng = np.random.default_rng(9)
    uu = np.concatenate([rng.random(20000), [0.0, 1e-300, 1e-15, 0.5, 1 - 1e-16, 1.0]])
    for zz in (0.01, 0.5, 3.0, 8.0, 12.0, 15.0):
        mnp = mt.mprior.ppf(uu, np.full(uu.size, zz))
        d = np.max(np.abs(mnp - (lo + uu * (hi - lo))))
        check(f"numpy ppf = lo + u (hi - lo) at z {zz:g}", d < 1e-13, f"max |d| {d:.1e} dex")
    ptt = JaxPriorTransform(mt)
    u = rng.random((20000, mt.n_dim))
    a1, b1 = mt.prior_transform(u), np.asarray(ptt.batch(jnp.asarray(u)))
    check("top-hat: JAX transform = numpy", np.max(np.abs(a1 - b1)) < 1e-9, f"max |d| {np.max(np.abs(a1 - b1)):.1e}")
    from scipy.stats import kstest
    cz, cm = mt.col["zred"], mt.col["logmass"]
    zlo, zhi = mt.bounds["zred"]
    for zz in (0.5, 3.0, 8.0, 12.0):
        us = rng.random((20000, mt.n_dim))
        us[:, cz] = (zz - zlo) / (zhi - zlo)                     # uniform z prior: z = lo + u (hi - lo)
        tz = np.asarray(ptt.batch(jnp.asarray(us)))
        ks = kstest((tz[:, cm] - lo) / (hi - lo), "uniform")
        check(f"top-hat draws flat in log M at z {zz:g}", abs(tz[:, cz].mean() - zz) < 1e-9 and ks.pvalue > 1e-3,
              f"KS D {ks.statistic:.4f}, p {ks.pvalue:.2f}")
    print(f"\n{time.time() - t_all:.0f} s")
    print("RESULT:", "PASS" if not FAILS else "FAIL " + ", ".join(FAILS))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
