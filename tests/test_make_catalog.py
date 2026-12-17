"""The catalogue builder (products/make_catalog.py) on a results folder holding two fields.

Input, made here from public data only: two synthetic catalogues (fields NORTH and SOUTH) whose
rows all carry the photometry of UNCOVER 58858 (minerva_nss/data/uncover_test.csv) under new
ids; SOUTH lacks the three HST bands, so the two fields fit different band lists. One task list
and one run config name both catalogues. One real fit per field (run_fits.py under the
config, small sampler settings, ~1 min) is cloned to every other id of its field (id and log Z
changed, so each row shows which fit filled it); some clones get spectra in generate_spectra.py's
layout. The fits are packed into shards (shards.append) as a job's packer would.

 1. Field selection: each field's release files hold exactly that field's fits, every row filled,
    with its own band list; nothing of the other field.
 2. Without a config (--catalog only): the same rows, picked by the catalogue each fit records.
 3. Kill and resume: the builder killed (SIGKILL) soon after each part it writes and restarted
    until it finishes gives the same release files as one uninterrupted build; a rerun with
    nothing changed keeps every part; a damaged part file, or a fit packed again with its
    spectra, has its part built again and nothing else.
 4. Deep validation: a _post.h5 cut short, one in the older format, one without its stored
    posterior, one zero-filled at the end (as a loose file), a shard member whose bytes changed
    after packing, a json that disagrees with its _post.h5, a fit made from the other
    catalogue and an unreadable json without a _post.h5 each get a masked row, a line in
    failed_files.txt and their task-list line in refit_list.txt; no crash. An unreadable json
    beside an intact _post.h5 is filled from the file's own copy of the summary.
 5. Refusals: a field the config does not have; a catalogue not in the config.

    python tests/test_make_catalog.py [--out DIR] [--keep]      # ~3 min on a laptop
Ends RESULT: PASS or RESULT: FAIL.
"""
import argparse
import csv
import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import h5py
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from minerva_nss.production_run import run_config as RC   # noqa: E402
from minerva_nss.production_run import shards as SH   # noqa: E402
from minerva_nss.utils import DATA_DIR, fit_stem, prior_file_name   # noqa: E402

PY = sys.executable
FIELDS = {"NORTH": 1000000, "SOUTH": 2000000}       # id offset of each field
HST = ("f435w", "f606w", "f814w")                    # left out of SOUTH
PRIOR, SEED, BAND_SET, RUN = "production", 0, "bb_mb", "twofield"
SAMPLER = {"n_live": 100, "num_delete": 20, "n_prior_start": 20000}
PRODUCTS = {"full_npz": False, "spectra": False}
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)


def env():
    e = dict(os.environ, PYTHONPATH=ROOT + (os.pathsep + os.environ["PYTHONPATH"]
                                            if os.environ.get("PYTHONPATH") else ""))
    e.setdefault("JAX_PLATFORMS", "cpu")
    return e


# ---------------------------------------------------------------------------- the input
def make_catalogs(base, n):
    """catalogs/minerva_<field>_synth.fits under base: n rows per field, use_phot = 1, the
    photometry of UNCOVER 58858 (nJy in the CSV, 10 nJy in the FITS); z_spec on two rows."""
    from astropy.io import fits
    from astropy.table import Table
    with open(os.path.join(DATA_DIR, "uncover_test.csv"), newline="") as fh:
        row = next(r for r in csv.DictReader(fh) if r["id"] == "58858")
    bands = [k[2:] for k in row if k.startswith("f_")]
    os.makedirs(os.path.join(base, "catalogs"), exist_ok=True)
    out = {}
    for field, off in FIELDS.items():
        t = Table()
        t["id"] = np.arange(off + 1, off + n + 1, dtype=np.int64)
        t["ra"] = 34.0 + 1e-3 * np.arange(n) + (off > 1500000)
        t["dec"] = -5.0 + 1e-3 * np.arange(n)
        t["use_phot"] = np.ones(n, np.int16)
        zs = np.full(n, np.nan)
        zs[:2] = [3.889, 3.9]
        t["z_spec"] = zs
        for b in bands:
            if field == "SOUTH" and b in HST:
                continue
            for p in ("f_", "e_"):
                v = float(row[p + b]) / 10.0 if row[p + b] else np.nan
                t[p + b] = np.full(n, v)
                t[p + b].unit = "10**1 nJy"
        path = os.path.join("catalogs", f"minerva_{field.lower()}_synth.fits")
        t.write(os.path.join(base, path), overwrite=True)
        out[field] = path
    # the FITS writer stores the unit as given; read_photometry wants it verbatim
    for p in out.values():
        with fits.open(os.path.join(base, p), mode="update") as h:
            for i, c in enumerate(h[1].columns):
                if c.name.startswith(("f_", "e_")):
                    h[1].header[f"TUNIT{i + 1}"] = "10**1 nJy"
    return out


def make_config(base, cats, n):
    lines = [f"{cats[f]} {off + i} {PRIOR} {SEED}" for f, off in FIELDS.items()
             for i in range(1, n + 1)]
    with open(os.path.join(base, "tasks.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    man = RC.build_config("tasks.txt", BAND_SET, "results", run=RUN, base=base,
                            sampler=SAMPLER, products=PRODUCTS, seed=SEED, allow_dirty=True,
                            command="test_make_catalog")
    RC.write_config(man, os.path.join(base, "config_used.json"))
    return man, lines


def real_fits(base, cats, fitdir, man):
    """One fit per field under the config, both at once: {field: (json path, _post.h5 path)}.
    Fits already in fitdir under the same config (a rerun with --out) are kept."""
    os.makedirs(fitdir, exist_ok=True)
    stems = {f: os.path.join(fitdir, fit_stem(o + 1, PRIOR, SEED, BAND_SET)) for f, o in FIELDS.items()}
    try:
        if all(json.load(open(p + ".json"))["config_used"]["sha256"] == man["sha256"]
               and os.path.exists(p + "_post.h5") for p in stems.values()):
            return {f: (p + ".json", p + "_post.h5") for f, p in stems.items()}
    except (OSError, ValueError, KeyError, TypeError):
        pass
    procs = {}
    for field, off in FIELDS.items():
        cmd = [PY, "-m", "minerva_nss.fit.run_fits", "--config-used", "config_used.json",
               "--catalog", cats[field], "--id", str(off + 1), "--seed", str(SEED),
               "--priors", os.path.join(ROOT, "minerva_nss", "prior_files", prior_file_name(PRIOR)),
               "--tag", f"{PRIOR}_seed{SEED}", "--out", fitdir]
        log = open(os.path.join(fitdir, f"{field}.log"), "w")
        procs[field] = (subprocess.Popen(cmd, cwd=base, env=env(), stdout=log, stderr=log), log)
    out = {}
    for field, (p, log) in procs.items():
        rc = p.wait()
        log.close()
        stem = os.path.join(fitdir, fit_stem(FIELDS[field] + 1, PRIOR, SEED, BAND_SET))
        if rc != 0 or not os.path.exists(stem + "_post.h5"):
            raise SystemExit(f"the {field} fit failed (exit {rc}): {fitdir}/{field}.log")
        out[field] = (stem + ".json", stem + "_post.h5")
    return out


def fake_spectra(f, rng):
    """Spectra and rest-frame products in generate_spectra.py's layout (values made up)."""
    grid = sorted(glob.glob(os.path.join(DATA_DIR, "spectrum_wavelength_*.npz")))[0]
    d = np.load(grid)
    nw = d["wavelength"].size
    g = f.create_group("spectra")
    g.attrs["wavelength_sha1"] = str(d["wave_sha1"])
    best = rng.uniform(1e-10, 2e-10, nw).astype(np.float32)
    g.create_dataset("bestfit", data=best)
    g.create_dataset("percentiles", data=np.stack([best * 0.9, best, best * 1.1], axis=1))
    g["percentiles"].attrs["percents"] = np.array([15.9, 50, 84.1])
    f["draws"].create_dataset("rest_mags", data=rng.uniform(20, 25, (1000, 10)).astype(np.float32))
    npc = len(f.attrs["percents"])
    for k, shape in (("rest_UVJugi", (6,)), ("rest_UVJugi_colors", (4,)), ("rest_gz", (2,)),
                     ("rest_gz_colors", ()), ("rest_NUVrJ", (3,)), ("rest_NUVrJ_colors", (2,))):
        f["percentiles"].create_dataset(k, data=rng.uniform(0.1, 2, shape + (npc,)).astype(np.float32))
        f["percentiles"].create_dataset(k + "_map", data=rng.uniform(0.1, 2, shape).astype(np.float32))
    f.attrs["spectra"] = "computed 2026-12-17T00:00:00Z: made up by test_make_catalog"


def logz_of(gid):
    """The log Z a clone gets: tells its row apart."""
    return 400.0 + (int(gid) % 100000) * 0.01


def clone(js_path, post_path, gid, dest, spectra, rng):
    """The fit's json and _post.h5 as another galaxy: id and log Z changed (both copies of the
    summary and the file's attrs agree, as the status tool checks), spectra added if asked."""
    stem = os.path.basename(js_path)[:-len(".json")]
    new = str(gid) + stem[stem.index("_"):]
    with open(js_path) as fh:
        js = json.load(fh)
    js.update(id=str(gid), logZ=logz_of(gid))
    with open(os.path.join(dest, new + ".json"), "w") as fh:
        json.dump(js, fh)
    p = os.path.join(dest, new + "_post.h5")
    shutil.copy(post_path, p)
    with h5py.File(p, "r+") as f:
        f.attrs["id"] = str(gid)
        f.attrs["logZ"] = logz_of(gid)
        s = json.loads(f["fit"].attrs["summary_json"])
        s.update(id=str(gid), logZ=logz_of(gid))
        f["fit"].attrs["summary_json"] = json.dumps(s)
        if spectra:
            fake_spectra(f, rng)
    return new, js


def pack(res, lines, fitdir, chunk, info_from=None):
    """Pack the fits of task lines into shards of `chunk` lines, named by line range; the index
    entries from the jsons in info_from (default fitdir)."""
    sdir = SH.shard_dir(res)
    os.makedirs(sdir, exist_ok=True)
    for a in range(0, len(lines), chunk):
        fits = []
        for line in lines[a:a + chunk]:
            cat, gid, prior, seed = line.split()
            stem = fit_stem(gid, prior, seed, BAND_SET)
            js_p = os.path.join(fitdir, stem + ".json")
            if not os.path.exists(js_p):
                continue
            with open(os.path.join(info_from or fitdir, stem + ".json")) as fh:
                js = json.load(fh)
            try:
                with h5py.File(os.path.join(fitdir, stem + "_post.h5"), "r") as f:
                    spec = str(f.attrs["spectra"]).startswith("computed")
            except OSError:                                  # damaged or missing (test 4)
                spec = False
            info = dict(state="DONE", spectra=spec, prior=prior, logZ=js.get("logZ"),
                        **SH.fit_record(js))
            files = [(".json", js_p)] + [(suf, os.path.join(fitdir, stem + suf)) for suf in ("_post.h5",)
                                         if os.path.exists(os.path.join(fitdir, stem + suf))]
            fits.append((stem, info, files))
        tar, idx = SH.paths(sdir, SH.shard_name(a + 1, min(a + chunk, len(lines))))
        SH.append(tar, idx, fits, job="test")


def build_input(base, n):
    """The two-field run under base/results/twofield: catalogues, task list, config, fits."""
    cats = make_catalogs(base, n)
    man, lines = make_config(base, cats, n)
    raw = os.path.join(base, "raw_fits")
    t0 = time.time()
    real = real_fits(base, cats, raw, man)
    print(f"  the two real fits ready in {time.time() - t0:.0f} s", flush=True)
    rng = np.random.default_rng(1)
    fitdir = os.path.join(base, "fits")
    os.makedirs(fitdir, exist_ok=True)
    for field, off in FIELDS.items():
        for i in range(1, n + 1):
            clone(*real[field], off + i, fitdir, spectra=(i % 4 != 0), rng=rng)
    res = os.path.join(base, "results", RUN)
    pack(res, lines, fitdir, chunk=10)
    shutil.copy(os.path.join(base, "config_used.json"), os.path.join(res, "config_used.json"))
    return cats, man, lines, res, fitdir


# ---------------------------------------------------------------------------- running and comparing
def build(base, out, *opts, log=None, timeout=900):
    """make_catalog.py from base (where the config's paths are relative to): (exit code, log)."""
    cmd = [PY, "-m", "minerva_nss.products.make_catalog", "--base", base, "--out", out] + list(opts)
    p = subprocess.run(cmd, cwd=ROOT, env=env(), capture_output=True, text=True, timeout=timeout)
    text = p.stdout + p.stderr
    if log:
        with open(log, "w") as fh:
            fh.write(text)
    return p.returncode, text


def release_files(folder):
    """The release files of a build folder, relative names (the staging folder left out)."""
    out = []
    for d, _, files in os.walk(folder):
        if os.path.relpath(d, folder).split(os.sep)[0] == ".build":
            continue
        out += [os.path.relpath(os.path.join(d, f), folder) for f in files]
    return sorted(out)


def _same_array(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return np.array_equal(a, b, equal_nan=a.dtype.kind in "fc")


def _attrs_differ(name, x, y, ignore):
    out = []
    for k in sorted(set(x) | set(y)):
        if k in ignore:
            continue
        if k not in x or k not in y:
            out.append(f"{name}: attr {k} only in one")
        elif not _same_array(x[k], y[k]) if isinstance(x[k], np.ndarray) else x[k] != y[k]:
            out.append(f"{name}: attr {k} differs")
    return out


def compare_release(a, b, ignore_attrs=()):
    """Differences between two build folders' release files: the same files; every HDF5 dataset
    (values, dtype, shape, compression, chunks) and attribute; the FITS table and header; the
    lists. [] if they are the same."""
    from astropy.io import fits
    fa, fb = release_files(a), release_files(b)
    out = [] if fa == fb else [f"files differ: {sorted(set(fa) ^ set(fb))}"]
    ign = set(ignore_attrs)
    for f in sorted(set(fa) & set(fb)):
        pa, pb = os.path.join(a, f), os.path.join(b, f)
        if f.endswith(".h5"):
            with h5py.File(pa, "r") as x, h5py.File(pb, "r") as y:
                out += _attrs_differ(f, dict(x.attrs), dict(y.attrs), ign)
                if set(x) != set(y):
                    out.append(f"{f}: datasets {sorted(set(x) ^ set(y))} in one only")
                for k in sorted(set(x) & set(y)):
                    dx, dy = x[k], y[k]
                    if (dx.compression, dx.chunks) != (dy.compression, dy.chunks):
                        out.append(f"{f}/{k}: storage differs")
                    if not _same_array(dx[()], dy[()]):
                        out.append(f"{f}/{k}: values differ")
                    out += _attrs_differ(f"{f}/{k}", dict(dx.attrs), dict(dy.attrs), ign)
        elif f.endswith(".fits"):
            with fits.open(pa) as x, fits.open(pb) as y:
                if x[1].data.tobytes() != y[1].data.tobytes():
                    out.append(f"{f}: table differs")
                hx, hy = x[1].header, y[1].header
                if [(k, v) for k, v in hx.items()] != [(k, v) for k, v in hy.items()]:
                    out.append(f"{f}: header differs")
        else:
            if open(pa).read() != open(pb).read():
                out.append(f"{f}: content differs")
    return out


def read_quant(folder):
    with h5py.File(os.path.join(folder, "quant_nss.h5"), "r") as f:
        return {k: f[k][()] for k in ("objid", "ok", "fit_status", "logZ", "part")}


def field_ids(field, n):
    return np.arange(FIELDS[field] + 1, FIELDS[field] + n + 1)


# ---------------------------------------------------------------------------- the tests
def test_fields(base, res, real, n):
    print("1. each field of a two-field results folder", flush=True)
    outs = {}
    for field in FIELDS:
        out = os.path.join(base, f"build_{field}")
        rc, log = build(base, out, "--indir", res, "--field", field, "--part-size", "15",
                        log=out + ".log")
        outs[field] = out
        if rc != 0:
            check(f"1 {field}: make_catalog.py runs", False, f"exit {rc}, log {out}.log")
            continue
        q = read_quant(out)
        ids = field_ids(field, n)
        check(f"1a {field}: the rows are exactly the field's fits", np.array_equal(q["objid"], ids),
              f"{q['objid'][:3]}...{q['objid'][-3:]}")
        check(f"1b {field}: every row filled (ok, status ok)", q["ok"].all() and not q["fit_status"].any(),
              f"{int(q['ok'].sum())}/{n}")
        check(f"1c {field}: each row from its own fit (log Z)",
              np.allclose(q["logZ"], [logz_of(i) for i in ids], rtol=0, atol=1e-3))
        with h5py.File(real[field][1], "r") as f:
            bands = [x.decode() if isinstance(x, bytes) else str(x) for x in f["obs/bands"][()]]
        with h5py.File(os.path.join(out, "spec_nss_part000.h5"), "r") as f:
            got = [x.decode() for x in f["bands"][()]]
            nb_ok = f["obsmag"].shape[1] == len(bands)
        check(f"1d {field}: its own band list ({len(bands)} bands)", got == bands and nb_ok,
              f"{len(got)} bands")
        with h5py.File(os.path.join(out, "chains_nss_part002.h5"), "r") as f:
            parts_ok = f.attrs["n_parts"] == 3 and f.attrs["first_row"] == 30 and f["objid"].shape == (n - 30,)
        check(f"1e {field}: parts of 15 rows (3 parts)", parts_ok)
        from astropy.io import fits
        cat = glob.glob(os.path.join(out, "sps_catalog", "*.fits"))[0]
        with fits.open(cat) as h:
            d = h[1].data
            filled = int((~np.isnan(np.asarray(d["z_50"], float))).sum())
            stat = set(x.strip() for x in d["fit_status"])
        check(f"1f {field}: FITS catalogue of its own catalogue, every row filled",
              os.path.basename(cat).startswith(f"minerva_{field.lower()}_synth") and filled == n
              and stat == {"ok"}, f"{filled} filled, statuses {stat}")
        miss = open(os.path.join(out, "missing_spectra.txt")).read().split()
        check(f"1g {field}: fits without spectra listed", len(miss) == n // 4, f"{len(miss)}")
        check(f"1h {field}: no failed or refit list", not os.path.exists(os.path.join(out, "failed_files.txt"))
              and not os.path.exists(os.path.join(out, "refit_list.txt")))
    return outs


def test_no_config(base, res, outs):
    print("2. a run without a config: --catalog, fits picked by the catalogue they record", flush=True)
    res2 = os.path.join(base, "results", "no_config")
    shutil.rmtree(res2, ignore_errors=True)
    shutil.copytree(SH.shard_dir(res), SH.shard_dir(res2))
    for field in FIELDS:
        out = os.path.join(base, f"build_noconfig_{field}")
        cat = os.path.join(base, "catalogs", f"minerva_{field.lower()}_synth.fits")
        rc, log = build(base, out, "--indir", res2, "--catalog", cat, "--part-size", "15",
                        "--workers", "2", log=out + ".log")
        diff = compare_release(outs[field], out, ignore_attrs=("source_dir",)) if rc == 0 else ["exit"]
        check(f"2a {field}: the same release files as under the config", rc == 0 and not diff,
              f"exit {rc}; {diff[:4]}")
    rc, log = build(base, os.path.join(base, "build_noconfig_none"), "--indir", res2)
    check("2b no config and no --catalog: refused", rc != 0 and "REFUSED" in log, log.strip()[-120:])


def kill_and_resume(base, res, out, field, n_parts, rng, max_runs=40):
    """Start the builder and SIGKILL it soon (0-0.4 s) after it records a new part, start it
    again, until it finishes. Returns (finished, kills that left some but not all parts recorded,
    kills)."""
    cmd = [PY, "-m", "minerva_nss.products.make_catalog", "--base", base, "--out", out,
           "--indir", res, "--field", field, "--part-size", "7"]

    def recorded():
        return len(glob.glob(os.path.join(out, ".build", "part*.json")))

    part_way = kills = 0
    for _ in range(max_runs):
        start = recorded()
        p = subprocess.Popen(cmd, cwd=ROOT, env=env(), stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
        while p.poll() is None and recorded() == start:
            time.sleep(0.01)
        if p.poll() is None:
            time.sleep(rng.uniform(0, 0.4))
        if p.poll() is not None:
            return p.returncode == 0, part_way, kills
        n = recorded()
        p.send_signal(signal.SIGKILL)
        p.wait()
        kills += 1
        part_way += 0 < n < n_parts
    return False, part_way, kills


def test_resume(base, res, lines, fitdir, n):
    print("3. killed and resumed; rerun; a re-packed fit", flush=True)
    field = "NORTH"
    ref = os.path.join(base, "resume_reference")
    rc, _ = build(base, ref, "--indir", res, "--field", field, "--part-size", "7", log=ref + ".log")
    out = os.path.join(base, "resume_killed")
    shutil.rmtree(out, ignore_errors=True)
    n_parts = -(-n // 7)
    done, part_way, kills = kill_and_resume(base, res, out, field, n_parts,
                                            np.random.default_rng(3))
    check("3a killed part-way again and again, resumed to the end",
          rc == 0 and done and part_way >= 3, f"{kills} kills, {part_way} with some parts written")
    diff = compare_release(ref, out)
    check("3b the same release files as an uninterrupted build", done and not diff, f"{diff[:4]}")
    left = glob.glob(os.path.join(out, "**", "*.tmp.*"), recursive=True)
    check("3c no temporary files left", not left, f"{left[:3]}")
    rc, log = build(base, out, "--indir", res, "--field", field, "--part-size", "7")
    kept = log.count("unchanged, kept")
    check("3d a rerun with nothing new keeps every part", rc == 0 and kept == n_parts
          and not compare_release(ref, out), f"{kept} parts kept")
    # a part file damaged after the build (e.g. cut short by a full disk): built again alone
    victim = os.path.join(out, "spec_nss_part002.h5")
    with open(victim, "r+b") as fh:
        fh.truncate(os.path.getsize(victim) // 2)
    rc, log = build(base, out, "--indir", res, "--field", field, "--part-size", "7")
    kept = log.count("unchanged, kept")
    check("3e a damaged part file: that part built again, the rest kept, the same files",
          rc == 0 and kept == n_parts - 1 and "part 2: rows 14-20 read and written" in log
          and not compare_release(ref, out), f"{kept} kept")
    # a fit packed again (its spectra added): only its part is read again
    res3 = os.path.join(base, "results", "repacked")
    shutil.rmtree(res3, ignore_errors=True)
    shutil.copytree(res, res3)
    shutil.copytree(out, out + "_repacked")
    gid = FIELDS[field] + 4                                  # row 3, part 0; it has no spectra
    stem = fit_stem(gid, PRIOR, SEED, BAND_SET)
    tmp = os.path.join(base, "repack")
    os.makedirs(tmp, exist_ok=True)
    for suf in (".json", "_post.h5"):
        shutil.copy(os.path.join(fitdir, stem + suf), tmp)
    with h5py.File(os.path.join(tmp, stem + "_post.h5"), "r+") as f:
        fake_spectra(f, np.random.default_rng(7))
    pack(res3, [lines[3]], tmp, chunk=10)                   # appended to shard 0000001-0000001
    rc, log = build(base, out + "_repacked", "--indir", res3, "--field", field, "--part-size", "7")
    fresh = os.path.join(base, "repacked_fresh")
    rc2, _ = build(base, fresh, "--indir", res3, "--field", field, "--part-size", "7")
    kept = log.count("unchanged, kept")
    redone = "part 0: rows 0-6 read and written" in log
    diff = compare_release(fresh, out + "_repacked", ignore_attrs=("source_dir",))
    check("3f a re-packed fit: its part read again, the other parts kept, as a fresh build",
          rc == 0 and rc2 == 0 and kept == n_parts - 1 and redone and not diff,
          f"{kept} kept; {diff[:3]}")
    miss = open(os.path.join(out + "_repacked", "missing_spectra.txt")).read()
    check("3g its spectra are in the build", stem not in miss)


def test_validation(base, res, lines, fitdir, n):
    print("4. damaged, older-format and posterior-less files: rows kept, listed, refit", flush=True)
    off = FIELDS["NORTH"]
    bad = os.path.join(base, "fits_bad")
    shutil.rmtree(bad, ignore_errors=True)
    shutil.copytree(fitdir, bad)

    def stem(i):
        return fit_stem(off + i, PRIOR, SEED, BAND_SET)

    def post(i):
        return os.path.join(bad, stem(i) + "_post.h5")

    want = {}
    raw = open(post(5), "rb").read()                         # cut short
    open(post(5), "wb").write(raw[:len(raw) // 3])
    want[5] = "post_unusable"
    with h5py.File(post(6), "r+") as f:                      # the older format
        f.attrs["format_version"] = 3
    want[6] = "post_unusable"
    with h5py.File(post(7), "r+") as f:                      # no stored posterior
        del f["posterior"]
    want[7] = "post_unusable"
    # a json cut short beside an intact _post.h5: the row comes from the file's copy of the summary
    open(os.path.join(bad, stem(9) + ".json"), "w").write('{"status": "ok", "logZ": ')
    # a json cut short and no _post.h5: status unknown
    open(os.path.join(bad, stem(14) + ".json"), "w").write('{"status": "ok", "logZ": ')
    os.remove(post(14))
    want[14] = "unknown"
    js = json.load(open(os.path.join(bad, stem(11) + ".json")))   # json and _post.h5 disagree
    js["logZ"] += 1.0
    json.dump(js, open(os.path.join(bad, stem(11) + ".json"), "w"))
    want[11] = "post_unusable"
    js = json.load(open(os.path.join(bad, stem(12) + ".json")))   # made from another catalogue
    js["catalog"] = js["catalog"].replace("north", "south")
    json.dump(js, open(os.path.join(bad, stem(12) + ".json"), "w"))
    want[12] = "post_unusable"
    res4 = os.path.join(base, "results", "damaged")
    shutil.rmtree(res4, ignore_errors=True)
    loose = 13                                               # as files only, zero-filled tail
    pack(res4, [l for l in lines if f" {off + loose} " not in l], bad, chunk=10, info_from=fitdir)
    os.makedirs(os.path.join(res4, PRIOR))
    for suf in (".json", "_post.h5"):
        shutil.copy(os.path.join(bad, stem(loose) + suf), os.path.join(res4, PRIOR))
    lp = os.path.join(res4, PRIOR, stem(loose) + "_post.h5")
    size = os.path.getsize(lp)
    with open(lp, "r+b") as fh:
        fh.seek(size - size // 50)
        fh.write(b"\0" * (size // 50))
    want[loose] = "post_unusable"
    sdir = SH.shard_dir(res4)                                # bytes changed after packing
    fits_, _, _ = SH.read_fits(sdir)
    e, name = fits_[stem(10)]
    o, sz, _ = e["m"]["_post.h5"]
    with open(SH.paths(sdir, name)[0], "r+b") as fh:
        fh.seek(o + sz // 2)
        fh.write(b"\x55" * 64)
    want[10] = "post_unusable"
    shutil.copy(os.path.join(base, "config_used.json"), os.path.join(res4, "config_used.json"))
    out = os.path.join(base, "build_damaged")
    rc, log = build(base, out, "--indir", res4, "--field", "NORTH", "--workers", "2",
                    log=out + ".log")
    check("4a make_catalog.py runs to the end", rc == 0, f"exit {rc}, log {out}.log")
    if rc != 0:
        return
    q = read_quant(out)
    codes = ["ok", "timed_out", "capped", "nonfinite", "bad_input", "post_unusable", "unknown"]
    got = {int(i) - off: codes[c] for i, c, k in zip(q["objid"], q["fit_status"], q["ok"]) if not k}
    check("4b every bad fit has its row, masked, with its status", got == want and
          np.array_equal(q["objid"], field_ids("NORTH", n)), f"{got}")
    check("4c a json cut short beside an intact _post.h5: filled from the file's own summary",
          q["ok"][list(q["objid"]).index(off + 9)] == 1)
    failed = open(os.path.join(out, "failed_files.txt")).read()
    why = {5: "truncated file", 6: "older format", 7: "no posterior group", 14: "json unreadable",
           10: "crc32", 11: "logZ differs", 12: "made from catalogue", 13: "damaged"}
    lines_f = {i: next((l for l in failed.splitlines() if stem(i) in l), "") for i in want}
    check("4d failed_files.txt names each with its reason",
          all(lines_f[i] and why[i] in lines_f[i] for i in want),
          "; ".join(f"{i}: {lines_f[i].split(chr(9))[-1][:50]}" for i in want if why[i] not in lines_f[i]))
    refit = open(os.path.join(out, "refit_list.txt")).read().split("\n")
    expect = sorted(l for l in lines if int(l.split()[1]) - off in want)
    check("4e refit_list.txt: their task-list lines", sorted(x for x in refit if x) == expect,
          f"{len([x for x in refit if x])} lines")
    rc, log = build(base, out + "_old", "--indir", res4, "--field", "NORTH", "--accept-old-format")
    q = read_quant(out + "_old")
    check("4f --accept-old-format reads the older-format fit", rc == 0 and
          q["ok"][list(q["objid"]).index(off + 6)] == 1)


def test_refusals(base, res):
    print("5. refusals", flush=True)
    out = os.path.join(base, "build_refused")
    rc, log = build(base, out, "--indir", res, "--field", "WEST")
    check("5a a field the config does not have", rc != 0 and "has no field WEST" in log,
          log.strip()[-100:])
    rc, log = build(base, out, "--indir", res)
    check("5b several fields and no --field", rc != 0 and "give --field" in log, log.strip()[-100:])
    other = os.path.join(base, "elsewhere")
    os.makedirs(other, exist_ok=True)
    src = os.path.join(base, "catalogs", "minerva_north_synth.fits")
    dst = os.path.join(other, "minerva_north_synth.fits")
    raw = bytearray(open(src, "rb").read())
    raw[-10] ^= 1                                            # same name and size, other content
    open(dst, "wb").write(bytes(raw))
    rc, log = build(base, out, "--indir", res, "--catalog", dst)
    check("5c a catalogue file that is not the config's (sha256)", rc != 0 and "sha256" in log,
          log.strip()[-100:])
    rc, log = build(base, out, "--indir", res, "--field", "SOUTH", "--catalog",
                    os.path.join(base, "catalogs", "minerva_north_synth.fits"))
    check("5d --field and --catalog of different fields", rc != 0 and "REFUSED" in log,
          log.strip()[-100:])
    import fcntl
    os.makedirs(os.path.join(out, ".build"), exist_ok=True)
    with open(os.path.join(out, ".build", "lock"), "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        rc, log = build(base, out, "--indir", res, "--field", "NORTH")
    check("5e a second builder on the same --out", rc != 0 and "another make_catalog.py" in log,
          log.strip()[-100:])
    # called in-process, as a driver would: exit codes returned, not raised; the lock and the
    # workers released, so a second call in the same process on the same --out goes through
    out_ip = os.path.join(base, "build_inprocess")
    code = (
        "import sys, json\n"
        "from minerva_nss.products.make_catalog import main\n"
        "common = ['--base', sys.argv[1], '--indir', sys.argv[2], '--out', sys.argv[3]]\n"
        "rcs = [main(common + ['--field', 'WEST']), main(['--no-such-option']),\n"
        "       main(common + ['--field', 'NORTH', '--workers', '2']),\n"
        "       main(common + ['--field', 'NORTH', '--workers', '2'])]\n"
        "print('RCS', json.dumps(rcs))\n")
    p = subprocess.run([PY, "-c", code, base, res, out_ip], cwd=ROOT, env=env(),
                       capture_output=True, text=True, timeout=900)
    text = p.stdout + p.stderr
    rcs = [json.loads(l[4:]) for l in text.splitlines() if l.startswith("RCS ")]
    check("5f in-process main(argv): refusal 1, bad option 2, build 0, again 0 (parts kept)",
          p.returncode == 0 and rcs == [[1, 2, 0, 0]] and "unchanged, kept" in text
          and os.path.exists(os.path.join(out_ip, "quant_nss.h5")), text.strip()[-200:])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=None, help="work folder (default: a temporary one, removed)")
    ap.add_argument("--keep", action="store_true", help="keep the work folder")
    ap.add_argument("--n", type=int, default=40, help="galaxies per field (at least 20)")
    a = ap.parse_args()
    base = a.out or tempfile.mkdtemp(prefix="test_make_catalog_")
    os.makedirs(base, exist_ok=True)
    print(f"work folder {base}", flush=True)
    t0 = time.time()
    try:
        cats, man, lines, res, fitdir = build_input(base, a.n)
        real = {f: (os.path.join(base, "raw_fits", fit_stem(o + 1, PRIOR, SEED, BAND_SET) + ".json"),
                    os.path.join(base, "raw_fits", fit_stem(o + 1, PRIOR, SEED, BAND_SET) + "_post.h5"))
                for f, o in FIELDS.items()}
        outs = test_fields(base, res, real, a.n)
        test_no_config(base, res, outs)
        test_resume(base, res, lines, fitdir, a.n)
        test_validation(base, res, lines, fitdir, a.n)
        test_refusals(base, res)
    finally:
        if not a.keep and not a.out:
            shutil.rmtree(base, ignore_errors=True)
    n_fail = RESULTS.count(False)
    print(f"\n{len(RESULTS)} checks in {time.time() - t0:.0f} s")
    print(f"RESULT: {'FAIL' if n_fail else 'PASS'}" + (f" ({n_fail} failed)" if n_fail else ""))
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
