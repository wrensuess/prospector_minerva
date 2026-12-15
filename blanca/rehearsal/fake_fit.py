"""Stands in for `python -u -m minerva_nss.fit.run_fits ...` in the local rehearsal (rehearse.py): sleeps a few
seconds (FAKE_FIT_S, default 3-6 s by id), then writes the files run_fits.py writes, in its order
(draws, the full .npz unless --no-full-npz is the last of --full-npz / --no-full-npz given,
_post.h5, the json last and atomically). Id 9999999 is
"not in the catalogue": a bad_input json, as run_fits.py writes; the id in FAKE_FIT_RAISE_ID raises. For `-m minerva_nss.products.postprocess ...` (a
postprocessing rerun from the full .npz): a new _post.h5, and the json records the rerun.

`-m minerva_nss.fit.run_fits --worker --queue Q --pass-dir PD --worker-id NAME [--max-fits M] [--latest-start EPOCH]
[--spec-queue QS] [per-fit options]`: a fit worker as the job script runs it (the fit-worker
interface): claims queue items `Q/<stem>` ("CATALOG ID PRIOR SEED OUTDIR") by renaming them into
Q/.taken (items of the catalogue and prior it fitted last first), notes each in PD/NAME.claimed,
skips (PD/<stem>.skip) any it claims after --latest-start, fits the others as above with stdout
and stderr of each fit sent to OUTDIR/<stem>.log (affinity line first, a peak-memory line last),
queues each fitted galaxy for spectra in QS, writes PD/<stem>.rc after each fit, prints one line
per fit, and exits 0 after M fits or when the queue is empty.

With --manifest FILE among the per-fit options (the job script always gives it), as run_fits.py: a
queue item must be named as its fit's files, <ID>_<PRIOR>_<BANDSET>_seed<SEED> with the
manifest's band set, and its catalogue, prior and seed must be the manifest's, else the fit is
refused (rc 1, the worker goes on); every json records the manifest ({"sha256", "run"}),
photometry.band_set and prior.file_sha256 (here the manifest's hash of that prior file: a real fit
refuses a prior file that hashes otherwise, so it records the same)."""
import json
import os
import sys
import time
import traceback
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fake_outputs as FO                                        # noqa: E402
from minerva_nss.products import posterior_store                 # noqa: E402 (via fake_outputs' path)
from minerva_nss.utils import fit_tag                            # noqa: E402

argv = sys.argv[1:]
script = [a for a in argv if a in ("minerva_nss.fit.run_fits", "minerva_nss.products.postprocess")][0]
argv = argv[argv.index(script) + 1:]


def opt(name, default=None, args=None):
    args = argv if args is None else args
    return args[args.index(name) + 1] if name in args else default


def records(man, prior):
    """What run_fits.py records of the manifest, band set and prior file in a fit's json."""
    if man is None:
        return {}
    d = man["defines"]
    p = d["priors"].get(prior) or {}
    return {"manifest": {"sha256": man["sha256"], "run": d["run"]},
            "photometry": {"band_set": d["band_set"]["name"]},
            "prior": {"file": p.get("file"), "file_sha256": p.get("sha256")}}


def manifest_refusal(man, catalog, prior, seed):
    """Why run_fits.py --manifest would refuse this fit (its catalogue, prior or seed), or None."""
    d = man["defines"]
    why = [w for w, bad in ((f"catalogue {catalog} is not in the manifest",
                             catalog not in [c["path"] for c in d["catalogs"]]),
                            (f"prior {prior} is not in the manifest", prior not in d["priors"]),
                            (f"seed {seed}, the seed rule's {d['seed']['seed']}",
                             int(seed) != d["seed"]["seed"])) if bad]
    return "; ".join(why) or None


def full_npz(args, man):
    """Whether run_fits.py would write the full .npz: the last of --full-npz / --no-full-npz
    given, else the manifest's products, else yes."""
    flags = [a for a in args if a in ("--full-npz", "--no-full-npz")]
    if flags:
        return flags[-1] == "--full-npz"
    return bool(man["defines"]["products"]["full_npz"]) if man else True


def fit(catalog, gid, tag, out, args, man=None, prior=None):
    """One fake fit, as `run_fits.py --catalog ... --id ... --tag ... --out ...` writes it."""
    os.makedirs(out, exist_ok=True)
    stem = os.path.join(out, f"{gid}_{tag}")
    print(f"[{gid}] fake fit (rehearsal), tag {tag}", flush=True)
    rec = records(man, prior)
    if gid == "9999999":
        FO.write_json(stem + ".json", dict(rec, status="bad_input", reason=f"{catalog}: object {gid} not found.",
                                           id=gid, tag=tag))
        print(f"[{gid}] BAD INPUT (not retried)", flush=True)
        return "bad_input"
    if gid == os.environ.get("FAKE_FIT_RAISE_ID"):              # a fit that crashes (worker test)
        raise RuntimeError(f"rehearsal: fit {gid} crashes")
    dt = float(os.environ.get("FAKE_FIT_S", 0)) or 3.0 + (zlib.crc32(gid.encode()) % 300) / 100.0
    time.sleep(dt)
    logz = FO.fake_logz(gid)
    # the stored posterior, in run_fits.py's format (posterior_store.py): 4000 points of 3 fake columns
    posterior_store.write_store(stem + "_draws.npz", posterior_store.build_store(
        np.ones((4000, 3)), np.ones(4000), np.zeros(4000), ["a", "b", "c"], 4000), logz, 0.1)
    if full_npz(args, man):
        np.savez_compressed(stem + ".npz", u=np.zeros((3, 2)), theta=np.zeros((3, 2)), logl=np.zeros(3),
                            w=np.ones(3), logz_draws=np.zeros(3), names=np.array(["a", "b"]))
    FO.write_post(stem + "_post.h5", logz)
    FO.write_json(stem + ".json", dict(rec, status="ok", id=gid, tag=tag, logZ=logz, logZ_err=0.1,
                                       postprocess={"postprocess_s": 0.01, "file": os.path.basename(stem) + "_post.h5"}))
    print(f"[{gid}] done, status ok: logZ {logz:.2f} after {dt:.1f} s", flush=True)
    return "ok"


def affinity_line():
    """What the job script's AFF snippet prints (Linux), or that affinity is not available."""
    try:
        a = sorted(os.sched_getaffinity(0))
        c = {open(f"/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list").read().strip() for i in a}
        return f"affinity {a} = {len(c)} physical core(s)"
    except (AttributeError, OSError):
        return "affinity: not available on this system (no sched_getaffinity / sysfs topology)"


def worker():
    """The fit-worker interface, faked fits; see the module docstring."""
    import resource
    for bad in ("--catalog", "--id", "--tag", "--seed", "--priors", "--out"):
        if bad in argv:
            print(f"fake worker: {bad} must not be given with --worker", file=sys.stderr)
            sys.exit(2)
    q, pd, name = opt("--queue"), opt("--pass-dir"), opt("--worker-id")
    max_fits = int(opt("--max-fits", 10))
    latest = float(opt("--latest-start", "inf"))
    sq = opt("--spec-queue")
    worker_only = {"--worker": 0, "--queue": 1, "--pass-dir": 1, "--worker-id": 1, "--max-fits": 1,
                   "--latest-start": 1, "--spec-queue": 1}
    per_fit, i = [], 0
    while i < len(argv):
        if argv[i] in worker_only:
            i += 1 + worker_only[argv[i]]
        else:
            per_fit.append(argv[i])
            i += 1
    man = json.load(open(opt("--manifest", args=per_fit))) if "--manifest" in per_fit else None
    band_set = man["defines"]["band_set"]["name"] if man else None
    taken = os.path.join(q, ".taken")
    os.makedirs(taken, exist_ok=True)
    engine, started, t_w = None, 0, time.time()
    print(f"fake worker {name} (rehearsal): queue {q}, at most {max_fits} fits, per-fit options {per_fit}",
          flush=True)
    while started < max_fits:
        names = sorted(n for n in os.listdir(q) if not n.startswith("."))
        if not names:
            break
        items = {}
        for n in names:
            try:
                items[n] = open(os.path.join(q, n)).read().split()
            except FileNotFoundError:
                continue                                       # another worker took it
        same = [n for n in items if engine and (items[n][0], items[n][2]) == engine]
        stem = None
        for n in same + [n for n in items if n not in same]:
            try:
                os.rename(os.path.join(q, n), os.path.join(taken, n))
                stem = n
                break
            except FileNotFoundError:
                continue
        if stem is None:
            continue
        with open(os.path.join(pd, f"{name}.claimed"), "a") as fh:
            fh.write(stem + "\n")
            fh.flush()
        cat, gid, prior, seed, out = open(os.path.join(taken, stem)).read().split()
        if time.time() > latest:
            open(os.path.join(pd, f"{stem}.skip"), "w").close()
            print(f"{stem} skipped: past --latest-start", flush=True)
            continue
        started += 1
        reused = engine == (cat, prior)
        engine = (cat, prior)
        t = time.time()
        os.makedirs(out, exist_ok=True)
        sys.stdout.flush()
        sys.stderr.flush()
        keep = os.dup(1), os.dup(2)
        lf = os.open(os.path.join(out, f"{stem}.log"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        os.dup2(lf, 1)
        os.dup2(lf, 2)
        os.close(lf)
        status = "error"
        try:
            print(affinity_line(), flush=True)
            tag = fit_tag(prior, seed, band_set)
            if f"{gid}_{tag}" != stem:
                raise SystemExit(f"REFUSED: queue item {stem} is not named as its fit's files "
                                 f"({gid}_{tag}, band set {band_set})")
            why = manifest_refusal(man, cat, prior, seed) if man else None
            if why:
                raise SystemExit(f"REFUSED (manifest): {why}")
            status = fit(cat, gid, tag, out, per_fit, man, prior)
            rc = 0
        except SystemExit as e:
            traceback.print_exc()
            rc = e.code if isinstance(e.code, int) and e.code != 0 else 1
        except Exception:
            traceback.print_exc()
            rc = 1
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e6 if sys.platform == "darwin" else 1e3)
        print(f"[worker] peak memory this fit: {peak:.0f} MB (ru_maxrss of the fake worker so far)", flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(keep[0], 1)
        os.dup2(keep[1], 2)
        os.close(keep[0])
        os.close(keep[1])
        s = os.path.join(out, stem)
        if sq and rc == 0 and os.path.exists(s + ".json") and os.path.getsize(s + ".json") > 0 \
                and os.path.exists(s + "_post.h5"):
            with open(os.path.join(sq, "." + stem), "w") as fh:
                fh.write(s + "_post.h5\n")
            os.rename(os.path.join(sq, "." + stem), os.path.join(sq, stem))
        if rc != 0:
            time.sleep(2)
        with open(os.path.join(pd, f"{stem}.rc.tmp"), "w") as fh:
            fh.write(f"{rc}\n")
        os.replace(os.path.join(pd, f"{stem}.rc.tmp"), os.path.join(pd, f"{stem}.rc"))
        print(f"{stem} rc {rc} status {status} {time.time() - t:.1f} s engine "
              f"{'reused' if reused else 'new (fake compile)'} prior-draw cache {'hit' if reused else 'miss'} "
              f"peak {peak:.0f} MB", flush=True)
    print(f"fake worker {name}: {started} fit(s) in {time.time() - t_w:.0f} s", flush=True)
    sys.exit(0)


if "--worker" in argv:
    worker()
if script == "minerva_nss.products.postprocess":
    js = json.load(open(opt("--json")))
    time.sleep(1.0)
    FO.write_post(opt("--out"), js["logZ"])
    js["postprocess"] = {"rerun_standalone": True, "rerun_after": js.get("postprocess")}
    FO.write_json(opt("--json"), js)
    print(f"[{opt('--id')}] postprocessed (fake rerun) -> {opt('--out')}", flush=True)
    sys.exit(0)
fit(opt("--catalog"), opt("--id"), opt("--tag"), opt("--out"), argv)
