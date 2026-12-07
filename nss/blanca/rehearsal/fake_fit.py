"""Stands in for `python -u nss_jax.py ...` in the local rehearsal (rehearse.py): sleeps a few
seconds (FAKE_FIT_S, default 3-6 s by id), then writes the files nss_jax.py writes, in its order
(draws, full .npz unless --no-full-npz, _post.h5, the json last and atomically). Id 9999999 is
"not in the catalogue": a bad_input json, as nss_jax.py writes. For `postprocess_nss.py ...` (a
postprocessing rerun from the full .npz): a new _post.h5, and the json records the rerun."""
import os
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fake_outputs as FO                                        # noqa: E402

argv = sys.argv[1:]
script = [a for a in argv if a.endswith((".py"))][0]
argv = argv[argv.index(script) + 1:]


def opt(name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


if script.endswith("postprocess_nss.py"):
    import json
    js = json.load(open(opt("--json")))
    time.sleep(1.0)
    FO.write_post(opt("--out"), js["logZ"])
    js["postprocess"] = {"rerun_standalone": True, "rerun_after": js.get("postprocess")}
    FO.write_json(opt("--json"), js)
    print(f"[{opt('--id')}] postprocessed (fake rerun) -> {opt('--out')}", flush=True)
    sys.exit(0)
gid, tag, out = opt("--id"), opt("--tag"), opt("--out")
os.makedirs(out, exist_ok=True)
stem = os.path.join(out, f"{gid}_{tag}")
print(f"[{gid}] fake fit (rehearsal), tag {tag}", flush=True)
if gid == "9999999":
    FO.write_json(stem + ".json", {"status": "bad_input", "reason": f"{opt('--catalog')}: object {gid} not found.",
                                   "id": gid, "tag": tag})
    print(f"[{gid}] BAD INPUT (not retried)", flush=True)
    sys.exit(0)
dt = float(os.environ.get("FAKE_FIT_S", 0)) or 3.0 + (zlib.crc32(gid.encode()) % 300) / 100.0
time.sleep(dt)
logz = FO.fake_logz(gid)
np.savez_compressed(stem + "_draws.npz", draws=np.ones((4000, 3), np.float32))
if "--no-full-npz" not in argv:
    np.savez_compressed(stem + ".npz", u=np.zeros((3, 2)), theta=np.zeros((3, 2)), logl=np.zeros(3),
                        w=np.ones(3), logz_draws=np.zeros(3), names=np.array(["a", "b"]))
FO.write_post(stem + "_post.h5", logz)
FO.write_json(stem + ".json", {"status": "ok", "id": gid, "tag": tag, "logZ": logz, "logZ_err": 0.1,
                               "postprocess": {"postprocess_s": 0.01, "file": os.path.basename(stem) + "_post.h5"}})
print(f"[{gid}] done, status ok: logZ {logz:.2f} after {dt:.1f} s", flush=True)
