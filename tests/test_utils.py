"""Tests of utils.py, the helpers several run files share (seconds, no private data):

 1. weighted_percentiles / weighted_quantiles equal efsps-photfit's fit.weighted_quantiles on
    continuous samples, ignore non-finite values, do not depend on the order of tied values, and
    hold a value many samples share; kish_ess is (sum w)^2 / sum w^2.
 2. write_atomic writes bytes and text, leaves no temporary file, and keeps the old file when the
    write fails; retry retries OSError, passes FileNotFoundError through, raises the last error.
 3. fit_stem / parse_stem round-trip, with a prior tag that has "_" in it, with and without a
    band set; a prior name ending in a band set's name is refused.
 4. unfinished_stems: fits of a pass with no .rc and no .skip, from w.fit and w.post, with lines of
    4 fields (names without a band set) and 5 fields (CATALOG ID PRIOR SEED BANDSET).
 5. utils imports neither JAX nor efsps (pipeline_status.py runs where they are not installed).

    python tests/test_utils.py        -> ends RESULT: PASS or RESULT: FAIL
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from minerva_nss import utils as U   # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


# 1. weighted statistics ---------------------------------------------------------------------
rng = np.random.default_rng(1)
x = rng.normal(size=5000)
w = rng.exponential(size=5000)
try:
    U.add_efsps_to_path()
    from efsps_photfit.fit import weighted_quantiles as WQ
    ref = WQ(x, w, (0.025, 0.16, 0.5, 0.84, 0.975))
    got = U.weighted_quantiles(x, w, (0.025, 0.16, 0.5, 0.84, 0.975))
    check("1a weighted_quantiles == efsps fit.weighted_quantiles (continuous samples)", got == ref,
          f"max |diff| {np.max(np.abs(np.subtract(got, ref))):.1e}")
except ImportError:
    print("  skip 1a: efsps_photfit not importable (set EFSPS_PARENT)")
xn = x.copy()
xn[:100] = np.nan
check("1b non-finite values are left out",
      np.allclose(U.weighted_percentiles(xn, w, [50]), U.weighted_percentiles(x[100:], w[100:], [50])))
xt = np.array([0.0, 1.0, 1.0, 1.0, 2.0])
wt = np.array([1.0, 3.0, 1.0, 2.0, 1.0])
p = np.random.default_rng(2).permutation(5)
check("1c tied values: the result does not depend on the input order",
      np.array_equal(U.weighted_percentiles(xt, wt, [10, 50, 90]),
                     U.weighted_percentiles(xt[p], wt[p], [10, 50, 90])))
xz = np.concatenate([np.zeros(300), rng.uniform(1, 2, 700)])
wz = np.concatenate([rng.uniform(0.5, 1.5, 300), np.ones(700)])
fz = wz[:300].sum() / wz.sum()
check("1d a value 30% of the weight shares holds its percentiles (the 15.9th and 25th are 0)",
      np.all(U.weighted_percentiles(xz, wz, [15.9, 25.0]) == 0.0), f"zero weight {fz:.3f}")
x2 = np.stack([x, 2 * x], axis=1)
check("1e along axis 0: (N, M) -> (M, P)",
      U.weighted_percentiles(x2, w, [16, 50, 84]).shape == (2, 3)
      and np.allclose(U.weighted_percentiles(x2, w, [50])[1], 2 * U.weighted_percentiles(x, w, [50])))
check("1f kish_ess", np.isclose(U.kish_ess(w), w.sum() ** 2 / (w ** 2).sum())
      and U.kish_ess(np.ones(10)) == 10.0 and U.kish_ess(np.zeros(3)) == 0.0)

# 2. files -----------------------------------------------------------------------------------
tmp = tempfile.mkdtemp()
pb, pt = os.path.join(tmp, "a.bin"), os.path.join(tmp, "sub", "b.txt")
U.write_atomic(pb, b"\x00\x01")
U.write_atomic(pt, "hello\n", makedirs=True, fsync=False)
check("2a write_atomic: bytes and text, no temporary file left",
      open(pb, "rb").read() == b"\x00\x01" and open(pt).read() == "hello\n"
      and not [n for n in os.listdir(tmp) + os.listdir(os.path.dirname(pt)) if ".tmp." in n])
try:
    U.write_atomic(pb, object())                # fails inside the write
except TypeError:
    pass
check("2b a failed write keeps the old file and removes its temporary file",
      open(pb, "rb").read() == b"\x00\x01" and not [n for n in os.listdir(tmp) if ".tmp." in n])
calls = []


def flaky():
    calls.append(1)
    if len(calls) < 3:
        raise OSError("transient")
    return "ok"


check("2c retry: OSError retried until it works", U.retry(flaky, (0.0, 0.0, 0.0)) == "ok" and len(calls) == 3)
try:
    U.retry(lambda: open(os.path.join(tmp, "absent")), (0.0, 0.0))
    nf = False
except FileNotFoundError:
    nf = True
check("2d retry: FileNotFoundError passes through at once", nf)
n = []


def always():
    n.append(1)
    raise PermissionError("still")


try:
    U.retry(always, (0.0, 0.0))
    last = None
except PermissionError as e:
    last = e
check("2e retry: the last error is raised after len(waits) + 1 tries", last is not None and len(n) == 3)

# 3. fit names -------------------------------------------------------------------------------
s = U.fit_stem("1197855", "cosmos2020_flat_below_1e9", 3)
check("3a fit_stem / parse_stem round trip (a prior tag with '_')",
      s == "1197855_cosmos2020_flat_below_1e9_seed3"
      and U.parse_stem(s) == ("1197855", "cosmos2020_flat_below_1e9", 3, None)
      and U.parse_stem("not_a_fit") is None)
names = {b: U.fit_stem("310145", "production", 0, b) for b in U.BAND_SET_NAMES}
check("3b with a band set: <id>_<prior>_<band set>_seed<S>, parsed back for every band set",
      names == {"bb": "310145_production_bb_seed0", "bb_mb": "310145_production_bb_mb_seed0",
                "bb_mb_miri": "310145_production_bb_mb_miri_seed0"}
      and all(U.parse_stem(n) == ("310145", "production", 0, b) for b, n in names.items())
      and U.parse_stem("7_a_b_bb_mb_seed-1") == ("7", "a_b", -1, "bb_mb"), str(names))
bad = []
for prior in ("x_bb", "x_bb_mb", "x_bb_mb_miri"):
    try:
        U.fit_stem("1", prior, 0, "bb")
        bad.append(prior)
    except ValueError:
        pass
try:
    U.fit_stem("1", "production", 0, "uv")
    bad.append("band set uv")
except ValueError:
    pass
check("3c a prior name ending in a band set's name, and an unknown band set, are refused",
      not bad, str(bad))

# 4. a pass's unfinished fits ----------------------------------------------------------------
pd = os.path.join(tmp, "pass")
os.makedirs(pd)
with open(os.path.join(pd, "w.fit"), "w") as fh:
    fh.write("c.fits 1 production 0\nc.fits 2 production 0\nc.fits 3 production 0\n")
with open(os.path.join(pd, "w.post"), "w") as fh:
    fh.write("c.fits 4 production 0\nc.fits 5 production 0 bb_mb\nc.fits 6 production 0 bb\n")
open(os.path.join(pd, "1_production_seed0.rc"), "w").write("0\n")
open(os.path.join(pd, "6_production_bb_seed0.rc"), "w").write("0\n")
open(os.path.join(pd, "2_production_seed0.skip"), "w").close()
check("4a unfinished_stems: no .rc and no .skip, from both lists",
      U.unfinished_stems(pd) == {"3_production_seed0", "4_production_seed0",
                                 "5_production_bb_mb_seed0"}
      and U.unfinished_stems(pd, ("w.post",)) == {"4_production_seed0", "5_production_bb_mb_seed0"}
      and U.unfinished_stems(os.path.join(tmp, "nope")) == set())

# 5. no JAX, no efsps ------------------------------------------------------------------------
out = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, %r); "
                      "import minerva_nss.utils; "
                      "print(sorted(m for m in sys.modules if m.split('.')[0] in "
                      "('jax', 'jaxlib', 'efsps_photfit', 'efsps', 'scipy')))" % HERE],
                     capture_output=True, text=True)
check("5a utils imports neither JAX nor efsps (nor scipy)", out.stdout.strip() == "[]",
      out.stdout.strip() or out.stderr.strip()[-200:])

print(f"\nRESULT: {'FAIL' if FAILS else 'PASS'}" + (f" ({len(FAILS)} failed: {FAILS})" if FAILS else ""))
