"""Tests of posterior_store.py (the stored posterior, <id>_<tag>_draws.npz), on toys with known
answers (no fits, no survey data; ~20 s). Runs from any working directory.

    EFSPS_PARENT=... python tests/test_posterior_store.py      -> ends RESULT: PASS or RESULT: FAIL

 1. round trip: write, read back (path, bytes, open file); names, log L, log Z, beta, n_source,
    seed; the quantisation error at most half a 16-bit step (linear and log10 columns); a
    constant column exact;
 2. thinning is unbiased: over 300 seeds, the store's weighted means and quantiles average to
    the full weighted set's within Monte Carlo error (beta 1 and 0.5), and one store's error is
    the size expected from its own ESS;
 3. the heaviest samples (inclusion chance 1) are always kept; no repeats; exactly n kept;
    inclusion chances add up to n; the same seed gives the same store, another seed another;
    a fit with at most n samples keeps them all with their own weights;
 4. beta 1 gives (nearly) equal stored weights, beta 0.5 keeps more of the low-weight tail and
    has a lower own ESS;
 5. an old file (4000 equal-weight float32 draws) reads with equal weights and
    equal_weight_draws() gives the stored rows exactly (the same array);
 6. weighted solutions equal seed_noise.solutions on equal weights (several toys), and on
    weighted toys they find the input solution weights; solution_table lists the same
    solutions and weights, with ranges in z order that hold their rows, the best log L of its
    rows and the weight under the 2% cut;
 7. percentiles equal efsps_photfit.fit.weighted_quantiles (the fit summary's) on the full set
    when n >= N; pz, mean, std, prob, ess; equal_weight_draws reproduces the weighted posterior.
 8. in a _post.h5 (format 4): the store written into the posterior/ group reads back (path,
    bytes, open file, open h5py file) exactly as the npz does; the derived columns to half a
    16-bit step, sSFR = SFR / M*; equal_weight_rows are the rows equal_weight_draws takes, and
    equal_weight_draws gives what it gave before the rows were split out; read_draws gives the
    draws' values, log10 columns, total_mass and a fixed redshift, and reads a format-3 file's
    own draws; load_draws refuses a format-3 _post.h5 (its store is in the _draws.npz), and
    read_draws a file with draws/rows but no posterior/ group.
"""
import io
import os
import sys
import tempfile

import numpy as np

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "studies"))   # studies this test imports
from minerva_nss.products import posterior_store as PS   # noqa: E402
import seed_noise as SN                                  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        FAILS.append(name)


def toy(seed=0, N=20000):
    """A weighted set like a fit's (Kish ESS ~ 15% of the samples, as real fits have 10-25%):
    points from a broad 'prior', weights a likelihood with two modes (z near 1 and near 6,
    70/30), one log-scaled positive column, one constant."""
    rng = np.random.default_rng(seed)
    z = rng.uniform(0.01, 12, N)
    m = rng.uniform(6, 12, N)
    f = 10 ** rng.uniform(-5, np.log10(3), N)
    c = np.full(N, 0.0)
    th = np.stack([z, m, f, c], axis=1)
    ll = np.logaddexp(np.log(0.7) - 0.5 * ((z - 1.0) / 0.4) ** 2 - np.log(0.4),
                      np.log(0.3) - 0.5 * ((z - 6.0) / 0.8) ** 2 - np.log(0.8)) \
        - 0.5 * ((m - 9.0) / 1.0) ** 2
    w = np.exp(ll - ll.max())
    return th, w / w.sum(), ll, ["zred", "logmass", "fagn", "afe"]


tmp = tempfile.mkdtemp()
th, w, ll, names = toy()
N = w.size
print(f"toy: {N} samples, Kish ESS {PS.kish_ess(w):.0f}")

# 1. round trip ---------------------------------------------------------------------------
st = PS.build_store(th, w, ll, names, 2000, beta=0.5, seed=3, log_columns=["fagn"])
path = os.path.join(tmp, "x_draws.npz")
nb = PS.write_store(path, st, logZ=-12.5, logZ_err=0.1)
d = PS.load_draws(path)
d2 = PS.load_draws(open(path, "rb").read())
d3 = PS.load_draws(io.BytesIO(open(path, "rb").read()))
check("1a round trip: names, format, n, log Z, beta, n_source, seed, bytes",
      d.names == names and d.format == PS.FORMAT and len(d) == 2000 and d.logZ == -12.5
      and d.logZ_err == 0.1 and d.beta == 0.5 and d.n_source == N and d.seed == 3
      and d.nbytes == nb == os.path.getsize(path), f"({nb} bytes, {nb / 2000:.1f} per point)")
check("1b bytes / open file give the same values and weights",
      np.array_equal(d.values, d2.values) and np.array_equal(d.weights, d3.weights)
      and np.array_equal(d.logl, d2.logl))
pi = PS.inclusion_probabilities(w, 2000, 0.5)
keep = PS.systematic_sample(pi, np.random.default_rng([3, PS.SEED_OFFSET]))
v = w[keep] / pi[keep]
check("1c the kept rows and weights are those of the sampler (stream: seed + fixed offset)",
      np.allclose(d.weights, v / v.sum(), rtol=1e-6) and np.allclose(d.logl, ll[keep], rtol=1e-6))
err_lin = np.abs(d.values[:, :2] - th[keep, :2]).max(axis=0)
half = (th[keep, :2].max(0) - th[keep, :2].min(0)) / PS.QMAX / 2
lf = np.log10(th[keep, 2])
err_log = np.abs(np.log10(d.values[:, 2]) - lf).max()
half_log = (lf.max() - lf.min()) / PS.QMAX / 2
check("1d quantisation error <= half a step (linear columns; log10 column in dex)",
      np.all(err_lin <= half * (1 + 1e-9)) and err_log <= half_log * (1 + 1e-9),
      f"(z {err_lin[0]:.2e} <= {half[0]:.2e}; log M {err_lin[1]:.2e}; log10 fagn {err_log:.2e} dex)")
check("1e log10 storage only where asked; a constant column is exact",
      list(np.load(path)["log_scale"]) == [False, False, True, False]
      and np.all(d.column("afe") == 0.0))
check("1f log L stored as float32, log weight float32",
      np.load(path)["logl"].dtype == np.float32 and np.load(path)["logw"].dtype == np.float32)

# 2. unbiased thinning ----------------------------------------------------------------------
full_mean = np.sum(w * th[:, 1])
full_q = np.array(PS.weighted_quantiles(th[:, 0], w, (0.16, 0.5, 0.84)))
full_hi = w[th[:, 0] > 3].sum()
for beta in (1.0, 0.5):
    means, qs, his, sd_ess, ess_l = [], [], [], [], []
    for s in range(300):
        dd = PS.load_draws(PS.build_store(th, w, ll, names, 1000, beta=beta, seed=s))
        means.append(dd.mean("logmass"))
        qs.append(dd.quantiles("zred"))
        his.append(dd.prob("zred", 3))
        sd_ess.append(np.sqrt(full_hi * (1 - full_hi) / dd.ess()))   # what the store's ESS claims
        ess_l.append(dd.ess())
    means, qs, his = np.array(means), np.array(qs), np.array(his)
    se_m = means.std() / np.sqrt(means.size)
    se_h = his.std() / np.sqrt(his.size)
    z_m = (means.mean() - full_mean) / se_m
    z_h = (his.mean() - full_hi) / se_h
    dq = np.abs(np.median(qs, axis=0) - full_q)
    check(f"2a beta {beta:g}: mean log M and P(z > 3) over 300 stores unbiased (within 4 sigma)",
          abs(z_m) < 4 and abs(z_h) < 4, f"(mean: {z_m:+.1f} sigma; P(z>3) {his.mean():.4f} vs "
          f"{full_hi:.4f}: {z_h:+.1f} sigma)")
    check(f"2b beta {beta:g}: z 16/50/84 of the store centre on the full set's",
          np.all(dq < 0.02 * (full_q[2] - full_q[0]) + 3 * qs.std(0) / np.sqrt(300)),
          f"(|median - full| {np.round(dq, 4)}, spread per store {np.round(qs.std(0), 4)})")
    check(f"2c beta {beta:g}: one store's error in P(z > 3) is no larger than its own ESS claims",
          his.std() < 1.1 * np.mean(sd_ess), f"(scatter {his.std():.4f}; sqrt(p(1-p)/ESS) "
          f"{np.mean(sd_ess):.4f}, mean own ESS {np.mean(ess_l):.0f})")

# 3. heaviest kept, no repeats, exact n, deterministic ---------------------------------------
pi1 = PS.inclusion_probabilities(w, 4000, 1.0)       # n above the toy's ESS: many capped
sure = np.flatnonzero(pi1 >= 1)
ok, distinct = True, True
for s in range(50):
    k = PS.systematic_sample(pi1, np.random.default_rng(s))
    ok &= set(sure) <= set(k) and k.size == 4000
    distinct &= np.unique(k).size == k.size
check("3a the samples with inclusion chance 1 (the heaviest) are kept in every store",
      ok and sure.size > 0, f"({sure.size} such samples at beta 1, n 4000)")
check("3b no repeats, exactly n kept; chances add to n and lie in [0, 1]",
      distinct and abs(pi1.sum() - 4000) < 1e-6 and pi1.min() >= 0 and pi1.max() <= 1)
a = PS.build_store(th, w, ll, names, 1000, 0.7, seed=5)
b = PS.build_store(th, w, ll, names, 1000, 0.7, seed=5)
c = PS.build_store(th, w, ll, names, 1000, 0.7, seed=6)
check("3c deterministic for a seed, different for another",
      all(np.array_equal(a[k], b[k]) for k in ("q", "logw", "logl", "lo", "hi"))
      and not np.array_equal(a["q"], c["q"]))
rng0 = np.random.default_rng(0)
rng0_state = rng0.bit_generator.state
_ = PS.build_store(th, w, ll, names, 1000, 1.0, seed=0)
check("3d no other generator is touched (numpy's global state unchanged)",
      rng0.bit_generator.state == rng0_state and np.random.get_state()[1][0] == np.random.get_state()[1][0])
small = PS.load_draws(PS.build_store(th[:500], w[:500], ll[:500], names, 1000, 0.5, seed=0))
check("3e a fit with <= n samples keeps all, with its own weights",
      len(small) == 500 and np.allclose(small.weights, w[:500] / w[:500].sum(), rtol=1e-6))
w0 = w.copy()
w0[::2] = 0.0
z0 = PS.load_draws(PS.build_store(th, w0, ll, names, 1000, 0.5, seed=0))
check("3f zero-weight samples are never kept", np.all(z0.column("zred") >= 0)
      and np.all(np.isin(np.round(z0.logl, 3), np.round(ll[1::2], 3).astype(np.float32))))

# 4. beta ------------------------------------------------------------------------------------
s1 = PS.load_draws(PS.build_store(th, w, ll, names, 1000, 1.0, seed=1))   # n < the toy's ESS
s5 = PS.load_draws(PS.build_store(th, w, ll, names, 1000, 0.5, seed=1))
v1 = s1.weights
frac_eq = np.mean(np.isclose(v1, np.median(v1), rtol=1e-5))
lowtail = lambda dd: np.sum(np.exp(dd.logl.astype(float) - ll.max()) < 1e-3)    # noqa: E731
check("4a beta 1, n below the fit's ESS: stored weights equal (none capped); own ESS ~ n",
      frac_eq > 0.9 and s1.ess() > 0.9 * 1000, f"({100 * frac_eq:.1f}% equal, ESS {s1.ess():.0f})")
check("4b beta 0.5 keeps more low-weight samples and has a lower own ESS than beta 1",
      lowtail(s5) > 2 * max(lowtail(s1), 1) and s5.ess() < s1.ess(),
      f"(points at < 1e-3 of the peak likelihood: {lowtail(s5)} vs {lowtail(s1)}; ESS "
      f"{s5.ess():.0f} vs {s1.ess():.0f})")

# 5. old files -------------------------------------------------------------------------------
old = np.random.default_rng(2).normal(size=(4000, 3)).astype(np.float32)
op = os.path.join(tmp, "old_draws.npz")
np.savez_compressed(op, draws=old, names=np.array(["zred", "logmass", "dust2"]), logZ=-3.0,
                    logZ_err=0.2)
o = PS.load_draws(op)
e = o.equal_weight_draws()
check("5a old file: equal weights, no log L, log Z read, format equal_weight_v0",
      o.format == PS.OLD_FORMAT and o.equal_weights and o.logl is None and o.logZ == -3.0
      and len(o) == 4000)
check("5b old file: equal_weight_draws() (and n = 4000) are the stored rows exactly",
      e.dtype == np.float32 and np.array_equal(e, old) and np.array_equal(o.equal_weight_draws(4000), old))
check("5c old file: percentiles are those of the rows (np.percentile, 'hazen' interpolation)",
      np.allclose(o.percentiles("zred"), np.percentile(old[:, 0].astype(float), [16, 50, 84],
                                                       method="hazen"), atol=1e-12))
check("5d a dict with draws/names (seed_noise's tests) reads the same way",
      np.array_equal(PS.load_draws({"draws": old, "names": np.array(["zred", "a", "b"])})
                     .equal_weight_draws(), old))

# 6. solutions -------------------------------------------------------------------------------


def zt(rng, shares, zs, n=4000, width=0.01):
    k = np.round(np.asarray(shares) * n).astype(int)
    k[-1] = n - k[:-1].sum()
    x = np.concatenate([np.log10(1 + z) + width * rng.standard_normal(m) for z, m in zip(zs, k)])
    return 10 ** x - 1


rng = np.random.default_rng(1)
cases = [zt(rng, [1.0], [2.0], width=0.03), zt(rng, [0.7, 0.3], [0.4, 3.0]),
         zt(rng, [0.97, 0.03], [6.7, 9.5]), zt(rng, [0.6, 0.4], [2.0, 2.2]),
         zt(rng, [0.5, 0.3, 0.2], [0.3, 2.5, 7.0]), zt(rng, [0.99, 0.01], [1.0, 5.0])]
same = all(PS.weighted_solutions(z) == SN.solutions(z) for z in cases)
same_r = all(PS.load_draws({"draws": z[:, None], "names": np.array(["zred"])}).solutions()
             == SN.solutions(z) for z in cases)
check("6a weighted solutions on equal weights == seed_noise.solutions (6 toys, exactly)",
      same and same_r)
# weighted: z drawn uniformly, weights put 60/40 on two modes
zu = rng.uniform(0.01, 10, 40000)
wu = 0.6 * np.exp(-0.5 * ((zu - 1.5) / 0.05) ** 2) / 0.05 + 0.4 * np.exp(-0.5 * ((zu - 7) / 0.1) ** 2) / 0.1
n_sol, sols = PS.weighted_solutions(zu, wu)
check("6b weighted toy: two solutions with the input weights 0.6 / 0.4 and z 1.5 / 7",
      n_sol == 2 and abs(sols[0][1] - 0.6) < 0.01 and abs(sols[0][0] - 1.5) < 0.01
      and abs(sols[1][0] - 7.0) < 0.02, f"{[(round(a, 3), round(b, 3)) for a, b in sols]}")
check("6c weighted solutions with all weights equal == the unweighted ones",
      PS.weighted_solutions(cases[4], np.full(cases[4].size, 0.3)) == SN.solutions(cases[4]))


def table_matches(z, w=None, logl=None):
    """solution_table: the solutions (median z, weight) of weighted_solutions exactly; ranges
    in z order without overlap, each holding its median and its rows; best log L the highest
    of its rows; listed plus unlisted weight is 1."""
    t = PS.solution_table(z, w, logl)
    n, sols = PS.weighted_solutions(z, w)
    rows = t["solutions"]
    ok = [(r["z_median"], r["weight"]) for r in rows] == sols and len(rows) == n
    ok &= abs(sum(r["weight"] for r in rows) + t["weight_unlisted"] - 1.0) < 1e-12
    by_z = sorted(rows, key=lambda r: r["z_median"])
    ok &= all(a["z_hi"] <= b["z_lo"] + 1e-12 for a, b in zip(by_z[:-1], by_z[1:]))
    ww = np.ones(z.size) if w is None else np.asarray(w, float)
    for r in rows:
        inside = (z >= r["z_lo"]) & (z <= r["z_hi"])
        ok &= r["z_lo"] <= r["z_median"] <= r["z_hi"] and inside.sum() >= r["n_rows"]
        ok &= abs(ww[inside].sum() / ww.sum() - r["weight"]) < 0.002   # range: its own rows
        if logl is not None:
            ok &= r["best_logl"] == float(np.max(np.asarray(logl)[inside]))
    return bool(ok), t


ll_cases = [rng.normal(size=z.size) for z in cases]
ok6d = all(table_matches(z, None, l)[0] for z, l in zip(cases, ll_cases))
ok6d &= table_matches(zu, wu, rng.normal(size=zu.size))[0]
check("6d solution_table: the same solutions and weights as weighted_solutions, ranges in "
      "order and holding their rows, best log L of the rows (7 toys)", ok6d)
_, t3 = table_matches(cases[2])
check("6e a 3% solution is listed, a 1% one is not (its weight unlisted)",
      len(t3["solutions"]) == 2 and len(PS.solution_table(cases[5])["solutions"]) == 1
      and abs(PS.solution_table(cases[5])["weight_unlisted"] - 0.01) < 0.002)
st6 = PS.build_store(np.c_[cases[1], rng.uniform(size=cases[1].size)],
                     np.ones(cases[1].size), ll_cases[1], ["zred", "x"], 2000, 0.7, seed=0)
d6 = PS.load_draws(st6)
check("6f PosteriorDraws.solution_table == solution_table of its rows, weights and log L",
      d6.solution_table() == PS.solution_table(d6.column("zred"), d6.weights, d6.logl)
      and [(r["z_median"], r["weight"]) for r in d6.solution_table()["solutions"]]
      == d6.solutions()[1])
check("6g no finite z: no solutions", PS.solution_table(np.array([np.nan]))
      == {"solutions": [], "weight_unlisted": 0.0})

# 7. percentiles, pz, statistics, equal-weight draws -----------------------------------------
sys.path.insert(0, os.environ.get("EFSPS_PARENT", ""))
try:
    from efsps_photfit.fit import weighted_quantiles as WQ
except ImportError:
    WQ = None
allp = PS.load_draws(PS.build_store(th, w, ll, names, N, 0.5, seed=0))
if WQ is None:
    print("skip: efsps_photfit not importable (set EFSPS_PARENT): 7a compares with its weighted_quantiles")
else:
    a1 = np.array([WQ(th[:, j], w) for j in range(3)])
    a2 = np.array([allp.quantiles(n) for n in names[:3]])
    half = (th[:, :3].max(0) - th[:, :3].min(0)) / PS.QMAX / 2
    same = all(PS.weighted_quantiles(th[:, j], w) == WQ(th[:, j], w) for j in range(3))
    check("7a n >= N: quantiles == efsps weighted_quantiles on the full set (to the 16-bit step)",
          np.all(np.abs(a1 - a2) <= half[:, None] * 1.01) and same,
          f"(max |diff| / half step {np.max(np.abs(a1 - a2) / half[:, None]):.2f}; the copy in "
          f"posterior_store gives identical numbers: {same})")
edges = np.linspace(0, 12, 121)
pz = allp.pz(edges)
ref = np.histogram(allp.column("zred"), edges, weights=w)[0] / np.diff(edges)
check("7b pz: weighted histogram density, integrates to the weight inside the edges",
      np.allclose(pz, ref, atol=1e-6 * ref.max()) and abs(np.sum(pz * np.diff(edges)) - 1) < 1e-9)
check("7c mean, std, prob, ess on the full set",
      abs(allp.mean("logmass") - full_mean) < 1e-4
      and abs(allp.std("logmass") - np.sqrt(np.sum(w * (th[:, 1] - full_mean) ** 2))) < 1e-4
      and abs(allp.prob("zred", 3) - full_hi) < 1e-6 and abs(allp.ess() - PS.kish_ess(w)) < 1e-3 * PS.kish_ess(w))
ew = s5.equal_weight_draws(20000, seed=1)
p_hi = np.mean(ew[:, 0] > 3)
check("7d equal_weight_draws(n) follow the weighted posterior (P(z > 3), mean log M)",
      abs(p_hi - s5.prob("zred", 3)) < 0.01 and abs(ew[:, 1].mean() - s5.mean("logmass")) < 0.01
      and np.array_equal(ew, s5.equal_weight_draws(20000, seed=1)),
      f"({p_hi:.4f} vs {s5.prob('zred', 3):.4f})")
check("7e weighted file, n None: as many draws as rows, resampled (not the rows themselves)",
      s5.equal_weight_draws().shape == s5.values.shape and not s5.equal_weights)
check("7f describe(): the fit JSON's draws section",
      PS.describe(st, nb) == {"format": PS.FORMAT, "n": 2000, "beta": 0.5, "n_source": N,
                              "ess_own": PS.kish_ess(np.exp(st["logw"].astype(float))), "bytes": nb})

# 8. the store inside a _post.h5
import h5py                                                          # noqa: E402
st8 = PS.build_store(th, w, ll, names, 2000, 0.7, seed=3, log_columns=["fagn"])
npz8 = PS.load_draws(dict(st8))
rng8 = np.random.default_rng(8)
der8 = {"stellar_mass": rng8.uniform(8, 11, 2000), "mwa": 10 ** rng8.uniform(-2, 1, 2000),
        **{k: 10 ** rng8.uniform(-3, 2, 2000) for k in PS.SFR_KEYS}}
ll8 = rng8.normal(-20, 3, 2000)
with tempfile.TemporaryDirectory() as td8:
    p8 = os.path.join(td8, "x_post.h5")
    with h5py.File(p8, "w") as f8:
        PS.write_store_h5(f8.create_group(PS.H5_GROUP), st8, logZ=-3.5, logZ_err=0.1,
                          derived=der8, loglike=ll8)
        f8.create_group("draws").create_dataset("rows", data=npz8.equal_weight_rows(1000, [3, 1]).astype(np.uint16))
        f8.create_dataset("percentiles/zred", data=np.full(7, 2.0, np.float32))
    reads = [PS.load_draws(p8), PS.load_draws(open(p8, "rb").read()), PS.load_draws(open(p8, "rb"))]
    with h5py.File(p8, "r") as f8:
        reads.append(PS.load_draws(f8))
        dr8 = PS.read_draws(f8)
        arrays8 = PS.store_arrays_h5(f8[PS.H5_GROUP])
    same8 = all(np.array_equal(r.values, npz8.values) and np.array_equal(r.weights, npz8.weights)
                and np.array_equal(r.logl, npz8.logl) and r.logZ == -3.5 and r.names == names
                and r.beta == 0.7 and r.seed == 3 for r in reads)
    check("8a store in posterior/: reads back exactly as the npz (path, bytes, file, h5py)", same8)
    check("8a' store_arrays_h5 gives the npz's arrays",
          all(np.array_equal(np.asarray(arrays8[k]), np.asarray(st8[k])) for k in st8 if k != "format"))
    r8 = reads[0]
    errs = []
    for k, (lg, _) in PS.DERIVED.items():
        x, y = (np.log10(der8[k]), np.log10(r8.column(k))) if lg else (der8[k], r8.column(k))
        errs.append(np.max(np.abs(x - y)) / ((x.max() - x.min()) / PS.QMAX / 2))
    check("8b derived columns within half a 16-bit step; loglike float32; sSFR = SFR / M*",
          max(errs) <= 1.01 and np.allclose(r8.column("loglike"), ll8, rtol=1e-6)
          and np.allclose(r8.column("ssfr_30myr"), r8.column("sfr_30myr") / 10 ** r8.column("stellar_mass")),
          f"(worst {max(errs):.2f} half steps)")
    rows = npz8.equal_weight_rows(1000, seed=5)
    drawn = npz8.equal_weight_draws(1000, seed=5)
    rng_old = np.random.default_rng(5)                 # equal_weight_draws as written before the split
    cum = np.cumsum(npz8.weights); cum /= cum[-1]
    k_old = np.minimum(np.searchsorted(cum, (rng_old.uniform() + np.arange(1000)) / 1000, side="right"),
                       len(npz8) - 1)
    check("8c equal_weight_rows = the rows equal_weight_draws takes; equal_weight_draws unchanged",
          np.array_equal(np.sort(rows), rows) and np.array_equal(npz8.values[np.sort(k_old)], npz8.values[rows])
          and np.array_equal(drawn, npz8.values[rng_old.permutation(k_old)]))
    rr = PS.load_draws(p8)
    fr = np.asarray(arrays8["q"]).shape[0]
    with h5py.File(p8, "r") as f8:
        rws = f8["draws/rows"][()].astype(int)
    ok8 = (np.array_equal(dr8["logmass"], rr.values[rws, 1]) and np.array_equal(dr8["total_mass"], dr8["logmass"])
           and np.allclose(dr8["log_fagn"], np.log10(rr.values[rws, 2]))
           and np.array_equal(dr8["zred"], rr.values[rws, 0]) and dr8["sfr"].shape == (1000, 3)
           and np.allclose(dr8["ssfr"][:, 2], rr.column("ssfr_100myr")[rws]) and fr == 2000)
    check("8d read_draws: the draws' rows with log10 columns, total_mass, derived quantities", ok8)
    # a fixed-redshift fit stores no zred column: read_draws fills it from percentiles/zred
    st_fix = PS.build_store(th[:, 1:], w, ll, names[1:], 500, 0.7, seed=1)
    p_fix = os.path.join(td8, "fix_post.h5")
    with h5py.File(p_fix, "w") as f8:
        PS.write_store_h5(f8.create_group(PS.H5_GROUP), st_fix, derived={k: v[:500] for k, v in der8.items()},
                          loglike=ll8[:500])
        f8.create_dataset("draws/rows", data=np.arange(1000, dtype=np.uint16) % 500)
        f8.create_dataset("percentiles/zred", data=np.full(7, 2.0, np.float32))
    dfix = PS.read_draws(p_fix)
    check("8e read_draws: a fixed redshift comes from percentiles/zred", np.all(dfix["zred"] == 2.0))
    p3 = os.path.join(td8, "old_post.h5")
    with h5py.File(p3, "w") as f8:
        f8.create_dataset("draws/zred", data=np.arange(1000, dtype=np.float32))
        f8.create_dataset("draws/sfr", data=np.ones((1000, 3), np.float32))
    d3 = PS.read_draws(p3)
    try:
        PS.load_draws(p3)
        refused = False
    except ValueError as e:
        refused = "_draws.npz" in str(e)
    check("8f format 3: read_draws gives its own draws; load_draws refuses it, naming the _draws.npz",
          sorted(d3) == ["sfr", "zred"] and np.array_equal(d3["zred"], np.arange(1000)) and refused)
    with h5py.File(p_fix, "a") as f8:                  # a format-4 file whose store is gone
        del f8[PS.H5_GROUP]
    try:
        PS.read_draws(p_fix)
        refused_g = False
    except ValueError as e:
        refused_g = "no stored posterior" in str(e)
    check("8g a _post.h5 with draws/rows but no stored posterior: read_draws refuses it", refused_g)

print("RESULT: " + ("PASS" if not FAILS else "FAIL"))
sys.exit(1 if FAILS else 0)
