"""Tests of p1_reweight_study.py (the P1 validation study) on synthetic data with known answers
(no fits, no survey data; the shipped prior files only). Runs from any folder in under a minute.

    EFSPS_PARENT=... python studies/test_p1_reweight_study.py      -> ends RESULT: PASS or RESULT: FAIL

 1. compare(): identical posteriors give zero; two solutions with shares 0.7 / 0.3 against
    0.6 / 0.4 give a share change of exactly 0.1 and 0.1 / (a sqrt(0.65 x 0.35)) seed sigmas,
    with a = 0.12 below S/N 50 and 0.28 above; 0.45 / 0.55 flips the preferred solution; the
    floor p (1 - p) >= 0.01 on a one-solution galaxy; z50 and log M50 shifts in the stated units;
    weighted and resampled forms of one posterior agree;
 2. the analysis helpers on toy rows: the ESS fraction and the photo-z bin added to the rows; f
    bins at their edges; each re-weighted row matched only to the seed pair of its target prior
    of the same galaxy; the weighted refit share by hand; the per-set numbers (90th percentile,
    share of rows above 15 points, outlier-change %) and the within-seed test;
 3. macfits end to end on two fake galaxies (one with two solutions) whose tophat "own fit" is
    the production fit's samples with exactly the prior ratio as weights: REF equals OWN (zero
    change), every row and output file is written, store sizes grow with N, thinning errors are
    the size of the store's sampling error;
 4. stage2 end to end on a folder of fake fits (old 4,000-draw format, production and tophat
    seed 0, production seed 1) and on the same fits packed into a shard: one row per ordered
    pair and per seed pair, exclusions flagged, the summary and plots written, the ESS fraction,
    weight and photo-z bin columns there, the log Z check, the same rows from both layouts.
"""
import csv
import json
import math
import os
import shutil
import sys
import tempfile
import time

import numpy as np

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # nss/: the run code, priors/, uncover_test.csv
if os.environ.get("EFSPS_PARENT"):
    sys.path.insert(0, os.environ["EFSPS_PARENT"])
import fit_config as FC                                                     # noqa: E402
import p1_reweight_study as ST                                              # noqa: E402
import posterior_store as PS                                                # noqa: E402
import reweight as RW                                                       # noqa: E402

PRIORS = os.path.join(HERE, "priors")
FAILS = []
T0 = time.time()


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        FAILS.append(name)


def two_solutions(share1, n=20000, seed=0, z1=1.0, z2=3.0, weighted=True):
    """A Post with solutions at z1 (share share1) and z2: equal numbers of points in each, the
    shares set by the weights (weighted) or by the numbers of points."""
    rng = np.random.default_rng(seed)
    if weighted:
        za = rng.normal(z1, 0.03, n // 2)
        zb = rng.normal(z2, 0.08, n // 2)
        w = np.r_[np.full(za.size, share1), np.full(zb.size, 1 - share1)]
    else:
        k = int(round(share1 * n))
        za, zb = rng.normal(z1, 0.03, k), rng.normal(z2, 0.08, n - k)
        w = None
    z = np.r_[za, zb]
    m = 9.0 + 0.1 * rng.normal(size=z.size)
    return ST.Post(z, m, w)


# 1. compare --------------------------------------------------------------------------------
A = two_solutions(0.7)
c0 = ST.compare(A, A, 30.0)
check("1a identical posteriors: no change", c0["max_dshare"] < 1e-12 and abs(c0["dz50_1pz"]) < 1e-12
      and not c0["pref_differs"] and c0["n_seg"] == 2, f"{c0['max_dshare']}, n_seg {c0['n_seg']}")
B = two_solutions(0.6, seed=1)
c = ST.compare(A, B, 30.0)
sig_lo = 0.1 / (0.12 * math.sqrt(0.65 * 0.35))
check("1b shares 0.7 / 0.3 vs 0.6 / 0.4: change 0.1 and 0.1 / (0.12 sqrt(0.65 x 0.35)) sigmas at S/N 30",
      abs(c["max_dshare"] - 0.1) < 1e-9 and abs(c["max_dshare_sig"] - sig_lo) < 1e-6 and not c["pref_differs"],
      f"({c['max_dshare']:.6f}, {c['max_dshare_sig']:.4f} vs {sig_lo:.4f})")
c80 = ST.compare(A, B, 80.0)
check("1c at S/N >= 50 a = 0.28", abs(c80["max_dshare_sig"] - 0.1 / (0.28 * math.sqrt(0.65 * 0.35))) < 1e-6)
cf = ST.compare(A, two_solutions(0.45, seed=2), 30.0)
check("1d 0.7 vs 0.45: the preferred solution differs", cf["pref_differs"] and abs(cf["max_dshare"] - 0.25) < 1e-9)
rng = np.random.default_rng(5)
S1 = ST.Post(rng.normal(2.0, 0.05, 4000), 9 + 0.1 * rng.normal(size=4000))
S2 = ST.Post(S1.z + 0.03, S1.logm + 0.2)
cs = ST.compare(S2, S1, 30.0)
q1 = PS.weighted_quantiles(S1.z, S1.w)
check("1e one solution: share change 0, floor p(1-p) >= 0.01; z50 shift / (1 + z50_B) and / width; "
      "log M50 shift",
      cs["max_dshare"] < 1e-12 and abs(cs["dz50_1pz"] - 0.03 / (1 + q1[1])) < 1e-9
      and abs(cs["dz50_w"] - 0.03 / (q1[2] - q1[0])) < 1e-9 and abs(cs["dlogm50"] - 0.2) < 1e-9,
      f"(dz50/(1+z) {cs['dz50_1pz']:.5f}, dz50/w {cs['dz50_w']:.3f})")
check("1f seed sigma: a sqrt(max(p(1-p), 0.01)), a from S/N",
      abs(ST.seed_sigma(0.999, 0.12) - 0.012) < 1e-12 and abs(ST.seed_sigma(0.5, 0.28) - 0.14) < 1e-12
      and ST.seed_a(49.9) == 0.12 and ST.seed_a(50) == 0.28 and np.isnan(ST.seed_a(np.nan)))
Aw = two_solutions(0.7, n=40000, seed=7, weighted=True)
Ae = two_solutions(0.7, n=4000, seed=8, weighted=False)
ce = ST.compare(Aw, Ae, 30.0)
check("1g weighted and equal-weight forms of the same posterior agree (shares, z50)",
      ce["max_dshare"] < 1e-3 and abs(ce["dz50_w"]) < 0.1, f"({ce['max_dshare']:.4f}, {ce['dz50_w']:.3f})")
check("1h z bins: 7-9, 9-11 and > 11 separate", ST.zbin_of(8.0) == "7-9" and ST.zbin_of(10) == "9-11"
      and ST.zbin_of(12) == ">11" and ST.zbin_of(0.2) == "<0.5" and ST.zbin_of(np.nan) == "")

# 2. analysis helpers ----------------------------------------------------------------------
def toy(gid, kind, pa, pb, **kw):
    r = dict(field="UDS", id=gid, kind=kind, prior_a=pa, prior_b=pb, seed_a=1 if kind == "seed_ref" else 0,
             seed_b=0, refused=False, excluded=False, weight=1.0, zbin="1-2.5")
    r.update(kw)
    return r


toys = [toy("1", "reweight", "production", "tophat", ess=800.0, ess_a=4000.0, z50_b=2.6),
        toy("1", "reweight", "tophat", "production", ess=3000.0, ess_a=4000.0, z50_b=0.7),
        toy("1", "seed_ref", "production", "production", ess=4000.0, ess_a=4000.0, z50_b=0.71),
        toy("1", "seed_ref", "tophat", "tophat", ess=4000.0, ess_a=4000.0, z50_b=2.5),
        toy("2", "reweight", "production", "tophat", ess=100.0, ess_a=2000.0, z50_b=5.0),
        toy("2", "reweight", "tophat", "production", ess=1500.0, ess_a=2000.0, z50_b=8.0),
        toy("2", "seed_ref", "production", "production", ess=2000.0, ess_a=2000.0, z50_b=8.1),
        toy("3", "reweight", "tophat", "production", refused=True, reason="fit status failed / ok"),
        toy("3", "seed_ref", "production", "production", ess=10.0, ess_a=10.0, z50_b=1.5),
        toy("4", "reweight", "tophat", "production", ess=10.0, ess_a=10.0, z50_b=1.0, excluded=True),
        toy("4", "seed_ref", "production", "production", ess=10.0, ess_a=10.0, z50_b=1.0, excluded=True)]
ST.add_derived(toys, "production")
check("2a ess_frac = ess / ess_a (1 for seed pairs, NaN when refused before re-weighting)",
      [r["ess_frac"] for r in toys[:2]] == [0.2, 0.75] and toys[2]["ess_frac"] == 1.0
      and toys[4]["ess_frac"] == 0.05 and np.isnan(toys[7]["ess_frac"]))
check("2b zbin_photo: the z bin of the production fit's own z50 (target side, seed 0), per galaxy",
      [r["zbin_photo"] for r in toys if r["id"] == "1"] == ["0.5-1"] * 4
      and {r["zbin_photo"] for r in toys if r["id"] == "2"} == {"7-9"}, f"({[r['zbin_photo'] for r in toys]})")
fi = ST.fbin_index([0, 0.0999, 0.1, 0.4999, 0.5, 0.9, 1.0, 1.0001, 1.3, np.nan, -0.1])
check("2c f bins [lo, hi): 0.1 and 0.5 start a bin, 1 and above in the top bin, NaN / negative none",
      list(fi) == [0, 0, 1, 3, 4, 7, 7, 7, 7, -1, -1], f"({[int(v) for v in fi]})")
mp = ST.matched_pairs(toys)
check("2d matching: each re-weighted row to the seed pair of its TARGET prior, same galaxy; no seed pair "
      "of the target, refused or excluded: unmatched",
      len(mp) == 3 and all(s["kind"] == "seed_ref" and s["prior_a"] == s["prior_b"] == r["prior_b"]
                           and s["id"] == r["id"] for r, s in mp)
      and {(r["id"], r["prior_b"]) for r, _ in mp} == {("1", "tophat"), ("1", "production"), ("2", "production")})
wt = [toy(str(i), "reweight", "production", "tophat", ess_frac=f, weight=w, zbin=z)
      for i, (f, w, z) in enumerate(((0.3, 10.0, "<0.5"), (0.6, 30.0, "<0.5"), (0.49, 5.0, "7-9"),
                                     (0.9, 1.0, "7-9")))]
wt.append(toy("9", "reweight", "production", "tophat", ess_frac=0.9, weight=4.0, zbin="7-9", refused=True))
wt.append(toy("8", "reweight", "tophat", "production", ess_frac=0.1, weight=7.0, zbin="<0.5"))
sh = ST.refit_share(wt, 0.5, "zbin", ["production", "tophat"])
check("2e weighted refit share by hand (f < 0.5 or refused; weights from the rows)",
      abs(sh[("production", "tophat", "all")][0] - 100 * (10 + 5 + 4) / 50) < 1e-9
      and abs(sh[("production", "tophat", "<0.5")][0] - 25.0) < 1e-9
      and abs(sh[("production", "tophat", "7-9")][0] - 90.0) < 1e-9
      and sh[("tophat", "production", "all")] == (100.0, 1)
      and abs(sh[("all pairs", "", "all")][0] - 100 * 26 / 57) < 1e-9
      and np.isnan(sh[("production", "tophat", "2.5-4")][0]),
      f"({sh[('production', 'tophat', 'all')]}, {sh[('all pairs', '', 'all')]})")
qrows = [dict(max_dshare=v / 100, dz50_w=-v / 100, dlogm50=v / 1000, outlier_differs=o)
         for v, o in zip(range(1, 21), [1.0, 0.0, np.nan, 0.0] * 5)]
qs = ST.quant_stats(ST.row_quants(qrows), nboot=200)
check("2f per-set numbers: p90 of share (points), |dz50|/w, |dlogM|; % above 15 points; outlier change % "
      "over z_spec rows only; standard errors",
      abs(qs["share"] - np.percentile(np.arange(1, 21), 90)) < 1e-9 and abs(qs["dz"] - qs["share"] / 100) < 1e-9
      and abs(qs["big"] - 25.0) < 1e-9 and abs(qs["odiff"] - 100 * 5 / 15) < 1e-9 and qs["n_spec"] == 15
      and qs["share_err"] > 0, f"({qs})")
check("2g within seed: equal sets pass, a set 3x larger with small errors fails",
      ST.within_seed(qs, qs) and not ST.within_seed({k: (3 * v if k in ST.P90_KEYS else 0.01) for k, v in qs.items()},
                                                    {k: (v if k in ST.P90_KEYS else 0.01) for k, v in qs.items()}))

# shared fake-fit material ------------------------------------------------------------------
prod, top = FC.load(os.path.join(PRIORS, "production.toml")), FC.load(os.path.join(PRIORS, "tophat.toml"))
md5 = FC.emulator_md5()
tmp = tempfile.mkdtemp(prefix="test_p1_study_")
NAMES = ["zred", "logmass", "dust2", "fagn"]


def samples(gid, two, N=20000):
    """Weighted samples (theta, w) of a fake production fit: one or two redshift solutions."""
    rng = np.random.default_rng(int(gid))
    if two:
        z = np.r_[rng.normal(1.2, 0.04, N // 2), rng.normal(3.5, 0.1, N - N // 2)]
    else:
        z = rng.normal(2.0, 0.05, N)
    m = rng.normal(9.5, 0.6, N).clip(6.01, 12.49)
    th = np.stack([z.clip(0.02, 14.9), m, rng.uniform(0.01, 1.0, N), 10 ** rng.uniform(-4, 0, N)], axis=1)
    w = np.exp(-0.5 * ((m - 9.5) / 0.8) ** 2) * (np.where(z < 2.5, 0.65, 0.35) if two else 1.0)
    return th, w / w.sum()


def fake_json(gid, prior_cfg, tag, seed, logz, zspec):
    return {"status": "ok", "id": gid, "tag": f"{tag}_seed{seed}", "logZ": logz, "logZ_err": 0.1,
            "catalog": "/somewhere/minerva_uds_benchmark.fits", "settings": {"seed": seed},
            "mass_prior": "tabulated", "prior": prior_cfg.record(), "emulator": {"md5": md5},
            "photometry": {"z_spec": zspec}}


# 3. macfits -------------------------------------------------------------------------------
mac = os.path.join(tmp, "mac")
os.makedirs(mac)
for gid, two in (("1000001", True), ("1000002", False)):
    th, w = samples(gid, two)
    D = PS.PosteriorDraws(NAMES, th, w, np.zeros(w.size))
    w_top, info = RW.reweight_draws(D, prod, top)              # the tophat posterior, exactly
    for tag, cfg, ww, lz in (("production", prod, w, -50.0), ("tophat", top, w_top, -50.0 + info["dlogZ"])):
        stem = os.path.join(mac, f"{gid}_{tag}_seed0")
        np.savez_compressed(stem + ".npz", u=np.zeros_like(th), theta=th, logl=np.zeros(w.size), w=ww,
                            names=np.array(NAMES))
        with open(stem + ".json", "w") as fh:
            json.dump(fake_json(gid, cfg, tag, 0, lz, 2.0), fh)
mout = os.path.join(tmp, "mac_out")
snr_csv = os.path.join(tmp, "snr.csv")
with open(snr_csv, "w") as fh:
    fh.write("id,snr_tot\n1000001,30\n1000002,80\n")
rows = ST.main(["macfits", mac, "--prior-dir", PRIORS, "--snr-csv", snr_csv, "--n-seeds", "2", "--jobs", "1",
                "--out", mout])
ro = [r for r in rows if r["comparison"] == "ref_vs_own"]
check("3a macfits: REF equals OWN when the own fit is the exact re-weighting (no change, log Z agrees)",
      len(ro) == 4 and all(r["max_dshare"] < 1e-9 and abs(r["dz50_w"]) < 1e-9 and abs(r["dlogZ_resid"]) < 1e-9
                           for r in ro), f"({[round(r['max_dshare'], 6) for r in ro]})")
nconf = len(ST.STORE_NS) * len(ST.STORE_BETAS) + 1
check("3b macfits: rows per galaxy = 2 directions x (1 + configs) + 2 sources x configs",
      len(rows) == 2 * (2 * (1 + nconf) + 2 * nconf), f"({len(rows)})")
check("3c macfits: outputs written",
      all(os.path.exists(os.path.join(mout, f)) for f in ("macfits_rows.csv", "macfits_summary.txt",
                                                           "macfits_thinning.png", "macfits_ref_vs_own.png")))
kb = {r["N"]: r["bytes"] for r in rows if r["comparison"] == "thinned_rw_vs_ref" and r["beta"] == 1.0
      and r["id"] == "1000001" and r["source"] == "production"}
check("3d store size grows with N", kb[1000] < kb[2000] < kb[3000] < kb[4000], f"({kb})")
th = [r for r in rows if r["comparison"] == "thinned_rw_vs_ref" and r["id"] == "1000001"]
# thinning error ~ the store's own sampling error sqrt(p(1-p) / ESS) <= 1 / (2 sqrt(ESS)); the toy's
# prior ratio has a heavy tail (a few low-mass points), which makes the real scatter up to ~1.6x
# what Kish's ESS says, and RMS over 2 seeds is itself noisy: the bound only catches gross errors
ratio = [r["max_dshare_sig"] * r["a_seed"] * math.sqrt(r["ess"]) for r in th]
check("3e thinning errors on a two-solution toy are the size of the store's sampling error "
      "(max |dshare| sqrt(ESS) < 4, RMS over 2 store seeds)", max(ratio) < 4, f"(max {max(ratio):.2f})")

# 4. stage2 --------------------------------------------------------------------------------
s2 = os.path.join(tmp, "s2")
os.makedirs(s2)
set_rows = []
gids = [str(2000001 + i) for i in range(12)]
for i, gid in enumerate(gids):
    th, w = samples(gid, two=(i % 2 == 0))
    D = PS.PosteriorDraws(NAMES, th, w, np.zeros(w.size))
    w_top, info = RW.reweight_draws(D, prod, top)
    for tag, cfg, ww, seed in (("production", prod, w, 0), ("tophat", top, w_top, 0), ("production", prod, w, 1)):
        pick = np.random.default_rng([int(gid), seed, len(tag)]).choice(w.size, 4000, p=ww)
        stem = os.path.join(s2, f"{gid}_{tag}_seed{seed}")
        np.savez_compressed(stem + "_draws.npz", draws=th[pick].astype(np.float32), names=np.array(NAMES),
                            logZ=np.asarray(-50.0), logZ_err=np.asarray(0.1))
        with open(stem + ".json", "w") as fh:
            json.dump(fake_json(gid, cfg, tag, seed, -50.0 + (info["dlogZ"] if tag == "tophat" else 0.0), 2.0), fh)
    set_rows.append(dict(field="UDS", id=gid, z_spec=2.0 if i % 2 else 1.2, mag444=25.0,
                         half="tune" if i < 6 else "check", role="core",
                         catalog_file="minerva_uds_benchmark.fits", snr_tot=30.0 if i < 8 else 80.0))
set_csv = os.path.join(tmp, "set.csv")
with open(set_csv, "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(set_rows[0]))
    wr.writeheader()
    wr.writerows(set_rows)
sout = os.path.join(tmp, "s2_out")
args = ["--prior-dir", PRIORS, "--priors", "production,tophat", "--set", set_csv, "--jobs", "1",
        "--seed-ref", "production", "--exclude", f"UDS:{gids[0]}"]
rows2, info2 = ST.main(["stage2", s2, "--out", sout, "--macfits-rows", os.path.join(mout, "macfits_rows.csv")]
                       + args)
rw = [r for r in rows2 if r["kind"] == "reweight"]
sr = [r for r in rows2 if r["kind"] == "seed_ref"]
check("4a stage2: one row per galaxy and ordered pair, one per seed pair",
      len(rw) == 2 * len(gids) and len(sr) == len(gids), f"({len(rw)}, {len(sr)})")
check("4b stage2: re-weighting matches the own fit about as well as another seed does (median "
      "share change < 1.5 sigma; nothing refused; z_spec, z bin and S/N carried)",
      not any(r["refused"] for r in rw) and np.median([r["max_dshare_sig"] for r in rw]) < 1.5
      and all(r["zbin"] in ("1-2.5",) for r in rw) and {r["snr"] for r in rw} == {30.0, 80.0},
      f"(median {np.median([r['max_dshare_sig'] for r in rw]):.2f})")
check("4c stage2: --exclude flags that galaxy's rows only",
      {r["id"] for r in rows2 if r["excluded"]} == {gids[0]})
check("4d stage2: outputs written (the macfits ESS-fraction plot with --macfits-rows)",
      all(os.path.exists(os.path.join(sout, f)) for f in ("stage2_rows.csv", "stage2_summary.txt",
                                                          "stage2_matched_vs_seed.png",
                                                          "stage2_refit_share.png",
                                                          "store_vs_draws_essfrac.png")))
check("4e stage2: log Z check (re-weighted minus own) near zero",
      np.median([abs(r["dlogZ_resid"]) for r in rw]) < 0.2, f"({np.median([abs(r['dlogZ_resid']) for r in rw]):.3f})")
summ = open(os.path.join(sout, "stage2_summary.txt")).read()
check("4f stage2: ESS fraction, weight and photo-z bin columns; summary sections A-G",
      all(abs(r["ess_frac"] - r["ess"] / r["ess_a"]) < 1e-12 for r in rw) and all(r["ess_frac"] == 1.0 for r in sr)
      and {r["weight"] for r in rows2} == {1.0} and all(r["zbin_photo"] for r in rows2)
      and all(f"\n{s}. " in summ for s in "ABCDEFG"), f"({[s for s in 'ABCDEFG' if f'{chr(10)}{s}. ' not in summ]})")
import shards as SH                                                          # noqa: E402
sd = os.path.join(tmp, "run", "shards")
os.makedirs(sd)
tarp, idxp = SH.paths(sd, SH.shard_name(1, 36))
stems = sorted(f[:-5] for f in os.listdir(s2) if f.endswith(".json"))
SH.append(tarp, idxp, [(s, {"state": "DONE", "spectra": False, "prior": s.split("_")[1], "logZ": -50.0},
                        [(suf, os.path.join(s2, s + suf)) for suf in (".json", "_draws.npz")]) for s in stems], job="t")
rows3, _ = ST.main(["stage2", sd, "--out", os.path.join(tmp, "s3_out")] + args)
key = lambda r: (r["id"], r["kind"], r["prior_a"], r["prior_b"], round(r.get("max_dshare", -1), 9),  # noqa: E731
                 round(r.get("ess", -1), 6))
check("4g stage2 on the shard folder (read in place): the same rows", sorted(map(key, rows2)) == sorted(map(key, rows3)))

shutil.rmtree(tmp, ignore_errors=True)
print(f"({time.time() - T0:.0f} s)")
print("RESULT: " + ("PASS" if not FAILS else "FAIL"))
sys.exit(1 if FAILS else 0)
