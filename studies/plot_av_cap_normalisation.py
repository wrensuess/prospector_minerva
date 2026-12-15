"""Plots of studies/av_cap_normalisation.py, from its CSV outputs only (no fits are read).

    python studies/plot_av_cap_normalisation.py --in RESULTS --out PNGDIR

RESULTS is the study's --out folder; a plot whose CSVs are not there is skipped. PNGs:
  av_cap_prior.png         N(M), and p(log M | z) of the file against the effective one of (a)
                           (file x N(M) / C(z)) at the redshifts of prior_mass.csv
  av_cap_specz_bins.png    spec-z set, core: outlier % and sigma_NMAD by z_spec bin, (a) vs (b),
                           with the galaxy count of each bin
  av_cap_specz_share.png   spec-z set: change of the posterior share at the true z, (b) - (a),
                           against z_spec
  av_cap_catalog.png       catalogue set: weighted % of galaxies whose z50 moves by
                           > 0.15 (1 + z50) from (a) to (b) by F444W bin; weighted z50
                           histograms under (a) and (b)
  av_cap_classes.png       the classes table: share at the true z under (a) and (b), galaxy by
                           galaxy, grouped by class (the seed-0 choice of each galaxy)
  av_cap_f.png             f = ESS after / ESS before re-weighting to (b), every fit of the
                           spec-z and catalogue sets, with the 0.5 line
"""
import argparse
import csv
import math
import os

import numpy as np

#: (a) and (b) keep one colour each in every panel; grey is the prior file's
COL_A, COL_B, COL_FILE, COL_THIRD = "#257de0", "#f47230", "#666666", "#00b894"
INK, GRID = "#191919", "#e6e6e6"


def read(path):
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return list(csv.DictReader(fh))


def col(rows, k, kind=float):
    out = []
    for r in rows:
        v = r.get(k, "")
        if kind is float:
            try:
                out.append(float(v))
            except (TypeError, ValueError):
                out.append(np.nan)
        else:
            out.append(v)
    return np.array(out) if kind is float else out


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.edgecolor": "#999999", "axes.labelcolor": INK, "xtick.color": INK,
                         "ytick.color": INK, "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": 0.6, "axes.axisbelow": True, "font.size": 9,
                         "legend.frameon": False})
    return plt


def plot_prior(src, out):
    N, M = read(os.path.join(src, "prior_N.csv")), read(os.path.join(src, "prior_mass.csv"))
    if not (N and M):
        return None
    plt = _plt()
    zs = sorted(set(col(M, "z")))
    fig, axes = plt.subplots(1, 1 + len(zs), figsize=(3.2 * (1 + len(zs)), 3.2))
    ax = axes[0]
    ax.plot(col(N, "logm"), col(N, "N_analytic"), color=INK, lw=2, label="closed form")
    ax.plot(col(N, "logm"), col(N, "N_numeric"), "o", ms=4, mfc="none", color=COL_A,
            label="numerical")
    ax.set_xlabel("log M")
    ax.set_ylabel("N(M): dust2 prior surviving the cap")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7)
    z = col(M, "z")
    for ax, zz in zip(axes[1:], zs):
        s = z == zz
        lm = col(M, "logm")[s]
        ax.plot(lm, col(M, "p_file")[s], color=COL_FILE, lw=2, label="file = (b)")
        ax.plot(lm, col(M, "p_a")[s], color=COL_A, lw=2, label="(a) = file x N / C(z)")
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 1.0)
        ax.set_xlabel("log M")
        ax.set_title(f"p(log M | z = {zz:g})")
        ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    p = os.path.join(out, "av_cap_prior.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


def plot_specz_bins(src, out):
    B = read(os.path.join(src, "specz_bins.csv"))
    if not B:
        return None
    B = [r for r in B if r["bin"] != "all"]
    plt = _plt()
    lab = col(B, "bin", str)
    n = col(B, "n")
    x = np.arange(len(B))
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True)
    for ax, key, yl in ((axes[0], "out", "outlier % (|dz| > 0.15)"), (axes[1], "nmad", "sigma_NMAD")):
        ax.plot(x, col(B, f"{key}_a"), "-o", color=COL_A, lw=2, ms=6, label="(a) as fitted")
        ax.plot(x, col(B, f"{key}_b"), "-s", color=COL_B, lw=2, ms=6, label="(b) normalised per mass")
        ax.set_ylabel(yl)
        ax.legend(fontsize=8)
    top = np.nanmax(np.r_[col(B, "out_a"), col(B, "out_b")])
    for xi, ni in zip(x, n):
        axes[0].annotate(f"n={int(ni)}", (xi, top * 1.08), ha="center", fontsize=7, color="#666666")
    axes[0].set_ylim(0, top * 1.18)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(lab)
    axes[1].set_xlabel("z_spec bin")
    axes[0].set_title("spec-z set, core galaxies: draw medians under (a) and (b)")
    fig.tight_layout()
    p = os.path.join(out, "av_cap_specz_bins.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


def plot_specz_share(src, out):
    G = read(os.path.join(src, "specz_galaxies.csv"))
    if not G:
        return None
    plt = _plt()
    zs, d = col(G, "z_spec"), col(G, "p_true_b") - col(G, "p_true_a")
    ok = np.isfinite(d) & (col(G, "refit", str) != np.array(["True"] * len(G)))
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.scatter(zs[ok], d[ok], s=8, color=COL_B, alpha=0.6, linewidths=0)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlim(0, np.nanmax(zs[ok]) * 1.03)
    ax.set_xlabel("z_spec")
    ax.set_ylabel("share at the true z: (b) - (a)")
    ax.set_title(f"spec-z set, every galaxy ({ok.sum()}): change of the posterior share "
                 f"within 0.15 (1 + z_spec)", fontsize=9)
    fig.tight_layout()
    p = os.path.join(out, "av_cap_specz_share.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


def plot_catalog(src, out):
    Mg, G = read(os.path.join(src, "catalog_mag.csv")), read(os.path.join(src, "catalog_galaxies.csv"))
    if not (Mg and G):
        return None
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    x = np.arange(len(Mg))
    ax.bar(x - 0.2, col(Mg, "down"), 0.38, color=COL_B, label="moved down")
    ax.bar(x + 0.2, col(Mg, "up"), 0.38, color=COL_A, label="moved up")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\nn={int(n)}" for b, n in zip(col(Mg, "bin", str), col(Mg, "n"))])
    ax.set_xlabel("F444W bin")
    ax.set_ylabel("weighted % with |dz50| > 0.15 (1 + z50_a)")
    ax.set_title("catalogue set: z50 moved from (a) to (b)")
    ax.legend(fontsize=8)
    ax = axes[1]
    ok = col(G, "refit", str) != np.array(["True"] * len(G))
    ok &= np.array(col(G, "has_fit", str)) == "True"
    w = col(G, "weight")[ok]
    bins = np.linspace(0, 15, 61)
    for k, c, nm in (("a", COL_A, "(a) as fitted"), ("b", COL_B, "(b) normalised per mass")):
        ax.hist(col(G, f"z50_{k}")[ok], bins=bins, weights=w / w.sum(), histtype="step", lw=2,
                color=c, label=nm)
    ax.set_yscale("log")
    ax.set_xlabel("z50")
    ax.set_ylabel("weighted fraction per bin")
    ax.set_title("catalogue set: weighted z50")
    ax.legend(fontsize=8)
    fig.tight_layout()
    p = os.path.join(out, "av_cap_catalog.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


def plot_classes(src, out):
    C = read(os.path.join(src, "specz_classes.csv"))
    if not C:
        return None
    C = [r for r in C if r.get("primary") == "True" and r.get("p_true_a", "") != ""]
    if not C:
        return None
    plt = _plt()
    classes = list(dict.fromkeys(r["cls"] for r in C))
    fig, ax = plt.subplots(figsize=(max(8, 0.24 * len(C) + 2), 4))
    x, ticks, labs = 0, [], []
    for i, cls in enumerate(classes):
        rr = [r for r in C if r["cls"] == cls]
        xs = np.arange(x, x + len(rr))
        pa, pb = col(rr, "p_true_a"), col(rr, "p_true_b")
        ax.vlines(xs, np.minimum(pa, pb), np.maximum(pa, pb), color="#999999", lw=1)
        ax.plot(xs, pa, "o", color=COL_A, ms=6, label="(a) as fitted" if i == 0 else None)
        ax.plot(xs, pb, "s", color=COL_B, ms=5, mfc="none", mew=1.5,
                label="(b) normalised per mass" if i == 0 else None)
        ticks.append(xs.mean())
        labs.append(f"{cls}\n(n={len(rr)})")
        if i:
            ax.axvline(x - 0.5, color="#bbbbbb", lw=0.8)
        x += len(rr)
    ax.set_xticks(ticks)
    ax.set_xticklabels(labs, fontsize=7, rotation=30, ha="right")
    ax.set_ylabel("share at the true z")
    ax.set_ylim(-0.03, 1.03)
    ax.set_title("galaxies by class: posterior share within 0.15 (1 + z_spec), seed-0 choice")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    p = os.path.join(out, "av_cap_classes.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


def plot_f(src, out):
    sets = [(nm, read(os.path.join(src, f"{nm}_fits.csv"))) for nm in ("specz", "catalog")]
    sets = [(nm, r) for nm, r in sets if r]
    if not sets:
        return None
    plt = _plt()
    fig, axes = plt.subplots(1, len(sets), figsize=(5 * len(sets), 3.4), squeeze=False)
    bins = np.linspace(0, 1, 51)
    for ax, (nm, R) in zip(axes[0], sets):
        route = col(R, "route", str)
        for rt, c in (("direct", COL_B), ("via", COL_THIRD)):
            s = np.array([x == rt for x in route])
            if s.any():
                f = col(R, "f_b")[s]
                ax.hist(f, bins=bins, histtype="step", lw=2, color=c,
                        label=f"{rt} fits (n={s.sum()}, {int((f < 0.5).sum())} below 0.5)")
        ax.axvline(0.5, color=INK, lw=1, ls="--")
        ax.annotate("trusted from 0.5", (0.51, 0.9), xycoords=("data", "axes fraction"), fontsize=7)
        ax.set_yscale("log")
        ax.set_xlabel("f = ESS after / ESS before, re-weighting to (b)")
        ax.set_ylabel("fits")
        ax.set_title(f"{nm} set")
        ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    p = os.path.join(out, "av_cap_f.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--in", dest="src", required=True, help="the study's output folder")
    ap.add_argument("--out", required=True, help="folder for the PNGs")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    made = []
    for fn in (plot_prior, plot_specz_bins, plot_specz_share, plot_catalog, plot_classes, plot_f):
        p = fn(a.src, a.out)
        print(f"{fn.__name__}: {p or 'skipped (no CSV)'}")
        if p:
            made.append(p)
    return made


if __name__ == "__main__":
    main()
