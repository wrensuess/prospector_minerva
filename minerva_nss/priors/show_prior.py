"""Show, compare or plot a prior.

Prints every parameter's prior by section: free or fixed, its kind and arguments, the science
bounds in the file and the final bounds a fit uses (clipped to the emulator's trained range),
and the A_V cap. With --diff it prints only what differs from another prior. With --plot it
also draws histograms of prior draws: one panel per free parameter, log M in redshift slices,
and the A_V cap in (log M, dust2).

    python -m minerva_nss.priors.show_prior PRIOR                      every parameter's prior
    python -m minerva_nss.priors.show_prior PRIOR --diff OTHER         only what differs from OTHER
    python -m minerva_nss.priors.show_prior PRIOR --plot PNG [--n N]   also histograms of N draws (100000)

PRIOR and OTHER are prior files (prior_files/priors_<name>.toml) or fit JSONs (the prior stored with the
fit). A prior the code cannot honour is refused with a message naming the culprit.
"""
import argparse
import json
import os

from minerva_nss.priors.read_prior_file import (MASS_GRID_STEP, RATIOS, SECTIONS, PriorFileError,
                                                prior_file_for_fit, fmt_value, load)
from minerva_nss.priors.apply_priors import AV_PER_DUST2
from minerva_nss.utils import DATA_DIR

#: log M histograms: narrow slices at z 0.5, 3, 8, 12 (where a top-hat must be flat) and wide ones
Z_SLICES = ((0.45, 0.55), (2.95, 3.05), (7.95, 8.05), (11.95, 12.05),
            (0.1, 0.5), (1.0, 2.0), (3.0, 4.0), (6.0, 8.0), (9.0, 11.0), (11.0, 15.0))
#: parameters histogrammed in log10
LOG_PANELS = ("fagn", "agn_tau", "duste_gamma")
NCOL = 6


def from_any(path):
    """A prior file, or a fit JSON whose stored prior is wanted."""
    if path.endswith(".json"):
        with open(path) as fh:
            s = json.load(fh)
        cfg = prior_file_for_fit(s, what=path)
        cfg.path = cfg.path or path
        return cfg
    return load(path)


# ------------------------------------------------------------------ show / diff
def show(cfg, out=print):
    out(f"prior file: {cfg.path or '(stored)'}")
    out(f"sha256:     {cfg.sha256}" + (f"   (file {cfg.file_sha256})" if cfg.source else ""))
    out(f"{len(cfg.free_names())} free parameters; code constants: mass grid step "
        f"{MASS_GRID_STEP} dex ({cfg.mass_grid_points} points on logmass's bounds), "
        f"A_V = {AV_PER_DUST2} dust2")
    aw = max([26] + [len(", ".join(f"{a}={fmt_value(v)}" for a, v in p.args))
                     for p in cfg.params.values()])          # the arguments column's width
    hdr = (f"  {'parameter':26s} {'status':7s} {'kind':20s} {'arguments':{aw}s} "
           f"{'science bounds':20s} {'final bounds':22s} note")
    for sec, names in SECTIONS.items():
        out(f"\n[{sec}]")
        out(hdr)
        for n in names:
            note = cfg.notes.get(n, "")
            if n == "av_cap":
                if cfg.av_cap == "none":
                    out(f"  {'av_cap':26s} {'off':7s} {'':20s} {'':{aw}s} {'':20s} {'':22s} {note}")
                    continue
                c, d = cfg.av_cap, cfg.dust_cap()
                out(f"  {'av_cap':26s} {'on':7s} {'A_V cap (mass)':20s} {'':{aw}s} {'':20s} {'':22s} {note}")
                out(f"      log M* nodes  {', '.join(fmt_value(v) for v in c['mass_nodes'])}  (flat outside, linear between)")
                out(f"      A_V max, mag  {', '.join(fmt_value(v) for v in c['av_max'])};  width {fmt_value(c['width'])} mag")
                out(f"      dust2 max     {', '.join(fmt_value(v) for v in d['dust2_max'])};  width {fmt_value(d['dust2_width'])} (= / {AV_PER_DUST2})")
                continue
            p = cfg.params.get(n)
            if p is None:
                continue
            nm = "logsfr_ratios (1-9)" if n == "logsfr_ratios" else n
            if p.status == "fixed":
                out(f"  {nm:26s} {'fixed':7s} {'= ' + fmt_value(p.value):20s} {'':{aw}s} {'':20s} {'':22s} {note}")
                continue
            if p.status == "catalog":
                out(f"  {nm:26s} {'fixed':7s} {'catalogue':20s} {'column=' + p.column:{aw}s} {'':20s} {'':22s} {note}")
                continue
            args = ", ".join(f"{a}={fmt_value(v)}" for a, v in p.args)
            sb = f"[{fmt_value(p.bounds[0])}, {fmt_value(p.bounds[1])}]"
            flo, fhi = cfg.final_bounds(n)
            fb = f"[{fmt_value(flo)}, {fmt_value(fhi)}]" + (" *" if (flo, fhi) != tuple(p.bounds) else "")
            out(f"  {nm:26s} {'free':7s} {p.prior:20s} {args:{aw}s} {sb:20s} {fb:22s} {note}")
    out("\n(* clipped to the emulator's trained range; the SFH ratios are clipped, other priors "
        "truncated and renormalised)")


def _js(d, k):
    return json.dumps(d[k]) if k in d else "(absent)"


def diff(a, b, out=print):
    """Print only what differs between two configs; returns the number of differences."""
    n = 0
    out(f"--- {a.path or '(stored)'}  sha256 {a.sha256[:16]}")
    out(f"+++ {b.path or '(stored)'}  sha256 {b.sha256[:16]}")
    for sec in SECTIONS:
        sa, sb = a.content.get(sec, {}), b.content.get(sec, {})
        for k in list(sa) + [k for k in sb if k not in sa]:
            if sa.get(k) != sb.get(k):
                n += 1
                out(f"  [{sec}] {k}:\n    - {_js(sa, k)}\n    + {_js(sb, k)}")
    out(f"{n} difference(s)" if n else "identical content (same hash)")
    return n


# ------------------------------------------------------------------ plot
def _draw(cfg, n, seed, catalog, gid):
    """n prior draws through the JAX transform. The prior does not depend on the photometry;
    a public UNCOVER galaxy stands in for it. Returns the model, the transform, the draws
    (n x n_dim), the random generator (drawn on again for the z slices) and the A_V cap's
    weight of each draw (1 without a cap)."""
    import jax.numpy as jnp
    import numpy as np
    from minerva_nss.fit.read_photometry import read_photometry
    from minerva_nss.fit.build_model import build
    from minerva_nss.priors.apply_priors import lnw_np
    from minerva_nss.priors.mass_and_redshift_priors import use_tabulated_mass_prior
    from minerva_nss.fit.jax_prior_transform import JaxPriorTransform

    cat = catalog or os.path.join(DATA_DIR, "uncover_test.csv")
    gid = gid or "58858"
    phot = read_photometry(cat, [gid])[0]
    pcfg = cfg.resolve_redshift(cat, gid) if cfg.z_kind == "catalog" else cfg
    model = use_tabulated_mass_prior(build(phot, priors=pcfg))
    pt = JaxPriorTransform(model)
    rng = np.random.default_rng(seed)
    u = rng.random((n, model.n_dim))
    th = np.asarray(pt.batch(jnp.asarray(u)))
    cap = cfg.dust_cap()
    w = np.ones(n)
    if cap is not None:
        w = np.exp(lnw_np(th[:, model.col["dust2"]], th[:, model.col["logmass"]], cap))
    return model, pt, th, rng, w


def _parameter_panel(ax, cfg, model, nm, x, w, capped):
    """One free parameter's draws (grey) and the same weighted by the A_V cap (red)."""
    import numpy as np
    logx = nm in LOG_PANELS
    xv = np.log10(x) if logx else x
    lo, hi = (np.log10(model.bounds[nm]) if logx else model.bounds[nm])
    bins = np.linspace(lo, hi, 61)
    ax.hist(xv, bins=bins, histtype="stepfilled", color="0.75", density=True)
    if capped:
        ax.hist(xv, bins=bins, weights=w, histtype="step", color="C3", density=True)
    p = cfg.params["logsfr_ratios" if nm in RATIOS else nm]
    ax.set_title(f"{nm}\n{p.prior}" + (f" {', '.join(f'{a}={fmt_value(v)}' for a, v in p.args)}" if p.args else ""),
                 fontsize=7)
    ax.set_xlabel(("log10 " if logx else "") + nm, fontsize=7)
    ax.tick_params(labelsize=6)
    ax.set_yticks([])


def _mass_in_z_slice_panels(axes, cfg, model, pt, rng, n, cap):
    """log M of n/4 fresh draws with z restricted to each of Z_SLICES (u_z mapped into the slice:
    exact for any monotonic z prior), one panel per slice (grey), and the same weighted by the
    A_V cap (red); a slice outside the z bounds is left empty."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from minerva_nss.priors.apply_priors import lnw_np
    cz, cm = model.col["zred"], model.col["logmass"]
    cd = model.col.get("dust2")
    mlo, mhi = model.bounds["logmass"]
    ug = np.linspace(0.0, 1.0, 200001)
    zg = np.asarray(jax.jit(jax.vmap(pt.z_ppf))(jnp.asarray(ug)))
    zlo_b, zhi_b = model.bounds["zred"]
    for ax, (z1, z2) in zip(axes, Z_SLICES):
        a1, a2 = max(z1, zlo_b), min(z2, zhi_b)
        if not a1 < a2:
            ax.axis("off")
            continue
        u1, u2 = np.interp([a1, a2], zg, ug)
        us = rng.random((n // 4, model.n_dim))
        us[:, cz] = u1 + us[:, cz] * (u2 - u1)
        ts = np.asarray(pt.batch(jnp.asarray(us)))
        bins = np.linspace(mlo, mhi, 66)
        ax.hist(ts[:, cm], bins=bins, histtype="stepfilled", color="0.75", density=True)
        if cap is not None and cd is not None:
            ax.hist(ts[:, cm], bins=bins, weights=np.exp(lnw_np(ts[:, cd], ts[:, cm], cap)),
                    histtype="step", color="C3", density=True)
        if cfg.mass_kind == "uniform":
            ax.axhline(1.0 / (mhi - mlo), color="k", lw=0.8, ls="--")
        ax.set_yscale("log")
        ax.set_title(f"log M at z in [{z1:g}, {z2:g}]", fontsize=8)
        ax.set_xlabel("logmass (formed)", fontsize=7)
        ax.tick_params(which="both", labelsize=6)


def _av_cap_panel(ax, model, th, w, cap):
    """The draws in (log M, dust2), weighted by the A_V cap, with the cap's dust2 ceiling; the
    panel is left blank when dust2 is fixed."""
    import matplotlib
    import numpy as np
    from minerva_nss.priors.apply_priors import ceiling_np
    cm, cd = model.col["logmass"], model.col.get("dust2")
    if cd is None:
        return
    mlo, mhi = model.bounds["logmass"]
    ax.hist2d(th[:, cm], th[:, cd], bins=[np.linspace(mlo, mhi, 66), np.linspace(*model.bounds["dust2"], 41)],
              weights=w, cmap="Blues", norm=matplotlib.colors.LogNorm(), cmin=1e-3)
    if cap is not None:
        mm = np.linspace(mlo, mhi, 500)
        ax.plot(mm, ceiling_np(mm, cap), "C3", lw=1.5, label="cap on dust2")
        ax.legend(fontsize=6)
        ax.set_title("A_V cap: the draws weighted by it (log colour)", fontsize=8)
    else:
        ax.set_title("dust2 vs log M (no A_V cap)", fontsize=8)
    ax.set_xlabel("logmass", fontsize=7)
    ax.set_ylabel("dust2", fontsize=7)
    ax.tick_params(labelsize=6)


def plot(cfg, png, n=100_000, seed=1, catalog=None, gid=None):
    """Histograms of n prior draws through the JAX transform (one panel per free parameter),
    log M in z slices (draws conditioned on z in the slice), and the A_V cap over the draws.
    Layout, NCOL panels a row: the parameter rows, the z-slice rows, then one row with the
    A_V cap panel; panels left over are switched off."""
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax
    jax.config.update("jax_enable_x64", True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model, pt, th, rng, w = _draw(cfg, n, seed, catalog, gid)
    cap = cfg.dust_cap()
    names = list(model.free)
    r_par, r_z = -(-len(names) // NCOL), -(-len(Z_SLICES) // NCOL)
    n_rows = r_par + r_z + 1
    fig, axes = plt.subplots(n_rows, NCOL, figsize=(3.0 * NCOL, 2.4 * n_rows))
    axes = axes.ravel()
    z0, cap_at = r_par * NCOL, (r_par + r_z) * NCOL         # first z-slice panel, the cap panel

    for i, nm in enumerate(names):
        _parameter_panel(axes[i], cfg, model, nm, th[:, i], w, cap is not None)
    z_used = 0
    if "zred" in model.col:
        _mass_in_z_slice_panels(axes[z0:z0 + len(Z_SLICES)], cfg, model, pt, rng, n, cap)
        z_used = len(Z_SLICES)
    _av_cap_panel(axes[cap_at], model, th, w, cap)
    for j in [*range(len(names), z0), *range(z0 + z_used, cap_at), *range(cap_at + 1, len(axes))]:
        axes[j].axis("off")

    fig.suptitle(f"{cfg.label()}  sha256 {cfg.sha256[:16]}: {n} prior draws\n"
                 "grey: the prior file's priors, before the A_V cap; red: the same draws weighted by "
                 "the A_V cap, the prior a fit uses (the cap ties dust2 to log M, so dust2, log M and "
                 "what depends on log M, metallicity and SFH, can differ)"
                 + ("; dashed: flat in log M" if cfg.mass_kind == "uniform" else ""),
                 fontsize=10)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    handles = [Patch(color="0.75", label="prior file, before the A_V cap")]
    if cap is not None:
        handles.append(Line2D([], [], color="C3", label="with the A_V cap (what a fit uses)"))
    fig.legend(handles=handles, loc="upper right", fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(png, dpi=110)
    plt.close(fig)
    return png


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("file", help="prior file (.toml) or a fit JSON (its stored prior)")
    p.add_argument("--diff", metavar="OTHER", help="print only what differs from OTHER")
    p.add_argument("--plot", metavar="PNG", help="also draw histograms of prior draws into PNG")
    p.add_argument("--n", type=int, default=100_000, help="draws for --plot")
    a = p.parse_args(argv)
    try:
        cfg = from_any(a.file)
        if a.diff:
            diff(cfg, from_any(a.diff))
        else:
            show(cfg)
    except PriorFileError as e:
        raise SystemExit(f"REFUSED: {e}")
    if a.plot:
        print(f"plot: {plot(cfg, a.plot, n=a.n)}")


if __name__ == "__main__":
    main()
