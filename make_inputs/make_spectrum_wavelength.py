"""Build spectrum_wavelength_obs_R<R>.npz: the observed-frame wavelength grid of every stored NSS
spectrum (generate_spectra.py): bins uniform in ln(lambda) at resolution R from --min to
--split, and at --R-far from --split to --max (beyond 30 um the stellar library itself has
R ~ 100 in the rest frame, so finer bins would hold nothing more).

A stored spectrum's value in a bin is the mean of f_nu over the bin, weighted by frequency, of
the model spectrum at its own redshift (so a bin times its width keeps the flux, and an emission
line keeps its flux, spread over its bin); a bin's wavelength is the geometric mean of its edges.

The per-galaxy files record only the grid's sha1 (attrs wavelength_sha1 of their spectra group);
the collected spectra files (make_catalog.py) and readers take the grid from here.

    python make_inputs/make_spectrum_wavelength.py --R 1000 \\
        --out minerva_nss/data/spectrum_wavelength_obs_R1000.npz
"""
import argparse

import numpy as np

from minerva_nss.utils import wavelength_sha1


def edges(lo, split, hi, R, R_far):
    """Bin edges (A): uniform in ln(lambda) at R from lo to split, at R_far from split to hi."""
    n1 = int(np.ceil(np.log(split / lo) * R))
    n2 = int(np.ceil(np.log(hi / split) * R_far))
    e1 = lo * np.exp(np.arange(n1 + 1) / R)
    e2 = e1[-1] * np.exp(np.arange(1, n2 + 1) / R_far)
    return np.concatenate([e1, e2])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--R", type=int, required=True, help="resolution lambda / delta lambda up to --split")
    ap.add_argument("--R-far", type=int, default=100, help="resolution beyond --split")
    ap.add_argument("--min", type=float, default=1e3, help="first edge, A (default 0.1 um)")
    ap.add_argument("--split", type=float, default=3e5, help="where --R-far starts, A (default 30 um)")
    ap.add_argument("--max", type=float, default=1e8, help="last edge at or beyond, A (default 1 cm)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    e = edges(a.min, a.split, a.max, a.R, a.R_far)
    centre = np.sqrt(e[1:] * e[:-1])
    np.savez(a.out, wavelength=centre, edges=e, wave_sha1=wavelength_sha1(centre), R=a.R, R_far=a.R_far,
             frame="observed", units="observed-frame Angstrom")
    print(f"{a.out}: {centre.size} bins, edges {e[0]:.0f}-{e[-1]:.3g} A (R {a.R} to {a.split:.3g} A, "
          f"then {a.R_far}), sha1 {wavelength_sha1(centre)}")


if __name__ == "__main__":
    main()
