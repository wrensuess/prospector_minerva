"""Check that this machine is set up to run the fits: Python and library versions against
blanca/requirements_nss.txt, efsps-photfit at the expected commit, the emulator file (by md5),
and, if all of those pass, that prior_files/priors_production.toml loads.

    python -m minerva_nss.production_run.check_setup

Prints one line per item and ends RESULT: PASS or RESULT: FAIL. Run it in every new
environment before the first fit; a fit made with other versions is not comparable.
"""
import hashlib
import importlib.metadata as md
import os
import subprocess
import sys

#: the folder holding the package (computed here, not taken from utils.py, which needs numpy)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PYTHON = (3, 11)
EFSPS_COMMIT = "6d5ab6d"
EMULATOR = "v4_n22000000_w256_d5_s0_parrot.npy"
EMULATOR_MD5 = "c9567f261f458badd6327ec21df29a81"
fails = []


def check(name, ok, detail):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        fails.append(name)


def main():
    check("python", sys.version_info[:2] == PYTHON,
          f"{sys.version.split()[0]} (need {PYTHON[0]}.{PYTHON[1]}); {sys.executable}")

    for line in open(os.path.join(ROOT, "blanca", "requirements_nss.txt")):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        pkg, want = line.split("==")
        try:
            got = md.version(pkg)
        except md.PackageNotFoundError:
            got = "not installed"
        check(pkg, got == want, f"{got} (need {want})")

    parent = os.environ.get("EFSPS_PARENT")
    if not parent:
        check("EFSPS_PARENT", False, "not set; export EFSPS_PARENT=/path/to/efsps-photfit")
    elif not os.path.isdir(os.path.join(parent, "efsps_photfit")):
        check("EFSPS_PARENT", False, f"{parent} has no efsps_photfit/ folder")
    else:
        check("EFSPS_PARENT", True, parent)
        try:
            commit = subprocess.run(["git", "-C", parent, "rev-parse", "--short=7", "HEAD"],
                                    capture_output=True, text=True, timeout=30).stdout.strip()
            dirty = subprocess.run(["git", "-C", parent, "status", "--porcelain", "--untracked-files=no"],
                                   capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception as e:                                   # no git, or not a clone
            commit, dirty = f"unknown ({e})", ""
        check("efsps-photfit commit", commit == EFSPS_COMMIT and not dirty,
              f"{commit}{' with local changes' if dirty else ''} (need {EFSPS_COMMIT}, unmodified)")
        found = [os.path.join(d, EMULATOR) for d, _, files in os.walk(parent) if EMULATOR in files]
        if not found:
            check("emulator file", False, f"{EMULATOR} not found under {parent}")
        else:
            h = hashlib.md5()
            with open(found[0], "rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    h.update(block)
            check("emulator file", h.hexdigest() == EMULATOR_MD5,
                  f"md5 {h.hexdigest()} (need {EMULATOR_MD5}); {found[0]}")

    if not fails:
        try:
            from minerva_nss.priors import read_prior_file
            cfg = read_prior_file.load(read_prior_file.DEFAULT_PRIORS)
            check("production prior loads", True, f"sha256 {cfg.sha256[:16]}")
        except Exception as e:
            check("production prior loads", False, repr(e)[:200])

    print("RESULT: PASS" if not fails else "RESULT: FAIL " + ", ".join(fails))
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
