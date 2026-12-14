"""Stands in for `python -u -m minerva_nss.products.generate_spectra ...` in the local rehearsal (rehearse.py): the real
generate_spectra.py (its queue/drain logic, slots, claim and progress files) with SpecModel and the
per-galaxy computation swapped for a stub that sleeps FAKE_SPEC_S (default 1.5 s) and adds
spectra-shaped datasets the way process() does (temporary copy, fsync, rename)."""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.getcwd())                     # the job runs it from nss_test/ (the code)
argv = sys.argv[1:]
sys.argv = ["generate_spectra.py"] + argv[argv.index("minerva_nss.products.generate_spectra") + 1:]

# FAKE_SPEC_CRASH_FIRST=<file>: the first drain to take that file dies at import, as a drain did
# on Blanca when arviz's stamp file in a shared ~/.cache raced (the job's .out must say so)
_crash = os.environ.get("FAKE_SPEC_CRASH_FIRST")
if _crash:
    try:
        os.rename(_crash, _crash + ".taken")
    except FileNotFoundError:
        pass
    else:
        raise FileNotFoundError(2, "No such file or directory (rehearsal: a crash at import)",
                                "~/.cache/arviz/daily_warning.tmp")

import fake_outputs as FO                            # noqa: E402
from minerva_nss.products import generate_spectra as S   # noqa: E402


class _Model:
    fixed = {}


def _process(sp, path, redo=False, priors=None):
    time.sleep(float(os.environ.get("FAKE_SPEC_S", "1.5")))
    return FO.add_spectra(path)


S.fit_fixed = lambda path, priors=None: {}
S.Spectra = lambda *a, **k: _Model()
S.process = _process
S.main()
