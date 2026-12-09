"""Give freed memory back to the system during an NSS fit (glibc only). These calls change
how memory is allocated, never what is computed: fit outputs are bitwise identical with or
without them (Blanca memprof jobs; STATUS.md §4, "Memory per fit").

Why (Blanca job 29475943): the data a fit holds is only 0.15-0.6 GB, but the XLA compiles
use ~0.85 GB for ~30 s, and glibc keeps that memory after it is freed (~0.8 GB held free
for the rest of the fit). At the end of the run, the large arrays (log_weights, mass draws,
theta) then grow the heap further, to a per-fit peak of ~1.85 GB.
- release_free_memory(): malloc_trim(0), which returns the free pages inside the heap.
- mmap_large_allocations(): from then on, allocations >= 1 MiB get their own mmap, which is
  returned when freed. Used only after the NSS loop: making it permanent (the env variable
  MALLOC_MMAP_THRESHOLD_) slowed fits by ~5%.
- default_allocations(): undoes it before the next fit of a process that fits many galaxies
  (nss_jax.py --worker): the threshold goes to glibc's dynamic maximum (32 MiB on 64-bit), the
  value glibc's own dynamic threshold grows towards once large blocks have been freed (glibc
  cannot be put back into its dynamic mode).

Off on non-glibc systems (e.g. macOS) and when the environment sets NSS_MALLOC_TUNING=0.
"""
import ctypes
import os
import sys

M_MMAP_THRESHOLD = -3          # glibc mallopt parameter number


def _load():
    if not sys.platform.startswith("linux") or os.environ.get("NSS_MALLOC_TUNING", "1") == "0":
        return None
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim, libc.mallopt          # noqa: B018 (both must exist)
    except (OSError, AttributeError):
        return None
    return libc


_libc = _load()
ENABLED = _libc is not None


def release_free_memory():
    """Return the heap's free pages to the system (malloc_trim(0)); no-op when disabled."""
    if _libc is not None:
        _libc.malloc_trim(0)


_mmap_rule_on = False


def mmap_large_allocations(threshold=1 << 20):
    """Serve allocations >= threshold bytes by mmap from now on; no-op when disabled."""
    global _mmap_rule_on
    if _libc is not None:
        _libc.mallopt(M_MMAP_THRESHOLD, int(threshold))
        _mmap_rule_on = True


#: glibc's DEFAULT_MMAP_THRESHOLD_MAX on 64-bit systems (4 * 1024 * 1024 * sizeof(long))
GLIBC_MMAP_THRESHOLD_MAX = 32 * 1024 * 1024


def default_allocations():
    """Before another fit in the same process: allocations below 32 MiB from the heap again
    (see the module doc); no-op when disabled or when mmap_large_allocations was not called."""
    global _mmap_rule_on
    if _libc is not None and _mmap_rule_on:
        _libc.mallopt(M_MMAP_THRESHOLD, GLIBC_MMAP_THRESHOLD_MAX)
        _mmap_rule_on = False
