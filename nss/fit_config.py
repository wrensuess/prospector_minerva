"""One prior file per run: read, check, hash and show it.

A prior file (priors/<name>.toml) is the COMPLETE prior of a fit, grouped by physics in five
sections, [redshift], [stars], [dust], [agn] and [nebular]. Every emulator input (the nine SFH
ratios as one entry, logsfr_ratios), logmass and the A_V cap (av_cap) appear exactly once.
Nothing is inherited from code defaults. build_model.build(phot, priors=...) turns the file into
a FitModel: the efsps-photfit table through efsps's own config.apply_overrides (efsps-photfit
stays unmodified), then the NSS-only kinds and the chained z / mass priors through
priors_nss.apply_nss_priors(model, cfg). run_fits.py --priors FILE (default
priors/production.toml) fits with it and stores the prior it used, and its hash, in the fit
JSON; postprocessing, spectra and analysis reruns rebuild the model from that stored copy
(config_for_fit), never from defaults.

Entries
-------
    name = { prior = KIND, bounds = [lo, hi], <named arguments> }     free
    name = { fixed = VALUE }                                          fixed
KIND and its named arguments, for any parameter outside the chained ones:
    uniform, log_uniform (bounds > 0), truncnormal (mu, sigma),
    log_truncnormal (mu, sigma, in log10 of the value; bounds > 0),
    log_flat_gauss_tail (x0, sigma, in log10: flat to x0, half-Gaussian above; bounds > 0)
The chained (Prospector-beta) parameters take only their own kinds:
    zred           uniform | number_density (efsps's n(z); needs logmass mass_function leja20
                   or leja20_tacchella18, whose choice selects its table) | galaxy_counts
                   (p(z) ∝ dV/dz x the number of galaxies per volume in the logmass bounds,
                   from the logmass prior's own mass function, flat_below included, at its own
                   amplitude; WMAP9; needs logmass mass_function) | fixed = VALUE |
                   fixed = "catalog", column = NAME (each galaxy at the value in that catalogue
                   column; a missing or invalid value makes the fit bad_input)
    logmass        mass_function (mass_function = "leja20" | "leja20_tacchella18" |
                   "cosmos2020"; optional flat_below = "knee" | "completeness" | log10 M) |
                   uniform (the top-hat, flat in log10 M at every z); never fixed.
                   leja20: Leja+20, held at z 0.2 / z 3 outside 0.2-3; leja20_tacchella18: on
                   to Tacchella+18 at z 4-12; cosmos2020: Weaver+23 Table C.1, linear in
                   log phi between its bin centres, held at z 0.35 / z 7 outside.
                   flat_below = B: phi(max(log M, B(z)), z), the mass function above B and flat
                   in log M below it; B a number inside the logmass bounds, "knee" (the
                   characteristic mass M*(z)) or "completeness" (the mass-completeness limit of
                   the data: Leja+20 Table 1; Weaver+23 eq. 3). leja20_tacchella18 takes none.
                   Absent: the mass function itself. priors_nss.py has the definitions.
                   p(log M | z) is normalised over the bounds at every z
    logzsol        mass_metallicity (Gallazzi+05); never fixed (MassMarginal, the mass
                   integral in mass_integrated_likelihood.py, needs it free)
    logsfr_ratios  sfh_continuity (t_scale), all nine ratios; bounds symmetric, [-h, h]: h is
                   also the Student-t offset's truncation; never fixed
    av_cap         { mass_nodes = [...], av_max = [...], width = W } (log10 M*, mag, mag; >= 2
                   strictly increasing nodes; flat outside the end nodes, linear between) or
                   "none". Needs a free dust2 and run_fits.py --mass-coord marginal.
Bounds are the SCIENCE bounds; a fit intersects them with the emulator's trained range (as
efsps's resolve does); `show` prints both. Code constants (not in the file, recorded with
every fit): the mass prior's grid step MASS_GRID_STEP = 0.01 dex, A_V = AV_PER_DUST2 x dust2.

Refused, with a message naming the culprit: unknown sections or parameters, a parameter in the
wrong section or twice, a missing one, unknown kinds or argument names, missing arguments,
empty bounds or bounds outside the emulator's range, fixed values outside the emulator's
range, a chained kind on another parameter or another kind on a chained one, a fixed logmass /
logzsol / SFH ratio, number_density without a Leja+20 mass function, galaxy_counts without the
mass function, a flat_below that is not "knee", "completeness" or a log10 M inside the logmass
bounds (or on leja20_tacchella18), asymmetric SFH bounds, a bad av_cap, the cap with a fixed
dust2. Any edit the code cannot honour is refused, never ignored.

Hash: sha256 of the canonical content (numbers as floats, keys sorted, compact JSON); comments,
whitespace, key order and 0 vs 0.0 do not change it, any number does.

    python fit_config.py show FILE [--diff OTHER] [--plot PNG]
FILE / OTHER may also be a fit JSON (the prior stored with the fit).
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
import warnings
from dataclasses import dataclass

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from utils import EFSPS_PARENT, add_efsps_to_path                           # noqa: E402
add_efsps_to_path()
from efsps_photfit import config as C                                       # noqa: E402
from priors_nss import AV_PER_DUST2, BREAKS, MASS_FUNCTIONS                  # noqa: E402

EMULATOR = os.path.join(EFSPS_PARENT, "efsps_photfit/data/v4_n22000000_w256_d5_s0_parrot.npy")
PRIORS_DIR = os.path.join(HERE, "priors")
DEFAULT_PRIORS = os.path.join(PRIORS_DIR, "production.toml")
#: the mass prior's CDF grid step, dex (a code constant, recorded with every fit)
MASS_GRID_STEP = 0.01

RATIOS = tuple(f"logsfr_ratios_{i}" for i in range(1, C.N_SFH_BINS))
#: section -> its entries, in display order (logsfr_ratios = all nine SFH ratios)
SECTIONS = {
    "redshift": ("zred",),
    "stars": ("logmass", "logzsol", "logsfr_ratios", "afe"),
    "dust": ("dust2", "dust_index", "dust1_fraction", "av_cap", "duste_umin", "duste_qpah",
             "duste_gamma"),
    "agn": ("fagn", "agn_tau"),
    "nebular": ("gas_logz", "gas_logu", "gas_logn", "delta_ionspec_logLratio2",
                "delta_ionspec_logLratio3", "delta_gas_logqion", "gas_logno", "gas_logco",
                "eline_sigma"),
}
SECTION_OF = {n: s for s, names in SECTIONS.items() for n in names}
#: kinds for the ordinary parameters -> their named arguments
KINDS = {"uniform": (), "log_uniform": (), "truncnormal": ("mu", "sigma"),
         "log_truncnormal": ("mu", "sigma"), "log_flat_gauss_tail": ("x0", "sigma")}
#: the chained parameters and their own kinds -> named arguments
CHAINED = {"zred": {"uniform": (), "number_density": (), "galaxy_counts": ()},
           "logmass": {"mass_function": ("mass_function",), "uniform": ()},
           "logzsol": {"mass_metallicity": ()},
           "logsfr_ratios": {"sfh_continuity": ("t_scale",)}}
#: optional named arguments of a kind (absent: not in the content, so not in the hash)
OPTIONAL_ARGS = {"mass_function": ("flat_below",)}
STRING_ARGS = {"mass_function": MASS_FUNCTIONS}
#: efsps NZSFH const_phi (efsps builds its MassPrior / n(z) with it; cosmos2020 and any
#: flat_below replace that MassPrior with priors_nss.ShapedMassPrior)
CONST_PHI = {"leja20": True, "leja20_tacchella18": False, "cosmos2020": True}
EFSPS_KINDS = {"uniform": "uniform", "log_uniform": "loguniform", "truncnormal": "truncnormal"}
NSS_KINDS = {"log_truncnormal": "logtruncnormal", "log_flat_gauss_tail": "logflat_gausstail"}
LOG_KINDS = ("log_uniform", "log_truncnormal", "log_flat_gauss_tail")
JOINT_EFSPS = {"zred": "nzsfh-zred", "logmass": "nzsfh-mass", "logzsol": "nzsfh-met"}
AV_CAP_KEYS = ("mass_nodes", "av_max", "width")


class PriorConfigError(ValueError):
    """A prior file (or stored prior) the code cannot honour; the message names the culprit."""


class BadRedshift(PriorConfigError):
    """This galaxy's catalogue redshift is missing or invalid (the fit is bad_input)."""


@dataclass(frozen=True)
class Param:
    name: str
    section: str
    status: str                       # "free", "fixed" or "catalog" (zred only)
    prior: str = None
    bounds: tuple = None              # science bounds (free)
    args: tuple = ()                  # ((arg name, value), ...) in the kind's order
    value: float = None               # fixed
    column: str = None                # catalog

    def arg_values(self):
        return tuple(v for _, v in self.args)

    def arg(self, name):
        return dict(self.args)[name]


# ------------------------------------------------------------------ emulator facts
_EMU_CACHE = {}
_EMU_MD5 = {}


def emulator_limits(path=EMULATOR):
    """{input name: (lo, hi)} of the emulator file, in its column order (read once)."""
    if path not in _EMU_CACHE:
        from efsps_photfit.emulator import PhotEmulator
        emu = PhotEmulator(path, expected_md5=list(C.KNOWN_EMULATOR_MD5))
        _EMU_CACHE[path] = {p: (float(lo), float(hi)) for p, (lo, hi)
                            in zip(emu.parameters, emu.limits)}
        _EMU_MD5[path] = emu.md5
    return _EMU_CACHE[path]


def emulator_md5(path=EMULATOR):
    """md5 of the emulator file this code loads (read once)."""
    emulator_limits(path)
    return _EMU_MD5[path]


def check_emulator(summary, what="this fit"):
    """Refuse to rebuild a fit made with another emulator file: the md5 its JSON records
    ("emulator") must be the md5 of the emulator this code loads."""
    md5 = ((summary or {}).get("emulator") or {}).get("md5")
    if md5 is None:
        warnings.warn(f"{what}: its JSON records no emulator md5; cannot confirm it was made "
                      "with this emulator")
    elif md5 != emulator_md5():
        raise PriorConfigError(f"{what}: made with emulator {md5}, this code loads "
                               f"{emulator_md5()}: refusing to rebuild it with another emulator")


def limits_of(emu):
    return {p: (float(lo), float(hi)) for p, (lo, hi) in zip(emu.parameters, emu.limits)}


def _limit(name, limits):
    """The emulator range of an entry (the nine ratios share one), or None (logmass)."""
    return limits.get(RATIOS[0] if name == "logsfr_ratios" else name)


# ------------------------------------------------------------------ validation
def _num(v, what):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise PriorConfigError(f"{what} must be a number, not {v!r}")
    v = float(v)
    if not math.isfinite(v):
        raise PriorConfigError(f"{what} must be finite, not {v!r}")
    return v


def _fixed(name, sec, e, limits):
    extra = sorted(set(e) - {"fixed", "column"})
    if extra:
        raise PriorConfigError(f"{name}: a fixed entry takes only `fixed` (and, for zred, "
                               f"`column`), not {extra}")
    if name == "logmass":
        raise PriorConfigError("logmass: must be free (it sets the flux normalisation)")
    if name in ("logzsol", "logsfr_ratios"):
        raise PriorConfigError(f"{name}: cannot be fixed; MassMarginal (the mass integral) needs "
                               "logzsol and every SFH ratio free")
    if name == "zred" and isinstance(e["fixed"], str):
        if e["fixed"] != "catalog":
            raise PriorConfigError(f"zred: fixed must be a number or \"catalog\", not {e['fixed']!r}")
        col = e.get("column")
        if not isinstance(col, str) or not col:
            raise PriorConfigError("zred: fixed = \"catalog\" needs column = \"<catalogue column>\"")
        return Param(name, sec, "catalog", column=col), {"fixed": "catalog", "column": col}
    if "column" in e:
        raise PriorConfigError(f"{name}: `column` goes only with zred = {{ fixed = \"catalog\" }}")
    v = _num(e["fixed"], f"{name}: fixed value")
    lim = _limit(name, limits)
    if lim is not None and not lim[0] <= v <= lim[1]:
        raise PriorConfigError(f"{name}: fixed at {v}, outside the emulator's trained range "
                               f"[{lim[0]}, {lim[1]}]")
    return Param(name, sec, "fixed", value=v), {"fixed": v}


def _free(name, sec, e, limits):
    kind = e["prior"]
    kinds = CHAINED.get(name, KINDS)
    if kind not in kinds:
        if name in CHAINED:
            raise PriorConfigError(f"{name}: prior {kind!r} is not allowed; {name} is chained "
                                   f"(Prospector-beta) and takes {sorted(kinds)}")
        own = [p for p, ks in CHAINED.items() if kind in ks and kind != "uniform"]
        if own:
            raise PriorConfigError(f"{name}: prior {kind!r} is only for {own}; known kinds: "
                                   f"{sorted(KINDS)}")
        raise PriorConfigError(f"{name}: unknown prior kind {kind!r}; known: {sorted(kinds)}")
    want = kinds[kind]
    opt = OPTIONAL_ARGS.get(kind, ())
    extra = sorted(set(e) - {"prior", "bounds"} - set(want) - set(opt))
    if extra:
        raise PriorConfigError(f"{name}: unknown argument(s) {extra} for prior {kind!r} "
                               f"(it takes {list(want) + [f'{a} (optional)' for a in opt] or 'none'})")
    missing = [a for a in want if a not in e]
    if missing:
        raise PriorConfigError(f"{name}: prior {kind!r} needs argument(s) {missing}")
    if "bounds" not in e:
        raise PriorConfigError(f"{name}: a free parameter needs bounds = [lo, hi]")
    b = e["bounds"]
    if not isinstance(b, list) or len(b) != 2:
        raise PriorConfigError(f"{name}: bounds must be [lo, hi], not {b!r}")
    lo, hi = _num(b[0], f"{name}: lower bound"), _num(b[1], f"{name}: upper bound")
    if not lo < hi:
        raise PriorConfigError(f"{name}: empty bounds [{lo}, {hi}]")
    args = []
    for a in want:
        if a in STRING_ARGS:
            if e[a] not in STRING_ARGS[a]:
                raise PriorConfigError(f"{name}: {a} = {e[a]!r} is not one of {list(STRING_ARGS[a])}")
            args.append((a, e[a]))
        else:
            args.append((a, _num(e[a], f"{name}: {a}")))
    if "flat_below" in opt and "flat_below" in e:
        args.append(("flat_below", _flat_below(name, e["flat_below"], e["mass_function"], lo, hi)))
    ad = dict(args)
    for a in ("sigma", "t_scale"):
        if a in ad and not ad[a] > 0:
            raise PriorConfigError(f"{name}: {a} must be > 0, not {ad[a]}")
    if kind in LOG_KINDS and not lo > 0:
        raise PriorConfigError(f"{name}: prior {kind!r} needs positive bounds, not [{lo}, {hi}]")
    if name == "logsfr_ratios" and lo != -hi:
        raise PriorConfigError(f"logsfr_ratios: bounds must be symmetric, [-h, h] (h is also the "
                               f"Student-t offset's truncation), not [{lo}, {hi}]")
    flo, fhi = lo, hi
    lim = _limit(name, limits)
    if lim is not None:
        flo, fhi = max(lo, lim[0]), min(hi, lim[1])
        if not flo < fhi:
            raise PriorConfigError(f"{name}: science bounds [{lo}, {hi}] and the emulator's "
                                   f"trained range [{lim[0]}, {lim[1]}] do not overlap")
        if kind in LOG_KINDS and not flo > 0:
            raise PriorConfigError(f"{name}: prior {kind!r} needs a positive lower bound after "
                                   f"clipping to the emulator's range, not {flo}")
    if kind == "log_flat_gauss_tail":
        a_, b_ = math.log10(flo), math.log10(fhi)
        if not a_ <= ad["x0"] <= b_:
            raise PriorConfigError(f"{name}: x0 = {ad['x0']} must lie inside log10 of the final "
                                   f"bounds, [{a_:.6g}, {b_:.6g}]")
    return Param(name, sec, "free", kind, (lo, hi), tuple(args)), \
        {"prior": kind, "bounds": [lo, hi], **dict(args)}


def _flat_below(name, v, mass_function, lo, hi):
    """flat_below of a mass_function prior: "knee", "completeness" or a log10 M in [lo, hi]."""
    if not BREAKS[mass_function]:
        raise PriorConfigError(f"{name}: mass_function = {mass_function!r} takes no flat_below "
                               "(it has no knee or completeness limit here)")
    if isinstance(v, str):
        if v not in BREAKS[mass_function]:
            raise PriorConfigError(f"{name}: flat_below = {v!r} is not one of "
                                   f"{list(BREAKS[mass_function])} or a number (log10 M)")
        return v
    v = _num(v, f"{name}: flat_below")
    if not lo <= v <= hi:
        raise PriorConfigError(f"{name}: flat_below = {v} (log10 M) lies outside the logmass "
                               f"bounds [{lo}, {hi}]")
    return v


def _entry(name, sec, e, limits):
    if not isinstance(e, dict):
        raise PriorConfigError(f"{name}: expected an inline table like {{ prior = \"uniform\", "
                               f"bounds = [lo, hi] }} or {{ fixed = value }}, not {e!r}")
    if "fixed" in e:
        return _fixed(name, sec, e, limits)
    if "prior" not in e:
        raise PriorConfigError(f"{name}: give `prior = KIND` (free) or `fixed = VALUE`; got "
                               f"keys {sorted(e)}")
    return _free(name, sec, e, limits)


def _av_cap(e):
    if e == "none":
        return "none"
    if not isinstance(e, dict):
        raise PriorConfigError(f"av_cap: give {{ mass_nodes = [...], av_max = [...], width = W }} "
                               f"or \"none\", not {e!r}")
    extra = sorted(set(e) - set(AV_CAP_KEYS))
    if extra:
        raise PriorConfigError(f"av_cap: unknown key(s) {extra}; it takes {list(AV_CAP_KEYS)}")
    missing = [k for k in AV_CAP_KEYS if k not in e]
    if missing:
        raise PriorConfigError(f"av_cap: {missing} missing")
    nodes, avm = e["mass_nodes"], e["av_max"]
    if not isinstance(nodes, list) or not isinstance(avm, list):
        raise PriorConfigError("av_cap: mass_nodes and av_max must be lists")
    nodes = [_num(v, "av_cap: mass_nodes") for v in nodes]
    avm = [_num(v, "av_cap: av_max") for v in avm]
    if len(nodes) < 2:
        raise PriorConfigError(f"av_cap: needs at least 2 mass_nodes, got {len(nodes)}")
    if len(nodes) != len(avm):
        raise PriorConfigError(f"av_cap: {len(nodes)} mass_nodes but {len(avm)} av_max values")
    if any(b <= a for a, b in zip(nodes[:-1], nodes[1:])):
        raise PriorConfigError(f"av_cap: mass_nodes must increase strictly, got {nodes}")
    if any(v < 0 for v in avm):
        raise PriorConfigError(f"av_cap: av_max must be >= 0, got {avm}")
    w = _num(e["width"], "av_cap: width")
    if not w > 0:
        raise PriorConfigError(f"av_cap: width must be > 0, not {w}")
    return {"mass_nodes": nodes, "av_max": avm, "width": w}


def _validate(raw, limits):
    """raw (parsed TOML or stored content) -> (params, av_cap, canonical content)."""
    if not isinstance(raw, dict):
        raise PriorConfigError("a prior file is a TOML document of sections")
    unknown = [s for s in raw if s not in SECTIONS]
    if unknown:
        raise PriorConfigError(f"unknown section(s) or top-level key(s) {unknown}; the sections "
                               f"are {list(SECTIONS)}")
    emu_names = [n for n in limits if n not in RATIOS]
    no_section = [n for n in emu_names if n not in SECTION_OF]
    if no_section or not set(RATIOS) <= set(limits):
        raise PriorConfigError(f"the emulator's input(s) {no_section} have no section in this "
                               "code (fit_config.SECTIONS); refusing")
    seen, params, canon, cap = {}, {}, {s: {} for s in SECTIONS}, None
    for sec in SECTIONS:
        block = raw.get(sec, {})
        if not isinstance(block, dict):
            raise PriorConfigError(f"[{sec}] must be a section of inline tables")
        for name, e in block.items():
            if name not in SECTION_OF:
                raise PriorConfigError(f"[{sec}] {name}: unknown parameter (not an emulator input, "
                                       "logmass, logsfr_ratios or av_cap)")
            if name in seen:
                raise PriorConfigError(f"{name}: appears in [{seen[name]}] and [{sec}]; each "
                                       "parameter appears once")
            if SECTION_OF[name] != sec:
                raise PriorConfigError(f"{name}: belongs in [{SECTION_OF[name]}], not [{sec}]")
            if name != "av_cap" and name not in ("logmass", "logsfr_ratios") and name not in limits:
                raise PriorConfigError(f"{name}: not an input of this emulator")
            seen[name] = sec
            if name == "av_cap":
                cap = canon[sec][name] = _av_cap(e)
                continue
            params[name], canon[sec][name] = _entry(name, sec, e, limits)
    missing = [n for n in SECTION_OF if n not in seen
               and (n in ("logmass", "logsfr_ratios", "av_cap") or n in limits)]
    if missing:
        raise PriorConfigError(f"missing: {', '.join(f'{m} (in [{SECTION_OF[m]}])' for m in missing)}; "
                               "every emulator input, logmass and av_cap must be given")
    # combinations
    z, m = params["zred"], params["logmass"]
    n = (m.bounds[1] - m.bounds[0]) / MASS_GRID_STEP
    if abs(n - round(n)) > 1e-6:
        raise PriorConfigError(f"logmass: bounds {list(m.bounds)} are not a whole number of the "
                               f"mass grid's {MASS_GRID_STEP}-dex steps")
    if z.status == "free" and z.prior == "number_density" and m.prior != "mass_function":
        raise PriorConfigError("zred: prior \"number_density\" is derived from the mass function; "
                               f"it needs logmass prior \"mass_function\", not {m.prior!r} (use "
                               "zred prior \"uniform\" with a top-hat mass prior)")
    if z.status == "free" and z.prior == "number_density" and \
            m.arg("mass_function") not in ("leja20", "leja20_tacchella18"):
        raise PriorConfigError("zred: prior \"number_density\" is efsps's n(z) table, made from a "
                               "Leja+20 mass function; there is none for logmass mass_function = "
                               f"{m.arg('mass_function')!r} (use zred prior \"galaxy_counts\")")
    if z.status == "free" and z.prior == "galaxy_counts" and m.prior != "mass_function":
        raise PriorConfigError("zred: prior \"galaxy_counts\" counts galaxies with the logmass "
                               f"prior's mass function; it needs logmass prior \"mass_function\", "
                               f"not {m.prior!r} (use zred prior \"uniform\" with a top-hat mass "
                               "prior)")
    if cap != "none" and params["dust2"].status != "free":
        raise PriorConfigError("dust2: fixed, but av_cap is set; the cap acts on a free dust2 "
                               "(av_cap = \"none\", or free dust2)")
    canon = {s: v for s, v in canon.items() if v}
    return params, cap, canon


def content_hash(content):
    s = json.dumps(content, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(s.encode()).hexdigest()


# ------------------------------------------------------------------ the config
class PriorConfig:
    """A checked prior. path: the file; content: the canonical dict (hashed, stored with fits);
    sha256; params: {name: Param} in section order; av_cap: "none" or its table (mag);
    notes: {name: the comment on / under its line} (show only). source: the file's config when
    this one was derived from it (per-galaxy catalogue redshift, a programmatic z override)."""

    def __init__(self, raw, path=None, limits=None, notes=None):
        self.limits = dict(limits if limits is not None else emulator_limits())
        self.params, self.av_cap, self.content = _validate(raw, self.limits)
        self.sha256 = content_hash(self.content)
        self.path = os.path.abspath(path) if path else None
        self.notes = notes or {}
        self.source = None                      # the file's PriorConfig, if derived
        self.zred_from = None                   # {"column", "value"} for a catalogue redshift

    # -- views ------------------------------------------------------------------------
    @property
    def file_sha256(self):
        return self.source.sha256 if self.source is not None else self.sha256

    @property
    def z_kind(self):
        z = self.params["zred"]
        # uniform / number_density / galaxy_counts / fixed / catalog
        return z.prior if z.status == "free" else z.status

    @property
    def mass_kind(self):
        return self.params["logmass"].prior                       # mass_function / uniform

    @property
    def mass_function(self):
        """The logmass prior's mass function (leja20 / leja20_tacchella18 / cosmos2020), or
        None for the top-hat."""
        m = self.params["logmass"]
        return m.arg("mass_function") if m.prior == "mass_function" else None

    @property
    def flat_below(self):
        """The mass function's flat_below ("knee", "completeness" or log10 M), or None."""
        m = self.params["logmass"]
        return dict(m.args).get("flat_below") if m.prior == "mass_function" else None

    @property
    def const_phi(self):
        m = self.params["logmass"]
        return CONST_PHI[m.arg("mass_function")] if m.prior == "mass_function" else False

    @property
    def mass_grid_points(self):
        lo, hi = self.params["logmass"].bounds
        n = (hi - lo) / MASS_GRID_STEP
        if abs(n - round(n)) > 1e-6:
            raise PriorConfigError(f"logmass: bounds [{lo}, {hi}] are not a whole number of "
                                   f"{MASS_GRID_STEP}-dex mass-grid steps")
        return int(round(n)) + 1

    @property
    def fixed(self):
        return {n: p.value for n, p in self.params.items() if p.status == "fixed"}

    def fixed_emulator_values(self):
        """Fixed emulator inputs other than zred (SpecModel's fixed parameters)."""
        return {n: v for n, v in self.fixed.items() if n in self.limits and n != "zred"}

    def free_names(self):
        out = []
        for n, p in self.params.items():
            if p.status == "free":
                out += list(RATIOS) if n == "logsfr_ratios" else [n]
        return out

    def final_bounds(self, name):
        """Science bounds intersected with the emulator's trained range."""
        lo, hi = self.params[name].bounds
        lim = _limit(name, self.limits)
        return (max(lo, lim[0]), min(hi, lim[1])) if lim is not None else (lo, hi)

    def nzsfh(self):
        """efsps FitModel's nzsfh dict, every key from the file (or the code's grid step)."""
        r = self.params["logsfr_ratios"]
        out = dict(const_phi=self.const_phi, logsfr_ratio_tscale=r.arg("t_scale"),
                   logsfr_ratio_halfwidth=r.bounds[1], mass_grid_points=self.mass_grid_points)
        if set(out) != set(C.NZSFH):
            raise PriorConfigError(f"efsps-photfit's NZSFH has keys {sorted(C.NZSFH)}; this code "
                                   f"sets {sorted(out)}")
        return out

    def efsps_overrides(self):
        """{row name: fields} for config.apply_overrides, one per row of efsps's table:
        efsps kinds as themselves, the chained rows as efsps's nzsfh kinds, the NSS-only kinds
        as a placeholder log-uniform row with the science bounds (priors_nss.apply_nss_priors
        replaces its transform)."""
        if self.z_kind == "catalog":
            raise PriorConfigError("zred comes from the catalogue: resolve it for the galaxy "
                                   "first (resolve_redshift / run_fits.py)")
        ov = {}
        for n, p in self.params.items():
            rows = RATIOS if n == "logsfr_ratios" else (n,)
            if p.status == "fixed":
                row = dict(status="fixed", kind="fixed", value=p.value, bounds=None, args=())
            elif n in JOINT_EFSPS or n == "logsfr_ratios":
                row = dict(status="free", kind=JOINT_EFSPS.get(n, "nzsfh-sfh"),
                           bounds=list(p.bounds), args=(), value=None)
            elif p.prior in EFSPS_KINDS:
                row = dict(status="free", kind=EFSPS_KINDS[p.prior], bounds=list(p.bounds),
                           args=p.arg_values(), value=None)
            else:
                row = dict(status="free", kind="loguniform", bounds=list(p.bounds), args=(),
                           value=None,
                           source=(f"NSS prior {p.prior}({', '.join(f'{a}={v:g}' for a, v in p.args)}) "
                                   "from the prior file, applied by priors_nss.apply_nss_priors; "
                                   "this row's kind is a placeholder"))
            for r in rows:
                ov[r] = row
        table_names = {r.name for r in C.PARAMETER_TABLE}
        if set(ov) != table_names:
            raise PriorConfigError(f"rows {sorted(set(ov) ^ table_names)} differ from efsps-photfit's "
                                   "config table; refusing")
        return ov

    def efsps_table(self):
        return C.apply_overrides(C.PARAMETER_TABLE, self.efsps_overrides())

    def nss_kinds(self):
        """{name: (nss kind, args)} for the free parameters with an NSS-only prior."""
        return {n: (NSS_KINDS[p.prior], p.arg_values()) for n, p in self.params.items()
                if p.status == "free" and p.prior in NSS_KINDS}

    def dust_cap(self):
        """The A_V cap in dust2 units for MassMarginal(dust_cap=...), or None:
        {"mass_nodes", "dust2_max" (= av_max / AV_PER_DUST2), "dust2_width"}."""
        if self.av_cap == "none":
            return None
        return {"mass_nodes": tuple(self.av_cap["mass_nodes"]),
                "dust2_max": tuple(v / AV_PER_DUST2 for v in self.av_cap["av_max"]),
                "dust2_width": self.av_cap["width"] / AV_PER_DUST2}

    # -- derived configs ----------------------------------------------------------------
    def _derived(self, zentry):
        raw = json.loads(json.dumps(self.content))
        raw["redshift"]["zred"] = zentry
        new = PriorConfig(raw, path=self.path, limits=self.limits, notes=self.notes)
        new.source = self.source or self
        return new

    def with_redshift(self, fixed=None, window=None):
        """The same prior with zred fixed at `fixed`, or its bounds narrowed to `window`
        (as efsps's table_for_run does); the stored prior then shows what was used."""
        if fixed is not None and window is not None:
            raise PriorConfigError("give either a fixed redshift or a window, not both")
        if fixed is not None:
            return self._derived({"fixed": float(fixed)})
        if window is not None:
            z = self.params["zred"]
            if z.status != "free":
                raise PriorConfigError("a redshift window needs a free zred")
            lo, hi = float(window[0]), float(window[1])
            if not lo < hi:
                raise PriorConfigError(f"empty redshift window {window}")
            return self._derived({"prior": z.prior,
                                  "bounds": [max(lo, z.bounds[0]), min(hi, z.bounds[1])]})
        return self

    def resolve_redshift(self, catalog, gid):
        """zred = { fixed = "catalog" }: the config with this galaxy's catalogue value fixed
        (BadRedshift if it is missing or invalid); any other zred: self."""
        if self.z_kind != "catalog":
            return self
        col = self.params["zred"].column
        v = catalog_value(catalog, gid, col)
        lo, hi = self.limits["zred"]
        if not (math.isfinite(v) and v > 0):
            raise BadRedshift(f"{catalog}: object {gid}: {col} = {v!r} is missing or invalid "
                              "(prior file: zred = { fixed = \"catalog\" })")
        if not lo <= v <= hi:
            raise BadRedshift(f"{catalog}: object {gid}: {col} = {v} is outside the emulator's "
                              f"trained range [{lo}, {hi}]")
        new = self._derived({"fixed": v})
        new.zred_from = {"column": col, "value": v}
        return new

    # -- text ---------------------------------------------------------------------------
    def label(self):
        return os.path.relpath(self.path, HERE) if self.path and self.path.startswith(HERE) \
            else (self.path or "(stored prior)")

    def summary_line(self):
        z = self.params["zred"]
        zt = {"uniform": lambda: f"uniform on [{z.bounds[0]:g}, {z.bounds[1]:g}]",
              "number_density": lambda: f"number_density on [{z.bounds[0]:g}, {z.bounds[1]:g}]",
              "galaxy_counts": lambda: f"galaxy_counts on [{z.bounds[0]:g}, {z.bounds[1]:g}]",
              "fixed": lambda: f"fixed at {z.value:g}",
              "catalog": lambda: f"from catalogue column {z.column}"}[self.z_kind]()
        m = self.params["logmass"]
        mt = m.prior + (f" {m.arg('mass_function')}" if m.prior == "mass_function" else "")
        if self.flat_below is not None:
            mt += f" flat below {_fmt(self.flat_below)}"
        cap = "none" if self.av_cap == "none" else \
            "nodes " + ", ".join(f"{a:g}:{v:g}" for a, v in zip(self.av_cap["mass_nodes"], self.av_cap["av_max"]))
        n_free = len(self.free_names())
        return (f"prior {self.label()} sha256 {self.sha256[:16]}"
                + (f" (file {self.file_sha256[:16]})" if self.source is not None else "")
                + f": {n_free} free; z {zt}; logmass {mt} on [{m.bounds[0]:g}, {m.bounds[1]:g}]; "
                f"A_V cap {cap}")

    def record(self, model=None):
        """What a fit JSON stores ("prior"): the prior used (content, sha256), the file it came
        from, the code constants, and, given the model, the final bounds after clipping."""
        rec = {"file": self.path, "sha256": self.sha256, "file_sha256": self.file_sha256,
               "content": self.content,
               "code_constants": {"mass_grid_step": MASS_GRID_STEP, "av_per_dust2": AV_PER_DUST2}}
        if self.source is not None:
            rec["file_content"] = self.source.content
        if self.zred_from is not None:
            rec["zred_from_catalog"] = self.zred_from
        if model is not None:
            rec["final_bounds"] = {n: [float(v) for v in model.bounds[n]] for n in model.free}
            rec["fixed"] = {k: float(v) for k, v in model.fixed.items()}
            rec["clipped_to_emulator"] = list(model.resolved.clipped)
        return rec


# ------------------------------------------------------------------ catalogue values
def _refuse_repeated(path, gid, rows):
    if len(rows) > 1:
        raise BadRedshift(f"{path}: object {gid} is on rows {list(map(int, rows))[:5]} (from 0); a "
                          "catalogue must list each object once.")


def catalog_value(path, gid, column):
    """One galaxy's value of a catalogue column (FITS or CSV, rows found by id). A column the
    catalogue lacks is a PriorConfigError (the whole run is misconfigured); an id it lacks or
    a non-numeric value is BadRedshift, and so is an id on several rows (the photometry reader
    refuses it too, read_photometry.refuse_repeated)."""
    from efsps_photfit.catalog import _norm_id
    import numpy as np
    want = _norm_id(gid)
    if path.lower().endswith((".fits", ".fit", ".fits.gz")):
        from astropy.io import fits
        with fits.open(path, memmap=True) as hd:
            d = hd[1].data
            if column not in d.names:
                raise PriorConfigError(f"{path} has no column {column!r} (prior file: zred = "
                                       "{ fixed = \"catalog\" })")
            ids, vals = d["id"], d[column]
            if ids.dtype.kind not in "iu":
                rows = np.flatnonzero(np.asarray([_norm_id(v) for v in ids]) == want)
            elif want.lstrip("-").isdigit():
                rows = np.flatnonzero(ids == int(want))
            else:                                       # a non-numeric id in an integer column
                rows = np.array([], int)
            _refuse_repeated(path, gid, rows)
            v = float(vals[rows[0]]) if rows.size else None
    else:
        from astropy.table import Table
        t = Table.read(path, format="ascii.csv")
        if column not in t.colnames:
            raise PriorConfigError(f"{path} has no column {column!r} (prior file: zred = "
                                   "{ fixed = \"catalog\" })")
        rows = [i for i, v in enumerate(t["id"]) if _norm_id(v) == want]
        _refuse_repeated(path, gid, rows)
        v = None
        if rows:
            x = t[column][rows[0]]
            v = float("nan") if np.ma.is_masked(x) else float(x)
    if v is None:
        raise BadRedshift(f"{path}: object {gid} not found.")
    return v


# ------------------------------------------------------------------ loading
_SECTION = re.compile(r"^\s*\[([^\]]+)\]\s*(#.*)?$")
_KEY_LINE = re.compile(r"^\s*([A-Za-z_][\w]*)\s*=")
_CONT = re.compile(r"^\s*#   ")                 # "#   ..." (three or more spaces): continuation note


def _comment(line):
    """The text after the first '#' outside double quotes, or ''."""
    q = False
    for i, ch in enumerate(line):
        if ch == '"':
            q = not q
        elif ch == "#" and not q:
            return line[i + 1:].strip()
    return ""


def _notes(text):
    """{entry name: its same-line comment, plus the "#  ..." lines right under it}."""
    notes, last = {}, None
    for line in text.splitlines():
        if _SECTION.match(line):
            last = None
            continue
        m = _KEY_LINE.match(line)
        if m:
            last = m.group(1)
            c = _comment(line)
            if c:
                notes[last] = c
            continue
        if last and _CONT.match(line):
            notes[last] = (notes.get(last, "") + " " + line.strip()[1:].strip()).strip()
            continue
        last = None
    return notes


def load(path, limits=None):
    """Read and check a prior file -> PriorConfig (PriorConfigError if it cannot be honoured).
    limits: the emulator's {input: (lo, hi)}; default the production emulator file's."""
    import tomllib                     # Python >= 3.11; stored priors (from_record) need none
    with open(path, "rb") as fh:
        data = fh.read()
    try:
        raw = tomllib.loads(data.decode())
    except tomllib.TOMLDecodeError as e:
        raise PriorConfigError(f"{path}: not valid TOML: {e}") from None
    try:
        return PriorConfig(raw, path=path, limits=limits, notes=_notes(data.decode()))
    except PriorConfigError as e:
        raise type(e)(f"{path}: {e}") from None


def from_content(content, path=None, limits=None):
    """A stored canonical content (fit JSON "prior.content") -> PriorConfig."""
    return PriorConfig(json.loads(json.dumps(content)), path=path, limits=limits)


def from_record(rec, limits=None):
    """A fit JSON's "prior" record -> the PriorConfig the fit used; refuses a record whose
    content does not hash to its sha256, or made with other code constants."""
    if not isinstance(rec, dict) or "content" not in rec or "sha256" not in rec:
        raise PriorConfigError("the fit's stored prior is incomplete (needs content and sha256)")
    cc = rec.get("code_constants", {})
    now = {"mass_grid_step": MASS_GRID_STEP, "av_per_dust2": AV_PER_DUST2}
    if cc != now:
        raise PriorConfigError(f"the fit was made with code constants {cc}, this code has {now}")
    cfg = from_content(rec["content"], limits=limits)
    if cfg.sha256 != rec["sha256"]:
        raise PriorConfigError(f"the fit's stored prior hashes to {cfg.sha256}, not its recorded "
                               f"{rec['sha256']}: refusing to rebuild from it")
    cfg.path = rec.get("file")
    if rec.get("file_content") is not None:
        src = from_content(rec["file_content"], path=rec.get("file"), limits=limits)
        if src.sha256 != rec.get("file_sha256"):
            raise PriorConfigError("the fit's stored prior file content does not match its hash")
        cfg.source = src
    cfg.zred_from = rec.get("zred_from_catalog")
    return cfg


def as_config(priors=None, limits=None):
    """None -> priors/production.toml; a path -> load it; a PriorConfig -> itself."""
    if isinstance(priors, PriorConfig):
        return priors
    return load(DEFAULT_PRIORS if priors is None else priors, limits=limits)


def config_for_fit(summary, priors=None, what="this fit", catalog=None, gid=None):
    """The prior to rebuild an existing fit's model with: the one stored in its JSON summary.
    A fit without one (made before prior files existed) is refused unless `priors` (a path
    or PriorConfig, e.g. from --priors) is given; then the fit's own settings.fix_z /
    settings.z_window are applied, what the fit's JSON recorded about its prior is checked
    against the file (check_old_fit: a contradiction is refused, what cannot be checked is a
    warning), and a catalogue redshift is resolved with catalog / gid. Given both, they must
    agree (the stored prior's or its file's hash). A fit made with another emulator file
    (the md5 in its JSON) is refused first (check_emulator)."""
    check_emulator(summary, what)
    rec = (summary or {}).get("prior")
    if rec is None:
        if priors is None:
            raise PriorConfigError(
                f"{what}: the fit's JSON stores no prior (it predates prior files, 2026-11-23); "
                "give --priors FILE explicitly with the prior it was fitted with (e.g. "
                "priors/prod_20261113.toml for fits of 2026-11-13 to 2026-11-16, "
                "priors/production.toml after)")
        cfg = as_config(priors)
        st = (summary or {}).get("settings") or {}
        cfg = cfg.with_redshift(fixed=st.get("fix_z"), window=st.get("z_window"))
        check_old_fit(summary, cfg, what)
        if cfg.z_kind == "catalog":
            if catalog is None:
                raise PriorConfigError(f"{what}: the prior takes zred from the catalogue; "
                                       "give the catalogue and id")
            cfg = cfg.resolve_redshift(catalog, gid)
        return cfg
    cfg = from_record(rec)
    if priors is not None:
        other = as_config(priors)
        if other.sha256 not in (cfg.sha256, cfg.file_sha256):
            raise PriorConfigError(f"{what}: --priors {other.label()} (sha256 {other.sha256[:16]}) "
                                   f"differs from the prior stored with the fit (sha256 "
                                   f"{cfg.sha256[:16]}); drop --priors to use the stored one")
    return cfg


def _close(a, b):
    a, b = list(a), list(b)
    return len(a) == len(b) and all(math.isclose(float(x), float(y), rel_tol=1e-9, abs_tol=1e-12)
                                    for x, y in zip(a, b))


#: the kinds a fit JSON's nss_prior_overrides recorded (fits before prior files) -> file kinds
OLD_KINDS = {"logflat_gausstail": "log_flat_gauss_tail", "logtruncnormal": "log_truncnormal",
             "truncnormal": "truncnormal"}


def check_old_fit(summary, cfg, what="this fit"):
    """A fit made before prior files, rebuilt with the prior file cfg (its fix_z / z_window
    applied): compare what its JSON recorded about its prior (fagn_prior, dust_prior,
    dust_prior_cfg, nss_prior_overrides; at the top level, or in settings) with cfg. A
    contradiction is refused, naming the field; what the JSON lacks is a warning. Returns the
    list of warnings."""
    import warnings
    s = summary or {}
    st = s.get("settings") or {}

    def get(k):
        return s.get(k, st.get(k))
    bad, unchecked = [], []
    # the A_V cap
    cap, dp, dc = cfg.dust_cap(), get("dust_prior"), get("dust_prior_cfg")
    if dp is None:
        unchecked.append("the A_V cap (no dust_prior)")
    elif dp == "none":
        if cap is not None:
            bad.append("dust_prior = \"none\": the fit had no A_V cap, but the prior file's av_cap "
                       "is on")
    elif dp != "mass":
        bad.append(f"dust_prior = {dp!r}: an SFR-based A_V cap, which no prior file can express")
    elif not isinstance(dc, dict):
        unchecked.append("the A_V cap's numbers (no dust_prior_cfg)")
    else:
        if "M0" in dc:
            nodes, dmax = (dc["M0"], dc["M1"], dc["M2"]), (dc["d_vlo"], dc["d_lo"], dc["d_hi"])
        else:
            nodes, dmax = (dc["M1"], dc["M2"]), (dc["d_lo"], dc["d_hi"])
        old = (f"log M nodes {list(nodes)}, A_V max {[round(v * AV_PER_DUST2, 4) for v in dmax]} "
               f"mag, width {dc['s'] * AV_PER_DUST2:.4g} mag")
        if cap is None:
            bad.append(f"dust_prior_cfg: the fit had an A_V cap ({old}), but the prior file's "
                       "av_cap is \"none\"")
        elif not (_close(nodes, cap["mass_nodes"]) and _close(dmax, cap["dust2_max"])
                  and _close([dc["s"]], [cap["dust2_width"]])):
            bad.append(f"dust_prior_cfg: the fit's A_V cap ({old}) differs from the prior file's "
                       f"av_cap (log M nodes {cfg.av_cap['mass_nodes']}, A_V max "
                       f"{cfg.av_cap['av_max']} mag, width {cfg.av_cap['width']:g} mag)")
    # fagn
    fp, f = get("fagn_prior"), cfg.params["fagn"]
    want = {"flat1_s025": ("log_flat_gauss_tail", (-1.0, 0.25)), "loguniform": ("log_uniform", ())}
    if fp is None:
        unchecked.append("the fagn prior (no fagn_prior)")
    elif fp not in want:
        unchecked.append(f"the fagn prior (unknown fagn_prior {fp!r})")
    elif f.status != "free" or f.prior != want[fp][0] or not _close(f.arg_values(), want[fp][1]):
        bad.append(f"fagn_prior = {fp!r} ({want[fp][0]}{list(want[fp][1]) or ''}), but the prior "
                   f"file's fagn is {f.prior or 'fixed'}{list(f.arg_values()) or ''}")
    # the NSS-only kinds and the chained z / mass priors
    over = get("nss_prior_overrides")
    if over is None:
        unchecked.append("the NSS-only priors and the z / mass priors (no nss_prior_overrides)")
    else:
        for name, (kind, args) in over.items():
            tag = f"nss_prior_overrides.{name} = {kind}{list(args)}"
            if name == "zred":
                z = cfg.params["zred"]
                ok = z.status == "free" and _close(args, cfg.final_bounds("zred")) and (
                    (kind == "uniform" and cfg.z_kind == "uniform") or
                    (kind.startswith("number_density_") and cfg.z_kind == "number_density"
                     and kind == "number_density_" + ("l20" if cfg.const_phi else "l20t18")))
                if not ok:
                    bad.append(f"{tag}, but the prior file's zred is {cfg.z_kind}"
                               + (f" on {list(cfg.final_bounds('zred'))}" if z.status == "free" else ""))
            elif name == "logmass":
                m = cfg.params["logmass"]
                mk = "tophat" if m.prior == "uniform" else "mass_function_" + m.arg("mass_function")
                if kind != mk or not _close(args, m.bounds):
                    bad.append(f"{tag}, but the prior file's logmass is {mk}{list(m.bounds)}")
            else:
                p = cfg.params.get(name)
                if p is None or p.status != "free" or p.prior != OLD_KINDS.get(kind) \
                        or not _close(args, p.arg_values()):
                    bad.append(f"{tag}, but the prior file's {name} is "
                               f"{(p.prior or 'fixed') if p else 'absent'}"
                               f"{list(p.arg_values()) if p else ''}")
        for name, (kind, _) in cfg.nss_kinds().items():
            if name not in over:
                bad.append(f"nss_prior_overrides has no {name}: the fit used efsps's own prior for "
                           f"it, but the prior file gives {name} {cfg.params[name].prior}")
        if "zred" not in over and "logmass" not in over:
            unchecked.append("the z and mass priors (not in nss_prior_overrides)")
    if bad:
        raise PriorConfigError(f"{what}: the prior file {cfg.label()} contradicts what the fit "
                               "recorded: " + "; ".join(bad))
    msgs = [f"{what}: made before prior files; its JSON cannot confirm {u} of {cfg.label()}"
            for u in unchecked]
    for m in msgs:
        warnings.warn(m, stacklevel=3)
    return msgs


def z_window_of(summary):
    """The redshift range a free-z fit sampled: the final zred bounds of its prior (after
    clipping to the emulator's range; a window run's narrowed window); for fits made before
    prior files, settings.z_window (or the emulator's range) clipped the same way. None if the
    fit's zred was fixed (a value or the catalogue)."""
    rec = (summary or {}).get("prior")
    if rec is not None:
        fb = (rec.get("final_bounds") or {}).get("zred")
        if fb is not None:
            return tuple(float(v) for v in fb)
        z = rec["content"]["redshift"]["zred"]
        if "bounds" not in z:
            return None
        lo, hi = z["bounds"]
    else:
        st = (summary or {}).get("settings") or {}
        if st.get("fix_z") is not None:
            return None
        lo, hi = st["z_window"] if st.get("z_window") is not None else (-math.inf, math.inf)
    elo, ehi = emulator_limits()["zred"]
    return max(float(lo), elo), min(float(hi), ehi)


def window_prior_mass(summary, priors=None, what="this fit"):
    """A redshift-window fit's share of the full z prior, from the fit's own prior (the stored
    one, or `priors` for fits before prior files): {"lo", "hi", "P", "full"}. The full prior is
    the file the window was narrowed from (the stored file content), else the fit's prior on the
    emulator's whole z range. uniform: P = (hi - lo) / (full range); number_density: P = the
    integral of efsps's n(z) over the table nodes inside the window (the window snapped to
    them, as the fit's n(z) was); galaxy_counts: the integral of its p(z) over the window (the
    window's density is the full prior's, exactly). "full" identifies the full prior (all
    windows must share it)."""
    import numpy as np
    win = z_window_of(summary)
    cfg = config_for_fit(summary, priors, what=what)
    if win is None or cfg.z_kind not in ("uniform", "number_density", "galaxy_counts"):
        raise PriorConfigError(f"{what}: zred is {cfg.z_kind} in this fit (not free): it has no "
                               "redshift window")
    lo, hi = win
    flo, fhi = cfg.source.final_bounds("zred") if cfg.source is not None else cfg.limits["zred"]
    if cfg.z_kind == "uniform":
        return {"lo": lo, "hi": hi, "P": (hi - lo) / (fhi - flo),
                "full": ("uniform", flo, fhi)}
    if cfg.z_kind == "galaxy_counts":
        from priors_nss import GalaxyCountsRedshiftPrior
        m_lo, m_hi = cfg.params["logmass"].bounds
        full = GalaxyCountsRedshiftPrior(flo, fhi, cfg.mass_function, cfg.flat_below, m_lo, m_hi,
                                         cfg.mass_grid_points)
        return {"lo": lo, "hi": hi, "P": full.mass_between(lo, hi),
                "full": ("galaxy_counts", flo, fhi, cfg.mass_function, cfg.flat_below, m_lo, m_hi)}
    from efsps_photfit.priors import RedshiftPrior
    full = RedshiftPrior(flo, fhi, const_phi=cfg.const_phi)
    zn, pn = full.z_nodes, full.pdf_nodes
    lo_n, hi_n = zn[zn >= lo - 1e-9][0], zn[zn <= hi + 1e-9][-1]
    m = (zn >= lo_n - 1e-9) & (zn <= hi_n + 1e-9)
    return {"lo": float(lo_n), "hi": float(hi_n), "P": float(np.trapezoid(pn[m], zn[m])),
            "full": ("number_density", flo, fhi, cfg.const_phi)}


def from_any(path):
    """A prior file, or a fit JSON whose stored prior is wanted."""
    if path.endswith(".json"):
        with open(path) as fh:
            s = json.load(fh)
        cfg = config_for_fit(s, what=path)
        cfg.path = cfg.path or path
        return cfg
    return load(path)


# ------------------------------------------------------------------ show / diff / plot
def _fmt(v):
    if isinstance(v, bool):
        return str(v).lower()
    return f"{v:.6g}" if isinstance(v, float) else str(v)


def show(cfg, out=print):
    out(f"prior file: {cfg.path or '(stored)'}")
    out(f"sha256:     {cfg.sha256}" + (f"   (file {cfg.file_sha256})" if cfg.source else ""))
    out(f"{len(cfg.free_names())} free parameters; code constants: mass grid step "
        f"{MASS_GRID_STEP} dex ({cfg.mass_grid_points} points on logmass's bounds), "
        f"A_V = {AV_PER_DUST2} dust2")
    aw = max([26] + [len(", ".join(f"{a}={_fmt(v)}" for a, v in p.args))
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
                out(f"      log M* nodes  {', '.join(_fmt(v) for v in c['mass_nodes'])}  (flat outside, linear between)")
                out(f"      A_V max, mag  {', '.join(_fmt(v) for v in c['av_max'])};  width {_fmt(c['width'])} mag")
                out(f"      dust2 max     {', '.join(_fmt(v) for v in d['dust2_max'])};  width {_fmt(d['dust2_width'])} (= / {AV_PER_DUST2})")
                continue
            p = cfg.params.get(n)
            if p is None:
                continue
            nm = "logsfr_ratios (1-9)" if n == "logsfr_ratios" else n
            if p.status == "fixed":
                out(f"  {nm:26s} {'fixed':7s} {'= ' + _fmt(p.value):20s} {'':{aw}s} {'':20s} {'':22s} {note}")
                continue
            if p.status == "catalog":
                out(f"  {nm:26s} {'fixed':7s} {'catalogue':20s} {'column=' + p.column:{aw}s} {'':20s} {'':22s} {note}")
                continue
            args = ", ".join(f"{a}={_fmt(v)}" for a, v in p.args)
            sb = f"[{_fmt(p.bounds[0])}, {_fmt(p.bounds[1])}]"
            flo, fhi = cfg.final_bounds(n)
            fb = f"[{_fmt(flo)}, {_fmt(fhi)}]" + (" *" if (flo, fhi) != tuple(p.bounds) else "")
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


#: log M histograms: narrow slices at z 0.5, 3, 8, 12 (where a top-hat must be flat) and wide ones
Z_SLICES = ((0.45, 0.55), (2.95, 3.05), (7.95, 8.05), (11.95, 12.05),
            (0.1, 0.5), (1.0, 2.0), (3.0, 4.0), (6.0, 8.0), (9.0, 11.0), (11.0, 15.0))


def plot(cfg, png, n=100_000, seed=1, catalog=None, gid=None):
    """Histograms of n prior draws through the JAX transform (one panel per free parameter),
    log M in z slices (draws conditioned on z in the slice), and the A_V cap over the draws.
    The prior does not depend on the photometry; a public UNCOVER galaxy stands in for it."""
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from read_photometry import read_photometry
    from build_model import build
    from priors_nss import use_tabulated_mass_prior
    from jax_prior_transform import JaxPriorTransform
    import priors_nss as DPR

    cat = catalog or os.path.join(HERE, "uncover_test.csv")
    gid = gid or "58858"
    phot = read_photometry(cat, [gid])[0]
    pcfg = cfg.resolve_redshift(cat, gid) if cfg.z_kind == "catalog" else cfg
    model = use_tabulated_mass_prior(build(phot, priors=pcfg))
    pt = JaxPriorTransform(model)
    rng = np.random.default_rng(seed)
    u = rng.random((n, model.n_dim))
    th = np.asarray(pt.batch(jnp.asarray(u)))
    cap = cfg.dust_cap()
    cm = model.col["logmass"]
    w = np.ones(n)
    if cap is not None:
        w = np.exp(DPR.lnw_np(th[:, model.col["dust2"]], th[:, cm], cap))
    names = list(model.free)
    ncol = 6
    n_par = len(names)
    r_par, r_z = -(-n_par // ncol), -(-len(Z_SLICES) // ncol)
    n_rows = r_par + r_z + 1
    fig, axes = plt.subplots(n_rows, ncol, figsize=(3.0 * ncol, 2.4 * n_rows))
    axes = axes.ravel()
    for i, nm in enumerate(names):
        ax = axes[i]
        x = th[:, i]
        logx = nm in ("fagn", "agn_tau", "duste_gamma")
        xv = np.log10(x) if logx else x
        lo, hi = (np.log10(model.bounds[nm]) if logx else model.bounds[nm])
        bins = np.linspace(lo, hi, 61)
        ax.hist(xv, bins=bins, histtype="stepfilled", color="0.75", density=True)
        if cap is not None:
            ax.hist(xv, bins=bins, weights=w, histtype="step", color="C3", density=True)
        p = cfg.params["logsfr_ratios" if nm in RATIOS else nm]
        ax.set_title(f"{nm}\n{p.prior}" + (f" {', '.join(f'{a}={_fmt(v)}' for a, v in p.args)}" if p.args else ""),
                     fontsize=7)
        ax.set_xlabel(("log10 " if logx else "") + nm, fontsize=7)
        ax.tick_params(labelsize=6)
        ax.set_yticks([])
    for j in range(n_par, r_par * ncol):
        axes[j].axis("off")
    base = r_par * ncol
    mlo, mhi = model.bounds["logmass"]
    if "zred" in model.col:
        # log M in z slices: u_z restricted to the slice (exact for any monotonic z prior)
        cz = model.col["zred"]
        ug = np.linspace(0.0, 1.0, 200001)
        zg = np.asarray(jax.jit(jax.vmap(pt.z_ppf))(jnp.asarray(ug)))
        zlo_b, zhi_b = model.bounds["zred"]
        for k, (z1, z2) in enumerate(Z_SLICES):
            ax = axes[base + k]
            a1, a2 = max(z1, zlo_b), min(z2, zhi_b)
            if not a1 < a2:
                ax.axis("off")
                continue
            u1, u2 = np.interp([a1, a2], zg, ug)
            us = rng.random((n // 4, model.n_dim))
            us[:, cz] = u1 + us[:, cz] * (u2 - u1)
            ts = np.asarray(pt.batch(jnp.asarray(us)))
            ax.hist(ts[:, cm], bins=np.linspace(mlo, mhi, 66), histtype="stepfilled", color="C0",
                    alpha=0.6, density=True)
            if cfg.mass_kind == "uniform":
                ax.axhline(1.0 / (mhi - mlo), color="k", lw=0.8, ls="--")
            ax.set_yscale("log")
            ax.set_title(f"log M | z in [{z1:g}, {z2:g}]", fontsize=8)
            ax.set_xlabel("logmass (formed)", fontsize=7)
            ax.tick_params(labelsize=6)
        for j in range(base + len(Z_SLICES), base + r_z * ncol):
            axes[j].axis("off")
    else:
        for j in range(base, base + r_z * ncol):
            axes[j].axis("off")
    # the A_V cap over prior draws in (log M, dust2), weighted by it
    ax = axes[base + r_z * ncol]
    cd = model.col.get("dust2")
    if cd is not None:
        ax.hist2d(th[:, cm], th[:, cd], bins=[np.linspace(mlo, mhi, 66), np.linspace(*model.bounds["dust2"], 41)],
                  weights=w, cmap="Blues", norm=matplotlib.colors.LogNorm(), cmin=1e-3)
        if cap is not None:
            mm = np.linspace(mlo, mhi, 500)
            ax.plot(mm, DPR.ceiling_np(mm, cap), "C3", lw=1.5, label="cap (dust2)")
            ax.legend(fontsize=6)
            ax.set_title("A_V cap; draws weighted by it (log colour)", fontsize=8)
        else:
            ax.set_title("dust2 vs log M (no A_V cap)", fontsize=8)
        ax.set_xlabel("logmass", fontsize=7)
        ax.set_ylabel("dust2", fontsize=7)
        ax.tick_params(labelsize=6)
    for j in range(base + r_z * ncol + 1, len(axes)):
        axes[j].axis("off")
    fig.suptitle(f"{cfg.label()}  sha256 {cfg.sha256[:16]}: {n} draws through the JAX prior "
                 "transform (grey); red: weighted by the A_V cap; dashed: flat in log M",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(png, dpi=110)
    plt.close(fig)
    return png


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("show", help="print every parameter's prior (and optionally plot / diff)")
    s.add_argument("file", help="prior file (.toml) or a fit JSON (its stored prior)")
    s.add_argument("--diff", metavar="OTHER", help="print only what differs from OTHER")
    s.add_argument("--plot", metavar="PNG", help="histograms of 1e5 prior draws")
    s.add_argument("--n", type=int, default=100_000, help="draws for --plot")
    a = p.parse_args(argv)
    try:
        cfg = from_any(a.file)
        if a.diff:
            diff(cfg, from_any(a.diff))
        else:
            show(cfg)
    except PriorConfigError as e:
        raise SystemExit(f"REFUSED: {e}")
    if a.plot:
        print(f"plot: {plot(cfg, a.plot, n=a.n)}")


if __name__ == "__main__":
    # run through the importable module, so its PriorConfig is the class other modules check
    import fit_config
    fit_config.main()
