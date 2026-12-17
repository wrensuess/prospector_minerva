"""The stored posterior of one fit, and the one reader for it.

Where it is: the group `posterior/` of the fit's `<id>_<tag>_post.h5` (postprocess.py), or, for a
fit without a _post.h5 (run_fits.py --no-postprocess, or postprocessing failed), the file
`<id>_<tag>_draws.npz`. Both hold the same arrays.

What is stored (format "weighted_store_v1", written by run_fits.py --save-draws N)
---------------------------------------------------------------------------------
A fit ends with tens of thousands of weighted samples (nested-sampling dead points, the kept
prior-start draws and the stand-ins for the dropped ones). The store keeps N of them, picked
without repeats, each with a WEIGHT. Sample i is kept with chance pi_i = min(1, c w_i^beta)
(c set so the chances add up to N), so the heaviest samples are always kept, and with beta < 1
the low-weight tails are kept more often than equal-weight draws would keep them, which is what
re-weighting to another prior needs (reweight.py). Each kept sample carries w_i / pi_i,
normalised: the store is an unbiased weighted posterior. With beta = 1 those weights are nearly
all equal (only the always-kept heaviest samples differ).

Per sample: every free parameter of the fit (the 26 physical values, logmass being the
sample's one posterior draw of the mass), each column quantised to 16 bits over the range of the
stored samples (in log10 for the parameters whose prior is log-scaled, e.g. fagn; the error is
at most half a step: about 1e-5 of the column's range), log L (float32) and the log weight
(float32). Also: the parameter names, the fit's log Z and its error, beta, the number of
samples the fit had (n_source) and the seed. About 50 bytes a sample after compression.

In a _post.h5 each row also carries the quantities derived from it (DERIVED: surviving stellar
mass, mass-weighted age and the SFRs over 10, 30 and 100 Myr, quantised the same way) and its
photometric log-likelihood at its own mass (loglike, float32); the reader adds the sSFRs.

How to use it
-------------
ALWAYS through this module: the rows are NOT equal-weight draws.

    from minerva_nss.products.posterior_store import load_draws
    d = load_draws("<id>_<tag>_post.h5")         # or _draws.npz; also a shard member's bytes,
                                                  # an open file or an open h5py file
    d.percentiles("zred", (16, 50, 84))           # weighted, as the fit summary computes them
    d.solutions()                                 # redshift solutions with their weights
    d.solution_table()                            # the same, with ranges and best log L
    d.pz(edges)                                   # p(z) on a grid
    d.mean("logmass"), d.std("logmass"), d.ess()  # weighted mean / sd, Kish effective size
    x = d.equal_weight_draws(4000)                # plain equal-weight draws, for unweighted code
    d.percentiles("stellar_mass")                 # a derived quantity (a _post.h5 only)

    draws = read_draws("<id>_<tag>_post.h5")      # the file's 1,000 equal-weight draws, as a dict

Without this module, a _post.h5 column is decoded as value = lo + q (hi - lo) / 65535, then
10**value where log_scale is set (the group's attrs "decode" says the same).

Equal-weight draws files (OLD_FORMAT: 4,000 float32 draws, keys draws, names, logZ, logZ_err)
are read by the same reader with equal weights; for them equal_weight_draws() with no n returns
the stored rows exactly, so numbers computed from them do not change.

The fitter writes the store; this module needs only numpy and h5py (no JAX, no efsps), so
studies, products and status tools all read it the same way.
"""
import io
import json
import math
import os

import numpy as np

from minerva_nss.utils import kish_ess, weighted_quantiles

FORMAT = "weighted_store_v1"
OLD_FORMAT = "equal_weight_v0"          # files of 4,000 equal-weight draws, without weights
#: 16-bit quantisation: q in 0..QMAX
QMAX = 65535
#: the store's random numbers: numpy Generator seeded from (fit seed, this offset), a stream of
#: its own (no JAX key, no other generator of the fit is touched)
SEED_OFFSET = 20261209
#: the store of the job scripts (run_fits.py --save-draws, --draws-beta defaults)
DEFAULT_N, DEFAULT_BETA = 2000, 0.7
#: a _post.h5's group holding the store
H5_GROUP = "posterior"
#: quantities derived from each row (postprocess.py), stored with the row in a _post.h5: name ->
#: (quantised in log10, meaning)
DERIVED = {"stellar_mass": (False, "log10 surviving stellar mass, Msun"),
           "mwa": (True, "formed-mass-weighted age, Gyr"),
           "sfr_10myr": (True, "SFR averaged over the last 10 Myr, Msun/yr"),
           "sfr_30myr": (True, "SFR averaged over the last 30 Myr, Msun/yr"),
           "sfr_100myr": (True, "SFR averaged over the last 100 Myr, Msun/yr")}
SFR_KEYS = ("sfr_10myr", "sfr_30myr", "sfr_100myr")
#: log10 columns the draws carry for the linear parameters (postprocess.py, make_catalog.py)
LOG_OF = {"log_fagn": "fagn", "log_agn_tau": "agn_tau", "log_duste_gamma": "duste_gamma"}
DECODE = ("value = lo + q * (hi - lo) / 65535 per column, then 10**value where log_scale is 1; "
          "rows are weighted (exp(logw)), not equal-weight draws. "
          "Reader: minerva_nss.products.posterior_store.load_draws")
#: SOL_* : the redshift-solution finder's constants (those of studies/seed_noise.py)
SOL_BIN, SOL_SEP, SOL_DIP, SOL_WMIN = 0.02, math.log10(1 + 0.15), 0.5, 0.02


# ------------------------------------------------------------------ helpers
def inclusion_probabilities(w, n, beta=1.0):
    """pi_i = min(1, c w_i^beta) with sum(pi) = n (c found by capping the largest at 1 until
    nothing more is capped). Zero weights get pi = 0. Needs n <= the number of positive weights."""
    w = np.asarray(w, float)
    a = np.where(w > 0, w, 0.0) ** float(beta) * (w > 0)
    pos = a > 0
    if n > pos.sum():
        raise ValueError(f"cannot keep {n} of {int(pos.sum())} samples with positive weight")
    capped = np.zeros(w.size, bool)
    for _ in range(w.size + 1):
        free = pos & ~capped
        c = (n - capped.sum()) / a[free].sum()
        new = free & (c * a >= 1.0)
        if not new.any():
            break
        capped |= new
    pi = np.where(capped, 1.0, np.minimum(1.0, c * a))
    pi[~pos] = 0.0
    return pi


def systematic_sample(pi, rng):
    """Systematic (Madow) sampling without repeats with inclusion probabilities pi (sum = an
    integer n, each <= 1), over a random order: pi = 1 always kept. Returns sorted indices."""
    pi = np.asarray(pi, float)
    sure = np.flatnonzero(pi >= 1.0)
    rest = np.flatnonzero((pi > 0) & (pi < 1.0))
    n_rest = int(round(pi.sum())) - sure.size
    if n_rest <= 0 or rest.size == 0:
        return np.sort(sure)
    perm = rest[rng.permutation(rest.size)]
    cum = np.cumsum(pi[perm])
    cum *= n_rest / cum[-1]                       # sum exactly n_rest (rounding)
    pts = rng.uniform() + np.arange(n_rest)       # one point per unit interval
    k = np.searchsorted(cum, pts, side="right")
    k = np.minimum(k, perm.size - 1)
    pick = np.unique(perm[k])
    if pick.size != n_rest:                       # only with pi > 1 after rounding: never seen
        raise RuntimeError(f"systematic sampling picked {pick.size} distinct of {n_rest}")
    return np.sort(np.concatenate([sure, pick]))


def _quantise(col, log_scale):
    """-> (q uint16, lo, hi, log_scale used): x = lo + q (hi - lo) / QMAX (log10 x if log)."""
    x = np.asarray(col, float)
    if not np.all(np.isfinite(x)):
        raise ValueError("non-finite values cannot be stored")
    if log_scale and np.all(x > 0):
        x = np.log10(x)
    else:
        log_scale = False
    lo, hi = float(x.min()), float(x.max())
    if hi > lo:
        q = np.rint((x - lo) / (hi - lo) * QMAX)
    else:
        q = np.zeros(x.size)
    return np.clip(q, 0, QMAX).astype(np.uint16), lo, hi, bool(log_scale)


def _dequantise(q, lo, hi, log_scale):
    q = np.asarray(q, float)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    x = lo + q * ((hi - lo) / QMAX)
    x = np.where(hi > lo, x, lo)                  # a constant column: exactly its value
    if np.any(log_scale):
        x = np.where(log_scale, 10.0 ** x, x)
    return x


# ------------------------------------------------------------------ writing
def build_store(theta, w, logl, names, n, beta=1.0, seed=0, log_columns=()):
    """The store (a dict of arrays, write_store writes it) of n of a fit's weighted samples.

    theta (N, d), w (N,) the fit's weights (any normalisation), logl (N,), names (d,). n: how
    many to keep; beta: inclusion chance proportional to w^beta (capped at 1); seed: the fit's
    seed (the store's random stream is its own, SEED_OFFSET). log_columns: names quantised in
    log10 (the parameters with a log-scaled prior; positive values only, else linear). A fit
    with at most n samples of positive weight keeps them all with their own weights."""
    theta = np.asarray(theta, float)
    w = np.asarray(w, float)
    logl = np.asarray(logl, float)
    names = [str(x) for x in names]
    if theta.ndim != 2 or theta.shape != (w.size, len(names)) or logl.shape != w.shape:
        raise ValueError(f"shapes: theta {theta.shape}, w {w.shape}, logl {logl.shape}, "
                         f"{len(names)} names")
    if not (np.all(np.isfinite(w)) and np.all(w >= 0) and w.sum() > 0):
        raise ValueError("weights must be finite, >= 0 and not all zero")
    if not beta >= 0:
        raise ValueError(f"beta must be >= 0, not {beta}")
    n = int(n)
    if n < 1:
        raise ValueError(f"n must be >= 1, not {n}")
    w = w / w.sum()
    pos = np.flatnonzero(w > 0)
    rng = np.random.default_rng([int(seed), SEED_OFFSET])
    if pos.size <= n:
        keep, v = pos, w[pos]
    else:
        pi = inclusion_probabilities(w, n, beta)
        keep = systematic_sample(pi, rng)
        v = w[keep] / pi[keep]
    v = v / v.sum()
    logc = set(str(x) for x in log_columns)
    cols = [_quantise(theta[keep, j], names[j] in logc) for j in range(len(names))]
    with np.errstate(divide="ignore"):
        logw = np.log(v)
    return {"format": FORMAT, "names": np.array(names),
            "q": np.stack([c[0] for c in cols], axis=1),
            "lo": np.array([c[1] for c in cols], float), "hi": np.array([c[2] for c in cols], float),
            "log_scale": np.array([c[3] for c in cols], bool),
            "logl": logl[keep].astype(np.float32), "logw": logw.astype(np.float32),
            "beta": float(beta), "n_source": int(w.size), "seed": int(seed)}


def write_store(path, store, logZ=np.nan, logZ_err=np.nan):
    """Write the store (compressed npz) with the fit's log Z; returns the file's size in bytes."""
    arrays = {k: np.asarray(v) for k, v in store.items()}
    arrays["logZ"] = np.asarray(np.nan if logZ is None else float(logZ))
    arrays["logZ_err"] = np.asarray(np.nan if logZ_err is None else float(logZ_err))
    np.savez_compressed(path, **arrays)
    return os.path.getsize(path)


def quantise_columns(cols, log_names=()):
    """{name: (n,) values} -> (q (n, k) uint16, lo, hi, log_scale), as the store's columns."""
    parts = [_quantise(v, k in log_names) for k, v in cols.items()]
    return (np.stack([c[0] for c in parts], axis=1), np.array([c[1] for c in parts], float),
            np.array([c[2] for c in parts], float), np.array([c[3] for c in parts], bool))


def write_store_h5(g, store, logZ=np.nan, logZ_err=np.nan, derived=None, loglike=None):
    """The store into the open h5py group g (H5_GROUP of a _post.h5): the npz's arrays as
    datasets, its scalars as attrs. derived: {DERIVED name: (n,)} for each row, and loglike (n,)
    the row's photometric log-likelihood at its own mass (postprocess.py)."""
    n = int(np.asarray(store["q"]).shape[0])

    def put(name, data):                     # one chunk per dataset: compresses best
        data = np.asarray(data)
        g.create_dataset(name, data=data, chunks=data.shape, compression="gzip", shuffle=True)
    g.attrs.update({"format": str(store["format"]), "names": json.dumps(list(map(str, store["names"]))),
                    "beta": float(store["beta"]), "n_source": int(store["n_source"]),
                    "seed": int(store["seed"]),
                    "logZ": np.nan if logZ is None else float(logZ),
                    "logZ_err": np.nan if logZ_err is None else float(logZ_err),
                    "decode": DECODE})
    put("q", np.asarray(store["q"], np.uint16))
    g.create_dataset("lo", data=np.asarray(store["lo"], float))
    g.create_dataset("hi", data=np.asarray(store["hi"], float))
    g.create_dataset("log_scale", data=np.asarray(store["log_scale"]).astype(np.uint8))
    put("logl", np.asarray(store["logl"], np.float32))
    g["logl"].attrs["meaning"] = "the fit's log-likelihood (mass integrated out)"
    put("logw", np.asarray(store["logw"], np.float32))
    if derived is not None:
        if set(derived) != set(DERIVED) or any(np.shape(v) != (n,) for v in derived.values()):
            raise ValueError(f"derived needs {list(DERIVED)} with {n} rows each")
        q, lo, hi, ls = quantise_columns({k: derived[k] for k in DERIVED},
                                         [k for k, (lg, _) in DERIVED.items() if lg])
        put("derived_q", q)
        g.create_dataset("derived_lo", data=lo)
        g.create_dataset("derived_hi", data=hi)
        g.create_dataset("derived_log_scale", data=ls.astype(np.uint8))
        g["derived_q"].attrs["names"] = json.dumps(list(DERIVED))
        g["derived_q"].attrs["meaning"] = json.dumps({k: m for k, (_, m) in DERIVED.items()})
    if loglike is not None:
        put("loglike", np.asarray(loglike, np.float32))
        g["loglike"].attrs["meaning"] = ("photometric log-likelihood at the row's own mass "
                                         "(efsps-photfit FitModel.loglike), no prior")


def store_arrays_h5(g):
    """The store's arrays (as the npz holds them) from the h5py group g."""
    a = g.attrs
    return {"format": str(a["format"]), "names": np.array(json.loads(a["names"])),
            "q": g["q"][()], "lo": g["lo"][()], "hi": g["hi"][()],
            "log_scale": g["log_scale"][()].astype(bool), "logl": g["logl"][()],
            "logw": g["logw"][()], "beta": float(a["beta"]), "n_source": int(a["n_source"]),
            "seed": int(a["seed"]), "logZ": float(a["logZ"]), "logZ_err": float(a["logZ_err"])}


def storage_bytes(g):
    """Bytes the datasets of the h5py group g take in the file (compressed)."""
    return int(sum(g[k].id.get_storage_size() for k in g))


def describe(store, nbytes=None):
    """The fit JSON's "draws" section: format, n, beta, n_source, ess_own, bytes."""
    v = np.exp(np.asarray(store["logw"], float))
    return {"format": str(store["format"]), "n": int(np.asarray(store["q"]).shape[0]),
            "beta": float(store["beta"]), "n_source": int(store["n_source"]),
            "ess_own": kish_ess(v), "bytes": None if nbytes is None else int(nbytes)}


# ------------------------------------------------------------------ reading
class PosteriorDraws:
    """A fit's stored posterior: rows of parameter values with weights. Every method is
    weight-aware; equal_weight_draws() gives plain draws.

    format: FORMAT or OLD_FORMAT; names (list); values (N, d) (an OLD_FORMAT file's stored array
    as it is, float32); weights (N,) normalised; logl (N,) or None (OLD_FORMAT); logZ, logZ_err;
    beta, n_source, seed (None for OLD_FORMAT); nbytes (file size, if read from a file); extra
    {name: (N,)}: from a _post.h5, the DERIVED quantities, ssfr_10myr/30myr/100myr (1/yr) and
    loglike, read by name like the parameters but not part of values."""

    def __init__(self, names, values, weights=None, logl=None, fmt=FORMAT, logZ=np.nan,
                 logZ_err=np.nan, beta=None, n_source=None, seed=None, nbytes=None, extra=None):
        self.names = [str(x) for x in names]
        #: per-row quantities that are not parameters (a _post.h5's derived columns and loglike)
        self.extra = dict(extra or {})
        self.values = values
        n = values.shape[0]
        if weights is None:
            weights = np.full(n, 1.0 / n) if n else np.zeros(0)
        weights = np.asarray(weights, float)
        if weights.shape != (n,):
            raise ValueError(f"{n} rows but {weights.size} weights")
        s = weights.sum()
        self.weights = weights / s if s > 0 else weights
        self.logl = None if logl is None else np.asarray(logl)
        self.format, self.logZ, self.logZ_err = fmt, logZ, logZ_err
        self.beta, self.n_source, self.seed, self.nbytes = beta, n_source, seed, nbytes

    # -- basics --------------------------------------------------------------------------
    def __len__(self):
        return self.values.shape[0]

    def __repr__(self):
        return (f"PosteriorDraws({self.format}, {len(self)} rows x {len(self.names)}, "
                f"ESS {self.ess():.0f})")

    def index(self, name):
        try:
            return self.names.index(name)
        except ValueError:
            raise KeyError(f"no parameter {name!r} (have {self.names})") from None

    def column(self, name):
        """One parameter's (or extra quantity's) stored values (row order; use with .weights)."""
        if name not in self.names and name in self.extra:
            return self.extra[name]
        return self.values[:, self.index(name)]

    def has(self, name):
        return name in self.names or name in self.extra

    @property
    def equal_weights(self):
        w = self.weights
        return w.size == 0 or bool(np.all(w == w[0]))

    def with_weights(self, weights):
        """The same rows with other weights (e.g. re-weighted to another prior)."""
        return PosteriorDraws(self.names, self.values, weights, self.logl, self.format,
                              self.logZ, self.logZ_err, self.beta, self.n_source, self.seed,
                              self.nbytes, self.extra)

    # -- weighted statistics -------------------------------------------------------------
    def ess(self):
        """Kish effective sample size of the weights."""
        return kish_ess(self.weights)

    def quantiles(self, name, q=(0.16, 0.5, 0.84)):
        """Weighted quantiles, q as fractions (the fit summary's interpolation)."""
        return weighted_quantiles(self.column(name), self.weights, q)

    def percentiles(self, name, q=(16, 50, 84)):
        """Weighted percentiles, q in percent (0-100), as quantiles()."""
        return self.quantiles(name, tuple(float(x) / 100.0 for x in np.atleast_1d(q)))

    def mean(self, name):
        return float(np.sum(self.weights * np.asarray(self.column(name), float)))

    def std(self, name):
        x = np.asarray(self.column(name), float)
        m = np.sum(self.weights * x)
        return float(np.sqrt(np.sum(self.weights * (x - m) ** 2)))

    def prob(self, name, lo=-np.inf, hi=np.inf):
        """Posterior probability of lo <= value < hi."""
        x = np.asarray(self.column(name), float)
        return float(self.weights[(x >= lo) & (x < hi)].sum())

    def pz(self, edges, name="zred"):
        """Weighted histogram density on the bin edges: posterior weight per bin / bin width
        (weight outside the edges is not renormalised away)."""
        edges = np.asarray(edges, float)
        h, _ = np.histogram(np.asarray(self.column(name), float), bins=edges, weights=self.weights)
        return h / np.diff(edges)

    def solutions(self, name="zred"):
        """(n_sol, [(z_median, weight), ...] sorted by weight, largest first): the redshift
        solutions. The finder of studies/seed_noise.solutions with each row counted by its
        weight: histogram of log10(1 + z) in 0.02-dex bins, 1-2-1 smoothed; neighbouring peaks
        stay apart only if >= log10(1.15) apart and the smoothed histogram between them dips to
        <= half the lower peak; a solution's weight is the weight between its valleys, its z
        the weighted median there; solutions under 2% are not counted. On equal weights it
        gives exactly seed_noise.solutions."""
        return weighted_solutions(self.column(name), None if self.equal_weights else self.weights)

    def solution_table(self, name="zred"):
        """The redshift solutions of solutions() with each one's range, weighted median z, best
        log L and number of rows, and the weight left unlisted (module function
        solution_table)."""
        return solution_table(self.column(name), None if self.equal_weights else self.weights,
                              self.logl)

    # -- plain draws -----------------------------------------------------------------------
    def equal_weight_draws(self, n=None, seed=0):
        """(n, d) equal-weight draws. With equal weights (an OLD_FORMAT file) and n None (or n equal
        to the number of rows) the stored rows themselves, unchanged; otherwise n draws by
        systematic resampling (random order), numpy Generator from `seed`. n None: as many as
        rows."""
        N = len(self)
        if n is None or int(n) == N:
            if self.equal_weights:
                return self.values
            n = N
        rng = np.random.default_rng(seed)
        k = self._systematic_rows(int(n), rng)
        return self.values[rng.permutation(k)]

    def equal_weight_rows(self, n, seed=0):
        """Sorted row numbers of n equal-weight draws: the rows equal_weight_draws(n, seed) takes
        (systematic resampling, numpy Generator from `seed`), in row order. A _post.h5 stores
        those of its draws (draws/rows; read_draws)."""
        return np.sort(self._systematic_rows(int(n), np.random.default_rng(seed)))

    def _systematic_rows(self, n, rng):
        cum = np.cumsum(self.weights)
        cum /= cum[-1]
        k = np.searchsorted(cum, (rng.uniform() + np.arange(n)) / n, side="right")
        return np.minimum(k, len(self) - 1)


def _solution_segments(z, w):
    """The finder of weighted_solutions, up to the segments: z (finite), w (None: equal weights)
    -> (idx: each value's 0.02-dex bin, seg: each value's segment (solution) number, cuts: the
    valley bin between neighbouring segments (it belongs to the left one), lo: the first bin's
    lower edge in log10(1 + z))."""
    x = np.log10(1 + z)
    lo = math.floor(x.min() / SOL_BIN) * SOL_BIN
    nb = int(math.ceil((x.max() - lo) / SOL_BIN)) + 1
    idx = np.clip(((x - lo) / SOL_BIN).astype(int), 0, nb - 1)
    if w is None:
        h = np.bincount(idx, minlength=nb).astype(float)
    else:
        h = np.bincount(idx, weights=w / w.sum() * z.size, minlength=nb)
    hp = np.r_[0.0, h, 0.0]
    hs = 0.25 * hp[:-2] + 0.5 * hp[1:-1] + 0.25 * hp[2:]
    e = np.r_[-1.0, hs, -1.0]
    peaks = [i for i in range(nb) if e[i + 1] > e[i] and e[i + 1] >= e[i + 2]]
    if not peaks:
        peaks = [int(np.argmax(hs))]
    changed = True
    while changed and len(peaks) > 1:
        changed = False
        for a, b in zip(peaks[:-1], peaks[1:]):
            v = a + int(np.argmin(hs[a:b + 1]))
            sep = (b - a) * SOL_BIN >= SOL_SEP
            dip = hs[v] <= SOL_DIP * min(hs[a], hs[b])
            if not (sep and dip):
                peaks.remove(a if hs[a] < hs[b] else b)
                changed = True
                break
    cuts = [a + int(np.argmin(hs[a:b + 1])) for a, b in zip(peaks[:-1], peaks[1:])]
    seg = np.searchsorted(np.array(cuts), idx, side="left")  # valley bin goes left
    return idx, seg, cuts, lo


def _finite_weighted(z, w):
    """(finite z, their weights or None for equal weights, the mask of finite z)."""
    z = np.asarray(z, float)
    ok = np.isfinite(z)
    if w is not None:
        w = np.asarray(w, float)[ok]
        if w.size and np.all(w == w[0]):
            w = None                              # equal weights: exactly the unweighted finder
    return z[ok], w, ok


def weighted_solutions(z, w=None):
    """seed_noise.solutions generalised to weights (None: equal weights, exactly the original)."""
    z, w, _ = _finite_weighted(z, w)
    if z.size == 0:
        return 0, []
    _, seg, cuts, _ = _solution_segments(z, w)
    sols = []
    for k in range(len(cuts) + 1):
        m = seg == k
        if w is None:
            wk = m.sum() / z.size
            zk = float(np.median(z[m])) if m.any() else np.nan
        else:
            wk = w[m].sum() / w.sum()
            zk = weighted_quantiles(z[m], w[m], (0.5,))[0] if m.any() else np.nan
        if wk >= SOL_WMIN:
            sols.append((float(zk), float(wk)))
    sols.sort(key=lambda t: -t[1])
    return len(sols), sols


def solution_table(z, w=None, logl=None):
    """The redshift solutions of weighted_solutions (the same finder, the same solutions and
    weights), with more about each: a list, largest weight first, of dicts
      z_lo, z_hi   the solution's range: from valley to valley (bin edges of the 0.02-dex
                   histogram), and at the two ends the lowest and highest z of its rows
      weight       its share of the posterior
      z_median     its weighted median z
      best_logl    the highest log L among its rows (None without logl)
      n_rows       its rows,
    and the weight in segments under the 2% cut (SOL_WMIN), which are not listed.
    -> {"solutions": [...], "weight_unlisted": float}; no rows: no solutions."""
    z_all = np.asarray(z, float)
    z, w, ok = _finite_weighted(z_all, w)
    if z.size == 0:
        return {"solutions": [], "weight_unlisted": 0.0}
    ll = None if logl is None else np.asarray(logl, float)[ok]
    _, seg, cuts, lo = _solution_segments(z, w)
    edge = lambda c: float(10.0 ** (lo + (c + 1) * SOL_BIN) - 1.0)   # upper edge of bin c
    rows, unlisted = [], 0.0
    for k in range(len(cuts) + 1):
        m = seg == k
        wk = float(m.sum() / z.size if w is None else w[m].sum() / w.sum())  # as weighted_solutions
        if not m.any() or wk < SOL_WMIN:
            unlisted += wk
            continue
        zk = (float(np.median(z[m])) if w is None
              else float(weighted_quantiles(z[m], w[m], (0.5,))[0]))
        rows.append({"z_lo": float(z[m].min()) if k == 0 else edge(cuts[k - 1]),
                     "z_hi": float(z[m].max()) if k == len(cuts) else edge(cuts[k]),
                     "weight": float(wk), "z_median": zk,
                     "best_logl": None if ll is None else float(np.max(ll[m])),
                     "n_rows": int(m.sum())})
    rows.sort(key=lambda r: -r["weight"])
    return {"solutions": rows, "weight_unlisted": float(unlisted)}


def _get(d, k, default=None):
    return d[k] if k in d else default


def _scalar(v, kind=float):
    if v is None:
        return None
    v = np.asarray(v)
    return kind(v.item()) if v.size == 1 else v


HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"


def load_draws(src):
    """A fit's stored posterior -> PosteriorDraws. src: a _post.h5 or _draws.npz (a path, its
    bytes, e.g. a shard member, or an open binary file), an open h5py file or group, an np.load
    result, a dict of arrays, or a PosteriorDraws (returned as it is). Reads the store (FORMAT),
    with its derived quantities from a _post.h5, and OLD_FORMAT files of equal-weight draws."""
    if isinstance(src, PosteriorDraws):
        return src
    nbytes = None
    if hasattr(src, "attrs") and hasattr(src, "keys"):            # an open h5py file or group
        return _from_h5(src)
    if isinstance(src, (str, os.PathLike)):
        nbytes = os.path.getsize(src)
        with open(src, "rb") as fh:
            h5 = fh.read(8) == HDF5_SIGNATURE
        if h5:
            import h5py
            with h5py.File(src, "r") as f:
                return _from_h5(f)
        with np.load(src) as z:
            return _from_arrays({k: z[k] for k in z.files}, nbytes)
    if isinstance(src, (bytes, bytearray, memoryview)):
        nbytes = len(src)
        src = io.BytesIO(bytes(src))
    if hasattr(src, "read"):
        pos = src.tell()
        h5 = src.read(8) == HDF5_SIGNATURE
        src.seek(pos)
        if h5:
            import h5py
            with h5py.File(src, "r") as f:
                return _from_h5(f)
        with np.load(src) as z:
            return _from_arrays({k: z[k] for k in z.files}, nbytes)
    if hasattr(src, "files"):                    # an open NpzFile
        return _from_arrays({k: src[k] for k in src.files}, nbytes)
    return _from_arrays(dict(src), nbytes)


def _from_h5(f):
    """PosteriorDraws from a _post.h5 (open file) or its H5_GROUP group."""
    g = f[H5_GROUP] if H5_GROUP in f else f
    if "q" not in g or "format" not in g.attrs:
        raise ValueError("this _post.h5 holds no stored posterior (a file before format 4 has it "
                         "in the fit's _draws.npz)")
    d = _from_arrays(store_arrays_h5(g), storage_bytes(g))
    if "derived_q" in g:
        names = json.loads(g["derived_q"].attrs["names"])
        vals = _dequantise(g["derived_q"][()], g["derived_lo"][()][None, :],
                           g["derived_hi"][()][None, :],
                           g["derived_log_scale"][()].astype(bool)[None, :])
        d.extra.update({k: vals[:, j] for j, k in enumerate(names)})
        if "stellar_mass" in d.extra:
            ms = 10.0 ** d.extra["stellar_mass"]
            d.extra.update({"s" + k: d.extra[k] / ms for k in SFR_KEYS if k in d.extra})
    if "loglike" in g:
        d.extra["loglike"] = g["loglike"][()].astype(float)
    return d


def read_draws(f):
    """The equal-weight draws of a _post.h5 (an open h5py file, or a path), as a dict of arrays
    named as the file's draws/ group of format 3: every free parameter, log_fagn, log_agn_tau,
    log_duste_gamma, zred (also for a fixed redshift), total_mass, stellar_mass, mwa, sfr and
    ssfr (K, 3) (10, 30, 100 Myr), loglike, and rest_mags (K, 10) once generate_spectra.py has
    run. From format 4 on they are the stored posterior's rows draws/rows (picked by
    PosteriorDraws.equal_weight_rows); before, the file's own draws/ datasets."""
    if isinstance(f, (str, os.PathLike)):
        import h5py
        with h5py.File(f, "r") as h:
            return read_draws(h)
    dg = f["draws"]
    if "rows" not in dg:                                           # format 3: the draws themselves
        return {k: dg[k][()] for k in dg}
    if H5_GROUP not in f:
        raise ValueError("this _post.h5 has draws/rows but no stored posterior (posterior/) to "
                         "pick them from")
    d = _from_h5(f)
    rows = dg["rows"][()].astype(np.int64)
    out = {n: d.values[rows, j] for j, n in enumerate(d.names)}
    for lname, lin in LOG_OF.items():
        if lin in out:
            out[lname] = np.log10(out[lin])
    if "zred" not in out:                                          # a fixed-redshift fit
        out["zred"] = np.full(rows.size, float(f["percentiles/zred"][3]))
    out["total_mass"] = out["logmass"]
    for k in ("stellar_mass", "mwa", "loglike"):
        out[k] = d.extra[k][rows]
    out["sfr"] = np.stack([d.extra[k][rows] for k in SFR_KEYS], axis=1)
    out["ssfr"] = np.stack([d.extra["s" + k][rows] for k in SFR_KEYS], axis=1)
    if "rest_mags" in dg:
        out["rest_mags"] = dg["rest_mags"][()]
    return out


def _from_arrays(d, nbytes=None):
    fmt = _get(d, "format")
    if fmt is not None:
        fmt = str(np.asarray(fmt).item())
        if fmt != FORMAT:
            raise ValueError(f"unknown posterior store format {fmt!r} (this code reads {FORMAT!r} "
                             f"and the older equal-weight draws)")
        values = _dequantise(d["q"], d["lo"][None, :], d["hi"][None, :], d["log_scale"][None, :])
        logw = np.asarray(d["logw"], float)
        w = np.exp(logw - logw.max()) if logw.size else logw
        return PosteriorDraws(d["names"], values, w, np.asarray(d["logl"]), FORMAT,
                              _scalar(_get(d, "logZ", np.nan)), _scalar(_get(d, "logZ_err", np.nan)),
                              _scalar(d["beta"]), _scalar(d["n_source"], int), _scalar(d["seed"], int),
                              nbytes)
    if "draws" not in d or "names" not in d:
        raise ValueError(f"not a posterior store or draws file (keys {sorted(d)})")
    D = d["draws"]
    return PosteriorDraws(d["names"], D, None, None, OLD_FORMAT,
                          _scalar(_get(d, "logZ", np.nan)), _scalar(_get(d, "logZ_err", np.nan)),
                          nbytes=nbytes)

