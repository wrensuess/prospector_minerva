"""The stored posterior of one fit, `<id>_<tag>_draws.npz`, and the one reader for it.

What is stored (format "weighted_store_v1", written by nss_jax.py --save-draws N)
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

How to use it
-------------
ALWAYS through this module: the rows are NOT equal-weight draws.

    from posterior_store import load_draws
    d = load_draws("<id>_<tag>_draws.npz")       # also a shard member's bytes, or an open file
    d.percentiles("zred", (16, 50, 84))           # weighted, as the fit summary computes them
    d.solutions()                                 # redshift solutions with their weights
    d.pz(edges)                                   # p(z) on a grid
    d.mean("logmass"), d.std("logmass"), d.ess()  # weighted mean / sd, Kish effective size
    x = d.equal_weight_draws(4000)                # plain equal-weight draws, for any old code

Files written before the store (4,000 equal-weight float32 draws, keys draws, names, logZ,
logZ_err) are read by the same reader with equal weights; for them equal_weight_draws() with no
n returns the stored rows exactly, so old numbers reproduce bit for bit.

The fitter writes this file; this module needs only numpy (no JAX, no efsps), so studies,
products and status tools all read it the same way.
"""
import io
import math
import os

import numpy as np

FORMAT = "weighted_store_v1"
OLD_FORMAT = "equal_weight_v0"          # the 4,000 equal-weight draws written before the store
#: 16-bit quantisation: q in 0..QMAX
QMAX = 65535
#: the store's random numbers: numpy Generator seeded from (fit seed, this offset), a stream of
#: its own (no JAX key, no other generator of the fit is touched)
SEED_OFFSET = 20261209
#: SOL_* : the redshift-solution finder's constants (the Z1 benchmark's, seed_noise.py)
SOL_BIN, SOL_SEP, SOL_DIP, SOL_WMIN = 0.02, math.log10(1 + 0.15), 0.5, 0.02


# ------------------------------------------------------------------ helpers
def weighted_quantiles(x, w, qs=(0.16, 0.5, 0.84)):
    """Weighted quantiles (qs as fractions), the interpolation efsps_photfit.fit.weighted_quantiles
    uses for the fit summary's percentiles (the same operations; test_posterior_store.py checks
    they agree). NaN values are left out."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    if not ok.any():
        return [np.nan] * len(qs)
    x, w = x[ok], np.asarray(w, float)[ok]
    o = np.argsort(x)
    x, w = x[o], w[o]
    c = np.cumsum(w)
    c = (c - 0.5 * w) / c[-1]
    return [float(np.interp(q, c, x)) for q in qs]


def kish_ess(w):
    """Kish's effective sample size (sum w)^2 / sum w^2."""
    w = np.asarray(w, float)
    s = w.sum()
    return float(s * s / np.sum(w * w)) if s > 0 else 0.0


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

    format: FORMAT or OLD_FORMAT; names (list); values (N, d) (an old file's stored array as it
    is, float32); weights (N,) normalised; logl (N,) or None (old files); logZ, logZ_err; beta,
    n_source, seed (None for old files); nbytes (file size, if read from a file)."""

    def __init__(self, names, values, weights=None, logl=None, fmt=FORMAT, logZ=np.nan,
                 logZ_err=np.nan, beta=None, n_source=None, seed=None, nbytes=None):
        self.names = [str(x) for x in names]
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
        """One parameter's stored values (row order; use with .weights)."""
        return self.values[:, self.index(name)]

    def has(self, name):
        return name in self.names

    @property
    def equal_weights(self):
        w = self.weights
        return w.size == 0 or bool(np.all(w == w[0]))

    def with_weights(self, weights):
        """The same rows with other weights (e.g. re-weighted to another prior)."""
        return PosteriorDraws(self.names, self.values, weights, self.logl, self.format,
                              self.logZ, self.logZ_err, self.beta, self.n_source, self.seed,
                              self.nbytes)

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
        solutions. The Z1 benchmark's finder (seed_noise.solutions) with each row counted by its
        weight: histogram of log10(1 + z) in 0.02-dex bins, 1-2-1 smoothed; neighbouring peaks
        stay apart only if >= log10(1.15) apart and the smoothed histogram between them dips to
        <= half the lower peak; a solution's weight is the weight between its valleys, its z
        the weighted median there; solutions under 2% are not counted. On equal weights it
        gives exactly seed_noise.solutions."""
        return weighted_solutions(self.column(name), None if self.equal_weights else self.weights)

    # -- plain draws -----------------------------------------------------------------------
    def equal_weight_draws(self, n=None, seed=0):
        """(n, d) equal-weight draws. With equal weights (an old file) and n None (or n equal
        to the number of rows) the stored rows themselves, unchanged; otherwise n draws by
        systematic resampling (random order), numpy Generator from `seed`. n None: as many as
        rows."""
        N = len(self)
        if n is None or int(n) == N:
            if self.equal_weights:
                return self.values
            n = N
        n = int(n)
        rng = np.random.default_rng(seed)
        cum = np.cumsum(self.weights)
        cum /= cum[-1]
        k = np.searchsorted(cum, (rng.uniform() + np.arange(n)) / n, side="right")
        k = np.minimum(k, N - 1)
        return self.values[rng.permutation(k)]


def weighted_solutions(z, w=None):
    """seed_noise.solutions generalised to weights (None: equal weights, exactly the original)."""
    z = np.asarray(z, float)
    ok = np.isfinite(z)
    if w is not None:
        w = np.asarray(w, float)[ok]
        if w.size and np.all(w == w[0]):
            w = None                              # equal weights: exactly the unweighted finder
    z = z[ok]
    if z.size == 0:
        return 0, []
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
    sols = []
    for k in range(len(peaks)):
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


def _get(d, k, default=None):
    return d[k] if k in d else default


def _scalar(v, kind=float):
    if v is None:
        return None
    v = np.asarray(v)
    return kind(v.item()) if v.size == 1 else v


def load_draws(src):
    """A fit's stored posterior -> PosteriorDraws. src: a path, bytes (e.g. a shard member), an
    open binary file, an np.load result, a dict of arrays, or a PosteriorDraws (returned as it
    is). Reads the store (format weighted_store_v1) and the older 4,000 equal-weight draws."""
    if isinstance(src, PosteriorDraws):
        return src
    nbytes = None
    if isinstance(src, (str, os.PathLike)):
        nbytes = os.path.getsize(src)
        with np.load(src) as z:
            return _from_arrays({k: z[k] for k in z.files}, nbytes)
    if isinstance(src, (bytes, bytearray, memoryview)):
        nbytes = len(src)
        src = io.BytesIO(bytes(src))
    if hasattr(src, "read"):
        with np.load(src) as z:
            return _from_arrays({k: z[k] for k in z.files}, nbytes)
    if hasattr(src, "files"):                    # an open NpzFile
        return _from_arrays({k: src[k] for k in src.files}, nbytes)
    return _from_arrays(dict(src), nbytes)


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

