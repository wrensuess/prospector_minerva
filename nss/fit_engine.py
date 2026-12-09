"""Compile once per process (PRODUCTION_PLAN S2 + S3): the compiled pieces of an NSS fit, shared by
every galaxy with the same band list, prior and sampler settings.

An NSS fit compiles the same functions for every galaxy: the prior-start batch, blackjax's init
and step, the mass draws and theta. Only the photometry differs between galaxies with the same
band list and prior, so here it is an argument (jax_model.PhotArgs) instead of a constant, and
one Engine per process holds the compiled functions:

    eng, how = ENGINES.get(model, mass_coord, n_live, num_delete, num_inner_steps, prior_batch)
    sampler = eng.sampler(phot_args(model))        # what nss_jax's loop drives
    eng.mass_draws(x, seed, phot), eng.theta(x, m)  # mass_coord "marginal"

What the engine is keyed on (EngineRegistry.get): the band list, the resolved prior's sha256,
the emulator's md5, the mass coordinate and mass-prior method, the sampler settings (n_live,
num_delete, num_inner_steps, prior batch), the network dtype and the update strategy
(nss_algorithm: "blackjax" or "async"). Before an engine is reused for
a galaxy, a fingerprint of that galaxy's prior side must equal the engine's (prior_fingerprint:
every array and number of the built FitModel that the JAX prior transform, JaxLogLike and
MassMarginal read, i.e. everything but the photometry, plus the emulator's md5, bands and
sigma, the likelihood settings and the A_V cap). A different fingerprint gets a new engine
(compiled anew) and never the prior-draw cache. This catches a prior with zred = { fixed =
"catalog" } (each galaxy its own z) and another catalogue's band list. One engine is kept per
process (MAX_ENGINES): the old one, with its cache, is dropped and its memory returned before a
new one is built, so a worker never holds more than a one-fit process (the job's memory budget
was measured with those); the worker's claims prefer items of its current engine. Engine build
asserts jax_threefry_partitionable (the fixed-shape log weights and key splits need it).

Fixed shapes (S2): every compiled function sees one shape per engine, so no fit after the first
compiles again: the prior start's batches (already full batches), x_from_u of the live set and
the kept discards (padded to one prior batch), the mass draws and theta (chunks of CHUNK rows,
the last one padded; pad rows dropped), init and step (n_live points). The end of the run
(log_weights over the dead points, whose number differs per fit) runs through log_weights_fixed:
padded to a few capacities (16384, 24576, 32768, 49152, ...: a process compiles each capacity its
fits need once), the same numbers as blackjax's log_weights; the mass-draw keys likewise.

Prior-draw reuse (S3): at a fixed seed the prior start's draws do not depend on the galaxy, nor
does their network output (flux per 1e10 Msun; logmass is not a network input). For mass_coord
"marginal" the first galaxy's prior start stores the network output of every draw (B float64
values per draw: 1e6 x 28 x 8 B = 224 MB for UDS) and later galaxies on the same engine, seed,
number of draws and batch size regenerate x from the same keys and reuse it; the mass integral,
which needs the photometry, is evaluated per galaxy. The cache is filled only by a prior start
that completed; an engine holds at most one (a miss frees the old one before filling the new).
No cache is stored for cdf runs, nor for a prior with zred = { fixed = "catalog" } (each galaxy
its own engine: it could never be hit).

The sampler is built in one place, nss_algorithm (here), for both this engine and nss_jax's
run_nss_core.
"""
import collections
import gc
import ctypes
import dataclasses
import hashlib
import os
import sys
import threading
import time
from functools import partial

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
import blackjax
from blackjax.ns.utils import log1mexp

sys.path.insert(0, os.environ.get("EFSPS_PARENT", "/Users/wren/Projects/MINERVA/efsps-photfit"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jax_model import JaxLogLike, PhotArgs, phot_args          # noqa: E402,F401
from malloc_tools import release_free_memory                     # noqa: E402

CHUNK = 5000              # rows per mass-draw / theta call (as before; the last chunk is padded)
CAPACITY_MIN = 16384      # smallest padded size of the dead-point list for log_weights_fixed: one
                          # size for every fit with up to 16384 samples (n_live 1000: ~150
                          # iterations), then 24576, 32768, 49152, ... (each compiled once)
PRIOR_CHUNK = 1000        # rows per vectorised chunk inside a compiled prior-start batch
MAX_ENGINES = 1           # engines kept per process: one, so a worker holds at most one engine and
                          # one prior-draw cache, as a one-fit process (the job's memory budget);
                          # claims prefer items of the current engine, so one is enough
BACKEND_COMPILE_EVENT = "/jax/core/compile/backend_compile_duration"


# ------------------------------------------------------------------ the sampler
#: update strategies of nss_algorithm: "blackjax" = blackjax's own (update_with_mcmc_take_last,
#: its slice chains in lockstep); "async" = lockstep_strategy.async_strategy, the same slice
#: algorithm with the same random numbers, each chain moving on by itself (PRODUCTION_PLAN S5)
STRATEGIES = ("blackjax", "async")


def _blackjax_nss_default(name):
    """A default of blackjax.nss's own signature (blackjax.ns.nss.as_top_level_api: max_steps
    10, max_shrinkage 100 in 1.7.1), read so the async strategy's caps cannot drift from what
    blackjax's kernel uses."""
    import inspect
    from blackjax.ns import nss as _bj_nss
    return inspect.signature(_bj_nss.as_top_level_api).parameters[name].default


def async_levels(num_delete):
    """Batch widths of the async strategy: num_delete, then halves and quarters (100 -> (100, 50,
    25)), dropping widths that are zero or not smaller than the one before."""
    out = []
    for w in (int(num_delete), int(num_delete) // 2, int(num_delete) // 4):
        if w >= 1 and (not out or w < out[-1]):
            out.append(w)
    return tuple(out)


def nss_algorithm(logprior_fn, loglikelihood_fn, num_inner_steps, num_delete,
                  strategy="blackjax", recorder=None):
    """The NSS algorithm of every fit (blackjax.nss). The one place it is built: nss_jax's
    run_nss_core and the Engine below both call this.

    strategy "blackjax" (default): blackjax.nss exactly as before. "async":
    lockstep_strategy.async_strategy (levels async_levels(num_delete), blackjax.nss's own
    caps on stepping out and shrinking) as blackjax.nss's update_strategy; the same new points
    as blackjax, with fewer likelihood evaluations. recorder (async only): called once per
    iteration with each chain's counts (lockstep_strategy's info: n_left, n_right, n_shrink,
    accepted, insertion_rank, insertion_nsurv, passes, widths); blackjax has no recorder (its
    counts are in the step's update_info)."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown update strategy {strategy!r}; one of {STRATEGIES}")
    if strategy == "blackjax":
        if recorder is not None:
            raise ValueError("a recorder needs strategy \"async\": blackjax's own strategy "
                             "reports its counts in the step's update_info")
        return blackjax.nss(logprior_fn=logprior_fn, loglikelihood_fn=loglikelihood_fn,
                            num_inner_steps=num_inner_steps, num_delete=num_delete)
    from lockstep_strategy import async_strategy
    st = async_strategy(logprior_fn, loglikelihood_fn,
                        max_expansions=_blackjax_nss_default("max_steps"),
                        max_shrinkage=_blackjax_nss_default("max_shrinkage"),
                        levels=async_levels(num_delete), recorder=recorder)
    return blackjax.nss(logprior_fn=logprior_fn, loglikelihood_fn=loglikelihood_fn,
                        num_inner_steps=num_inner_steps, num_delete=num_delete,
                        update_strategy=st)


def cube_logprior(u):
    """The standard unit-cube prior (0 inside, -inf outside)."""
    return jnp.where(jnp.all((u >= 0.0) & (u <= 1.0)), 0.0, -jnp.inf)


# ------------------------------------------------------------------ XLA compiles, process-wide
class CompileCounter:
    """Counts XLA backend compiles in this process (jax.monitoring, the event jax records once
    per compile, jit or op-by-op). count / seconds; snapshot() for differences."""

    def __init__(self):
        self.count = 0
        self.seconds = 0.0
        self.names = collections.Counter()
        self._lock = threading.Lock()
        jax.monitoring.register_event_duration_secs_listener(self._on)

    def _on(self, event, duration, **kw):
        if event == BACKEND_COMPILE_EVENT:
            with self._lock:
                self.count += 1
                self.seconds += float(duration)
                self.names[str(kw.get("fun_name", "?"))] += 1

    def snapshot(self):
        with self._lock:
            return self.count, self.seconds, collections.Counter(self.names)


COMPILES = CompileCounter()


# ------------------------------------------------------------------ end of the run, fixed shapes
def _capacity(n, lo=CAPACITY_MIN):
    """Padded size for n rows: CAPACITY_MIN, then x 1.5 and x 4/3 in turn (16384, 24576, 32768,
    49152, ...; at most 1.5 n for n > CAPACITY_MIN)."""
    c = lo
    while c < n:
        c = c * 3 // 2 if (c & (c - 1)) == 0 else c * 4 // 3
    return c


@partial(jax.jit, static_argnames=("shape",))
def _log_weights_padded(rng_key, logl, logl_birth, n, shape=100):
    """blackjax.ns.utils.log_weights (with logX and compute_num_live) line for line, on arrays
    padded after the first n rows; the padding is sorted after every real row in both sorts and
    the real rows' numbers are those of the unpadded call. Rows >= n of the output are junk."""
    c = logl.shape[0]
    idx = jnp.arange(c)
    pad = idx >= n
    # log_weights: sort by log L (stable; NaN last), padding after everything real
    sort_indices = jnp.lexsort((logl, pad))
    unsort_indices = jnp.empty_like(sort_indices).at[sort_indices].set(jnp.arange(c))
    ll_s, lb_s, pad_s = logl[sort_indices], logl_birth[sort_indices], pad[sort_indices]
    # logX
    rng_key, subkey = jax.random.split(rng_key)
    u = jax.random.uniform(subkey, shape=(c, shape))   # threefry_partitionable: the first n rows
    r = jax.lax.log1p(jax.lax.neg(u))                  # equal uniform(subkey, (n, shape))
    # compute_num_live
    birth_events = jnp.column_stack((lb_s, jnp.ones_like(lb_s, dtype=int)))
    death_events = jnp.column_stack((ll_s, -jnp.ones_like(ll_s, dtype=int)))
    combined = jnp.concatenate([birth_events, death_events], axis=0)
    pad_c = jnp.concatenate([pad_s, pad_s])
    logL_col = combined[:, 0]
    n_col = combined[:, 1]
    not_nan_sort_key = ~jnp.isnan(logL_col)
    sorted_indices = jnp.lexsort((n_col, logL_col, not_nan_sort_key, pad_c))
    sorted_n_col = n_col[sorted_indices]
    cumsum = jnp.cumsum(sorted_n_col)
    cumsum = jnp.maximum(cumsum, 0)
    death_mask_sorted = (sorted_n_col == -1) & ~pad_c[sorted_indices]
    pos = jnp.nonzero(death_mask_sorted, size=c, fill_value=0)[0]
    num_live = jnp.where(idx < n, cumsum[pos] + 1, 1.0)
    # logX (continued)
    t = r / num_live[:, jnp.newaxis]
    logX = jnp.cumsum(t, axis=0)
    logXp = jnp.concatenate([jnp.zeros((1, logX.shape[1])), logX[:-1]], axis=0)
    logXm = jnp.concatenate([logX[1:], jnp.full((1, logX.shape[1]), -jnp.inf)], axis=0)
    logXm = jnp.where((idx >= n - 1)[:, None], -jnp.inf, logXm)
    log_diff = logXm - logXp
    logdX = log1mexp(log_diff) + logXp - jnp.log(2)
    log_w = logdX + 1.0 * ll_s[..., jnp.newaxis]
    return log_w[unsort_indices]


def log_weights_fixed(rng_key, logl, logl_birth, shape=100):
    """= np.asarray(blackjax.ns.utils.log_weights(rng_key, final, shape)) for the finalised
    particles' log L and birth log L (numpy, N rows): (N, shape). Compiled once per padded
    capacity (_capacity), not once per N."""
    logl = np.asarray(logl, np.float64)
    logl_birth = np.asarray(logl_birth, np.float64)
    n = logl.size
    c = _capacity(n)
    ll = np.concatenate([logl, np.full(c - n, np.inf)])
    lb = np.concatenate([logl_birth, np.full(c - n, np.inf)])
    out = _log_weights_padded(rng_key, jnp.asarray(ll), jnp.asarray(lb), np.int64(n), shape=shape)
    return np.asarray(out)[:n]


def finalise_np(state, dead):
    """blackjax.ns.utils.finalise(state, dead, update_info=False), in numpy (the same values;
    no compile per number of iterations): (position, loglikelihood, loglikelihood_birth)."""
    parts = [d.particles for d in dead] + [state.particles]
    pos = np.concatenate([np.asarray(p.position) for p in parts])
    ll = np.concatenate([np.asarray(p.loglikelihood) for p in parts])
    lb = np.concatenate([np.asarray(p.loglikelihood_birth) for p in parts])
    return pos, ll, lb


def logsumexp_np(a, axis=0):
    """jax.scipy.special.logsumexp in numpy (max-shifted; all -inf -> -inf)."""
    a = np.asarray(a, np.float64)
    amax = np.max(a, axis=axis, keepdims=True)
    amax = np.where(np.isfinite(amax), amax, 0.0)
    with np.errstate(divide="ignore"):
        out = np.log(np.sum(np.exp(a - amax), axis=axis, keepdims=True)) + amax
    return np.squeeze(out, axis=axis)


def split_keys(key, n):
    """jax.random.split(key, n), compiled once per padded capacity (threefry_partitionable:
    the first n keys of a longer split are the same keys)."""
    return np.asarray(jax.random.split(key, _capacity(n)))[:n]


# ------------------------------------------------------------------ the prior side of a galaxy
#: FitModel attributes that are this galaxy's photometry (in PhotArgs), the emulator (fingerprinted
#: by md5 / bands / dtype below), the prior config (its numbers are in the model's tables, its
#: sha256 in the engine key) or the numpy reference transform (a function; not read by JAX)
_PHOT_ATTRS = {"valid", "f_obs", "e_obs", "mu", "_fv", "_var_obs"}
_NOT_FINGERPRINTED = _PHOT_ATTRS | {"emu", "nss_prior_config", "_prior_transform_block"}


class FingerprintError(TypeError):
    pass


def _feed(h, obj, seen):
    t = type(obj)
    if obj is None or isinstance(obj, (bool, int, float, complex, str, bytes, np.generic)):
        h.update(f"{t.__name__}:{obj!r};".encode())
        return
    if isinstance(obj, (np.ndarray, jax.Array)):
        a = np.ascontiguousarray(np.asarray(obj))
        h.update(f"nd:{a.dtype.str}:{a.shape};".encode())
        h.update(a.tobytes())
        return
    if id(obj) in seen:
        h.update(b"<seen>;")
        return
    seen[id(obj)] = obj                  # kept alive, so its id is not reused while hashing
    if isinstance(obj, dict):
        h.update(f"dict:{len(obj)}{{".encode())
        for k in sorted(obj, key=repr):
            _feed(h, k, seen)
            _feed(h, obj[k], seen)
        h.update(b"};")
    elif isinstance(obj, (list, tuple, set, frozenset)):
        items = sorted(obj, key=repr) if isinstance(obj, (set, frozenset)) else obj
        h.update(f"{t.__name__}:{len(obj)}[".encode())
        for v in items:
            _feed(h, v, seen)
        h.update(b"];")
    elif callable(obj) and not hasattr(obj, "__dict__"):
        h.update(f"callable:{getattr(obj, '__qualname__', t.__name__)};".encode())
    elif dataclasses.is_dataclass(obj):
        h.update(f"dc:{t.__qualname__}{{".encode())
        for f in dataclasses.fields(obj):
            _feed(h, f.name, seen)
            _feed(h, getattr(obj, f.name), seen)
        h.update(b"};")
    elif callable(obj) and t.__name__ in ("function", "method", "builtin_function_or_method"):
        h.update(f"fn:{getattr(obj, '__qualname__', '?')};".encode())
    elif hasattr(obj, "__dict__") or _slots(t):
        # instance attributes, including __slots__ ones (scipy's CubicSpline keeps x, c there)
        state = dict(vars(obj)) if hasattr(obj, "__dict__") else {}
        for k in _slots(t):
            if hasattr(obj, k) and k not in state:
                state[k] = getattr(obj, k)
        h.update(f"obj:{t.__module__}.{t.__qualname__}{{".encode())
        _feed(h, state, seen)
        h.update(b"};")
    else:
        raise FingerprintError(f"cannot fingerprint a {t.__qualname__}")


def _slots(t):
    out = []
    for k in t.__mro__:
        sl = getattr(k, "__slots__", ())
        out += [sl] if isinstance(sl, str) else list(sl)
    return [k for k in out if k not in ("__dict__", "__weakref__")]


def model_dust_cap_or_none(model, dust_cap=None):
    from mass_marginal import model_dust_cap
    return model_dust_cap(model, dust_cap)


def prior_fingerprint(model, mass_coord, dust_cap=None, emu_dtype=None):
    """sha256 of everything about a built FitModel that the compiled functions read, except the
    photometry: every attribute of the model (tables of the z, mass, metallicity and SFH priors,
    bounds, fixed values, free list, NSS prior overrides, nzsfh and likelihood settings, band
    list, emulator sigma per band) other than its photometry (_PHOT_ATTRS); the emulator's md5,
    bands, inputs, limits and dtype; the A_V cap applied; the mass coordinate; the network dtype."""
    h = hashlib.sha256()
    seen = {}
    _feed(h, {k: v for k, v in vars(model).items() if k not in _NOT_FINGERPRINTED}, seen)
    emu = model.emu
    _feed(h, {"emu_md5": emu.md5, "emu_bands": list(emu.bands),
              "emu_parameters": list(emu.parameters), "emu_limits": np.asarray(emu.limits),
              "emu_np_dtype": np.dtype(emu.dtype).str}, seen)
    _feed(h, {"dust_cap": model_dust_cap_or_none(model, dust_cap), "mass_coord": mass_coord,
              "emu_dtype": emu_dtype or os.environ.get("NSS_EMU_DTYPE") or "float64"}, seen)
    return h.hexdigest()


def check_threefry_partitionable():
    """log_weights_fixed and split_keys equal blackjax's log_weights and jax.random.split
    (draws from a longer padded array, first n kept) only with jax_threefry_partitionable."""
    if not jax.config.jax_threefry_partitionable:
        raise RuntimeError("fit_engine needs jax_threefry_partitionable = True (JAX's default "
                           "from 0.5; it is off here, e.g. JAX_THREEFRY_PARTITIONABLE=0): with it "
                           "off, the padded log weights and key splits would not equal "
                           "blackjax's / jax.random.split's")


def z_per_galaxy(model):
    """True if the prior file fixes zred per galaxy (zred = { fixed = "catalog" }): every galaxy
    then has its own prior, its own engine, and a prior-draw cache could never be hit."""
    cfg = getattr(model, "nss_prior_config", None)
    src = getattr(cfg, "source", None) or cfg
    return src is not None and getattr(src, "z_kind", None) == "catalog"


def engine_key(model, mass_coord, n_live, num_delete, num_inner_steps, prior_batch, emu_dtype=None,
               strategy="blackjax"):
    """What an engine is looked up by (the fingerprint must match too). The update strategy is
    the last element (key[10]), so an engine is never reused across strategies."""
    return (tuple(model.bands), getattr(model, "nss_prior_sha256", None), model.emu.md5,
            mass_coord, "tabulated" if hasattr(model.mprior, "cum_table") else "exact",
            int(n_live), int(num_delete), int(num_inner_steps), int(prior_batch),
            emu_dtype or os.environ.get("NSS_EMU_DTYPE") or "float64",
            str(strategy))


# ------------------------------------------------------------------ the engine
class Engine:
    """The compiled functions of one (band list, prior, settings), each taking PhotArgs."""

    def __init__(self, model, mass_coord, n_live, num_delete, num_inner_steps, prior_batch,
                 dust_cap=None, key=None, fingerprint=None, strategy="blackjax"):
        check_threefry_partitionable()
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown update strategy {strategy!r}; one of {STRATEGIES}")
        self.strategy = strategy
        t0 = time.time()
        c0 = COMPILES.snapshot()
        self.key, self.fingerprint = key, fingerprint
        self.cache_ok = not z_per_galaxy(model)   # no prior-draw cache for a per-galaxy z
        self.mass_coord = mass_coord
        self.n_live, self.num_delete = int(n_live), int(num_delete)
        self.num_inner_steps, self.prior_batch = int(num_inner_steps), int(prior_batch)
        self.n_bands = len(model.bands)
        if mass_coord == "marginal":
            from mass_marginal import MassMarginal
            self.mm = MassMarginal(model, dust_cap=dust_cap)
            self.ll = self.mm.ll
            self.d, self.d_u = self.mm.n_dim, model.n_dim
            self._logprior = self.mm.logprior
            self._loglike_p = self.mm.loglike_p
        elif mass_coord == "cdf":
            self.mm = None
            self.ll = JaxLogLike(model)
            self.d = self.d_u = model.n_dim
            self._logprior = cube_logprior
            self._loglike_p = self.ll.loglike_p
        else:
            raise ValueError(f"unknown mass coordinate {mass_coord!r}")
        self.emu_dtype = getattr(self.ll, "emu_dtype", "float64")
        self._c = {}                       # name -> compiled function
        self.compile_s = 0.0               # every compile of this engine (once per process)
        self.build_s = time.time() - t0    # MassMarginal / JaxLogLike construction (tables)
        self.build_compiles = COMPILES.snapshot()[0] - c0[0]
        self.n_fits = 0
        self._fcache = None                # (cache key, [f per batch]) for the prior start:
                                           # at most one (a miss frees the old one first)

    # -- compiling -----------------------------------------------------------------------
    def _compiled(self, name, make, *args):
        """The compiled function `name`, lowered and compiled on first use with args."""
        f = self._c.get(name)
        if f is None:
            t0 = time.time()
            f = jax.jit(make()).lower(*args).compile()
            self._c[name] = f
            self.compile_s += time.time() - t0
        return f

    def _algo(self, phot):
        return nss_algorithm(self._logprior, partial(self._loglike_p, phot=phot),
                             self.num_inner_steps, self.num_delete, strategy=self.strategy)

    def init(self, live0, phot):
        f = self._compiled("init", lambda: lambda lv, ph: self._algo(ph).init(lv), live0, phot)
        return f(live0, phot)

    def step_fn(self, key, state, phot):
        """The compiled step (compiling it on first use with this state's shapes)."""
        return self._compiled("step", lambda: lambda k, s, ph: self._algo(ph).step(k, s),
                              key, state, phot)

    def _u_spec(self):
        return jax.ShapeDtypeStruct((self.prior_batch, self.d_u), jnp.float64)

    def xfn(self):
        """u (prior_batch, d_u) -> x (prior_batch, d): MassMarginal._x_from_u."""
        mm = self.mm
        return self._compiled("x_from_u", lambda: jax.vmap(lambda u: mm._x_from_u(u)[0]),
                              self._u_spec())

    def to_x(self, U):
        """Standard-cube draws (n, d_u) -> sampling coordinates (n, d) in numpy, through xfn in
        whole prior batches (the last padded with u = 0.5, dropped)."""
        U = np.asarray(U, np.float64)
        if self.mm is None:
            return U
        out = np.empty((U.shape[0], self.d))
        b = self.prior_batch
        f = self.xfn()
        for i in range(0, U.shape[0], b):
            chunk = U[i:i + b]
            m = chunk.shape[0]
            if m < b:
                chunk = np.concatenate([chunk, np.full((b - m, self.d_u), 0.5)])
            out[i:i + m] = np.asarray(f(jnp.asarray(chunk)))[:m]
        return out

    def prior_evaluator(self, phot, k0, n_total):
        """(batch_eval(b, u) -> log L of prior batch b, compile seconds, info) for the prior
        start of the galaxy of phot. info["cache"]: "hit" (network outputs reused), "miss" (this
        start computes and, if it completes, stores them: call info["commit"]()), or "off" (cdf, or
        a per-galaxy z: nothing stored)."""
        t0 = time.time()
        ph_spec = phot
        info = {"cache": "off", "commit": lambda: None}
        if self.mm is None:
            ll = self.ll
            f = self._compiled("prior_ll", lambda: jax.vmap(ll.loglike_p, in_axes=(0, None)),
                               self._u_spec(), ph_spec)
            return (lambda b, u: f(u, phot)), time.time() - t0, info
        mm = self.mm
        n_batches = -(-int(n_total) // self.prior_batch)
        ck = (tuple(int(v) for v in np.asarray(k0).ravel()), int(n_total), self.prior_batch)
        # one function of u per path, as the code before the cache compiled (x, the network and
        # the mass integral fused): "full" -> (log L, network output f) for a miss or no cache,
        # "cached" -> log L from f of the cache (no network)
        def full(u, ph):
            x = mm._x_from_u(u)[0]
            f = mm.features(x)
            return mm.logprior_and_loglike_f(x, f, ph)[1], f

        def cached(u, f, ph):
            return mm.logprior_and_loglike_f(mm._x_from_u(u)[0], f, ph)[1]

        f_spec = jax.ShapeDtypeStruct((self.prior_batch, self.n_bands), jnp.float64)
        # the batch in chunks of PRIOR_CHUNK rows (lax.map), each chunk vectorised: the same
        # numbers, but XLA's fused band sums run ~15% faster on 1000 rows than on 20000
        ch = _chunk(self.prior_batch)
        ll_full = self._compiled(
            "prior_ll_full",
            lambda: lambda u, ph: jax.lax.map(lambda uu: full(uu, ph), u, batch_size=ch),
            self._u_spec(), ph_spec)
        ll_cached = self._compiled(
            "prior_ll_cached",
            lambda: lambda u, f, ph: jax.lax.map(lambda a: cached(a[0], a[1], ph), (u, f),
                                                 batch_size=ch),
            self._u_spec(), f_spec, ph_spec)
        self.xfn()                         # compiled here too (to_x), so no later fit compiles
        compile_s = time.time() - t0
        if self._fcache is not None and self._fcache[0] == ck:
            fs = self._fcache[1]
            info["cache"] = "hit"
            return (lambda b, u: ll_cached(u, fs[b], phot)), compile_s, info
        if not self.cache_ok:
            return (lambda b, u: ll_full(u, phot)[0]), compile_s, info
        self.free_cache()                  # one cache: the old one goes before a new one fills
        new = []

        def ev(b, u):
            lb, f = ll_full(u, phot)
            if b == len(new):
                new.append(f)
            return lb

        def commit():
            if len(new) == n_batches:
                self._fcache = (ck, new)
        info.update(cache="miss", commit=commit)
        return ev, compile_s, info

    def free_cache(self):
        """Drop the prior-draw cache and return its memory (malloc_tools.release_free_memory)."""
        if self._fcache is not None:
            self._fcache = None
            gc.collect()
            release_free_memory()

    def cache_mb(self):
        if self._fcache is None:
            return 0.0
        return sum(int(np.prod(f.shape)) * f.dtype.itemsize for f in self._fcache[1]) / 2 ** 20

    def mass_draws(self, x, seed, phot):
        """One logmass draw per row of x (MassMarginal.sample_logmass), keys as before:
        split(fold_in(PRNGKey(seed), 7), N); chunks of CHUNK rows, the last one padded."""
        mm = self.mm
        x = np.asarray(x, np.float64)
        n = x.shape[0]
        keys = split_keys(jax.random.fold_in(jax.random.PRNGKey(seed), 7), n)
        k_spec = jax.ShapeDtypeStruct((CHUNK,) + keys.shape[1:], keys.dtype)
        x_spec = jax.ShapeDtypeStruct((CHUNK, self.d), jnp.float64)
        draw = self._compiled("mass_draw", lambda: jax.vmap(mm.sample_logmass_p, in_axes=(0, 0, None)),
                              k_spec, x_spec, phot)
        out = np.empty(n)
        for i in range(0, n, CHUNK):
            xs, ks = _pad_rows(x[i:i + CHUNK]), _pad_rows(keys[i:i + CHUNK])
            m = min(CHUNK, n - i)
            out[i:i + m] = np.asarray(draw(jnp.asarray(ks), jnp.asarray(xs), phot))[:m]
        return out

    def theta(self, x, m):
        """MassMarginal.theta for every row, in chunks of CHUNK rows (the last one padded)."""
        mm = self.mm
        x = np.asarray(x, np.float64)
        m = np.asarray(m, np.float64)
        th = self._compiled("theta", lambda: jax.vmap(mm.theta),
                            jax.ShapeDtypeStruct((CHUNK, self.d), jnp.float64),
                            jax.ShapeDtypeStruct((CHUNK,), jnp.float64))
        out = np.empty((x.shape[0], mm.n_full))
        for i in range(0, x.shape[0], CHUNK):
            k = min(CHUNK, x.shape[0] - i)
            out[i:i + k] = np.asarray(th(jnp.asarray(_pad_rows(x[i:i + CHUNK])),
                                         jnp.asarray(_pad_rows(m[i:i + CHUNK]))))[:k]
        return out

    def sampler(self, phot):
        return EngineSampler(self, phot)


def _chunk(n, target=None):
    """The largest divisor of n that is <= PRIOR_CHUNK (lax.map's batch_size)."""
    target = PRIOR_CHUNK if target is None else target
    return max(c for c in range(1, min(n, target) + 1) if n % c == 0)


def _pad_rows(a, n=CHUNK):
    """a with its last row repeated up to n rows (pad rows are computed and dropped)."""
    a = np.asarray(a)
    if a.shape[0] == n:
        return a
    return np.concatenate([a, np.repeat(a[-1:], n - a.shape[0], axis=0)])


class EngineSampler:
    """What nss_jax's loop drives, for one galaxy (phot) on an engine."""

    def __init__(self, engine, phot):
        self.e, self.phot = engine, phot
        self.d, self.d_u = engine.d, engine.d_u
        self.other = engine.mm is not None
        self.cache_info = {"cache": "off"}

    def prior_evaluator(self, k0, n_total, batch):
        if batch != self.e.prior_batch:
            raise ValueError(f"engine compiled for prior batch {self.e.prior_batch}, not {batch}")
        ev, cs, info = self.e.prior_evaluator(self.phot, k0, n_total)
        self.cache_info = info
        return ev, cs

    def prior_done(self):
        self.cache_info.get("commit", lambda: None)()

    def to_x(self, U):
        return self.e.to_x(U)

    def init(self, live0):
        return self.e.init(live0, self.phot)

    def compile_step(self, key, state):
        f = self.e.step_fn(key, state, self.phot)
        ph = self.phot
        return lambda k, s: f(k, s, ph)


class EngineRegistry:
    """The engines of this process (at most max_engines, least recently used dropped)."""

    def __init__(self, max_engines=MAX_ENGINES):
        self.max_engines = int(max_engines)
        self._d = collections.OrderedDict()
        self.n_built = 0

    def get(self, model, mass_coord, n_live, num_delete, num_inner_steps, prior_batch,
            dust_cap=None, strategy="blackjax"):
        """-> (engine, how): how is "reused", "new" or "new (prior fingerprint differs ...)".
        strategy: nss_algorithm's update strategy (part of the key: never reused across)."""
        if strategy not in STRATEGIES:             # before any engine is dropped
            raise ValueError(f"unknown update strategy {strategy!r}; one of {STRATEGIES}")
        key = engine_key(model, mass_coord, n_live, num_delete, num_inner_steps, prior_batch,
                         strategy=strategy)
        fp = prior_fingerprint(model, mass_coord, dust_cap)
        k = (key, fp)
        if k in self._d:
            self._d.move_to_end(k)
            return self._d[k], "reused"
        how = "new"
        if any(kk[0] == key for kk in self._d):
            how = "new (same key, prior fingerprint differs from the cached engine's)"
        while len(self._d) >= self.max_engines:    # drop the old engine (and its cache) first
            self._drop_oldest()
        eng = Engine(model, mass_coord, n_live, num_delete, num_inner_steps, prior_batch,
                     dust_cap=dust_cap, key=key, fingerprint=fp, strategy=strategy)
        self._d[k] = eng
        self.n_built += 1
        return eng, how

    def _drop_oldest(self):
        _, eng = self._d.popitem(last=False)
        eng.free_cache()
        eng._c.clear()
        del eng
        gc.collect()
        release_free_memory()

    def __len__(self):
        return len(self._d)

    def clear(self):
        while self._d:
            self._drop_oldest()


ENGINES = EngineRegistry()


class EmulatorCache:
    """Loaded PhotEmulators by band list (at most max_n), for nss_efsps.build(emu=...)."""

    def __init__(self, max_n=MAX_ENGINES):
        self.max_n = max_n
        self._d = collections.OrderedDict()

    def get(self, bands):
        k = tuple(bands)
        if k in self._d:
            self._d.move_to_end(k)
            return self._d[k]
        return None

    def put(self, emu):
        k = tuple(emu.bands)
        self._d[k] = emu
        self._d.move_to_end(k)
        while len(self._d) > self.max_n:
            self._d.popitem(last=False)


EMULATORS = EmulatorCache()


# ------------------------------------------------------------------ peak memory per fit
class PeakMemory:
    """Peak memory of this process during one fit. Linux: VmHWM (peak resident set), reset at
    start() by writing 5 to /proc/self/clear_refs. macOS: phys_footprint (never RSS, which keeps
    freed pages), the kernel's interval peak, reset at start() (proc_reset_footprint_interval);
    if the reset is unavailable, the lifetime peak (not per fit). peak_mb() -> (MB, how)."""

    def __init__(self):
        self.how = None
        self._lp = None
        if sys.platform == "darwin":
            try:
                self._lp = ctypes.CDLL("/usr/lib/libproc.dylib")
            except OSError:
                self._lp = None

    def _rusage(self):
        class _RU(ctypes.Structure):
            _fields_ = [("uuid", ctypes.c_uint8 * 16), ("v", ctypes.c_uint64 * 40)]
        r = _RU()
        if self._lp.proc_pid_rusage(os.getpid(), 4, ctypes.byref(r)) != 0:
            raise OSError("proc_pid_rusage failed")
        # rusage_info_v4: v[7] ri_phys_footprint, v[28] ri_lifetime_max_phys_footprint,
        # v[33] ri_interval_max_phys_footprint
        return r.v[7], r.v[28], r.v[33]

    def start(self):
        if sys.platform.startswith("linux"):
            try:
                with open("/proc/self/clear_refs", "w") as fh:
                    fh.write("5")
                self.how = "VmHWM (peak resident set), reset per fit via /proc/self/clear_refs"
            except OSError:
                self.how = "VmHWM (peak resident set) since the process started (reset failed)"
        elif self._lp is not None:
            try:
                if self._lp.proc_reset_footprint_interval(os.getpid()) != 0:
                    raise OSError
                self.how = "phys_footprint peak this fit (macOS interval peak, reset per fit)"
            except (OSError, AttributeError):
                self.how = "phys_footprint lifetime peak of the process (macOS; not per fit)"
        else:
            self.how = "unavailable"

    def peak_mb(self):
        if self.how is None:
            self.start()
        try:
            if sys.platform.startswith("linux"):
                with open("/proc/self/status") as fh:
                    for line in fh:
                        if line.startswith("VmHWM:"):
                            return int(line.split()[1]) / 1024.0, self.how
                return None, "VmHWM not found"
            if self._lp is not None:
                _, life, interval = self._rusage()
                v = interval if "interval" in self.how else life
                return v / 2 ** 20, self.how
        except (OSError, ValueError):
            pass
        return None, self.how
