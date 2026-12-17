"""The run driver: one command to set up, submit, check and collect a production run.

    nss-run init my_config.toml          make the run folder from the run's config.toml
    nss-run submit RUN_DIR               submit what is missing (safe to run again at any time)
    nss-run status RUN_DIR               one line per array element, totals, failures
    nss-run collect RUN_DIR              the release catalogue of each field (make_catalog.py)
    nss-run reweight RUN_DIR --prior F   re-weight the stored posteriors to another prior
    nss-run qa RUN_DIR                   a short report of what the run holds

(`python -m minerva_nss.production_run.nss_run ...` is the same command.) Run it from the code
the jobs run (code_folder in config.toml: the bundle on Blanca), on the login node; `collect`
and `reweight` take an hour or more on a full field, so they run in a job (blanca/README.md).

What a person edits: config.toml (one per run; config_example.toml at the top of the
repository is the template) and the prior file it names. `init` writes the run folder
RESULTS_ROOT/RUN/:
  config.toml            a copy of the file given to init, written last: init finished
  task_list.txt          one line per fit, CATALOG ID PRIOR SEED (the catalogue's use_phot = 1
                         galaxies, in catalogue order)
  config_used.json       the run config (run_config.py): what every fit is checked against
  fits_per_element.txt   fits per array element, set once: element i fits task-list lines
                         [n i + 1, n (i + 1)], and its shard is named after those lines, so the
                         number never changes within a run
and the jobs and the driver add shards/ (the results), .state/ (locks, failure counts),
logs/ (the jobs' .out and .err), submitted_jobs.json, catalog/, reweight/ and qa_report.txt.
Nothing in the run folder is edited by hand; a changed config.toml needs a new run name.

submit works out from the shards which elements still have work (a fit to fit, postprocess or
give spectra, or a damaged or missing shard) and submits only those, as one job array of
blanca/tasklist_layout.sbatch named nss_<RUN>, at most MAX_CORES cores at once. It refuses while
any job of the run is queued or running (by its name, by the job ids it recorded, or as a lock
holder), and while the run is refused under its config (status lists why). Fits given up after
3 failures stay given up unless --retry-given-up.

Exit status: 0 done (status: every fit finished); 1 refused or failed (the reason is printed);
2 a usage error; status: 10 work left, 11 nothing left to run but fits given up, refused or a
damaged shard.
"""
import argparse
import getpass
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time

from minerva_nss.production_run import pipeline_status as PS
from minerva_nss.production_run import run_config as RC
from minerva_nss.production_run import shards as SH
from minerva_nss.provenance import utc_now, write_json_atomic
from minerva_nss.utils import (BAND_SET_NAMES, PRIOR_FILES_DIR, ROOT_DIR, prior_file_name,
                               prior_name, write_atomic)

#: array elements of a run, at most: CURC's limit of one job array (Blanca refuses an array of
#: 2,000 elements, although its MaxArraySize is 4,000,001)
MAX_ARRAY_ELEMENTS = 1000
#: the fewest fits per element: below it an element spends too much of its time starting up
MIN_FITS_PER_ELEMENT = 200
#: cores one user may hold at once on Blanca's preemptable partition
MAX_CORES = 2000
#: Blanca's mean cost of one fit in the production layout (whole runs, mixed CPU types)
CORE_MIN_PER_FIT = 4.9
#: failures of one stage before the job gives a fit up (the job script's MAX_FAILS)
MAX_FAILS = 3
#: the job script, relative to the code folder
JOB_SCRIPT = os.path.join("blanca", "tasklist_layout.sbatch")
#: lines shown per kind of problem
SHOW = 20

CONFIG_COPY, TASKLIST, CONFIG_USED, FITS_PER_ELEMENT = (
    "config.toml", "task_list.txt", PS.CONFIG_USED_NAME, "fits_per_element.txt")
SUBMITTED, LOGS, QA_REPORT = "submitted_jobs.json", "logs", "qa_report.txt"

#: the job script's exit codes (blanca/tasklist_layout.sbatch, "Exit status")
EXIT_MEANINGS = {
    0: "done", 1: "setup missing before any work", 3: "done except fits given up",
    4: "fits done, spectra setup missing", 5: "work left, not requeued: submit again",
    6: "circuit breaker tripped twice: node or setup problem", 7: "duplicate: another job held the lock",
    8: "pipeline_status failed (a bug or a broken environment)",
    9: "refused before any work (task list, prior file, config or overlap)"}

EXIT_OK, EXIT_REFUSED, EXIT_USAGE, EXIT_WORK_LEFT, EXIT_PROBLEMS = 0, 1, 2, 10, 11


class DriverError(Exception):
    """A refusal: the message says why and what to do."""


# ------------------------------------------------------------------ config.toml
REQUIRED = ("run", "catalog", "band_set", "priors", "results_root", "code_folder")
OPTIONAL = {"seed": int, "limit": int, "ids_file": str}
SPOT_REQUIRED = ("spot_check_of", "code_folder")
SPOT_OPTIONAL = {"run": str}
SPOT_SAMPLER = ("num_inner_steps",)
SAMPLER = "sampler"
RUN_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def _line_of(text, key):
    """The line number of `key = ...` in a TOML text (for messages), or '?'."""
    for n, l in enumerate(text.splitlines(), 1):
        if re.match(rf"^\s*{re.escape(key)}\s*=", l) or re.match(rf"^\s*\[\s*{re.escape(key)}\s*\]", l):
            return n
    return "?"


def expand(value, what):
    """A path from config.toml with $USER (any environment variable) and ~ expanded."""
    out = os.path.expanduser(os.path.expandvars(value))
    if "$" in out:
        raise DriverError(f"{what} = {value!r}: an environment variable that is not set")
    return out


def read_config(path):
    """config.toml as a dict, checked: every key known and of the right kind (the message names
    the line), the required keys there, paths expanded and made absolute (relative ones are
    relative to code_folder). A spot check (spot_check_of) takes everything else from its main
    run."""
    import tomllib
    try:
        text = open(path, encoding="utf-8").read()
    except OSError as e:
        raise DriverError(f"cannot read {path}: {e}")
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise DriverError(f"{path}: not valid TOML: {e}")
    spot = "spot_check_of" in raw
    required = SPOT_REQUIRED if spot else REQUIRED
    optional = SPOT_OPTIONAL if spot else OPTIONAL
    sampler_keys = SPOT_SAMPLER if spot else RC.SAMPLER_KEYS + ("network_precision",)
    problems = []
    for k, v in raw.items():
        if k == SAMPLER and isinstance(v, dict):
            for sk in v:
                if sk not in sampler_keys:
                    problems.append(f"line {_line_of(text, sk)}: [{SAMPLER}] {sk} is not a setting "
                                    + ("a spot check may change" if spot else "of the sampler")
                                    + f" (known: {', '.join(sampler_keys)})")
        elif k not in required and k not in optional:
            problems.append(f"line {_line_of(text, k)}: unknown key {k!r}"
                            + (" (a spot check takes it from its main run)" if spot and k in REQUIRED + tuple(OPTIONAL) else ""))
        elif k in optional and not isinstance(v, optional[k]) or k in required and not isinstance(v, str):
            want = optional.get(k, str).__name__
            problems.append(f"line {_line_of(text, k)}: {k} must be {'a number' if want == 'int' else 'text'}, not {v!r}")
    for k in required:
        if k not in raw:
            problems.append(f"{k} is missing")
    if problems:
        raise DriverError(f"{path}:\n  " + "\n  ".join(problems))
    c = dict(raw)
    c["code_folder"] = os.path.abspath(expand(c["code_folder"], "code_folder"))

    def path_key(k):
        p = expand(c[k], k)
        c[k] = p if os.path.isabs(p) else os.path.join(c["code_folder"], p)
    for k in ("catalog", "priors", "results_root", "ids_file", "spot_check_of"):
        if k in c:
            path_key(k)
    if "run" in c and not RUN_NAME_RE.match(c["run"]):
        raise DriverError(f"{path} line {_line_of(text, 'run')}: run = {c['run']!r}: letters, digits, "
                          "_ . - only")
    if not spot:
        if c["band_set"] not in BAND_SET_NAMES:
            raise DriverError(f"{path} line {_line_of(text, 'band_set')}: band_set = {c['band_set']!r}: "
                              f"one of {', '.join(BAND_SET_NAMES)}")
        if "limit" in c and "ids_file" in c:
            raise DriverError(f"{path}: give limit or ids_file, not both")
        if "limit" in c and c["limit"] < 1:
            raise DriverError(f"{path} line {_line_of(text, 'limit')}: limit must be at least 1")
    c.setdefault("seed", 0)
    c[SAMPLER] = dict(raw.get(SAMPLER) or {})
    return c


def check_code_folder(c):
    """The driver must be the code the jobs run: the config records this code's commit."""
    if os.path.realpath(c["code_folder"]) != os.path.realpath(ROOT_DIR):
        raise DriverError(f"code_folder {c['code_folder']} is not the code this command runs from "
                          f"({ROOT_DIR}): run nss-run from the code folder the jobs will use")


def prior_of(c):
    """The prior's name (a task list's PRIOR) from the prior file's path, which must be in the
    code folder's minerva_nss/prior_files/ (a fit finds its prior file there by name)."""
    name = prior_name(c["priors"])
    want = os.path.join(PRIOR_FILES_DIR, prior_file_name(name))
    if os.path.realpath(c["priors"]) != os.path.realpath(want):
        raise DriverError(f"priors = {c['priors']}: a prior file must be "
                          f"minerva_nss/prior_files/priors_<name>.toml in the code folder "
                          f"(a fit finds it there by name); copy it there under a new name")
    if not os.path.exists(want):
        raise DriverError(f"priors = {c['priors']}: no such file")
    return name


def same_config(a, b):
    """The keys whose values differ between two read configs ([] if the same run)."""
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


# ------------------------------------------------------------------ the run folder
class RunFolder:
    """A run folder made by init: its config, task list and fits per element."""

    def __init__(self, path):
        self.path = os.path.abspath(path.rstrip("/"))
        if not os.path.exists(self.p(CONFIG_COPY)):
            raise DriverError(f"{self.path} is not a run folder made by `nss-run init` (no "
                              f"{CONFIG_COPY}; an interrupted init: run it again)")
        self.config_path = self.p(CONFIG_USED)
        try:
            self.conf = RC.load(self.config_path)
        except RC.ConfigError as e:
            raise DriverError(str(e))
        d = self.conf["defines"]
        self.run, self.results_root = d["run"], d["results_root"]
        self.toml = read_config(self.p(CONFIG_COPY))
        self.code_folder = self.toml["code_folder"]
        self.tasklist = self.p(TASKLIST)
        self.spectra = bool(d["products"]["spectra"])
        try:
            self.chunk = int(open(self.p(FITS_PER_ELEMENT)).read().split()[0])
        except (OSError, ValueError, IndexError) as e:
            raise DriverError(f"{self.p(FITS_PER_ELEMENT)} unreadable ({e}): the run folder is damaged")
        if os.path.realpath(os.path.join(self.results_root, self.run)) != os.path.realpath(self.path):
            raise DriverError(f"{self.path} holds the config of run {self.run} under {self.results_root}: "
                              "a run folder cannot be moved or renamed")
        self.job_name = f"nss_{self.run}"

    def p(self, *parts):
        return os.path.join(self.path, *parts)

    def submissions(self):
        try:
            return json.load(open(self.p(SUBMITTED))).get("submissions", [])
        except FileNotFoundError:
            return []
        except (OSError, ValueError) as e:
            raise DriverError(f"{self.p(SUBMITTED)} unreadable: {e}")

    def status_run(self, verify=False):
        """pipeline_status's view of the whole run (every shard index read)."""
        try:
            return PS.Run(self.code_folder, self.run, self.tasklist, results_root=self.results_root,
                          verify=verify, config=self.config_path)
        except (PS.TaskListError, RC.ConfigError) as e:
            raise DriverError(f"the run cannot be read: {e}")


def fitted_anything(run_dir):
    """Whether a run folder holds any result: a shard, or a fit json in a prior's folder."""
    if SH.list_shards(SH.shard_dir(run_dir)):
        return True
    for d in os.listdir(run_dir):
        p = os.path.join(run_dir, d)
        if not d.startswith(".") and os.path.isdir(p) and d not in (LOGS, "catalog", "reweight", "shards"):
            if any(n.endswith(".json") for n in os.listdir(p)):
                return True
    return False


# ------------------------------------------------------------------ init
def select_galaxies(c):
    """The catalogue's use_phot = 1 ids in catalogue order (ids as the photometry reader
    normalises them), cut to the first `limit` or to the ids of `ids_file`."""
    if not os.path.exists(c["catalog"]):
        raise DriverError(f"catalog = {c['catalog']}: no such file")
    sel, _ = RC.catalog_selection(c["catalog"])
    if any(v is None for v in sel.values()):
        raise DriverError(f"{c['catalog']} has no use_phot column")
    ids = [i for i, v in sel.items() if v == RC.SELECTION["equals"]]
    if "limit" in c:
        ids = ids[:c["limit"]]
    if "ids_file" in c:
        try:
            want = [l.split()[0] for l in open(c["ids_file"]) if l.strip() and not l.startswith("#")]
        except OSError as e:
            raise DriverError(f"ids_file = {c['ids_file']}: {e}")
        norm = RC._id_normaliser()
        want = {norm(i): i for i in want}
        absent = [i for n, i in want.items() if n not in sel]
        outside = [i for n, i in want.items() if n in sel and sel[n] != RC.SELECTION["equals"]]
        if absent or outside:
            raise DriverError(f"ids_file {c['ids_file']}: "
                              + (f"{len(absent)} id(s) not in the catalogue {absent[:SHOW]}; " if absent else "")
                              + (f"{len(outside)} id(s) without use_phot = 1 {outside[:SHOW]}" if outside else ""))
        ids = [i for i in ids if i in want]
    if not ids:
        raise DriverError(f"{c['catalog']}: no galaxy selected")
    return ids


def skip_unchanged_band_set(ids, c):
    """The galaxies to fit, without those whose fit can be reused because their photometry in
    this band set is the same as in an earlier run's. No earlier run is consulted yet: every
    selected galaxy is fitted."""
    return ids


def fits_per_element(n_fits):
    """Fits per array element: at least MIN_FITS_PER_ELEMENT, and enough that the run needs
    at most MAX_ARRAY_ELEMENTS elements."""
    return max(MIN_FITS_PER_ELEMENT, math.ceil(n_fits / MAX_ARRAY_ELEMENTS))


def cmd_init(a):
    c = read_config(a.config)
    check_code_folder(c)
    if "spot_check_of" in c:
        main = RunFolder(c["spot_check_of"])
        run = c.get("run") or f"{main.run}_seed{RC.SPOT_CHECK_SEED}"
        run_dir = os.path.join(main.results_root, run)
    else:
        main = None
        run, run_dir = c["run"], os.path.join(c["results_root"], c["run"])
    copy = os.path.join(run_dir, CONFIG_COPY)
    if os.path.exists(copy):
        old = read_config(copy)
        diff = same_config(old, c)
        if not diff:
            print(f"the run {run_dir} already exists with this config: nothing changed")
            print(f"next: nss-run submit {run_dir}")
            return EXIT_OK
        if not a.replace:
            raise DriverError(f"the run {run_dir} exists with another config (differs in: "
                              f"{', '.join(diff)}): a changed setting needs a new run name "
                              "(--replace starts this run over, only while nothing is fitted)")
        if fitted_anything(run_dir):
            raise DriverError(f"--replace: the run {run_dir} already has results; give the run a new "
                              "name (or delete the run folder yourself)")
        queued = queued_jobs(RunFolder(run_dir))
        if queued:
            raise DriverError(f"--replace: the run has jobs queued ({', '.join(queued[:5])})")
        shutil.rmtree(run_dir)
        print(f"--replace: removed {run_dir} (nothing was fitted)")
    os.makedirs(run_dir, exist_ok=True)
    tl = os.path.join(run_dir, TASKLIST)
    command = "nss-run init " + os.path.abspath(a.config)
    try:
        if main is not None:
            sampler = c[SAMPLER]
            conf = RC.build_spot_check(main.conf, tl, base=c["code_folder"],
                                       num_inner_steps=sampler.get("num_inner_steps"), run=run,
                                       allow_dirty=a.allow_dirty, command=command)
            n = conf["defines"]["tasklist"]["lines"]
        else:
            prior = prior_of(c)
            ids = skip_unchanged_band_set(select_galaxies(c), c)
            cat = (os.path.relpath(c["catalog"], c["code_folder"])
                   if os.path.realpath(c["catalog"]).startswith(os.path.realpath(c["code_folder"]) + os.sep)
                   else c["catalog"])
            write_atomic(tl, "".join(f"{cat} {i} {prior} {c['seed']}\n" for i in ids))
            conf = RC.build_config(tl, c["band_set"], c["results_root"], run=run, base=c["code_folder"],
                                   sampler=c[SAMPLER] or None, seed=c["seed"],
                                   allow_dirty=a.allow_dirty, command=command)
            n = len(ids)
    except RC.ConfigError as e:
        raise DriverError(f"the run config cannot be written: {e}")
    chunk = a.fits_per_element or fits_per_element(n)
    n_el = math.ceil(n / chunk)
    if n_el > MAX_ARRAY_ELEMENTS:
        raise DriverError(f"{n} fits at {chunk} per element need {n_el} array elements, more than "
                          f"{MAX_ARRAY_ELEMENTS}")
    RC.write_config(conf, os.path.join(run_dir, CONFIG_USED))
    write_atomic(os.path.join(run_dir, FITS_PER_ELEMENT), f"{chunk}\n")
    shutil.copyfile(a.config, copy + ".tmp")
    os.replace(copy + ".tmp", copy)                    # last: init finished
    at_once = min(n_el, MAX_CORES // cores_per_element(c["code_folder"]))
    hours = n * CORE_MIN_PER_FIT / 60
    wall = math.ceil(n_el / at_once) * chunk * CORE_MIN_PER_FIT / (cores_per_element(c["code_folder"]) - 1) / 60
    print(f"run {run}: {n} fits, {chunk} per array element (fixed for the life of the run), "
          f"{n_el} element(s)")
    print(f"  about {hours:,.0f} core-hours ({CORE_MIN_PER_FIT} core-min per fit); with {at_once} "
          f"element(s) at once, about {wall:.1f} h if never preempted")
    print(f"  run folder {run_dir}")
    print(f"next: nss-run submit {run_dir}")
    return EXIT_OK


# ------------------------------------------------------------------ Slurm
def slurm(cmd, timeout=60, tries=3):
    """A Slurm command's stdout; DriverError if it fails every time."""
    last = ""
    for k in range(tries):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except FileNotFoundError:
            raise DriverError(f"no {cmd[0]} on this machine (on Blanca: module load slurm/blanca)")
        except subprocess.TimeoutExpired:
            last = f"no answer within {timeout} s"
        else:
            if r.returncode == 0:
                return r.stdout
            last = (r.stderr or r.stdout).strip()
        if k + 1 < tries:
            time.sleep(2 * (k + 1))
    raise DriverError(f"{' '.join(cmd[:3])} failed: {last}")


def cores_per_element(code_folder):
    """The cores one element holds: the job script's #SBATCH --ntasks."""
    with open(os.path.join(code_folder, JOB_SCRIPT)) as fh:
        for l in fh:
            m = re.match(r"#SBATCH\s+--ntasks=(\d+)", l)
            if m:
                return int(m.group(1))
    raise DriverError(f"{JOB_SCRIPT} has no #SBATCH --ntasks")


def lock_holders(rf):
    """{(job id, <array id>_<task>)} of the element locks in .state/."""
    out = set()
    try:
        names = [n for n in os.listdir(rf.p(".state")) if re.match(r"^lock_\d+-\d+$", n)]
    except FileNotFoundError:
        return out
    for n in names:
        try:
            f = open(rf.p(".state", n)).read().split()
        except OSError:
            continue
        if f:
            out.add((f[0], f[1] if len(f) > 1 else ""))
    return out


def squeue_rows():
    """[(<array id>_<task>, element job id, array id, name, state, time used)] of every job of this user
    still in the queue (pending or running), one line per element."""
    out = slurm(["squeue", "-h", "-r", "-u", os.environ.get("USER") or getpass.getuser(),
                 "-o", "%i|%A|%F|%j|%T|%M"])
    rows = []
    for l in out.splitlines():
        f = [x.strip() for x in l.split("|")]
        if len(f) == 6:
            rows.append(tuple(f))
    return rows


def queued_jobs(rf, rows=None):
    """The run's jobs still in the queue: by its job name, a job id it recorded, or a lock
    holder ([<array id>_<task> state])."""
    rows = squeue_rows() if rows is None else rows
    arrays = {str(s["array_id"]) for s in rf.submissions()}
    holders = lock_holders(rf)
    ids = {h[0] for h in holders} | {h[1] for h in holders if h[1]}
    return [f"{ref} {st}" for ref, jid, arr, name, st, _ in rows
            if name == rf.job_name or arr in arrays or jid in ids or ref in ids]


def max_array_index():
    """The highest array index Slurm accepts (scontrol's MaxArraySize - 1), at most
    MAX_ARRAY_ELEMENTS - 1."""
    try:
        out = slurm(["scontrol", "show", "config"], tries=1)
    except DriverError:
        return MAX_ARRAY_ELEMENTS - 1
    m = re.search(r"MaxArraySize\s*=\s*(\d+)", out)
    return min(MAX_ARRAY_ELEMENTS, int(m.group(1)) if m else MAX_ARRAY_ELEMENTS) - 1


def array_spec(elements):
    """Element indices as Slurm's compact list: 0-5,7,9-12."""
    out, els = [], sorted(elements)
    i = 0
    while i < len(els):
        j = i
        while j + 1 < len(els) and els[j + 1] == els[j] + 1:
            j += 1
        out.append(str(els[i]) if i == j else f"{els[i]}-{els[j]}")
        i = j + 1
    return ",".join(out)


def expand_array_ids(jobid):
    """sacct's JobID of array elements: 123_4 -> [(123, 4)], 123_[0-3,7%95] -> each one."""
    m = re.match(r"^(\d+)_(\d+)$", jobid)
    if m:
        return [(m.group(1), int(m.group(2)))]
    m = re.match(r"^(\d+)_\[([^\]]+)\]$", jobid)
    if not m:
        return []
    out = []
    for part in m.group(2).split("%")[0].split(","):
        a, _, b = part.partition("-")
        if a.isdigit():
            out += [(m.group(1), k) for k in range(int(a), int(b or a) + 1)]
    return out


# ------------------------------------------------------------------ what the run holds
class Survey:
    """Every fit's state, by element; the refusals; the damaged shards."""

    def __init__(self, rf, verify=False, refusals=True):
        t0 = time.time()
        self.rf = rf
        r = rf.status_run(verify)
        self.run = r
        self.refused = PS.config_refusals(r) if refusals else []
        self.n_el = math.ceil(len(r.lines) / rf.chunk)
        self.by_el = [dict() for _ in range(self.n_el)]
        self.fits = {k: [] for k in ("DONE", "FIT", "POST", "SPEC", "BAD_INPUT", "GAVE_UP", "OTHER_CONFIG")}
        self.damaged_files = []
        self.line_no = {}                                   # fit stem -> task-list line
        for k, line in enumerate(r.lines):
            fit = r.classify(line, spectra=rf.spectra, max_fails=MAX_FAILS)
            self.line_no[fit.stem] = k + 1
            self.fits[fit.state].append(fit)
            d = self.by_el[k // rf.chunk]
            d[fit.state] = d.get(fit.state, 0) + 1
            serious = [n for n in fit.notes if "unreadable" in n or "damaged" in n or "differs" in n]
            if serious:
                self.damaged_files.append((fit, serious[0]))
        self.bad_shards = {}                                # element -> [what is wrong]
        self.misaligned = []
        for name, what in r.shard_problems:
            rng = SH.name_range(name)
            if rng and (rng[0] - 1) % rf.chunk == 0 and rng[1] == rng[0] + rf.chunk - 1:
                self.bad_shards.setdefault((rng[0] - 1) // rf.chunk, []).append(what)
            else:
                self.misaligned.append((name, what))
        for name in SH.list_shards(SH.shard_dir(r.res)):
            rng = SH.name_range(name)
            if not ((rng[0] - 1) % rf.chunk == 0 and rng[1] == rng[0] + rf.chunk - 1):
                self.misaligned.append((name, f"lines {rng[0]}-{rng[1]} are not an element of "
                                              f"{rf.chunk} fits"))
        self.seconds = time.time() - t0

    def work_left(self, el, retry_given_up=False):
        d = self.by_el[el]
        return bool(d.get("FIT") or d.get("POST") or d.get("SPEC") or el in self.bad_shards
                    or (retry_given_up and d.get("GAVE_UP")))

    def elements_to_submit(self, retry_given_up=False):
        return [el for el in range(self.n_el) if self.work_left(el, retry_given_up)]

    def blocked(self):
        """Why nothing may be submitted: refusals under the config, OTHER_CONFIG fits, shards
        that are not this run's elements."""
        out = [f"REFUSED (config): {w}" for w in self.refused]
        out += [f"OTHER_CONFIG {' '.join(f.line)}: {f.reason}" for f in self.fits["OTHER_CONFIG"]]
        out += [f"shard {n}: {w} (fits per element changed within the run?)" for n, w in self.misaligned]
        return out


# ------------------------------------------------------------------ submit
def cmd_submit(a):
    rf = RunFolder(a.run_dir)
    queued = queued_jobs(rf)
    if queued:
        raise DriverError(f"the run has {len(queued)} job element(s) queued or running "
                          f"({', '.join(queued[:5])}{' ...' if len(queued) > 5 else ''}): wait for them "
                          f"(nss-run status {rf.path}) or cancel them (scancel -n {rf.job_name})")
    s = Survey(rf)
    blocked = s.blocked()
    if blocked:
        raise DriverError("the run is refused under its config; nothing submitted:\n  "
                          + "\n  ".join(blocked[:SHOW]) + (f"\n  ... and {len(blocked) - SHOW} more"
                                                         if len(blocked) > SHOW else "")
                          + "\nresults under another config: start a new run name, or delete them")
    els = s.elements_to_submit(a.retry_given_up)
    gave_up = len(s.fits["GAVE_UP"])
    if not els:
        print(f"nothing to submit: {len(s.fits['DONE'])} fits done, {len(s.fits['BAD_INPUT'])} bad input"
              + (f", {gave_up} given up (--retry-given-up to try them again)" if gave_up else ""))
        print(f"next: nss-run collect {rf.path}")
        return EXIT_OK
    top = max_array_index()
    if els[-1] > top:
        raise DriverError(f"element {els[-1]} is past the highest array index Slurm takes ({top})")
    cores = cores_per_element(rf.code_folder)
    at_once = max(1, min(MAX_CORES // cores, a.max_at_once or MAX_CORES // cores))
    spec = f"{array_spec(els)}%{at_once}"
    os.makedirs(rf.p(LOGS), exist_ok=True)
    cmd = ["sbatch", "--parsable", f"--array={spec}", f"--job-name={rf.job_name}",
           f"--output={rf.p(LOGS, '%x_%A_%a.out')}", f"--error={rf.p(LOGS, '%x_%A_%a.err')}",
           f"--export=ALL,CONFIG_USED={rf.config_path},CHUNK={rf.chunk},NSS_ROOT={rf.code_folder}",
           os.path.join(rf.code_folder, JOB_SCRIPT)]
    n_fits = sum(sum(v for k, v in s.by_el[e].items() if k in ("FIT", "POST", "SPEC")) for e in els)
    print(f"{len(els)} element(s) with work left ({n_fits} fits to fit, postprocess or give "
          f"spectra), at most {at_once} at once ({at_once * cores} cores)")
    if a.dry_run:
        print("dry run, not submitted:\n  " + " ".join(cmd))
        return EXIT_OK
    retried = retry_given_up(rf, s) if a.retry_given_up else []
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, cwd=os.path.dirname(cmd[-1]),
                             timeout=120)
    except (OSError, subprocess.TimeoutExpired) as e:
        out = None
        err = repr(e)
    if out is None or out.returncode != 0:
        restore_given_up(retried)
        raise DriverError(f"sbatch failed: {err if out is None else (out.stderr or out.stdout).strip()}")
    array_id = out.stdout.strip().split(";")[0]
    subs = rf.submissions()
    subs.append({"array_id": array_id, "elements": els, "at_once": at_once, "utc": utc_now(),
                 "retried_given_up": [os.path.basename(p) for p, _ in retried],
                 "command": " ".join(cmd)})
    write_json_atomic(rf.p(SUBMITTED), {"submissions": subs})
    print(f"submitted job array {array_id}: elements {array_spec(els)}")
    print(f"next: nss-run status {rf.path}")
    return EXIT_OK


def retry_given_up(rf, s):
    """Move the failure counts of the given-up fits aside (kept as <stem>.json.retried_<utc>),
    so the job tries them again; [(old, new)]."""
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    moved = []
    for f in s.fits["GAVE_UP"]:
        src = s.run._state_file(f.stem)
        if os.path.exists(src):
            dst = f"{src}.retried_{stamp}"
            os.replace(src, dst)
            moved.append((src, dst))
    if moved:
        print(f"--retry-given-up: {len(moved)} fit(s) will be tried again (their failure history "
              "is kept in .state/*.retried_*)")
    return moved


def restore_given_up(moved):
    for src, dst in moved:
        os.replace(dst, src)


# ------------------------------------------------------------------ status
def element_jobs(rf, rows):
    """{element: (state, detail, .out path)} from the queue (live) or sacct (ended), for the
    latest submission that holds each element."""
    latest = {}
    for sub in rf.submissions():
        for e in sub["elements"]:
            latest[e] = str(sub["array_id"])
    out = {}
    live = {}
    for ref, jid, arr, name, st, used in rows:
        if arr in set(latest.values()) and "_" in ref:
            live[(arr, int(ref.split("_")[1]))] = (st, used if st == "RUNNING" else "")
    ended = {}
    arrays = sorted(set(latest.values()))
    sacct_note = None
    if arrays:
        try:
            txt = slurm(["sacct", "-n", "-X", "-P", "-j", ",".join(arrays),
                         "-o", "JobID,State,ExitCode,Elapsed"], tries=2)
            for l in txt.splitlines():
                f = l.split("|")
                if len(f) >= 4:
                    for arr, k in expand_array_ids(f[0]):
                        ended[(arr, k)] = (f[1].split()[0], f[2], f[3])
        except DriverError as e:
            sacct_note = str(e)
    for e, arr in latest.items():
        log = rf.p(LOGS, f"{rf.job_name}_{arr}_{e}.out")
        if (arr, e) in live:
            out[e] = (*live[(arr, e)], log)
        elif (arr, e) in ended:
            st, code, elapsed = ended[(arr, e)]
            rc = code.split(":")[0]
            if st not in ("COMPLETED", "FAILED") or not rc.isdigit():
                detail = elapsed                       # cancelled, preempted, timed out, ...
            else:
                meaning = EXIT_MEANINGS.get(int(rc))
                detail = f"exit {rc}" + (f" ({meaning})" if meaning else "") + f", {elapsed}"
            out[e] = (st, detail, log)
        else:
            out[e] = ("?", "not in sacct", log)
    return out, sacct_note


def last_alert(path, size=65536):
    """The last line starting with '!!' in the end of a job's .out, or ''."""
    try:
        with open(path, "rb") as fh:
            fh.seek(max(0, os.path.getsize(path) - size))
            tail = fh.read().decode("utf-8", "replace")
    except OSError:
        return ""
    alerts = [l for l in tail.splitlines() if l.startswith("!!")]
    return alerts[-1][3:].strip()[:120] if alerts else ""


def cmd_status(a):
    rf = RunFolder(a.run_dir)
    s = Survey(rf, verify=a.verify)
    try:
        rows = squeue_rows()
        queue_note = None
    except DriverError as e:
        rows, queue_note = [], str(e)
    jobs, sacct_note = element_jobs(rf, rows)
    queued = queued_jobs(rf, rows) if queue_note is None else []
    print(f"run {rf.run}: {len(s.run.lines)} fits in {s.n_el} array element(s) of {rf.chunk} fits "
          "(fixed for the life of the run)")
    print(f"{'element':>7}  {'lines':>15}  {'done':>5} {'to do':>5} {'given up':>8} {'other':>5}  "
          "job (latest)")
    for e in range(s.n_el):
        d = s.by_el[e]
        done = d.get("DONE", 0) + d.get("BAD_INPUT", 0)
        todo = d.get("FIT", 0) + d.get("POST", 0) + d.get("SPEC", 0)
        st, detail, log = jobs.get(e, ("-", "never submitted", None))
        notes = []
        if e in s.bad_shards:
            notes.append("DAMAGED SHARD: " + "; ".join(s.bad_shards[e]))
        if log and st not in ("PENDING", "COMPLETED"):
            notes.append(last_alert(log))
        extra = "; ".join(x for x in notes if x)
        if a.brief and not todo and not d.get("GAVE_UP") and not d.get("OTHER_CONFIG") and not extra:
            continue
        first = e * rf.chunk + 1
        last = min(first + rf.chunk - 1, len(s.run.lines))
        print(f"{e:>7}  {f'{first}-{last}':>15}  {done:>5} {todo:>5} {d.get('GAVE_UP', 0):>8} "
              f"{d.get('OTHER_CONFIG', 0):>5}  {st} {detail}" + (f"  !! {extra}" if extra else ""))
    print("totals: " + ", ".join(f"{k} {len(v)}" for k, v in s.fits.items()))
    for note in (queue_note, sacct_note):
        if note:
            print(f"  (Slurm: {note})")
    problems = report_problems(s, print)
    work = s.elements_to_submit()
    if queued:
        print(f"{len(queued)} job element(s) queued or running: wait (submit refuses until they end)")
    elif s.blocked():
        print("REFUSED: nothing can be submitted until the problems above are dealt with")
    elif work:
        print(f"next: nss-run submit {rf.path}  ({len(work)} element(s) with work left: {array_spec(work)})")
    elif s.fits["GAVE_UP"]:
        print(f"nothing left to run; {len(s.fits['GAVE_UP'])} fit(s) given up: look at the reasons, "
              f"then nss-run submit {rf.path} --retry-given-up, or collect without them")
    else:
        print(f"every fit finished: nss-run collect {rf.path}")
    print(f"(read in {s.seconds:.1f} s)")
    if queued or work:
        return EXIT_WORK_LEFT
    return EXIT_PROBLEMS if problems else EXIT_OK


def report_problems(s, out):
    """The refusals, damaged shards and files, given-up, bad-input and other-config fits;
    how many kinds of problem there were."""
    kinds = 0

    def section(title, items):
        nonlocal kinds
        if not items:
            return
        kinds += 1
        out(f"{title} ({len(items)}):")
        for x in items[:SHOW]:
            out(f"  {x}")
        if len(items) > SHOW:
            out(f"  ... and {len(items) - SHOW} more")
    section("refused under the run's config", s.refused)
    section("damaged shards (the element repairs them when it runs again)",
            [f"element {e}: {w}" for e, ws in sorted(s.bad_shards.items()) for w in ws])
    section("shards that are not this run's elements", [f"{n}: {w}" for n, w in s.misaligned])
    section("damaged files", [f"{os.path.basename(f.stem)}: {n}" for f, n in s.damaged_files])
    section("given up after failing", [
        f"line {s.line_no[f.stem]} {' '.join(f.line)}: {(s.run.fails(f.stem).get('history') or [''])[-1]}"
        for f in s.fits["GAVE_UP"]])
    section("made under another config (never counted, never refitted)",
            [f"line {s.line_no[f.stem]} {' '.join(f.line)}: {f.reason}" for f in s.fits["OTHER_CONFIG"]])
    if s.fits["BAD_INPUT"]:                       # final, not a problem of the run
        out(f"bad input, final (never retried) ({len(s.fits['BAD_INPUT'])}):")
        for f in s.fits["BAD_INPUT"][:SHOW]:
            out(f"  line {s.line_no[f.stem]} {' '.join(f.line)}: {f.reason}")
    return kinds


# ------------------------------------------------------------------ collect, reweight
def catalog_out(rf, entry):
    """The catalogue builder's folder for one field: catalog/<catalogue name>_seed<S>."""
    base = os.path.basename(entry["path"])
    base = re.sub(r"\.(fits|fit|csv)$", "", base, flags=re.I)
    return rf.p("catalog", f"{base}_seed{rf.conf['defines']['seed']['seed']}")


def cmd_collect(a):
    rf = RunFolder(a.run_dir)
    s = Survey(rf, refusals=False)
    left = len(s.fits["FIT"]) + len(s.fits["POST"]) + len(s.fits["SPEC"])
    queued = queued_jobs(rf) if not a.partial else []
    if (left or queued) and not a.partial:
        raise DriverError(f"the run is not finished ({left} fits with work left"
                          + (f", {len(queued)} job element(s) queued" if queued else "")
                          + "): wait, or --partial for a catalogue of what is finished")
    from minerva_nss.products import make_catalog
    workers = a.workers
    if workers > 1 and "jax" in sys.modules:
        print("jax is loaded in this process: the builder runs with one worker")
        workers = 1
    rc = EXIT_OK
    for entry in rf.conf["defines"]["catalogs"]:
        out = catalog_out(rf, entry)
        argv = ["--indir", rf.path, "--field", entry["field"], "--out", out,
                "--base", rf.code_folder, "--workers", str(workers)] + (["--rebuild"] if a.rebuild else [])
        print(f"field {entry['field']}: make_catalog {' '.join(argv)}")
        r = make_catalog.main(argv)
        if r != 0:
            print(f"!! field {entry['field']}: the catalogue builder ended with {r} (its reason is above)")
            rc = EXIT_REFUSED
            continue
        for name, what in (("refit_list.txt", "fits to refit"), ("failed_files.txt", "files that failed"),
                           ("other_fits.txt", "fits from another config")):
            p = os.path.join(out, name)
            if os.path.exists(p):
                n = sum(1 for l in open(p) if l.strip())
                if n:
                    print(f"  {n} {what}: {p}")
        print(f"  release files in {out}")
    return rc


def cmd_reweight(a):
    rf = RunFolder(a.run_dir)
    from minerva_nss.products import reweight
    name = prior_name(a.prior)
    out = rf.p("reweight")
    os.makedirs(out, exist_ok=True)
    argv = [SH.shard_dir(rf.path), "--prior", a.prior,
            "--out-csv", os.path.join(out, f"reweight_{name}.csv"),
            "--refit-list", os.path.join(out, f"refit_{name}.txt")]
    if a.write_weights:
        argv += ["--write-weights", os.path.join(out, f"weights_{name}")]
    print(f"reweight {' '.join(argv)}")
    try:
        reweight.main(argv)
    except SystemExit as e:
        if e.code not in (None, 0):
            raise DriverError(f"reweight: {e.code}")
    return EXIT_OK


# ------------------------------------------------------------------ qa
def folder_bytes(path):
    total = 0
    for d, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(d, f))
            except OSError:
                pass
    return total


def cmd_qa(a):
    rf = RunFolder(a.run_dir)
    s = Survey(rf, verify=a.verify)
    lines = []
    put = lines.append
    d = rf.conf["defines"]
    put(f"run {rf.run}  ({rf.path})")
    put(f"config sha256 {rf.conf['sha256']}; band set {d['band_set']['name']}; priors "
        f"{', '.join(d['priors'])}; seed {d['seed']['seed']}; code {d['code'].get('minerva_nss')}")
    put(f"{len(s.run.lines)} fits in {s.n_el} element(s) of {rf.chunk}"
        + (" (shards read with their crc32 checked)" if a.verify else ""))
    put("fits: " + ", ".join(f"{k} {len(v)}" for k, v in s.fits.items()))
    shard_bytes = folder_bytes(SH.shard_dir(rf.path))
    put(f"shards: {s.run.n_shards} read, {shard_bytes / 1e9:.2f} GB")
    subs = rf.submissions()
    put(f"submissions: {len(subs)}" + (f" (job arrays {', '.join(str(x['array_id']) for x in subs)})" if subs else ""))
    try:
        rows = squeue_rows()
    except DriverError:
        rows = []
    jobs, note = element_jobs(rf, rows)
    ends = {}
    for e, (st, detail, _) in jobs.items():
        ends.setdefault(f"{st} {detail.split(',')[0]}".strip(), []).append(e)
    for k, v in sorted(ends.items()):
        put(f"  elements {k}: {len(v)} ({array_spec(v)})")
    if note:
        put(f"  (Slurm: {note})")
    n_problems = report_problems(s, put)
    for entry in d["catalogs"]:
        out = catalog_out(rf, entry)
        done = os.path.exists(os.path.join(out, ".build", "done.json"))
        put(f"catalogue {entry['field']}: " + (f"built, {folder_bytes(out) / 1e9:.2f} GB in {out}" if done
                                               else f"not built (nss-run collect {rf.path})"))
        for name in ("refit_list.txt", "failed_files.txt", "other_fits.txt"):
            p = os.path.join(out, name)
            if os.path.exists(p):
                n = sum(1 for l in open(p) if l.strip())
                if n:
                    n_problems += 1
                    put(f"  {name}: {n}")
    text = "\n".join(lines) + "\n"
    write_atomic(rf.p(QA_REPORT), text)
    print(text + f"written to {rf.p(QA_REPORT)}")
    left = len(s.fits["FIT"]) + len(s.fits["POST"]) + len(s.fits["SPEC"])
    return EXIT_OK if not left and not n_problems else EXIT_PROBLEMS


# ------------------------------------------------------------------ main
def build_parser():
    p = argparse.ArgumentParser(prog="nss-run", description=__doc__.split("\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="See the module docstring (python -m "
                                       "minerva_nss.production_run.nss_run -h) and blanca/README.md.")
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("init", help="make the run folder from a config.toml")
    q.add_argument("config", help="the run's config.toml (config_example.toml is the template)")
    q.add_argument("--replace", action="store_true",
                   help="start the run over with a changed config.toml (only while nothing is fitted)")
    q.add_argument("--fits-per-element", type=int, default=None, help=argparse.SUPPRESS)  # tests
    q.add_argument("--allow-dirty", action="store_true", help=argparse.SUPPRESS)          # tests
    q = sub.add_parser("submit", help="submit the elements with work left")
    q.add_argument("run_dir")
    q.add_argument("--dry-run", action="store_true", help="print the sbatch command, submit nothing")
    q.add_argument("--retry-given-up", action="store_true",
                   help="try again the fits given up after failing (their history is kept)")
    q.add_argument("--max-at-once", type=int, default=None,
                   help=f"elements running at once, at most (default and cap: {MAX_CORES} cores' worth)")
    q = sub.add_parser("status", help="where the run stands")
    q.add_argument("run_dir")
    q.add_argument("--brief", action="store_true", help="only the elements with something to say")
    q.add_argument("--verify", action="store_true", help="also read every packed file (slow)")
    q = sub.add_parser("collect", help="build the release catalogue of each field")
    q.add_argument("run_dir")
    q.add_argument("--workers", type=int, default=8)
    q.add_argument("--partial", action="store_true", help="build from what is finished so far")
    q.add_argument("--rebuild", action="store_true", help="start the catalogues over")
    q = sub.add_parser("reweight", help="re-weight the stored posteriors to another prior")
    q.add_argument("run_dir")
    q.add_argument("--prior", required=True, help="the new prior file (prior_files/priors_<name>.toml)")
    q.add_argument("--write-weights", action="store_true", help="also write the new weights per fit")
    q = sub.add_parser("qa", help="a short report of what the run holds (written to qa_report.txt)")
    q.add_argument("run_dir")
    q.add_argument("--verify", action="store_true", help="also read every packed file (slow)")
    return p


def main(argv=None):
    p = build_parser()
    try:
        a = p.parse_args(argv)
    except SystemExit as e:
        return EXIT_USAGE if e.code else EXIT_OK
    try:
        return {"init": cmd_init, "submit": cmd_submit, "status": cmd_status, "collect": cmd_collect,
                "reweight": cmd_reweight, "qa": cmd_qa}[a.cmd](a)
    except DriverError as e:
        print(f"nss-run {a.cmd}: REFUSED: {e}", file=sys.stderr)
        return EXIT_REFUSED


if __name__ == "__main__":
    sys.exit(main())
