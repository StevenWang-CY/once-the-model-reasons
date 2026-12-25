"""Shared plumbing for the analysis pipeline. No API calls.

* Job-set registry (`jobsets.json`): (lever, effort, model, fold) -> ordered list of sources {jobset, filter};
  new job sets plug in by editing the registry only. A source is "available" when its runs.jsonl.gz has at least
  one completed run that matches the filter (and the fold).
* Run loading: last record per run_id is canonical (mas.harness.latest_runs); rows are slimmed and cached per
  job set under analysis/cache/ (keyed on file size + mtime).
* Bootstrap helpers: stratified question-level paired bootstrap, group (cell) bootstrap, Holm.

Python: numpy and scipy; Math-Verify is taken from the environment or from outputs/graders/pydeps (added to the path
below when it exists).
"""
import gzip
import json
import math
import os
import pickle
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PKG_ROOT = ROOT                  # directory that holds the mas and graders packages
RESULTS = ROOT / "results"       # stored outputs of the analysis
PYDEPS = ROOT / "outputs/graders/pydeps"
for p in (str(PKG_ROOT), str(PYDEPS)):
    if p not in sys.path:
        sys.path.insert(0 if p == str(PKG_ROOT) else len(sys.path), p)

from mas import config as C               # noqa: E402
from mas.harness import latest_runs       # noqa: E402

OUT = C.OUT
CACHE = HERE / "cache"
CACHE.mkdir(exist_ok=True)
REGISTRY = HERE / "jobsets.json"

EFFORT_ORDER = ["none", "minimal", "low", "medium", "high", "xhigh"]
MATH_BENCH = ("math", "omni_math")
CODE_BENCH = ("codeforces",)
QA_BENCH = ("hotpotqa", "musique")
ALL_FOLDS = ("M", "C", "Q")       # Q = QA: secondary domain, outside the Holm family


def qa_label(text):
    """Normalised final answer of a QA output ("Answer: ..." line; SQuAD normalisation) for CoT-SC plurality / node
    answers; None when there is no answer line."""
    from graders.extract import extract_answer_line
    from graders.qa_grader import normalize_answer
    a = extract_answer_line(text or "")
    return normalize_answer(a) if a else None
B_DEFAULT = 2000


def eidx(e):
    return EFFORT_ORDER.index(e) if e in EFFORT_ORDER else 99


# ---------------------------------------------------------------------- registry
def registry():
    return json.loads(REGISTRY.read_text())


def entries(lever=None, effort=None, model="nano", fold=None):
    out = []
    for e in registry()["entries"]:
        if lever and e["lever"] != lever:
            continue
        if effort and e["effort"] != effort:
            continue
        if model and e.get("model", "nano") != model:
            continue
        if fold and e["fold"] != fold:
            continue
        if e.get("appendix"):                 # a lever that was not run
            continue
        out.append(e)
    return out


def jobset_exists(js):
    return (OUT / js / "runs.jsonl.gz").exists()


def match(row, flt, fold):
    if fold and row["fold"] != fold:
        return False
    for k, v in (flt or {}).items():
        if row["job"].get(k, row.get(k)) != v:
            return False
    return True


def write_cache(path, write):
    """Write a cache file under a temporary name and move it into place, so that scripts can run side by side."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    write(tmp)
    os.replace(tmp, path)


def _dump_pickle(obj):
    def write(p):
        with gzip.open(p, "wb") as f:
            pickle.dump(obj, f)
    return write


_JOBS = {}


def load_jobs(jobset):
    """Small job dicts of jobs.jsonl (cached on size+mtime)."""
    p = OUT / jobset / "jobs.jsonl"
    if not p.exists():
        return []
    st = p.stat()
    key = (st.st_size, int(st.st_mtime))
    if jobset in _JOBS and _JOBS[jobset][0] == key:
        return _JOBS[jobset][1]
    cp = CACHE / f"jobs_{jobset}.pkl.gz"
    if cp.exists():
        try:
            with gzip.open(cp, "rb") as f:
                k, jobs = pickle.load(f)
            if k == key:
                _JOBS[jobset] = (key, jobs)
                return jobs
        except Exception:  # noqa: BLE001
            pass
    jobs = []
    with open(p) as f:
        for line in f:
            j = json.loads(line)
            jobs.append({k: v for k, v in j.items() if k not in SMALL_JOB_DROP})
    write_cache(cp, _dump_pickle((key, jobs)))
    _JOBS[jobset] = (key, jobs)
    return jobs


def _job_match(j, flt, fold):
    if fold and j.get("fold") != fold:
        return False
    return all(j.get(k) == v for k, v in (flt or {}).items())


def source_coverage(src, fold):
    """(rows, n_jobs, n_completed, n_graded) for one registry source."""
    js = src["jobset"]
    if not jobset_exists(js):
        return [], 0, 0, 0
    rows = [r for r in load_rows(js) if match(r, src.get("filter"), fold) and r["status"] == "completed"]
    n_jobs = sum(1 for j in load_jobs(js) if _job_match(j, src.get("filter"), fold))
    return rows, n_jobs, len(rows), sum(1 for r in rows if r["score"] is not None)


def entry_rows(entry, completed=True, info=None):
    """Rows of a registry entry. Source choice (combine='first_available', default): the first source whose graded
    coverage >= registry min_coverage; else the source with the highest graded coverage (flagged partial).
    combine='union': all sources with data. Returns (rows, used_sources); `info` (dict) receives coverage details."""
    minc = registry().get("min_coverage", 0.95)
    cands = []
    for src in entry["sources"]:
        rows, n_jobs, n_done, n_graded = source_coverage(src, entry["fold"])
        if not rows:
            continue
        cov = n_graded / n_jobs if n_jobs else (1.0 if n_graded else 0.0)
        cands.append((src["jobset"], rows, dict(jobset=src["jobset"], n_jobs=n_jobs, n_completed=n_done,
                                                n_graded=n_graded, graded_coverage=round(cov, 4))))
    if not cands:
        return [], []
    if entry.get("combine") == "union":
        chosen = cands
    else:
        full = [c for c in cands if c[2]["graded_coverage"] >= minc]
        chosen = [full[0] if full else max(cands, key=lambda c: c[2]["graded_coverage"])]
    out = []
    for js, rows, cv in chosen:
        for r in rows:
            r["source"] = js
        out += rows
    if DROP_EMPTY_FINAL_CODE:
        out = [r for r in out if not (r["bench"] in CODE_BENCH and r.get("empty_final"))]
    if info is not None:
        info.update(chosen=[c[2] for c in chosen], candidates=[c[2] for c in cands],
                    partial=any(c[2]["graded_coverage"] < minc for c in chosen))
    return out, [c[0] for c in chosen]


def entry_status(entry):
    info = {}
    rows, used = entry_rows(entry, info=info)
    if not rows:
        return dict(status="pending", sources=[s["jobset"] for s in entry["sources"]])
    pend = sum(1 for r in rows if r["score"] is None)
    st = "partial" if info.get("partial") else "available"
    return dict(status=st, sources=used, n_runs=len(rows), n_ungraded=pend, coverage=info.get("chosen"),
                other_candidates=[c for c in info.get("candidates", []) if c["jobset"] not in used])


# ---------------------------------------------------------------------- run loading (cached)
SMALL_JOB_DROP = ("graph", "V", "node_max_out")


def _graph_small(g):
    if not g:
        return None
    return dict(nodes=g["nodes"], edges=[tuple(e) for e in g["edges"]], family=g.get("family", ""), hash=g.get("hash"),
                meta=g.get("meta") or {})


def fam_of(g):
    if not g:
        return None
    f = g.get("family", "")
    if f.startswith("random") or (g.get("meta") or {}).get("fallback_for"):
        return "random"
    return f


def _box(text):
    from graders.extract import last_boxed
    b = last_boxed(text or "")
    return b.strip() if b else None


def _run_row(r):
    j = r["job"]
    g = r.get("grade") or {}
    model = r.get("model") or {}
    eff = j.get("effort") or model.get("effort") or C.REASONING_EFFORT
    calls = []
    for c in r.get("calls") or []:
        calls.append(dict(role=c["role"], type=c["type"], depth=c.get("depth"), preds=list(c.get("preds") or []),
                          effort=c.get("effort") or eff, truncated=bool(c.get("truncated")),
                          box=_box(c.get("output_text")) if c["type"] in ("P", "A", "F") and
                          j["benchmark"] in MATH_BENCH else None,
                          cost=c.get("cost_usd") or 0.0))
    fin = r.get("final") or {}
    return dict(run_id=r["run_id"], fold=j.get("fold"), bench=j["benchmark"], ctx=f"{j['benchmark']}:{j['t_context']}",
                group=j.get("group_id"), block=j.get("block", 0), n=j.get("n"), q=j["item_id"], rep=j.get("repeat", 1),
                effort=eff, model=model.get("model") or j.get("model") or C.MODEL, single=bool(j.get("single")),
                config=j.get("config"), structure=j.get("structure"), graph=_graph_small(j.get("graph")),
                family=fam_of(j.get("graph")), score=g.get("score"), gstatus=g.get("status"), status=r["status"],
                cost=r.get("cost_usd") or 0.0, in_tok=r.get("in_tok") or 0, out_tok=r.get("out_tok") or 0,
                tok=(r.get("in_tok") or 0) + (r.get("out_tok") or 0), n_calls=r.get("n_calls"),
                fin_trunc=fin.get("truncated") in (True, "True", "true", 1),
                empty_final=r["status"] == "completed" and not (fin.get("text") or "").strip()
                and fin.get("truncated") not in (True, "True", "true", 1),
                final_text=fin.get("text") if j.get("single") else None,
                job={k: v for k, v in j.items() if k not in SMALL_JOB_DROP}, calls=calls)


_MEM = {}


ROW_V = 2      # bump when _run_row gains fields (v2: empty_final)

# Sensitivity switch: when True, entry_rows drops code-fold rows whose final answer is empty and not truncated
# (SA samples: dropped before SC voting and L0; MAS runs: dropped when the Finalizer output is empty). Default False:
# the primary analysis counts them as model failures.
DROP_EMPTY_FINAL_CODE = False


def load_rows(jobset):
    """Slim rows (one per canonical run) of a job set, cached on disk keyed by size+mtime of runs.jsonl.gz."""
    p = OUT / jobset / "runs.jsonl.gz"
    st = p.stat()
    key = (st.st_size, int(st.st_mtime), ROW_V)
    if jobset in _MEM and _MEM[jobset][0] == key:
        return _MEM[jobset][1]
    cp = CACHE / f"rows_{jobset}.pkl.gz"
    if cp.exists():
        try:
            with gzip.open(cp, "rb") as f:
                k, rows = pickle.load(f)
            if k == key:
                _MEM[jobset] = (key, rows)
                return rows
        except Exception:  # noqa: BLE001
            pass
    rows = [_run_row(r) for r in latest_runs(p).values()]
    write_cache(cp, _dump_pickle((key, rows)))
    _MEM[jobset] = (key, rows)
    return rows


def jobset_meta(jobset):
    p = OUT / jobset / "meta.json"
    return json.loads(p.read_text()) if p.exists() else {}


# ---------------------------------------------------------------------- graph helpers
def is_star(g):
    if not g:
        return False
    fin = [v for v in g["nodes"] if all(e[0] != v for e in g["edges"])]
    if len(fin) != 1:
        return False
    F = fin[0]
    return sorted(map(tuple, g["edges"])) == sorted((v, F) for v in g["nodes"] if v != F)


def is_chain(g):
    if not g:
        return False
    n = len(g["nodes"])
    if len(g["edges"]) != n - 1:
        return False
    indeg, outdeg = defaultdict(int), defaultdict(int)
    for a, b in g["edges"]:
        outdeg[a] += 1
        indeg[b] += 1
    return all(indeg[v] <= 1 and outdeg[v] <= 1 for v in g["nodes"])


def base_role(r):
    return r.split("#")[0] if r else r


# ---------------------------------------------------------------------- statistics
def pct_ci(xs, lo=0.025, hi=0.975):
    xs = np.sort(np.asarray([x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]))
    if not len(xs):
        return None
    return [float(np.quantile(xs, lo)), float(np.quantile(xs, hi))]


def rnd(x, k=4):
    if x is None:
        return None
    if isinstance(x, (list, tuple)):
        return [rnd(v, k) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if math.isnan(x) else round(float(x), k)
    return x


def strat_boot_index(strata, B, seed):
    """strata: list of index arrays; yields B resampled index arrays (stratified with replacement)."""
    rng = np.random.default_rng(seed)
    for _ in range(B):
        yield np.concatenate([s[rng.integers(0, len(s), len(s))] for s in strata if len(s)])


def paired_units(QA, QB, units=None, B=B_DEFAULT, seed=0, delta=None, CA=None, CB=None, side=None):
    """Mean of QA[u] - QB[u] over units present in both; bootstrap over units stratified by context (u[0]).
    delta: non-superiority margin -> p_nonsup = P*(diff >= delta) (H0: diff >= delta), one-sided.
    side='greater' -> p for H0: diff <= 0."""
    us = [u for u in (units if units is not None else QA) if u in QA and u in QB and QA[u] is not None
          and QB[u] is not None]
    if not us:
        return None
    d = np.array([QA[u] - QB[u] for u in us], dtype=float)
    strata = defaultdict(list)
    for i, u in enumerate(us):
        strata[u[0]].append(i)
    strata = [np.array(v) for v in strata.values()]
    bs = np.array([d[ix].mean() for ix in strat_boot_index(strata, B, seed)])
    out = dict(diff=rnd(d.mean()), ci=rnd(pct_ci(bs)), n_units=len(us), n_contexts=len(strata),
               se=rnd(bs.std(ddof=1)))
    if delta is not None:
        out["delta"] = delta
        out["p_nonsuperiority"] = rnd((1 + int((bs >= delta).sum())) / (B + 1), 5)
        out["upper_95_one_sided"] = rnd(float(np.quantile(bs, 0.95)))
    if side == "greater":
        out["p_one_sided_gt0"] = rnd((1 + int((bs <= 0).sum())) / (B + 1), 5)
    if CA is not None and CB is not None:
        ca = np.mean([CA[u] for u in us if u in CA]) if any(u in CA for u in us) else None
        cb = np.mean([CB[u] for u in us if u in CB]) if any(u in CB for u in us) else None
        if ca is not None and cb is not None:
            out.update(cost_A=rnd(ca, 6), cost_B=rnd(cb, 6), cost_ratio=rnd(ca / cb, 3) if cb else None)
    return out


def mean_ci_units(Q, units=None, B=B_DEFAULT, seed=0):
    us = [u for u in (units if units is not None else Q) if u in Q and Q[u] is not None]
    if not us:
        return None
    d = np.array([Q[u] for u in us], dtype=float)
    strata = defaultdict(list)
    for i, u in enumerate(us):
        strata[u[0]].append(i)
    bs = np.array([d[ix].mean() for ix in strat_boot_index([np.array(v) for v in strata.values()], B, seed)])
    return dict(mean=rnd(d.mean()), ci=rnd(pct_ci(bs)), n_units=len(us))


def holm(pvals):
    """pvals: {name: p or None}; m = number of names (pending tests keep their slot). Returns {name: adj or None}."""
    m = len(pvals)
    avail = sorted([(p, k) for k, p in pvals.items() if p is not None])
    adj, run = {}, 0.0
    for i, (p, k) in enumerate(avail):
        run = max(run, min(1.0, (m - i) * p))
        adj[k] = round(run, 5)
    return {k: adj.get(k) for k in pvals}


def spearman(x, y):
    from scipy.stats import spearmanr
    if len(x) < 3:
        return None
    r = spearmanr(x, y)
    return dict(rho=rnd(float(r.statistic)), p=rnd(float(r.pvalue)), n=len(x))


def comb(n, k):
    return math.comb(n, k) if 0 <= k <= n else 0


def dump(obj, path):
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (set, tuple)):
            return list(o)
        raise TypeError(type(o))
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=default)


def ukey(u):
    return "|".join(map(str, u))


def seed_all(s=0):
    random.seed(s)
    np.random.seed(s)


# Some unit tables are built from sets, so their order follows Python's string hashing, and the bootstrap draws
# follow that order. Point estimates do not depend on it. Intervals, standard errors and p-values are the same on
# every run only when the interpreter starts with PYTHONHASHSEED=0 (docs/reproduce.md). Setting the variable here
# is too late for this process; it reaches the worker processes.
if sys.flags.hash_randomization:
    print("analysis: PYTHONHASHSEED is not 0. Intervals, standard errors and p-values will differ in their last "
          "digits from the stored results; start Python with PYTHONHASHSEED=0 to reproduce them.", file=sys.stderr)
os.environ.setdefault("PYTHONHASHSEED", "0")
