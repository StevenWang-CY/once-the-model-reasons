#!/usr/bin/env python3
"""Role sets against the homogeneous star with the number of answering sources matched, on the runs of the main design.

Every context runs both graph sizes on the same questions. A seven-node role set with exactly three answering nodes
(producer and aggregator roles) is therefore compared with the four-node homogeneous star, whose three Direct Solvers
are three answering sources: 7 calls against 4, answering sources equal. The supplement reports this comparison
under "Answering sources matched in the main design".

Read-only: it reads the slim rows that the analysis cached under analysis/cache/ and writes nothing.

    python3 experiments/role_control/stored_role_sets.py

Model: gpt-5-nano. Tasks M (mathematics), C (code), Q (question answering). Role types: P producer, A aggregator
role, F LLM Aggregator (these three end with a final answer), S support, C critic (messages without one).
k = number of answering nodes other than F (types P and A). On the star every node reports to F, so k is also the
number of candidate answers that F reads. H(3) is the stored n = 4 homogeneous star.
Interval: 95% percentile bootstrap, 2,000 draws, over unique questions within context; every run of a question
enters or leaves together.
"""
import gzip
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "outputs" / "mas_runs"
CACHE = ROOT / "analysis" / "cache"
EFFORTS = ("minimal", "low", "medium", "high")
FOLDS = ("M", "C", "Q")
B = 2000
# (role job set, topology job set) per task and effort: the first existing source of each entry of
# analysis/jobsets.json (levers "role" and "topology", model nano)
JS = {"M": {"minimal": ("srcR_min_M", "srcT_min_M"), "low": ("srcR_low_M", "srcM_pilot_v2_low"),
            "medium": ("srcR_med_M", "srcT_med_M"), "high": ("srcR_high_M", "srcT_high_M")},
      "C": {"minimal": ("srcR_min_C", "srcT_min_C"), "low": ("srcR_low_C", "srcC_pilot_v2_low"),
            "medium": ("srcR_med_C", "srcT_med_C"), "high": ("srcR_high_C", "srcT_high_C")},
      "Q": {"minimal": ("srcQ_R_min", "srcQ_T_min"), "low": ("srcQ_R_low", "srcQ_T_low"),
            "medium": ("srcQ_R_med", "srcQ_T_med"), "high": ("srcQ_R_high", "srcQ_T_high")}}
DEFAULT_IDS = ("V2", "V", "v2", "default", "V-default", "v2-V")           # jobsets.json role_conventions
ANSWERING = ("P", "A")


# ---------------------------------------------------------------------------------------------- loading (read-only)
_ROWS = {}


def cached_rows(js):
    """Slim rows of a job set from the analysis cache (never written here)."""
    if js in _ROWS:
        return _ROWS[js]
    p = CACHE / f"rows_{js}.pkl.gz"
    if not p.exists():
        print(f"   cache of {js} missing: skipped")
        _ROWS[js] = None
        return None
    st = (RUNS / js / "runs.jsonl.gz").stat()
    with gzip.open(p, "rb") as f:
        key, rows = pickle.load(f)
    if (key[0], key[1]) != (st.st_size, int(st.st_mtime)):
        print(f"   note: cache of {js} is older than its run records")
    _ROWS[js] = rows
    return rows


def is_star(g):
    fin = [v for v in g["nodes"] if all(e[0] != v for e in g["edges"])]
    if len(fin) != 1:
        return False
    return sorted(map(tuple, g["edges"])) == sorted((v, fin[0]) for v in g["nodes"] if v != fin[0])


def role_kind(rs):
    if rs in DEFAULT_IDS:
        return "V"
    if "H-A05" in str(rs) or "homog" in str(rs) or "A05#" in str(rs):
        return "H"
    return "spec"


class Cell:
    """One (group, shape) cell of the role lever: role sets x questions, as variance.role_cells builds it."""

    def __init__(self, group, shape, ctx, n, labels, kinds, Y, R, qs, pairs, types, graphs):
        self.group, self.shape, self.ctx, self.n = group, shape, ctx, n
        self.labels, self.kinds, self.Y, self.R, self.qs, self.pairs = labels, kinds, Y, R, qs, pairs
        self.types, self.graphs = types, graphs          # per role set: {node: type}, graph dict

    def idx(self, kind):
        k = [i for i, x in enumerate(self.kinds) if x == kind]
        return k[0] if k else None

    def k_ans(self, i):
        return sum(1 for t in self.types[i].values() if t in ANSWERING)

    def n_type(self, i, typ):
        return sum(1 for t in self.types[i].values() if t == typ)

    def f_pred_types(self, i):
        g, t = self.graphs[i], self.types[i]
        F = next(v for v, x in t.items() if x == "F")
        return [t[a] for a, b in g["edges"] if b == F]

    def m_sources(self, i):
        g, t = self.graphs[i], self.types[i]
        has_pred = {b for _, b in g["edges"]}
        return sum(1 for v in g["nodes"] if v not in has_pred and t.get(v) in ANSWERING)


_CELLS = {}


def role_cells(fold, effort):
    """Cells keyed (group, block, shape); the default set V is borrowed from the topology job set (G0 -> chain,
    a 'parallel' graph that is a star -> star) when the role batch did not run it. Mirrors variance.role_cells and
    variance._mk_cells (structures covering >= 80% of the cell's questions, then the question intersection)."""
    if (fold, effort) in _CELLS:
        return _CELLS[(fold, effort)]
    rjs, tjs = JS[fold][effort]
    rrows, trows = cached_rows(rjs), cached_rows(tjs)
    rows = []
    for r in rrows or []:
        rs = r["job"].get("role_set")
        if r["status"] != "completed" or r["fold"] != fold or not rs or r["single"]:
            continue
        sh = r["job"].get("shape")
        if sh not in ("chain", "star"):
            continue
        rows.append(dict(r, _rs=rs, _kind=role_kind(rs), _shape=sh))
    have_v = {(r["group"], r["_shape"]) for r in rows if r["_kind"] == "V"}
    groups = {(r["group"], r["_shape"]) for r in rows}
    for r in trows or []:
        if r["status"] != "completed" or r["fold"] != fold or r["single"] or not r["graph"] or r["job"].get("role_set"):
            continue
        sh = {"G0": "chain", "parallel": "star"}.get(r["family"])
        if sh is None or (sh == "star" and not is_star(r["graph"])):
            continue
        if (r["group"], sh) in groups and (r["group"], sh) not in have_v:
            rows.append(dict(r, _rs="V", _kind="V", _shape=sh))
    by = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    meta, kinds, types, graphs = {}, {}, {}, {}
    for r in rows:
        if r["score"] is None:
            continue
        k = (r["group"], r["block"], r["_shape"])
        by[k][r["_rs"]][r["q"]].append(r)
        kinds[(k, r["_rs"])] = r["_kind"]
        meta[k] = (r["ctx"], r["n"])
        if r["calls"] and (k, r["_rs"]) not in types:
            types[(k, r["_rs"])] = {c["role"]: c["type"] for c in r["calls"]}
            graphs[(k, r["_rs"])] = r["graph"]
    cells = []
    for k, d in by.items():
        allq = set().union(*[set(v) for v in d.values()])
        keep = [s for s, v in d.items() if len(v) >= 0.8 * len(allq)]
        if len(keep) < 2:
            continue
        qs = sorted(set.intersection(*[set(d[s]) for s in keep]))
        if len(qs) < 4:
            continue
        keep = sorted(keep, key=lambda s: (str(kinds[(k, s)]), str(s)))
        Y, R, pairs = np.zeros((len(keep), len(qs))), np.zeros((len(keep), len(qs))), []
        for i, s in enumerate(keep):
            for j, q in enumerate(qs):
                sc = [r["score"] for r in sorted(d[s][q], key=lambda r: r["rep"])]
                Y[i, j], R[i, j] = np.mean(sc), len(sc)
                if len(sc) >= 2:
                    pairs.append((i, j, sc[0], sc[1]))
        ctx, n = meta[k]
        cells.append(Cell(k[0], k[2], ctx, n, keep, [kinds[(k, s)] for s in keep], Y, R, qs, pairs,
                          [types[(k, s)] for s in keep], [graphs[(k, s)] for s in keep]))
    cells.sort(key=lambda c: str((c.group, 0, c.shape)))
    _CELLS[(fold, effort)] = cells
    return cells


# ---------------------------------------------------------------------------------------------- statistics
def boot_units(D, B=B, seed=4):
    """D: {unit: value}, unit[0] = context. Mean and 95% interval, units resampled within context (the paper's
    common.paired_units: same stratum order, generator and seed)."""
    us = list(D)
    d = np.array([D[u] for u in us], dtype=float)
    strata = defaultdict(list)
    for i, u in enumerate(us):
        strata[u[0]].append(i)
    strata = [np.array(v) for v in strata.values()]
    rng = np.random.default_rng(seed)
    bs = np.array([d[np.concatenate([s[rng.integers(0, len(s), len(s))] for s in strata])].mean() for _ in range(B)])
    return float(d.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975)), len(us)


def cluster(D):
    """{(ctx, ..., q): value} -> {(ctx, q): mean over the units of that question}."""
    acc = defaultdict(list)
    for u, v in D.items():
        acc[(u[0], u[-1])].append(v)
    return {u: float(np.mean(v)) for u, v in acc.items()}


def pts(t, n=True):
    s = f"{100 * t[0]:+5.1f} [{100 * t[1]:+5.1f}, {100 * t[2]:+5.1f}]"
    return s + (f" n={t[3]}" if n and len(t) > 3 else "")


def have(fold, effort):
    return bool(role_cells(fold, effort))


# ---------------------------------------------------------------------------------------------- matched comparison
def star_pairs(fold, effort):
    by = defaultdict(dict)
    for c in role_cells(fold, effort):
        if c.shape == "star":
            by[c.ctx][c.n] = c
    return by


def e1_units(fold, effort, k=3, agg=None):
    """n=7 specialized sets with k answering nodes minus the n=4 homogeneous star H(3) on the same questions; also
    minus H(6), and H(6) - H(3). agg: None = all sets, True / False = sets with / without an aggregator role."""
    match, conf, alloc, acc = {}, {}, {}, defaultdict(list)
    for ctx, d in star_pairs(fold, effort).items():
        if 4 not in d or 7 not in d:
            continue
        c4, c7 = d[4], d[7]
        h4, h7 = c4.idx("H"), c7.idx("H")
        if h4 is None or h7 is None:
            continue
        qs = sorted(set(c4.qs) & set(c7.qs))
        i4, i7 = [c4.qs.index(q) for q in qs], [c7.qs.index(q) for q in qs]
        H4, H7 = c4.Y[h4][i4], c7.Y[h7][i7]
        for q, x in zip(qs, H7 - H4):
            alloc[(ctx, q)] = float(x)
        acc["H3"].append(H4.mean())
        acc["H6"].append(H7.mean())
        for i, kind in enumerate(c7.kinds):
            if kind == "H" or c7.k_ans(i) != k:
                continue
            if agg is not None and (c7.n_type(i, "A") > 0) != agg:
                continue
            S = c7.Y[i][i7]
            acc["S"].append((ctx, S.mean()))
            for q, a, b in zip(qs, S - H4, S - H7):
                match[(ctx, c7.labels[i], q)] = float(a)
                conf[(ctx, c7.labels[i], q)] = float(b)
    return match, conf, alloc, acc


def main():
    print("Seven-node role sets with exactly three answering nodes minus the four-node homogeneous star H(3) on the same "
          "questions (7 calls against 4, answering sources matched)")
    print("task effort   sets ctx | acc H(3)  spec(k=3) | spec(k=3, n=7) - H(3), questions clustered")
    for fold in FOLDS:
        for e in EFFORTS:
            if not have(fold, e):
                continue
            match, _, _, acc = e1_units(fold, e)
            if not match:
                print(f"{fold}    {e:8s} no n=7 role data at this effort (high effort ran n=4 only)")
                continue
            byc = defaultdict(list)
            for ctx, v in acc["S"]:
                byc[ctx].append(v)
            spec = np.mean([np.mean(v) for v in byc.values()])
            sets = len({u[:2] for u in match})
            print(f"{fold}    {e:8s} {sets:3d}  {len(byc):2d} | {100 * np.mean(acc['H3']):5.1f}  {100 * spec:5.1f}    "
                  f"| {pts(boot_units(cluster(match)))}")


if __name__ == "__main__":
    main()
