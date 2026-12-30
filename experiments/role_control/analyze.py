"""Analysis of the matched role control: role-specialized minus homogeneous with nodes, calls and answering sources
all matched.

For each task and effort level:
  T_q  = mean score of all runs of the four all-producer triples on question q (new runs, job sets e1_*)
  H_q  = mean score of all runs of the homogeneous three-solver star on q (stored role-lever runs + new runs)
  D_q  = T_q - H_q;   Delta_both = mean over questions of D_q (questions equally weighted)
Interval: percentile bootstrap over distinct questions, stratified by context (B = 2000). All units are n = 4, so
no question is counted twice. Non-superiority: H0 Delta_both >= +3 points, p = (1 + #{boot >= 0.03}) / (B + 1);
the four primary tests ({M, Q} x {medium, high}) are Holm-adjusted. Scores are the harness grades stored in each
run record (the same field the paper's analysis reads).

Read-only on the run records: writes results/role_control.json and role_control.md and nothing else.

Usage (from the repository root):
    python3 experiments/role_control/analyze.py [--min-complete 0.95]
"""
import argparse
import gzip
import json
import pickle
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = ROOT / "outputs" / "mas_runs"
CACHE = ROOT / "analysis" / "cache"
SHORT = {"minimal": "min", "low": "low", "medium": "med", "high": "high"}
SOURCE = {("M", "minimal"): "srcR_min_M", ("M", "low"): "srcR_low_M", ("M", "medium"): "srcR_med_M",
          ("M", "high"): "srcR_high_M", ("Q", "minimal"): "srcQ_R_min", ("Q", "low"): "srcQ_R_low",
          ("Q", "medium"): "srcQ_R_med", ("Q", "high"): "srcQ_R_high"}
PRIMARY = [("M", "medium"), ("M", "high"), ("Q", "medium"), ("Q", "high")]
DELTA = 0.03
B = 2000
TASK = {"M": "mathematics", "Q": "question answering"}


def latest(path):
    """Last record per run_id of an appended-gzip-members file (same rule as mas.harness.latest_runs)."""
    data, pos, last = Path(path).read_bytes(), 0, {}
    while pos < len(data):
        d = zlib.decompressobj(16 + zlib.MAX_WBITS)
        try:
            chunk = d.decompress(data[pos:])
        except zlib.error:
            break
        if not d.eof:
            break
        for line in chunk.decode().split("\n"):
            if line.strip():
                try:
                    r = json.loads(line)
                    last[r["run_id"]] = r
                except json.JSONDecodeError:
                    pass
        pos += len(data) - pos - len(d.unused_data)
    return last


def stored_h3(task, effort):
    """{(ctx, q): [scores]} of the stored homogeneous three-solver star at n = 4."""
    js = SOURCE[(task, effort)]
    out = defaultdict(list)
    cp = CACHE / f"rows_{js}.pkl.gz"
    if cp.exists():
        with gzip.open(cp, "rb") as f:
            _, rows = pickle.load(f)
        for r in rows:
            j = r["job"]
            if r["n"] == 4 and j.get("role_set") == "H-A05" and j.get("shape") == "star" \
                    and r["status"] == "completed" and r["score"] is not None:
                out[(r["ctx"], r["q"])].append(float(r["score"]))
    else:
        for r in latest(RUNS / js / "runs.jsonl.gz").values():
            j = r["job"]
            s = (r.get("grade") or {}).get("score")
            if j["n"] == 4 and j.get("role_set") == "H-A05" and j.get("shape") == "star" \
                    and r["status"] == "completed" and s is not None:
                out[(f"{j['benchmark']}:{j['t_context']}", j["item_id"])].append(float(s))
    return out


def boot(D, seed=4):
    us = sorted(D)
    d = np.array([D[u] for u in us], dtype=float)
    strata = defaultdict(list)
    for i, u in enumerate(us):
        strata[u[0]].append(i)
    strata = [np.array(v) for v in strata.values()]
    rng = np.random.default_rng(seed)
    bs = np.array([d[np.concatenate([s[rng.integers(0, len(s), len(s))] for s in strata])].mean() for _ in range(B)])
    return dict(diff=float(d.mean()), lo=float(np.quantile(bs, 0.025)), hi=float(np.quantile(bs, 0.975)),
                upper95=float(np.quantile(bs, 0.95)), p_nonsup=float((1 + int((bs >= DELTA).sum())) / (B + 1)),
                n=len(us), n_ctx=len(strata), se=float(bs.std(ddof=1)))


def holm(p):
    m, run, adj = len(p), 0.0, {}
    for i, (v, k) in enumerate(sorted((v, k) for k, v in p.items() if v is not None)):
        run = max(run, min(1.0, (m - i) * v))
        adj[k] = run
    return {k: adj.get(k) for k in p}


def cell(task, effort):
    js = f"e1_{task}_{SHORT[effort]}"
    if not (RUNS / js / "runs.jsonl.gz").exists():
        return None
    jobs = [json.loads(x) for x in (RUNS / js / "jobs.jsonl").read_text().splitlines()]
    recs = latest(RUNS / js / "runs.jsonl.gz")
    T, Hn, per_triple = defaultdict(list), defaultdict(list), defaultdict(lambda: defaultdict(list))
    done = scored = calls = trunc = 0
    cost = 0.0
    for r in recs.values():
        cost += r.get("cost_usd") or 0.0
        if r["status"] != "completed":
            continue
        done += 1
        calls += r.get("n_calls") or 0
        trunc += r.get("n_truncated") or 0
        s = (r.get("grade") or {}).get("score")
        if s is None:
            continue
        scored += 1
        j = r["job"]
        u = (f"{j['benchmark']}:{j['t_context']}", j["item_id"])
        if j["e1_batch"] == "H3":
            Hn[u].append(float(s))
        else:
            T[u].append(float(s))
            per_triple[j["role_set"]][u].append(float(s))
    Hs = stored_h3(task, effort)
    H = {u: Hs.get(u, []) + Hn.get(u, []) for u in set(Hs) | set(Hn)}
    us = [u for u in T if H.get(u)]
    out = dict(jobset=js, task=task, effort=effort, jobs=len(jobs), completed=done, scored=scored,
               complete_frac=done / len(jobs), cost_usd=round(cost, 4), call_trunc_rate=trunc / max(1, calls),
               questions=len(us), triple_runs=sum(len(T[u]) for u in us), h3_runs_new=sum(len(Hn.get(u, [])) for u in us),
               h3_runs_stored=sum(len(Hs.get(u, [])) for u in us))
    if len(us) < 8:
        return out
    out["acc_triples"] = float(np.mean([np.mean(T[u]) for u in us]))
    out["acc_h3"] = float(np.mean([np.mean(H[u]) for u in us]))
    out["both"] = boot({u: np.mean(T[u]) - np.mean(H[u]) for u in us})
    out["per_triple"] = {}
    for lab, d in sorted(per_triple.items()):
        uu = [u for u in d if H.get(u)]
        if len(uu) >= 8:
            out["per_triple"][lab] = boot({u: np.mean(d[u]) - np.mean(H[u]) for u in uu})
    uu = [u for u in Hn if Hs.get(u)]
    if len(uu) >= 8:                                     # descriptive only: new minus stored homogeneous runs
        out["h3_new_minus_stored"] = boot({u: np.mean(Hn[u]) - np.mean(Hs[u]) for u in uu})
    return out


def pts(b, k="diff"):
    return f"{100 * b[k]:+.1f}"


def ci(b):
    return f"{100 * b['diff']:+.1f} [{100 * b['lo']:+.1f}, {100 * b['hi']:+.1f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-complete", type=float, default=0.95,
                    help="a cell below this share of completed runs is marked partial")
    a = ap.parse_args()
    cells = {}
    for task in ("M", "Q"):
        for effort in ("minimal", "low", "medium", "high"):
            c = cell(task, effort)
            if c:
                cells[(task, effort)] = c
    padj = holm({k: (cells[k]["both"]["p_nonsup"] if k in cells and "both" in cells[k] else None) for k in PRIMARY})
    L = ["# Role-specialized minus homogeneous: nodes, calls and answering sources matched", "",
         "Written by experiments/role_control/analyze.py. Scores in percent; intervals are 95% bootstrap intervals over distinct questions, "
         "stratified by context (B = 2000). `upper` is the one-sided 95% upper bound; `p` tests H0: difference >= +3 "
         "points; `Holm` adjusts the four primary tests (mathematics and QA at medium and high effort).", "",
         "| task | effort | runs done | questions | triples acc | homog acc | triples - homog | upper | p | Holm | status |",
         "|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|"]
    for k, c in cells.items():
        st = "complete" if c["complete_frac"] >= a.min_complete else f"partial ({100 * c['complete_frac']:.0f}%)"
        if "both" not in c:
            L.append(f"| {TASK[k[0]]} | {k[1]} | {c['completed']}/{c['jobs']} | {c['questions']} | | | | | | | {st} |")
            continue
        b = c["both"]
        h = padj.get(k)
        L.append(f"| {TASK[k[0]]} | {k[1]} | {c['completed']}/{c['jobs']} | {c['questions']} | {100 * c['acc_triples']:.1f} | "
                 f"{100 * c['acc_h3']:.1f} | {ci(b)} | {100 * b['upper95']:+.1f} | {b['p_nonsup']:.4f} | "
                 f"{'' if h is None else format(h, '.4f')} | {st} |")
    full = [c for c in cells.values() if "both" in c and c["complete_frac"] >= a.min_complete]
    if full:
        L += ["", f"The summary below covers the {len(full)} complete cells only."]
        d = [c["both"]["diff"] for c in full]
        above = [f"{TASK[c['task']]} {c['effort']}" for c in full if c["both"]["lo"] > 0]
        below = [f"{TASK[c['task']]} {c['effort']}" for c in full if c["both"]["hi"] < 0]
        L += ["", f"Range over the {len(full)} cells: {100 * min(d):+.1f} to {100 * max(d):+.1f} points. "
                  f"Cells with the interval above zero: {', '.join(above) if above else 'none'}. "
                  f"Cells with the interval below zero: {', '.join(below) if below else 'none'}.",
              f"New runs: {sum(c['completed'] for c in cells.values())} of {sum(c['jobs'] for c in cells.values())}; "
              f"spend ${sum(c['cost_usd'] for c in cells.values()):.2f}."]
    L += ["", "## Each triple against the homogeneous star", "",
          "| task | effort | " + " | ".join(["A05 A06 A07", "A05 A06 A11", "A05 A07 A11", "A06 A07 A11"]) + " |", "|---|---|---|---|---|---|"]
    for k, c in cells.items():
        if c.get("per_triple"):
            L.append(f"| {TASK[k[0]]} | {k[1]} | " + " | ".join(
                ci(c["per_triple"][t]) if t in c["per_triple"] else "" for t in
                ("P3-A05A06A07", "P3-A05A06A11", "P3-A05A07A11", "P3-A06A07A11")) + " |")
    L += ["", "## Diagnostics (not for the reply)", "",
          "| task | effort | homog runs stored / new | new - stored homog | call truncation | $ |", "|---|---|---|---|---:|---:|"]
    for k, c in cells.items():
        ns = c.get("h3_new_minus_stored")
        L.append(f"| {TASK[k[0]]} | {k[1]} | {c['h3_runs_stored']} / {c['h3_runs_new']} | {ci(ns) if ns else ''} | "
                 f"{100 * c['call_trunc_rate']:.2f}% | {c['cost_usd']:.2f} |")
    (ROOT / "results" / "role_control.md").write_text("\n".join(L) + "\n")
    (ROOT / "results" / "role_control.json").write_text(json.dumps(
        dict(cells={f"{k[0]}|{k[1]}": v for k, v in cells.items()}, holm={f"{k[0]}|{k[1]}": v for k, v in padj.items()},
             delta=DELTA, B=B), indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
