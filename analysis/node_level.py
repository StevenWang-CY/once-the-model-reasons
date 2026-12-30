"""Node-level (intermediate-answer) mechanism metrics. No API calls.

Every call of an answering role type (P producer, A aggregator,
F finalizer) is graded like the Finalizer:
  * math: the last closed \\boxed{} of the call is graded with the formal grader (Math-Verify, lenient), cached in
    analysis/cache/node_grades_math_<jobset>.json.gz (parallel spawn pool on first use);
  * code: node code blocks must be executed on the cluster. `node_code.py export` writes a grade-file shard of the
    P/A node outputs, the cluster grades it, `node_code.py import` stores the grades in
    analysis/cache/node_grades_code_<jobset>.json.gz; F nodes use the run's own (already graded) score.
    Until then code nodes are "pending" (metrics that need node correctness are reported as pending).

Per arm (topology family, E-pilot structure/config, role-set kind/shape), with 95% intervals from a question-level
bootstrap stratified by context (B = 1000 by default):
  * node accuracy by role type;
  * SOURCE nodes (no predecessors -> conditionally independent given the question): P(both wrong), same wrong answer
    | both wrong, the question-level phi correlation rho of correctness pooled within context over source-role
    pairs, k = mean number of source answerers, k_eff = k / (1 + (k-1) rho);
  * Finalizer: P(F correct | some upstream correct), rescue rate P(F correct | all upstream wrong), copy rate
    P(F repeats the answer | all upstream wrong and agree), w_self = 1 - copy rate;
  * headroom = pass@sources - mean source accuracy vs realised gain = F accuracy - mean source accuracy.
H3e: Spearman(rho, ladder gains) across (fold, effort, context) cells is computed in theory.py.

Command line of the effort-pilot tables (descriptive output):
    python analysis/node_level.py srcE_pilot_effort srcM_pilot_v2_low --out results/effort_pilot_node_level.json
"""
import argparse
import gzip
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as K  # noqa: E402

ANSWERING = ("P", "A", "F")


# ---------------------------------------------------------------------- grading caches
def _grade_one(args):
    bench, iid, box, trunc = args
    from mas.tasks import load_item
    from mas.grading import grade_text
    it = load_item(bench, iid)
    g = grade_text(bench, it["grader_item"], "Final answer: \\boxed{%s}" % box, trunc, mode="lenient")
    return int((g.get("score") or 0) >= 1.0)


def _cache_path(jobset, kind):
    return K.CACHE / f"node_grades_{kind}_{jobset}.json.gz"


def load_cache(jobset, kind):
    p = _cache_path(jobset, kind)
    if p.exists():
        with gzip.open(p, "rt") as f:
            return json.load(f)
    return {}


def save_cache(jobset, kind, d):
    with gzip.open(_cache_path(jobset, kind), "wt") as f:
        json.dump(d, f)


def node_key(run_id, role):
    return f"{run_id}#{role}"


def ensure_math_grades(jobset, rows, workers=8):
    """Grade (cached) every boxed answer of P/A/F calls of completed math runs."""
    cache = load_cache(jobset, "math")
    todo = []
    for r in rows:
        if r["status"] != "completed" or r["bench"] not in K.MATH_BENCH:
            continue
        for c in r["calls"]:
            if c["type"] not in ANSWERING or not c.get("box"):
                continue
            k = node_key(r["run_id"], c["role"])
            if k not in cache:
                todo.append((k, (r["bench"], r["q"], c["box"], c["truncated"])))
    if todo:
        from mas.grading import make_pool
        print(f"[node_level] grading {len(todo)} math node answers of {jobset} (cached afterwards)", file=sys.stderr)
        with make_pool(workers) as pool:
            res = list(pool.map(_grade_one, [a for _, a in todo], chunksize=64))
        for (k, _), v in zip(todo, res):
            cache[k] = v
        save_cache(jobset, "math", cache)
    return cache


# ---------------------------------------------------------------------- node rows
def legacy_arm(r):
    if r["single"]:
        return f"SA-{r['effort']}"
    if r["config"]:
        return f"{r['structure']}/{r['config']}"
    return r["family"] or "?"


def nodes_from_rows(rows, arm_fn=legacy_arm, jobset=None):
    """One dict per answering node of completed MAS runs. correct = None when the node grade is pending."""
    by_js = defaultdict(list)
    for r in rows:
        if r["status"] == "completed" and not r["single"] and r["calls"]:
            by_js[r.get("source") or jobset].append(r)
    out = []
    for js, rs in by_js.items():
        mg = ensure_math_grades(js, rs) if any(r["bench"] in K.MATH_BENCH for r in rs) else {}
        cg = load_cache(js, "code") if any(r["bench"] in K.CODE_BENCH for r in rs) else {}
        for r in rs:
            arm = arm_fn(r)
            if arm is None:
                continue
            is_math = r["bench"] in K.MATH_BENCH
            fin_score = None if r["score"] is None else int(r["score"] >= 1.0)
            for c in r["calls"]:
                if c["type"] not in ANSWERING:
                    continue
                k = node_key(r["run_id"], c["role"])
                if is_math:
                    ans = c.get("box")
                    corr = mg.get(k, 0) if ans else 0
                else:
                    ans = None
                    if c["type"] == "F":
                        corr = fin_score
                        g = cg.get(k)   # Finalizer signature from the run grade (node_code.finalizer_signatures)
                        ans = g.get("signature") if isinstance(g, dict) else None
                    else:
                        g = cg.get(k)
                        corr = None if g is None else int(g["score"] >= 1.0) if isinstance(g, dict) else int(g)
                        ans = (g or {}).get("signature") if isinstance(g, dict) else None
                out.append(dict(run=r["run_id"], arm=arm, ctx=r["ctx"], group=r["group"], q=r["q"], rep=r["rep"],
                                role=c["role"], base_role=K.base_role(c["role"]), type=c["type"], depth=c["depth"],
                                preds=c["preds"], n_preds=len(c["preds"]), ans=ans, correct=corr,
                                effort=c.get("effort"), bench=r["bench"], graph=(r["graph"] or {}).get("hash"),
                                final_correct=fin_score))
    return out


def node_rows(jobset, limit=None):
    """Legacy entry point: node rows of a whole job set (arm = legacy label)."""
    rows = K.load_rows(jobset)
    rows = [r for r in rows if r["bench"] in K.MATH_BENCH]
    if limit:
        rows = rows[:limit]
    for r in rows:
        r["source"] = jobset
    return nodes_from_rows(rows, legacy_arm, jobset)


def phi(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sx = (sum((x - mx) ** 2 for x in xs) / n) ** 0.5
    sy = (sum((y - my) ** 2 for y in ys) / n) ** 0.5
    if sx == 0 or sy == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / n / (sx * sy)


# ---------------------------------------------------------------------- legacy descriptive analysis
def analyse(rows):
    by_run = defaultdict(list)
    for x in rows:
        by_run[x["run"]].append(x)
    out = {}
    for arm in sorted({x["arm"] for x in rows}):
        runs = [v for v in by_run.values() if v[0]["arm"] == arm]
        st = per_run_stats(runs)
        d = summarise_stats(st)
        out[arm] = d
    return out


# ---------------------------------------------------------------------- per-run sufficient statistics
def per_run_stats(runs):
    """Per-question sufficient statistics (so that a question bootstrap is a re-weighting)."""
    Q = defaultdict(lambda: defaultdict(float))          # (ctx, q) -> stat -> sum
    PH = defaultdict(lambda: defaultdict(lambda: np.zeros(6)))   # (ctx, rolepair) -> (ctx,q) -> [n,sx,sy,sxy,sxx,syy]
    for calls in runs:
        if any(x["correct"] is None for x in calls):
            continue
        u = (calls[0]["ctx"], calls[0]["q"])
        s = Q[u]
        for x in calls:
            s[f"acc_{x['type']}_n"] += 1
            s[f"acc_{x['type']}_c"] += x["correct"]
        src = [x for x in calls if x["n_preds"] == 0 and x["type"] != "F"]
        fin = next((x for x in calls if x["type"] == "F"), None)
        if len(src) >= 2:
            s["runs_k"] += 1
            s["k_sum"] += len(src)
            for a, b in combinations(src, 2):
                s["pairs"] += 1
                if not a["correct"] and not b["correct"]:
                    s["bw"] += 1
                    if a["ans"] and b["ans"] and a["ans"] == b["ans"]:
                        s["same_w"] += 1
        bysrc = {}
        for x in src:
            bysrc.setdefault(x["role"], x["correct"])
        for r1, r2 in combinations(sorted(bysrc), 2):
            v = PH[(u[0], r1, r2)][u]
            a, b = bysrc[r1], bysrc[r2]
            v += np.array([1, a, b, a * b, a, b], dtype=float)
        if fin is not None:
            is_math = fin["bench"] in K.MATH_BENCH
            # math: upstream answering nodes that gave a boxed answer (legacy definition); code: all answering nodes
            ups = [x for x in calls if x["role"] in fin["preds"] and (x["ans"] is not None or not is_math)]
            if src:
                s["src_runs"] += 1
                s["pass_src"] += int(any(x["correct"] for x in src))
                s["mean_src"] += float(np.mean([x["correct"] for x in src]))
                s["fin_on_src"] += fin["correct"]
            if not ups:
                s["F_noup_n"] += 1
                s["F_noup_c"] += fin["correct"]
            elif any(x["correct"] for x in ups):
                s["F_some_n"] += 1
                s["F_some_c"] += fin["correct"]
            else:
                s["F_allw_n"] += 1
                s["F_allw_c"] += fin["correct"]
                answers = {x["ans"] for x in ups if x["ans"] is not None}
                if len(answers) == 1 and all(x["ans"] is not None for x in ups):
                    s["copy_den"] += 1
                    s["copy_num"] += int(fin["ans"] in answers)
        s["runs"] += 1
    return dict(Q=Q, PH=PH)


def _ratio(S, a, b):
    return S[a] / S[b] if S.get(b) else None


def _metrics(S, phis):
    """S: summed stats; phis: list of (phi, n)."""
    out = {}
    for t in ANSWERING:
        out[f"acc_{t}"] = _ratio(S, f"acc_{t}_c", f"acc_{t}_n")
    out["p_both_wrong"] = _ratio(S, "bw", "pairs")
    out["same_wrong_given_both_wrong"] = _ratio(S, "same_w", "bw")
    w = sum(n for p, n in phis)
    rho = sum(p * n for p, n in phis) / w if w else None
    out["rho"] = rho
    kbar = _ratio(S, "k_sum", "runs_k")
    out["k_sources"] = kbar
    out["k_eff"] = kbar / (1 + (kbar - 1) * rho) if (rho is not None and kbar) else None
    out["pass_at_sources"] = _ratio(S, "pass_src", "src_runs")
    out["mean_source_acc"] = _ratio(S, "mean_src", "src_runs")
    out["finalizer_acc_src_runs"] = _ratio(S, "fin_on_src", "src_runs")
    out["headroom"] = (out["pass_at_sources"] - out["mean_source_acc"]) if out["pass_at_sources"] is not None else None
    out["realised_gain"] = (out["finalizer_acc_src_runs"] - out["mean_source_acc"]) \
        if out["finalizer_acc_src_runs"] is not None else None
    out["F_given_some_correct"] = _ratio(S, "F_some_c", "F_some_n")
    out["rescue_rate"] = _ratio(S, "F_allw_c", "F_allw_n")
    out["copy_rate"] = _ratio(S, "copy_num", "copy_den")
    out["w_self"] = 1 - out["copy_rate"] if out["copy_rate"] is not None else None
    return out


def _phis_from(mats, w=None):
    res = []
    for idx, mat in mats:
        tot = mat.sum(axis=0) if w is None else w[idx] @ mat
        n = tot[0]
        if n < 3:
            continue
        mx, my = tot[1] / n, tot[2] / n
        vx, vy = tot[4] / n - mx ** 2, tot[5] / n - my ** 2
        if vx <= 1e-12 or vy <= 1e-12:
            continue
        res.append(((tot[3] / n - mx * my) / np.sqrt(vx * vy), n))
    return res


def summarise_stats(st, B=0, seed=0):
    Q, PH = st["Q"], st["PH"]
    units = sorted(Q)
    uix = {u: i for i, u in enumerate(units)}
    names = sorted({k for v in Q.values() for k in v})
    M = np.array([[Q[u].get(k, 0.0) for k in names] for u in units], dtype=float).reshape(len(units), len(names))
    mats = []
    for key, per_q in PH.items():
        us = [u for u in per_q if u in uix]
        if us:
            mats.append((np.array([uix[u] for u in us]), np.array([per_q[u] for u in us])))
    S = dict(zip(names, M.sum(axis=0)))
    S = Counter({k: float(v) for k, v in S.items()})
    out = dict(runs=int(S["runs"]), source_pairs=int(S["pairs"]), copy_n=int(S["copy_den"]),
               rescue_n=int(S["F_allw_n"]))
    m = _metrics(S, _phis_from(mats))
    out.update({k: K.rnd(v) for k, v in m.items()})
    if B and units:
        strata = defaultdict(list)
        for i, u in enumerate(units):
            strata[u[0]].append(i)
        strata = [np.array(v) for v in strata.values()]
        boots = defaultdict(list)
        for ix in K.strat_boot_index(strata, B, seed):
            w = np.bincount(ix, minlength=len(units)).astype(float)
            Sb = Counter(dict(zip(names, w @ M)))
            mb = _metrics(Sb, _phis_from(mats, w))
            for k, v in mb.items():
                boots[k].append(v)
        out["ci"] = {k: K.rnd(K.pct_ci(v)) for k, v in boots.items() if any(x is not None for x in v)}
        out["n_questions"] = len(units)
    return out


def mechanism(nodes, B=1000, seed=0, by=("arm",)):
    """Metrics with question-bootstrap CIs per arm (or per any tuple of node fields)."""
    by_run = defaultdict(list)
    for x in nodes:
        by_run[x["run"]].append(x)
    groups = defaultdict(list)
    for calls in by_run.values():
        groups[tuple(calls[0][f] for f in by)].append(calls)
    out = {}
    for g, runs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        pend = sum(1 for calls in runs if any(x["correct"] is None for x in calls))
        st = per_run_stats(runs)
        d = summarise_stats(st, B, seed) if st["Q"] else dict(status="pending node grades")
        d["runs_pending_node_grades"] = pend
        out["/".join(map(str, g))] = d
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("jobsets", nargs="+")
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--B", type=int, default=0, help="bootstrap draws for CIs (0 = descriptive, legacy)")
    a = ap.parse_args()
    rep = {}
    for js in a.jobsets:
        rows = node_rows(js, a.limit)
        rep[js] = mechanism(rows, B=a.B) if a.B else analyse(rows)
        print(f"== {js}: {len(rows)} node answers")
        for arm, d in rep[js].items():
            print(f"  {arm:18s} runs {d['runs']:4d} | acc P/A/F {d.get('acc_P')}/{d.get('acc_A')}/{d.get('acc_F')} "
                  f"| pairs {d['source_pairs']} bothW {d.get('p_both_wrong')} rho {d.get('rho')} k {d.get('k_sources')} "
                  f"k_eff {d.get('k_eff')} | pass@src {d.get('pass_at_sources')} | F|some {d.get('F_given_some_correct')} "
                  f"rescue {d.get('rescue_rate')} copy {d.get('copy_rate')} (n={d['copy_n']})")
    if a.out:
        K.dump(rep, a.out)
        print("wrote", a.out)
