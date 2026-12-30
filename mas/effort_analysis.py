"""Analysis of the effort pilot: effort allocation inside the DAG.

Unit of pairing = (context, question): every arm (structure x config E1..E7, single-agent low / medium, CoT-SC)
ran the same 32 questions per context. Quality of an arm on a unit = mean score over its repeats / samples.
Intervals: paired bootstrap over questions, stratified by context (2,000 draws, percentile 95%).

Reports
  1. per fold / context / structure / config: quality, $/run, tokens, calls, truncation (call level, final)
  2. paired differences vs E2 (all low) and vs E1 (all minimal), per structure, pooled per fold and overall
  3. cost-quality Pareto table incl. single agent; math adds CoT-SC majority vote k=1..8 (low) / k=1..4 (medium)
     from all size-k subsets of the samples (Math-Verify equivalence classes, ties -> earliest sample);
     cost of SC-k = k x mean single-sample cost
  4. criteria for a mixed-effort configuration, PASS/FAIL per fold and overall:
       (a) a mixed config X (E3-E7) with quality >= E2 - 1 pt (point) and CI lower >= -3 pt, at cost <= 70% of E2
           (same structure);
       (b) a mixed config X and another MAS arm Y in the fold (any structure / config) with cost ratio X/Y in
           [0.85, 1.15], quality X - Y >= +3 pt and CI lower > 0;
       (c) such an X does not lose to the cost-comparable single-agent / CoT-SC points (cost within +-15%, or the
           nearest one in log cost if none): for each, X - point >= -1 pt and the CI upper bound >= 0
           (not significantly worse). The strict variant (point estimate >= 0) is reported alongside.
     PASS = some X meets [(a) or (b)] and (c).
  5. execution noise from the r=2 repeats (single-run variance) per structure / config, and SA sample variance.
Duplicated configs (identical per-node effort maps for a given context x structure, e.g. E5 == E1 when V has no
A/S/C node) are run and listed in `duplicate_configs`.

Usage: python -m mas.effort_analysis [--jobset srcE_pilot_effort] [--math-only] [--out FILE]
"""
import argparse
import json
import math
import random
from collections import Counter, defaultdict
from itertools import combinations

from . import config as C
from .harness import latest_runs

MIXED = ["E3", "E4", "E5", "E6", "E7"]
CONFIGS = ["E1", "E2"] + MIXED
B_DEFAULT = 2000


def load(jobset):
    rows = []
    for r in latest_runs(C.OUT / jobset / "runs.jsonl.gz").values():
        j = r["job"]
        g = r.get("grade") or {}
        rows.append(dict(fold=j["fold"], ctx=f"{j['benchmark']}:{j['t_context']}", bench=j["benchmark"],
                         structure=j.get("structure"), config=j.get("config"), q=j["item_id"], rep=j["repeat"],
                         single=bool(j.get("single")), effort=j.get("effort"), node_effort=j.get("node_effort"),
                         score=g.get("score"), gstatus=g.get("status"), status=r["status"], cost=r["cost_usd"],
                         tok=r["in_tok"] + r["out_tok"], out_tok=r["out_tok"], reasoning=r.get("reasoning_tok", 0),
                         calls=r["n_calls"], trunc=r["n_truncated"],
                         fin_trunc=bool((r.get("final") or {}).get("truncated")),
                         text=(r.get("final") or {}).get("text") if j.get("single") else None))
    return rows


def arm_of(x):
    return f"SA-{x['effort']}" if x["single"] else f"{x['structure']}/{x['config']}"


# ---------------------------------------------------------------------- 1. descriptive table
def describe(rows):
    by = defaultdict(list)
    for x in rows:
        by[(x["fold"], x["ctx"], arm_of(x))].append(x)
        by[(x["fold"], "ALL", arm_of(x))].append(x)
    out = {}
    for (f, c, a), xs in sorted(by.items()):
        sc = [x["score"] for x in xs if x["score"] is not None]
        out.setdefault(f, {}).setdefault(c, {})[a] = dict(
            runs=len(xs), scored=len(sc), quality=round(sum(sc) / len(sc), 4) if sc else None,
            usd_per_run=round(sum(x["cost"] for x in xs) / len(xs), 6), tok_per_run=round(sum(x["tok"] for x in xs) / len(xs)),
            reasoning_tok_per_run=round(sum(x["reasoning"] or 0 for x in xs) / len(xs)),
            calls_per_run=round(sum(x["calls"] for x in xs) / len(xs), 2),
            call_trunc_rate=round(sum(x["trunc"] for x in xs) / max(1, sum(x["calls"] for x in xs)), 4),
            final_trunc_rate=round(sum(x["fin_trunc"] for x in xs) / len(xs), 4),
            grade_status=dict(Counter(x["gstatus"] for x in xs)))
    return out


def duplicate_configs(rows):
    maps = defaultdict(dict)
    for x in rows:
        if not x["single"] and x["node_effort"]:
            maps[(x["ctx"], x["structure"])][x["config"]] = tuple(sorted(x["node_effort"].items()))
    out = {}
    for (c, s), m in sorted(maps.items()):
        inv = defaultdict(list)
        for cfg, key in m.items():
            inv[key].append(cfg)
        d = [sorted(v) for v in inv.values() if len(v) > 1]
        if d:
            out[f"{c}/{s}"] = d
    return out


# ---------------------------------------------------------------------- unit-level quality / cost
def unit_tables(rows):
    """q[arm][(ctx, q)] = mean score; cost[arm][(ctx, q)] = mean $ per run (MAS) or per sample (SA)."""
    qs, cs = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    for x in rows:
        a = arm_of(x)
        u = (x["ctx"], x["q"])
        cs[a][u].append(x["cost"])
        if x["score"] is not None:
            qs[a][u].append(x["score"])
    Q = {a: {u: sum(v) / len(v) for u, v in d.items()} for a, d in qs.items()}
    Cc = {a: {u: sum(v) / len(v) for u, v in d.items()} for a, d in cs.items()}
    return Q, Cc


def sc_curves(rows, effort, kmax):
    """Math CoT-SC: per unit, accuracy of majority vote over every size-k subset of the samples, k=1..kmax."""
    from .grading import _init_worker  # noqa: F401  (sys.path for graders)
    import sys
    if str(C.PKG_ROOT) not in sys.path:
        sys.path.insert(0, str(C.PKG_ROOT))
    from graders.extract import last_boxed
    from graders.math_grader import math_verify_equal
    by = defaultdict(list)
    for x in rows:
        if x["single"] and x["effort"] == effort and x["score"] is not None:
            by[(x["ctx"], x["q"])].append(x)
    out = {k: {} for k in range(1, kmax + 1)}
    for u, xs in by.items():
        xs = sorted(xs, key=lambda x: x["rep"])
        n = len(xs)
        box = [last_boxed(x["text"] or "") for x in xs]
        eq = [[False] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if box[i] and box[j]:
                    eq[i][j] = (i == j or box[i].strip() == box[j].strip()
                                or (j > i and math_verify_equal(box[i], "\\boxed{%s}" % box[j])[0]))
        for i in range(n):
            for j in range(i):
                eq[i][j] = eq[i][j] or eq[j][i]
                eq[j][i] = eq[i][j]
        for k in range(1, min(kmax, n) + 1):
            accs = []
            for sub in combinations(range(n), k):
                cand = [i for i in sub if box[i]]
                if not cand:
                    accs.append(xs[sub[0]]["score"])
                    continue
                classes = []
                for i in cand:
                    for c in classes:
                        if eq[c[0]][i]:
                            c.append(i)
                            break
                    else:
                        classes.append([i])
                classes.sort(key=lambda c: (-len(c), c[0]))
                accs.append(xs[classes[0][0]]["score"])
            out[k][u] = sum(accs) / len(accs)
    return out


# ---------------------------------------------------------------------- paired bootstrap
def paired(QA, QB, units, B=B_DEFAULT, seed=0, CA=None, CB=None):
    """Mean of A - B over units (both scored), stratified bootstrap over questions within contexts."""
    us = [u for u in units if u in QA and u in QB]
    if not us:
        return None
    strata = defaultdict(list)
    for u in us:
        strata[u[0]].append(u)
    d = {u: QA[u] - QB[u] for u in us}
    est = sum(d.values()) / len(us)
    rng = random.Random(seed)
    bs = []
    for _ in range(B):
        tot, n = 0.0, 0
        for c, lst in strata.items():
            for _ in lst:
                tot += d[rng.choice(lst)]
                n += 1
        bs.append(tot / n)
    bs.sort()
    out = dict(diff=round(est, 4), ci=[round(bs[int(0.025 * B)], 4), round(bs[int(0.975 * B) - 1], 4)], n_units=len(us))
    if CA is not None and CB is not None:
        ca = sum(CA[u] for u in us) / len(us)
        cb = sum(CB[u] for u in us) / len(us)
        out.update(cost_A=round(ca, 6), cost_B=round(cb, 6), cost_ratio=round(ca / cb, 3) if cb else None)
    return out


def mean_over(D, units):
    us = [u for u in units if u in D]
    return (sum(D[u] for u in us) / len(us)) if us else None


# ---------------------------------------------------------------------- main analysis
def analyse(jobset, math_only=False, B=B_DEFAULT):
    rows = [x for x in load(jobset) if x["status"] == "completed"]
    folds = sorted({x["fold"] for x in rows})
    Q, Cc = unit_tables(rows)
    rep = dict(jobset=jobset, math_only=math_only, n_runs=len(rows),
               n_scored=sum(1 for x in rows if x["score"] is not None),
               grade_status=dict(Counter(x["gstatus"] for x in rows)),
               cost_usd=round(sum(x["cost"] for x in rows), 4),
               describe=describe(rows), duplicate_configs=duplicate_configs(rows))
    # CoT-SC (math): virtual arms with per-unit quality and cost
    sa_cost = {e: {} for e in ("low", "medium")}
    for e in ("low", "medium"):
        a = f"SA-{e}"
        for u, c in (Cc.get(a) or {}).items():
            sa_cost[e][u] = c
    math_rows = [x for x in rows if x["fold"] == "M"]
    for e, kmax in (("low", 8), ("medium", 4)):
        curves = sc_curves(math_rows, e, kmax)
        for k, d in curves.items():
            Q[f"SC-{e}-k{k}"] = d
            Cc[f"SC-{e}-k{k}"] = {u: k * sa_cost[e][u] for u in d if u in sa_cost[e]}
    structures = sorted({x["structure"] for x in rows if not x["single"]})
    rep["folds"] = {}
    scopes = [(f, [f]) for f in folds]
    if not math_only and len(folds) > 1:
        scopes.append(("overall", folds))
    for name, fs in scopes:
        units = sorted({(x["ctx"], x["q"]) for x in rows if x["fold"] in fs})
        if math_only and name == "C":
            rep["folds"][name] = dict(status="pending code grading")
            continue
        scored_units = [u for u in units if any(u in Q.get(f"{s}/E2", {}) for s in structures)]
        if not scored_units:
            rep["folds"][name] = dict(status="no scored runs yet")
            continue
        R = dict(n_units=len(scored_units))
        mas_arms = [f"{s}/{c}" for s in structures for c in CONFIGS]
        sa_arms = [a for a in Q if a.startswith("SA-") or (a.startswith("SC-") and set(fs) == {"M"})]
        if set(fs) != {"M"}:
            sa_arms = [a for a in sa_arms if a.startswith("SA-")]   # CoT-SC voting only defined for math
        # 2. paired differences
        R["vs_E2"], R["vs_E1"] = {}, {}
        for s in structures:
            for cfg in CONFIGS:
                a = f"{s}/{cfg}"
                if cfg != "E2":
                    R["vs_E2"][a] = paired(Q.get(a, {}), Q.get(f"{s}/E2", {}), scored_units, B, 11, Cc.get(a), Cc.get(f"{s}/E2"))
                if cfg != "E1":
                    R["vs_E1"][a] = paired(Q.get(a, {}), Q.get(f"{s}/E1", {}), scored_units, B, 12, Cc.get(a), Cc.get(f"{s}/E1"))
        # 3. Pareto table
        pts = []
        for a in mas_arms + sa_arms:
            q = mean_over(Q.get(a, {}), scored_units)
            c = mean_over(Cc.get(a, {}), scored_units)
            if q is not None and c is not None:
                pts.append(dict(arm=a, quality=round(q, 4), usd_per_question=round(c, 6)))
        for p in pts:
            p["pareto"] = not any(o["quality"] >= p["quality"] and o["usd_per_question"] <= p["usd_per_question"]
                                  and (o["quality"] > p["quality"] or o["usd_per_question"] < p["usd_per_question"])
                                  for o in pts)
        R["pareto_table"] = sorted(pts, key=lambda p: p["usd_per_question"])
        cost_of = {p["arm"]: p["usd_per_question"] for p in pts}
        # 4. criteria
        crit = dict(a=[], b=[], c={})
        for s in structures:
            e2 = f"{s}/E2"
            for cfg in MIXED:
                x = f"{s}/{cfg}"
                d = R["vs_E2"].get(x)
                if d and d.get("cost_ratio") is not None and d["diff"] >= -0.01 and d["ci"][0] >= -0.03 \
                        and d["cost_ratio"] <= 0.70:
                    crit["a"].append(dict(X=x, vs=e2, **d))
        for s in structures:
            for cfg in MIXED:
                x = f"{s}/{cfg}"
                if x not in cost_of:
                    continue
                for y in mas_arms:
                    if y == x or y not in cost_of:
                        continue
                    ratio = cost_of[x] / cost_of[y]
                    if 0.85 <= ratio <= 1.15:
                        d = paired(Q.get(x, {}), Q.get(y, {}), scored_units, B, 13)
                        if d and d["diff"] >= 0.03 and d["ci"][0] > 0:
                            crit["b"].append(dict(X=x, Y=y, cost_ratio=round(ratio, 3), **d))
        candidates = sorted({c["X"] for c in crit["a"] + crit["b"]})
        sa_pts = [a for a in sa_arms if a in cost_of]
        for x in candidates:
            near = [a for a in sa_pts if 0.85 <= cost_of[x] / cost_of[a] <= 1.15]
            if not near and sa_pts:
                near = [min(sa_pts, key=lambda a: abs(math.log(cost_of[x] / cost_of[a])))]
            comps = []
            for a in near:
                d = paired(Q.get(x, {}), Q.get(a, {}), scored_units, B, 14)
                if d:
                    comps.append(dict(point=a, cost_ratio=round(cost_of[x] / cost_of[a], 3), **d,
                                      not_worse=(d["diff"] >= -0.01 and d["ci"][1] >= 0), strict=d["diff"] >= 0))
            crit["c"][x] = dict(comparisons=comps, passes=bool(comps) and all(c["not_worse"] for c in comps),
                                passes_strict=bool(comps) and all(c["strict"] for c in comps))
        passing = [x for x in candidates if crit["c"][x]["passes"]]
        R["criteria"] = crit
        R["verdict"] = dict(PASS=bool(passing), passing_configs=passing,
                            line=(f"{name}: PASS ({', '.join(passing)})" if passing else
                                  f"{name}: FAIL ((a): {len(crit['a'])} config(s), (b): {len(crit['b'])} pair(s), "
                                  f"(c) passed by none of {candidates or 'no candidates'})"))
        # 5. noise
        noise = {}
        rep_cells = defaultdict(dict)
        for x in rows:
            if x["fold"] in fs and not x["single"] and x["score"] is not None:
                rep_cells[(arm_of(x), x["ctx"], x["q"])][x["rep"]] = x["score"]
        for a in mas_arms:
            prs = [(v[1], v[2]) for (aa, *_), v in rep_cells.items() if aa == a and 1 in v and 2 in v]
            if prs:
                noise[a] = dict(pairs=len(prs), var_single_run=round(sum((p - q) ** 2 / 2 for p, q in prs) / len(prs), 4),
                                disagree=round(sum(p != q for p, q in prs) / len(prs), 3))
        allp = [(v[1], v[2]) for v in rep_cells.values() if 1 in v and 2 in v]
        if allp:
            noise["pooled_MAS"] = dict(pairs=len(allp), var_single_run=round(sum((p - q) ** 2 / 2 for p, q in allp) / len(allp), 4))
        for e in ("low", "medium"):
            by = defaultdict(list)
            for x in rows:
                if x["fold"] in fs and x["single"] and x["effort"] == e and x["score"] is not None:
                    by[(x["ctx"], x["q"])].append(x["score"])
            vs = [sum((v - sum(l) / len(l)) ** 2 for v in l) / (len(l) - 1) for l in by.values() if len(l) > 1]
            if vs:
                noise[f"SA-{e}_within_question_var"] = round(sum(vs) / len(vs), 4)
        R["noise"] = noise
        rep["folds"][name] = R
    rep["verdict_lines"] = [r["verdict"]["line"] for r in rep["folds"].values() if isinstance(r, dict) and "verdict" in r]
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobset", default="srcE_pilot_effort")
    ap.add_argument("--math-only", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or str(C.OUT / ("pilot_E_report_math_only.json" if a.math_only else "pilot_E_report.json"))
    if not a.math_only:
        pend = sum(1 for x in load(a.jobset) if x["gstatus"] == "pending_code")
        if pend:
            raise SystemExit(f"{pend} runs still pending code grading; use --math-only (pilot_E_report.json is written "
                             "only after code grading is complete)")
    rep = analyse(a.jobset, a.math_only)
    with open(out, "w") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False)
    print("wrote", out)
    for line in rep["verdict_lines"]:
        print(line)
