"""Do role prompts diversify answers, and does that diversity survive reasoning effort?
No API calls.

Unit = a pair of SOURCE-node answers (answering nodes with no predecessors: they see only the task) on the same
question. Pair classes:
  * different roles, same run           -> what role prompts add on top of resampling
  * same role, same run                 -> only in homogeneous role-batch runs (aliases A05#1, A05#2, ...): pure
                                           resampling inside one run (the cleanest control)
  * same role, different runs           -> resampling (repeats, or the same role as a source in other graphs of the
                                           same group)
  * same role, same graph, repeat       -> strict resampling (r = 2)
Metrics per pair class: P(answers differ | both answered) [math only: normalised strings], P(both wrong),
P(different wrong answers | both wrong), P(exactly one correct) (= complementarity, the pass@2 headroom).
Role-diversity surplus = P(differ | different roles, same run) - P(differ | same role, other runs);
with role-batch data also surplus_H = P(differ | spec run, different roles) - P(differ | homogeneous run, same role).
Code: node correctness comes from the cluster node grades (node_code.py); answers are compared only when the grades
carry an output signature, otherwise the 'differ' metrics are None and complementarity is reported.
Intervals: question-level bootstrap stratified by context (B = 1000).

Command line of the effort-pilot tables (descriptive output):
    python analysis/role_diversity.py srcE_pilot_effort srcM_pilot_v2_low --out results/effort_pilot_role_diversity.json
"""
import argparse
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as K       # noqa: E402
import node_level as NL  # noqa: E402

CLASSES = ("different_roles_same_run", "same_role_same_run", "same_role_other_runs", "same_role_same_graph_repeat")


def norm(a):
    if not a:
        return None
    a = a.strip().replace(" ", "").replace("\\!", "").replace("\\,", "").replace("{,}", "").replace("\\left", "").replace("\\right", "")
    a = re.sub(r"\\text\{([^}]*)\}", r"\1", a)
    a = re.sub(r"\\d?frac\{([^}]*)\}\{([^}]*)\}", r"\1/\2", a)
    a = a.rstrip(".").lower()
    return a or None


def legacy_arm(r):
    if r["single"]:
        return None
    if r["config"]:
        return f"{r['structure']}/{r['config']}"
    return "v2-low/all-graphs"


def source_answers_from_nodes(nodes, require_answer=True):
    out = []
    for x in nodes:
        if x["n_preds"] or x["type"] == "F":
            continue
        is_math = x["bench"] in K.MATH_BENCH
        if is_math and require_answer and not x["ans"]:
            continue                       # legacy: sources without a boxed answer are skipped
        a = norm(x["ans"]) if is_math else x["ans"]
        out.append(dict(arm=x["arm"], ctx=x["ctx"], group=x["group"], q=x["q"], rep=x["rep"], run=x["run"],
                        graph=x["graph"], role=x["base_role"], alias=x["role"], ans=a, correct=x["correct"],
                        math=is_math))
    return out


def source_answers(jobset):
    """Legacy: math source answers of a job set (arm = legacy label)."""
    rows = [r for r in K.load_rows(jobset) if r["bench"] in K.MATH_BENCH]
    for r in rows:
        r["source"] = jobset
    return source_answers_from_nodes(NL.nodes_from_rows(rows, legacy_arm, jobset))


def classify_pairs(xs):
    """{class: [(a, b)]} for the source answers of one arm."""
    by_run, by_rq = defaultdict(list), defaultdict(list)
    for x in xs:
        by_run[x["run"]].append(x)
        by_rq[(x["group"], x["role"], x["q"])].append(x)
    P = {c: [] for c in CLASSES}
    for run in by_run.values():
        for a, b in combinations(run, 2):
            P["different_roles_same_run" if a["role"] != b["role"] else "same_role_same_run"].append((a, b))
    for v in by_rq.values():
        for a, b in combinations(v, 2):
            if a["run"] != b["run"]:
                P["same_role_other_runs"].append((a, b))
                if a["graph"] == b["graph"]:
                    P["same_role_same_graph_repeat"].append((a, b))
    return P


def _pair_vec(a, b):
    """[n, n_ans, differ, both_wrong, diff_wrong, exactly_one] for one pair (None-safe)."""
    if a["correct"] is None or b["correct"] is None:
        return None
    has = a["ans"] is not None and b["ans"] is not None
    bw = (not a["correct"]) and (not b["correct"])
    return np.array([1, has, has and a["ans"] != b["ans"], bw, bw and has and a["ans"] != b["ans"],
                     a["correct"] != b["correct"]], dtype=float)


def _stats(v):
    n, na, d, bw, dw, one = v
    return dict(n=int(n), p_differ=(d / na) if na else None, p_both_wrong=(bw / n) if n else None,
                p_diff_wrong_given_both_wrong=(dw / bw) if bw and na else None,
                p_exactly_one_correct=(one / n) if n else None)


def pair_stats(pairs):
    """Legacy summary (rounded to 3 decimals)."""
    vs = [v for v in (_pair_vec(a, b) for a, b in pairs) if v is not None]
    if not vs:
        return dict(n=0)
    s = _stats(np.sum(vs, axis=0))
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}


def analyse(rows):
    out = {}
    by_arm = defaultdict(list)
    for x in rows:
        if x["arm"] is not None:
            by_arm[x["arm"]].append(x)
    for arm, xs in sorted(by_arm.items()):
        P = classify_pairs(xs)
        out[arm] = {c: pair_stats(P[c]) for c in ("different_roles_same_run", "same_role_other_runs",
                                                   "same_role_same_graph_repeat")}
        if P["same_role_same_run"]:
            out[arm]["same_role_same_run"] = pair_stats(P["same_role_same_run"])
    return out


def diversity(xs, B=1000, seed=0, homog_xs=None):
    """Pair-class metrics, surplus and complementarity with question-bootstrap CIs (stratified by context).
    homog_xs: source answers of homogeneous runs of the same cells (surplus_H)."""
    P = classify_pairs(xs)
    if homog_xs:
        PH = classify_pairs(homog_xs)
        P["homog_same_role_same_run"] = PH["same_role_same_run"]
    perq = {c: defaultdict(lambda: np.zeros(6)) for c in P}
    for c, prs in P.items():
        for a, b in prs:
            v = _pair_vec(a, b)
            if v is not None:
                perq[c][(a["ctx"], a["q"])] += v

    def summarise(w=None):
        res = {}
        for c, d in perq.items():
            tot = np.zeros(6)
            for u, v in d.items():
                f = 1.0 if w is None else w.get(u, 0)
                if f:
                    tot += f * v
            res[c] = _stats(tot) if tot[0] else None
        dr, so = res.get("different_roles_same_run"), res.get("same_role_other_runs")
        res["surplus"] = (dr["p_differ"] - so["p_differ"]) if dr and so and dr["p_differ"] is not None \
            and so["p_differ"] is not None else None
        hh = res.get("homog_same_role_same_run")
        res["surplus_H"] = (dr["p_differ"] - hh["p_differ"]) if dr and hh and dr["p_differ"] is not None \
            and hh["p_differ"] is not None else None
        res["complementarity_surplus"] = (dr["p_exactly_one_correct"] - so["p_exactly_one_correct"]) \
            if dr and so else None
        return res

    est = summarise()
    units = sorted({u for d in perq.values() for u in d})
    out = {k: ({kk: K.rnd(vv) for kk, vv in v.items()} if isinstance(v, dict) else K.rnd(v)) for k, v in est.items()}
    if B and units:
        strata = defaultdict(list)
        for u in units:
            strata[u[0]].append(u)
        rng = np.random.default_rng(seed)
        boots = defaultdict(list)
        for _ in range(B):
            w = Counter()
            for lst in strata.values():
                for i in rng.integers(0, len(lst), len(lst)):
                    w[lst[i]] += 1
            r = summarise(w)
            for k, v in r.items():
                if isinstance(v, dict):
                    for kk in ("p_differ", "p_exactly_one_correct", "p_both_wrong"):
                        boots[f"{k}.{kk}"].append(v.get(kk))
                elif k in ("surplus", "surplus_H", "complementarity_surplus"):
                    boots[k].append(v)
        out["ci"] = {k: K.rnd(K.pct_ci(v)) for k, v in boots.items() if any(x is not None for x in v)}
        out["n_questions"] = len(units)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("jobsets", nargs="+")
    ap.add_argument("--out", default=None)
    ap.add_argument("--B", type=int, default=0)
    a = ap.parse_args()
    rep = {}
    for js in a.jobsets:
        rows = source_answers(js)
        if a.B:
            by = defaultdict(list)
            for x in rows:
                by[x["arm"]].append(x)
            rep[js] = {arm: diversity(xs, a.B) for arm, xs in sorted(by.items(), key=lambda kv: str(kv[0])) if arm}
        else:
            rep[js] = analyse(rows)
        print(f"== {js}: {len(rows)} source answers")
        for arm, d in rep[js].items():
            print(f"  {arm:20s}")
            for k, v in d.items():
                print(f"     {k:28s} {v}")
    if a.out:
        K.dump(rep, a.out)
        print("wrote", a.out)
