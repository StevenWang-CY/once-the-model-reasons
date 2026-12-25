#!/usr/bin/env python3
"""Analysis of the generation experiment: structures built to generate a new answer, against majority voting.

Per task (Q = multi-hop QA, 128 questions; M = mathematics subset, 128 questions) and effort level, paired by question:
  PM - MV4       partition-and-merge (4 calls) minus majority voting over 4 single-agent samples (the paper's L1, k = 4)
  PM - MV4-SC    minus majority voting over 4 scaffolded single calls (the prompt-matched vote)
  SC - SA        one scaffolded call minus one single-agent call (what the three-step scaffold adds inside one call)
  DB - MV7       two-round debate (7 calls) minus majority voting over 7 single-agent samples (QA only)
  N              the LLM Aggregator answering alone, and N - SA (QA only)
Majority voting is the paper's: plurality over answer classes, averaged over all size-k subsets of the stored
single-agent samples (analysis/ladder.sc_acc). Intervals: percentile bootstrap over questions, stratified by
context (B = 2000). `upper` is the one-sided 95% bound; `p` tests H0: difference >= +3 points.

Reads the run records through analysis (row caches of the e3 job sets are written to analysis/cache/, as
for every analysed job set; the answer-class cache is not rewritten). Writes results/generation.json and generation.md.

Usage: python3 experiments/generation/analyze.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "analysis"))
import common as K      # noqa: E402
import ladder as LD     # noqa: E402

SHORT = {"minimal": "min", "low": "low", "medium": "med", "high": "high"}
TASK = {"Q": "question answering", "M": "mathematics"}
DELTA, B = 0.03, 2000


def rows_of(js):
    if not K.jobset_exists(js):
        return []
    return [r for r in K.load_rows(js) if r["status"] == "completed" and r["score"] is not None]


def per_q(rows):
    d = defaultdict(list)
    for r in rows:
        d[(r["ctx"], r["q"])].append(float(r["score"]))
    return {u: float(np.mean(v)) for u, v in d.items()}, {u: len(v) for u, v in d.items()}


def vote_units(rows, k):
    """{(ctx, q): expected accuracy of the plurality vote over k of the samples} for single-call rows."""
    from graders.extract import last_boxed
    by = defaultdict(list)
    for r in rows:
        by[(r["ctx"], r["q"])].append(r)
    out = {}
    for u, rs in by.items():
        rs = sorted(rs, key=lambda r: r["rep"])
        if len(rs) < k:
            continue
        if rs[0]["bench"] in K.MATH_BENCH:
            labels = LD.answer_classes([(last_boxed(r["final_text"] or "") or "").strip() or None for r in rs])
        else:
            labels = [K.qa_label(r["final_text"]) for r in rs]
        out[u] = LD.sc_acc(np.array([r["score"] for r in rs], dtype=float), labels, k)
    return out


def boot(A, Bq, seed=4):
    us = sorted(u for u in A if u in Bq and A[u] is not None and Bq[u] is not None)
    if len(us) < 16:
        return None
    d = np.array([A[u] - Bq[u] for u in us], dtype=float)
    strata = defaultdict(list)
    for i, u in enumerate(us):
        strata[u[0]].append(i)
    strata = [np.array(v) for v in strata.values()]
    rng = np.random.default_rng(seed)
    bs = np.array([d[np.concatenate([s[rng.integers(0, len(s), len(s))] for s in strata])].mean() for _ in range(B)])
    return dict(diff=float(d.mean()), lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)),
                upper95=float(np.quantile(bs, .95)), p_nonsup=float((1 + int((bs >= DELTA).sum())) / (B + 1)),
                n=len(us), a=float(np.mean([A[u] for u in us])), b=float(np.mean([Bq[u] for u in us])))


def cost_matched(sa, k_star):
    """{unit: vote accuracy at the cost-matched k}: linear interpolation between floor and ceil k (as ladder L1-cost),
    k clipped to [1, K]."""
    out = {}
    for u, v in sa.items():
        kt = min(max(k_star, 1.0), float(len(v["scores"])))
        kf, kc = int(np.floor(kt)), int(np.ceil(kt))
        a, b = LD.sc_acc(v["scores"], v["labels"], kf), LD.sc_acc(v["scores"], v["labels"], kc)
        if a is not None and b is not None:
            out[u] = (1 - (kt - kf)) * a + (kt - kf) * b
    return out


def ladder_check(task, effort, pm_units, mv4):
    """Validation: the vote used here must be the ladder's L1 at k = n = 4 on the same questions. Recomputes the
    ladder's n = 4 units from the stored MAS rungs (LD.mas_rungs) and L1 there (SC-k4 of LD.sa_units, as in
    LD.ladder_cell); returns the question counts, whether the PM questions are the n = 4 units (QA: all 128) or
    within them (mathematics at minimal to medium: the 128-question subset of 286), max |L1 - MV4| on the PM
    questions and both means there."""
    Q, _, _, _ = LD.mas_rungs(task, effort, "nano")
    units = set()
    for d in Q.values():
        units |= {(c, q) for (c, n, q) in d if n == 4}
    sa, _ = LD.sa_units(task, effort, "nano")
    l1 = {u: LD.sc_acc(sa[u]["scores"], sa[u]["labels"], 4) for u in units if u in sa}
    common = set(pm_units) & set(l1)
    dev = max((abs(l1[u] - mv4[u]) for u in common), default=float("nan"))
    return dict(pm_questions=len(pm_units), ladder_n4_units=len(units), same_questions=set(pm_units) == units,
                pm_within_ladder=set(pm_units) <= units,
                max_abs_diff=dev, ladder_L1_mean=float(np.mean([l1[u] for u in common])) if common else None,
                mv4_mean=float(np.mean([mv4[u] for u in common])) if common else None)


def ci(b):
    return "" if b is None else f"{100 * b['diff']:+.1f} [{100 * b['lo']:+.1f}, {100 * b['hi']:+.1f}]"


def main():
    res, L = {}, []
    for task in ("Q", "M"):
        for effort in SHORT:
            e = SHORT[effort]
            pm, npm = per_q(rows_of(f"e3_PM_{task}_{e}"))
            sc_rows = rows_of(f"e3_SC_{task}_{e}")
            sc, _ = per_q(sc_rows)
            sa, _ = LD.sa_units(task, effort, "nano")
            sa_mean = {u: float(v["scores"].mean()) for u, v in sa.items()}
            mv4 = {u: LD.sc_acc(v["scores"], v["labels"], 4) for u, v in sa.items()}
            cell = dict(task=task, effort=effort, pm_runs=sum(npm.values()), pm_questions=len(pm), sc_samples=len(sc_rows))
            cell["PM-MV4"] = boot(pm, mv4)
            cell["PM-MV4SC"] = boot(pm, vote_units(sc_rows, 4))
            cell["SC-SA"] = boot(sc, sa_mean)
            cell["PM-SA"] = boot(pm, sa_mean)
            if pm:
                cell["check"] = ladder_check(task, effort, pm, mv4)
                pm_cost = np.mean([r["cost"] for r in rows_of(f"e3_PM_{task}_{e}")])
                sa_cost = np.mean([v["cost"] for u, v in sa.items() if u in pm])
                cell["k_cost"] = float(pm_cost / sa_cost)
                cell["PM-MVcost"] = boot(pm, cost_matched({u: v for u, v in sa.items() if u in pm}, cell["k_cost"]))
            if task == "Q":
                db, ndb = per_q(rows_of(f"e3_DB_Q_{e}"))
                nn, nnr = per_q(rows_of(f"e3_N_Q_{e}"))
                sa7 = dict(sa)
                if effort == "high":            # MV7 at high needs the four extra single-agent samples
                    extra = defaultdict(list)
                    for r in rows_of("e3_SAtop_Q_high"):
                        extra[(r["ctx"], r["q"])].append(r)
                    sa7 = {}
                    for u, v in sa.items():
                        rs = sorted(extra.get(u, []), key=lambda r: r["rep"])
                        sa7[u] = dict(scores=np.concatenate([v["scores"], [r["score"] for r in rs]]),
                                      labels=list(v["labels"]) + [K.qa_label(r["final_text"]) for r in rs])
                mv7 = {u: LD.sc_acc(v["scores"], v["labels"], 7) for u, v in sa7.items() if len(v["scores"]) >= 7}
                cell.update(db_runs=sum(ndb.values()), n_runs=sum(nnr.values()))
                cell["DB-MV7"] = boot(db, mv7)
                cell["N-SA"] = boot(nn, sa_mean)
            res[f"{task}|{effort}"] = cell
    L += ["# Structures built to generate, against majority voting (experiments/generation/analyze.py)", "",
          "Percent; 95% bootstrap intervals over questions, stratified by context. `upper`: one-sided 95% bound; "
          "`p`: H0 difference >= +3 points.", "",
          "| task | effort | PM runs | PM acc | MV4 acc | PM - MV4 | upper | p | PM - MV4-SC | SC - SA (one call) |",
          "|---|---|---:|---:|---:|---|---:|---:|---|---|"]
    for c in res.values():
        b = c["PM-MV4"]
        if b is None:
            L.append(f"| {TASK[c['task']]} | {c['effort']} | {c['pm_runs']} | | | (no data) | | | | |")
            continue
        L.append(f"| {TASK[c['task']]} | {c['effort']} | {c['pm_runs']} | {100 * b['a']:.1f} | {100 * b['b']:.1f} | {ci(b)} | "
                 f"{100 * b['upper95']:+.1f} | {b['p_nonsup']:.4f} | {ci(c['PM-MV4SC'])} | {ci(c['SC-SA'])} |")
    L += ["", "Cost-matched vote (k* = dollars of one PM run / dollars of one single-agent call, interpolated):", "",
          "| task | effort | k* | PM - MV(k*) |", "|---|---|---:|---|"]
    for c in res.values():
        if c.get("PM-MVcost"):
            L.append(f"| {TASK[c['task']]} | {c['effort']} | {c['k_cost']:.1f} | {ci(c['PM-MVcost'])} |")
    L += ["", "Validation: MV4 against the ladder's L1 (k = n = 4) on the stored n = 4 units:", "",
          "| task | effort | PM questions | ladder n=4 units | same set | PM within | max abs diff | ladder L1 | MV4 |",
          "|---|---|---:|---:|---|---|---:|---:|---:|"]
    for c in res.values():
        v = c.get("check")
        if v:
            L.append(f"| {TASK[c['task']]} | {c['effort']} | {v['pm_questions']} | {v['ladder_n4_units']} | "
                     f"{v['same_questions']} | {v['pm_within_ladder']} | {v['max_abs_diff']:.2g} | {100 * v['ladder_L1_mean']:.2f} | {100 * v['mv4_mean']:.2f} |")
    L += ["", "| QA effort | DB runs | DB acc | MV7 acc | DB - MV7 | N acc | N - SA |", "|---|---:|---:|---:|---|---:|---|"]
    for c in res.values():
        if c["task"] == "Q" and (c.get("DB-MV7") or c.get("N-SA")):
            d, n = c.get("DB-MV7"), c.get("N-SA")
            L.append(f"| {c['effort']} | {c.get('db_runs', 0)} | {'' if d is None else format(100 * d['a'], '.1f')} | "
                     f"{'' if d is None else format(100 * d['b'], '.1f')} | {ci(d)} | "
                     f"{'' if n is None else format(100 * n['a'], '.1f')} | {ci(n)} |")
    text = "\n".join(L) + "\n"
    print(text)
    (HERE.parents[1] / "results" / "generation.md").write_text(text)
    (HERE.parents[1] / "results" / "generation.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
