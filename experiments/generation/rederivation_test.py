#!/usr/bin/env python3
"""What the LLM Aggregator does with its inputs: the independent re-derivation test and candidate membership.

Read-only on the run records of the main design. It reads outputs/mas_runs/*/runs.jsonl.gz and, for mathematics, the
node grades and slim rows that the analysis cached under analysis/cache/. It writes nothing.

    python3 experiments/generation/rederivation_test.py            # question answering and mathematics, gpt-5-nano

Per task and effort level it prints:
  D. the independent re-derivation test (supplement, proofs for Proposition 3.3): the accuracy of the LLM Aggregator
     in the runs where all its answering in-neighbours are wrong, against the accuracy an independent derivation
     would have, estimated as the mean over those runs of the question's Direct Solver source accuracy in the
     OTHER runs of the question (leave-one-run-out);
  E. question answering: the share of LLM Aggregator answers that coincide with the answer of an answering
     in-neighbour, and the accuracy points that come from answers outside the candidate set.
     Mathematics (node answers are graded, not labelled): the accuracy points that come from correct answers of the
     LLM Aggregator given when every candidate is wrong, over its runs with at least one candidate.
Intervals: 95% percentile bootstrap over questions, stratified by context (2,000 draws).
"""
import gzip
import json
import pickle
import random
import sys
import zlib
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "outputs" / "mas_runs"
CACHE = ROOT / "analysis" / "cache"
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "outputs" / "graders" / "pydeps"))
EFFORTS = (("minimal", "min"), ("low", "low"), ("medium", "med"), ("high", "high"))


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


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def analyse(tag, runs, sa, ctx_of, labels=True):
    """runs: list of dict(run, q, role_set, shape, n, calls=[dict(role, type, preds, ok, lab, out)]);
    sa: {q: [0/1 ...]} for the single-agent prompt; ctx_of: {q: context}."""
    src_by_run = defaultdict(lambda: defaultdict(list))            # q -> run -> [ok] of A05 sources
    for r in runs:
        for c in r["calls"]:
            if c["type"] in "PAF" and not c["preds"] and c["role"].split("#")[0] == "A05":
                src_by_run[r["q"]][r["run"]].append(c["ok"])
    p_src = {q: mean(x for v in d.values() for x in v) for q, d in src_by_run.items()}
    qs = [q for q in sa if q in p_src]
    print(f"\n=== {tag}: {len(qs)} questions")
    # downstream answering nodes whose answering in-neighbours are all wrong
    ev = defaultdict(list)                                         # type -> [(ok, q, run)]
    member = [0, 0, 0]                                             # F runs with candidates, member, novel-and-correct
    cand = [0, 0]                                                  # F runs with candidates; all wrong and F correct
    for r in runs:
        by = {c["role"]: c for c in r["calls"]}
        for c in r["calls"]:
            if c["type"] not in "PAF" or not c["preds"]:
                continue
            au = [by[p] for p in c["preds"] if by[p]["type"] in "PAF"]
            if au and not any(u["ok"] for u in au):
                ev[c["type"]].append((c["ok"], r["q"], r["run"]))
            if c["type"] == "F" and au:
                cand[0] += 1
                cand[1] += int(bool(c["ok"]) and not any(u["ok"] for u in au))
            if labels and c["type"] == "F" and au:
                mem = c["lab"] in {u["lab"] for u in au}
                member[0] += 1
                member[1] += mem
                member[2] += int(c["ok"] and not mem)
    print("D. independent re-derivation test (all answering in-neighbours wrong):")
    for t, name in (("F", "LLM Aggregator"),):
        L = ev[t]
        if not L:
            continue
        obs, base = defaultdict(list), defaultdict(list)
        for ok, q, run in L:
            d = src_by_run.get(q)
            if not d:
                continue
            tot, n = sum(sum(v) for v in d.values()), sum(len(v) for v in d.values())
            own = d.get(run, [])
            if n - len(own) <= 0:
                continue
            obs[q].append(ok)
            base[q].append((tot - sum(own)) / (n - len(own)))
        w = {q: len(v) for q, v in obs.items()}
        tw = sum(w.values())
        o = sum(sum(v) for v in obs.values()) / tw
        b = sum(sum(v) for v in base.values()) / tw
        # event-weighted difference with a question bootstrap (ratio of sums)
        rng, strata, draws = random.Random(1), defaultdict(list), []
        for q in obs:
            strata[ctx_of[q]].append((sum(obs[q]) - sum(base[q]), w[q]))
        for _ in range(2000):
            num = den = 0.0
            for v in strata.values():
                for _ in range(len(v)):
                    a, ww = v[rng.randrange(len(v))]
                    num += a
                    den += ww
            draws.append(num / den)
        draws.sort()
        print(f"   {name}: {tw} events on {len(obs)} questions | observed rescue {o:.3f} | independent fresh derivation "
              f"{b:.3f} | observed minus independent {100 * (o - b):+.1f} [{100 * draws[50]:+.1f}, {100 * draws[1949]:+.1f}] points"
              f" | ratio {o / b:.2f}")
    if labels and member[0]:
        print(f"E. LLM Aggregator runs with at least one candidate: {member[0]} | its answer is one of the candidates' "
              f"{member[1] / member[0]:.3f} | correct with an answer outside the candidates {100 * member[2] / member[0]:.2f} "
              f"points of accuracy")
    if not labels and cand[0]:
        print(f"E. LLM Aggregator runs with at least one candidate: {cand[0]} | correct when every candidate is wrong "
              f"{100 * cand[1] / cand[0]:.2f} points of accuracy")


# ---------------------------------------------------------------------------------------------- QA (graded here)
def qa():
    from graders.extract import extract_answer_line
    from graders.qa_grader import normalize_answer
    from mas.grading import grade_text
    from mas.tasks import load_item
    items = {}

    def lab(t):
        a = extract_answer_line(t or "")
        return normalize_answer(a) if a else None

    def ok(bench, iid, text, trunc):
        if (bench, iid) not in items:
            items[(bench, iid)] = load_item(bench, iid)
        it = items[(bench, iid)]
        g = grade_text(bench, it["grader_item"], text, trunc, it.get("qa_titles"), "lenient", "answer_em")
        return int((g.get("score") or 0) >= 1.0)

    for eff, tag in EFFORTS:
        sa, ctx_of = defaultdict(list), {}
        for r in latest(RUNS / f"srcSA_Qn_{tag}" / "runs.jsonl.gz").values():
            if r["status"] == "completed" and (r.get("grade") or {}).get("score") is not None:
                j = r["job"]
                sa[j["item_id"]].append(int(r["grade"]["score"] >= 1))
                ctx_of[j["item_id"]] = f"{j['benchmark']}:{j['t_context']}"
        runs = []
        for js in (f"srcQ_R_{tag}", f"srcQ_T_{tag}"):
            for r in latest(RUNS / js / "runs.jsonl.gz").values():
                if r["status"] != "completed":
                    continue
                j = r["job"]
                calls = [dict(role=c["role"], type=c["type"], preds=c["preds"],
                              out=(c.get("usage") or {}).get("output_tokens", 0),
                              ok=ok(j["benchmark"], j["item_id"], c["output_text"], c["truncated"]) if c["type"] in "PAF" else None,
                              lab=lab(c["output_text"]) if c["type"] in "PAF" else None) for c in r["calls"]]
                runs.append(dict(run=r["run_id"], q=j["item_id"], role_set=j.get("role_set"), shape=j.get("shape"), n=j["n"],
                                 calls=calls))
                ctx_of.setdefault(j["item_id"], f"{j['benchmark']}:{j['t_context']}")
        analyse(f"QA, gpt-5-nano, {eff}", runs, sa, ctx_of, labels=True)


# ---------------------------------------------------------------------------------------------- mathematics (cached grades)
MATH_SETS = {"minimal": (["srcR_min_M", "srcT_min_M"], "srcSA_nano"), "low": (["srcR_low_M", "srcM_pilot_v2_low"], "srcSA_nano"),
             "medium": (["srcR_med_M", "srcT_med_M"], "srcSA_nano_med"), "high": (["srcR_high_M", "srcT_high_M"], "srcSA_nano_high")}


def cached_rows(js):
    p = CACHE / f"rows_{js}.pkl.gz"
    if not p.exists():
        return None
    st = (RUNS / js / "runs.jsonl.gz").stat()
    with gzip.open(p, "rb") as f:
        key, rows = pickle.load(f)
    if (key[0], key[1]) != (st.st_size, int(st.st_mtime)):
        print(f"   note: cache of {js} is older than its run records")
    return rows


def math():
    for eff, (mas, sa_js) in MATH_SETS.items():
        R = cached_rows(sa_js)
        if R is None:
            print(f"\n=== mathematics {eff}: cache of {sa_js} missing, skipped")
            continue
        sa, ctx_of = defaultdict(list), {}
        for r in R:
            if r["single"] and r["status"] == "completed" and r["effort"] == eff and r["bench"] in ("math", "omni_math") \
                    and r["score"] is not None:
                sa[r["q"]].append(int(r["score"] >= 1))
                ctx_of[r["q"]] = r["ctx"]
        runs = []
        for js in mas:
            rows, gp = cached_rows(js), CACHE / f"node_grades_math_{js}.json.gz"
            if rows is None or not gp.exists():
                print(f"   cache of {js} missing, skipped")
                continue
            with gzip.open(gp, "rt") as f:
                G = json.load(f)
            for r in rows:
                if r["status"] != "completed" or r["single"] or r["score"] is None or r["bench"] not in ("math", "omni_math"):
                    continue
                calls = []
                for c in r["calls"]:
                    if c["type"] == "F":
                        o = int(r["score"] >= 1)
                    elif c["type"] in "PA":
                        o = G.get(f"{r['run_id']}#{c['role']}", 0) if c.get("box") else 0
                    else:
                        o = None
                    calls.append(dict(role=c["role"], type=c["type"], preds=c["preds"], ok=o, lab=None, out=0))
                runs.append(dict(run=r["run_id"], q=r["q"], role_set=r["job"].get("role_set"), shape=r["job"].get("shape"),
                                 n=r["n"], calls=calls))
                ctx_of.setdefault(r["q"], r["ctx"])
        analyse(f"mathematics, gpt-5-nano, {eff}", runs, sa, ctx_of, labels=False)


if __name__ == "__main__":
    qa()
    math()
