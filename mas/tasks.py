"""Question items: pool manifests + problem text + grader item, for the five benchmarks of the paper.

An Item is a dict:
    id, benchmark, category (math|code|qa), task, t_context, pool, task_text (the TASK block of the user message),
    code_target (stdin for Codeforces), qa_set (hotpotqa|musique), grader_item (graders schema; None for code,
    whose tests are attached at grading time), qa_titles (HotpotQA/MuSiQue paragraph titles in render order).
Task text formats are the ones the frozen role library was written for.
"""
import csv
import gzip
import json
import sys
from functools import lru_cache

from .config import CATEGORY, DATA, MANIFEST_FILE, PDATA, POOL_MANIFESTS, PKG_ROOT, bench_key
from .roles import render_qa_paragraphs, split_sentences

if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))


# ---------------------------------------------------------------------- manifests
@lru_cache(maxsize=None)
def manifest(bench):
    """All assigned rows of a benchmark manifest: {item_id: row}."""
    b = bench_key(bench)
    rows = {}
    with open(POOL_MANIFESTS / MANIFEST_FILE[b]) as fh:
        for r in csv.DictReader(fh):
            if r["status"] == "assigned":
                rows[r["item_id"]] = r
    return rows


def pool_items(bench, pools, task=None, t_context=None):
    """Item ids of the given pool(s), in the frozen pool_rank order (deterministic)."""
    pools = {pools} if isinstance(pools, str) else set(pools)
    rows = [r for r in manifest(bench).values() if r["pool"] in pools
            and (task is None or r["task"] == task) and (t_context is None or r["t_context"] == t_context)]
    rows.sort(key=lambda r: (r["t_context"], r["pool"], int(r["pool_rank"] or 0), r["item_id"]))
    return [r["item_id"] for r in rows]


# ---------------------------------------------------------------------- raw loaders (cached)
@lru_cache(maxsize=None)
def _parquet_rows(path):
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


@lru_cache(maxsize=None)
def _jsonl_lines(path):
    with open(path) as fh:
        return fh.read().splitlines()


@lru_cache(maxsize=None)
def _cf_statements():
    out = {}
    p = DATA / "cf_statements.jsonl.gz"
    if p.exists():
        for line in gzip.open(p, "rt"):
            r = json.loads(line)
            out[r["id"]] = r
    return out


@lru_cache(maxsize=None)
def _qa():
    out = {}
    p = DATA / "qa_items.jsonl.gz"
    if p.exists():
        for line in gzip.open(p, "rt"):
            r = json.loads(line)
            out[r["id"]] = r
    return out


# ---------------------------------------------------------------------- per-benchmark item builders
def _math_item(iid):
    from graders import math_gold_from_solution
    _, s, split, i = iid.split("/")
    fn = f"math_{s}.parquet" if split == "train" else f"mathtest_{s}.parquet"
    r = _parquet_rows(str(PDATA / fn))[int(i)]
    return r["problem"], dict(id=iid, answer=math_gold_from_solution(r["solution"]) or "")


def _omni_item(iid):
    kind, k = iid.split("/")
    if kind == "omni":
        r = json.loads(_jsonl_lines(str(PDATA / "omni_rule.jsonl"))[int(k)])
    else:
        r = _parquet_rows(str(PDATA / "omni.parquet"))[int(k)]
    return r["problem"], dict(id=iid, answer=str(r["answer"]))


def _cf_text(p):
    return "Solve the following competitive programming problem in Python 3.\n\n" + _cf_body(p)


def _cf_body(p):
    """Statement body as the single-agent code prompt renders it (the text after 'Problem: ')."""
    ex = p.get("examples") or []
    if isinstance(ex, str):
        import ast
        ex = ast.literal_eval(ex)
    exs = "\n\n".join(f"Input:\n{e['input']}\nOutput:\n{e['output']}" for e in ex)
    note = p.get("note")
    return (f"{p['title']}\n\n"
            f"Time limit: {p['time_limit']} seconds. Memory limit: {int(float(p['memory_limit']))} MB.\n\n"
            f"{p['description']}\n\nInput\n{p['input_format']}\n\nOutput\n{p['output_format']}\n\n"
            f"Examples\n{exs}" + (f"\n\nNote\n{note}" if note and note != "None" else ""))


def _cf_item(iid):
    pid = iid[3:]
    p = _cf_statements().get(pid)
    if p is None:
        raise KeyError(f"no Codeforces statement for {iid}; run python -m mas.fetch_data cf")
    return _cf_text(p), None, _cf_body(p)


def _hotpot_item(iid):
    r = _qa().get(iid)
    if r is None:
        raise KeyError(f"no HotpotQA context for {iid}; run python -m mas.fetch_data qa")
    ctx = r["context"]
    plist = list(zip(ctx["title"], ctx["sentences"]))
    sf = r["supporting_facts"]
    text = (f"Answer the question using the numbered paragraphs below.\n\n{render_qa_paragraphs(plist)}\n\n"
            f"Question: {r['question']}")
    gi = dict(id=iid, answer=r["answer"], supporting_facts=[[t, int(s)] for t, s in zip(sf["title"], sf["sent_id"])],
              context=[[t, list(s)] for t, s in plist])
    return text, gi, [t for t, _ in plist]


def _musique_item(iid):
    r = _qa().get(iid)
    if r is None:
        raise KeyError(f"no MuSiQue context for {iid}; run python -m mas.fetch_data qa")
    paras = r["paragraphs"]
    plist = [(p["title"], split_sentences(p["paragraph_text"])) for p in paras]
    text = (f"Answer the question using the numbered paragraphs below.\n\n{render_qa_paragraphs(plist)}\n\n"
            f"Question: {r['question']}")
    gi = dict(id=iid, answer=r["answer"], answer_aliases=list(r.get("answer_aliases") or []),
              supporting_paragraphs=[k + 1 for k, p in enumerate(paras) if p.get("is_supporting")])
    return text, gi, [t for t, _ in plist]


def load_item(bench, iid):
    b = bench_key(bench)
    cat = CATEGORY[b]
    row = manifest(b).get(iid, {})
    item = dict(id=iid, benchmark=b, category=cat, task=row.get("task"), t_context=row.get("t_context"),
                pool=row.get("pool"), code_target=None, qa_set=None, qa_titles=None)
    if b == "math":
        item["task_text"], item["grader_item"] = _math_item(iid)
    elif b == "omni_math":
        item["task_text"], item["grader_item"] = _omni_item(iid)
    elif b == "codeforces":
        item["task_text"], item["grader_item"], item["problem_text"] = _cf_item(iid)
        item["code_target"] = "stdin"
    if cat == "math":
        item["problem_text"] = item["task_text"]
    if b == "hotpotqa":
        item["task_text"], item["grader_item"], item["qa_titles"] = _hotpot_item(iid)
        item["qa_set"] = "hotpotqa"
    elif b == "musique":
        item["task_text"], item["grader_item"], item["qa_titles"] = _musique_item(iid)
        item["qa_set"] = "musique"
    if cat == "qa":
        item["qa_question"], item["qa_paragraphs"] = qa_prescreen_fields(iid)
        # the numbered paragraph block exactly as MAS nodes see it (task_text between the header and the question)
        tt = item["task_text"]
        item["qa_numbered"] = tt[tt.index("\n\n") + 2: tt.rindex("\n\nQuestion: ")]
    return item


def qa_prescreen_fields(iid):
    """(question, paragraphs) exactly as the pre-screen built them (prescreen.py build_items): HotpotQA
    "Title: t\n" + "".join(sentences); MuSiQue "Title: t\n" + paragraph_text. Used by the single-agent QA prompt."""
    r = _qa()[iid]
    if "context" in r:
        ctx = r["context"]
        paras = [f"Title: {t}\n{''.join(s)}" for t, s in zip(ctx["title"], ctx["sentences"])]
    else:
        paras = [f"Title: {p['title']}\n{p['paragraph_text']}" for p in r["paragraphs"]]
    return r["question"], paras
