"""Code-node correctness for the node-level metrics and role diversity on the C fold: export the code blocks of
answering P/A nodes of code runs, grade them in the sandbox with the graders package, and import the grades into a
cache read by node_level.py.
The Finalizer's grade is the run's own grade (already graded), so F nodes are not exported. runs.jsonl.gz is never
modified (grades go to analysis/cache/node_grades_code_<jobset>.json.gz).

Commands (from the repository root; step 2 runs on the host that has the sandbox):

  1. export:
       python analysis/node_code.py export --jobset srcC_pilot_v2_low --out outputs/graders/srcC_pilot_v2_low/nodes_shard.jsonl
     (one grade-file row per P/A node; key = "<run_id>#<role>"; text preprocessed exactly like the run-level export,
      i.e. mas.grading.code_text_for_grading; --types P A by default; --jobset may be repeated; nothing is written
      for nodes already in the cache unless --all)
  2. grade (same procedure as graders/README.md, "Grading the code runs of a job set"; items file = the Codeforces
     tests of the job set,
     e.g. srcC_pilot_v2_low.jsonl.gz -- the effort pilot and the replay batches reuse the v2 questions, so the v2
     items file covers them; fetch others with graders.tools.fetch_cf_tests):
       python3 -m graders selfcheck
       python3 -m graders grade-file shard.jsonl graded.jsonl --items srcC_pilot_v2_low.jsonl.gz --parallel 15
  3. import:
       python analysis/node_code.py import --jobset srcC_pilot_v2_low --graded outputs/graders/srcC_pilot_v2_low/nodes_graded.jsonl
  4. re-run  python analysis/run_all.py   (node_level / role_diversity pick the grades up).

Size: srcC_pilot_v2_low 13,171, srcE_pilot_effort (C) 5,048, srcT_min_C 15,764, srcR_min_C 19,129 P/A nodes; about
6 to 14 grades per second on 16 CPUs.

Node "answers" for code (copy rate, same-wrong, role diversity): code_signature() = behaviour on the hidden tests
(AC / first failing test + output / error kind); the Finalizer's comes from the run grade (finalizer_signatures).

Majority voting on code (ladder L1): every single-agent sample is run on the problem's PUBLIC examples (the
statement's Examples, as shown in the prompt) in the sandbox by analysis/code_sc_sig.py (same sandbox and limits as
the grader); signature = hash of the per-example (status, normalised stdout). `export-sa` -> `public-items` -> sandbox ->
`import-sa` writes one JSON line {"run_id", "signature", ...} per SA sample to
analysis/cache/code_sc_signatures/<jobset>.jsonl; ladder.py votes over signatures (largest cluster, earliest
sample on ties; samples without a program do not vote). Hidden-test correctness is the existing run grade.
"""
import argparse
import gzip
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as K        # noqa: E402
import node_level as NL   # noqa: E402


def export(jobsets, out, types=("P", "A"), all_=False, sa=False):
    from mas.grading import code_text_for_grading
    from mas.harness import latest_runs
    n, by = 0, Counter()
    with open(out, "w") as f:
        for js in jobsets:
            cache = {} if all_ else NL.load_cache(js, "code")
            for r in latest_runs(K.OUT / js / "runs.jsonl.gz").values():
                j = r["job"]
                if r["status"] != "completed" or j["benchmark"] not in K.CODE_BENCH:
                    continue
                if sa:
                    if not j.get("single"):
                        continue
                    # same preprocessing as the run-level export (graders.tools.mas_code)
                    fin = r.get("final") or {}
                    text, fixed = code_text_for_grading(fin.get("text") or "")
                    trunc = fin.get("truncated") in (True, "True", "true", 1)
                    f.write(json.dumps(dict(benchmark=j["benchmark"], item_ref=j["item_id"], response_text=text,
                                            response_meta=dict(status="incomplete" if trunc else "completed"),
                                            key=r["run_id"], extra=dict(run_id=r["run_id"], jobset=js,
                                                                        config=j.get("config"), repeat=j.get("repeat"),
                                                                        opening_fence_repaired=fixed)),
                                       ensure_ascii=False) + "\n")
                    n += 1
                    continue
                if j.get("single"):
                    continue
                for c in r["calls"]:
                    if c["type"] not in types:
                        continue
                    key = NL.node_key(r["run_id"], c["role"])
                    if key in cache:
                        continue
                    text, fixed = code_text_for_grading(c.get("output_text") or "")
                    f.write(json.dumps(dict(benchmark=j["benchmark"], item_ref=j["item_id"], response_text=text,
                                            response_meta=dict(status="incomplete" if c.get("truncated") else "completed"),
                                            key=key, extra=dict(run_id=r["run_id"], role=c["role"], jobset=js,
                                                                mode="lenient", opening_fence_repaired=fixed)),
                                       ensure_ascii=False) + "\n")
                    n += 1
                    by[(js, c["type"])] += 1
    print("exported", n, dict(by), "->", out)
    return n


def code_signature(status, failure_type, det):
    """Behavioural 'answer' of a graded program on the hidden tests, the code analogue of the boxed answer:
    None (no gradable program), "AC" (all correct programs are one answer), otherwise a hash of the observed failure:
    WA -> (first failing test, its output prefix as the grader reports it), TLE/RE/MLE/KILLED -> (verdict, tests
    passed before it). The Codeforces grader stops at the first failing test, so two wrong programs count as the same
    answer when they fail at the same test with the same output (or the same error kind). The detail string is cut to
    300 chars, as in the run-level grade records, so Finalizer and node signatures are comparable."""
    if status != "ok":
        return None
    det = det or {}
    v = det.get("verdict") or ("AC" if failure_type is None else failure_type)
    if v == "AC":
        return "AC"
    key = [v, det.get("n_passed")] + ([str(det.get("detail"))[:300]] if v == "WA" else [])
    return hashlib.sha1(json.dumps(key).encode("utf-8", "replace")).hexdigest()[:16]


def finalizer_signatures(jobset, cache):
    """Add the Finalizer's signature (from the run's own grade) under the F node key; returns the count."""
    from mas.harness import latest_runs
    n = 0
    for r in latest_runs(K.OUT / jobset / "runs.jsonl.gz").values():
        j = r["job"]
        if r["status"] != "completed" or j["benchmark"] not in K.CODE_BENCH or j.get("single"):
            continue
        g = r.get("grade") or {}
        if g.get("status") in (None, "pending_code"):
            continue
        for c in r["calls"]:
            if c["type"] == "F":
                cache[NL.node_key(r["run_id"], c["role"])] = dict(
                    source="run_grade", score=g.get("score") or 0.0, status=g.get("status"),
                    failure_type=g.get("failure_type"), verdict=(g.get("details") or {}).get("verdict"),
                    n_passed=(g.get("details") or {}).get("n_passed"),
                    signature=code_signature(g.get("status"), g.get("failure_type"), g.get("details")))
                n += 1
    return n


def import_(jobset, graded):
    cache = NL.load_cache(jobset, "code")
    st = Counter()
    op = gzip.open if str(graded).endswith(".gz") else open
    with op(graded, "rt") as f:
        for line in f:
            if not line.strip():
                continue
            g = json.loads(line)
            ex = g.get("extra") or {}
            if ex.get("jobset") not in (None, jobset):
                continue
            if g.get("status") == "infra_failure":   # never a grade (q = null); stays pending for a re-run
                st[("infra_failure", None)] += 1
                continue
            key = g.get("key") or NL.node_key(ex["run_id"], ex["role"])
            det = g.get("details") or {}
            cache[key] = dict(score=g.get("score") or 0.0, status=g.get("status"), failure_type=g.get("failure_type"),
                              verdict=det.get("verdict"), n_passed=det.get("n_passed"), n_tests=det.get("n_tests"),
                              max_time=det.get("max_time"), tle_rerun=det.get("tle_rerun"),
                              signature=code_signature(g.get("status"), g.get("failure_type"), det))
            st[(g.get("status"), g.get("failure_type"))] += 1
    nf = finalizer_signatures(jobset, cache)
    NL.save_cache(jobset, "code", cache)
    print("imported", sum(st.values()), "node grades for", jobset, dict(st), "+", nf, "Finalizer signatures")


def public_items(shard, out, hidden_items=K.ROOT / "outputs/graders/cf_items/srcC_pilot_v2_low.jsonl.gz"):
    """Public-example items for code_sc_sig.py: the Examples of each problem statement (exactly what the prompt
    shows, mas.tasks), with the hidden item's checker and limits. Returns the problem ids without examples."""
    import ast
    from mas import tasks as T
    hid = {}
    with gzip.open(hidden_items, "rt") as f:
        for line in f:
            it = json.loads(line)
            hid[it["id"]] = it
    want = sorted({json.loads(line)["item_ref"][3:] for line in open(shard) if line.strip()})
    st, rows, missing = T._cf_statements(), [], []
    for pid in want:
        p = st.get(pid) or T._cf_prescreen(pid) or {}
        ex = p.get("examples") or []
        if isinstance(ex, str):
            ex = ast.literal_eval(ex)
        h = hid.get(pid) or {}
        if not ex:
            missing.append(pid)
            continue
        rows.append(dict(id=pid, official_tests=[dict(input=e["input"], output=e["output"]) for e in ex],
                         generated_checker=h.get("generated_checker"), time_limit=h.get("time_limit") or p.get("time_limit"),
                         memory_limit=h.get("memory_limit") or p.get("memory_limit"), input_mode=h.get("input_mode")))
    with gzip.open(out, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(len(want), "problems;", len(rows), "with public examples; missing", missing)
    return missing


def import_sa(signatures):
    """Cluster signature rows (scratch sig_job.py output) -> cache/code_sc_signatures/<jobset>.jsonl, one line per SA
    sample {run_id, signature, ...}; ladder.py votes over `signature` (None = no program / not runnable: no vote).
    Infra failures are not written (re-run them); per job set the file is rewritten (last row per run_id wins)."""
    rows, st = {}, Counter()
    for line in open(signatures):
        if line.strip():
            d = json.loads(line)
            st[(d.get("jobset"), d.get("status"))] += 1
            if d.get("status") == "infra_failure":
                continue
            rows.setdefault(d["jobset"], {})[d["run_id"]] = d
    outdir = K.CACHE / "code_sc_signatures"
    outdir.mkdir(exist_ok=True)
    for js, rs in rows.items():
        with open(outdir / f"{js}.jsonl", "w") as f:
            for d in rs.values():
                f.write(json.dumps(dict(run_id=d["run_id"], signature=d.get("signature"), status=d.get("status"),
                                        config=d.get("config"), item=d.get("item"), repeat=d.get("repeat"),
                                        statuses=d.get("statuses"), public_pass=d.get("public_pass"),
                                        pass_all_public=d.get("pass_all_public"), n_examples=d.get("n_examples"),
                                        tle_rerun=d.get("tle_rerun"))) + "\n")
        print("wrote", len(rs), "signatures ->", outdir / f"{js}.jsonl")
    print(dict(st))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--jobset", action="append", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--types", nargs="*", default=["P", "A"])
    e.add_argument("--all", action="store_true", help="also re-export nodes already in the cache")
    s = sub.add_parser("export-sa", help="SA sample texts for the code SC-selection signatures (placeholder)")
    s.add_argument("--jobset", action="append", required=True)
    s.add_argument("--out", required=True)
    i = sub.add_parser("import")
    i.add_argument("--jobset", required=True)
    i.add_argument("--graded", required=True)
    pi = sub.add_parser("public-items", help="public-example items (statement Examples) for code_sc_sig.py")
    pi.add_argument("--shard", required=True)
    pi.add_argument("--out", required=True)
    t = sub.add_parser("import-sa", help="cluster public-example signatures -> cache/code_sc_signatures/")
    t.add_argument("--signatures", required=True)
    a = ap.parse_args()
    if a.cmd == "export":
        export(a.jobset, a.out, tuple(a.types), a.all)
    elif a.cmd == "export-sa":
        export(a.jobset, a.out, sa=True)
    elif a.cmd == "public-items":
        public_items(a.shard, a.out)
    elif a.cmd == "import-sa":
        import_sa(a.signatures)
    else:
        import_(a.jobset, a.graded)
