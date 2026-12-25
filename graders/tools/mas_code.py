"""Bridge between the MAS executor's run logs (outputs/mas_runs/<jobset>/runs.jsonl.gz) and code grading in the
sandbox, which may run on another host than the executor:

  1. export:   python -m graders.tools.mas_code export --jobset srcC_pilot --items ITEMS.jsonl.gz --out shard.jsonl
     Picks completed runs whose grade.status is "pending_code" (optionally also "infra_failure" with --retry-infra),
     applies the preprocessing of the lenient grading mode (mas.grading.code_text_for_grading) and writes grade-file
     rows that reference the item by id.
  2. grade:    python -m graders grade-file shard.jsonl graded.jsonl --items ITEMS.jsonl.gz --backend apptainer
  3. import:   python -m graders.tools.mas_code import --jobset srcC_pilot --graded graded.jsonl
     Appends one updated record per run to runs.jsonl.gz (last record wins), with a compact grade (score, status,
     failure type, selected details), so `python -m mas status` and the analysis pick the grades up. Refuses while
     `mas run --jobset <jobset>` is still writing the file.
"""

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[2]
CODE = ("codeforces",)


def _mas():
    if str(PKG_ROOT) not in sys.path:
        sys.path.insert(0, str(PKG_ROOT))
    from mas import config as C
    from mas.grading import code_text_for_grading
    from mas.harness import append_runs, latest_runs
    return C, code_text_for_grading, append_runs, latest_runs


def export(jobset, out, retry_infra=False, mode=None, runs=None, statuses=None):
    C, lenient, _, latest_runs = _mas()
    mode = mode or C.GRADING_MODE
    path = runs or C.OUT / jobset / "runs.jsonl.gz"
    want = set(statuses) if statuses else {"pending_code"} | ({"infra_failure"} if retry_infra else set())
    n, by = 0, Counter()
    with open(out, "w") as f:
        for r in latest_runs(path).values():
            b = r["job"]["benchmark"]
            if r["status"] != "completed" or b not in CODE or (r.get("grade") or {}).get("status") not in want:
                continue
            fin = r["final"]
            text = fin.get("text")
            fixed = False
            if mode == "lenient":
                text, fixed = lenient(text)
            trunc = fin.get("truncated") in (True, "True", "true", 1)
            f.write(json.dumps(dict(benchmark=b, item_ref=r["job"]["item_id"], response_text=text,
                                    response_meta=dict(status="incomplete" if trunc else "completed"), key=r["run_id"],
                                    extra=dict(run_id=r["run_id"], mode=mode, opening_fence_repaired=fixed)),
                               ensure_ascii=False) + "\n")
            n += 1
            by[b] += 1
    print("exported", n, dict(by), "->", out)
    return n


KEEP = ("n_tests", "n_passed", "max_time", "truncated", "error", "verdict", "pass_at_1x_tl", "extraction",
        "tle_rerun", "killed_confirmed", "detail")


def import_(jobset, graded, force=False, runs=None):
    C, _, append_runs, latest_runs = _mas()
    if not force and subprocess.run(["pgrep", "-f", "mas run --jobset %s( |$)" % jobset], capture_output=True).returncode == 0:
        sys.exit("mas run --jobset %s is still running; import after it finishes (or --force)" % jobset)
    path = runs or C.OUT / jobset / "runs.jsonl.gz"
    last = latest_runs(path)
    rows = {}
    for line in open(graded):
        g = json.loads(line)
        rows[(g.get("extra") or {}).get("run_id") or g["key"]] = g   # last line per run wins
    out, st = [], Counter()
    for rid, g in rows.items():
        r = last.get(rid)
        if r is None:
            continue
        det = g.get("details") or {}
        keep = {k: (str(det[k])[:300] if k in ("detail", "error") else det[k]) for k in KEEP if k in det}
        keep["opening_fence_repaired"] = (g.get("extra") or {}).get("opening_fence_repaired", False)
        r = dict(r)
        r["grade"] = dict(score=g["score"], status=g["status"], failure_type=g["failure_type"],
                          mode=(g.get("extra") or {}).get("mode"), details=keep, grader_version=g.get("grader_version"),
                          options=g.get("options_fingerprint"), graded_with=det.get("backend"))
        out.append(r)
        st[(g["status"], g["failure_type"])] += 1
    append_runs(path, out)
    print("imported", len(out), "grades into", path)
    print(dict(st))
    return len(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--jobset", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--retry-infra", action="store_true")
    e.add_argument("--statuses", nargs="*", help="grade statuses to export instead (e.g. ok model_failure for a cross-check)")
    i = sub.add_parser("import")
    i.add_argument("--jobset", required=True)
    i.add_argument("--graded", required=True)
    i.add_argument("--force", action="store_true")
    for x in (e, i):
        x.add_argument("--runs", help="runs.jsonl.gz path (default outputs/mas_runs/<jobset>/runs.jsonl.gz)")
    a = ap.parse_args(argv)
    if a.cmd == "export":
        export(a.jobset, a.out, a.retry_infra, runs=a.runs, statuses=a.statuses)
    else:
        import_(a.jobset, a.graded, a.force, runs=a.runs)


if __name__ == "__main__":
    main()
