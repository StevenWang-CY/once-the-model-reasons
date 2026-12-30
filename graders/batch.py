"""Batch / parallel grading with resumable JSONL output.

    grade_batch(records, options=None, parallel=8, out_path=None, backend=None, images=None, progress=True)

records: iterable of dicts {"benchmark", "item", "response_text", optional "response_meta", optional "key",
         optional "extra" (copied to the output row)}.
Math / QA records are graded in a process pool (Math-Verify's SIGALRM timeouts need a main thread; a hung
SymPy call cannot block the batch). Code records are graded in a thread pool; each thread drives one sandbox
execution, and the backend's semaphore caps concurrent containers at `parallel`.
With out_path, every result is appended as one JSON line (with its key); rows whose key is already present
with a non-infra status are skipped (resume). Infra failures are re-attempted on the next run.
"""

import concurrent.futures as cf
import hashlib
import json
import multiprocessing as mp
import os
import sys
import threading

from .core import CODE, canonical, grade, item_id
from .options import GraderOptions


def record_key(rec, opts):
    h = hashlib.sha1()
    h.update(canonical(rec["benchmark"]).encode())
    h.update(b"|" + str(item_id(rec["item"])).encode())
    h.update(b"|" + (rec.get("response_text") or "").encode("utf-8", "replace"))
    h.update(b"|" + json.dumps(rec.get("response_meta", {}).get("status")).encode())
    h.update(b"|" + opts.fingerprint().encode())
    return h.hexdigest()


def _grade_one(args):
    rec, opts = args
    return grade(rec["benchmark"], rec["item"], rec.get("response_text"), rec.get("response_meta"), opts)


def _init_worker(paths):
    for p in reversed(paths):
        if p not in sys.path:
            sys.path.insert(0, p)


def grade_batch(records, options=None, parallel=8, out_path=None, backend=None, images=None, progress=True):
    opts = options or GraderOptions()
    records = list(records)
    for r in records:
        r.setdefault("key", record_key(r, opts))
    done = {}
    if out_path and os.path.exists(out_path):
        for line in open(out_path):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("status") != "infra_failure":
                done[row["key"]] = row
    todo = [r for r in records if r["key"] not in done]
    lock = threading.Lock()
    results = dict(done)
    fh = open(out_path, "a") if out_path else None
    n_total = len(todo)
    count = [0]

    def emit(rec, res):
        res = dict(res, key=rec["key"])
        if rec.get("extra"):
            res["extra"] = rec["extra"]
        with lock:
            results[rec["key"]] = res
            if fh:
                fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                fh.flush()
            count[0] += 1
            if progress and (count[0] % 100 == 0 or count[0] == n_total):
                print("  graded %d/%d" % (count[0], n_total), flush=True)

    code_recs = [r for r in todo if canonical(r["benchmark"]) in CODE]
    other = [r for r in todo if canonical(r["benchmark"]) not in CODE]
    try:
        if other:
            ctx = mp.get_context("spawn")
            with cf.ProcessPoolExecutor(max_workers=max(1, min(parallel, os.cpu_count() or 2)), mp_context=ctx,
                                        initializer=_init_worker, initargs=(list(sys.path),)) as ex:
                futs = {ex.submit(_grade_one, (r, opts)): r for r in other}
                for f in cf.as_completed(futs):
                    r = futs[f]
                    try:
                        res = f.result()
                    except Exception as e:  # noqa: BLE001 - worker crash: infrastructure, not the model
                        res = dict(benchmark=canonical(r["benchmark"]), item_id=item_id(r["item"]), score=None,
                                   status="infra_failure", failure_type="worker_crash", details=dict(error=repr(e)[:300]),
                                   attempts=1)
                    emit(r, res)
        if code_recs:
            from .sandbox import get_backend
            be = backend or get_backend(max_parallel=parallel)

            def go(r):
                emit(r, grade(r["benchmark"], r["item"], r.get("response_text"), r.get("response_meta"), opts,
                              backend=be, images=images))

            with cf.ThreadPoolExecutor(max_workers=parallel) as ex:
                list(ex.map(go, code_recs))
    finally:
        if fh:
            fh.close()
    return [results[r["key"]] for r in records]
