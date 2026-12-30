"""Code grader: Codeforces. All execution happens in the sandbox (sandbox.py).

Item schema
  codeforces     {"id", "official_tests": [{"input","output"}], "generated_checker": str|None,
                  "time_limit": seconds, "memory_limit": MB,
                  optional "generated_tests": [{"input","output"}] or "generated_tests_path": parquet/jsonl file
                  (open-r1 `generated_tests` rows; filtered by "problem_id" == item id when the column exists)}

Verdict -> result:  AC -> score 1, ok.  WA/TLE/RE/MLE -> score 0, ok, failure_type = verdict
                    (the program ran and failed: a model failure, scored 0).
                    no code block -> score 0, model_failure "no_code".
                    HARNESS_ERROR / launch error / host timeout / no result line -> infra_failure (retried).
"""

import json

from .extract import extract_code
from .math_grader import InfraError
from .sandbox import Limits, default_images, get_backend


def _load_generated_tests(item):
    if item.get("generated_tests") is not None:
        return list(item["generated_tests"])
    path = item.get("generated_tests_path")
    if not path:
        return []
    pid = item.get("id")
    if str(path).endswith(".jsonl"):
        rows = [json.loads(line) for line in open(path)]
    else:
        import pyarrow.parquet as pq
        t = pq.read_table(path)
        if "problem_id" in t.column_names and pid is not None:
            import pyarrow.compute as pc
            t = t.filter(pc.equal(t["problem_id"], pid))
        rows = t.to_pylist()
    rows = [r for r in rows if r.get("problem_id", pid) == pid]
    rows.sort(key=lambda r: r.get("test_case_i", 0))
    return [dict(input=r["input"], output=r["output"]) for r in rows]


def cf_job(item, code, opts):
    tests = [dict(input=t["input"], output=t["output"]) for t in (item.get("official_tests") or [])]
    if opts.cf_use_generated_tests:
        tests += _load_generated_tests(item)
    if not tests:
        raise InfraError("Codeforces item %s has no tests" % item.get("id"))
    tl = item.get("time_limit") or 2.0
    job = dict(mode="cf", code=code, tests=tests, checker=item.get("generated_checker"),
               time_limit=tl, memory_limit=item.get("memory_limit") or 256, tl_mult=opts.cf_tl_mult,
               mem_mult=opts.cf_mem_mult, checker_timeout=opts.cf_checker_timeout_s, fsize_mb=opts.cf_fsize_mb,
               early_stop=opts.early_stop)
    per_test = tl * opts.cf_tl_mult + (opts.cf_checker_timeout_s if item.get("generated_checker") else 0) + 1.0
    n_run = len(tests)
    lim = Limits(cpus=1, memory_mb=1024, tmpfs_mb=256, pids=256,
                 host_timeout_s=min(3600.0, 90.0 + per_test * n_run))
    big = sum(len(t["input"]) + len(t["output"]) for t in tests)
    if big > 200 * 2 ** 20:  # very large test sets (generated tests) need more runner memory
        lim.memory_mb = 1024 + int(2.5 * big / 2 ** 20)
        lim.tmpfs_mb = 256 + int(big / 2 ** 20)
    return job, lim


_INFRA_VERDICTS = {"HARNESS_ERROR"}


def execute(benchmark, item, code, opts, backend=None, images=None):
    """Run one program in the sandbox. Returns (verdict_dict, infra_error or None)."""
    if benchmark != "codeforces":
        raise ValueError(benchmark)
    backend = backend or get_backend()
    images = images or default_images(backend.name)
    job, lim = cf_job(item, code, opts)
    image = images["codeforces"]
    out = backend.run(job, image, lim)
    info = dict(backend=out.backend, image=image, wall_s=out.wall_s)
    if out.launch_error:
        return info, "launch_error: " + out.launch_error
    if out.host_timeout:
        return info, "host_timeout after %ss" % lim.host_timeout_s
    if out.result is None:
        if out.rc == 137:
            # killed (container memory cap / OOM killer) before the runner could report: the caller retries once
            # to rule out a transient host problem; a repeat is a model failure (memory blow-up)
            info.update(rc=137, stderr=out.stderr_tail[-200:])
            return dict(info, verdict="KILLED"), None
        return info, "no result line (rc=%s): %s" % (out.rc, out.stderr_tail[-300:])
    res = dict(out.result)
    res.update(info)
    if res.get("verdict") in _INFRA_VERDICTS:
        return res, "harness_error: %s" % res.get("detail")
    return res, None


def grade_code(benchmark, item, text, opts, backend=None, images=None):
    """Returns (score, status, failure_type, details) or raises InfraError."""
    code, xinfo = extract_code(text, accept_unclosed=opts.code_accept_unclosed, accept_unfenced=opts.code_accept_unfenced)
    det = dict(extraction=xinfo["source"], n_blocks=xinfo["n_blocks"])
    if "trimmed_lines" in xinfo:
        det["unfenced_trimmed_lines"] = xinfo["trimmed_lines"]
    if code is None or not code.strip():
        return 0.0, "model_failure", "no_code", det
    res, infra = execute(benchmark, item, code, opts, backend, images)
    if not infra and res.get("verdict") == "KILLED":  # confirm once before blaming the program
        res, infra = execute(benchmark, item, code, opts, backend, images)
        det["killed_confirmed"] = not infra and res.get("verdict") == "KILLED"
    if not infra and opts.tle_confirm and res.get("verdict") == "TLE":  # confirm a TLE once (timing noise)
        first = res
        res, infra = execute(benchmark, item, code, opts, backend, images)
        det["tle_rerun"] = dict(first_verdict="TLE", first_max_time=first.get("max_time"),
                                rerun_verdict=None if infra else res.get("verdict"))
    if infra:
        raise InfraError(infra)
    det.update({k: v for k, v in res.items() if k not in ("results",)})
    if "results" in res:
        det["results_head"] = res["results"][:20]
    v = res["verdict"]
    if v == "AC":
        return 1.0, "ok", None, det
    return 0.0, "ok", v, det
