"""Single grading interface.

    grade(benchmark, item, response_text, response_meta=None, options=None) -> dict

Returned dict:
    benchmark      canonical benchmark name
    item_id        item id (from item["id"])
    score          float in [0, 1], or None for an infrastructure failure
    status         "ok"             an answer / program was extracted and judged (score may be 0: wrong answer,
                                    WA/TLE/RE...)
                   "model_failure"  the response has no gradable answer (no closed \\boxed{}, no code block, no
                                    Answer line / supporting facts, empty or truncated-to-nothing output). Score is
                                    the native failure score (0, except the pre-screen full-text fallback).
                   "infra_failure"  grading could not be carried out (API call failed so there is no response,
                                    sandbox launch error, harness exception, host timeout, missing dependency).
                                    score = None (q = null) and the caller must retry / re-run.
    failure_type   None if score == 1; otherwise e.g. wrong_answer, partial, no_answer, no_code, WA, TLE, RE, MLE,
                   KILLED, api_error, launch_error, harness_error, ...
    details        extraction + per-metric details (e.g. HotpotQA answer/sp/joint EM-F1-P-R, CF tests passed)
    attempts       number of grading attempts (infra retries are automatic, at most options.max_infra_retries)
    grader_version, options_fingerprint

`response_meta` (optional) is the API record: {"status": "completed"|"incomplete"|"api_error"|..., ...}.
  * status "api_error" (or response_text None) -> infra_failure "api_error" (no response exists; re-run the call).
  * status "incomplete" (max_output_tokens reached): the partial text IS graded (running out of output tokens is a
    model failure scored natively); details.truncated = True.
"""

import time

from .options import GraderOptions

GRADER_VERSION = "graders-1.0.0 (2026-10-07)"

ALIASES = {
    "math": "math", "hendrycks_math": "math", "math500": "math",
    "omni-math": "omni_math", "omni_math": "omni_math", "omnimath": "omni_math",
    "hotpotqa": "hotpotqa", "hotpot": "hotpotqa", "hotpot_qa": "hotpotqa",
    "musique": "musique",
    "codeforces": "codeforces", "cf": "codeforces",
}
MATH = {"math", "omni_math"}
QA = {"hotpotqa", "musique"}
CODE = {"codeforces"}
BENCHMARKS = sorted(MATH | QA | CODE)


def canonical(benchmark):
    b = ALIASES.get(str(benchmark).strip().lower())
    if b is None:
        raise ValueError("unknown benchmark %r (known: %s)" % (benchmark, ", ".join(BENCHMARKS)))
    return b


def item_id(item):
    for k in ("id", "_id"):
        if item.get(k) is not None:
            return str(item[k])
    return None


def _result(b, item, score, status, ftype, det, attempts, opts):
    return dict(benchmark=b, item_id=item_id(item), score=score, status=status, failure_type=ftype, details=det,
                attempts=attempts, grader_version=GRADER_VERSION, options_fingerprint=opts.fingerprint())


def grade(benchmark, item, response_text, response_meta=None, options=None, backend=None, images=None):
    from .math_grader import InfraError, grade_math
    from .qa_grader import grade_hotpotqa, grade_musique

    opts = options or GraderOptions()
    b = canonical(benchmark)
    meta = response_meta or {}
    if response_text is None or meta.get("status") in ("api_error", "failed", "cancelled"):
        return _result(b, item, None, "infra_failure", "api_error", dict(error=str(meta.get("error"))[:300]), 0, opts)
    if item.get("_missing"):
        return _result(b, item, None, "infra_failure", "item_missing", dict(error="no item/test data for this id"), 0, opts)
    truncated = meta.get("status") == "incomplete"
    attempts, last_err = 0, None
    while attempts <= opts.max_infra_retries:
        attempts += 1
        try:
            if b in MATH:
                s, st, ft, det = grade_math(b, item, response_text, opts)
            elif b == "hotpotqa":
                s, st, ft, det = grade_hotpotqa(item, response_text, opts)
            elif b == "musique":
                s, st, ft, det = grade_musique(item, response_text, opts)
            else:
                from .code_grader import grade_code
                s, st, ft, det = grade_code(b, item, response_text, opts, backend, images)
            if truncated:
                det["truncated"] = True
            if not (response_text or "").strip():
                st, ft = "model_failure", ("truncated_empty" if truncated else "empty_response")
            return _result(b, item, float(s), st, ft, det, attempts, opts)
        except InfraError as ex:
            last_err = str(ex)
            kind = last_err.split(":", 1)[0] if ":" in last_err else "infra_error"
            if attempts <= opts.max_infra_retries:
                time.sleep(opts.retry_backoff_s * attempts)
        except Exception as ex:  # noqa: BLE001 - a grader bug is never charged to the model; not retried
            return _result(b, item, None, "infra_failure", "grader_exception", dict(error=repr(ex)[:500]),
                           attempts, opts)
    return _result(b, item, None, "infra_failure", kind, dict(error=last_err[:500]), attempts, opts)
