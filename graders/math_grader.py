"""Math graders: MATH and Omni-MATH (Math-Verify on the last closed \\boxed{}).

Item schema:  {"id": str, "answer": str}   gold final answer (LaTeX allowed). For MATH, the gold is the last
              boxed expression of the reference solution (`math_gold_from_solution(solution)`).
"""

import threading

from .extract import last_boxed, last_boxed_prescreen

_MAIN = threading.main_thread


class InfraError(Exception):
    """The grader itself could not run (missing dependency, sandbox failure, ...): never scored as 0."""


def math_gold_from_solution(solution):
    return last_boxed_prescreen(solution)


def _mv_import():
    try:
        from math_verify import parse, verify  # noqa: F401
        return parse, verify
    except ImportError as ex:  # dependency missing -> infrastructure failure, not a model failure
        raise InfraError("math_verify not importable: %r" % ex) from ex


def math_verify_equal(gold, pred_text, timeout_s=5):
    """Pre-screen call pattern: gold wrapped in $...$ unless it already has '$'; prediction parsed as given.

    Math-Verify's timeouts use SIGALRM, which only works in the main thread; in other threads they are disabled
    (pass None) -- the batch runner therefore grades math in worker processes, whose main thread runs the call.
    """
    parse, verify = _mv_import()
    in_main = threading.current_thread() is _MAIN()
    to = timeout_s if in_main else None
    try:
        g = parse(gold if "$" in gold else "$%s$" % gold, parsing_timeout=to)
        p = parse(pred_text, parsing_timeout=to)
        return bool(verify(g, p, timeout_seconds=to)), None
    except Exception as ex:  # noqa: BLE001 - malformed model LaTeX etc. -> not equal (pre-screen behaviour)
        return False, repr(ex)[:200]


def grade_math(benchmark, item, text, opts):
    """Returns (score, status, failure_type, details)."""
    rule = last_boxed_prescreen if opts.math_box_rule == "prescreen" else last_boxed
    box = rule(text or "")
    det = dict(extracted=box)
    gold = str(item["answer"])
    if opts.math_box_rule != "prescreen":
        # surrounding whitespace/newlines in the gold break Math-Verify's $...$ parsing (e.g. a MATH gold
        # "\n\begin{pmatrix}...\end{pmatrix}\n" never matched itself in the pre-screen grader)
        gold = gold.strip()
        if "\\boxed" in gold or "\\fbox" in gold:  # some Omni-MATH golds are themselves "$\\boxed{...}$"
            gold = (last_boxed(gold) or gold).strip()
    if box is None:
        if opts.math_nobox_fulltext_fallback and benchmark != "math" and text:
            ok, err = math_verify_equal(gold, text, opts.mv_timeout_s)
            det.update(fallback="fulltext", verify_error=err)
            return float(ok), "model_failure", "no_answer", det
        return 0.0, "model_failure", "no_answer", det
    ok, err = math_verify_equal(gold, "\\boxed{%s}" % box, opts.mv_timeout_s)
    if err:
        det["verify_error"] = err
    return (1.0, "ok", None, det) if ok else (0.0, "ok", "wrong_answer", det)
