"""Bridge from MAS runs to the graders package.

* Math / QA are graded in-process (in a spawn ProcessPool so Math-Verify's SIGALRM timeouts work).
* Code is graded later, in the sandbox: records carry grade.status = "pending_code" until
  graders/tools/mas_code.py imports the grades.
* Question answering of the paper (fold Q): the score is the exact match of the answer (`qa_metric_for`).
* HotpotQA with its formal metric: the Finalizer format is 'Answer: ..' + 'Supporting: P{p}.S{s}, ..' (1-based). The
  graders expect [title, 0-based sentence id] pairs, so the Supporting line is converted (P{p}.S{s} -> [title_p, s-1])
  and a 'Supporting facts: [...]' line is appended to the text handed to the grader; raw text stays in the log.
* MuSiQue: 'Supporting: P{p}, ..' is parsed for diagnostics only.
* Grading mode: "lenient" (default, every run of the paper): math = last closed \\boxed{}; code = final block
  accepted when unclosed or when its opening fence is missing (`lenient_code_text`), and the last fenced block
  that parses when the extracted program does not (`code_text_for_grading`); MuSiQue P{p}.S{s} -> P{p}.
  "strict" = GraderOptions.prescreen() without these repairs.
"""
import json
import re
import sys

from .config import PKG_ROOT

if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

_SUP_LINE = re.compile(r"(?im)^\s*[*_]*supporting[*_]*\s*[:：](.*)$")
_PS = re.compile(r"\bP(\d+)\s*\.\s*S(\d+)\b")
_P = re.compile(r"\bP(\d+)\b")


def hotpot_convert(text, titles):
    """Return (text_for_grader, pairs, n_ids, n_bad)."""
    if not text:
        return text, [], 0, 0
    ms = list(_SUP_LINE.finditer(text))
    if not ms:
        return text, [], 0, 0
    m = ms[-1]
    seg = m.group(1)
    # ids may continue on following lines (until a blank line or an Answer: line)
    tail = text[m.end():]
    for line in tail.splitlines()[1:]:
        if not line.strip() or re.match(r"(?i)\s*answer\s*[:：]", line):
            break
        seg += " " + line
    pairs, bad, n = [], 0, 0
    for p, s in _PS.findall(seg):
        n += 1
        p, s = int(p), int(s)
        if 1 <= p <= len(titles) and s >= 1:
            pr = [titles[p - 1], s - 1]
            if pr not in pairs:
                pairs.append(pr)
        else:
            bad += 1
    if not n:
        return text, [], 0, 0
    new = text[:m.start()] + text[m.end():]
    new = new.rstrip() + "\nSupporting facts: " + json.dumps(pairs, ensure_ascii=False)
    return new, pairs, n, bad


def musique_support(text):
    """paragraph ids from the Supporting line; sentence ids P{p}.S{s} map to paragraph P{p} (deduplicated)."""
    if not text:
        return []
    ms = list(_SUP_LINE.finditer(text))
    if not ms:
        return []
    out = []
    for x in _P.findall(ms[-1].group(1)):   # 'P3.S2' -> 3 (\bP3\b matches before '.S2')
        if int(x) not in out:
            out.append(int(x))
    return out


_FENCE = re.compile(r"(?m)^[ \t]*```[^\n`]*$")


def lenient_code_text(text):
    """accept a final code block that lacks its opening fence (an odd number of fence lines and the response
    ends with a bare closing fence): the segment after the previous fence (or from the start) is wrapped as a
    ```python block. Unclosed final blocks are accepted by the graders themselves (code_accept_unclosed=True), and so are
    responses with no fence at all that parse as Python (graders.extract.unfenced_code, code_accept_unfenced=True):
    both are on in GraderOptions() used by the lenient mode and off in strict (pre-screen) mode,
    so this function deliberately leaves fence-less text unchanged."""
    if not text:
        return text, False
    fences = list(_FENCE.finditer(text))
    if fences and len(fences) % 2 == 1 and not text[fences[-1].end():].strip() \
            and fences[-1].group(0).strip() == "```":
        start = fences[-2].end() if len(fences) >= 2 else 0
        seg = text[start:fences[-1].start()].strip("\n")
        if seg.strip():
            return text[:start] + "\n```python\n" + seg + "\n```\n", True
    return text, False


def code_text_for_grading(text):
    """The response of a code run as it is handed to the grader: `lenient_code_text`, then one more repair.

    A response can hold a first program, a prose note and a corrected program whose opening fence follows the prose
    on the same line. That fence is not a fence line, so `lenient_code_text` counts an odd number of fence lines and
    wraps everything after the first program in a new block, and the grader then extracts the prose as the program.
    The rule: if the program that the grader extracts from the repaired text does not parse as Python, and a fenced
    block of the response does, the last such block is handed over as the only block
    (graders.extract.last_parsing_block). Every other response is returned as `lenient_code_text` returns it.
    Returns (text, opening_fence_repaired)."""
    from graders.extract import extract_code, last_parsing_block, parses_as_program
    fixed, repaired = lenient_code_text(text)
    code, _ = extract_code(fixed, accept_unclosed=True, accept_unfenced=True)
    if code is not None and not parses_as_program(code):
        block = last_parsing_block(text)
        if block is not None and block != code:
            return "```python\n" + block + "```", repaired
    return fixed, repaired


def options_for(mode):
    from graders import GraderOptions
    if mode == "strict":
        return GraderOptions.prescreen()
    return GraderOptions()          # formal = lenient: last closed \boxed{}, unclosed final code block accepted


def _compact(g):
    det = g.get("details") or {}
    keep = {k: det[k] for k in ("extracted", "truncated", "answer_f1", "answer_em", "sp_f1", "sp_em", "joint_f1",
                                "joint_em", "parse", "sp_found", "unknown_titles", "gold", "pred") if k in det}
    return dict(score=g["score"], status=g["status"], failure_type=g["failure_type"], details=keep,
                grader_version=g.get("grader_version"), options=g.get("options_fingerprint"))


def grade_text(bench, item_grader, text, truncated, qa_titles=None, mode="lenient", qa_metric=None):
    """Grade one Finalizer output (math / QA). Runs in a worker process.
    qa_metric="answer_em" (fold Q): the score is the answer exact match (SQuAD normalisation, max over
    the gold answer and its aliases); answer F1 is kept in details; supporting facts / joint F1 are not used (HotpotQA
    is graded with hotpot_metric="answer_f1", so a missing Supporting line is not a failure)."""
    from graders import grade
    if qa_metric == "answer_em" and bench in ("hotpotqa", "musique"):
        meta = {"status": "api_error" if text is None else ("incomplete" if truncated else "completed")}
        opts = options_for(mode).replace(hotpot_metric="answer_f1")
        g = _compact(grade(bench, item_grader, text, response_meta=meta, options=opts))
        d = g["details"]
        if g["status"] in ("ok", "model_failure") and "answer_em" in d:
            g["score"] = float(d["answer_em"])
            g["failure_type"] = None if g["status"] != "ok" or g["score"] >= 1.0 else "wrong_answer"
            if g["status"] == "model_failure":
                g["failure_type"] = "no_answer"
        g["qa_metric"] = "answer_em"
        g["mode"] = mode
        return g
    meta = {"status": "incomplete" if truncated else "completed"}
    extra = {}
    t = text
    if bench == "hotpotqa" and mode == "lenient":
        t, pairs, n_ids, n_bad = hotpot_convert(text, qa_titles or [])
        extra = dict(sp_ids=n_ids, sp_bad_ids=n_bad)
    elif bench == "musique":
        extra = dict(support_paragraphs=musique_support(text))
    if text is None:
        meta = {"status": "api_error"}
    g = _compact(grade(bench, item_grader, t, response_meta=meta, options=options_for(mode)))
    g["details"].update(extra)
    g["mode"] = mode
    return g


def grade_record_payload(payload):
    """payload: dict(bench, grader_item, final_text, truncated, qa_titles, mode, qa_metric)."""
    bench = payload["bench"]
    return grade_text(bench, payload["grader_item"], payload["final_text"], payload["truncated"],
                      payload.get("qa_titles"), payload.get("mode", "lenient"), payload.get("qa_metric"))


def qa_metric_for(job):
    """Fold Q is scored by answer EM; every other job keeps its benchmark's formal metric."""
    return "answer_em" if job.get("fold") == "Q" else None


def _init_worker(path):
    if path not in sys.path:
        sys.path.insert(0, path)


def make_pool(workers=4):
    import concurrent.futures as cf
    import multiprocessing as mp
    return cf.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                  initializer=_init_worker, initargs=(str(PKG_ROOT),))
