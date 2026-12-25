import importlib.util
import sys
from pathlib import Path

import pytest

from graders import GraderOptions, grade
from graders.qa_grader import hotpot_answer_scores, hotpot_joint, hotpot_sp_scores

mv = pytest.importorskip("math_verify")


def test_math_basic():
    r = grade("MATH", {"id": "a", "answer": r"\frac{1}{2}"}, r"so \boxed{0.5}")
    assert r["score"] == 1.0 and r["status"] == "ok"
    r = grade("Omni-MATH", {"id": "a", "answer": "3"}, r"\boxed{4}")
    assert r["score"] == 0.0 and r["status"] == "ok" and r["failure_type"] == "wrong_answer"
    r = grade("Omni-MATH", {"id": "a", "answer": "3"}, "the answer is 3")
    assert r["score"] == 0.0 and r["status"] == "model_failure" and r["failure_type"] == "no_answer"
    # pre-screen options: Omni-MATH fell back to Math-Verify on the full text when there was no box
    r = grade("Omni-MATH", {"id": "a", "answer": "3"}, "the answer is $3$", options=GraderOptions.prescreen())
    assert r["score"] == 1.0 and r["status"] == "model_failure"
    r = grade("MATH", {"id": "a", "answer": "24000"}, r"\boxed{24{,}000}")
    assert r["score"] == 1.0


def test_infra_and_truncation():
    r = grade("math", {"id": "a", "answer": "1"}, None, {"status": "api_error"})
    assert r["score"] is None and r["status"] == "infra_failure" and r["failure_type"] == "api_error"
    r = grade("math", {"id": "a", "answer": "1"}, r"\boxed{1} and then", {"status": "incomplete"})
    assert r["score"] == 1.0 and r["details"]["truncated"]
    r = grade("math", {"id": "a", "answer": "1"}, "", {"status": "incomplete"})
    assert r["score"] == 0.0 and r["status"] == "model_failure" and r["failure_type"] == "truncated_empty"


def _official():
    sys.modules.setdefault("ujson", __import__("json"))
    p = Path(__file__).resolve().parents[1] / "vendor/hotpot/hotpot_evaluate_v1.py"
    spec = importlib.util.spec_from_file_location("hotpot_eval_official", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_hotpot_matches_official_script():
    off = _official()
    cases = [("Bon Scott", "Bon Scott"), ("the Bon Scott band", "Bon Scott"), ("yes", "no"), ("no", "no"),
             ("Paris, France", "Paris"), ("", "Paris"), ("1969", "1969 (born)")]
    sps = [([["A", 0], ["B", 1]], [["A", 0], ["B", 1]]), ([["A", 0]], [["A", 0], ["B", 1]]),
           ([["A", 0], ["C", 3]], [["A", 0], ["B", 1]]), ([], [["A", 0]])]
    for pred, gold in cases:
        for psp, gsp in sps:
            m = {k: 0 for k in ("em", "f1", "prec", "recall", "sp_em", "sp_f1", "sp_prec", "sp_recall")}
            em, prec, rec = off.update_answer(m, pred, gold)
            sem, sprec, srec = off.update_sp(m, psp, gsp)
            jp, jr = prec * sprec, rec * srec
            jf1 = 2 * jp * jr / (jp + jr) if jp + jr > 0 else 0.0
            a = hotpot_answer_scores(pred, gold)
            s = hotpot_sp_scores(psp, gsp)
            j = hotpot_joint(a, s)
            assert abs(a[1] - m["f1"]) < 1e-12 and a[0] == m["em"]
            assert abs(s[1] - m["sp_f1"]) < 1e-12 and s[0] == m["sp_em"]
            assert abs(j["joint_f1"] - jf1) < 1e-12 and j["joint_em"] == em * sem


def test_hotpot_grade():
    item = {"id": "h", "answer": "AC/DC", "supporting_facts": [["Rock or Bust (song)", 0], ["AC/DC", 2]],
            "context": [["Rock or Bust (song)", ["s0", "s1"]], ["AC/DC", ["a0", "a1", "a2"]]]}
    full = 'Answer: AC/DC\nSupporting facts: [["Rock or Bust (song)", 0], ["AC/DC", 2]]'
    r = grade("hotpotqa", item, full)
    assert r["score"] == 1.0 and r["details"]["joint_em"] == 1.0
    half = 'Answer: AC/DC\nSupporting facts: [["AC/DC", 2]]'
    r = grade("hotpotqa", item, half)
    # ans P=R=1, sp P=1 R=0.5 -> joint P=1, R=0.5 -> F1 = 2/3 (equals sp F1 here)
    assert abs(r["score"] - 2 / 3) < 1e-9 and r["status"] == "ok"
    r = grade("hotpotqa", item, "Answer: AC/DC")
    assert r["score"] == 0.0 and r["status"] == "model_failure" and r["failure_type"] == "no_supporting_facts"
    assert r["details"]["answer_f1"] == 1.0


def test_musique():
    item = {"id": "m", "answer": "United States", "answer_aliases": ["USA", "U.S."]}
    assert grade("musique", item, "Answer: USA")["score"] == 1.0
    r = grade("musique", item, "Answer: the United States of America")
    assert 0 < r["score"] < 1 and r["failure_type"] == "partial"
    r = grade("musique", item, "I think USA")
    assert r["score"] == 0.0 and r["status"] == "model_failure"


def test_unknown_benchmark():
    with pytest.raises(ValueError):
        grade("nope", {}, "x")


def test_gold_with_box_is_unwrapped():
    r = grade("omni_math", {"id": "o", "answer": "$\\boxed{n^2-n-1}$"}, r"\boxed{n^2 - n - 1}")
    assert r["score"] == 1.0
    assert grade("omni_math", {"id": "o", "answer": "$\\boxed{n^2-n-1}$"}, "the answer is n^2-n-1")["score"] == 0.0
