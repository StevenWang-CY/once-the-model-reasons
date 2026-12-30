"""Code fold wiring: node-answer signatures (node_code.code_signature) and the code CoT-SC vote over public-example
signatures (ladder.sc_acc). Run:  python -m pytest analysis/tests -q"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ladder as L        # noqa: E402
import node_code as NC    # noqa: E402


def test_code_signature():
    sig = NC.code_signature
    assert sig("model_failure", "no_code", {}) is None
    assert sig("infra_failure", None, {}) is None
    assert sig("ok", None, dict(verdict="AC")) == "AC"
    wa1 = dict(verdict="WA", n_passed=2, detail="test 2; got '3'; expected '4'")
    wa2 = dict(verdict="WA", n_passed=2, detail="test 2; got '5'; expected '4'")
    assert sig("ok", "WA", wa1) == sig("ok", "WA", dict(wa1))
    assert sig("ok", "WA", wa1) != sig("ok", "WA", wa2)
    # the run-level grade keeps detail[:300]; node grades keep the full string -> same signature
    long = dict(wa1, detail="test 2; got '" + "x" * 400 + "'")
    assert sig("ok", "WA", long) == sig("ok", "WA", dict(long, detail=long["detail"][:300]))
    # error verdicts: (verdict, tests passed); stderr text does not matter
    assert sig("ok", "RE", dict(verdict="RE", n_passed=0, detail="a")) == sig("ok", "RE", dict(verdict="RE", n_passed=0, detail="b"))
    assert sig("ok", "TLE", dict(verdict="TLE", n_passed=1)) != sig("ok", "RE", dict(verdict="RE", n_passed=1))


def test_sc_vote_plurality_earliest_tie():
    scores = np.array([0, 1, 1, 0], dtype=float)
    # k = 4: cluster {1, 2} (label b) beats singletons -> correct
    assert L.sc_acc(scores, ["a", "b", "b", "c"], 4) == 1.0
    # all-distinct labels -> earliest sample of every subset wins
    v = L.sc_acc(scores, ["a", "b", "c", "d"], 2)
    exp = np.mean([scores[min(s)] for s in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]])
    assert abs(v - exp) < 1e-12
    # samples without a signature (no program) do not vote; a subset with none falls back to its first sample
    assert L.sc_acc(scores, [None, None, "x", None], 4) == 1.0
    assert L.sc_acc(scores, [None, None, None, None], 1) == float(scores.mean())


if __name__ == "__main__":
    test_code_signature()
    test_sc_vote_plurality_earliest_tie()
    print("ok")
