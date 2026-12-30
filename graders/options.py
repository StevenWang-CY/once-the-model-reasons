"""Grader options. `GraderOptions()` is the configuration of every run in the paper; `GraderOptions.prescreen()`
reproduces the graders of the pre-screen stage (docs/design_notes.md)."""

import dataclasses
import hashlib
import json
from dataclasses import dataclass


@dataclass(frozen=True)
class GraderOptions:
    # ---- math
    math_require_box: bool = True              # no closed \boxed{} -> score 0 (model_failure no_answer)
    math_box_rule: str = "last_closed"         # "last_closed" (formal) | "prescreen" (last \boxed occurrence only)
    math_nobox_fulltext_fallback: bool = False  # pre-screen Omni-MATH: no box -> Math-Verify on the whole text
    mv_timeout_s: int = 5                      # Math-Verify parsing / verification timeouts (main thread only)

    # ---- QA
    qa_answer_rule: str = "formal"             # "formal" (last Answer: line, markdown stripped) | "prescreen"
    hotpot_metric: str = "joint_f1"            # primary score: joint_f1 (formal) | answer_f1 (pre-screen)

    # ---- code
    code_accept_unclosed: bool = True          # also accept a final opened-but-unclosed ```python block
    code_accept_unfenced: bool = True          # no fence at all -> whole response is code if it ast-parses
    cf_tl_mult: float = 3.0                    # CPython against time limits set for C++
    cf_mem_mult: float = 1.0
    cf_use_generated_tests: bool = False       # official tests only by default; True adds open-r1 generated tests
    cf_checker_timeout_s: int = 10
    cf_fsize_mb: int = 256                     # RLIMIT_FSIZE for the program under test
    early_stop: bool = True                    # Codeforces: stop at first failing test
    tle_confirm: bool = True                   # re-run a TLE once; the re-run's verdict is final (timing noise)

    # ---- infra
    max_infra_retries: int = 2                 # at most 2 retries, then q = null
    retry_backoff_s: float = 3.0

    @classmethod
    def prescreen(cls):
        return cls(math_box_rule="prescreen", math_nobox_fulltext_fallback=True, qa_answer_rule="prescreen",
                   hotpot_metric="answer_f1", code_accept_unclosed=False, code_accept_unfenced=False, tle_confirm=False)

    def replace(self, **kw):
        return dataclasses.replace(self, **kw)

    def to_dict(self):
        return dataclasses.asdict(self)

    def fingerprint(self):
        return hashlib.sha1(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:12]
