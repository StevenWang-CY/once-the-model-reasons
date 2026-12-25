"""Graders of final answers: mathematics, code and question answering. See README.md.

    from graders import grade, grade_batch, GraderOptions
    r = grade("MATH", {"id": "x", "answer": "\\frac{1}{2}"}, "... \\boxed{0.5}")
    r["score"], r["status"], r["failure_type"]
"""

from .batch import grade_batch
from .core import BENCHMARKS, GRADER_VERSION, canonical, grade
from .extract import HOTPOT_FINALIZER_FORMAT, extract_code, last_boxed, parse_hotpot_finalizer, render_hotpot_context
from .math_grader import math_gold_from_solution
from .options import GraderOptions

__all__ = ["grade", "grade_batch", "GraderOptions", "BENCHMARKS", "GRADER_VERSION", "canonical",
           "HOTPOT_FINALIZER_FORMAT", "render_hotpot_context", "parse_hotpot_finalizer", "extract_code",
           "last_boxed", "math_gold_from_solution"]
