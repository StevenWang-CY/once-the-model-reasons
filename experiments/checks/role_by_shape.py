"""Exploratory role contrasts for gpt-5-nano, in percentage points.

Run PYTHONHASHSEED=0 python experiments/checks/role_by_shape.py after fetching records-v1.
Average repeated appearances of a question before resampling questions within each context.
The 95% intervals are pointwise. These splits are outside the six primary tests.
"""
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analysis"))
import common as K
import variance as V


def clustered(cells, kind, shape):
    by_question = defaultdict(list)
    for cell in cells:
        if shape != "pooled" and cell.key[-1] != shape:
            continue
        _, differences = V.contrast(cell, kind, "H")
        if differences:
            for q, delta in differences.items():
                by_question[cell.ctx, q].append(delta)
    values = {q: mean(xs) for q, xs in by_question.items()}
    if not values:
        raise ValueError(f"No {shape} contrasts. Fetch the complete records-v1 release.")
    result = K.paired_units(values, dict.fromkeys(values, 0.0), B=2000, seed=4)
    d, lo, hi = (100 * x for x in (result["diff"], *result["ci"]))
    return f"{d:+z.1f} [{lo:+z.1f}, {hi:+z.1f}]"


def main():
    print("Task Effort  Shape   Default minus homogeneous | Mean of five sets minus homogeneous")
    for fold in "MCQ":
        for effort in ("minimal", "low", "medium", "high"):
            roles, _ = V.lever_rows("role", effort, fold)
            graphs, _ = V.lever_rows("topology", effort, fold)
            cells = V.role_cells(roles, graphs, fold, effort)
            for shape in ("pooled", "chain", "star"):
                default = clustered(cells, "V", shape)
                average = clustered(cells, "spec_mean", shape)
                print(f"{fold:4s} {effort:7s} {shape:6s}  {default:24s} | {average}")


if __name__ == "__main__":
    main()
