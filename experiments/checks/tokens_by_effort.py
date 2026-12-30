"""Tokens per single-agent call by effort level (gpt-5-nano), read-only from outputs/mas_runs.

Prints, per domain and effort, the mean input, output and reasoning tokens per completed call, over all questions
and over the four-context subset on which high effort runs.

Usage: python3 experiments/checks/tokens_by_effort.py
"""
import gzip
import json
from collections import defaultdict
from pathlib import Path

RUNS = Path(__file__).resolve().parents[2] / "outputs/mas_runs"
SA = {"minimal": "srcSA_nano", "low": "srcSA_nano", "medium": "srcSA_nano_med", "high": "srcSA_nano_high"}
SUB = {"M": {"geometry|L5", "Algebra|high", "Applied Mathematics|high", "Discrete Mathematics|low"},
       "C": {"data_structures|high", "dp|high", "greedy_constructive|high", "math|low"}}


def main():
    acc = defaultdict(list)
    for effort, js in SA.items():
        with gzip.open(RUNS / js / "runs.jsonl.gz", "rt") as f:
            for line in f:
                r = json.loads(line)
                j = r["job"]
                if r.get("status") != "completed" or j["effort"] != effort or j["fold"] not in SUB:
                    continue
                row = (r["in_tok"], r["out_tok"], r["reasoning_tok"] or 0)
                acc[(j["fold"], effort, "all")].append(row)
                if j["t_context"] in SUB[j["fold"]]:
                    acc[(j["fold"], effort, "subset")].append(row)
    for k in sorted(acc):
        v = acc[k]
        n = len(v)
        i, o, rz = (sum(x[t] for x in v) / n for t in range(3))
        print(f"{k}: n={n}  input {i:,.0f}  output {o:,.0f}  reasoning {rz:,.0f}  total {i + o:,.0f}")


if __name__ == "__main__":
    main()
