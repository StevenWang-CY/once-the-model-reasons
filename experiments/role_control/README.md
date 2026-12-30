# Matched role control

Does a role-specialized star differ from a homogeneous star when nodes, calls and answering sources are all equal?
The paper reports this control in Section 4.1 and in Appendix C, "Role prompts with answering sources matched".

## What is run

For mathematics and multi-hop question answering, at each of the four effort levels of gpt-5-nano, on the questions
of the four-node groups of the role lever:

- the four stars of three different producer roles, drawn from Direct Solver, Plan Implementer,
  Alternative-Method Solver and Reviser, each feeding the LLM Aggregator. One run per question, and a second run at
  medium effort;
- the homogeneous star of three Direct Solvers, with three new runs per question next to the two stored ones.

Every job copies the stored homogeneous-star job of its question, so the questions, the effort level and the output
caps equal those of the role lever. No prompt is new.

## Files

| File | Purpose | Reads |
|---|---|---|
| `build_jobsets.py` | writes the job sets `e1_<task>_<effort>` under `outputs/mas_runs/`; calls no API | run records of the role lever |
| `analyze.py` | difference paired by question, bootstrap interval over questions, one-sided test against a gain of 3 points with Holm correction; writes `results/role_control.json` | run records |
| `stored_role_sets.py` | on the main design: seven-node role sets with three answering nodes against the four-node homogeneous star; prints the contrasts and writes nothing | run records and `analysis/cache/` |

## Commands

    python experiments/role_control/build_jobsets.py
    python -m mas run --jobset e1_M_med          # one job set per task and effort level
    python experiments/role_control/analyze.py
    python experiments/role_control/stored_role_sets.py

## Result

`results/role_control.json`. Accuracy in percent, differences in points. Each row has 128 questions, except
mathematics at minimal effort (285) and at low effort (286).

| Task | Effort | Three producer roles | Three Direct Solvers | Difference (95% interval) | One-sided 95% upper bound |
|---|---|---:|---:|---|---:|
| Mathematics | minimal | 62.0 | 63.3 | -1.3 (-3.2 to +0.6) | +0.3 |
| Mathematics | low | 70.1 | 70.6 | -0.5 (-2.1 to +1.0) | +0.8 |
| Mathematics | medium | 75.2 | 76.8 | -1.6 (-3.4 to +0.1) | -0.3 |
| Mathematics | high | 78.3 | 77.8 | +0.5 (-1.6 to +2.8) | +2.4 |
| Multi-hop QA | minimal | 61.9 | 62.9 | -0.9 (-3.4 to +1.6) | +1.2 |
| Multi-hop QA | low | 65.6 | 65.6 | +0.0 (-1.8 to +2.0) | +1.6 |
| Multi-hop QA | medium | 68.2 | 67.3 | +0.9 (-0.4 to +2.0) | +1.9 |
| Multi-hop QA | high | 66.8 | 67.5 | -0.7 (-2.3 to +1.0) | +0.8 |

Every upper bound is below +3 points. The second comparison of the paper, -3.4 to +1.7 points for seven-node role
sets on the three tasks up to medium effort, is printed by `stored_role_sets.py` and has no stored file.
