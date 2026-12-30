# Selection, re-derivation and generation

Does the LLM Aggregator select among its inputs, re-derive the answer, or generate a new one, and does a structure
built to generate beat majority voting? The paper reports these experiments in Sections 4.1 and 4.3 and in
Appendix C, "Selection, re-derivation and generation".

## What is run

All runs use gpt-5-nano at its four effort levels, on the 128 questions of question answering and on a
128-question subset of mathematics.

| Arm | Structure | Job sets |
|---|---|---|
| PM | partition-and-merge: a Decomposer, a First-Part Solver, a Remaining-Parts Solver and the LLM Aggregator, with all six forward edges | `e3_PM_Q_<effort>`, `e3_PM_M_<effort>` |
| SC | one single call with a three-step scaffold in its prompt | `e3_SC_Q_<effort>`, `e3_SC_M_<effort>` |
| DB | two-round debate: three Direct Solvers, three more that read them, and the LLM Aggregator (7 calls), question answering only | `e3_DB_Q_<effort>` |
| N | the LLM Aggregator alone, with no upstream input, question answering only | `e3_N_Q_<effort>` |
| extra samples | four more single calls per question at high effort, for the vote over 7 calls | `e3_SAtop_Q_high` |

The two part solvers are not in the role library of the main design. `library/family_A_generation.json` adds them
to the 14 frozen roles, and only the PM job sets use that file.

## Files

| File | Purpose | Reads | Writes |
|---|---|---|---|
| `build_jobsets.py` | builds the job sets; calls no API | run records of the main design | job sets under `outputs/mas_runs/` |
| `analyze.py` | each arm against majority voting, paired by question, with bootstrap intervals over questions | run records | `results/generation.json` |
| `rederivation_test.py` | on the main design: accuracy of the LLM Aggregator when every answering in-neighbor is wrong against an independent derivation of the same question; share of its answers that equal a candidate's answer (question answering); accuracy points from correct answers given when every candidate is wrong (mathematics) | run records and `analysis/cache/` | nothing (prints) |

## Commands

    python experiments/generation/build_jobsets.py
    python -m mas run --jobset e3_PM_Q_med --library library/family_A_generation.json --allow-library-mismatch
    python -m mas run --jobset e3_N_Q_med          # the other arms use the frozen library
    python experiments/generation/analyze.py
    python experiments/generation/rederivation_test.py

## Results

Partition-and-merge against majority voting over four single calls (MV), from `results/generation.json`. Accuracy
in percent, differences in points with 95% intervals. "Equal cost" compares with a vote of the same cost per
question, and the last column with a vote over four scaffolded single calls.

| Task | Effort | PM | MV | PM - MV, equal calls | PM - MV, equal cost | PM - scaffolded vote |
|---|---|---:|---:|---|---|---|
| Multi-hop QA | minimal | 53.5 | 52.8 | +0.7 (-5.4 to +7.1) | -1.2 (-7.4 to +5.3) | -7.0 (-11.3 to -2.5) |
| Multi-hop QA | low | 62.5 | 66.5 | -4.0 (-7.7 to -1.0) | -3.9 (-8.0 to -0.2) | -2.8 (-6.0 to +0.3) |
| Multi-hop QA | medium | 63.9 | 69.0 | -5.2 (-8.8 to -1.8) | -5.1 (-9.0 to -1.5) | -2.9 (-5.9 to -0.1) |
| Multi-hop QA | high | 64.3 | 69.5 | -5.3 (-9.8 to -1.0) | -5.3 (-9.8 to -1.0) | -1.4 (-5.7 to +2.9) |
| Mathematics | minimal | 23.0 | 55.6 | -32.6 (-39.8 to -25.6) | -25.6 (-31.2 to -19.8) | -22.3 (-29.7 to -15.2) |
| Mathematics | low | 55.1 | 67.1 | -12.1 (-16.9 to -7.2) | -6.8 (-11.3 to -2.4) | -8.2 (-14.1 to -2.3) |
| Mathematics | medium | 66.4 | 75.5 | -9.1 (-14.1 to -4.3) | -5.3 (-9.5 to -1.0) | -11.7 (-16.8 to -7.0) |
| Mathematics | high | 70.7 | 78.9 | -8.2 (-13.3 to -3.5) | -7.0 (-11.5 to -3.1) | -5.9 (-10.5 to -1.6) |

Question answering, the other arms (`results/generation.json`, keys `N-SA`, `SC-SA`, `DB-MV7`):

| Effort | LLM Aggregator prompt alone, accuracy | minus the single call | Scaffolded single call minus the single call | Debate minus majority voting over 7 calls |
|---|---:|---|---|---|
| minimal | 60.8 | +9.6 (+4.5 to +15.0) | +5.8 (+0.4 to +11.3) | +11.2 (+4.4 to +18.4) |
| low | 63.3 | -1.3 (-3.8 to +1.2) | -1.6 (-4.2 to +0.9) | -0.6 (-4.1 to +2.7) |
| medium | 63.8 | -2.9 (-5.3 to -0.5) | -2.8 (-5.2 to -0.4) | +1.3 (-2.2 to +4.7) |
| high | 67.2 | -2.1 (-5.1 to +1.0) | -5.5 (-9.0 to -2.3) | -4.1 (-8.7 to +0.3) |

At minimal effort one call under the LLM Aggregator's prompt scores 9.6 points above the single call. The
homogeneous MAS gains 9.2 points over majority voting at that effort (Table 2 of the paper). The numbers that
`rederivation_test.py` prints have no stored file.
