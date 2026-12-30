# Checks of the pilot

Section 5 of the paper predicts the verdict of the full experiment, whether a structure beats majority voting by
3 points, from a stratified pilot of 32 or 64 question and graph size pairs. The pilot and its validation on 90 settings are in
`analysis/active.py`, which writes `results/active.json`. This folder holds three checks of that validation and a test of
the pilot on settings that it was not designed on, reported in Section 5 and in Appendix C, "Transferring the verdict".

One unit is a recorded rung score and its matched vote for one question at one graph size. The same question
can occur at both sizes. Scores can average multiple executions or cross-validation splits. The budget is a
target number of pairs, and rounding the allocation can change the total slightly. Held-out pairs can share
a question, baseline samples or fitted choices with the pilot. The second execution checks fresh draws.

## Files

| File | Purpose | Reads | Writes |
|---|---|---|---|
| `constant_rules.py` | agreement, gains found and false alarms of the pilot next to the rules that always or never adopt structure | `results/active.json` | `results/pilot_rules.json` |
| `heldout_scoring.py` | scores each pilot against the remaining pairs and estimates the gain over voting of each decision rule | run records | `results/pilot_heldout.json` |
| `build_second_execution.py` | job sets `e2d_<task>_<effort>`: one more run of every unit of L2 and L3 in a cell of task and effort; calls no API | run records | job sets under `outputs/mas_runs/` |
| `analyze_second_execution.py` | pilots drawn from one execution, scored against the verdict of the other | run records | `results/pilot_second_execution.json` |
| `new_settings.py` | the unchanged pilot on the 30 combinations of model, task, effort level and rung that were run after it was fixed | run records, `results/active.json` | `results/pilot_new_settings.json` |
| `pilot_scoring.py` | shared code: the stored runs of each structure and the pilot with the terms of its standard error kept apart | | |

## Commands

    python experiments/pilot_validation/constant_rules.py
    python experiments/pilot_validation/heldout_scoring.py --cache <copy of analysis/cache>
    python experiments/pilot_validation/build_second_execution.py
    python -m mas run --jobset e2d_Q_med          # one job set per cell
    python experiments/pilot_validation/analyze_second_execution.py
    python experiments/pilot_validation/new_settings.py

`constant_rules.py` needs no run records and reproduces `results/pilot_rules.json` byte for byte.

## Results

Stratified pilot over the 90 settings, in percent of pilots (`results/pilot_rules.json`; last column from
`gain_over_voting` in `results/pilot_heldout.json`). In 11 of the 90 settings the structure beats majority voting
by 3 points.

| Rule | Agreement | Gains found | False alarms | Balanced accuracy | Gain over always voting (points per setting) |
|---|---:|---:|---:|---:|---:|
| Always "no gain" | 87.8 | 0.0 | 0.0 | 50.0 | +0.00 |
| Always "gain" | 12.2 | 100.0 | 100.0 | 50.0 | -1.86 |
| Pilot, 16 pairs | 82.7 | 64.9 | 14.8 | 75.1 | +0.29 |
| Pilot, 32 pairs | 89.9 | 71.6 | 7.6 | 82.0 | +0.51 |
| Pilot, 64 pairs | 95.1 | 81.2 | 2.9 | 89.1 | +0.65 |
| Adopt exactly the gains | 100.0 | 100.0 | 0.0 | 100.0 | +0.74 |

The pilot with m pairs against three truths, in percent (`results/pilot_heldout.json` for the first two truths,
`pooled[m].new_vs_stored` in `results/pilot_second_execution.json` for the third). "Reported" is the mean failure
probability that the pilots state, with the finite-population factor of Equation 6 of the paper and with the factor
that matches the truth of the row. "Observed error" is the share of pilots whose verdict differs from the truth.

| m | Truth | Agreement | Never adopt | Gains found | False alarms | Reported, factor of Eq. 6 | Reported, matching factor | Observed error |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 32 | all pairs | 90.0 | 87.8 | 71.9 | 7.5 | 13.0 | n/a | 10.0 |
| 32 | held-out pairs | 88.3 | 88.4 | 65.7 | 8.8 | 13.0 | 15.5 | 11.7 |
| 32 | second execution | 91.0 | 83.3 | 78.5 | 6.5 | 13.6 | 15.7 | 9.0 |
| 64 | all pairs | 95.2 | 87.8 | 81.5 | 2.9 | 6.6 | n/a | 4.8 |
| 64 | held-out pairs | 91.4 | 87.3 | 65.3 | 4.8 | 6.6 | 11.7 | 8.6 |
| 64 | second execution | 96.5 | 83.3 | 91.0 | 2.4 | 6.2 | 9.9 | 3.5 |

The rows "all pairs" repeat the validation of `results/active.json` with the pilots drawn by
`heldout_scoring.py`, so they differ from the first table by up to 0.4 points.

The stored second execution covers six cells: question answering at the four effort levels and mathematics at
minimal and low effort. With the rungs L2 and L3 this gives 12 settings, and the second execution reproduces the
verdict of the stored execution in all 12.

On the 30 settings that the pilot was not designed on, in percent of pilots (`results/pilot_new_settings.json`). None of
them holds a gain of 3 points, so a rule that never adopts structure is right on all of them, and the table shows the
pilot's false alarms and its reported failure probability.

| Pilot | Agreement | False alarms | Reported failure probability |
|---|---:|---:|---:|
| Stratified, 32 pairs | 96.3 | 3.7 | 8.4 |
| Uniform, 32 pairs | 94.5 | 5.5 | 8.4 |
| Stratified, 64 pairs | 99.2 | 0.8 | 2.2 |
| Uniform, 64 pairs | 98.6 | 1.4 | 3.2 |
