# Reproducing the paper

This page names, for each table and figure of the paper and for the numbers its text reports, the script that
computes them and, where the script stores its output, the file under `results/`. Run every command from the
repository root.

Two kinds of command:

- **From the stored results.** Tables 2 and S9, the data figures and one pilot table are built from `results/` alone.
  They need nothing but this repository.
- **From the run records.** The analysis scripts read the run records under `outputs/mas_runs/` and the job-set
  registry `analysis/jobsets.json`, and write `results/`. They need the run records, which
  `python -m mas.fetch_records` fetches ([records.md](records.md)). No script of this page calls a model.

Some scripts print their numbers and store no file; the tables below say so.

## Main text

| In the paper | Command | Result file | Needs records |
|---|---|---|---|
| Figure 1 | a drawing, not generated from data | `assets/overview.png` | no |
| Figure 2, structures minus majority voting | `python figures/fig2_funnel.py` | reads `results/report_gpt-5-nano.json` | no |
| Table 2, the ladder of every model | `python tables/tab_ladder.py` | reads `results/screen.json` and the three reports; writes `tables/tab_ladder.md` | no |
| Figure 3, topology and role levers | `python figures/fig_levers.py` | reads `results/report_gpt-5-nano.json` | no |
| Figure 4, three regimes of randomness | `python figures/fig_regimes.py` | reads `results/regimes.json` | no |
| Section 4.1: ladder contrasts, one-sided bounds, the six Holm tests, cost and tokens per rung | `python analysis/run_all.py` | `results/report_gpt-5-nano.json` | yes |
| Section 4.1: the sign-free role test | `python analysis/role_signfree.py` | `results/role_signfree.json` | yes |
| Section 4.1: role-specialized and homogeneous stars with nodes, calls and answering sources matched | `python experiments/role_control/analyze.py` | `results/role_control.json` | yes |
| Section 4.1: role sets with three answering nodes in the stored runs | `python experiments/role_control/stored_role_sets.py` | prints | yes |
| Section 4.1: one call under the node prompt | `python experiments/generation/analyze.py` | `results/generation.json` | yes |
| Section 4.2: accuracy, randomness, correlation and their decomposition by task | `python analysis/regimes.py` | `results/regimes.json` | yes |
| Section 4.3: the cap on every rung, rank correlations | `python analysis/screen.py` | `results/screen.json` | yes |
| Section 4.3: what the LLM Aggregator does with its inputs | `python experiments/generation/rederivation_test.py` | prints | yes |
| Section 4.3: copy rates, correlation between answering sources, role diversity | `python analysis/run_all.py` | `results/report_gpt-5-nano.json` | yes |
| Section 4.3: partition-and-merge and debate | `python experiments/generation/analyze.py` | `results/generation.json` | yes |
| Section 5: the stratified pilot against the full experiment | `python analysis/active.py` | `results/active.json` | yes |
| Section 5: the pilot beside the rules that always or never adopt structure | `python experiments/pilot_validation/constant_rules.py` | `results/pilot_rules.json` | no |
| Section 5: the pilot against held-out question and size pairs | `python experiments/pilot_validation/heldout_scoring.py --cache DIR`, where DIR is a copy of `analysis/cache/` | `results/pilot_heldout.json` | yes |
| Section 5: the pilot against a second execution | `python experiments/pilot_validation/analyze_second_execution.py` | `results/pilot_second_execution.json` | yes |
| Section 5: the pilot-free transfer | `python analysis/predict.py` | `results/predict.json` | yes |

## Appendices

| In the paper | Command | Result file | Needs records |
|---|---|---|---|
| B: the role library | none | `library/family_A_final.json` | no |
| B: the tested design space (role-labeled graphs, topologies, role sets) | `python experiments/checks/count_designs.py` | prints | yes |
| B: tokens per call by effort level | `python experiments/checks/tokens_by_effort.py` | prints | yes |
| B: the design table (runs per model and effort level) | `python analysis/run_all.py`, `run_oss.py`, `run_anchors.py` | the three reports, block `registry_status` | yes |
| B: questions shared across graph sizes | `python experiments/checks/ladder_clustered.py` | prints | yes |
| C: accuracy against cost | `python figures/fig_ladder_cost.py` | reads `results/report_gpt-5-nano.json` | no |
| C: structural variance of the two levers | `python analysis/run_all.py` | `results/report_gpt-5-nano.json`, block `variance` | yes |
| C: role contrasts on chains and stars with question clustering | `python experiments/checks/role_by_shape.py` | [role_by_shape.txt](../results/role_by_shape.txt) | yes |
| C: medium effort on the high-effort subset | `python experiments/checks/subset_check.py` | prints | yes |
| C: role prompts with answering sources matched | `python experiments/role_control/analyze.py` | `results/role_control.json` | yes |
| C: contest date and difficulty band | `python analysis/strata.py` | `results/strata.json` | yes |
| C: other models | `python analysis/run_oss.py`, `python analysis/run_anchors.py` | `results/report_gpt-oss-20b.json`, `results/report_anchors.json` | yes |
| C: checks of the bounds of Section 3 (figure) | `python figures/fig_mechanism.py` | reads `results/report_gpt-5-nano.json`, `results/regimes.json` | no |
| C: the selection bound across models (table), randomness on question subsets | `python analysis/screen.py`, `python experiments/checks/pi_subsets.py` | `results/screen.json`; the second prints | yes |
| C: the independent re-derivation test | `python experiments/generation/rederivation_test.py` | prints | yes |
| C: structures built to generate | `python experiments/generation/analyze.py` | `results/generation.json` | yes |
| Section 4.1 and C.7, [AFlow against voting](../tables/tab_aflow.md) | `python tables/tab_aflow.py` | reads both `results/aflow_Q_medium*.json` reports and writes `tables/tab_aflow.md` | no |
| C: transferring the verdict (six tables) | `python analysis/active.py`, `python analysis/predict.py`, and the three scripts of `experiments/pilot_validation/` | `results/active.json`, `predict.json`, `pilot_rules.json`, `pilot_heldout.json`, `pilot_second_execution.json` | yes, except `pilot_rules.json` |
| C: the pilot on settings that it was not designed on | `python experiments/pilot_validation/new_settings.py` | `results/pilot_new_settings.json` | yes |
| C: low-to-high effort on questions shared by gpt-oss-20b and gpt-5-nano | `python experiments/checks/regimes_oss.py` | [regimes_oss.txt](../results/regimes_oss.txt) | yes |
| C: sensitivity to the 900-second limit at high effort on gpt-5-nano | `python experiments/checks/time_limit_nano.py` | [time_limit_nano.txt](../results/time_limit_nano.txt) | yes |
| C: truncation and re-runs of gpt-oss-20b at medium and high effort | `python analysis/run_oss.py` | `results/report_gpt-oss-20b.json`, blocks `truncation_medium` and `truncation_high` | yes |
| B and C: share of calls and of final answers cut off at the output cap, per job set | `python -m mas status --jobset NAME` | prints | yes |
| D: node-level measurements in the effort pilot | `python analysis/node_level.py srcE_pilot_effort srcM_pilot_v2_low --out results/effort_pilot_node_level.json`; `python analysis/role_diversity.py srcE_pilot_effort srcM_pilot_v2_low --out results/effort_pilot_role_diversity.json` | the two files named in the commands | yes |
| D: mixed-effort graphs | `python -m mas.effort_analysis --out results/effort_pilot.json` | `results/effort_pilot.json` | yes |

## The whole analysis, in order

```bash
export PYTHONHASHSEED=0             # fixes the order of the bootstrap units (see below)
python analysis/run_all.py          # gpt-5-nano: ladder, variance, mechanism, tests
python analysis/run_oss.py          # gpt-oss-20b
python analysis/run_anchors.py      # gpt-6-luna, gpt-4.1-nano
python analysis/regimes.py
python analysis/role_signfree.py
python analysis/screen.py           # the cap on every rung, all models
python analysis/strata.py
python analysis/active.py
python analysis/predict.py
python tables/tab_ladder.py         # prints each rung from screen.json, bold and tokens from the reports
python figures/make_all.py
```

The pilot analyses (`active.py`, `predict.py` and the scripts of `experiments/pilot_validation/`) read their own
registry, `analysis/jobsets_pilot.json`: the 90 combinations of model, task, effort level and rung that Section 5
treats as new settings, with the job sets that this validation read. On gpt-oss-20b at high effort these are
`srcT_oss_high_C` and `srcSA_oss_high`, which `analysis/jobsets.json` replaces by later executions. `new_settings.py`
tests the pilot on the combinations that only `analysis/jobsets.json` holds, and every other script reads
`analysis/jobsets.json`.

Code is graded in a sandbox before the analysis reads it: `graders/README.md` and `graders/tools/mas_code.py`.
The main bootstrap uses 2,000 draws with fixed seeds. The question-clustered and time limit checks use 4,000. The order of the resampled units follows Python's string
hashing, so start every analysis command with `PYTHONHASHSEED=0`, on Python 3.13 (the stored results: 3.13.7). A rerun on the same records
then gives the same intervals, standard errors and p-values. Without the setting the point estimates are the same
and the interval endpoints move by a few tenths of a point from run to run.

## Checks

```bash
python -m pytest mas/tests graders/tests analysis/tests -q
python tables/tab_ladder.py --dry-run      # exit 0 when tables/tab_ladder.md equals what the script generates
```

Tests that need the run records or the sandbox are skipped when these are absent. With the packages of
`requirements.txt` and neither of the two, 77 tests pass and 28 are skipped: 21 need the run records and the
benchmark files ([data.md](data.md)), and 7 need the sandbox.
