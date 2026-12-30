# Stored results

Of the 20 JSON reports, 18 give accuracies and differences as fractions (0.713 is 71.3%, and a difference of
-0.0124 is -1.2 points). The two AFlow reports use percentages and percentage points. Costs are in US dollars.

[Table S9](../tables/tab_aflow.md) uses the [first search](aflow_Q_medium.json) and the
[independent repeat](aflow_Q_medium_seed2.json). Each report includes the selected workflow (`graph`),
its prompts (`prompt`), round scores (`search.trajectory`) and comparisons at matched calls and cost.
[Question IDs](../pools/aflow_questions.json) separate the 200 validation questions from the 256 test questions.

Three text files record the printed output of the Appendix C checks. Recompute them after fetching the run records.

    PYTHONHASHSEED=0 python experiments/checks/role_by_shape.py > results/role_by_shape.txt
    PYTHONHASHSEED=0 python experiments/checks/regimes_oss.py > results/regimes_oss.txt
    PYTHONHASHSEED=0 python experiments/checks/time_limit_nano.py > results/time_limit_nano.txt

## Files

| File | Source | Paper |
|---|---|---|
| `report_gpt-5-nano.json` | `analysis/run_all.py` | Sections 4.1 and 4.3, Figures 2 and 3, Table 2, Appendix C (ladder against cost, structural variance, mechanism) |
| `report_gpt-oss-20b.json` | `analysis/run_oss.py` | Table 2 and Appendix C, "Other models" |
| `report_anchors.json` | `analysis/run_anchors.py` | Table 2 and Appendix C, "Other models" (gpt-6-luna, gpt-4.1-nano) |
| `screen.json` | `analysis/screen.py` | Table 2 (cap and rung contrasts), Section 4.3, Appendix C, "Checks of the bounds of Section 3" |
| `regimes.json` | `analysis/regimes.py` | Section 4.2, Figure 4 |
| `strata.json` | `analysis/strata.py` | Appendix C, "Contest date and difficulty band" |
| `role_signfree.json` | `analysis/role_signfree.py` | Section 4.1, the sign-free role test |
| `active.json` | `analysis/active.py` | Section 5 and Appendix C, "Transferring the verdict" |
| `predict.json` | `analysis/predict.py` | Appendix C, the pilot-free transfer |
| `pilot_rules.json` | `experiments/pilot_validation/constant_rules.py` | Section 5, the constant rules |
| `pilot_heldout.json` | `experiments/pilot_validation/heldout_scoring.py` | Section 5, held-out questions and the gain of acting on the pilot |
| `pilot_second_execution.json` | `experiments/pilot_validation/analyze_second_execution.py` | Section 5, the second execution |
| `pilot_new_settings.json` | `experiments/pilot_validation/new_settings.py` | Appendix C, the pilot on settings that it was not designed on |
| `role_control.json` | `experiments/role_control/analyze.py` | Section 4.1 and Appendix C, "Role prompts with answering sources matched" |
| `aflow_Q_medium.json` and `aflow_Q_medium_seed2.json` | Two independent AFlow searches and held-out evaluations | Section 4.1 and Table S9 |
| `generation.json` | `experiments/generation/analyze.py` | Sections 4.1 and 4.3, Appendix C, "Selection, re-derivation and generation" |
| `effort_pilot.json` | `python -m mas.effort_analysis` | Appendix D, mixed-effort graphs |
| `effort_pilot_node_level.json` | `analysis/node_level.py` | Appendix D, node-level measurements |
| `effort_pilot_role_diversity.json` | `analysis/role_diversity.py` | Appendix D, node-level measurements |

`tables/tab_ladder.py`, the scripts in `figures/` and `constant_rules.py` read only this folder. Every other
script above reads the run records. The three files of the effort pilot are written with an explicit output
path:

    python -m mas.effort_analysis --out results/effort_pilot.json
    python analysis/node_level.py srcE_pilot_effort srcM_pilot_v2_low --out results/effort_pilot_node_level.json
    python analysis/role_diversity.py srcE_pilot_effort srcM_pilot_v2_low --out results/effort_pilot_role_diversity.json

## Names

- **Folds.** `M` mathematics, `C` code, `Q` multi-hop question answering.
- **Models.** `nano` is gpt-5-nano (snapshot 2025-08-07), `luna` is gpt-6-luna, `4.1-nano` is gpt-4.1-nano.
- **Rungs.** `L0` one single call. `L1` majority voting over k = n single calls. `L2` the homogeneous MAS, in which
  every node but the LLM Aggregator is a Direct Solver. `L3` the default role set on the default chain and on the
  parallel graph. `L3p` the cross-validated best of the role sets (L3' in the paper). `L4` the cross-validated
  best of the graphs. The suffixes `-chain` and `-star` give one shape, and the plain name is their mean.
- **Other ladder rows.** `SC-k<k>` majority voting over k calls. `L1-tok` and `L1-cost` majority voting at the k
  that matches the tokens or the cost of the MAS. `L1-pass@k-upper` an oracle over the same k samples. `P:E<i>`
  configurations of the effort pilot.
- **Role sets and graphs.** `V2` the default role set of a group, `H-A05` the homogeneous set, `R1` to `R4` the
  four random role sets. `G0` the default chain, then `chain`, `parallel`, `hierarchy`, `dense` and
  `random_p0.2`, `random_p0.5`, `random_p0.8`.
- **Job sets.** Run records are grouped in job sets, and `analysis/jobsets.json` maps each cell of the design to
  its job sets. `srcT_*` and `src[MC]_pilot_v2_low` hold the topology lever, `srcR_*` the role lever, `srcSA_*`
  the single-agent samples, `srcQ_*` question answering, `srcE_pilot_effort` the effort pilot, and `e1_*`,
  `e2d_*`, `e3_*` the three experiments of `experiments/`.

## Blocks of the three reports

`registry_status` lists the job sets of each cell with their completed and graded runs. `ladder` holds every rung
and every paired difference by fold and effort level. `variance` holds the variance decomposition of the topology
and role levers. `theory` and `mechanism` hold the quantities of Section 3 and the node-level measurements.
`primary_family` holds the six Holm-corrected tests, named `P1` (L3 against L1 at medium effort), `P2` (role
contrast, minimal to medium effort) and `P3` (between-graph variance, minimal to medium effort) on `M` and `C`.
`H3` collects the mechanism measurements by effort level, and `H4` the gain of majority voting over one call.
