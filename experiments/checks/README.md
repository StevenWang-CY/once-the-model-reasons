# Checks on the stored runs

Five scripts that recompute numbers of the paper from the run records of the main design. Each one reads the
records under `outputs/mas_runs/`, prints its numbers and writes no file. None calls an API.

| Script | What it prints | Where the paper reports it |
|---|---|---|
| `count_designs.py` | the designs that were run: distinct role-labeled DAGs, topologies up to isomorphism, and role sets (634, 94 and 188 in the paper) | Section 4 and Appendix B, "Nodes, tasks and models" |
| `tokens_by_effort.py` | mean input, output and reasoning tokens per single-agent call of gpt-5-nano by domain and effort level, on all questions and on the four-context subset | Appendix B, "Nodes, tasks and models" |
| `ladder_clustered.py` | ladder contrasts and effort comparisons with a bootstrap that draws questions and carries both graph sizes of a drawn question, next to the bootstrap of the paper | Appendix B, "Statistical analysis" |
| `subset_check.py` | the medium-effort ladder restricted to the 128 questions per domain on which high effort runs, next to the full design | Appendix C, "Benefit ladder and structural levers" |
| `pi_subsets.py` | within-question randomness, error correlation and the log decomposition on all questions and on the high-effort subset | Section 4.2 and Appendix C, "Checks of the bounds of Section 3" |

## Commands

    python experiments/checks/count_designs.py
    python experiments/checks/tokens_by_effort.py
    python experiments/checks/ladder_clustered.py [--B 4000] [--json out.json]
    python experiments/checks/subset_check.py
    python experiments/checks/pi_subsets.py

`ladder_clustered.py`, `subset_check.py` and `pi_subsets.py` also read the caches under `analysis/cache/` and do
not write to them. `ladder_clustered.py` writes a file only when `--json` names one.
