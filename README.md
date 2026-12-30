# Once the Model Reasons, Multi-Agent Structure Adds Little over Majority Voting

**Accepted at AAMAS 2027** (Research Paper Track)

**Shi Wang\*, Chuyue Wang\*** · University of Pennsylvania · \*Equal contribution

Extended version (arXiv, forthcoming) | [Run records](https://github.com/StevenWang-CY/once-the-model-reasons/releases/tag/records-v1) | [Reproduction map](docs/reproduce.md) | [Citation](#citation)

This repository contains the code, prompts, question IDs and results for the paper. Start with
[Table 2 for all four models](tables/tab_ladder.md) and [Table S9 for AFlow](tables/tab_aflow.md).
[Rebuild both tables and the figures](#quick-start) from stored results without an API key.
The [run records](https://github.com/StevenWang-CY/once-the-model-reasons/releases/tag/records-v1)
cover 254,759 runs across 126 job sets in the main study and pilots. The AFlow reports include the selected
workflows, prompts and validation scores for both searches.

![The benefit ladder, and what reasoning effort does to it](assets/overview.png)

## What the paper finds

The study holds one model, one role library, one node set and one set of questions fixed and varies only the
reasoning effort of the worker, gpt-5-nano, from minimal to high. Each layer of a multi-agent system (MAS) is
priced against majority voting over the same number of calls (L1): a homogeneous MAS with LLM aggregation (L2),
role prompts (L3, and L3' for the cross-validated best of five role sets) and topology (L4, the cross-validated
best of eight communication graphs). The tasks are competition mathematics, Codeforces programming and multi-hop
question answering.

- At minimal effort, homogeneous solvers and an aggregator beat voting by 9.2 percentage points on multi-hop
  QA at 2.5 times the cost. Changing the prompt alone also improves a single call by 9.6 points.
- From medium effort on, no rung reliably beats voting on mathematics or QA. At medium effort the one-sided
  bounds rule out a three-point gain for the default roles (L3) on mathematics and code.
- On multi-hop QA at medium effort, the workflows from [two independent AFlow searches](tables/tab_aflow.md)
  trail voting by 0.3 and 0.8 points at matched calls. Both comparisons rule out a three-point gain.
- On code at high effort, the best role set leads voting by 4.5 points (95% interval −0.1 to +9.1).
  The homogeneous system leads by 4.1 points. Neither interval excludes zero.
- Default roles show no reliable benefit when we pool the two shapes. In [24 exploratory comparisons by
  shape](results/role_by_shape.txt), one favors the default roles. On the mathematics star at medium effort
  the gain is 3.3 points over homogeneous solvers, with a pointwise 95% interval of +0.6 to +6.5.
- On gpt-oss-20b, a second reasoning model, no rung reliably beats voting in the tested settings.
- Within-question randomness, Π = E_q[p_q(1 − p_q)], predicts the gain from voting over one call.
  The gain from coordination still needs a direct comparison.
- Across [90 settings](experiments/pilot_validation/README.md), a stratified pilot targeting 32 question and
  graph size pairs agrees with the full decision in 89.9% of trials. It detects 71.6% of gains of at least
  three points, with 7.6% false alarms. Always voting agrees in 87.8% and detects none.

The table shows accuracy differences from voting at equal calls for gpt-5-nano, in percentage points.
**Bold** means the 95% interval excludes zero. A dagger (†) marks an estimate above what an oracle selecting
from the baseline samples could add. Changing the prompt can change the answers available to the aggregator.

| Task | Rung | minimal | low | medium | high |
|---|---|---:|---:|---:|---:|
| Mathematics | L2 - L1 | -0.1 | **-2.7** | **-2.4** | -1.4 |
| | L3 - L1 | **-5.0** | **-3.7** | -1.2 | -2.1 |
| | L3' - L1 | **-5.1** | **-3.9** | -1.5 | -3.4 |
| | L4 - L1 | **-5.0** | **-4.2** | -1.2 | -0.7 |
| Code | L2 - L1 | -2.1 | -0.8 | +0.1 | +4.1 |
| | L3 - L1 | **-5.3** | **-3.0** | -1.3 | +1.2 |
| | L3' - L1 | **-4.3** | **-2.9** | **-3.4** | +4.5 |
| | L4 - L1 | **-4.7** | **-2.7** | -1.3 | -0.2 |
| Multi-hop QA | L2 - L1 | **+9.2**† | -0.8 | -1.4 | -2.1 |
| | L3 - L1 | **+7.2**† | **-3.1** | **-4.0** | -2.1 |
| | L3' - L1 | **+7.5**† | **-3.1** | **-3.2** | -3.3 |
| | L4 - L1 | **+6.9**† | **-3.5** | **-3.0** | -1.5 |

High effort, and L2 and L3' at medium effort on mathematics and code, run on four contexts per task; every other
cell runs every question ([docs/experiments.md](docs/experiments.md)).

## Repository layout

| Path | Contents |
|---|---|
| `mas/` | The executor: role library loader, graph generators, job-set builders, model clients, runner |
| `graders/` | Answer extraction and grading for mathematics, code and question answering |
| `library/` | The frozen library of 14 role prompts, and the variant with two added roles used by one experiment |
| `pools/` | Question pools of the five benchmarks, as item ids |
| `analysis/` | Estimators (ladder, variance decomposition, within-question randomness, pilot) and the job-set registry |
| `experiments/` | The four experiment families outside the main design, each with its own README |
| `results/` | Stored outputs of the analysis, from which the tables and the data figures are generated |
| `figures/`, `tables/` | Generators and outputs for the data figures and Tables 2 and S9 |
| `docs/` | Design, reproduction map, data, run records, models |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Run all commands from the repository root. The stored estimates use Python 3.13.7 and `PYTHONHASHSEED=0`.

## Quick start

These commands read the stored results. Some tests require local benchmark files or a code sandbox and skip when those are unavailable.

```bash
python tables/tab_ladder.py            # Table 2 as Markdown, tables/tab_ladder.md
python tables/tab_aflow.py             # Table S9, tables/tab_aflow.md
python figures/make_all.py             # Figures 2 to 4, S1 and S2, figures/*.pdf
python -m pytest mas/tests graders/tests analysis/tests -q
```

## Data and run records

The repository holds item ids, not benchmark text. [docs/data.md](docs/data.md) names the five benchmarks, their
licences and the commands that fetch the questions. Outputs, token counts, grades and prompt hashes
for the main study and pilots are attached to the release
[`records-v1`](https://github.com/StevenWang-CY/once-the-model-reasons/releases/tag/records-v1) of this repository, one
archive per job set. `python -m mas.fetch_records` downloads them, checks them against their checksums and extracts
them. They create `outputs/` and fill `analysis/cache/`, which the code reads.
[docs/records.md](docs/records.md) describes the files.

## Reproducing the paper

The [reproduction map](docs/reproduce.md) links each reported comparison to its inputs and commands.
To check three Appendix C analyses directly from the release, run

```bash
export PYTHONHASHSEED=0
python -m mas.fetch_records
python experiments/checks/role_by_shape.py
python experiments/checks/regimes_oss.py
python experiments/checks/time_limit_nano.py
```

Compare the output with [the role contrasts](results/role_by_shape.txt),
[the matched model comparison](results/regimes_oss.txt) and
[the 15-minute time limit analysis](results/time_limit_nano.txt). The latter estimates how interrupted
calls could change accuracy and output tokens on the Table 2 subset.

| Step | Command | Reads | Writes |
|---|---|---|---|
| Analysis | `python analysis/run_all.py`, `run_oss.py`, `run_anchors.py`, `regimes.py`, `screen.py`, `strata.py`, `role_signfree.py`, `active.py`, `predict.py` | run records in `outputs/`, `analysis/jobsets.json` | `results/*.json` |
| Table 2 | `python tables/tab_ladder.py` | `results/` | `tables/tab_ladder.md` |
| Table S9 | `python tables/tab_aflow.py` | `results/aflow_Q_medium*.json` | `tables/tab_aflow.md` |
| Figures 2 to 4, S1, S2 | `python figures/make_all.py` | `results/` | `figures/*.pdf` |

## Running the experiments

Only live model runs require credentials and may incur charges. For those runs, copy `.env.example` to `.env`
and fill in the variables for your backend.

Job sets are built and run with the `mas` command line ([docs/experiments.md](docs/experiments.md)):

```bash
python -m mas build-source-v2-replay --from-jobset srcM_pilot_v2_low --name NAME --effort medium
python -m mas run --jobset NAME --max-usd 5 --charge-mode lean
```

A run is one execution of one structure on one question, and a job set fixes its questions, graphs, role sets and
output caps.

Two of the four models are no longer served by the API that ran them: gpt-5-nano (snapshot 2025-08-07) and
gpt-4.1-nano. gpt-6-luna is on the OpenAI API, and gpt-oss-20b has open weights
([docs/models.md](docs/models.md)). The run records are therefore the way to check a number of the paper that
involves the first two.

## Citation

```bibtex
@inproceedings{wang2027once,
  author    = {Shi Wang and Chuyue Wang},
  title     = {Once the Model Reasons, Multi-Agent Structure Adds Little over Majority Voting},
  booktitle = {Proceedings of the 26th International Conference on Autonomous Agents and Multiagent Systems (AAMAS 2027)},
  year      = {2027},
  address   = {Hanoi, Vietnam},
  publisher = {IFAAMAS}
}
```

## License

Code: MIT ([LICENSE](LICENSE)). Result files, run records and documentation:
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), the licence of the paper. Third-party code keeps its own
licence ([THIRD_PARTY.md](THIRD_PARTY.md)), and each benchmark, also where a run record quotes it, keeps its own
([docs/data.md](docs/data.md)).

## Contact

Shi Wang (stevew29@sas.upenn.edu), Chuyue Wang (wangcy07@sas.upenn.edu).
