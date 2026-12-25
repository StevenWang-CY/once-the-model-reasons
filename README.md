# Once the Model Reasons, Multi-Agent Structure Adds Little over Majority Voting

**AAMAS 2027** (Research Paper Track)

**Shi Wang\*, Chuyue Wang\*** · University of Pennsylvania · \*Equal contribution

Extended version (arXiv, forthcoming) | [Run records](https://github.com/StevenWang-CY/once-the-model-reasons/releases/tag/records-v1) | [Reproduction map](docs/reproduce.md) | [Citation](#citation)

This is the official repository of the paper: its code, prompts, question sets and result files. The paper
appears in the Proceedings of the 26th International Conference on Autonomous Agents and Multiagent Systems. The
extended version, forthcoming on arXiv, adds Appendices A to E.

![The benefit ladder, and what reasoning effort does to it](assets/overview.png)

## What the paper finds

The study holds one model, one role library, one node set and one set of questions fixed and varies only the
reasoning effort of the worker, gpt-5-nano, from minimal to high. Each layer of a multi-agent system (MAS) is
priced against majority voting over the same number of calls (L1): a homogeneous MAS with LLM aggregation (L2),
role prompts (L3, and L3' for the cross-validated best of five role sets) and topology (L4, the cross-validated
best of eight communication graphs). The tasks are competition mathematics, Codeforces programming and multi-hop
question answering.

- At minimal effort the homogeneous MAS adds 9.2 points over majority voting on question answering. One call
  under the node prompt already scores 9.6 points above the single-call prompt there.
- From medium effort on no rung beats majority voting on mathematics or question answering. At medium effort a
  gain of 3 points is ruled out on mathematics and on code.
- On code at high effort the cross-validated role set keeps 4.5 points (95% interval -0.1 to 9.1), and the
  homogeneous MAS gains as much.
- Role prompts never help at equal calls.
- On gpt-oss-20b, a second reasoning model, no rung beats majority voting at any effort level on any task.
- The within-question randomness of single-agent resamples, Π = E_q[p_q(1 - p_q)], predicts what majority voting
  buys over one call and caps what selecting among the samples can add.
- A pilot of 32 structure runs, placed on the questions where the single-agent samples disagree, reaches the
  verdict of the full experiment in 90% of pilots and reports the probability that its own verdict is wrong.

Each rung minus majority voting at equal calls, gpt-5-nano, in points. Bold: the 95% interval excludes zero.
The table is Table 2 of the paper for this model; `python tables/tab_ladder.py` writes it for all four models
from `results/`.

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
| Multi-hop QA | L2 - L1 | **+9.2** | -0.8 | -1.4 | -2.1 |
| | L3 - L1 | **+7.2** | **-3.1** | **-4.0** | -2.1 |
| | L3' - L1 | **+7.5** | **-3.1** | **-3.2** | -3.3 |
| | L4 - L1 | **+6.9** | **-3.5** | **-3.0** | -1.5 |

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
| `figures/`, `tables/` | Generators of the paper's data figures and of Table 2, with their outputs |
| `docs/` | Design, reproduction map, data, run records, models |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # API keys; needed only to run a model
```

Tested with Python 3.13. Run every command from the repository root.

## Quick start

Table 2 and the data figures are generated from the stored results, so these commands need nothing but this
repository:

```bash
python tables/tab_ladder.py            # Table 2 as Markdown, tables/tab_ladder.md
python figures/make_all.py             # Figures 2 to 4, S1 and S2, figures/*.pdf
python -m pytest mas/tests graders/tests analysis/tests -q
```

## Data and run records

The repository holds item ids, not benchmark text. [docs/data.md](docs/data.md) names the five benchmarks, their
licences and the commands that fetch the questions. The run records (every output, token count and grade, with
the hashes of the prompts) are attached to the release
[`records-v1`](https://github.com/StevenWang-CY/once-the-model-reasons/releases/tag/records-v1) of this repository, one
archive per job set. `python -m mas.fetch_records` downloads them, checks them against their checksums and extracts
them. They create `outputs/` and fill `analysis/cache/`, which the code reads.
[docs/records.md](docs/records.md) describes the files.

## Reproducing the paper

Tables and figures are regenerated in two steps. The first step needs the run records, the second nothing but
this repository.

| Step | Command | Reads | Writes |
|---|---|---|---|
| Analysis | `python analysis/run_all.py`, `run_oss.py`, `run_anchors.py`, `regimes.py`, `screen.py`, `strata.py`, `role_signfree.py`, `active.py`, `predict.py` | run records in `outputs/`, `analysis/jobsets.json` | `results/*.json` |
| Table 2 | `python tables/tab_ladder.py` | `results/` | `tables/tab_ladder.md` |
| Figures 2 to 4, S1, S2 | `python figures/make_all.py` | `results/` | `figures/*.pdf` |

[docs/reproduce.md](docs/reproduce.md) names, for each table and figure of the paper and for the numbers its text
reports, the command, the input and the result file. Start the analysis commands with `PYTHONHASHSEED=0`, which
fixes the order of the bootstrap units, so that intervals and p-values come out the same on every run.

## Running the experiments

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
