# Question pools

`manifests/` holds one CSV file per benchmark of the paper. A manifest lists item identifiers and metadata and
contains no question text. The executor reads the manifests through `mas/tasks.py` and loads the text of an item
from the public dataset.

| File | Benchmark | Source dataset | Rows | Assigned to a pool |
|---|---|---|---:|---:|
| `math.csv` | MATH | `EleutherAI/hendrycks_math` | 4,524 | 3,797 |
| `omni_math.csv` | Omni-MATH | `KbsdJames/Omni-MATH`, rule-gradable subset of `KbsdJames/omni-math-rule` | 2,797 | 2,692 |
| `codeforces.csv` | Codeforces | `open-r1/codeforces`, configuration `verifiable` | 3,457 | 3,074 |
| `hotpotqa.csv` | HotpotQA | `hotpotqa/hotpot_qa`, configuration `distractor` | 1,332 | 1,302 |
| `musique.csv` | MuSiQue | `dgslibisey/MuSiQue` | 1,993 | 1,803 |

## Which pools the paper uses

The manifests were frozen before the design of the paper, with seed 20261006, and they divide each benchmark into
disjoint pools. The question sets of the paper are drawn from two of them:

- `source_label` for mathematics and code;
- `qa_reserve_label` for question answering.

A group of the design takes 32 questions of one context from its pool (`mas/jobs.py`, `build_source_v2`). The 32
question identifiers of every group are stored in the `meta.json` of its job set, field `groups[].questions`, which
is part of the run records. The other pools of the manifests are not used by the paper.

## Columns

| Column | Content |
|---|---|
| `item_id` | identifier: `math/<subject>/<split>/<row>`, `omni/<row>`, `cf/<contest>/<problem>`, `hotpot/<split>/<id>`, `musique/<split>/<id>` |
| `bench`, `split`, `task` | benchmark, split of the source dataset, and task (subject, domain, problem category or question type) |
| `t_context` | the context of the paper: the task, with a difficulty band where the benchmark has one (`geometry\|L5`, `Algebra\|high`, `dp\|low`, `bridge`) |
| `level` | difficulty as the source gives it: MATH level, Omni-MATH difficulty, Codeforces rating, HotpotQA level |
| `cluster_id`, `cluster_hash`, `cluster_size`, `representative` | near-duplicate clusters. Only the representative of a cluster is assigned to a pool |
| `status`, `pool`, `pool_rank` | `assigned` or `excluded`, the pool, and the rank of the item inside its pool |
| `exclusion_reason`, `other_reasons` | why an item is excluded: a figure in a MATH problem, a near duplicate, a Codeforces problem without rating or with special input, an Omni-MATH item with missing information |
| `flags` | Codeforces only: whether the hidden tests are the official ones or generated, and the split of the source dataset |
| `role_M`, `role_C`, `role_MC`, `prescreen_used` | labels of the freeze that the paper does not use |

In `omni_math.csv`, 49 excluded rows carry the label "N31" in `exclusion_reason`. It names the rule that removed
Omni-MATH items whose statement lacks information needed to answer, for example a missing figure
(`docs/design_notes.md`).

## Getting the question text

`python -m mas.fetch_data cf qa` downloads the Codeforces statements and the HotpotQA and MuSiQue contexts of the
pooled items into `outputs/mas_runs/data/`. MATH and Omni-MATH are read from files under
`outputs/prescreen/data/`. The hidden tests of Codeforces are fetched by `graders/tools/fetch_cf_tests.py`.
