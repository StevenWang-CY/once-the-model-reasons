# Data

The repository redistributes no benchmark text. It holds the ids of the questions and the code that fetches them.

## The five benchmarks

| Benchmark | Used for | Source | Licence, as its source states it |
|---|---|---|---|
| MATH | mathematics: geometry and intermediate algebra, level 5 | `EleutherAI/hendrycks_math` on Hugging Face; original repository `hendrycks/math` | MIT |
| Omni-MATH | mathematics: seven contexts in two difficulty bands | `KbsdJames/Omni-MATH` on Hugging Face | Apache 2.0 |
| Codeforces | code: eight contexts, ratings 800 to 2199 | `open-r1/codeforces` on Hugging Face, configuration `verifiable` | the dataset card names CC BY 4.0 in its header and ODC-By 4.0 in its text |
| HotpotQA | question answering: bridge and comparison questions, distractor setting | `hotpotqa/hotpot_qa` on Hugging Face | CC BY-SA 4.0 |
| MuSiQue | question answering: two-hop and three-to-four-hop questions | `dgslibisey/MuSiQue` on Hugging Face (MuSiQue-Ans); original repository `StonyBrookNLP/musique` | CC BY 4.0 (the repository's licence file) |

Licences were read from the pages of each source on 22 December 2026.

## Question pools

`pools/manifests/<benchmark>.csv` lists every item of a benchmark with its context, its pool and its rank in the
pool. A job-set builder draws the questions of a context from one pool with a seeded shuffle and leaves out the
questions that earlier job sets used. The 32 question ids of every group are stored in the `meta.json` of its
job set ([records.md](records.md)). `pools/README.md` describes the columns.

## Fetching the questions

Question answering and Codeforces statements are fetched by id:

```bash
python -m mas.fetch_data qa      # HotpotQA and MuSiQue contexts  -> outputs/mas_runs/data/qa_items.jsonl.gz
python -m mas.fetch_data cf      # Codeforces statements          -> outputs/mas_runs/data/cf_statements.jsonl.gz
```

MATH and Omni-MATH are read from files that the user places under `outputs/prescreen/data/`:

| File | Content |
|---|---|
| `math_<subject>.parquet`, `mathtest_<subject>.parquet` | the train and test split of one MATH subject, as `EleutherAI/hendrycks_math` distributes them (subjects: algebra, counting_and_probability, geometry, intermediate_algebra, number_theory, prealgebra, precalculus) |
| `omni.parquet` | Omni-MATH, as `KbsdJames/Omni-MATH` distributes it |
| `omni_rule.jsonl` | the subset of Omni-MATH that is graded by rule, from the repository `KbsdJames/omni-math-rule` |

The runs of the paper read these files with the following SHA-256 hashes.

| File | SHA-256 |
|---|---|
| `math_geometry.parquet` | `9dbf5e5b55499e696e0ba72da9d85d4f0be3acbf7eaa6cb014b0fc78bb63784f` |
| `math_intermediate_algebra.parquet` | `0c87f3798ebdfb915b1f9b6fc13c1a8d064c3cb91631ccbe85b83ed5d71150f6` |
| `mathtest_geometry.parquet` | `98720f3a8134ad9784fd8951195245264495df03ffc5c9485a9a54ff5ae2431a` |
| `mathtest_intermediate_algebra.parquet` | `e859f72486c951c2017da880541ca729940eaa986b0364eb23e238983df9bfeb` |
| `omni.parquet` | `4561b4547e2ddd0f9734c6c49ba8050c43072dd2e2d841776313d2edab2e2fbd` |
| `omni_rule.jsonl` | `d566d5b5a9865a04b507fdc4c0669cf0ff391748e13f190ecc925e78b584b172` |

## Hidden tests for code

Programs are graded against the hidden tests of each Codeforces problem in a sandbox.
`graders/tools/fetch_cf_tests.py` fetches the tests, and `graders/README.md` describes the sandbox and its
container.

## What the run records contain

A run record stores the output of every call and the hashes of its two messages, not the messages. The system
prompts are stored once, by hash, and the user message is rebuilt from the question text and the upstream outputs
of the record (`mas/executor.py`). The records therefore hold no benchmark text beyond what a model output
quotes, and rebuilding a prompt needs the questions fetched as above.
