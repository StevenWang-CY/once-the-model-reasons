# Graders

Grades the final answer of a run: a mathematics answer, a program, or a question-answering answer. The executor
(`mas/grading.py`) calls this package for mathematics and question answering while a job set runs. Code is graded
afterwards in a sandbox, through `graders/tools/mas_code.py`.

## Interface

```python
from graders import grade, grade_batch, GraderOptions      # run from the repository root

r = grade("MATH", {"id": "m1", "answer": r"\frac{1}{2}"}, response_text, response_meta={"status": "completed"})
# -> {"benchmark": "math", "item_id": "m1", "score": 1.0, "status": "ok", "failure_type": None,
#     "details": {...}, "attempts": 1, "grader_version": ..., "options_fingerprint": ...}

rows = grade_batch(records, GraderOptions(), parallel=8, out_path="graded.jsonl")   # resumable JSONL
```

Command line: `python -m graders selfcheck | grade-file IN OUT [--items FILE] [--parallel N] [--backend B]`.

The benchmark names are `math` (MATH), `omni_math`, `codeforces`, `hotpotqa` and `musique`.

### Score, status, failure type

| status | meaning | score |
|---|---|---|
| `ok` | an answer or a program was extracted and judged | 1, 0, or a fraction (question-answering F1). A wrong answer and a program failure (WA, TLE, RE, MLE, CE) are `ok` with score 0 and `failure_type` set |
| `model_failure` | the response holds nothing gradable: no closed `\boxed{}`, no code block, no `Answer:` line, an empty output | 0 |
| `infra_failure` | the grader could not run: no response from the API, sandbox launch error, harness exception, host timeout, missing dependency | `None`, never 0 |

- An infrastructure failure is retried up to `max_infra_retries = 2` times. A model failure is never retried.
- `response_meta={"status": "incomplete"}` marks an output cut off at its token cap. The partial text is graded as
  it is, and `details.truncated` is set. In the paper a truncated answer therefore counts as wrong.
- `grade_batch` skips rows that already carry a grade and tries infrastructure failures again.

## Extraction rules

- **Mathematics.** The content of the last closed `\boxed{...}` (also `\fbox{...}` and `\boxed 5`). A trailing
  unclosed box is skipped in favour of the previous closed one. Equality is decided by Math-Verify 0.9.0, with the
  reference parsed as `$reference$` and the prediction as `\boxed{content}`. The MATH reference is the last boxed
  expression of the reference solution.
- **Code.** The last closed `python`, `py`, `python3` or bare fenced block. With the default options a final block
  that is opened and never closed is accepted, and so is a response without any fence that parses as Python.
  The exports of code runs (`graders/tools/mas_code.py`, `analysis/node_code.py`) repair the response first
  (`mas.grading.code_text_for_grading`): a final block without its opening fence is wrapped, and when the
  program extracted from the response does not parse as Python, the last fenced block that parses is taken,
  also one whose opening fence follows prose on the same line.
- **Question answering.** The text after the last `Answer:` marker (case-insensitive, markdown emphasis removed).
  The paper scores question answering by exact match of this answer after lower-casing and removing articles and
  punctuation (`qa_metric="answer_em"` in `mas/grading.py`). The supporting-fact metrics of HotpotQA are computed
  and stored in `details`, and the paper does not use them.

`GraderOptions()` is the configuration of every run in the paper. `GraderOptions.prescreen()` reproduces the
stricter graders of an earlier stage (`docs/design_notes.md`, entry "pre-screen").

## Code execution

A Codeforces program is run on the official tests of the problem with the comparison of the open-r1 `codeforces`
script: empty lines dropped, yes and no upper-cased, whitespace collapsed, or the generated checker of the dataset
where the problem has one. The time limit is three times the limit of the problem, because the limits were set
for C++. The memory limit is applied as `RLIMIT_AS`. Execution stops at the first failing test, and a time-limit verdict is confirmed by one more run. One execution gets
1 CPU, 1 GB, 256 processes and a 256 MB temporary file system.

Expected outputs never stay readable by the program. The job arrives on standard input, the bootstrap reads it and
closes the descriptor, the files of a test are deleted after the test, and the result is written to a private
duplicate of standard output with a nonce.

### Sandboxes

- **Docker** (`GRADERS_BACKEND=docker`): `--rm --network none --cpus --memory --pids-limit --read-only --tmpfs /tmp
  --user 65534:65534 --cap-drop ALL --security-opt no-new-privileges`. The image is `python:3.11-slim`, and the
  runner uses the standard library only.
- **Apptainer or SingularityCE** (`GRADERS_BACKEND=apptainer`): `exec --containall --cleanenv --net --network none`,
  a read-only image, and a scratch directory per execution bound to `/tmp` and deleted afterwards.
  `GRADERS_SIF_DIR` names the directory that holds `python_3.11-slim.sif`, the same image converted with
  `apptainer pull python_3.11-slim.sif docker://python:3.11-slim`.
- `GRADERS_IMAGE_CF` overrides the image.
- `python -m graders selfcheck` runs a probe inside every configured image. It fails unless the user is not root,
  the network and DNS are unreachable, the root file system is read-only and `/tmp` is writable. Run it before
  every grading job.
- `GRADERS_SANDBOX_PAR` or `--parallel` caps the number of concurrent containers.

## Grading the code runs of a job set

```bash
# tests of the problems of a job set, fetched from open-r1/codeforces (configuration `verifiable`)
python -m graders.tools.fetch_cf_tests --jobs outputs/mas_runs/JOBSET/jobs.jsonl --out outputs/graders/cf_items/JOBSET.jsonl.gz
# completed runs that wait for a code grade, with the preprocessing of the executor
python -m graders.tools.mas_code export --jobset JOBSET --out shard.jsonl
# on the host that has the sandbox
python -m graders grade-file shard.jsonl graded.jsonl --items JOBSET.jsonl.gz --parallel 11 --backend apptainer
# back where the run records are; appends one graded record per run
python -m graders.tools.mas_code import --jobset JOBSET --graded graded.jsonl
```

`tools/slurm_grade.sh` is an example SLURM array job for the third step.

## Tests

`python -m pytest graders/tests` covers extraction, the mathematics and question-answering graders (including
equality with the official HotpotQA script) and the sandbox. The mathematics tests need `math-verify`, and the
sandbox tests need Docker or Apptainer. Tests whose dependency is absent are skipped.

## Layout

```
graders/
  core.py (grade)  batch.py (grade_batch)  options.py (GraderOptions)  __main__.py (command line)
  extract.py  math_grader.py  qa_grader.py  code_grader.py  sandbox.py
  runner/code_runner.py     runner that executes inside the container
  tools/                    fetch_cf_tests.py, mas_code.py, slurm_grade.sh
  vendor/hotpot/            the official HotpotQA evaluation script, used by one test (THIRD_PARTY.md)
  tests/
```
