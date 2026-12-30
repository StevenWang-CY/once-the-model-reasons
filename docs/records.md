# Run records

The run records for the main study and pilots are attached to the release
[`records-v1`](https://github.com/StevenWang-CY/once-the-model-reasons/releases/tag/records-v1) of this repository,
one archive per job set. Extracted at the repository root they create `outputs/` and fill `analysis/cache/`.
Neither is part of the git tree.

## Fetching

```bash
python -m mas.fetch_records                  # every job set, the prompt registry and the analysis caches
python -m mas.fetch_records srcQ_T_low       # the named job sets and the prompt registry
python -m mas.fetch_records --list           # what the release holds
```

The command downloads each file to `outputs/release/`, compares it with its SHA-256 in `SHA256SUMS` and extracts
it at the repository root. A job set that is already under `outputs/mas_runs/` is kept as it is. Files downloaded
by hand from the release page are used with `--from DIR`. To inspect the runs behind one result, fetch the job
sets that `analysis/jobsets.json` names for it.

| File of the release | Content |
|---|---|
| `<jobset>.tar.gz` | one job set, `outputs/mas_runs/<jobset>/` |
| `prompt_registry.tar.gz` | `outputs/mas_runs/prompt_registry.jsonl` |
| `analysis_cache.tar.gz` | the caches under `analysis/cache/` that stand in for the code sandbox |
| `MANIFEST.tsv` | every archive with its model, number of jobs, number of completed runs, size and SHA-256 |
| `SHA256SUMS` | the checksums, in the format that `sha256sum -c` reads |

## Layout

```
outputs/mas_runs/
  <jobset>/
    jobs.jsonl        one job per line: the question, the graph or the single-agent prompt, the effort level, the run id
    meta.json         how the job set was built: groups (context, graph size, default role set, graphs, questions),
                      output caps, model, the role library and its hash, the arguments of the builder
    runs.jsonl.gz     one record per run, appended as runs finish; the last record of a run id counts
    serving.json      for gpt-oss-20b and for runs on Azure: the serving sessions of the job set
  prompt_registry.jsonl   every distinct system prompt, by hash
```

Paths in `meta.json` are paths of this repository.

## A run record

| Field | Content |
|---|---|
| `run_id` | identifier of the job. A rerun of the same job has the same id |
| `job` | the job as built: benchmark, question id, context, graph (nodes, edges, family), role set, effort level, repeat index |
| `library`, `model` | version and hash of the role library; model, effort level, output caps and request settings |
| `status` | `completed` or `infra_failure`. A run with a call that fails at the API after its retries is an infrastructure failure. It is run again and is never scored |
| `calls` | one entry per call: role, role type, depth in the graph, predecessors, output cap, output text, token usage, cost at list price, latency, truncation flag, and the hashes of the system and the user message |
| `final` | the final answer of the run |
| `grade` | status and score from the grader. Code is graded after the run, in the sandbox. `options` is a hash of the grader's option set when the run was graded. That set had six more fields, for graders that this repository does not include, so `GraderOptions().fingerprint()` returns another hash here for the same rules |
| `n_calls`, `in_tok`, `out_tok`, `cost_usd`, `n_truncated` | totals of the run |
| `backend`, `hardware` | for gpt-oss-20b: the serving stack and the GPU type of the run. For runs on an Azure deployment: `backend` is `azure-openai` |

An answer cut off at its output cap is graded as it is and carries the truncation flag.

A call that needed more than one attempt lists the failed ones under `errors`, with their kind, the message and the start
time. A failed attempt left no output. `APIConnectionError` and `RemoteProtocolError` are broken connections, `429` is a
rate limit. `ReadTimeout` means that the client gave up a call of gpt-oss-20b at its time limit and drew it again. The limit
was two hours until 22 December 2026 and is eight hours since. It touched 20 single calls on mathematics and 4 on code in
`srcSA_oss_high`. The registry reads `srcSA_oss_high_M_a100` and `srcSA_oss_high_C_a100` instead, and no call of the job sets
it names reached the limit.

For gpt-5-nano, `APITimeoutError` identifies calls redrawn after the 900-second limit. On the 128 high-effort
questions per task in Table 2, this affected 66 of 512 single calls on mathematics and 73 of 512 on code.
The main analysis counts accepted calls. [The sensitivity calculation](../experiments/checks/time_limit_nano.py)
substitutes at least 68,000 output tokens for each redraw and imputes accuracy from answers of at least
45,000 tokens. If a question has no such answer, it adjusts the measured accuracy by the average within-question
difference between long and short answers. The interrupted answers are unobserved.

## From records to results

`analysis/jobsets.json` names, for every lever, effort level, model and task, the job set that holds the runs.
The analysis loads the last record of each run id, keeps completed and graded runs, and caches slim rows under
`analysis/cache/`. A cell takes the first job set of its registry entry whose graded coverage is at least 0.95.
[reproduce.md](reproduce.md) lists the commands.

Analysis caches that stand in for the code sandbox are in `analysis_cache.tar.gz`: the answer classes used by majority
voting on mathematics, the signatures of programs on the public examples, and the grades of answering nodes.
With them the code results regenerate without a sandbox.
