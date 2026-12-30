# Table S9. AFlow and majority voting on multi-hop QA

Each search selected a workflow on 200 validation questions. Both workflows ran on the same 256 held-out questions with gpt-5-nano at medium effort. After filtering, the primary search retained 253 questions and the independent repeat retained 251.

Calls are averages per question. Each difference is the selected workflow's accuracy minus the row's accuracy in percentage points, with a paired 95% interval.

| Method | Calls | First (%) | Difference [95% CI] | Calls | Second (%) | Difference [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| Selected workflow | 2.12 | 67.2 | — | 7.00 | 68.3 | — |
| One-call start | 1 | 29.9 | +37.3 [+33.0, +41.6] | 1 | 31.4 | +36.9 [+33.0, +40.9] |
| **Votes at matched calls** | | | | | | |
| Single-agent prompt | 2 | 67.5 | -0.3 [-2.7, +2.0] | 7 | 69.1 | -0.8 [-3.8, +2.2] |
| Workflow answering prompts | 2 | 68.3 | -1.1 [-3.4, +1.1] | 7 | 69.0 | -0.7 [-3.0, +1.7] |
| Final prompt | 2 | 67.5 | -0.3 [-2.6, +2.0] | 7 | 68.1 | +0.2 [-1.8, +2.4] |
| **Votes at matched cost** | | | | | | |
| Single-agent prompt | 2 | 67.5 | -0.3 [-2.7, +2.0] | 4 | 68.3 | 0.0 [-3.0, +3.0] |
| Workflow answering prompts | 4 | 69.0 | -1.8 [-4.2, +0.4] | 7 | 69.0 | -0.7 [-3.0, +1.7] |
| Final prompt | 3 | 68.4 | -1.2 [-3.6, +1.1] | 5 | 67.8 | +0.5 [-1.4, +2.6] |

The matched-call votes round the workflow's mean call count down. The first two votes are the prespecified comparisons. The final-prompt vote is a diagnostic.

[First search](../results/aflow_Q_medium.json) · [Second search](../results/aflow_Q_medium_seed2.json) · [Question IDs](../pools/aflow_questions.json)
