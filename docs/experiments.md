# The experiments

This page states the design that the code implements. The paper gives it in Section 4 and Appendix B.

## The benefit ladder

A multi-agent system (MAS) is a set of calls to one model, each under its own role prompt, that work on one shared
question and exchange messages along a communication graph. The ladder prices each layer of that structure
against majority voting over the same number of calls.

| Rung | What it is |
|---|---|
| L0 | One call under the single-agent prompt of the task |
| L1 | Majority voting over k = n such calls. On code, a plurality over the programs' outputs on the public examples |
| L2 | Homogeneous MAS: every node shares one solver prompt, and an LLM Aggregator gives the final answer. Mean of the chain and the star |
| L3 | Default roles averaged over the chain and parallel graph. The parallel graph can route through an intermediate aggregator |
| L3' | Cross-validated best of five specialized role sets, selected separately on the chain and star and averaged over both |
| L4 | The best of eight communication graphs, chosen and scored the same way |

Every rung makes the same n calls per question as L1, and every comparison is paired by question.

## Structures

- **Roles.** One library of 14 role prompts in five types: four support, four producer, three critic and two
  aggregator roles, and the LLM Aggregator, which reads the upstream answers and returns the final one
  (`library/family_A_final.json`). The library and the code call this role the Finalizer. A role set for n nodes adds n - 1 roles to the LLM Aggregator. It holds at
  least one producer (two when n is 6 or more), at most (n - 1) / 2 critics, rounded down, and at most one
  aggregator (two when n is 6 or more).
- **Graphs.** A structure is a directed acyclic graph over the nodes with the LLM Aggregator as its only sink.
  Each node sees the question and the answers of its in-neighbors. A group runs eight graphs: the default chain,
  a shuffled chain, a parallel graph, a hierarchy, a dense graph and three random graphs (`mas/graphs.py`).
- **Groups.** A group is a context (a problem source and difficulty band) with a graph size n of 4 or 7. It has
  32 questions (30 in one Omni-MATH context), one default role set and its eight graphs. The two sizes of a
  context share their questions. Every effort level replays the same role sets, graphs and questions.
- **Two levers.** The topology lever runs the eight graphs with the default role set. The role lever runs six
  role sets (the default, the homogeneous set and four random sets) on the chain and the star.

Over the 42 groups the two levers run 634 distinct role-labeled graphs, 334 in the topology lever and 306 in the
role lever. They cover 94 topologies up to isomorphism and 188 role sets (`experiments/checks/count_designs.py`).

## Tasks

| Task | Contexts | Groups | Grading |
|---|---|---:|---|
| Mathematics (M) | MATH level 5 (geometry, intermediate algebra); seven Omni-MATH contexts in two difficulty bands | 18 | last boxed expression against the reference, with the symbolic checker Math-Verify |
| Code (C) | eight Codeforces contexts, ratings 800 to 2199 | 16 | the program runs in a sandbox against the hidden tests |
| Multi-hop QA (Q) | HotpotQA bridge and comparison; MuSiQue two-hop and three-to-four-hop | 8 | exact match after normalization |

An answer that cannot be graded counts as wrong, and so does an answer cut off at its output cap.
`graders/README.md` gives the extraction and grading rules.

## Models and what each one ran

Runs are completed structure runs plus single-agent samples. Full: all 34 groups of mathematics and code.
Subset: four contexts per task. Samples: single-agent resamples per question.

| Model, effort | Topology lever | Role lever | Samples | Runs |
|---|---|---|---|---:|
| gpt-5-nano, minimal | full | full | 8 | 31,168 |
| gpt-5-nano, low | full | full | 8 | 29,019 |
| gpt-5-nano, medium | full | subset | 8 | 21,754 |
| gpt-5-nano, high | subset, n = 4 | subset, n = 4 | 4 | 8,043 |
| gpt-5-nano, question answering, all four levels | full | full | 8 (4 at high) | 24,237 |
| gpt-oss-20b, low | subset | subset | 8 | 13,691 |
| gpt-oss-20b, medium | subset, four graphs, n = 4 | subset, n = 4 | 8 | 6,664 |
| gpt-oss-20b, high | subset, four graphs, n = 4 | subset, n = 4 | 4 | 5,640 |
| gpt-oss-20b, question answering, all three levels | full at low; four graphs, n = 4 above | full at low; n = 4 above | 8 (4 at high) | 12,793 |
| gpt-6-luna, reasoning off | subset | subset | 8 | 13,684 |
| gpt-6-luna, low | subset | subset | 8 | 13,691 |
| gpt-6-luna, question answering, reasoning off and low | full | full | 8 | 13,566 |
| gpt-4.1-nano | subset | subset | 8 | 13,691 |
| gpt-4.1-nano, question answering | full | full | 8 | 6,783 |

Question answering runs at n = 4 only at high effort. A quarter of the cells are run twice, and half of them in
the topology lever at minimal effort. [models.md](models.md) gives the output caps and how each model is served.

## Statistics

- **Ladder contrasts.** Each rung minus L1, paired by question and graph size, with a bootstrap over these pairs stratified by
  context (`analysis/ladder.py`).
- **Structural variance.** For each lever the outcome variance is split into variance between structures,
  structure by question interaction and resampling noise, using the cells run twice. The paper reports the
  between-structure standard deviation net of noise, a permutation test, and the cross-validated best structure
  against the default (`analysis/variance.py`).
- **Tests.** Six tests with a Holm correction, on mathematics and on code: L3 is not above L1 by 3 points at
  medium effort, and the role contrast and the between-graph variance shrink from minimal to medium effort
  (`analysis/run_all.py`). A sign-free version of the role test stands outside this family
  (`analysis/role_signfree.py`).
- **Within-question randomness.** Π = E_q[p_q(1 - p_q)], estimated without bias from the resamples of each
  question, with its decomposition into a polarization term and a ceiling term (`analysis/regimes.py`).

## Job sets

A job set is one batch of runs: a list of jobs (`jobs.jsonl`), the description of its groups (`meta.json`) and
its run records (`runs.jsonl.gz`). `analysis/jobsets.json` is the registry that tells the analysis which job set
holds which cell: one entry per lever, effort level, model and task.

| Job sets | Content |
|---|---|
| `srcM_pilot_v2_low`, `srcC_pilot_v2_low`, `srcQ_T_low` | the groups of each task (questions, default role sets, graphs), run at low effort; every other topology job set replays them |
| `srcT_<effort>_<M,C>`, `srcQ_T_<effort>` | topology lever of gpt-5-nano |
| `srcR_<effort>_<M,C>`, `srcQ_R_<effort>` | role lever of gpt-5-nano |
| `srcSA_nano`, `srcSA_nano_med`, `srcSA_nano_high`, `srcSA_Qn_min`, `srcSA_Qn_low`, `srcSA_Qn_med`, `srcSA_Qn_high` | single-agent samples of gpt-5-nano |
| `srcT_oss_*`, `srcR_oss_*`, `srcSA_oss_*` | gpt-oss-20b on mathematics and code. The medium-effort role lever of a task is `srcR_oss_med_<M,C>` (default and homogeneous sets) with `srcR_oss_med_r14_<M,C>` (the four random sets) |
| `srcQ_T_oss_<effort>`, `srcQ_R_oss_<effort>`, `srcSA_oss_Q_<effort>` | gpt-oss-20b on question answering |
| `srcT_oss_high_C`, `srcSA_oss_high` | a first execution of code at high effort on H100 GPUs, and the single-agent samples of October at high effort. The registry names the later executions on A100 GPUs, `srcT_oss_high_C_a100`, `srcSA_oss_high_C_a100` and `srcSA_oss_high_M_a100` |
| `srcLnone_*`, `srcLlow_*`, `srcSA_Lnone`, `srcSA_Llow`, `srcSA_Qn_Lnone`, `srcSA_Qn_Llow` | gpt-6-luna, reasoning off and low effort |
| `srcAnone_*`, `srcSA_Anone`, `srcSA_Qn_Anone` | gpt-4.1-nano |
| `srcE_pilot_effort` | the effort pilot of Appendix D |
| `e1_*`, `e2d_*`, `e3_*` | the role control, the second execution and the generation experiment (`experiments/`) |

Building and running a job set:

```bash
python -m mas build-source-v2 --fold M --name NAME --contexts 'math:geometry|L5' --effort low   # new groups
python -m mas build-source-v2-replay --from-jobset srcM_pilot_v2_low --name NAME --effort medium
python -m mas build-roles --from-jobset srcM_pilot_v2_low --name NAME --effort medium --topology-jobset TOPOLOGY_NAME
python -m mas build-sa --from-jobsets srcM_pilot_v2_low srcC_pilot_v2_low --name NAME --efforts medium --k 8
python -m mas run --jobset NAME --max-usd 5 --charge-mode lean
python -m mas status --jobset NAME
```

The `params` block of a stored `meta.json` holds the arguments its job set was built with.

## Experiments outside the main design

| Folder | Question | Reported in |
|---|---|---|
| `experiments/role_control/` | Do role prompts help once nodes, calls and answering sources are matched? | Section 4.1; Appendix C, role prompts with answering sources matched |
| `experiments/generation/` | What does the LLM Aggregator do with its inputs, and does a MAS built to generate a new answer do better? | Section 4.3; Appendix C, selection, re-derivation and generation |
| `experiments/pilot_validation/` | Does the pilot's failure probability hold against constant rules, held-out pairs and a second execution? | Section 5; Appendix C, transferring the verdict |
| `experiments/checks/` | Counts of the tested designs, tokens per call, the ladder with questions clustered across graph sizes, randomness across models and question subsets, sensitivity to time limits | Appendix B and C |
