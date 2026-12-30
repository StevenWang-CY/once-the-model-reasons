# Design notes

Two frozen data files carry short labels of design rules, and the code keeps the name of an earlier screening
stage in three places. This page states what each of them means. No label is part of a prompt.

## Labels in the role library

`library/family_A_final.json` and `library/family_A_generation.json` carry these labels in the fields `decisions`,
`tools_note`, `assembly` and `finalizer_formats`.

| Label | Rule |
|---|---|
| `N6` | The default chain. For any role set, the roles are linked in library order into a chain that ends at the Finalizer. |
| `N28` | Defaults of the library: minimal reasoning effort, and for mathematics the instruction to reason step by step and to end with the line `Final answer: \boxed{...}`. |
| `N39` | Format of code answers: the whole response is one Python code block, with the reasoning as comments at its top. |
| `N48` | Role types and valid role sets. Every role is a support, producer, critic or aggregator role. A role set for n nodes holds the Finalizer and n - 1 other roles, with at least one producer (two when n is 6 or more), at most floor((n - 1) / 2) critics and at most one aggregator (two when n is 6 or more). Role sets are drawn uniformly from the valid ones with a fixed seed. |
| `N49` | On HotpotQA the Finalizer outputs the answer and the identifiers of the supporting sentences. |
| `N52` | The choice of this library: a pipeline of roles that decompose, solve and verify, with 14 roles including the Finalizer, in an order that is also the order of the default chain. |
| `N53`, `N60` | `N53` would let nodes run code as a tool. `N60` turns tools off. No node of the paper uses a tool, and the library holds no tool role. |
| `N54` | Producers have no length limit in their prompt, and code producers inside a graph use the format of `N39`. `scorer_text` is the part of a role prompt that does not depend on the domain, the preamble and the job. The field name refers to a scorer that the paper does not use. |
| `N55` | Sentences of question-answering paragraphs are numbered `P<paragraph>.S<sentence>`. HotpotQA answers list supporting sentences and MuSiQue answers list supporting paragraphs. The paper scores the answer alone, by exact match. |
| `N56` | Composition of the library: at least three producers and at most two aggregators besides the Finalizer. |
| `N59` | A cap of about 2,000 output tokens per call, the default when the library was written. The runs of the paper set their caps per effort level (Appendix B). |

The library calls role `A14` the Finalizer. The paper calls it the LLM Aggregator.

## Label in a manifest

| Label | Rule |
|---|---|
| `N31` | Omni-MATH items whose statement lacks information needed to answer were excluded before the pools were frozen. One single call was run per item. An item was removed when the response reported missing information, or when a manual check found a missing figure or a malformed statement. 49 rows of `pools/manifests/omni_math.csv` carry the label in `exclusion_reason`. |

## Pre-screen

Before the design of the paper was fixed, single calls were run on samples of each benchmark to tune the
single-agent prompt of each domain. The code keeps the name of that stage in three places.

- `prescreen` and `prescreen_numbered` name the single-agent prompt (`mas/executor.py`, `prescreen_prompt`). Every
  single call of the paper uses it. On question answering the paper uses `prescreen_numbered`, which shows the
  paragraphs with numbered sentences, as the nodes of a MAS see them.
- `GraderOptions.prescreen()` in `graders/options.py` holds the grader settings of that stage. No number of the
  paper uses them, and every run of the paper is graded with `GraderOptions()`.
- The manifest column `prescreen_used` marks the items that were run in that stage.
