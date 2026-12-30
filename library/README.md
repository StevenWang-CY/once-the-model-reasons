# Role library

| File | Content |
|---|---|
| `family_A_final.json` | the 14 role prompts of the paper, with their input rules and the instructions of each domain. Every MAS of the main design takes its nodes from this file |
| `family_A_generation.json` | the same 14 roles and two more support roles, First-Part Solver (`B01`) and Remaining-Parts Solver (`B02`). Only the partition-and-merge runs of `experiments/generation` use it |

Both files are frozen, byte for byte as the runs used them, because every run record stores the hash of its library.
That includes the free-text fields `version` and `e3_note` of the second file. `mas/config.py` holds the first 16
hexadecimal digits of the SHA-256 hash of `family_A_final.json` (`197bd6be24d1ab0e`).
The executor refuses to run a job set built with another library file unless `--allow-library-mismatch` is given.
`experiments/generation/build_jobsets.py` checks that the 14 roles of the second file equal those of the first.

## Roles

The order below is the library order, which is also the order of the default chain (role table of Appendix B).

| Id | Name | Type |
|---|---|---|
| `A01` | Problem Analyst | support (`S`) |
| `A02` | Decomposer | support (`S`) |
| `A03` | Strategy Planner | support (`S`) |
| `A04` | Evidence Collector | support (`S`) |
| `A05` | Direct Solver | producer (`P`) |
| `A06` | Plan Implementer | producer (`P`) |
| `A07` | Alternative-Method Solver | producer (`P`) |
| `A08` | Step Verifier | critic (`C`) |
| `A09` | Test Designer | critic (`C`) |
| `A10` | Requirement Auditor | critic (`C`) |
| `A11` | Reviser | producer (`P`) |
| `A12` | Consistency Selector | aggregator (`A`) |
| `A13` | Synthesizer | aggregator (`A`) |
| `A14` | Finalizer | `F` |

The library and the code call role `A14` the Finalizer. The paper calls it the LLM Aggregator.

## How a prompt is assembled

`mas/roles.py` builds the system prompt of a node from three fields of its role: `scorer_text` (the preamble and
the role's job), `input_rule`, and the entry of `category_specific` for the domain. The user message holds the
task, then the outputs of the node's in-neighbors, each labeled with the sending role (`assembly.user`,
`assembly.upstream_item`). Producers, aggregators and the Finalizer end with a final answer. Support and critic
roles are asked for a message of at most 180 words (`message_rule`).

Single calls do not use the library. Their prompt, one per domain, is in `mas/executor.py` (`prescreen_prompt`).

## Fields that no prompt contains

- `responsibility_zh` is a one-line summary of each role in Chinese. No code reads it.
- `decisions`, `tools_note` and a few format notes carry labels such as `N48` or `N55`. They name design rules,
  and `docs/design_notes.md` states each rule.
- `assembly.model`, `assembly.reasoning_effort` and `assembly.max_output_tokens` record the defaults at the time the
  library was written. The runs of the paper set the model, the effort level and the output caps per job set.
- In `family_A_generation.json`, `version` and `e3_note` describe how the file was derived from the first one.
