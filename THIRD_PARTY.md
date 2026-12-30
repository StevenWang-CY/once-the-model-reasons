# Third-party material

The repository contains a few files from other projects. Each file keeps the notice of its source.

| Path | Source | Licence |
|---|---|---|
| `graders/vendor/hotpot/hotpot_evaluate_v1.py` | HotpotQA, official evaluation script | The file carries no licence header. The HotpotQA repository states Apache 2.0 (read on 22 December 2026) |
| `figures/fonts/LibertinusSerif-Regular.otf`, `LibertinusSerif-Italic.otf`, `LibertinusSerif-Bold.otf` | Libertinus fonts and their bundled TrueType conversions made with `figures/fonts/make_ttf.py` | SIL Open Font License 1.1, in `figures/fonts/OFL.txt`. Copyright 2012-2024 The Libertinus Project Authors |

## How the files are used

- `hotpot_evaluate_v1.py` is read by one test, which checks that `graders/qa_grader.py` returns the exact-match
  and F1 values of the official script. No run of the paper executes it.
- `figures/style.py` loads the fonts, and the figures are typeset in Libertinus Serif.

## AFlow

The two AFlow reports include workflows and prompts based on
[FoundationAgents/AFlow](https://github.com/FoundationAgents/AFlow/tree/3f457218fc716093fe53f6df8a5d5e6379d66346).
The upstream code and prompts retain the [MIT license](results/AFLOW_LICENSE).

## Benchmarks

The repository redistributes no benchmark text. `pools/manifests/` holds item identifiers and metadata of five
public datasets, and `pools/README.md` names the source of each: MATH (`EleutherAI/hendrycks_math`), Omni-MATH
(`KbsdJames/Omni-MATH`), Codeforces (`open-r1/codeforces`), HotpotQA (`hotpotqa/hotpot_qa`) and MuSiQue
(`dgslibisey/MuSiQue`). Each dataset is under the licence of its source (`docs/data.md`).
`analysis/cf_contest_dates.json` holds contest start dates from the public Codeforces API (`contest.list`).

## Python packages

The packages of `requirements.txt` are installed from PyPI. They are not part of the repository.
