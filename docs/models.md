# Models

## What ran

| Model | Identifier in the runs | Effort levels | Served by |
|---|---|---|---|
| gpt-5-nano | `gpt-5-nano-2025-08-07` | minimal, low, medium, high | OpenAI API, Responses API, standard tier |
| gpt-oss-20b | `gpt-oss-20b` | low, medium, high | vLLM 0.31.0 with the MXFP4 weights, on A100 GPUs |
| gpt-6-luna | `gpt-6-luna` | none (reasoning off), low | OpenAI API |
| gpt-4.1-nano | `gpt-4.1-nano` | none; the model does not reason | OpenAI API for mathematics and code; an Azure OpenAI deployment of the snapshot 2025-04-14 for question answering |

For the [AFlow comparison](../tables/tab_aflow.md), gpt-6.3-astra (2026-12-11) at high effort designed the
workflows and gpt-5-nano at medium effort executed them. Both ran on Azure OpenAI.

Every call is a separate request. The requests to the OpenAI API and to Azure set `store=False` and no sampling temperature.
gpt-oss-20b is sampled at temperature 1.0 and top-p 1.0.

Costs in the records and in the paper use the list prices at the time of the runs, in dollars per million
tokens (`mas/config.py`).

| Model | Input | Cached input | Output |
|---|---:|---:|---:|
| gpt-5-nano | 0.05 | 0.005 | 0.40 |
| gpt-6-luna | 0.10 | 0.01 | 0.50 |
| gpt-4.1-nano | 0.10 | 0.025 | 0.40 |

## Output caps

A call that reaches its cap is cut off and graded as it is.

| Effort level | Answering roles | Support and critic roles | Single calls |
|---|---:|---:|---:|
| minimal, low | 6k | 4k | 16k |
| medium | 32k | 20k | 32k |
| high | 96k (64k on question answering) | 48k (32k) | 96k (64k) |

gpt-oss-20b uses 32k and 20k at low and medium effort and 64k and 32k at high effort. On mathematics and code, its
runs with a truncated call are run once more at higher caps (`mas/rerun_trunc.py`): 64k tokens at medium effort and
up to 120k at high effort, and 32k and 64k for support and critic roles. The new run counts, and a call that is cut
off again stays as it is. At low effort no call is cut off.

## Availability

Read from the providers' pages on 22 December 2026.

| Model | State |
|---|---|
| gpt-5-nano, snapshot 2025-08-07 | removed from the OpenAI API on 11 December 2026. Azure OpenAI lists the same snapshot until 9 February 2027 |
| gpt-4.1-nano | shut down on the OpenAI API on 23 October 2026. Azure OpenAI lists the snapshot 2025-04-14 as deprecated, with retirement on 14 April 2027 |
| gpt-6-luna | on the OpenAI API under one name, without a dated snapshot |
| gpt-oss-20b | open weights |

A result of the paper that involves a retired model can be checked from the run records
([records.md](records.md)) and cannot be run again on the service that produced it.

## Running a model

```bash
cp .env.example .env                                          # then add the key
python -m mas run --jobset NAME --max-usd 5 --charge-mode lean          # OpenAI API
python -m mas.run_azure run --jobset NAME --max-usd 5 --timeout 360                                    # Azure OpenAI
python -m mas.run_vllm run --jobset NAME --endpoints-dir DIR --api-key-file FILE --hardware A100-80G   # vLLM
```

`--max-usd` stops a session at a spending cap. The limiter in `mas/llm.py` keeps the request and token rates
under the limits of the account. `mas/modal_oss/` deploys the vLLM server on Modal.
