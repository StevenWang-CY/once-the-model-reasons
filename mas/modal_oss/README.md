# gpt-oss-20b on Modal

`app.py` serves gpt-oss-20b with vLLM 0.31.0 on a Modal GPU. The serving settings are the same for every
gpt-oss-20b run of the paper: model `openai/gpt-oss-20b` at revision `6cee5e81ee83917806bbde320786a8fb61efebee`,
MXFP4 weights, a context of 131,072 tokens, and temperature 1.0 and top_p 1.0 sent with each request. The paper
used this deployment, on H100 GPUs, for the high-effort code runs of gpt-oss-20b. Its other gpt-oss-20b runs used
vLLM servers on A100-80G GPUs, which `mas/run_vllm.py` reaches through `--base-url` or `--endpoints-dir`. The
Modal app differs from those servers in two start-up options, which `app.py` documents: torch.compile is off, and
CUDA graphs are captured for decoding only.

| File | Purpose |
|---|---|
| `app.py` | the Modal app. `download` stores the weights in a Volume, and `serve` starts vLLM behind an API key |
| `guard.py` | spend guard on the client machine. It estimates spend from container uptime, blocks new requests at a soft limit and stops the app at a hard limit |

## Setup

    cd mas/modal_oss
    modal secret create gpt-oss-endpoint-key --from-dotenv <file with VLLM_API_KEY=...>
    modal run app.py::download
    modal deploy app.py

Write the URL that `modal deploy` prints to `.env` as `OSS_MODAL_URL` and the key as `OSS_MODAL_KEY`
(`.env.example`). The environment variables `OSS_MODAL_GPU`, `OSS_MODAL_MAX_CONTAINERS` and
`OSS_MODAL_MAX_NUM_SEQS` change the deployment when `modal deploy` runs.

## Running a job set

    python -m mas.modal_oss.guard --soft-usd 40 --hard-usd 45 &      # your own limits, in dollars
    python -m mas.run_vllm run --backend modal --jobset NAME --env-endpoints OSS_MODAL_URL:OSS_MODAL_KEY:H100
    modal app stop gpt-oss-20b-vllm

The client sends no request to Modal unless the guard is running. The guard writes its state to
`outputs/modal_oss/budget.json`. Every run record is stamped with the hardware, `H100 (Modal)` for the command
above, or with the value of `--hardware`.
