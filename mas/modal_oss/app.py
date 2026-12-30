"""gpt-oss-20b on Modal: vLLM 0.31.0, MXFP4 (native), with the serving settings of the A100 servers.

Same settings: model openai/gpt-oss-20b @ snapshot 6cee5e81ee83917806bbde320786a8fb61efebee, --served-model-name
gpt-oss-20b, --max-model-len 131072, --gpu-memory-utilization 0.92, --max-num-seqs 80 (the 80 GB setting),
--enable-prefix-caching, generation config from the model (auto), VLLM_USE_FLASHINFER_SAMPLER=0. Sampling
(temperature 1.0 / top_p 1.0) and reasoning_effort are sent per request by mas.llm_local, as for the A100 servers.
Differs only in start-up: torch.compile off and FULL_DECODE_ONLY CUDA graphs up to max_num_seqs (fast cold start;
kernels and numerics of the MXFP4 MoE path are unchanged).

Cost controls: max_containers (default 4), scaledown_window 150 s, no min_containers /
keep-warm, weights cached in a Volume (filled once by the CPU-only `download` function), vLLM compile cache in a
Volume. The spend guard is mas/modal_oss/guard.py, run on the client machine.

Auth: vLLM's own --api-key check (VLLM_API_KEY from the Modal Secret `gpt-oss-endpoint-key`); the key is never in
code. Deploy-time parameters (environment variables read when `modal deploy` runs):
  OSS_MODAL_GPU             H100 (default) | H200 | ...
  OSS_MODAL_MAX_CONTAINERS  4
  OSS_MODAL_MAX_NUM_SEQS    80
  OSS_MODAL_TARGET_INPUTS   (unset = max_num_seqs) autoscaler target per container; lower spreads long-sequence
                            work over more containers (the truncation re-runs used 20). Speed only, outputs unchanged.
See mas/modal_oss/README.md for the commands.
"""
import json
import os
import subprocess

import modal

APP_NAME = "gpt-oss-20b-vllm"
MODEL = "openai/gpt-oss-20b"
REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"      # same snapshot as the A100 servers
VLLM_VERSION = "0.31.0"
GPU = os.environ.get("OSS_MODAL_GPU", "H100")
MAX_CONTAINERS = int(os.environ.get("OSS_MODAL_MAX_CONTAINERS", "4"))
MAX_NUM_SEQS = int(os.environ.get("OSS_MODAL_MAX_NUM_SEQS", "80"))
TARGET_INPUTS = int(os.environ.get("OSS_MODAL_TARGET_INPUTS") or MAX_NUM_SEQS)
MAX_MODEL_LEN = 131072
SCALEDOWN_S = 150
CPU, MEMORY_MIB = 4.0, 32768                                 # billed on top of the GPU; guard.py prices them in
COMPILATION = {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY", "max_cudagraph_capture_size": MAX_NUM_SEQS}
PORT = 8000
SECRET = "gpt-oss-endpoint-key"                              # holds VLLM_API_KEY

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(f"vllm=={VLLM_VERSION}", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "VLLM_USE_FLASHINFER_SAMPLER": "0",
          "HF_HOME": "/cache/hf", "VLLM_CACHE_ROOT": "/cache/vllm"})
)
hf_cache = modal.Volume.from_name("gpt-oss-hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("gpt-oss-vllm-cache", create_if_missing=True)
app = modal.App(APP_NAME)


@app.function(image=image, volumes={"/cache/hf": hf_cache}, cpu=2.0, memory=4096, timeout=3600)
def download():
    """CPU-only: put the pinned snapshot in the Volume so no GPU container ever downloads weights."""
    from huggingface_hub import snapshot_download
    p = snapshot_download(MODEL, revision=REVISION)
    hf_cache.commit()
    return p


@app.function(image=image, gpu=GPU, cpu=CPU, memory=MEMORY_MIB, volumes={"/cache/hf": hf_cache, "/cache/vllm": vllm_cache},
              secrets=[modal.Secret.from_name(SECRET)], max_containers=MAX_CONTAINERS, min_containers=0,
              scaledown_window=SCALEDOWN_S, timeout=24 * 3600)
@modal.concurrent(max_inputs=MAX_NUM_SEQS, target_inputs=TARGET_INPUTS)
@modal.web_server(port=PORT, startup_timeout=20 * 60)
def serve():
    assert os.environ.get("VLLM_API_KEY"), f"Modal Secret {SECRET} must define VLLM_API_KEY"
    cmd = ["vllm", "serve", MODEL, "--revision", REVISION, "--served-model-name", "gpt-oss-20b",
           "--host", "0.0.0.0", "--port", str(PORT), "--max-model-len", str(MAX_MODEL_LEN),
           "--gpu-memory-utilization", "0.92", "--max-num-seqs", str(MAX_NUM_SEQS), "--enable-prefix-caching",
           "--compilation-config", json.dumps(COMPILATION)]
    env = dict(os.environ, HF_HUB_OFFLINE="1")               # weights come from the Volume only
    subprocess.Popen(cmd, env=env)


@app.local_entrypoint()
def info():
    print(json.dumps(dict(app=APP_NAME, gpu=GPU, max_containers=MAX_CONTAINERS, max_num_seqs=MAX_NUM_SEQS,
                          target_inputs=TARGET_INPUTS, max_model_len=MAX_MODEL_LEN, scaledown_s=SCALEDOWN_S, cpu=CPU, memory_mib=MEMORY_MIB,
                          compilation=COMPILATION, vllm=VLLM_VERSION, revision=REVISION)))
