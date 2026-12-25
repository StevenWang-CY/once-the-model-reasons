"""Run a job set on an Azure OpenAI deployment -- a separate entry point, like mas.run_vllm.

  python -m mas.run_azure probe --model gpt-4.1-nano [--deployment NAME]      one short call per effort level
  python -m mas.run_azure run --jobset NAME --max-usd 5 [--deployment NAME] [--concurrency 64] [--timeout 360]
                              [--tpm N] [--rpm N] [--limit N] [--only k=v ...] [--no-grade]

For the two models of the paper that OpenAI has removed from its API and that Azure still hosts as the same
snapshots (docs/models.md). The question-answering runs of gpt-4.1-nano were made with it.

`run` uses harness.Runner and the client of mas/llm.py, so the request fields, the limiter, the retries, the records,
the resume and the spending cap are those of `python -m mas run`. Four things differ:

  * the SDK talks to <endpoint>/openai/v1/, and `model` in the request is the name of the deployment (default: the
    model id, so name the deployment like the model);
  * a prompt or an answer that Azure's content filter blocks is an infrastructure failure with the error kind
    `prompt_flagged`, never an answer of the model. A prompt that is refused under the usage policy is never sent
    again, and the client stops at the fifth (mas/llm.py);
  * every run record and call record carries backend = "azure-openai";
  * --timeout is the number of seconds after which a call without an answer is given up and sent again. A few calls
    in a thousand never get one. Keep it above the time that an answer at the output cap takes.

The variables AZURE_OPENAI_ENDPOINT (the URL of the resource, with or without /openai/v1) and AZURE_OPENAI_API_KEY are
read from .env by name. Their values go to the SDK only and are never logged or stored. serving.json in the job set
directory logs each session.
"""
import argparse
import asyncio
import json
import os
import sys
import time

from . import config as C
from .llm import FatalAPIError, OpenAILLM, limiter_for_model

BACKEND = "azure-openai"
ENDPOINT, KEY = "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY"
MODELS = ("gpt-5-nano-2025-08-07", "gpt-4.1-nano")          # models of the paper that Azure hosts
FILTER_MARKS = ("content_filter", "content management policy", "responsibleaipolicyviolation")


class AzureLLM(OpenAILLM):
    """mas.llm.OpenAILLM for one deployment: its name goes into the request, a filtered call is a failure."""

    def __init__(self, client, model=C.MODEL, deployment=None, **kw):
        super().__init__(model=model, client=client, keys=["az1"], **kw)
        self.deployment = deployment or model
        self.n_filtered = 0

    def payload(self, model, effort, system, user, max_output_tokens):
        if (model or self.model) != self.model:
            raise FatalAPIError(f"this client serves {self.model}; the job asks for {model}")
        return dict(super().payload(model, effort, system, user, max_output_tokens), model=self.deployment)

    async def call(self, system, user, max_output_tokens=C.MAX_OUTPUT_TOKENS, effort=None, model=None):
        rec = await super().call(system, user, max_output_tokens, effort=effort, model=model)
        blocked = False
        for e in rec.get("errors") or []:                                              # the prompt was blocked
            if str(e.get("kind", "")).startswith("http4") and any(m in str(e.get("msg", "")).lower() for m in FILTER_MARKS):
                e["kind"], blocked = "prompt_flagged", True
        if (rec.get("incomplete") or {}).get("reason") == "content_filter":            # the answer was blocked
            rec["errors"].append(dict(kind="prompt_flagged", msg="answer blocked by the content filter", t=rec.get("t_start")))
            rec.update(status="api_error", output_text=None, truncated=False, infra=True)          # usage and cost stay
            blocked = True
        self.n_filtered += blocked
        return rec


def make_client(timeout=900.0):
    import httpx
    from dotenv import load_dotenv
    from openai import AsyncOpenAI
    load_dotenv(C.ENV_FILE)
    url, key = (os.environ.get(ENDPOINT) or "").rstrip("/"), os.environ.get(KEY)
    if not url or not key:
        raise FatalAPIError(f"set {ENDPOINT} and {KEY} in .env")
    if not url.endswith("/openai/v1"):
        url += "/openai/v1"
    return AsyncOpenAI(base_url=url + "/", api_key=key, default_headers={"api-key": key}, max_retries=0,
                       timeout=httpx.Timeout(timeout, connect=min(timeout, 60.0)))


def make_llm(model, deployment=None, timeout=900.0, tpm=None, rpm=None):
    return AzureLLM(make_client(timeout), model=model, deployment=deployment, charge_mode="lean",
                    limiter=limiter_for_model(model, tpm=tpm, rpm=rpm))


def cmd_run(a):
    from . import harness as H
    from .roles import load_library
    from .run_vllm import _serving_log, stamp_backend
    d = C.OUT / a.jobset
    model = (json.loads((d / "meta.json").read_text()).get("exec") or {}).get("model") or C.MODEL
    llm = make_llm(model, a.deployment, a.timeout, a.tpm, a.rpm)
    writer = H.append_runs
    stamp_backend(BACKEND)
    only = dict(x.split("=", 1) for x in a.only) if a.only else None
    r = H.Runner(a.jobset, llm, load_library(), max_usd=a.max_usd, concurrency=a.concurrency, grade=not a.no_grade,
                 limit=a.limit, only=only)
    t0 = time.time()
    entry = dict(start=time.strftime("%Y-%m-%d %H:%M:%S"), model=model, backend=BACKEND, deployment=llm.deployment,
                 concurrency=a.concurrency, timeout_s=a.timeout, limit=a.limit, only=only, max_usd=a.max_usd)
    try:
        summ = asyncio.run(r.run())
    finally:
        H.append_runs = writer
        entry.update(end=time.strftime("%Y-%m-%d %H:%M:%S"), wall_s=round(time.time() - t0, 1), stop_reason=r.stop_reason,
                     runs_done=r.c["runs"], calls=r.c["calls"], in_tok=r.c["in_tok"], out_tok=r.c["out_tok"],
                     trunc_calls=r.c["trunc"], infra_runs=r.c["infra"], content_filtered=llm.n_filtered,
                     policy_refused=llm.n_refused, spent_usd_list_price=round(r.spend.session, 4))
        _serving_log(d, entry)
    print(json.dumps(summ, indent=1))
    return summ


async def _probe(a):
    llm = make_llm(a.model, a.deployment)
    for eff in C.MODEL_EFFORTS[a.model] or ("none",):
        r = await llm.call("You are a careful solver.", "How many positive divisors does 2^4 * 3^3 * 5 have? "
                           "End with: Final answer: \\boxed{<answer>}", 2000, effort=eff)
        u = r.get("usage") or {}
        print(json.dumps(dict(effort=eff, status=r["status"], output_tokens=u.get("output_tokens"),
                              answer=(r.get("output_text") or "")[-40:], errors=[e.get("kind") for e in r["errors"]])), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mas.run_azure")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--jobset", required=True)
    p.add_argument("--max-usd", type=float, required=True, help="the session stops at this cost, at list price")
    p.add_argument("--deployment", default=None, help="name of the deployment (default: the model id)")
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--timeout", type=float, default=900.0)
    p.add_argument("--tpm", type=int, default=None, help="tokens per minute of the deployment")
    p.add_argument("--rpm", type=int, default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--no-grade", action="store_true")
    p = sub.add_parser("probe")
    p.add_argument("--model", default="gpt-4.1-nano", choices=MODELS)
    p.add_argument("--deployment", default=None)
    a = ap.parse_args(argv)
    try:
        return cmd_run(a) if a.cmd == "run" else asyncio.run(_probe(a))
    except FatalAPIError as ex:
        sys.exit(str(ex))


if __name__ == "__main__":
    main()
