"""Run a job set on the vLLM pool (gpt-oss-20b) -- a separate entry point so the shared CLI is untouched.

  python -m mas.run_vllm dump-items --jobsets J1 J2 ... --out items.jsonl.gz   (question texts for a serving host)
  python -m mas.run_vllm run --jobset J [--endpoints-dir DIR] [--base-url http://node:port/v1 ...]
                             [--api-key-file FILE] [--items-cache items.jsonl.gz] [--concurrency 512]
                             [--per-server 256] [--limit N] [--only k=v ...] [--grade]
  python -m mas.run_vllm run --backend modal --jobset J --env-endpoints OSS_MODAL_URL:OSS_MODAL_KEY:H100
                             [--per-server 320] [--concurrency N]   (needs the spend guard running,
                             see mas/modal_oss/README.md)
  python -m mas.run_vllm probe [--endpoints-dir ..] [--effort low medium high] [--n 4]   (effort -> reasoning length)

`run` uses harness.Runner unchanged with the VLLMLLM client: same records, resume, single-process lock, and
meta.json exec settings (model must be gpt-oss-20b; effort and per-type caps from meta). Grading is off by default
(math is graded with Math-Verify by `mas grade`, code in the sandbox). Every record carries
model.model = gpt-oss-20b and each call's `key` = the alias of the vLLM server that answered. serving.json in the
job set directory logs the servers (job id, node, GPU) and the run windows for GPU-hour accounting.
"""
import argparse
import asyncio
import gzip
import json
import os
import socket
import sys
import time

from . import config as C


def dump_items(jobsets, out):
    from .tasks import load_item
    seen, rows = set(), []
    for js in jobsets:
        for line in (C.OUT / js / "jobs.jsonl").read_text().splitlines():
            j = json.loads(line)
            k = (j["benchmark"], j["item_id"])
            if k in seen:
                continue
            seen.add(k)
            rows.append(dict(key=list(k), item=load_item(*k)))
    with gzip.open(out, "wt") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    return len(rows)


def _patch_items(path):
    """Serve harness.Runner.item() from a dumped cache (the cluster has no raw datasets)."""
    from . import harness
    cache = {}
    with gzip.open(path, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            cache[tuple(r["key"])] = r["item"]

    def load_item_cached(b, iid):
        return cache[(b, iid)]

    harness.load_item = load_item_cached
    return len(cache)


def _serving_log(d, entry):
    p = d / "serving.json"
    log = json.loads(p.read_text()) if p.exists() else []
    log.append(entry)
    p.write_text(json.dumps(log, indent=1))


def stamp_backend(backend, hardware=None):
    """Every run record and call record written by this process carries `backend` (vllm | modal) and,
    when given, `hardware` (the GPU type that served the run)."""
    from . import harness as H
    orig = H.append_runs

    def append_runs(path, recs):
        for r in recs:
            r["backend"] = backend
            if hardware:
                r["hardware"] = hardware
            for c in r.get("calls") or []:
                c["backend"] = backend
                if hardware:
                    c["hardware"] = hardware
        return orig(path, recs)

    H.append_runs = append_runs


def cmd_run(a):
    from . import harness as H
    from .roles import load_library
    d = C.OUT / a.jobset
    meta = json.loads((d / "meta.json").read_text())
    model = (meta.get("exec") or {}).get("model") or C.MODEL
    if model != a.model:
        sys.exit(f"job set {a.jobset} is for model {model}; this runner serves {a.model}")
    if a.items_cache:
        print("items from cache:", _patch_items(a.items_cache), flush=True)
    hw = a.hardware or (f"{a.env_endpoints[0].split(':')[2]} (Modal)" if a.backend == "modal" and a.env_endpoints
                        and len(a.env_endpoints[0].split(":")) == 3 else None)
    if a.backend == "modal" and not hw:
        sys.exit("--backend modal needs --hardware or an --env-endpoints spec ending in :HARDWARE")
    stamp_backend(a.backend, hw)
    from .llm_local import VLLMLLM
    if a.backend == "modal" and (a.base_url or a.endpoints_dir):
        sys.exit("--backend modal uses --env-endpoints only (no other servers in the same pool)")
    llm = VLLMLLM(model=a.model, base_urls=a.base_url or (), endpoints_dir=a.endpoints_dir,
                  api_key_file=a.api_key_file, per_server=a.per_server, timeout=a.timeout,
                  **({"env_endpoints": a.env_endpoints} if a.env_endpoints else {}))
    servers = lambda: {s.alias: dict(s.info or {"url": s.url}, calls=s.calls, fails=s.fails, out_tok=s.out_tok)  # noqa: E731
                       for s in llm.servers.values()}
    only = dict(x.split("=", 1) for x in a.only) if a.only else None
    r = H.Runner(a.jobset, llm, load_library(), concurrency=a.concurrency, grade=a.grade, limit=a.limit, only=only,
                 grade_workers=2)
    t0 = time.time()
    entry = dict(start=time.strftime("%Y-%m-%d %H:%M:%S"), host=socket.gethostname(), model=a.model,
                 backend=a.backend, hardware=hw, concurrency=a.concurrency, limit=a.limit, only=only,
                 sampling=dict(temperature=llm.temperature, top_p=llm.top_p), servers=servers())
    try:
        summ = asyncio.run(r.run())
    finally:
        entry.update(end=time.strftime("%Y-%m-%d %H:%M:%S"), wall_s=round(time.time() - t0, 1), servers=servers(),
                     stop_reason=r.stop_reason, runs_done=r.c["runs"], calls=r.c["calls"], in_tok=r.c["in_tok"],
                     out_tok=r.c["out_tok"], trunc_calls=r.c["trunc"], infra_runs=r.c["infra"])
        _serving_log(d, entry)
    print(json.dumps(summ, indent=1))


async def _probe(a):
    """Same prompt at each effort: reasoning length must grow with effort."""
    from .llm_local import VLLMLLM
    llm = VLLMLLM(model=a.model, base_urls=a.base_url or (), endpoints_dir=a.endpoints_dir,
                  api_key_file=a.api_key_file)
    prompts = ["Find the number of ordered pairs of positive integers (a, b) with a + b = 1000 such that neither a "
               "nor b has a zero digit. End with: Final answer: \\boxed{<answer>}",
               "How many positive divisors does 2^4 * 3^3 * 5 have? End with: Final answer: \\boxed{<answer>}"]
    out = {}
    for eff in a.effort:
        rs = await asyncio.gather(*(llm.call(None, p, 30000, effort=eff) for p in prompts for _ in range(a.n)))
        toks = [r["usage"].get("output_tokens", 0) for r in rs if not r.get("infra")]
        rtok = [r["usage"]["output_tokens_details"]["reasoning_tokens"] for r in rs if not r.get("infra")]
        out[eff] = dict(n=len(toks), mean_out=sum(toks) / max(1, len(toks)), mean_reasoning=sum(rtok) / max(1, len(rtok)),
                        trunc=sum(r.get("truncated", False) for r in rs), latency=[r.get("latency_s") for r in rs][:4],
                        tails=[(r.get("output_text") or "")[-80:] for r in rs][:2])
        print(eff, json.dumps(out[eff]), flush=True)
    await llm.aclose()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mas.run_vllm")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def pool(p):
        p.add_argument("--model", default="gpt-oss-20b")
        p.add_argument("--base-url", nargs="*", default=None)
        p.add_argument("--endpoints-dir", default=os.environ.get("OSS_ENDPOINTS"))
        p.add_argument("--api-key-file", default=None)

    p = sub.add_parser("dump-items")
    p.add_argument("--jobsets", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("run"); pool(p)
    p.add_argument("--jobset", required=True)
    p.add_argument("--backend", default="vllm", choices=["vllm", "modal"],
                   help="modal: HTTPS endpoints from --env-endpoints")
    p.add_argument("--env-endpoints", nargs="*", default=None, help="URL_VAR:KEY_VAR[:HARDWARE] read from .env by name")
    p.add_argument("--hardware", default=None, help="stamped on every run/call record (the GPU type, e.g. 'A100-80G')")
    p.add_argument("--items-cache", default=None)
    p.add_argument("--concurrency", type=int, default=800)
    p.add_argument("--per-server", type=int, default=1024, help="upper bound; the server's max_num_seqs applies")
    p.add_argument("--timeout", type=float, default=28800.0, help="seconds; a call at a cap of 120k tokens takes up to three hours, "
                   "and a call that is given up is drawn again, which would favour short answers")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--grade", action="store_true", help="grade math in-process (needs math-verify)")
    p = sub.add_parser("probe"); pool(p)
    p.add_argument("--effort", nargs="+", default=["low", "medium", "high"])
    p.add_argument("--n", type=int, default=4)
    a = ap.parse_args(argv)
    if a.cmd == "dump-items":
        print("items:", dump_items(a.jobsets, a.out))
    elif a.cmd == "run":
        cmd_run(a)
    else:
        asyncio.run(_probe(a))


if __name__ == "__main__":
    main()
