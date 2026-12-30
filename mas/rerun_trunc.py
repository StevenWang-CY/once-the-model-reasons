"""Re-run truncated runs of a gpt-oss-20b job set at a higher output cap: single-agent and MAS samples truncated
at the cap of their batch are re-run at a higher cap and replace the truncated sample.

  python -m mas.rerun_trunc --jobset J --sa-max-out 64000 [--caps '{"P":64000,...}'] [vLLM pool args as run_vllm]
                            [--items-cache F] [--concurrency 256] [--dry-run]
                            [--benchmarks math omni_math] [--runs-out F] [--backend vllm --hardware A100-80G]

Selects the job set's latest completed records with any truncated call, executes the same job again (same model,
effort, prompts; single-agent: max_out raised; MAS: every node cap raised to --caps) and appends the new record
under the SAME run_id to runs.jsonl.gz, so the latest record wins while the truncated original stays in the
append-only log. The new record carries rec["rerun"] = {reason, orig_max_out, orig_n_truncated, orig_finished}
and an ungraded grade (math: `mas grade`; code: cluster). Runs one pass; the job-set lock keeps a Runner out.
--benchmarks restricts the re-run to those benchmarks (the high-effort samples were split by benchmark over two GPU types);
--runs-out appends the new records to another file (merged into runs.jsonl.gz later, last record per run_id wins);
--backend/--hardware are stamped on every new record and its calls (rec["backend"], rec["hardware"]).
A record that is itself a re-run is never selected again (a re-run that still truncates is final).
If the client stops sending (FatalAPIError, e.g. the Modal spend guard), only the runs that needed a new call are
abandoned (they keep their original record); runs already in flight finish. Each invocation writes
rerun_manifest_<time>.json in the job set dir: selected / rerun (completed) / still_truncated / infra / not_rerun.
Admission gate (Modal spend limit; --admission-usd L): a run is started only if
  guard spend now + c * (own in-flight remaining + other job sets' unfinished re-runs + this run) + tail <= L,
own in-flight remaining = sum of max(E - output tokens of its finished calls, 0.2 E); other job sets (--admission-other
JOBSET:N:SINCE) count every unfinished re-run (N minus re-run records finished since SINCE) as a full E. A run that does
not fit waits (re-checked every 60 s); it is given up (not_rerun) only when nothing is in flight here or in the other job sets.
Calls inside an admitted run are never gated here.
--concurrency is the starting value of the runs in flight; <job set>/concurrency.target is re-read every 20 s, as in the
first pass. A lower target takes effect as runs end; no run in flight is stopped.
"""
import argparse
import asyncio
import fcntl
import json
import time

from . import config as C
from . import harness as H
from .executor import run_graph, run_single
from .llm import FatalAPIError
from .roles import load_library, sha


def truncated_runs(jobset, benchmarks=None):
    return [r for r in H.latest_runs(C.OUT / jobset / "runs.jsonl.gz").values()
            if r["status"] == "completed" and (r.get("n_truncated") or 0) > 0 and not r.get("rerun")
            and (not benchmarks or r["job"]["benchmark"] in benchmarks)]


class Admission:
    def __init__(self, usd_limit, tail_usd, run_tokens, usd_per_mtok, others=()):
        self.L, self.tail, self.E, self.c = usd_limit, tail_usd, run_tokens, usd_per_mtok / 1e6
        self.others = [(o.split(":")[0], int(o.split(":")[1]), o.split(":", 2)[2]) for o in others]
        self.done_tok = {}                          # admitted run_id -> output tokens of its finished calls
        self.log = []

    def other_remaining(self):
        n = 0
        for js, total, since in self.others:
            fin = {r["run_id"] for r in H.latest_runs(C.OUT / js / "runs.jsonl.gz").values()
                   if r.get("rerun") and r.get("finished", "") >= since}
            n += max(0, total - len(fin))
        return n

    def projected(self):
        from .modal_oss.guard import read_state
        spend = (read_state() or {}).get("usd_est", float("inf"))
        own = sum(max(self.E - t, 0.2 * self.E) for t in self.done_tok.values())
        oth = self.other_remaining() * self.E
        return spend, spend + self.c * (own + oth + self.E) + self.tail

    async def admit(self, run_id):
        while True:
            spend, proj = self.projected()
            if proj <= self.L:
                self.done_tok[run_id] = 0
                self.log.append(dict(t=time.strftime("%H:%M:%S"), run_id=run_id, admitted=True, spend=spend, projected=round(proj, 2)))
                return True
            if not self.done_tok and not self.other_remaining():   # nothing in flight anywhere: cannot improve
                self.log.append(dict(t=time.strftime("%H:%M:%S"), run_id=run_id, admitted=False, spend=spend, projected=round(proj, 2)))
                return False
            await asyncio.sleep(60)

    def wrap(self, llm, current):
        orig = llm.call

        async def call(*a, **kw):
            rec = await orig(*a, **kw)
            rid = current.get()
            if rid in self.done_tok:
                self.done_tok[rid] += (rec.get("usage") or {}).get("output_tokens", 0)
            return rec

        llm.call = call


class LiveLimit:
    """At most n runs in flight; n follows the file `path` (an int) if there is one."""

    def __init__(self, n, path, every=20):
        self.n, self.path, self.every, self.busy, self.cond = n, path, every, 0, asyncio.Condition()

    async def __aenter__(self):
        async with self.cond:
            await self.cond.wait_for(lambda: self.busy < self.n)
            self.busy += 1

    async def __aexit__(self, *exc):
        async with self.cond:
            self.busy -= 1
            self.cond.notify_all()

    async def follow(self):
        while True:
            try:
                want = int(self.path.read_text().strip())
            except (OSError, ValueError):
                want = 0
            if want > 0 and want != self.n:
                print(f"[{time.strftime('%H:%M:%S')}] concurrency {self.n} -> {want}", flush=True)
                async with self.cond:
                    self.n = want
                    self.cond.notify_all()
            await asyncio.sleep(self.every)


async def rerun(jobset, llm, sa_max_out, caps, concurrency=256, dry=False, benchmarks=None, runs_out=None,
                backend=None, hardware=None, admission=None):
    d = C.OUT / jobset
    meta = json.loads((d / "meta.json").read_text())
    ex = meta.get("exec") or {}
    if (ex.get("model") or C.MODEL) != llm.model:
        raise SystemExit(f"{jobset} is for {ex.get('model')}, client serves {llm.model}")
    if ex.get("effort"):
        llm.effort = ex["effort"]
    todo = truncated_runs(jobset, benchmarks)
    dest = runs_out or d / "runs.jsonl.gz"
    print(f"{jobset}: {len(todo)} truncated runs to re-run (SA cap -> {sa_max_out}, MAS caps -> {caps}; "
          f"benchmarks {benchmarks or 'all'}; -> {dest}; backend {backend} hardware {hardware})", flush=True)
    if dry or not todo:
        return dict(n=len(todo))
    lk = open(d / ".run.lock", "w")
    fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)          # refuses while a Runner holds the job set
    lib, reg, sem = load_library(), H.PromptRegistry(), LiveLimit(concurrency, d / "concurrency.target")
    out, stats = [], dict(n=len(todo), still_trunc=0, infra=0)
    man = dict(jobset=jobset, started=time.strftime("%Y-%m-%d %H:%M:%S"), dest=str(dest), backend=backend,
               hardware=hardware, sa_max_out=sa_max_out, caps=caps, benchmarks=benchmarks,
               selected=[r["run_id"] for r in todo], rerun=[], still_truncated=[], infra=[], not_rerun=[])

    import contextvars
    current = contextvars.ContextVar("rerun_run", default=None)
    if admission:
        admission.wrap(llm, current)

    async def one(r):
        job = dict(r["job"], run_id=r["run_id"])
        item = H.load_item(job["benchmark"], job["item_id"])
        async with sem:
            if admission and not await admission.admit(r["run_id"]):
                man["not_rerun"].append(r["run_id"])
                stats["not_admitted"] = stats.get("not_admitted", 0) + 1
                return
            current.set(r["run_id"])
            t0 = time.time()
            if job.get("single"):
                orig = job["max_out"]
                job["max_out"] = int(sa_max_out)
                res = await run_single(job, item, llm)
                mo = int(sa_max_out)
            else:
                orig = (r.get("model") or {}).get("max_output_tokens")
                try:
                    res = await run_graph(job, item, lib, llm, max_out=caps, registry=reg)
                except FatalAPIError as ex:           # client stopped sending: keep the original record
                    if admission:
                        admission.done_tok.pop(r["run_id"], None)
                    man["not_rerun"].append(r["run_id"])
                    stats["not_rerun"] = stats.get("not_rerun", 0) + 1
                    stats["stop_reason"] = str(ex)[:200]
                    return
                mo = caps
        rec = dict(run_id=r["run_id"], job={k: v for k, v in job.items() if k != "run_id"},
                   library=dict(version=lib.version, file_sha=lib.file_sha),
                   model=dict(r.get("model") or {}, model=llm.model, effort=llm.effort, max_output_tokens=mo),
                   task_sha=sha(item["task_text"]), t_start=round(t0, 3), finished=time.strftime("%Y-%m-%d %H:%M:%S"),
                   rerun=dict(reason="truncated at the batch cap", orig_max_out=orig,
                              orig_n_truncated=r.get("n_truncated"), orig_finished=r.get("finished")))
        rec.update(res)
        for x in [rec] + list(rec.get("calls") or []):
            if backend:
                x["backend"] = backend
            if hardware:
                x["hardware"] = hardware
        if res["status"] != "completed":
            rec["grade"] = dict(status="infra_failure", score=None)
            stats["infra"] += 1
            man["infra"].append(r["run_id"])
        else:
            rec["grade"] = dict(status="pending_code" if item["category"] == "code" else "pending", score=None)
            stats["still_trunc"] += bool(res.get("n_truncated"))
            man["rerun"].append(r["run_id"])
            if res.get("n_truncated"):
                man["still_truncated"].append(r["run_id"])
        if admission:
            admission.done_tok.pop(r["run_id"], None)
        out.append(rec)
        if len(out) >= 1:
            H.append_runs(dest, out[:])
            out.clear()

    follow = asyncio.create_task(sem.follow())
    try:
        await asyncio.gather(*(one(r) for r in todo))
    finally:
        follow.cancel()
        H.append_runs(dest, out)
        fcntl.flock(lk, fcntl.LOCK_UN)
        man.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), stats=stats,
                   admission=admission.log if admission else None)
        (d / f"rerun_manifest_{time.strftime('%m%d%H%M%S')}.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(stats), flush=True)
    return stats


def main(argv=None):
    from .llm_local import VLLMLLM
    from .run_vllm import _patch_items
    ap = argparse.ArgumentParser(prog="mas.rerun_trunc")
    ap.add_argument("--jobset", required=True)
    ap.add_argument("--sa-max-out", type=int, default=64000)
    ap.add_argument("--caps", default='{"P":64000,"A":64000,"F":64000,"S":40000,"C":40000}')
    ap.add_argument("--model", default="gpt-oss-20b")
    ap.add_argument("--base-url", nargs="*", default=None)
    ap.add_argument("--endpoints-dir", default=None)
    ap.add_argument("--api-key-file", default=None)
    ap.add_argument("--items-cache", default=None)
    ap.add_argument("--concurrency", type=int, default=256)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--benchmarks", nargs="*", default=None, help="only re-run these benchmarks (default all)")
    ap.add_argument("--runs-out", default=None, help="append new records here instead of the job set's runs.jsonl.gz")
    ap.add_argument("--backend", default=None, help="stamped on each new record, e.g. vllm or modal")
    ap.add_argument("--hardware", default=None, help="stamped on each new record, e.g. A100-80G or H100")
    ap.add_argument("--admission-usd", type=float, default=None, help="admission gate limit (projected spend)")
    ap.add_argument("--admission-tail-usd", type=float, default=3.0)
    ap.add_argument("--admission-run-tokens", type=int, default=220000)
    ap.add_argument("--admission-usd-per-mtok", type=float, default=0.80)
    ap.add_argument("--admission-other", nargs="*", default=(), help="JOBSET:N_RERUNS:SINCE ('2026-10-08 18:12')")
    ap.add_argument("--clamp-context", action="store_true",
                    help="clamp a cap that exceeds max-model-len minus the prompt (vLLM's 400) instead of failing the call")
    ap.add_argument("--env-endpoints", nargs="*", default=None,
                    help="HTTPS endpoints from .env variable names (URL_VAR:KEY_VAR), see mas/modal_oss/README.md")
    a = ap.parse_args(argv)
    if a.items_cache:
        _patch_items(a.items_cache)
    if a.dry_run:
        print(len(truncated_runs(a.jobset, a.benchmarks)), "truncated runs")
        return
    llm = VLLMLLM(model=a.model, base_urls=a.base_url or (), endpoints_dir=a.endpoints_dir, api_key_file=a.api_key_file,
                  per_server=1024, clamp_context=a.clamp_context,
                  **({"env_endpoints": a.env_endpoints} if a.env_endpoints else {}))
    asyncio.run(rerun(a.jobset, llm, a.sa_max_out, {k: int(v) for k, v in json.loads(a.caps).items()}, a.concurrency,
                      benchmarks=a.benchmarks, runs_out=a.runs_out, backend=a.backend, hardware=a.hardware,
                      admission=Admission(a.admission_usd, a.admission_tail_usd, a.admission_run_tokens,
                                          a.admission_usd_per_mtok, a.admission_other) if a.admission_usd else None))


if __name__ == "__main__":
    main()
