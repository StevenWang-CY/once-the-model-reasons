"""Collection harness: concurrent, rate-limited, resumable execution of a job set.

    runs.jsonl.gz       one record per finished MAS run (gzip members appended; last record per run_id wins)
    progress.log        periodic throughput lines
Global (all job sets):
    outputs/mas_runs/spend_state.json    cumulative spend (file-locked; shared by concurrent processes)
    outputs/mas_runs/spend_reports.md    a summary every 50 dollars of cumulative cost (never pauses calls)
    outputs/mas_runs/prompt_registry.jsonl   system prompt texts by sha (calls log only the sha)

Resume: a run is done when its last record has status 'completed'; 'infra_failure' runs are retried, except those whose
prompt the provider refused under its usage policy: such a prompt is never sent again.
Cost guard: --max-usd stops scheduling new runs once (spent + in-flight estimate) reaches the cap.
"""
import asyncio
import fcntl
import gzip
import json
import os
import time
import zlib
from collections import Counter, deque
from pathlib import Path

from . import config as C
from .executor import run_graph, run_single
from .grading import grade_record_payload, make_pool, qa_metric_for
from .llm import policy_refusal
from .roles import load_library, sha
from .tasks import load_item


# ---------------------------------------------------------------------- io helpers
BAD_LINES = {}


def read_runs(path):
    """Yield records from an appended-gzip-members file, tolerating a torn final member."""
    if not Path(path).exists():
        return
    data = Path(path).read_bytes()
    pos = 0
    while pos < len(data):
        d = zlib.decompressobj(16 + zlib.MAX_WBITS)
        try:
            chunk = d.decompress(data[pos:])
        except zlib.error:
            break
        if not d.eof:
            break
        for line in chunk.decode().split("\n"):   # not splitlines(): model text may contain U+2028/U+0085 etc.
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:      # a torn / interleaved line (never a whole run): skip, re-run on resume
                    BAD_LINES[str(path)] = BAD_LINES.get(str(path), 0) + 1
        used = len(data) - pos - len(d.unused_data)
        pos += used


def append_runs(path, recs):
    if not recs:
        return
    blob = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs).encode()
    with open(path, "ab") as f:
        f.write(gzip.compress(blob, 6))
        f.flush()
        os.fsync(f.fileno())


def latest_runs(path):
    last = {}
    for r in read_runs(path):
        last[r["run_id"]] = r
    return last


class PromptRegistry:
    def __init__(self, path=C.OUT / "prompt_registry.jsonl"):
        self.path = path
        self.seen = set()
        if path.exists():
            for line in path.read_text().splitlines():
                try:
                    self.seen.add(json.loads(line)["sha"])
                except Exception:  # noqa: BLE001
                    pass

    def add(self, text):
        h = sha(text)
        if h in self.seen:
            return h
        self.seen.add(h)
        with open(self.path, "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.write(json.dumps(dict(sha=h, text=text), ensure_ascii=False) + "\n")
            fcntl.flock(f, fcntl.LOCK_UN)
        return h


# ---------------------------------------------------------------------- spend tracking
class SpendTracker:
    def __init__(self, jobset, every=C.SPEND_REPORT_EVERY_USD):
        self.state_path = C.OUT / "spend_state.json"
        self.report_path = C.OUT / "spend_reports.md"
        self.jobset = jobset
        self.every = every
        self.pending = 0.0
        self.pending_by_key = Counter()
        self.session = 0.0
        self.session_by_key = Counter()
        self.last_flush = 0.0

    def add(self, usd, by_key=None):
        """usd = cost of one run (all keys); by_key = {alias: usd} (both keys count toward one ledger)."""
        self.pending += usd
        self.session += usd
        for k, v in (by_key or {}).items():
            self.pending_by_key[k] += v
            self.session_by_key[k] += v

    def flush(self, stats_fn, force=False):
        now = time.time()
        if not force and now - self.last_flush < 5 and self.pending < 1.0:
            return None
        self.last_flush = now
        C.OUT.mkdir(parents=True, exist_ok=True)
        with open(str(self.state_path) + ".lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            st = json.loads(self.state_path.read_text()) if self.state_path.exists() else dict(total_usd=0.0, next_report_usd=self.every, n_reports=0)
            st["total_usd"] = round(st["total_usd"] + self.pending, 6)
            bk = st.setdefault("by_key", {"k1": round(st["total_usd"] - self.pending, 6)})   # pre-pool spend = k1
            for k, v in self.pending_by_key.items():
                bk[k] = round(bk.get(k, 0.0) + v, 6)
            sent, sent_bk = self.pending, Counter(self.pending_by_key)
            st["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
            msgs = []
            while st["total_usd"] >= st["next_report_usd"]:
                st["n_reports"] += 1
                msgs.append(self._report(st, stats_fn()))
                st["next_report_usd"] += self.every
            tmp = str(self.state_path) + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(st, fh, indent=1)
            os.replace(tmp, self.state_path)
            self.pending -= sent                      # only after the ledger write succeeded (ENOSPC-safe)
            self.pending_by_key.subtract(sent_bk)
            fcntl.flock(lk, fcntl.LOCK_UN)
        for m in msgs:
            with open(self.report_path, "a") as f:
                f.write(m + "\n")
            print(m, flush=True)
        return st

    def _report(self, st, s):
        return (f"## Spend report #{st['n_reports']}, {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
                f"- cumulative spend (all MAS job sets): **${st['total_usd']:.2f}** (threshold ${st['next_report_usd']:.0f})\n"
                f"- current job set `{self.jobset}`: ${self.session:.2f} this session; {s['runs_done']} runs done this "
                f"session / {s['remaining']} remaining; {s['calls']} calls\n"
                f"- tokens this session: in {s['in_tok']:,}, out {s['out_tok']:,}; truncated calls {s['trunc_rate']:.1%}; "
                f"infra-failed runs {s['infra_runs']}; 429s {s['n429']}, 5xx/timeouts {s['n5xx']}\n"
                f"- throughput: {s['runs_per_min']:.1f} runs/min, actual {s['actual_tpm']:,} TPM (charged {s['charged_tpm']:,}, cap {s['cap_tpm']:,}); "
                f"ETA {s['eta_min']:.0f} min\n"
                f"- by API key (alias): cumulative {st.get('by_key')}; this session "
                f"{ {k: round(v, 2) for k, v in self.session_by_key.items()} }\n")


# ---------------------------------------------------------------------- runner
class Runner:
    def __init__(self, jobset, llm, lib=None, max_usd=None, concurrency=64, max_out=None,
                 log_full=False, grade=True, grade_workers=3, limit=None, only=None, allow_library_mismatch=False,
                 grading_mode=C.GRADING_MODE):
        self.dir = C.OUT / jobset
        self.jobset = jobset
        self.llm = llm
        self.lib = lib or load_library()
        self.max_usd = max_usd
        self.concurrency = concurrency
        self.max_out = max_out                     # None -> per-role-type caps (C.MAX_OUT_BY_TYPE)
        self.allow_library_mismatch = allow_library_mismatch
        self.grading_mode = grading_mode
        self.log_full = log_full
        self.grade = grade
        self.grade_workers = grade_workers
        self.limit = limit
        self.only = only
        self.runs_path = self.dir / "runs.jsonl.gz"
        self.spend = SpendTracker(jobset)
        if type(llm).__name__ == "MockLLM":            # mock spend never enters the real ledger / reports
            self.spend.state_path = self.dir / "spend_state.mock.json"
            self.spend.report_path = self.dir / "spend_reports.mock.md"
        self.registry = PromptRegistry()
        self.items = {}
        self.c = Counter()
        self.recent = deque()
        self.t0 = time.time()
        self.inflight = 0
        self.mean_cost = None
        self.stop_reason = None
        self.remaining = 0

    def load_jobs(self):
        jobs = [json.loads(line) for line in (self.dir / "jobs.jsonl").read_text().splitlines()]
        last = {}
        for r in read_runs(self.runs_path):            # keep only run_id -> status (memory-light resume scan)
            refused = r["status"] != "completed" and any(policy_refusal(c.get("errors")) for c in r.get("calls") or [])
            last[r["run_id"]] = "refused" if refused else r["status"]
        done = {rid for rid, st in last.items() if st == "completed"}
        todo = [j for j in jobs if last.get(j["run_id"]) not in ("completed", "refused")]
        # a trimmed job set lists the runs it no longer schedules in meta.json["trim"]["exclude_run_ids"]
        trim = (json.loads((self.dir / "meta.json").read_text()).get("trim") or {}) if (self.dir / "meta.json").exists() else {}
        if trim.get("exclude_run_ids"):
            ex = set(trim["exclude_run_ids"])
            todo = [j for j in todo if j["run_id"] not in ex]
        if self.only:
            todo = [j for j in todo if all(str(j.get(k)) == v for k, v in self.only.items())]
        if self.limit:
            todo = todo[: self.limit]
        return jobs, done, todo

    def item(self, b, iid):
        k = (b, iid)
        if k not in self.items:
            self.items[k] = load_item(b, iid)
        return self.items[k]

    def stats(self):
        el = max(1e-9, time.time() - self.t0)
        now = time.time()
        while self.recent and now - self.recent[0] > 300:
            self.recent.popleft()
        rpm = len(self.recent) / min(5.0, max(el / 60, 1e-9))
        ls = self.llm.pool_stats()[1] if hasattr(self.llm, "pool_stats") else self.llm.limiter.stats()
        return dict(runs_done=self.c["runs"], remaining=self.remaining - self.c["runs"], calls=self.c["calls"],
                    in_tok=self.c["in_tok"], out_tok=self.c["out_tok"],
                    trunc_rate=self.c["trunc"] / max(1, self.c["calls"]), infra_runs=self.c["infra"],
                    n429=self.llm.n_429, n5xx=self.llm.n_5xx, runs_per_min=rpm,
                    eta_min=(self.remaining - self.c["runs"]) / max(rpm, 1e-9), spent=self.spend.session, **ls)

    async def _one(self, job, pool, out_q):
        b = job["benchmark"]
        item = self.item(b, job["item_id"])
        t0 = time.time()
        if job.get("single"):
            res = await run_single(job, item, self.llm, self.log_full)
        else:
            res = await run_graph(job, item, self.lib, self.llm, self.max_out, self.registry, self.log_full)
        rec = dict(run_id=job["run_id"], job={k: v for k, v in job.items() if k != "run_id"},
                   library=dict(version=self.lib.version, file_sha=self.lib.file_sha),
                   model=dict(model=job.get("model") or self.llm.model, effort=getattr(self, "effort", C.REASONING_EFFORT),
                             max_output_tokens=self.max_out or dict(C.MAX_OUT_BY_TYPE),
                              service_tier=C.SERVICE_TIER, store=False),
                   task_sha=sha(item["task_text"]), t_start=round(t0, 3), finished=time.strftime("%Y-%m-%d %H:%M:%S"))
        rec.update(res)
        # ---- grading
        if res["status"] != "completed":
            rec["grade"] = dict(status="infra_failure", score=None)
        elif item["category"] == "code":
            rec["grade"] = dict(status="pending_code", score=None)
        elif self.grade:
            fin = res["final"]
            payload = dict(bench=b, grader_item=item["grader_item"], final_text=fin.get("text"),
                           truncated=bool(fin.get("truncated")), qa_titles=item.get("qa_titles"),
                           mode=self.grading_mode, qa_metric=qa_metric_for(job))
            try:
                rec["grade"] = await asyncio.get_running_loop().run_in_executor(pool, grade_record_payload, payload)
            except Exception as ex:  # noqa: BLE001 - grader crash = infra (re-grade later), run itself is kept
                rec["grade"] = dict(status="grader_error", score=None, error=repr(ex)[:300])
        else:
            rec["grade"] = dict(status="pending", score=None)
        await out_q.put(rec)

    async def _writer(self, out_q):
        buf, last = [], time.time()
        while True:
            try:
                rec = await asyncio.wait_for(out_q.get(), timeout=1.0)
            except asyncio.TimeoutError:
                rec = None
            if rec is not None:
                if rec == "STOP":
                    for _ in range(20):
                        try:
                            append_runs(self.runs_path, buf)
                            return
                        except OSError as ex:
                            print(f"final write failed ({ex!r}); retrying", flush=True)
                            await asyncio.sleep(15)
                    return
                buf.append(rec)
                self.c["runs"] += 1
                self.c["calls"] += rec["n_calls"]
                self.c["in_tok"] += rec["in_tok"]
                self.c["out_tok"] += rec["out_tok"]
                self.c["trunc"] += rec["n_truncated"]
                self.c["infra"] += rec["status"] != "completed"
                self.recent.append(time.time())
                self.spend.add(rec["cost_usd"], rec.get("cost_by_key"))
                m = rec["cost_usd"]
                self.mean_cost = m if self.mean_cost is None else 0.98 * self.mean_cost + 0.02 * m
            if len(buf) >= 50 or (buf and time.time() - last > 5):
                try:                                  # ENOSPC etc.: keep the buffer, retry later; never kill the writer
                    append_runs(self.runs_path, buf)
                    buf, last = [], time.time()
                except OSError as ex:
                    print(f"[{time.strftime('%H:%M:%S')}] WRITE FAILED ({ex!r}); {len(buf)} records kept, retrying",
                          flush=True)
                    last = time.time() + 25
                    continue
                try:
                    self.spend.flush(self.stats)
                except OSError as ex:
                    print(f"[{time.strftime('%H:%M:%S')}] spend ledger flush failed ({ex!r}); pending kept", flush=True)

    async def _progress(self):
        while True:
            await asyncio.sleep(30)
            s = self.stats()
            line = (f"[{time.strftime('%H:%M:%S')}] {self.jobset}: runs {s['runs_done']}/{self.remaining} "
                    f"calls {s['calls']} ${s['spent']:.3f} | {s['runs_per_min']:.1f} runs/min | TPM actual "
                    f"{s['actual_tpm']:,} charged {s['charged_tpm']:,} cap {s['cap_tpm']:,} | trunc {s['trunc_rate']:.1%} "
                    f"| infra {s['infra_runs']} | 429 {s['n429']} | inflight {self.inflight} "
                    f"| server remaining tok {self.llm.headers.get('x-ratelimit-remaining-tokens')}/"
                    f"{self.llm.headers.get('x-ratelimit-limit-tokens')} req {self.llm.headers.get('x-ratelimit-remaining-requests')}")
            if hasattr(self.llm, "pool_stats") and len(getattr(self.llm, "keys", [])) > 1:
                per, _ = self.llm.pool_stats()
                line += " || " + " ; ".join(
                    f"{k}: TPM {v['actual_tpm']:,}/{v['cap_tpm']:,} rpm {v['rpm']} 429 {v['n429']} pen {v['penalty']} "
                    f"srv {v['srv_tok']}/{v['srv_lim']} org {v['org']}" for k, v in per.items())
            print(line, flush=True)
            try:
                with open(self.dir / "progress.log", "a") as f:
                    f.write(line + "\n")
            except OSError:                       # e.g. ENOSPC: progress lines are optional, keep the task alive
                pass

    def check_library(self):
        """the library is frozen; refuse to run when the job set was built with a different file."""
        meta = json.loads((self.dir / "meta.json").read_text())
        rec = (meta.get("library") or {}).get("file_sha")
        msgs = []
        if rec != self.lib.file_sha:
            msgs.append(f"job set built with library sha {rec}, loaded library has {self.lib.file_sha}")
        if self.lib.kind == "final" and self.lib.file_sha != C.FROZEN_LIBRARY_SHA:
            msgs.append(f"loaded library sha {self.lib.file_sha} != frozen A-v2.3 sha {C.FROZEN_LIBRARY_SHA}")
        if msgs and not self.allow_library_mismatch:
            raise SystemExit("REFUSING TO RUN: " + "; ".join(msgs))
        for m in msgs:
            print("WARNING:", m, flush=True)

    def apply_exec_settings(self):
        """Job-set level execution settings from meta.json['exec'] (effort, model and output caps)."""
        meta = json.loads((self.dir / "meta.json").read_text())
        ex = meta.get("exec") or {}
        want = ex.get("model") or C.MODEL
        if want != self.llm.model:
            raise SystemExit(f"REFUSING TO RUN: job set {self.jobset} was built for model {want}, client is "
                             f"{self.llm.model} (pass --model {want})")
        C.check_effort(want, ex.get("effort"))
        if ex.get("effort") and hasattr(self.llm, "effort"):
            self.llm.effort = ex["effort"]
        if ex.get("max_out_by_type") and not self.max_out:
            self.max_out = {k: int(v) for k, v in ex["max_out_by_type"].items()}
        self.effort = getattr(self.llm, "effort", C.REASONING_EFFORT)

    def _acquire_lock(self):
        """One runner per job set: a second process would execute the same pending jobs (duplicate runs)."""
        self._lock_f = open(self.dir / ".run.lock", "w")
        try:
            fcntl.flock(self._lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"REFUSING TO RUN: another process is already running job set {self.jobset}")
        self._lock_f.write(str(os.getpid()))
        self._lock_f.flush()

    def _release_lock(self):
        f = getattr(self, "_lock_f", None)
        if f:
            fcntl.flock(f, fcntl.LOCK_UN)
            f.close()
            self._lock_f = None

    async def run(self):
        self.check_library()
        self.apply_exec_settings()
        self._acquire_lock()
        jobs, done, todo = self.load_jobs()
        self.remaining = len(todo)
        print(f"{self.jobset}: {len(jobs)} jobs, {len(done)} done, {len(todo)} to run; model {self.llm.model}; "
              f"library {self.lib.version} "
              f"({self.lib.kind}, sha {self.lib.file_sha}); effort {self.effort}; max_out {self.max_out or C.MAX_OUT_BY_TYPE}; grading "
              f"{self.grading_mode}; cap ${self.max_usd}", flush=True)
        if not todo:
            self._release_lock()
            return self.summary()
        q = asyncio.Queue()
        for j in todo:
            q.put_nowait(j)
        out_q = asyncio.Queue()
        pool = make_pool(self.grade_workers) if self.grade else None
        writer = asyncio.create_task(self._writer(out_q))
        prog = asyncio.create_task(self._progress())

        self.n_workers = 0

        async def worker():
            self.n_workers += 1
            try:
                await _work()
            finally:
                self.n_workers -= 1

        async def _work():
            while True:
                if self.n_workers > self.concurrency:      # target lowered via concurrency.target: retire
                    return
                try:
                    job = q.get_nowait()
                except asyncio.QueueEmpty:
                    return
                if self.max_usd is not None:
                    est = (self.mean_cost or 0.003) * (self.inflight + 1)
                    if self.spend.session + est >= self.max_usd:
                        self.stop_reason = f"cost guard: ${self.spend.session:.4f} spent + ${est:.4f} in flight >= ${self.max_usd}"
                        return
                self.inflight += 1
                try:
                    await self._one(job, pool, out_q)
                except Exception as ex:  # noqa: BLE001 - keep the harness alive; the run is retried on resume
                    if type(ex).__name__ == "FatalAPIError":
                        self.stop_reason = str(ex)
                        raise
                    print(f"run error {job['run_id']}: {ex!r}", flush=True)
                    self.c["errors"] += 1
                finally:
                    self.inflight -= 1

        tasks = [asyncio.create_task(worker()) for _ in range(self.concurrency)]

        async def supervisor():
            """Live concurrency control: <jobset>/concurrency.target (an int) is re-read every 20 s; more workers
            are started when it rises, workers retire after their current run when it falls. No restart needed."""
            f = self.dir / "concurrency.target"
            ft = self.dir / "tpm.target"          # per-key TPM cap (int), applied to every key's limiter, no ramp
            while True:
                await asyncio.sleep(20)
                try:
                    tpm = int(ft.read_text().strip())
                    for lim in getattr(self.llm, "limiters", {}).values():
                        if abs(lim.tpm_full - tpm * lim.safety) > 1:
                            lim.tpm_full = tpm * lim.safety
                            lim.ramp_start = tpm * lim.safety
                            print(f"[{time.strftime('%H:%M:%S')}] per-key TPM cap -> {tpm:,}", flush=True)
                except (OSError, ValueError):
                    pass
                try:
                    want = int(f.read_text().strip())
                except (OSError, ValueError):
                    continue
                if want != self.concurrency and want > 0:
                    print(f"[{time.strftime('%H:%M:%S')}] concurrency {self.concurrency} -> {want}", flush=True)
                    self.concurrency = want
                    if not self.stop_reason and not q.empty():
                        for _ in range(max(0, want - self.n_workers)):
                            tasks.append(asyncio.create_task(worker()))

        sup = asyncio.create_task(supervisor())
        loop = asyncio.get_running_loop()

        def _stop(signame):
            self.stop_reason = f"signal {signame}: stopped scheduling; in-flight runs cancelled (re-run on resume)"
            for t in tasks:
                t.cancel()

        import signal
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, _stop, sig.name)
            except (NotImplementedError, RuntimeError):
                pass
        try:
            while any(not t.done() for t in tasks):
                await asyncio.wait([t for t in tasks if not t.done()])
            await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            await out_q.put("STOP")
            await writer
            prog.cancel()
            sup.cancel()
            self.spend.flush(self.stats, force=True)
            if pool:
                pool.shutdown(cancel_futures=True)
            self._release_lock()
        if self.stop_reason:
            print("STOPPED:", self.stop_reason, flush=True)
        return self.summary()

    def summary(self):
        return summarize(self.runs_path)


def summarize(runs_path, by_key="benchmark"):
    """Streaming summary (keeps one compact row per run_id; last record wins)."""
    last = {}
    for r in read_runs(runs_path):
        g = r.get("grade") or {}
        last[r["run_id"]] = dict(k=r["job"].get(by_key), status=r["status"], calls=r["n_calls"], in_tok=r["in_tok"],
                                 out_tok=r["out_tok"], trunc=r["n_truncated"], cost=r["cost_usd"], wall=r["wall_s"],
                                 crit=r["critical_path_s"], fin_trunc=bool((r.get("final") or {}).get("truncated")),
                                 gstatus=g.get("status"), score=g.get("score"))
    recs = list(last.values())
    out = dict(n_runs=len(recs), status=dict(Counter(r["status"] for r in recs)),
               cost_usd=round(sum(r["cost"] for r in recs), 4))
    by = {}
    for r in recs:
        d = by.setdefault(r["k"], dict(runs=0, calls=0, in_tok=0, out_tok=0, trunc=0, cost=0.0, wall=0.0, crit=0.0,
                                       scores=[], grade_status=Counter(), fin_trunc=0))
        d["runs"] += 1
        for f in ("calls", "in_tok", "out_tok", "trunc", "cost", "wall", "crit", "fin_trunc"):
            d[f] += r[f]
        d["grade_status"][r["gstatus"]] += 1
        if r["score"] is not None:
            d["scores"].append(r["score"])
    out["by_" + by_key] = {
        str(k): dict(runs=d["runs"], calls=d["calls"], calls_per_run=round(d["calls"] / d["runs"], 2),
                     in_tok_per_run=round(d["in_tok"] / d["runs"]), out_tok_per_run=round(d["out_tok"] / d["runs"]),
                     usd_per_run=round(d["cost"] / d["runs"], 5),
                     call_trunc_rate=round(d["trunc"] / max(1, d["calls"]), 4),
                     final_trunc_rate=round(d["fin_trunc"] / d["runs"], 4),
                     wall_s_per_run=round(d["wall"] / d["runs"], 1),
                     critical_path_s_per_run=round(d["crit"] / d["runs"], 1),
                     mean_score=(round(sum(d["scores"]) / len(d["scores"]), 3) if d["scores"] else None),
                     n_scored=len(d["scores"]), grade_status=dict(d["grade_status"]))
        for k, d in sorted(by.items(), key=lambda kv: str(kv[0]))}
    return out


# ---------------------------------------------------------------------- re-grading (mathematics and QA)
def regrade(jobset, mode=C.GRADING_MODE, force=False):
    """Grade the completed mathematics and question-answering runs whose grade is pending or a grader error (with
    force: every completed run). Writes graded records to runs.jsonl.gz (append; last record wins). Code runs are
    graded in the sandbox through graders/tools/mas_code.py."""
    path = C.OUT / jobset / "runs.jsonl.gz"
    recs = [r for r in latest_runs(path).values() if r["status"] == "completed"
            and C.CATEGORY[r["job"]["benchmark"]] != "code"
            and (force or (r.get("grade") or {}).get("status") in ("pending", "grader_error"))]
    for r in recs:
        b = r["job"]["benchmark"]
        item = load_item(b, r["job"]["item_id"])
        fin = r["final"]
        r["grade"] = grade_record_payload(dict(bench=b, grader_item=item["grader_item"], final_text=fin.get("text"),
                                               truncated=bool(fin.get("truncated")), qa_titles=item.get("qa_titles"),
                                               mode=mode, qa_metric=qa_metric_for(r["job"])))
    append_runs(path, recs)
    return len(recs)
