"""Local open-weight worker: gpt-oss-20b served by vLLM (OpenAI-compatible Chat Completions).

Drop-in for llm.OpenAILLM inside harness.Runner / executor (same `call()` contract and record fields):
    rec = dict(attempts, errors, effort, model, key, status, output_text, usage, cost_usd, latency_s, t_start,
               response_id, incomplete, truncated, infra, server, reasoning_chars)

* Endpoints: one or more vLLM servers (one per GPU). Given as --base-url URL ... and/or an endpoints directory
  (--endpoints-dir) holding one JSON file per server ({"url": "http://node:port/v1", "job": ..., "gpu": ...})
  written by the serving job when it is healthy and removed when it stops; the directory is re-scanned every 30 s
  so servers can join or leave while a job set runs.
* Live routing (default): each client polls every server's /metrics (running, waiting, KV usage) every 2 s and
  sends a request to the server with the shortest queue (waiting + sent since the last poll; ties: lower KV use);
  a server with >= max_waiting queued requests receives nothing more, so excess requests wait client-side and go
  to whichever server frees first. Without metrics:
* Load balancing: least outstanding requests relative to each server's capacity (its advertised max_num_seqs,
  so an 80 GB card with more KV cache gets proportionally more; ties: round robin), bounded per server by that
  capacity (at most `per_server`) in-flight requests (vLLM queues the rest internally; the bound keeps client timeouts meaningful). A connection error /
  5xx / timeout marks the server down for `down_s` seconds and the call is retried on another server.
* Effort: `reasoning_effort` low | medium | high (gpt-oss Harmony "Reasoning: <effort>"). The role prompt goes in a
  system message (vLLM renders it as the Harmony developer message = the Responses API `instructions` used for
  gpt-5-nano); single-agent prompts go as the only user message, exactly like the nano runs.
* Sampling: temperature 1.0, top_p 1.0 (the OpenAI API default for reasoning models); recorded in meta.
* Truncation: finish_reason == "length" -> status 'incomplete', truncated=True (graded natively, as for nano).
* Price: none (config.PRICES holds zeros); tokens, latency and the serving server alias are recorded instead. GPU-seconds are
  accounted per job set from the serving jobs' wall time (see serving.json written by the launcher).
* No OpenAI key is ever read: `api_key` is a dummy ("EMPTY") or a self-generated server token read from a file.
* HTTPS endpoints from .env (Modal; mas/modal_oss/README.md): env_endpoints=["URL_VAR:KEY_VAR[:HARDWARE]"]
  reads the URL and bearer key by variable NAME from the repo .env. The key lives only in that server's request
  header (Server.auth), never in Server.info (which serving.json logs). Such a server is one load-balanced URL over
  several containers, so it is routed by the static rule (no /metrics polling) with capacity --per-server; requests
  follow Modal's 303 redirects (web requests > 150 s); and every NEW request first checks the Modal spend guard
  (mas.modal_oss.guard: fresh state under the soft limit), raising FatalAPIError otherwise.
"""
import asyncio
import collections
import glob
import json
import os
import random
import time

from . import config as C
from .llm import FatalAPIError, RateLimiter, est_input_tokens

DEFAULT_MODEL = "gpt-oss-20b"


class Server:
    def __init__(self, url, alias, info=None):
        self.url = url.rstrip("/")
        self.alias = alias
        self.info = info or {}
        self.inflight = 0
        self.down_until = 0.0
        self.calls = 0
        self.fails = 0
        self.out_tok = 0
        self.removed = False
        self.sent_since_poll = 0
        self.auth = None                                   # per-server Authorization header (HTTPS endpoints)

    def up(self):
        return not self.removed and time.monotonic() >= self.down_until


class VLLMLLM:
    """Async client for a pool of vLLM servers. Interface-compatible with llm.OpenAILLM for harness.Runner."""

    backend = "vllm"

    def __init__(self, model=DEFAULT_MODEL, effort="low", base_urls=(), endpoints_dir=None, api_key="EMPTY",
                 api_key_file=None, timeout=28800.0, connect_timeout=20.0, max_attempts=12, per_server=256,
                 temperature=1.0, top_p=1.0, down_s=60.0, rescan_s=30.0, client=None, served_name=None,
                 dynamic=True, max_waiting=16, metrics_s=2.0, env_endpoints=None, clamp_context=False):
        self.model = model
        self.served_name = served_name or model          # the --served-model-name of the vLLM servers
        self.effort = effort
        self.max_attempts, self.per_server = max_attempts, per_server
        self.temperature, self.top_p = temperature, top_p
        self.down_s, self.rescan_s = down_s, rescan_s
        self.endpoints_dir = endpoints_dir
        if api_key_file:
            with open(os.path.expanduser(api_key_file)) as fh:
                api_key = fh.read().strip()
        self._auth = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.timeout, self.connect_timeout = timeout, connect_timeout
        self._client = client                              # tests inject a fake (no network)
        self.servers = {}                                  # url -> Server
        self._n_alias = 0
        for u in base_urls or ():
            self._add(u, {})
        self._guard_t, self._guard = 0.0, (True, "")
        # opt-in (truncation re-runs at caps near max-model-len): when vLLM rejects prompt + cap > max-model-len, retry
        # once with cap = max_model_len - prompt_tokens - 64, both taken from vLLM's own error; recorded in rec["cap_clamped"]
        self.clamp_context = clamp_context
        for i, spec in enumerate(env_endpoints or ()):
            self._add_env(spec, i)
        self._last_scan = 0.0
        self._scan()
        if not self.servers:
            raise FatalAPIError("no vLLM endpoint: pass --base-url or an --endpoints-dir with server files")
        self._rr = 0
        self._cond = self._cond_loop = None
        # live routing (join-shortest-queue on the servers' own /metrics, shared by every client process)
        self.dynamic, self.max_waiting, self.metrics_s = dynamic, max_waiting, metrics_s
        self.metrics = {}                                  # url -> dict(running, waiting, kv, t)
        self._poller = None
        # harness.Runner reads these (OpenAILLM-compatible bookkeeping; no rate limiting: GPU-bound server)
        self.limiter = RateLimiter(tpm=10 ** 12, rpm=10 ** 9, ramp_start=10 ** 12)
        self.headers = {}
        self.n_429 = 0
        self.n_5xx = 0
        self.n_calls = 0
        self.calls_by_key = collections.Counter()
        self.keys = sorted(s.alias for s in self.servers.values())

    # ------------------------------------------------------------------ endpoints
    def _add(self, url, info):
        url = url.rstrip("/")
        if url in self.servers:
            s = self.servers[url]
            s.removed = False
            s.info = info or s.info
            return s
        alias = info.get("alias") or f"v{self._n_alias}"
        self._n_alias += 1
        s = Server(url, alias, info)
        self.servers[url] = s
        return s

    def _add_env(self, spec, i):
        parts = spec.split(":")
        if len(parts) not in (2, 3):
            raise FatalAPIError(f"env endpoint spec {spec!r}: expected URL_VAR:KEY_VAR[:HARDWARE]")
        from dotenv import load_dotenv
        load_dotenv(C.ENV_FILE)
        url, key = os.environ.get(parts[0]), os.environ.get(parts[1])
        if not url or not key:
            raise FatalAPIError(f"{parts[0]} / {parts[1]} not set in {C.ENV_FILE}")
        url = url.rstrip("/")
        url = url if url.endswith("/v1") else url + "/v1"
        s = self._add(url, dict(alias=f"modal{i}", backend="modal", hardware=parts[2] if len(parts) == 3 else None,
                                no_metrics=True, budget_guard=True, url_var=parts[0]))
        s.auth = {"Authorization": f"Bearer {key}"}
        return s

    def _hdr(self, s):
        return s.auth or self._auth

    def _guard_ok(self):
        if time.monotonic() - self._guard_t > 5.0:
            from .modal_oss.guard import allow_new_requests
            self._guard, self._guard_t = allow_new_requests(), time.monotonic()
        return self._guard

    def _scan(self, force=False):
        if not self.endpoints_dir:
            return
        now = time.monotonic()
        if not force and now - self._last_scan < self.rescan_s:
            return
        self._last_scan = now
        seen = set()
        for p in sorted(glob.glob(os.path.join(os.path.expanduser(self.endpoints_dir), "*.json"))):
            try:
                with open(p) as fh:
                    info = json.load(fh)
            except Exception:  # noqa: BLE001 - half-written file: pick it up on the next scan
                continue
            if not info.get("url"):
                continue
            info.setdefault("alias", "j" + str(info.get("job", os.path.basename(p).split(".")[0])))
            seen.add(self._add(info["url"], info).url)
        for u, s in self.servers.items():               # a server whose file disappeared is drained, not killed
            if s.info.get("job") is not None and u not in seen:
                s.removed = True
        self.keys = sorted(s.alias for s in self.servers.values() if not s.removed)

    def _http(self):
        if self._client is None:
            try:
                import httpx
            except ModuleNotFoundError:          # newer openai SDKs ship the same API as `httpx2`
                import httpx2 as httpx
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout, connect=self.connect_timeout),
                limits=httpx.Limits(max_connections=None, max_keepalive_connections=2048),
                follow_redirects=True, max_redirects=400)     # Modal: 303 per 150 s of a long request
        return self._client

    async def _pick(self):
        loop = asyncio.get_running_loop()
        if self._cond is None or self._cond_loop is not loop:      # one Condition per event loop
            self._cond, self._cond_loop = asyncio.Condition(), loop
        async with self._cond:
            t_wait = time.monotonic()
            while True:
                self._scan()
                cands = [s for s in self.servers.values() if s.up() and s.inflight < self.cap(s)]
                if self.dynamic:
                    self._ensure_poller()
                    live = {s.url: self.metrics.get(s.url) for s in cands}
                    fresh = {u: m for u, m in live.items() if m and time.monotonic() - m["t"] < 5 * self.metrics_s + 5}
                    if fresh and len(fresh) == len(cands):
                        # queue at the server = its waiting count + what this client sent since the last poll;
                        # a server with >= max_waiting queued gets nothing more (the request waits here instead and
                        # goes to whichever server frees first)
                        q = {s.url: fresh[s.url]["waiting"] + s.sent_since_poll for s in cands}
                        ok = [s for s in cands if q[s.url] < self.max_waiting]
                        if ok:
                            lo = min((q[s.url], fresh[s.url]["kv"]) for s in ok)
                            best = [s for s in ok if (q[s.url], fresh[s.url]["kv"]) == lo]
                            s = best[self._rr % len(best)]
                            self._rr += 1
                            s.inflight += 1
                            s.sent_since_poll += 1
                            return s
                        cands = []                         # every server has a queue: wait for capacity
                if cands:                                  # least outstanding relative to the server's capacity
                    load = {s.url: s.inflight / self.cap(s) for s in cands}
                    lo = min(load.values())
                    best = [s for s in cands if load[s.url] == lo]
                    s = best[self._rr % len(best)]
                    self._rr += 1
                    s.inflight += 1
                    return s
                if time.monotonic() - t_wait > 6 * 3600:
                    raise FatalAPIError("no vLLM server available for 6 h")
                try:
                    await asyncio.wait_for(self._cond.wait(), timeout=1.0 if self.dynamic else 5.0)
                except asyncio.TimeoutError:
                    pass

    def _ensure_poller(self):
        if self._poller is None or self._poller.done():
            self._poller = asyncio.get_running_loop().create_task(self._poll_metrics())

    async def _poll_metrics(self):
        """Every metrics_s seconds: running / waiting / KV usage of each live server from its Prometheus /metrics."""
        while True:
            for s in list(self.servers.values()):
                if s.removed or s.info.get("no_metrics"):
                    continue
                try:
                    r = await self._http().get(s.url.rsplit("/v1", 1)[0] + "/metrics", headers=self._hdr(s), timeout=5.0)
                    if r.status_code == 200:
                        m = parse_metrics(r.text)
                        if m is not None:
                            self.metrics[s.url] = dict(m, t=time.monotonic())
                            s.sent_since_poll = 0
                except Exception:  # noqa: BLE001 - no metrics: this server falls back to the static rule
                    pass
            if self._cond is not None:
                async with self._cond:
                    self._cond.notify_all()
            await asyncio.sleep(self.metrics_s)

    def cap(self, s):
        """In-flight bound of one server: its advertised vLLM max_num_seqs (endpoint file; 80 GB cards get more KV
        and a larger value), else `per_server`; never above `per_server`."""
        return max(1, min(self.per_server, int(s.info.get("max_num_seqs") or self.per_server)))

    async def _release(self, s):
        async with self._cond:
            s.inflight -= 1
            self._cond.notify_all()

    def pool_stats(self, model=None):
        per = {}
        for s in self.servers.values():
            per[s.alias] = dict(cap_tpm=0, charged_tpm=0, actual_tpm=0, rpm=s.inflight, penalty=1.0, n429=0,
                                calls=s.calls, srv_tok=None, srv_lim=None, org=None, inflight=s.inflight,
                                fails=s.fails, up=s.up(), out_tok=s.out_tok)
        tot = {f: sum(v[f] for v in per.values()) for f in ("cap_tpm", "charged_tpm", "actual_tpm", "rpm")}
        tot["penalty"] = 1.0
        return per, tot

    def payload(self, effort, system, user, max_output_tokens):
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        kw = dict(model=self.served_name, messages=msgs, max_tokens=int(max_output_tokens),
                  temperature=self.temperature, top_p=self.top_p)
        if effort:
            kw["reasoning_effort"] = effort
        return kw

    # ------------------------------------------------------------------ call
    async def call(self, system, user, max_output_tokens=C.MAX_OUTPUT_TOKENS, effort=None, model=None):
        eff = effort or self.effort
        m = model or self.model
        if m != self.model:
            raise FatalAPIError(f"vLLM pool serves {self.model}; job asked for {m}")
        C.check_effort(m, eff)
        rec = dict(attempts=0, errors=[], effort=eff, model=m)
        kw = self.payload(eff, system, user, max_output_tokens)
        self.n_calls += 1
        for attempt in range(self.max_attempts):
            s = await self._pick()
            if s.info.get("budget_guard"):
                ok, why = self._guard_ok()
                if not ok:
                    await self._release(s)
                    raise FatalAPIError(why)
            rec["attempts"] = attempt + 1
            rec["key"] = s.alias
            s.calls += 1
            self.calls_by_key[s.alias] += 1
            t0 = time.time()
            try:
                resp = await self._http().post(s.url + "/chat/completions", json=kw, headers=self._hdr(s))
                code = resp.status_code
                if code == 200:
                    body = resp.json()
                    out = _parse(body)
                    s.out_tok += out["usage"].get("output_tokens", 0)
                    self.limiter.record_usage(out["usage"].get("input_tokens", 0) + out["usage"].get("output_tokens", 0))
                    rec.update(out, cost_usd=0.0, latency_s=round(time.time() - t0, 3), t_start=round(t0, 3),
                               server=s.alias, infra=False)
                    return rec
                msg = resp.text[:300]
                rec["errors"].append(dict(kind=f"http{code}", msg=msg, t=round(t0, 1), server=s.alias))
                if code == 400 and ("maximum context length" in msg or "max_tokens" in msg or "context" in msg):
                    new = _clamped_cap(resp.text, kw["max_tokens"]) if self.clamp_context and "cap_clamped" not in rec else None
                    if new:
                        rec["cap_clamped"] = dict(requested=kw["max_tokens"], used=new)
                        kw = dict(kw, max_tokens=new)
                        continue
                    break                                   # deterministic: prompt + cap exceed max_model_len
                if code in (401, 403, 404):
                    s.fails += 1
                    s.down_until = time.monotonic() + self.down_s
                    await asyncio.sleep(1.0)
                    continue
                if code >= 500 or code in (408, 409, 429):
                    self.n_5xx += 1
                    s.fails += 1
                    s.down_until = time.monotonic() + min(self.down_s, 5 * (attempt + 1))
                    await asyncio.sleep(_backoff(attempt))
                    continue
                break
            except Exception as ex:  # noqa: BLE001 - connection refused / reset / timeout: server gone or overloaded
                self.n_5xx += 1
                s.fails += 1
                s.down_until = time.monotonic() + self.down_s
                rec["errors"].append(dict(kind=type(ex).__name__, msg=str(ex)[:200], t=round(t0, 1), server=s.alias))
                await asyncio.sleep(_backoff(attempt))
            finally:
                await self._release(s)
        rec.update(status="api_error", output_text=None, usage={}, cost_usd=0.0, truncated=False, infra=True)
        return rec

    async def aclose(self):
        if self._poller is not None:
            self._poller.cancel()
        if self._client is not None and hasattr(self._client, "aclose"):
            await self._client.aclose()


def parse_metrics(text):
    """vLLM Prometheus text -> dict(running, waiting, kv) (kv as a fraction); None if the gauges are absent."""
    vals = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name in ("vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc",
                    "vllm:gpu_cache_usage_perc"):
            try:
                vals[name] = vals.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
            except ValueError:
                pass
    if "vllm:num_requests_running" not in vals or "vllm:num_requests_waiting" not in vals:
        return None
    kv = vals.get("vllm:kv_cache_usage_perc", vals.get("vllm:gpu_cache_usage_perc", 0.0))
    return dict(running=vals["vllm:num_requests_running"], waiting=vals["vllm:num_requests_waiting"], kv=kv)


def _parse(body):
    """Chat Completions body -> executor fields. Reasoning text is not stored (only its length); usage is mapped
    to the Responses API names the executor sums (input_tokens, output_tokens, *_details)."""
    ch = (body.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    text = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    fr = ch.get("finish_reason")
    u = body.get("usage") or {}
    ctd = u.get("completion_tokens_details") or {}
    ptd = u.get("prompt_tokens_details") or {}
    rt = ctd.get("reasoning_tokens")
    usage = dict(input_tokens=u.get("prompt_tokens", 0), output_tokens=u.get("completion_tokens", 0),
                 input_tokens_details=dict(cached_tokens=(ptd.get("cached_tokens") or 0)),
                 output_tokens_details=dict(reasoning_tokens=rt if rt is not None else 0,
                                            reasoning_tokens_estimated=rt is None))
    if rt is None and reasoning:
        # vLLM's chat endpoint may not split reasoning tokens: estimate by the reasoning share of the characters
        tot = len(reasoning) + len(text)
        usage["output_tokens_details"]["reasoning_tokens"] = int(round(usage["output_tokens"] * len(reasoning)
                                                                       / max(1, tot)))
    trunc = fr == "length"
    return dict(status="incomplete" if trunc else "completed", output_text=text, usage=usage,
                response_id=body.get("id"), incomplete={"reason": "max_output_tokens"} if trunc else None,
                truncated=trunc, finish_reason=fr, reasoning_chars=len(reasoning), service_tier=None)


def _clamped_cap(text, cap, margin=64, floor=1024):
    """From vLLM's 400 ('maximum context length is L tokens ... your prompt contains N input tokens'): L - N - margin,
    if that is below the requested cap and at least `floor`; else None."""
    import re
    m1 = re.search(r"maximum context length is (\d+)", text)
    m2 = re.search(r"prompt contains (?:at least )?(\d+) input tokens", text)
    if not (m1 and m2):
        return None
    new = int(m1.group(1)) - int(m2.group(1)) - margin
    return new if floor <= new < cap else None


def _backoff(attempt):
    return min(30.0, 1.0 * 2 ** attempt) * (0.5 + random.random())


def est_tokens(*texts):
    return est_input_tokens(*texts)
