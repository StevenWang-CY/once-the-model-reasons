"""gpt-5-nano client (Responses API, standard tier, minimal effort, store=False) with a global
token/request rate limiter, ramp-up and retry/back-off, plus a deterministic mock for dry runs.

Rate limiting: one process-wide sliding 60 s window. Each request is pre-charged
    estimated input tokens (chars / 3.2 + 16; measured 3.2-4.0 chars/token) + max_output_tokens
(the way the OpenAI limiter counts), against min(TPM_LIMIT * SAFETY, ramp cap) and RPM_LIMIT * SAFETY. The ramp cap
starts at RAMP_START_TPM and grows x1.5 every 15 min (never more than +50% per 15 min above ~1M TPM). A 429 cuts the
cap by 20% for a while (recovers +5% per clean minute). Run ONE collection process per API key, or split the limits
with --tpm/--rpm.

Failures: 429 / 5xx / timeouts / connection errors are infrastructure failures, retried with exponential back-off
(infra failure != model failure). 'insufficient_quota' aborts the process. Other 4xx are recorded as
infra failures without retry. A response with status 'incomplete' (max_output_tokens reached) is a normal model
outcome: recorded with truncated=True and graded natively.

A prompt that the provider refuses under its usage policy (error kind 'prompt_flagged') is never sent again, and the
client stops after MAX_REFUSED of them, so that somebody reads them. The stored runs of October 2026 were made with a
client that sent such a prompt up to two more times.
"""
import asyncio
import collections
import hashlib
import os
import random
import time

from . import config as C


def est_input_tokens(*texts):
    return int(sum(len(t) for t in texts) / 3.2) + 16


def cost_of(u, model=None):
    """USD of one call from its usage, at the standard-tier price of `model` (default: config.MODEL)."""
    p = C.price_for(model)
    cached = (u.get("input_tokens_details") or {}).get("cached_tokens", 0) or 0
    return ((u.get("input_tokens", 0) - cached) * p["in"] + cached * p["cached"]
            + u.get("output_tokens", 0) * p["out"])


def limiter_for_model(model, tpm=None, rpm=None, ramp_start=C.RAMP_START_TPM):
    """A fresh RateLimiter with the model's default limits (config.MODEL_LIMITS) unless tpm / rpm are given."""
    lim = C.MODEL_LIMITS.get(model or C.MODEL, {"tpm": C.TPM_LIMIT, "rpm": C.RPM_LIMIT})
    tpm = tpm or lim["tpm"]
    return RateLimiter(tpm=tpm, rpm=rpm or lim["rpm"], ramp_start=min(ramp_start, tpm))


class FatalAPIError(Exception):
    pass


MAX_REFUSED = 5                             # prompts refused under the provider's usage policy, before the client stops


def policy_refusal(errors):
    """Whether these errors of a call say that the provider refused its prompt under the usage policy. The content filter
    of Azure has the same error kind and another message; it is no refusal of this sort."""
    return any(e.get("kind") == "prompt_flagged" and "usage policy" in (e.get("msg") or "") for e in errors or [])


def request_ids(ex):
    """The IDs under which the provider knows a failed request. Its support asks for them first."""
    h = getattr(getattr(ex, "response", None), "headers", None) or {}
    ids = dict(request_id=h.get("x-request-id"), apim_request_id=h.get("apim-request-id"))
    return {k: v for k, v in ids.items() if v}


class RateLimiter:
    def __init__(self, tpm=C.TPM_LIMIT, rpm=C.RPM_LIMIT, safety=C.SAFETY, ramp_start=C.RAMP_START_TPM,
                 ramp_step=C.RAMP_STEP, ramp_period=C.RAMP_PERIOD_S):
        self.safety = safety
        self.tpm_full = tpm * safety
        self.rpm_cap = rpm * safety
        self.ramp_start, self.ramp_step, self.ramp_period = ramp_start, ramp_step, ramp_period
        self.t0 = time.monotonic()
        self.win = collections.deque()      # (t, tokens)
        self.tok = 0
        self.penalty = 1.0
        self.last_429 = 0.0
        self.last_cut = 0.0
        self.last_recover = time.monotonic()
        self.lock = asyncio.Lock()
        self.used = collections.deque()     # (t, actual tokens) for reporting

    def cap(self):
        now = time.monotonic()
        if now - self.last_recover > 15 and now - self.last_429 > 30 and self.penalty < 1.0:
            self.penalty = min(1.0, self.penalty + 0.05)
            self.last_recover = now
        if self.ramp_start >= self.tpm_full:
            base = self.tpm_full
        else:
            k = int((now - self.t0) // self.ramp_period)
            base = min(self.tpm_full, self.ramp_start * self.ramp_step ** k)
        return base * self.penalty

    def _purge(self, now):
        while self.win and now - self.win[0][0] >= 60:
            self.tok -= self.win.popleft()[1]
        while self.used and now - self.used[0][0] >= 60:
            self.used.popleft()

    async def acquire(self, tokens):
        async with self.lock:
            while True:
                now = time.monotonic()
                self._purge(now)
                cap = self.cap()
                cool = now - self.last_429 < 2.0
                if not cool and (self.tok + tokens <= cap or not self.win) and len(self.win) < self.rpm_cap:
                    self.win.append((now, tokens))
                    self.tok += tokens
                    return
                wait = (60 - (now - self.win[0][0])) if self.win else 0.1
                await asyncio.sleep(min(max(wait, 0.05), 0.5))

    def on_429(self):
        """First event: step back to ~88% of the cap (1.7M -> ~1.5M); repeated events within 30 s cut a further
        10% each (at most once per 5 s), floor 50%. Recovery: +5% every 15 s once 30 s have passed cleanly."""
        now = time.monotonic()
        if self.penalty > 0.88:
            self.penalty = 0.88
        elif now - self.last_429 < 30 and now - self.last_cut > 5:
            self.penalty = max(0.5, self.penalty * 0.9)
        self.last_cut = now if now - self.last_cut > 5 else self.last_cut
        self.last_429 = now

    def record_usage(self, tokens):
        self.used.append((time.monotonic(), tokens))

    def clone(self):
        """A fresh limiter with the same settings (one per API key / model)."""
        return RateLimiter(tpm=self.tpm_full / self.safety, rpm=self.rpm_cap / self.safety, safety=self.safety,
                           ramp_start=self.ramp_start, ramp_step=self.ramp_step, ramp_period=self.ramp_period)

    def stats(self):
        now = time.monotonic()
        self._purge(now)
        return dict(cap_tpm=int(self.cap()), charged_tpm=int(self.tok), actual_tpm=int(sum(t for _, t in self.used)),
                    rpm=len(self.win), penalty=round(self.penalty, 2))


class _PerModel:
    """State shared by the real and the mock client: one RateLimiter per (model, API key alias) -- separate sliding
    window, 429 penalty and ramp (E2) -- per-model and per-key 429 / 5xx counters, last rate-limit headers per
    key, round-robin key assignment per call (each retry attempt takes the next key)."""

    def _init_models(self, limiter, model, keys=("k1",)):
        self.model = model or C.MODEL
        self.keys = list(keys) or ["k1"]
        base = limiter or limiter_for_model(self.model)
        self.limiters = {(self.model, self.keys[0]): base}
        for k in self.keys[1:]:
            self.limiters[(self.model, k)] = base.clone()
        self.limiter = base                               # first key's limiter of the default model
        self.headers_by_model = {}
        self.headers_by_key = {}
        self.org_by_key = {}                              # sha1[:8] of the openai-organization / -project headers
        self.n_429_by_model = collections.Counter()
        self.n_5xx_by_model = collections.Counter()
        self.n_429_by_key = collections.Counter()
        self.calls_by_key = collections.Counter()
        self._rr = 0

    def pick_key(self):
        live = [k for k in self.keys if k not in getattr(self, "dead_keys", set())]
        if not live:
            raise FatalAPIError(f"every API key in the pool is invalid: {sorted(self.dead_keys)}")
        k = live[self._rr % len(live)]
        self._rr += 1
        return k

    def kill_key(self, key, why):
        """An invalidated / revoked key (401) is removed from the pool for the rest of the process."""
        if not hasattr(self, "dead_keys"):
            self.dead_keys = set()
        if key not in self.dead_keys:
            self.dead_keys.add(key)
            print(f"API key alias {key} removed from the pool: {why}", flush=True)

    def limiter_for(self, model, key=None):
        m = model or self.model
        k = key or self.keys[0]
        if (m, k) not in self.limiters:
            same = [lim for (mm, _), lim in self.limiters.items() if mm == m]
            self.limiters[(m, k)] = same[0].clone() if same else limiter_for_model(m)
        return self.limiters[(m, k)]

    def pool_stats(self, model=None):
        """Per-key limiter stats of `model` (default model) plus totals; no key values, aliases only."""
        m = model or self.model
        per = {}
        for k in self.keys:
            st = self.limiter_for(m, k).stats()
            h = self.headers_by_key.get(k) or {}
            per[k] = dict(st, n429=self.n_429_by_key[k], calls=self.calls_by_key[k],
                          srv_tok=h.get("x-ratelimit-remaining-tokens"), srv_lim=h.get("x-ratelimit-limit-tokens"),
                          org=self.org_by_key.get(k))
        tot = {f: sum(per[k][f] for k in per) for f in ("cap_tpm", "charged_tpm", "actual_tpm", "rpm")}
        tot["penalty"] = min(per[k]["penalty"] for k in per)
        return per, tot

    def payload(self, model, effort, system, user, max_output_tokens):
        """Responses API arguments; non-reasoning models (MODEL_EFFORTS None) get no `reasoning` parameter."""
        m = model or self.model
        kw = dict(model=m, input=user, max_output_tokens=max_output_tokens, store=False, service_tier=C.SERVICE_TIER)
        if C.MODEL_EFFORTS.get(m) is not None and effort:
            kw["reasoning"] = {"effort": effort}
        if system:
            kw["instructions"] = system
        return kw


class OpenAILLM(_PerModel):
    def __init__(self, limiter=None, model=C.MODEL, effort=C.REASONING_EFFORT, timeout=900.0, max_attempts=8,
                 charge_mode="sum", client=None, keys=None):
        """keys: API key aliases (config.API_KEYS); None = every alias whose variable is set in the environment /
        .env. Key values are read by variable name and handed to the SDK only; they are never logged or stored."""
        if client is None:
            from dotenv import load_dotenv
            from openai import AsyncOpenAI
            load_dotenv(C.ENV_FILE)
            keys = list(keys) if keys else [a for a, var in C.API_KEYS.items() if os.environ.get(C.API_KEYS[a])]
            missing = [a for a in keys if not os.environ.get(C.API_KEYS.get(a, ""))]
            if not keys or missing:
                raise FatalAPIError(f"API key variable(s) not set for alias(es) {missing or list(C.API_KEYS)}")
            self.clients = {a: AsyncOpenAI(api_key=os.environ[C.API_KEYS[a]], timeout=timeout, max_retries=0)
                            for a in keys}
        else:
            keys = list(keys) if keys else ["k1"]
            self.clients = {a: client for a in keys}       # tests inject a fake client (no network, no key)
        self.client = self.clients[keys[0]]
        self._init_models(limiter, model, keys)
        self.effort, self.max_attempts = effort, max_attempts
        self.headers = {}
        self.n_429 = 0
        self.n_5xx = 0
        self.n_refused = 0
        self.ema_out = 1500.0               # cold-start guess (low effort ~1.2k output tokens/call); simple mean for
        self.n_out = 0                      # the first 200 calls, then EMA
        self.charge_mode = charge_mode     # "sum": est. input + max_output (conservative) | "max": max of the two |
        #                                    "lean": est. input + running mean output (server headers guard the budget)

    async def call(self, system, user, max_output_tokens=C.MAX_OUTPUT_TOKENS, effort=None, model=None):
        """system=None sends no instructions (single-agent pre-screen prompts). effort / model override the
        client defaults; each model is rate-limited by its own limiter."""
        import openai
        eff = effort or self.effort
        m = model or self.model
        rec = dict(attempts=0, errors=[], effort=eff, model=m)
        est = est_input_tokens(system or "", user)
        if self.charge_mode == "sum":
            charge = est + max_output_tokens
        elif self.charge_mode == "max":
            charge = max(est, max_output_tokens)
        else:                                   # "lean": est. input + running mean of actual output tokens
            charge = est + min(max_output_tokens, int(self.ema_out))
        for attempt in range(self.max_attempts):
            key = self.pick_key()
            lim = self.limiter_for(m, key)
            await lim.acquire(charge)
            rec["attempts"] = attempt + 1
            rec["key"] = key
            self.calls_by_key[key] += 1
            t0 = time.time()
            try:
                kw = self.payload(m, eff, system, user, max_output_tokens)
                raw = await self.clients[key].responses.with_raw_response.create(**kw)
                resp = raw.parse()
                h = raw.headers
                hd = {k: h.get(k) for k in ("x-ratelimit-limit-tokens", "x-ratelimit-remaining-tokens",
                                            "x-ratelimit-limit-requests", "x-ratelimit-remaining-requests")}
                if key not in self.org_by_key:
                    self.org_by_key[key] = "/".join(hashlib.sha1(str(h.get(x)).encode()).hexdigest()[:4]
                                                    for x in ("openai-organization", "openai-project"))
                self.headers_by_model[m] = hd
                self.headers_by_key[key] = hd
                if m == self.model and key == self.keys[0]:
                    self.headers = hd
                self._header_guard(hd, lim)
                u = resp.usage.model_dump() if resp.usage else {}
                inc = resp.incomplete_details.model_dump() if resp.incomplete_details else None
                lim.record_usage(u.get("input_tokens", 0) + u.get("output_tokens", 0))
                self.n_out += 1
                w = max(0.02, 1.0 / min(self.n_out + 1, 200))
                self.ema_out = (1 - w) * self.ema_out + w * u.get("output_tokens", 0)
                rec.update(status=resp.status, output_text=resp.output_text or "", usage=u, cost_usd=cost_of(u, m),
                           latency_s=round(time.time() - t0, 3), t_start=round(t0, 3), response_id=resp.id,
                           incomplete=inc, service_tier=getattr(resp, "service_tier", None),
                           truncated=(resp.status == "incomplete"), infra=False)
                return rec
            except openai.RateLimitError as ex:
                body = str(ex)
                if "insufficient_quota" in body:
                    raise FatalAPIError("insufficient_quota: " + body[:300])
                self.n_429 += 1
                self.n_429_by_model[m] += 1
                self.n_429_by_key[key] += 1
                lim.on_429()
                ra = _retry_after(ex)
                rec["errors"].append(dict(kind="429", msg=body[:200], t=round(t0, 1)))
                await asyncio.sleep(ra if ra else _backoff(attempt))
            except (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError) as ex:
                self.n_5xx += 1
                self.n_5xx_by_model[m] += 1
                rec["errors"].append(dict(kind=type(ex).__name__, msg=str(ex)[:200], t=round(t0, 1)))
                await asyncio.sleep(_backoff(attempt))
            except openai.APIStatusError as ex:
                code = getattr(ex, "status_code", 0) or 0
                msg = str(ex)
                flagged = code == 400 and "flagged" in msg
                rec["errors"].append(dict(kind="prompt_flagged" if flagged else f"http{code}",
                                          msg=msg[:2000 if flagged else 300], t=round(t0, 1), **request_ids(ex)))
                if flagged:                          # refused under the usage policy: final, never sent again
                    self.n_refused += 1
                    if self.n_refused >= MAX_REFUSED:
                        raise FatalAPIError(f"the provider refused {self.n_refused} prompts under its usage policy: read them "
                                            "(error kind prompt_flagged) before anything more is sent") from ex
                    break
                if code == 401 and len(self.keys) > 1:   # key invalidated / revoked: drop it, retry on another key
                    self.kill_key(key, msg[:120])
                    continue
                if code >= 500 or code in (408, 409):
                    self.n_5xx += 1
                    await asyncio.sleep(_backoff(attempt))
                    continue
                break
        rec.update(status="api_error", output_text=None, usage={}, cost_usd=0.0, truncated=False, infra=True)
        return rec


def _header_guard_impl(self, headers=None, limiter=None):
    """Server-side guard: if the server reports < 15% of its token or request budget left, slow down like a 429
    (on the limiter of the model whose response carried the headers)."""
    h = self.headers if headers is None else headers
    try:
        lt, rt = float(h["x-ratelimit-limit-tokens"]), float(h["x-ratelimit-remaining-tokens"])
        lr, rr = float(h["x-ratelimit-limit-requests"]), float(h["x-ratelimit-remaining-requests"])
    except (KeyError, TypeError, ValueError):
        return
    if rt < 0.15 * lt or rr < 0.15 * lr:
        (limiter or self.limiter).on_429()


def _backoff(attempt):
    return min(60.0, 2.0 * 2 ** attempt) * (0.5 + random.random())


def _retry_after(ex):
    try:
        v = ex.response.headers.get("retry-after")
        return min(60.0, float(v)) if v else None
    except Exception:  # noqa: BLE001
        return None


OpenAILLM._header_guard = _header_guard_impl


class MockLLM(_PerModel):
    """Deterministic fake worker for dry runs (no network). Emits role-appropriate formats; optional injected
    transient failures (exercise the retry path) and truncations."""

    def __init__(self, limiter=None, fail_rate=0.0, trunc_rate=0.0, latency=(0.005, 0.03), seed=0, model=C.MODEL,
                 effort=C.REASONING_EFFORT, keys=("k1",), fail_keys=()):
        self._init_models(limiter or RateLimiter(ramp_start=10 ** 9), model, keys)
        self.fail_keys = set(fail_keys)                # keys that always answer 429 (per-key back-off tests)
        self.effort = effort
        self.last_payload = None
        self.fail_rate, self.trunc_rate, self.latency = fail_rate, trunc_rate, latency
        self.rng = random.Random(seed)
        self.n_calls = 0
        self.headers = {}
        self.n_429 = self.n_5xx = 0

    async def call(self, system, user, max_output_tokens=C.MAX_OUTPUT_TOKENS, effort=None, model=None):
        self.n_calls += 1
        m = model or self.model
        eff = effort or self.effort
        self.last_payload = self.payload(m, eff, system, user, max_output_tokens)
        rec = dict(attempts=0, errors=[], effort=eff, model=m)
        system = system or user                     # single-agent prompts carry the format rules in the input
        h = int(hashlib.sha256((system + user + str(effort)).encode()).hexdigest()[:8], 16)
        for attempt in range(5):
            key = self.pick_key()
            lim = self.limiter_for(m, key)
            rec["attempts"] = attempt + 1
            rec["key"] = key
            self.calls_by_key[key] += 1
            await lim.acquire(est_input_tokens(system, user) + max_output_tokens)
            await asyncio.sleep(self.rng.uniform(*self.latency))
            if key in self.fail_keys or self.rng.random() < self.fail_rate:
                self.n_429 += 1
                self.n_429_by_key[key] += 1
                if key in self.fail_keys:
                    lim.on_429()
                rec["errors"].append(dict(kind="429", msg="mock rate limit"))
                continue
            if "\\boxed{<answer>}" in system:
                text = f"Step 1: think.\nFinal answer: \\boxed{{{h % 7}}}"
            elif "```python" in system and ("write nothing outside it" in system or "write nothing outside" in system):
                text = "```python\n# reasoning\nimport sys\nprint(sum(map(int, sys.stdin.read().split())))\n```"
            elif "Supporting: <comma-separated ids of the sentences" in system:
                text = "P1.S1 says so.\nAnswer: yes\nSupporting: P1.S1, P2.S1"
            elif "Supporting: <comma-separated ids of the paragraphs" in system:
                text = "Answer: Paris\nSupporting: P1, P3"
            else:
                text = f"NOTES: mock message {h % 1000}."
            trunc = self.rng.random() < self.trunc_rate
            if trunc:
                text = text[: len(text) // 2]
            u = dict(input_tokens=est_input_tokens(system, user), output_tokens=50 + h % 400,
                     input_tokens_details=dict(cached_tokens=0), output_tokens_details=dict(reasoning_tokens=0))
            lim.record_usage(u["input_tokens"] + u["output_tokens"])
            rec.update(status="incomplete" if trunc else "completed", output_text=text, usage=u,
                       cost_usd=cost_of(u, m), latency_s=0.01, t_start=round(time.time(), 3),
                       response_id=f"mock_{h:x}", incomplete={"reason": "max_output_tokens"} if trunc else None,
                       truncated=trunc, infra=False)
            return rec
        rec.update(status="api_error", output_text=None, usage={}, cost_usd=0.0, truncated=False, infra=True)
        return rec
