"""vLLM backend for gpt-oss-20b (mas/llm_local.py, mas/run_vllm.py). No network: the HTTP
client is a fake that answers like vLLM's /v1/chat/completions.
Run from the repository root:  python -m unittest mas.tests.test_llm_local -v
"""
import asyncio
import json
import shutil
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from mas import config as C
from mas import jobs as Jb
from mas.llm import FatalAPIError
from mas.llm_local import VLLMLLM, _parse
from mas.roles import load_library
from mas.tests import needs_records

SRC_M = "srcM_pilot_v2_low"


class FakeResp:
    def __init__(self, code, body):
        self.status_code = code
        self._body = body
        self.text = json.dumps(body)

    def json(self):
        return self._body


def chat_body(content, reasoning="think " * 20, finish="stop", prompt=100, completion=300, rt=None):
    u = dict(prompt_tokens=prompt, completion_tokens=completion, prompt_tokens_details=dict(cached_tokens=40))
    if rt is not None:
        u["completion_tokens_details"] = dict(reasoning_tokens=rt)
    return dict(id="chatcmpl-1", choices=[dict(message=dict(role="assistant", content=content,
                                                             reasoning_content=reasoning), finish_reason=finish)],
                usage=u)


class FakeHTTP:
    """Records requests; per-server behaviour: 'ok' | 'down' (connection error) | 'http500' | 'trunc'."""

    def __init__(self, mode=None, delay=0.0):
        self.mode = mode or {}
        self.reqs = []
        self.delay = delay
        self.active = Counter()
        self.max_active = Counter()

    async def post(self, url, json=None, headers=None):
        srv = url.rsplit("/chat/completions", 1)[0]
        self.reqs.append((srv, json, headers))
        self.active[srv] += 1
        self.max_active[srv] = max(self.max_active[srv], self.active[srv])
        try:
            await asyncio.sleep(self.delay)
            m = self.mode.get(srv, "ok")
            if m == "down":
                raise ConnectionError("connection refused")
            if m == "http500":
                return FakeResp(500, {"error": "boom"})
            sys_ = [x for x in json["messages"] if x["role"] == "system"]
            if sys_ and "\\boxed{<answer>}" in sys_[0]["content"] or "\\boxed" in json["messages"][-1]["content"]:
                content = "Reasoning.\nFinal answer: \\boxed{7}"
            elif "```python" in (sys_[0]["content"] if sys_ else json["messages"][-1]["content"]):
                content = "```python\nprint(1)\n```"
            else:
                content = "NOTES: fine."
            if m == "trunc":
                return FakeResp(200, chat_body(None, finish="length", completion=json["max_tokens"]))
            return FakeResp(200, chat_body(content))
        finally:
            self.active[srv] -= 1


def gather(*coros):
    async def g():
        return await asyncio.gather(*coros)
    return asyncio.run(g())


def mk(urls=("http://a:1/v1", "http://b:2/v1"), **kw):
    fake = kw.pop("fake", None) or FakeHTTP()
    return VLLMLLM(base_urls=urls, client=fake, **kw), fake


class TestParse(unittest.TestCase):
    def test_fields(self):
        r = _parse(chat_body("Final answer: \\boxed{3}", reasoning="a" * 300, completion=400))
        self.assertEqual(r["status"], "completed")
        self.assertFalse(r["truncated"])
        self.assertEqual(r["output_text"], "Final answer: \\boxed{3}")
        self.assertEqual(r["usage"]["input_tokens"], 100)
        self.assertEqual(r["usage"]["output_tokens"], 400)
        self.assertEqual(r["usage"]["input_tokens_details"]["cached_tokens"], 40)
        est = r["usage"]["output_tokens_details"]
        self.assertTrue(est["reasoning_tokens_estimated"])
        self.assertTrue(300 < est["reasoning_tokens"] < 400)
        r2 = _parse(chat_body("x", rt=123))
        self.assertEqual(r2["usage"]["output_tokens_details"]["reasoning_tokens"], 123)
        self.assertFalse(r2["usage"]["output_tokens_details"]["reasoning_tokens_estimated"])

    def test_truncation(self):
        r = _parse(chat_body(None, finish="length", completion=32000))
        self.assertTrue(r["truncated"])
        self.assertEqual(r["status"], "incomplete")
        self.assertEqual(r["output_text"], "")
        self.assertEqual(r["incomplete"], {"reason": "max_output_tokens"})


class TestClient(unittest.TestCase):
    def test_config_registry(self):
        self.assertEqual(C.MODEL_EFFORTS["gpt-oss-20b"], ("low", "medium", "high"))
        self.assertEqual(C.price_for("gpt-oss-20b"), {"in": 0.0, "cached": 0.0, "out": 0.0})
        C.check_effort("gpt-oss-20b", "high")
        with self.assertRaises(ValueError):
            C.check_effort("gpt-oss-20b", "minimal")

    def test_payload_and_record(self):
        llm, fake = mk(effort="medium")
        r = asyncio.run(llm.call("SYS \\boxed{<answer>}", "USER", 32000))
        srv, body, hdr = fake.reqs[0]
        self.assertEqual(body["messages"], [{"role": "system", "content": "SYS \\boxed{<answer>}"},
                                            {"role": "user", "content": "USER"}])
        self.assertEqual(body["reasoning_effort"], "medium")
        self.assertEqual(body["max_tokens"], 32000)
        self.assertEqual((body["temperature"], body["top_p"]), (1.0, 1.0))
        self.assertEqual(body["model"], "gpt-oss-20b")
        self.assertEqual(hdr, {"Authorization": "Bearer EMPTY"})
        self.assertEqual(r["model"], "gpt-oss-20b")
        self.assertEqual(r["effort"], "medium")
        self.assertEqual(r["cost_usd"], 0.0)
        self.assertIn(r["key"], ("v0", "v1"))
        self.assertFalse(r["infra"])
        # single-agent prompt (no system): one user message; per-call effort override
        asyncio.run(llm.call(None, "Solve \\boxed{}", 1000, effort="high"))
        self.assertEqual(fake.reqs[-1][1]["messages"], [{"role": "user", "content": "Solve \\boxed{}"}])
        self.assertEqual(fake.reqs[-1][1]["reasoning_effort"], "high")
        with self.assertRaises(ValueError):
            asyncio.run(llm.call(None, "x", 10, effort="minimal"))
        with self.assertRaises(FatalAPIError):
            asyncio.run(llm.call(None, "x", 10, model="gpt-5-nano-2025-08-07"))

    def test_token_file_never_logged(self):
        with tempfile.NamedTemporaryFile("w", suffix=".tok", delete=False) as fh:
            fh.write("local-server-token\n")
        llm, fake = mk(api_key_file=fh.name)
        r = asyncio.run(llm.call(None, "q \\boxed{}", 100, effort="low"))
        self.assertEqual(fake.reqs[0][2], {"Authorization": "Bearer local-server-token"})
        self.assertNotIn("local-server-token", json.dumps(r))
        Path(fh.name).unlink()

    def test_failover_and_truncation(self):
        fake = FakeHTTP(mode={"http://a:1/v1": "down"})
        llm, _ = mk(fake=fake, effort="low")
        rs = gather(*(llm.call(None, "q \\boxed{}", 100) for _ in range(6)))
        self.assertTrue(all(not r["infra"] and r["key"] == "v1" for r in rs))
        self.assertGreaterEqual(llm.servers["http://a:1/v1"].fails, 1)
        fake2 = FakeHTTP(mode={"http://a:1/v1": "trunc", "http://b:2/v1": "trunc"})
        llm2, _ = mk(fake=fake2, effort="low")
        r = asyncio.run(llm2.call(None, "q \\boxed{}", 500))
        self.assertTrue(r["truncated"])
        self.assertEqual(r["usage"]["output_tokens"], 500)
        fake3 = FakeHTTP(mode={"http://a:1/v1": "down", "http://b:2/v1": "down"})
        llm3, _ = mk(fake=fake3, effort="low", max_attempts=2, down_s=0.0)
        import mas.llm_local as L
        old = L._backoff
        L._backoff = lambda a: 0.0
        try:
            r = asyncio.run(llm3.call(None, "q", 100))
        finally:
            L._backoff = old
        self.assertTrue(r["infra"])
        self.assertEqual(r["status"], "api_error")
        self.assertEqual(len(r["errors"]), 2)

    def test_least_outstanding_and_bound(self):
        fake = FakeHTTP(delay=0.02)
        llm, _ = mk(urls=("http://a:1/v1", "http://b:2/v1", "http://c:3/v1"), fake=fake, effort="low", per_server=4)

        async def go():
            return await asyncio.gather(*(llm.call(None, "q \\boxed{}", 100) for _ in range(60)))
        rs = asyncio.run(go())
        per = Counter(r["key"] for r in rs)
        self.assertEqual(sum(per.values()), 60)
        self.assertTrue(all(15 <= v <= 25 for v in per.values()), per)
        self.assertTrue(all(v <= 4 for v in fake.max_active.values()), fake.max_active)
        self.assertTrue(all(s.inflight == 0 for s in llm.servers.values()))

    def test_capacity_weighted(self):
        d = Path(tempfile.mkdtemp())
        try:
            (d / "1.json").write_text(json.dumps(dict(url="http://a:1/v1", job=1, max_num_seqs=2)))   # 40 GB card
            (d / "2.json").write_text(json.dumps(dict(url="http://b:2/v1", job=2, max_num_seqs=6)))   # 80 GB card
            fake = FakeHTTP(delay=0.02)
            llm = VLLMLLM(endpoints_dir=str(d), client=fake, effort="low")
            rs = gather(*(llm.call(None, "q \\boxed{}", 10) for _ in range(80)))
            per = Counter(r["key"] for r in rs)
            self.assertLessEqual(fake.max_active["http://a:1/v1"], 2)
            self.assertLessEqual(fake.max_active["http://b:2/v1"], 6)
            self.assertGreater(per["j2"], 2 * per["j1"], per)
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_endpoints_dir_join_leave(self):
        d = Path(tempfile.mkdtemp())
        try:
            (d / "111.json").write_text(json.dumps(dict(url="http://a:1/v1", job=111, node="g-10-01", gpu="A100-80GB")))
            fake = FakeHTTP()
            llm = VLLMLLM(endpoints_dir=str(d), client=fake, effort="low", rescan_s=0.0)
            self.assertEqual(llm.keys, ["j111"])
            (d / "222.json").write_text(json.dumps(dict(url="http://b:2/v1", job=222)))
            (d / "333.json").write_text("{half-writ")              # ignored until complete
            gather(*(llm.call(None, "q \\boxed{}", 10) for _ in range(8)))
            self.assertEqual(sorted(llm.keys), ["j111", "j222"])
            (d / "111.json").unlink()
            rs = gather(*(llm.call(None, "q \\boxed{}", 10) for _ in range(4)))
            self.assertTrue(all(r["key"] == "j222" for r in rs))
            self.assertEqual(llm.keys, ["j222"])
            per, tot = llm.pool_stats()
            self.assertIn("j111", per)
        finally:
            shutil.rmtree(d, ignore_errors=True)
        with self.assertRaises(FatalAPIError):
            VLLMLLM(endpoints_dir=str(d), client=FakeHTTP())


class TestRunner(unittest.TestCase):
    @needs_records
    def test_runner_end_to_end(self):
        """A gpt-oss-20b replay job set runs through harness.Runner on the fake pool: the model is in meta exec, in
        every record and call; effort from meta; $0; per-type caps; items served from a dumped cache."""
        from mas.harness import Runner, latest_runs
        from mas import run_vllm
        lib = load_library()
        name = "mock_test_oss"
        caps = {"P": 32000, "A": 32000, "F": 32000, "S": 20000, "C": 20000}
        jobs, meta = Jb.build_source_v2_replay(lib, SRC_M, "medium", caps, 0.25, model="gpt-oss-20b",
                                               contexts=["math:geometry|L5"], n_values=[4])
        self.assertTrue(all(j["run_id"].endswith("/emedium/moss") for j in jobs))
        d, m = Jb.write_jobset(name, jobs[:8], meta, lib, {}, force=True)
        cache = d / "items.jsonl.gz"
        try:
            self.assertEqual(run_vllm.dump_items([name], cache), len({j["item_id"] for j in jobs[:8]}))
            import mas.harness as H
            orig = H.load_item
            run_vllm._patch_items(cache)
            try:
                fake = FakeHTTP()
                llm = VLLMLLM(base_urls=["http://a:1/v1", "http://b:2/v1"], client=fake)
                r = Runner(name, llm, lib, concurrency=4, grade=False)
                asyncio.run(r.run())
            finally:
                H.load_item = orig
            runs = latest_runs(d / "runs.jsonl.gz")
            self.assertEqual(len(runs), 8)
            for x in runs.values():
                self.assertEqual(x["status"], "completed")
                self.assertEqual(x["model"]["model"], "gpt-oss-20b")
                self.assertEqual(x["model"]["effort"], "medium")
                self.assertEqual(x["cost_usd"], 0.0)
                self.assertEqual(x["grade"]["status"], "pending")
                for c in x["calls"]:
                    self.assertEqual(c["model"], "gpt-oss-20b")
                    self.assertEqual(c["effort"], "medium")
                    self.assertEqual(c["max_output_tokens"], caps[c["type"]])
                    self.assertIn(c["key"], ("v0", "v1"))
            self.assertTrue(all(b["reasoning_effort"] == "medium" for _, b, _ in fake.reqs))
        finally:
            shutil.rmtree(d, ignore_errors=True)


METRICS = """# HELP vllm:num_requests_running x
vllm:num_requests_running{engine="0",model_name="gpt-oss-20b"} %d
vllm:num_requests_waiting{engine="0",model_name="gpt-oss-20b"} %d
vllm:kv_cache_usage_perc{engine="0",model_name="gpt-oss-20b"} %.3f
"""


class FakeHTTPMetrics(FakeHTTP):
    def __init__(self, waiting, **kw):
        super().__init__(**kw)
        self.waiting = waiting                 # server url -> waiting count reported by /metrics

    async def get(self, url, headers=None, timeout=None):
        srv = url.rsplit("/metrics", 1)[0] + "/v1"
        return FakeResp(200, None) if False else type("R", (), dict(
            status_code=200, text=METRICS % (10, self.waiting.get(srv, 0), 0.5)))()


class TestLiveRouting(unittest.TestCase):
    def test_parse_metrics(self):
        from mas.llm_local import parse_metrics
        self.assertEqual(parse_metrics(METRICS % (67, 85, 0.995)), dict(running=67.0, waiting=85.0, kv=0.995))
        self.assertIsNone(parse_metrics("# nothing"))

    def test_routes_away_from_queued_server(self):
        urls = ("http://a:1/v1", "http://b:2/v1")
        fake = FakeHTTPMetrics({urls[0]: 85, urls[1]: 0}, delay=0.01)
        llm = VLLMLLM(base_urls=urls, client=fake, effort="medium", metrics_s=0.05, max_waiting=16)

        async def go():
            llm._ensure_poller()
            await asyncio.sleep(0.15)
            rs = await asyncio.gather(*(llm.call(None, "q \\boxed{}", 10) for _ in range(30)))
            await llm.aclose()
            return rs
        rs = asyncio.run(go())
        per = Counter(r["key"] for r in rs)
        self.assertEqual(per.get("v0", 0), 0, per)          # the server with 85 waiting gets nothing
        self.assertEqual(per["v1"], 30)


class TestBackendStamp(unittest.TestCase):
    def test_backend_stamp(self):
        from mas import harness as H, run_vllm
        orig = H.append_runs
        d = Path(tempfile.mkdtemp())
        try:
            run_vllm.stamp_backend("modal", "H100")
            H.append_runs(d / "r.jsonl.gz", [dict(run_id="x", status="completed", calls=[dict(role="A01")])])
            rec = list(H.read_runs(d / "r.jsonl.gz"))[0]
            self.assertEqual(rec["backend"], "modal")
            self.assertEqual(rec["calls"][0]["backend"], "modal")
            self.assertEqual(rec["hardware"], "H100")
        finally:
            H.append_runs = orig
            shutil.rmtree(d, ignore_errors=True)


class TestRerunTrunc(unittest.TestCase):
    @needs_records
    def test_rerun_replaces_truncated_keeps_original(self):
        from mas.harness import Runner, latest_runs, read_runs
        from mas import rerun_trunc
        lib = load_library()
        name = "mock_test_oss_rerun"
        jobs, meta = Jb.build_sa(lib, [SRC_M], ("medium",), 2, 32000, model="gpt-oss-20b",
                                 contexts=["math:geometry|L5"])
        d, m = Jb.write_jobset(name, jobs[:6], meta, lib, {}, force=True)
        meta = json.loads((d / "meta.json").read_text())
        meta["exec"]["effort"] = "medium"
        (d / "meta.json").write_text(json.dumps(meta))
        try:
            urls = ["http://a:1/v1"]
            r = Runner(name, VLLMLLM(base_urls=urls, client=FakeHTTP(mode={urls[0]: "trunc"})), lib, concurrency=3,
                       grade=False)
            asyncio.run(r.run())
            self.assertEqual(len(rerun_trunc.truncated_runs(name)), 6)
            st = asyncio.run(rerun_trunc.rerun(name, VLLMLLM(base_urls=urls, client=FakeHTTP()), 64000,
                                               {"P": 64000, "A": 64000, "F": 64000, "S": 40000, "C": 40000}))
            self.assertEqual(st["still_trunc"], 0)
            last = latest_runs(d / "runs.jsonl.gz")
            self.assertEqual(len(last), 6)
            for x in last.values():
                self.assertFalse(x["final"]["truncated"])
                self.assertEqual(x["job"]["max_out"], 64000)
                self.assertEqual(x["rerun"]["orig_max_out"], 32000)
                self.assertEqual(x["calls"][0]["max_output_tokens"], 64000)
                self.assertEqual(x["model"]["model"], "gpt-oss-20b")
            self.assertEqual(sum(1 for _ in read_runs(d / "runs.jsonl.gz")), 12)      # originals kept in the log
            self.assertEqual(rerun_trunc.truncated_runs(name), [])
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_runs_in_flight_follow_the_target_file(self):
        from mas.rerun_trunc import LiveLimit
        tmp = Path(tempfile.mkdtemp())
        f = tmp / "concurrency.target"

        async def go():
            lim, seen, gate = LiveLimit(1, f, every=0.01), [], asyncio.Event()

            async def one():
                async with lim:
                    seen.append(lim.busy)
                    await gate.wait()

            tasks = [asyncio.create_task(one()) for _ in range(6)]
            follow = asyncio.create_task(lim.follow())
            busy = []
            for target in (None, "4\n", "2"):                 # no file: the starting value; raised; lowered
                if target:
                    f.write_text(target)
                await asyncio.sleep(0.2)
                busy.append(lim.busy)
            gate.set()
            await asyncio.gather(*tasks)
            follow.cancel()
            return busy, max(seen), len(seen), lim.n, lim.busy
        try:
            self.assertEqual(asyncio.run(go()), ([1, 4, 4], 4, 6, 2, 0))      # a lower target stops nothing in flight
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()


class TestModalEndpoints(unittest.TestCase):
    """HTTPS endpoints from .env (Modal): key only in the request header, budget guard gates new requests."""

    def setUp(self):
        import os
        from mas.modal_oss import guard as G
        self.G, self.os = G, os
        self.tmp = Path(tempfile.mkdtemp())
        self._orig_state = G.STATE
        G.STATE = self.tmp / "budget.json"
        os.environ["T_MODAL_URL"], os.environ["T_MODAL_KEY"] = "https://endpoint.example", "sekret-test-key"

    def tearDown(self):
        self.G.STATE = self._orig_state
        for k in ("T_MODAL_URL", "T_MODAL_KEY"):
            self.os.environ.pop(k, None)
        shutil.rmtree(self.tmp)

    def _llm(self, http):
        return VLLMLLM(env_endpoints=["T_MODAL_URL:T_MODAL_KEY:H100"], client=http, per_server=8)

    def _state(self, **kw):
        import time
        st = dict(t=time.time(), usd_est=1.0, soft_usd=25.0, over_soft=False)
        st.update(kw)
        (self.G.STATE).write_text(json.dumps(st))

    def test_key_in_header_not_info(self):
        from unittest import mock
        self._state()
        http = FakeHTTP()
        llm = self._llm(http)
        s = next(iter(llm.servers.values()))
        self.assertEqual(s.url, "https://endpoint.example/v1")
        self.assertNotIn("sekret-test-key", json.dumps(s.info))
        self.assertEqual(s.info["hardware"], "H100")
        with mock.patch("mas.modal_oss.guard.STATE", self.G.STATE):
            rec = asyncio.run(llm.call("sys", "user", 100, effort="high"))
        self.assertEqual(rec["status"], "completed")
        self.assertEqual(http.reqs[0][2]["Authorization"], "Bearer sekret-test-key")

    def test_guard_blocks_new_requests(self):
        from unittest import mock
        for kw in (dict(over_soft=True, usd_est=25.1), dict(t=0.0)):
            self._state(**kw)
            http = FakeHTTP()
            llm = self._llm(http)
            with mock.patch("mas.modal_oss.guard.STATE", self.G.STATE):
                with self.assertRaises(FatalAPIError):
                    asyncio.run(llm.call("sys", "user", 100, effort="high"))
            self.assertEqual(http.reqs, [])


class TestClampContext(unittest.TestCase):
    """clamp_context: a cap above max-model-len minus the prompt is lowered from vLLM's own 400, once."""

    MSG = ("This model's maximum context length is 131072 tokens. However, you requested 120000 output tokens and your "
           "prompt contains 30000 input tokens, for a total of 150000 tokens. Please reduce the length of the input "
           "prompt or the number of requested output tokens.")

    def test_parse(self):
        from mas.llm_local import _clamped_cap
        self.assertEqual(_clamped_cap(self.MSG, 120000), 131072 - 30000 - 64)
        self.assertIsNone(_clamped_cap(self.MSG, 50000))
        self.assertIsNone(_clamped_cap("other error", 120000))

    def test_retry_once_with_clamped_cap(self):
        msg = self.MSG

        class H(FakeHTTP):
            async def post(self, url, json=None, headers=None):
                self.reqs.append((url, json, headers))
                if json["max_tokens"] > 131072 - 30000:
                    return FakeResp(400, {"error": {"message": msg}})
                return FakeResp(200, chat_body("ok"))

        for clamp, want in ((True, "completed"), (False, "api_error")):
            http = H()
            llm = VLLMLLM(base_urls=["http://a:1/v1"], client=http, dynamic=False, clamp_context=clamp)
            rec = asyncio.run(llm.call("sys", "user", 120000, effort="high"))
            self.assertEqual(rec["status"], want)
            if clamp:
                self.assertEqual(rec["cap_clamped"], dict(requested=120000, used=131072 - 30000 - 64))
                self.assertEqual(len(http.reqs), 2)
            else:
                self.assertEqual(len(http.reqs), 1)
