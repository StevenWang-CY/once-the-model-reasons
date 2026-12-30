"""Models and builders: --model support, v2 replay builder, SA builder, node aliases
(homogeneous MAS) and the role-set builder. No network: the OpenAI client is a fake, the worker is MockLLM.
Run from the repository root:  python -m unittest mas.tests.test_models_and_builders -v
"""
import asyncio
import json
import shutil
import unittest
from collections import Counter

from mas import config as C
from mas import jobs as Jb
from mas.executor import rebuild_user, run_graph
from mas.graphs import Graph, g0, validate
from mas.llm import MockLLM, OpenAILLM, RateLimiter, cost_of
from mas.roles import base_role, load_library, make_aliases, sha
from mas.tasks import load_item
from mas.tests import needs_records

SRC = {"M": "srcM_pilot_v2_low", "C": "srcC_pilot_v2_low"}


def _src_meta(js):
    return json.loads((C.OUT / js / "meta.json").read_text())


class TestAliases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = load_library()
        cls.F = cls.lib.finalizer

    def test_lookup(self):
        lib = self.lib
        self.assertEqual(lib.file_sha, C.FROZEN_LIBRARY_SHA)              # frozen file untouched
        self.assertEqual(base_role("A05#3"), "A05")
        self.assertEqual(base_role("A05"), "A05")
        self.assertEqual(lib.type["A05#2"], "P")
        self.assertIn("A05#2", lib.by_id)
        self.assertNotIn("A99#1", lib.by_id)
        self.assertNotIn("A05#0", lib.by_id)
        self.assertNotIn("A05#x", lib.by_id)
        self.assertEqual(lib.name("A05#4"), lib.name("A05"))
        self.assertEqual(lib.system_prompt("A05#2", "math"), lib.system_prompt("A05", "math"))
        self.assertEqual(lib.max_out("A05#1"), lib.max_out("A05"))
        self.assertEqual(lib.base("A05#1"), "A05")
        self.assertEqual(len(lib.ids), 14)                                 # no alias leaks into the library
        self.assertEqual(lib.sort(["A05#2", "A14", "A05#1", "A01"]), ["A01", "A05#1", "A05#2", "A14"])

    def test_validate_and_g0(self):
        F = self.F
        V = make_aliases("A05", 3) + [F]
        g = g0(V, self.lib)
        self.assertEqual(list(g.edges), [("A05#1", "A05#2"), ("A05#2", "A05#3"), ("A05#3", F)])
        self.assertEqual(validate(g, F, self.lib), [])
        star = Graph(V, [(w, F) for w in V[:-1]])
        self.assertEqual(validate(star, F, self.lib), [])
        bad = Graph(["A05#1", "A14#1", F], [("A05#1", "A14#1"), ("A14#1", F)])
        self.assertTrue(any("Finalizer aliases" in e for e in validate(bad, F, self.lib)))
        self.assertTrue(any("unknown" in e for e in validate(Graph(["A99#1", F], [("A99#1", F)]), F, self.lib)))
        # aliases are distinct nodes: the hash differs from any plain-role graph
        self.assertNotEqual(g.hash, g0(["A05", "A06", "A07", F], self.lib).hash)

    @needs_records
    def test_run_graph_homogeneous(self):
        lib = self.lib
        item = load_item("math", Jb._src_groups(lib, SRC["M"])[0]["questions"][0])
        V = make_aliases("A05", 3) + [self.F]
        g = Graph(V, [("A05#1", "A05#3"), ("A05#2", "A05#3"), ("A05#3", self.F), ("A05#1", self.F)])
        rec = asyncio.run(run_graph(dict(graph=g.to_dict()), item, lib, MockLLM(RateLimiter(ramp_start=10 ** 9)),
                                    None, log_full=True))
        self.assertEqual(rec["status"], "completed")
        roles = [c["role"] for c in rec["calls"]]
        self.assertEqual(sorted(roles), sorted(V))
        self.assertEqual({c["role_base"] for c in rec["calls"] if c["role"] != self.F}, {"A05"})
        self.assertEqual(len({c["system_sha"] for c in rec["calls"] if c["role"] != self.F}), 1)
        fin = [c for c in rec["calls"] if c["role"] == self.F][0]
        self.assertEqual(fin["preds"], ["A05#1", "A05#3"])
        self.assertEqual(fin["max_output_tokens"], 3000)
        for k, c in enumerate(rec["calls"]):
            self.assertEqual(sha(rebuild_user(rec, item, lib, k)), c["user_sha"])

    def test_run_id_by_alias(self):
        V = make_aliases("A05", 3) + [self.F]
        a = Jb._job(purpose="roles", method="chain", mode="src", fold="M", n=4, seed=1, benchmark="math",
                    item_id="x", graph=g0(V, self.lib).to_dict())
        b = Jb._job(purpose="roles", method="chain", mode="src", fold="M", n=4, seed=1, benchmark="math",
                    item_id="x", graph=g0(["A05", "A06", "A07", self.F], self.lib).to_dict())
        self.assertNotEqual(a["run_id"], b["run_id"])


class TestModel(unittest.TestCase):
    def test_prices_and_efforts(self):
        u = dict(input_tokens=1000, output_tokens=2000, input_tokens_details=dict(cached_tokens=400))
        self.assertAlmostEqual(cost_of(u), 600 * 0.05e-6 + 400 * 0.005e-6 + 2000 * 0.40e-6)
        self.assertAlmostEqual(cost_of(u, "gpt-6-luna"), 600 * 0.10e-6 + 400 * 0.01e-6 + 2000 * 0.50e-6)
        self.assertAlmostEqual(cost_of(u, "gpt-4.1-nano"), 600 * 0.10e-6 + 400 * 0.025e-6 + 2000 * 0.40e-6)
        C.check_effort("gpt-6-luna", "none")
        C.check_effort("gpt-5-nano-2025-08-07", "minimal")
        C.check_effort("gpt-4.1-nano", None)
        with self.assertRaises(ValueError):
            C.check_effort("gpt-5-nano-2025-08-07", "none")
        with self.assertRaises(ValueError):
            C.check_effort("gpt-6-luna", "minimal")
        with self.assertRaises(ValueError):
            C.check_effort("gpt-4.1-nano", "low")
        with self.assertRaises(ValueError):
            cost_of(u, "no-such-model")

    def test_openai_payload_fake_client(self):
        """The real client code path with a fake transport: luna + effort none, 4.1-nano without reasoning."""
        sent = []

        class _Usage:
            def __init__(self, d):
                self.d = d

            def model_dump(self):
                return self.d

        class _Resp:
            status, output_text, id, incomplete_details = "completed", "\\boxed{1}", "r1", None
            usage = _Usage(dict(input_tokens=100, output_tokens=50, input_tokens_details=dict(cached_tokens=0)))

        class _Raw:
            headers = {"x-ratelimit-limit-tokens": "500000", "x-ratelimit-remaining-tokens": "499000",
                       "x-ratelimit-limit-requests": "5000", "x-ratelimit-remaining-requests": "4999"}

            def parse(self):
                return _Resp()

        class _WR:
            async def create(self, **kw):
                sent.append(kw)
                return _Raw()

        class _Responses:
            with_raw_response = _WR()

        class _Client:
            responses = _Responses()

        llm = OpenAILLM(model="gpt-6-luna", effort="none", client=_Client(), charge_mode="lean")
        r = asyncio.run(llm.call("sys", "user", 1000))
        self.assertEqual(sent[-1]["model"], "gpt-6-luna")
        self.assertEqual(sent[-1]["reasoning"], {"effort": "none"})
        self.assertEqual(sent[-1]["service_tier"], "default")
        self.assertEqual(r["model"], "gpt-6-luna")
        self.assertAlmostEqual(r["cost_usd"], 100 * 0.10e-6 + 50 * 0.50e-6)
        self.assertEqual(llm.limiter.tpm_full, 500_000 * C.SAFETY)          # luna default limits
        # a second model in the same process gets its own limiter state
        asyncio.run(llm.call(None, "user", 1000, model="gpt-4.1-nano"))
        self.assertNotIn("reasoning", sent[-1])
        self.assertNotIn("instructions", sent[-1])
        L1, L2 = llm.limiters[("gpt-6-luna", "k1")], llm.limiters[("gpt-4.1-nano", "k1")]
        self.assertEqual(set(llm.limiters), {("gpt-6-luna", "k1"), ("gpt-4.1-nano", "k1")})
        self.assertIsNot(L1, L2)
        self.assertIn("gpt-4.1-nano", llm.headers_by_model)
        L2.on_429()
        self.assertLess(L2.penalty, 1.0)
        self.assertEqual(L1.penalty, 1.0)

    @needs_records
    def test_mock_harness_luna(self):
        """A luna job set (effort none) runs end to end on the mock: model in meta exec, in every run record and
        call, luna prices; a client for another model is refused."""
        from mas.harness import Runner, latest_runs
        lib = load_library()
        name = "mock_test_luna"
        jobs, meta = Jb.build_source_v2_replay(lib, SRC["M"], "none", {"P": 6000, "A": 6000, "F": 6000, "S": 4000,
                                                                         "C": 4000}, 0.25, model="gpt-6-luna",
                                               contexts=["math:geometry|L5"], n_values=[4])
        self.assertEqual(meta["exec"]["model"], "gpt-6-luna")
        self.assertTrue(all(j["run_id"].endswith("/enone/mluna") for j in jobs))
        d, m = Jb.write_jobset(name, jobs[:12], meta, lib, {}, force=True)
        try:
            self.assertEqual(json.loads((d / "meta.json").read_text())["exec"]["effort"], "none")
            llm = MockLLM(RateLimiter(ramp_start=10 ** 9), model="gpt-6-luna")
            r = Runner(name, llm, lib, concurrency=4, grade_workers=1)
            asyncio.run(r.run())
            runs = latest_runs(d / "runs.jsonl.gz")
            self.assertEqual(len(runs), 12)
            for x in runs.values():
                self.assertEqual(x["model"]["model"], "gpt-6-luna")
                self.assertEqual(x["model"]["effort"], "none")
                for c in x["calls"]:
                    self.assertEqual(c["model"], "gpt-6-luna")
                    self.assertEqual(c["effort"], "none")
                    self.assertAlmostEqual(c["cost_usd"], cost_of(c["usage"], "gpt-6-luna"))
            with self.assertRaises(SystemExit):
                asyncio.run(Runner(name, MockLLM(RateLimiter(ramp_start=10 ** 9)), lib).run())
        finally:
            shutil.rmtree(d, ignore_errors=True)

    @needs_records
    def test_builders_reject_bad_effort(self):
        lib = load_library()
        with self.assertRaises(ValueError):
            Jb.build_source_v2_replay(lib, SRC["M"], "none", None, 0.25, contexts=["math:geometry|L5"])
        with self.assertRaises(ValueError):
            Jb.build_sa(lib, [SRC["M"]], ("minimal",), 1, 1000, model="gpt-6-luna", contexts=["math:geometry|L5"])


class TestKeyPool(unittest.TestCase):
    """two API keys, round-robin per call, one limiter per key, per-key back-off, per-key spend."""

    @needs_records
    def test_balance_and_backoff(self):
        lib = load_library()
        llm = MockLLM(RateLimiter(tpm=4_400_000, ramp_start=1_700_000), keys=["k1", "k2"])
        self.assertIsNot(llm.limiters[(llm.model, "k1")], llm.limiters[(llm.model, "k2")])
        self.assertEqual(llm.limiters[(llm.model, "k2")].tpm_full, llm.limiters[(llm.model, "k1")].tpm_full)

        async def many():
            return await asyncio.gather(*(llm.call("s", f"u{i}", 100) for i in range(200)))
        rs = asyncio.run(many())
        c = Counter(r["key"] for r in rs)
        self.assertEqual(c, Counter({"k1": 100, "k2": 100}))
        self.assertTrue(all(r["status"] == "completed" for r in rs))
        # per-key back-off: k2 always 429 -> only k2's limiter is penalised; retries move to k1 and succeed
        llm2 = MockLLM(RateLimiter(ramp_start=10 ** 9), keys=["k1", "k2"], fail_keys=["k2"], latency=(0, 0.001))
        asyncio.run(llm2.call("s", "u", 100))                   # call 1 -> k1
        r = asyncio.run(llm2.call("s", "u", 100))               # call 2 -> k2 (429) -> retry on k1
        self.assertEqual(r["status"], "completed")
        self.assertEqual(r["key"], "k1")
        self.assertEqual(r["attempts"], 2)
        self.assertLess(llm2.limiters[(llm2.model, "k2")].penalty, 1.0)
        self.assertEqual(llm2.limiters[(llm2.model, "k1")].penalty, 1.0)
        self.assertEqual(llm2.n_429_by_key["k2"], 1)
        self.assertEqual(llm2.n_429_by_key["k1"], 0)
        per, tot = llm2.pool_stats()
        self.assertEqual(set(per), {"k1", "k2"})
        self.assertEqual(per["k2"]["n429"], 1)
        # a run records the alias per call and the cost per key
        item = load_item("math", Jb._src_groups(lib, SRC["M"])[0]["questions"][0])
        V = make_aliases("A05", 3) + [lib.finalizer]
        rec = asyncio.run(run_graph(dict(graph=g0(V, lib).to_dict()), item, lib, llm, None))
        self.assertEqual({c["key"] for c in rec["calls"]}, {"k1", "k2"})
        self.assertAlmostEqual(sum(rec["cost_by_key"].values()), rec["cost_usd"], places=6)

    def test_real_client_pool_fake_transport(self):
        """The OpenAI client path with two aliases and injected fake clients: alternating keys, no key values."""
        used = []

        class _U:
            def model_dump(self):
                return dict(input_tokens=10, output_tokens=5)

        class _Resp:
            status, output_text, id, incomplete_details, usage = "completed", "x", "r", None, _U()

        class _Raw:
            headers = {"openai-organization": "org-x"}

            def parse(self):
                return _Resp()

        class _WR:
            def __init__(self, tag):
                self.tag = tag

            async def create(self, **kw):
                used.append(self.tag)
                return _Raw()

        class _Cl:
            def __init__(self, tag):
                self.responses = type("R", (), {"with_raw_response": _WR(tag)})()

        llm = OpenAILLM(client=_Cl("a"), keys=["k1", "k2"], charge_mode="lean")
        llm.clients["k2"] = _Cl("b")
        rs = _gather(llm, 6)
        self.assertEqual(Counter(used), Counter({"a": 3, "b": 3}))
        self.assertEqual(Counter(r["key"] for r in rs), Counter({"k1": 3, "k2": 3}))
        self.assertEqual(llm.org_by_key["k1"], llm.org_by_key["k2"])        # hashed org id only
        self.assertEqual(len(llm.org_by_key["k1"]), 9)                  # org4/proj4 hashes

    def test_spend_by_key(self):
        from mas.harness import SpendTracker
        import tempfile
        from pathlib import Path
        d = Path(tempfile.mkdtemp())
        t = SpendTracker("mock_x")
        t.state_path, t.report_path, t.every = d / "s.json", d / "r.md", 1.0
        (d / "s.json").write_text(json.dumps(dict(total_usd=0.9, next_report_usd=1.0, n_reports=0)))
        t.add(0.3, {"k1": 0.1, "k2": 0.2})
        st = t.flush(lambda: dict(runs_done=1, remaining=0, calls=1, in_tok=1, out_tok=1, trunc_rate=0, infra_runs=0,
                                  n429=0, n5xx=0, runs_per_min=1, actual_tpm=1, charged_tpm=1, cap_tpm=1, eta_min=0),
                     force=True)
        self.assertAlmostEqual(st["total_usd"], 1.2)
        self.assertAlmostEqual(st["by_key"]["k1"], 1.0)                        # pre-pool spend counted as k1
        self.assertAlmostEqual(st["by_key"]["k2"], 0.2)
        self.assertIn("by API key", (d / "r.md").read_text())
        shutil.rmtree(d, ignore_errors=True)


def _gather(llm, n):
    async def go():
        return await asyncio.gather(*(llm.call("s", "u", 50) for _ in range(n)))
    return asyncio.run(go())


@needs_records
class TestQA(unittest.TestCase):
    """Fold Q: the single-agent QA prompt, answer-EM grading, plurality CoT-SC, v2-style QA builder."""

    @classmethod
    def setUpClass(cls):
        from mas.tasks import pool_items
        cls.lib = load_library()
        cls.hp = load_item("hotpotqa", pool_items("hotpotqa", "qa_reserve_label", t_context="bridge")[0])
        cls.mu = load_item("musique", pool_items("musique", "qa_reserve_label", t_context="3hop")[0])

    def test_prescreen_prompt(self):
        from mas.executor import prescreen_prompt
        for it in (self.hp, self.mu):
            want = prescreen_prompt(it)
            self.assertTrue(it["qa_paragraphs"][0].startswith("Title: "))
            self.assertIn("Answer: <answer>", want)

    def test_numbered_variant(self):
        from mas.executor import prescreen_prompt
        for it in (self.hp, self.mu):
            a, b = prescreen_prompt(it), prescreen_prompt(it, "prescreen_numbered")
            head = a[:a.index("Answer: <answer>")]
            self.assertTrue(b.startswith(head))                         # same instruction
            self.assertIn(it["qa_numbered"], b)
            self.assertIn(it["qa_numbered"], it["task_text"])           # same context block as the MAS nodes
            self.assertTrue(it["qa_numbered"].startswith("P1 Title: "))
            self.assertTrue(b.endswith("Question: " + it["qa_question"]))

    def test_answer_em_grading(self):
        from mas.grading import grade_record_payload, qa_metric_for
        self.assertEqual(qa_metric_for(dict(fold="Q")), "answer_em")
        self.assertIsNone(qa_metric_for(dict(fold="M")))
        gold = self.hp["grader_item"]["answer"]
        base = dict(bench="hotpotqa", grader_item=self.hp["grader_item"], truncated=False,
                    qa_titles=self.hp["qa_titles"], mode="lenient", qa_metric="answer_em")
        g = grade_record_payload(dict(base, final_text=f"reasoning\nAnswer: The {gold}"))   # no Supporting line
        self.assertEqual((g["score"], g["status"]), (1.0, "ok"))
        self.assertEqual(g["details"]["answer_f1"], 1.0)
        g = grade_record_payload(dict(base, final_text="Answer: zzzz qqqq\nSupporting: P1.S1"))
        self.assertEqual((g["score"], g["status"], g["failure_type"]), (0.0, "ok", "wrong_answer"))
        g = grade_record_payload(dict(base, final_text="no answer line here"))
        self.assertEqual((g["score"], g["status"]), (0.0, "model_failure"))
        gi = self.mu["grader_item"]
        mb = dict(base, bench="musique", grader_item=dict(gi, answer_aliases=["Alias Name"]), qa_titles=self.mu["qa_titles"])
        self.assertEqual(grade_record_payload(dict(mb, final_text="Answer: alias name."))["score"], 1.0)
        partial = gi["answer"].split()[0] + " extra words here"
        g = grade_record_payload(dict(mb, final_text="Answer: " + partial))
        self.assertLess(g["score"], 1.0)
        # without qa_metric the formal metric is unchanged (HotpotQA joint F1 needs supporting facts)
        g = grade_record_payload(dict(base, qa_metric=None, final_text=f"Answer: {gold}"))
        self.assertEqual(g["status"], "model_failure")

    def test_qa_builder_and_mock_run(self):
        from mas.harness import Runner, latest_runs
        jobs, meta = Jb.build_source_v2(self.lib, "Q", ["hotpotqa:bridge", "musique:3hop+4hop"], (4,), 8, 32, 0.5,
                                        pool="qa_reserve_label", effort="minimal")
        g = {x["t_context"]: x for x in meta["groups"]}
        self.assertEqual(len(g["bridge"]["questions"]), 32)
        qs = g["3hop+4hop"]["questions"]
        self.assertEqual(len(qs), 32)
        self.assertEqual(sum(q.split("/")[-1].startswith("3hop") for q in qs), 16)
        self.assertTrue(all(j["fold"] == "Q" for j in jobs))
        name = "mock_test_qa"
        d, _ = Jb.write_jobset(name, jobs[:10], meta, self.lib, {}, force=True)
        try:
            r = Runner(name, MockLLM(RateLimiter(ramp_start=10 ** 9)), self.lib, concurrency=4, grade_workers=1)
            asyncio.run(r.run())
            runs = latest_runs(d / "runs.jsonl.gz")
            self.assertEqual(len(runs), 10)
            for x in runs.values():
                self.assertEqual(x["grade"].get("qa_metric"), "answer_em")
                self.assertIn(x["grade"]["score"], (0.0, 1.0))
        finally:
            shutil.rmtree(d, ignore_errors=True)


@needs_records
class TestReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = load_library()

    def test_replay_copies_v2(self):
        for fold, js in SRC.items():
            src = _src_meta(js)
            jobs, meta = Jb.build_source_v2_replay(self.lib, js, "minimal", None, 0.5)
            self.assertEqual(len({j["run_id"] for j in jobs}), len(jobs))
            self.assertEqual([g["group_id"] for g in meta["groups"]], [g["group_id"] for g in src["groups"]])
            r1 = [j for j in jobs if j["repeat"] == 1]
            self.assertEqual(len(r1), sum(len(g["graphs"]) * len(g["questions"]) for g in src["groups"]))
            frac = (len(jobs) - len(r1)) / len(r1)
            self.assertTrue(0.45 < frac < 0.55, frac)
            for g in src["groups"]:
                gj = [j for j in r1 if j["group_id"] == g["group_id"]]
                self.assertEqual({j["item_id"] for j in gj}, set(g["questions"]))
                self.assertEqual({j["graph"]["hash"] for j in gj}, {x["hash"] for x in g["graphs"]})
                self.assertTrue(all(j["V"] == g["V"] and j["effort"] == "minimal" for j in gj))
            # the v2 r=2 pairs (0.25) are a subset of the replay's r=2 pairs (0.5): same hash
            v2 = [json.loads(x) for x in (C.OUT / js / "jobs.jsonl").read_text().splitlines()]
            p_v2 = {(j["graph"]["hash"], j["item_id"]) for j in v2 if j["repeat"] == 2}
            p_new = {(j["graph"]["hash"], j["item_id"]) for j in jobs if j["repeat"] == 2}
            self.assertTrue(p_v2 <= p_new)
            self.assertEqual(meta["exec"], {"effort": "minimal", "model": C.MODEL})

    def test_replay_subset(self):
        jobs, meta = Jb.build_source_v2_replay(self.lib, SRC["C"], "low", None, 0.25,
                                               contexts=["codeforces:dp|high", "math|low"], n_values=[4])
        self.assertEqual(sorted(g["group_id"] for g in meta["groups"]),
                         ["C|codeforces|dp|high|n4|g0", "C|codeforces|math|low|n4|g0"])
        self.assertTrue(all(j["n"] == 4 for j in jobs))
        self.assertTrue(all(j["run_id"].endswith("/elow") for j in jobs))


@needs_records
class TestRoles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = load_library()
        cls.built = {f: Jb.build_roles(cls.lib, js, "minimal", None, 0.25, topology_jobset=f"srcT_min_{f}")
                     for f, js in SRC.items()}

    def test_role_sets(self):
        lib = self.lib
        for fold, (jobs, meta) in self.built.items():
            self.assertEqual(meta["role_seed"], 20261007)
            src = {g["group_id"]: g for g in _src_meta(SRC[fold])["groups"]}
            for g in meta["groups"]:
                sets = g["role_sets"]
                self.assertEqual(list(sets), ["V2", "H-A05", "R1", "R2", "R3", "R4"])
                self.assertEqual(sets["V2"], src[g["group_id"]]["V"])
                n = g["n"]
                self.assertEqual(sets["H-A05"], [f"A05#{k}" for k in range(1, n)] + [lib.finalizer])
                self.assertEqual(len({tuple(sorted(v)) for v in sets.values()}), 6)
                for k in ("R1", "R2", "R3", "R4"):
                    V = sets[k]
                    self.assertEqual(len(V), n)
                    self.assertEqual(V[-1], lib.finalizer)
                    self.assertTrue(lib.n48_ok(V[:-1], n))
                # deterministic under the fixed seed
                again, _ = Jb.role_sets_for_group(lib, dict(src[g["group_id"]], fold=fold))
                self.assertEqual(again, sets)

    def test_jobs_and_reuse(self):
        lib = self.lib
        for fold, (jobs, meta) in self.built.items():
            src = {g["group_id"]: g for g in _src_meta(SRC[fold])["groups"]}
            self.assertEqual(len({j["run_id"] for j in jobs}), len(jobs))
            r1 = [j for j in jobs if j["repeat"] == 1]
            n_star_here = 0
            for g in meta["groups"]:
                s = src[g["group_id"]]
                fams = {x["family"]: x for x in s["graphs"]}
                star_v2 = Graph(s["V"], [(w, lib.finalizer) for w in s["V"][:-1]])
                self.assertEqual(g["reuse"]["V2/chain"]["graph_hash"], fams["G0"]["hash"])
                self.assertEqual(g["reuse"]["V2/chain"]["jobset"], f"srcT_min_{fold}")
                if fams["parallel"]["hash"] == star_v2.hash:
                    self.assertEqual(g["reuse"]["V2/star"]["jobset"], f"srcT_min_{fold}")
                else:
                    self.assertTrue(g["reuse"]["V2/star"]["run_here"])
                    n_star_here += 1
                gj = [j for j in r1 if j["group_id"] == g["group_id"]]
                c = Counter((j["role_set"], j["shape"]) for j in gj)
                expect = {(k, sh) for k in ("H-A05", "R1", "R2", "R3", "R4") for sh in ("chain", "star")}
                if g["reuse"]["V2/star"].get("run_here"):
                    expect.add(("V2", "star"))
                self.assertEqual(set(c), expect)
                self.assertEqual(set(c.values()), {len(s["questions"])})
                self.assertEqual({j["item_id"] for j in gj}, set(s["questions"]))
                for j in gj[:40]:
                    gr = Graph.from_dict(j["graph"])
                    self.assertEqual(validate(gr, lib.finalizer, lib), [])
                    self.assertEqual(sorted(gr.nodes), sorted(j["V"]))
                    if j["shape"] == "chain":
                        self.assertEqual(gr.hash, g0(j["V"], lib).hash)
                    else:
                        self.assertEqual(len(gr.edges), j["n"] - 1)
            self.assertGreater(n_star_here, 0)
            frac = (len(jobs) - len(r1)) / len(r1)
            self.assertTrue(0.2 < frac < 0.3, frac)


@needs_records
class TestSA(unittest.TestCase):
    def test_build_sa_and_reuse(self):
        lib = load_library()
        jobs, meta = Jb.build_sa(lib, [SRC["M"], SRC["C"]], ("minimal", "low"), 3, 16000)
        self.assertEqual(len(meta["contexts"]), 17)
        nq = sum(len(c["questions"]) for c in meta["contexts"].values())
        self.assertEqual(len(jobs), nq * 2 * 3)
        self.assertEqual(len({j["run_id"] for j in jobs}), len(jobs))
        for spec, c in meta["contexts"].items():
            self.assertEqual(len(c["v2_groups"]), 2)                       # n=4 and n=7 share the questions
        # reuse: copy matching single-agent runs from a (mock) source job set
        name, srcname = "mock_test_sa", "mock_test_sa_src"
        sub = [j for j in jobs if j["benchmark"] == "math"][:5]
        d, _ = Jb.write_jobset(name, sub, dict(meta), lib, {}, force=True)
        s = C.OUT / srcname
        s.mkdir(parents=True, exist_ok=True)
        try:
            from mas.harness import append_runs, latest_runs
            old = [dict(run_id=f"old/{k}", status="completed", cost_usd=0.001, n_calls=1,
                        job=dict(single=True, benchmark=j["benchmark"], item_id=j["item_id"], effort=j["effort"],
                                 repeat=j["repeat"], max_out=16000, prompt_version="prescreen", purpose="effort"),
                        grade=dict(status="ok", score=1.0)) for k, j in enumerate(sub[:3])]
            old.append(dict(old[0], run_id="old/x", job=dict(old[0]["job"], max_out=8000)))   # different cap: no
            append_runs(s / "runs.jsonl.gz", old)
            self.assertEqual(Jb.import_sa_reuse(name, srcname), 3)
            self.assertEqual(Jb.import_sa_reuse(name, srcname), 0)              # idempotent
            runs = latest_runs(d / "runs.jsonl.gz")
            self.assertEqual(set(runs), {j["run_id"] for j in sub[:3]})
            for r in runs.values():
                self.assertEqual(r["reused_from"]["jobset"], srcname)
                self.assertEqual(r["job"]["purpose"], "sa")
            self.assertEqual(json.loads((d / "meta.json").read_text())["reused"][srcname]["runs"], 3)
        finally:
            shutil.rmtree(d, ignore_errors=True)
            shutil.rmtree(s, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()


class TestDeadKey(unittest.TestCase):
    def test_401_drops_key(self):
        import openai

        class _Resp401:
            status_code = 401
            headers = {}
            request = None

        class _WR:
            def __init__(self, tag, used):
                self.tag, self.used = tag, used

            async def create(self, **kw):
                self.used.append(self.tag)
                if self.tag == "dead":
                    try:
                        import httpx
                    except ImportError:
                        import httpx2 as httpx
                    raise openai.AuthenticationError("Your API key has been invalidated.",
                                                     response=httpx.Response(401, request=httpx.Request("POST", "http://x")),
                                                     body=None)

                class _U:
                    def model_dump(self):
                        return dict(input_tokens=1, output_tokens=1)

                class _R:
                    status, output_text, id, incomplete_details, usage = "completed", "x", "r", None, _U()

                class _Raw:
                    headers = {}

                    def parse(self):
                        return _R()
                return _Raw()

        used = []

        def cl(tag):
            return type("Cl", (), {"responses": type("R", (), {"with_raw_response": _WR(tag, used)})()})()
        llm = OpenAILLM(client=cl("dead"), keys=["k1", "k2"], charge_mode="lean")
        llm.clients["k2"] = cl("ok")
        rs = _gather(llm, 4)
        self.assertTrue(all(r["status"] == "completed" and r["key"] == "k2" for r in rs))
        self.assertEqual(used.count("dead"), 1)                  # the dead key is tried once, then dropped
        self.assertEqual(llm.dead_keys, {"k1"})
