"""Job builders, grading bridge, executor + harness dry run with the mock LLM (no network).
Run from the repository root:  python -m pytest mas/tests/test_pipeline.py -q
The tests that write job sets use outputs/mas_runs/mock_test_* (deleted at the end).
"""
import asyncio
import json
import shutil
import unittest
from collections import Counter

from mas import config as C
from mas import jobs as Jb
from mas.executor import rebuild_user, run_graph
from mas.grading import hotpot_convert, musique_support
from mas.graphs import Graph, validate
from mas.llm import MockLLM, RateLimiter
from mas.roles import load_library, sha
from mas.tasks import load_item, pool_items
from mas.tests import needs_records


class TestJobs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = load_library()

    def test_groups_questions_and_r2(self):
        ctxs = ["math:geometry|L5", "omni_math:Algebra|high"]
        jobs, meta = Jb.build_source_v2(self.lib, "M", ctxs, (4, 7), 8, 32, 0.25)
        again, _ = Jb.build_source_v2(self.lib, "M", ctxs, (4, 7), 8, 32, 0.25)
        self.assertEqual([j["run_id"] for j in jobs], [j["run_id"] for j in again])     # deterministic
        self.assertEqual(len({j["run_id"] for j in jobs}), len(jobs))
        r1 = [j for j in jobs if j["repeat"] == 1]
        self.assertEqual(len(r1), 2 * 2 * 8 * 32)                                       # contexts x n x graphs x questions
        frac = (len(jobs) - len(r1)) / len(r1)
        self.assertTrue(0.2 < frac < 0.3, frac)
        self.assertEqual(meta["question_shortfall"], {})
        by_ctx = {}
        for g in meta["groups"]:
            self.assertEqual(len(set(g["questions"])), 32)
            self.assertEqual(len({x["hash"] for x in g["graphs"]}), 8)
            self.assertEqual(len(g["V"]), g["n"])
            by_ctx.setdefault((g["benchmark"], g["t_context"]), []).append(g["questions"])
            gj = [j for j in r1 if j["group_id"] == g["group_id"]]
            self.assertEqual(len(gj), 8 * 32)
            self.assertEqual({j["item_id"] for j in gj}, set(g["questions"]))
            for j in gj:
                self.assertEqual(sorted(j["graph"]["nodes"]), sorted(g["V"]))
                self.assertEqual(j["V"], g["V"])
        for g in meta["groups"]:
            for gd in g["graphs"]:
                self.assertEqual(validate(Graph.from_dict(gd), self.lib.finalizer, self.lib), [])
        for (b, ctx), qs in by_ctx.items():
            self.assertEqual(qs[0], qs[1])                                              # n = 4 and n = 7 share the questions
            self.assertTrue(set(qs[0]) <= set(pool_items(b, "source_label", t_context=ctx)))

    def test_later_job_set_takes_new_questions(self):
        ctx = ["math:geometry|L5"]
        first, meta1 = Jb.build_source_v2(self.lib, "M", ctx, (4,), 8, 32, 0.25)
        name = "mock_test_first"
        d, _ = Jb.write_jobset(name, first, meta1, self.lib, {}, force=True)
        try:
            _, meta2 = Jb.build_source_v2(self.lib, "M", ctx, (4,), 8, 32, 0.25, exclude_jobsets=[name])
        finally:
            shutil.rmtree(d, ignore_errors=True)
        q1, q2 = set(meta1["groups"][0]["questions"]), set(meta2["groups"][0]["questions"])
        self.assertEqual((len(q1), len(q2)), (32, 32))
        self.assertFalse(q1 & q2)
        self.assertEqual(meta1["groups"][0]["V"], meta2["groups"][0]["V"])              # same role set and graphs
        self.assertEqual([g["hash"] for g in meta1["groups"][0]["graphs"]],
                         [g["hash"] for g in meta2["groups"][0]["graphs"]])

    def test_merged_qa_context(self):
        jobs, meta = Jb.build_source_v2(self.lib, "Q", ["musique:3hop+4hop"], (4,), 8, 32, 0.5, pool="qa_reserve_label")
        qs = meta["groups"][0]["questions"]
        self.assertEqual(len(qs), 32)
        self.assertEqual(sum(q in set(pool_items("musique", "qa_reserve_label", t_context="3hop")) for q in qs), 16)
        self.assertTrue(all(j["fold"] == "Q" for j in jobs))


class TestGradingBridge(unittest.TestCase):
    def test_hotpot_convert(self):
        titles = ["Alpha", "Beta", "Gamma"]
        t = "reasoning P1.S2\nAnswer: yes\nSupporting: P1.S2, P3.S1, P9.S1"
        new, pairs, n, bad = hotpot_convert(t, titles)
        self.assertEqual(pairs, [["Alpha", 1], ["Gamma", 0]])
        self.assertEqual((n, bad), (3, 1))
        self.assertIn('Supporting facts: [["Alpha", 1], ["Gamma", 0]]', new)
        import sys
        sys.path.insert(0, str(C.PKG_ROOT))
        from graders import grade
        item = dict(id="x", answer="yes", supporting_facts=[["Alpha", 1], ["Gamma", 0]],
                    context=[[t_, ["s0", "s1"]] for t_ in titles])
        g = grade("hotpotqa", item, new)
        self.assertEqual(g["score"], 1.0)

    def test_musique_support(self):
        self.assertEqual(musique_support("Answer: x\nSupporting: P2, P7"), [2, 7])
        self.assertEqual(musique_support("Answer: x\nSupporting: P3.S2, P3.S4, P7"), [3, 7])

    def test_lenient_code(self):
        from mas.grading import lenient_code_text
        t, fixed = lenient_code_text("import sys\nprint(1)\n```")
        self.assertTrue(fixed)
        self.assertTrue(t.strip().startswith("```python"))
        self.assertEqual(lenient_code_text("```python\nprint(1)\n```"), ("```python\nprint(1)\n```", False))

    def test_code_text_for_grading(self):
        """A corrected program whose opening fence follows prose on the same line is the one that is graded."""
        from graders.extract import extract_code
        from mas.grading import code_text_for_grading, lenient_code_text

        def program(text):
            return extract_code(text, accept_unclosed=True, accept_unfenced=True)[0]

        p1 = "import sys\nprint(sum(map(int, sys.stdin.read().split())))\n"
        p2 = "import sys\nxs = list(map(int, sys.stdin.read().split()))\nprint(max(xs) if xs else 0)\n"
        glued = f"```python\n{p1}```\nWait, algorithm flaw: the sum is not asked. Let me revise code.```python\n{p2}```"
        self.assertIn("algorithm flaw", program(lenient_code_text(glued)[0]))     # the fence repair alone extracts prose
        text, repaired = code_text_for_grading(glued)
        self.assertEqual(program(text), p2)
        self.assertTrue(repaired)
        for ok in (f"```python\n{p1}```", f"Here is the program.\n```python\n{p1}```\nDone.", p1,
                   f"```python\n{p1}```\nBetter:\n```python\n{p2}```", f"```python\n{p2}", "No code, sorry.", "", None):
            self.assertEqual(code_text_for_grading(ok), lenient_code_text(ok))    # every other response is unchanged
        broken = "```python\ndef f(:\n    pass\n```"
        self.assertEqual(code_text_for_grading(broken), lenient_code_text(broken))  # no block parses: unchanged


@needs_records
class TestExecutorMock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = load_library()

    def test_run_graph_order_and_log(self):
        lib = self.lib
        item = load_item("hotpotqa", pool_items("hotpotqa", "qa_reserve_label", t_context="bridge")[0])
        V = ["A01", "A05", "A07", "A12", lib.finalizer]
        g = Graph(V, [("A01", "A05"), ("A01", "A07"), ("A05", "A12"), ("A07", "A12"), ("A12", lib.finalizer),
                      ("A05", lib.finalizer)])
        job = dict(graph=g.to_dict())
        llm = MockLLM(RateLimiter(ramp_start=10 ** 9))
        rec = asyncio.run(run_graph(job, item, lib, llm, 2000, log_full=True))
        self.assertEqual(rec["status"], "completed")
        self.assertEqual(rec["n_calls"], 5)
        depths = {c["role"]: c["depth"] for c in rec["calls"]}
        self.assertEqual(depths, {"A01": 0, "A05": 1, "A07": 1, "A12": 2, lib.finalizer: 3})
        fin = [c for c in rec["calls"] if c["role"] == lib.finalizer][0]
        self.assertEqual(fin["preds"], ["A05", "A12"])                                # canonical (library) order
        self.assertLess(fin["user"].index("from Direct Solver"), fin["user"].index("from Consistency Selector"))
        for k, c in enumerate(rec["calls"]):
            self.assertEqual(sha(rebuild_user(rec, item, lib, k)), c["user_sha"])
        self.assertIn("Supporting:", rec["final"]["text"])

    def test_per_role_max_out(self):
        lib = self.lib
        item = load_item("math", pool_items("math", "source_label", t_context="geometry|L5")[0])
        V = ["A01", "A05", "A08", "A12", lib.finalizer]
        g = Graph(V, [("A01", "A05"), ("A05", "A08"), ("A08", "A12"), ("A12", lib.finalizer)])
        rec = asyncio.run(run_graph(dict(graph=g.to_dict()), item, lib, MockLLM(RateLimiter(ramp_start=10 ** 9)), None))
        mo = {c["role"]: c["max_output_tokens"] for c in rec["calls"]}
        self.assertEqual(mo, {"A01": 2000, "A05": 3000, "A08": 2000, "A12": 3000, lib.finalizer: 3000})
        self.assertTrue(all("words" in c and "over_word_limit" in c for c in rec["calls"]))

    def test_infra_failure_stops_run(self):
        lib = self.lib
        item = load_item("math", pool_items("math", "source_label", t_context="geometry|L5")[0])
        V = ["A05", "A08", lib.finalizer]
        g = Graph(V, [("A05", "A08"), ("A08", lib.finalizer)])
        llm = MockLLM(RateLimiter(ramp_start=10 ** 9), fail_rate=1.0)
        rec = asyncio.run(run_graph(dict(graph=g.to_dict()), item, lib, llm, 2000))
        self.assertEqual(rec["status"], "infra_failure")
        self.assertEqual(rec["n_calls"], 1)


@needs_records
class TestHarnessDryRun(unittest.TestCase):
    NAME = "mock_test_harness"

    def test_end_to_end(self):
        from mas.harness import Runner, latest_runs, summarize
        lib = load_library()
        jobs, meta = Jb.build_source_v2(lib, "M", ["math:geometry|L5"], (4,), 8, 32, 0.25)
        qa, _ = Jb.build_source_v2(lib, "Q", ["hotpotqa:bridge"], (4,), 8, 32, 0.25, pool="qa_reserve_label")
        code, _ = Jb.build_source_v2(lib, "C", ["codeforces:dp|high"], (4,), 8, 32, 0.25)
        jobs = jobs[:40] + qa[:40] + code[:20]
        d, m = Jb.write_jobset(self.NAME, jobs, meta, lib, {}, force=True)
        try:
            llm = MockLLM(RateLimiter(ramp_start=10 ** 9), fail_rate=0.05, trunc_rate=0.1)
            r = Runner(self.NAME, llm, lib, concurrency=16, grade_workers=2)
            r.spend.state_path = d / "spend_state.json"          # keep the global ledger clean
            r.spend.report_path = d / "spend_reports.md"
            r.spend.every = 0.001                                   # force a few spend reports
            asyncio.run(r.run())
            runs = latest_runs(d / "runs.jsonl.gz")
            self.assertEqual(len(runs), m["n_jobs"])
            self.assertTrue((d / "spend_reports.md").exists())
            g = Counter(x["grade"]["status"] for x in runs.values())
            self.assertIn("pending_code", g)
            self.assertIn("ok", g)
            # resume: nothing left to do
            r2 = Runner(self.NAME, MockLLM(RateLimiter(ramp_start=10 ** 9)), lib, concurrency=4)
            r2.spend.state_path = d / "spend_state.json"
            r2.spend.report_path = d / "spend_reports.md"
            _, done, todo = r2.load_jobs()
            self.assertEqual(len(todo), sum(1 for x in runs.values() if x["status"] != "completed"))
            self.assertEqual(summarize(d / "runs.jsonl.gz")["n_runs"], m["n_jobs"])
            # cost guard stops scheduling
            d2, m2 = Jb.write_jobset(self.NAME + "_guard", jobs, meta, lib, {}, force=True)
            r3 = Runner(self.NAME + "_guard", MockLLM(RateLimiter(ramp_start=10 ** 9)), lib, concurrency=2, max_usd=0.0005)
            r3.spend.state_path = d2 / "spend_state.json"
            r3.spend.report_path = d2 / "spend_reports.md"
            asyncio.run(r3.run())
            self.assertLess(len(latest_runs(d2 / "runs.jsonl.gz")), m2["n_jobs"])
            self.assertTrue(r3.stop_reason.startswith("cost guard"))
            # refuse to run when the job set was built with another library file
            meta = json.loads((d / "meta.json").read_text())
            meta["library"]["file_sha"] = "0000000000000000"
            (d / "meta.json").write_text(json.dumps(meta))
            with self.assertRaises(SystemExit):
                asyncio.run(Runner(self.NAME, MockLLM(RateLimiter(ramp_start=10 ** 9)), lib).run())
        finally:
            shutil.rmtree(d, ignore_errors=True)
            shutil.rmtree(C.OUT / (self.NAME + "_guard"), ignore_errors=True)


if __name__ == "__main__":
    unittest.main()


@needs_records
class TestEffortPilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = load_library()

    def test_build_effort(self):
        jobs, meta = Jb.build_effort(self.lib)
        mas_jobs = [j for j in jobs if not j.get("single")]
        sa = [j for j in jobs if j.get("single")]
        r1 = [j for j in mas_jobs if j["repeat"] == 1]
        self.assertEqual(len(r1), 8 * 2 * 7 * 32)
        self.assertTrue(0.18 < (len(mas_jobs) - len(r1)) / len(r1) < 0.32)
        self.assertEqual(len(sa), 8 * 32 * (8 + 4))
        self.assertEqual(len({j["run_id"] for j in jobs}), len(jobs))
        for j in mas_jobs[:500]:
            for v in j["V"]:
                t = self.lib.type[v]
                e = j["node_effort"][v]
                self.assertEqual(e, Jb.EFFORT_CONFIGS[j["config"]].get(t, "minimal"))
                self.assertEqual(j["node_max_out"][v], Jb.CAPS_BY_EFFORT[e][t])
        # the same 32 questions as the v2 group, for every config / structure / SA arm
        for spec, c in meta["contexts"].items():
            b, ctx = spec.split(":", 1)
            qs = {j["item_id"] for j in jobs if j["benchmark"] == b and j["t_context"] == ctx}
            self.assertEqual(qs, set(c["questions"]))

    def test_mock_effort_and_single(self):
        from mas.executor import run_single
        lib = self.lib
        jobs, _ = Jb.build_effort(lib)
        llm = MockLLM(RateLimiter(ramp_start=10 ** 9))
        j = [x for x in jobs if x.get("config") == "E7" and x["benchmark"] == "math"][0]
        item = load_item(j["benchmark"], j["item_id"])
        rec = asyncio.run(run_graph(j, item, lib, llm, None))
        for c in rec["calls"]:
            self.assertEqual(c["effort"], j["node_effort"][c["role"]])
            self.assertEqual(c["max_output_tokens"], j["node_max_out"][c["role"]])
        s = [x for x in jobs if x.get("single") and x["benchmark"] == "math"][0]
        rec = asyncio.run(run_single(s, load_item(s["benchmark"], s["item_id"]), llm))
        self.assertEqual(rec["calls"][0]["effort"], s["effort"])
        self.assertIn("\\boxed", rec["final"]["text"])
