"""Azure runner (mas/run_azure.py). No network: the SDK client is a fake that records its requests.
Run from the repository root:  python -m pytest mas/tests/test_run_azure.py -q
"""
import asyncio
import json
import os
import shutil
import unittest
from types import SimpleNamespace as NS
from unittest import mock

from mas import config as C
from mas import harness as H
from mas import jobs as Jb
from mas import run_azure as RA
from mas.llm import MAX_REFUSED, policy_refusal
from mas.roles import load_library

A41 = "gpt-4.1-nano"


class FakeClient:
    """client.responses.with_raw_response.create(**request), with the fields that mas/llm.py reads."""

    def __init__(self, mode="ok"):
        self.sent, self.mode = [], mode
        self.responses = NS(with_raw_response=NS(create=self.create))

    async def create(self, **kw):
        self.sent.append(kw)
        if self.mode in ("prompt blocked", "refused"):
            import openai
            err = openai.APIStatusError.__new__(openai.APIStatusError)
            Exception.__init__(err, "Error code: 400 - triggering Azure OpenAI's content management policy" if self.mode == "prompt blocked"
                               else "Error code: 400 - Invalid prompt: your prompt was flagged as potentially violating our usage policy")
            headers = {"x-request-id": "req-1", "apim-request-id": "apim-1"} if self.mode == "refused" else {}
            err.status_code, err.response, err.body = 400, NS(status_code=400, headers=headers, request=None), None
            raise err
        reason = {"cap": "max_output_tokens", "answer blocked": "content_filter"}.get(self.mode)
        usage = dict(input_tokens=100, output_tokens=50, input_tokens_details=dict(cached_tokens=20),
                     output_tokens_details=dict(reasoning_tokens=0))
        resp = NS(output_text="Final answer: \\boxed{40}", id="resp_1", model="served", service_tier="default",
                  status="incomplete" if reason else "completed", usage=NS(model_dump=lambda: usage),
                  incomplete_details=NS(model_dump=lambda: dict(reason=reason)) if reason else None)
        return NS(headers={}, parse=lambda: resp)


def call(mode="ok", model=A41, effort="none", **kw):
    fake = FakeClient(mode)
    llm = RA.AzureLLM(fake, model=model, **kw)
    return asyncio.run(llm.call("role prompt", "task", 6000, effort=effort)), fake.sent[-1], llm


class TestAzure(unittest.TestCase):
    def test_request(self):
        rec, sent, _ = call(deployment="my-deployment")
        self.assertEqual(sent, dict(model="my-deployment", input="task", instructions="role prompt", max_output_tokens=6000,
                                    store=False, service_tier="default"))              # no `reasoning` for this model
        self.assertEqual((rec["model"], rec["status"], rec["infra"]), (A41, "completed", False))
        p = C.price_for(A41)
        self.assertAlmostEqual(rec["cost_usd"], 80 * p["in"] + 20 * p["cached"] + 50 * p["out"])
        _, sent, llm = call(model=C.MODEL, effort="medium")
        self.assertEqual((sent["model"], sent["reasoning"]), (C.MODEL, {"effort": "medium"}))
        with self.assertRaises(RA.FatalAPIError):
            asyncio.run(llm.call(None, "p", 100, effort="none", model=A41))            # one client, one model

    def test_a_cut_answer_is_an_answer_and_a_blocked_one_is_not(self):
        rec, _, _ = call("cap")
        self.assertEqual((rec["status"], rec["truncated"], rec["infra"]), ("incomplete", True, False))
        for mode in ("prompt blocked", "answer blocked"):
            rec, _, llm = call(mode)
            self.assertEqual((rec["status"], rec["infra"], rec["output_text"], llm.n_filtered), ("api_error", True, None, 1))
            self.assertEqual(rec["errors"][-1]["kind"], "prompt_flagged")

    def test_a_prompt_refused_under_the_usage_policy_is_final(self):
        """It is sent once, the fifth refusal stops the client, and a later pass over the job set does not send it."""
        rec, _, llm = call("refused")
        self.assertEqual((rec["status"], rec["infra"], rec["attempts"], len(llm.client.sent), llm.n_refused), ("api_error", True, 1, 1, 1))
        self.assertTrue(policy_refusal(rec["errors"]))
        self.assertEqual((rec["errors"][0]["request_id"], rec["errors"][0]["apim_request_id"]), ("req-1", "apim-1"))
        blocked, _, _ = call("prompt blocked")
        self.assertFalse(policy_refusal(blocked["errors"]))                            # the content filter is no refusal of this sort
        for _ in range(MAX_REFUSED - 2):
            asyncio.run(llm.call(None, "p", 100, effort="none"))
        with self.assertRaisesRegex(RA.FatalAPIError, "read them"):
            asyncio.run(llm.call(None, "p", 100, effort="none"))
        self.assertEqual(len(llm.client.sent), MAX_REFUSED)

        lib, name = load_library(), "mock_test_refused"
        jobs, meta = Jb.build_source_v2(lib, "M", ["math:geometry|L5"], (4,), 8, 32, 0.25)
        d, _ = Jb.write_jobset(name, jobs[:3], meta, lib, {}, force=True)
        try:
            run = H.Runner(name, llm, lib=lib, grade=False)
            ids = [j["run_id"] for j in run.load_jobs()[2]]
            self.assertEqual(len(ids), 3)
            H.append_runs(run.runs_path, [dict(run_id=ids[0], status="infra_failure", calls=[rec]),
                                          dict(run_id=ids[1], status="infra_failure", calls=[blocked])])
            self.assertEqual([j["run_id"] for j in run.load_jobs()[2]], ids[1:])
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_the_client_reads_its_variables_by_name(self):
        env = {RA.ENDPOINT: "https://resource.example.invalid", RA.KEY: "a-key"}
        with mock.patch.dict(os.environ, env):
            c = RA.make_client()
            self.assertEqual((c.timeout.read, c.timeout.connect), (900.0, 60.0))
            short = RA.make_client(timeout=30.0)
            self.assertEqual((short.timeout.read, short.timeout.connect), (30.0, 30.0))
            self.assertEqual((str(c.base_url), c.api_key), ("https://resource.example.invalid/openai/v1/", "a-key"))
        with mock.patch.dict(os.environ, {RA.ENDPOINT: "", RA.KEY: ""}), self.assertRaises(RA.FatalAPIError) as cm:
            RA.make_client()
        self.assertIn(RA.ENDPOINT, str(cm.exception))

    def test_a_run_stamps_its_records_and_resumes(self):
        lib, name, fake = load_library(), "mock_test_azure", FakeClient()
        jobs, meta = Jb.build_source_v2(lib, "M", ["math:geometry|L5"], (4,), 8, 32, 0.25)
        d, _ = Jb.write_jobset(name, jobs[:3], meta, lib, {}, force=True)
        item = lambda b, i: dict(category="math", benchmark=b, task_text=i, problem_text=i, grader_item={})  # noqa: E731
        writer = H.append_runs
        try:
            with mock.patch.object(RA, "make_client", lambda timeout: fake), mock.patch.object(H, "load_item", item), \
                    mock.patch.object(H.SpendTracker, "flush", lambda self, stats, force=False: None):
                for _ in range(2):                                                     # the second session finds nothing to do
                    RA.main(["run", "--jobset", name, "--max-usd", "1", "--no-grade"])
            recs = H.latest_runs(d / "runs.jsonl.gz")
            log = json.loads((d / "serving.json").read_text())
        finally:
            shutil.rmtree(d, ignore_errors=True)
        self.assertEqual({r["status"] for r in recs.values()}, {"completed"})
        self.assertEqual({x["backend"] for r in recs.values() for x in [r, *r["calls"]]}, {"azure-openai"})
        self.assertEqual((len(recs), len(fake.sent)), (3, 12))
        self.assertEqual([e["runs_done"] for e in log], [3, 0])
        self.assertIs(H.append_runs, writer)                                           # the stamp ends with the run


if __name__ == "__main__":
    unittest.main()
