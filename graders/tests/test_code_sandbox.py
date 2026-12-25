"""Sandbox-backed tests (need Docker or Apptainer; skipped otherwise)."""
import pytest

from graders import GraderOptions, grade
from graders.sandbox import get_backend

try:
    BE = get_backend()
except RuntimeError:
    BE = None
pytestmark = [pytest.mark.docker, pytest.mark.skipif(BE is None, reason="no sandbox backend")]

FAST = GraderOptions(retry_backoff_s=0.0)
CF = {"id": "t/A", "official_tests": [{"input": "1 2\n", "output": "3\n"}, {"input": "5 7\r\n", "output": "12\r\n"}],
      "generated_checker": None, "time_limit": 1.0, "memory_limit": 256}


def blk(code):
    return "```python\n# reasoning as comments\n" + code + "\n```"


def test_cf_verdicts():
    ok = grade("codeforces", CF, blk("a,b=map(int,input().split());print(a+b)"), options=FAST)
    assert ok["score"] == 1.0 and ok["status"] == "ok" and ok["details"]["n_passed"] == 2
    wa = grade("codeforces", CF, blk("print(3)"), options=FAST)
    assert wa["score"] == 0.0 and wa["failure_type"] == "WA" and wa["details"]["n_passed"] == 1
    tle = grade("codeforces", CF, blk("while True: pass"), options=FAST)
    assert tle["failure_type"] == "TLE" and tle["details"]["n_passed"] == 0  # early stop: only 1 test tried
    re_ = grade("codeforces", CF, blk("raise SystemExit(3)"), options=FAST)
    assert re_["failure_type"] == "RE"
    mle = grade("codeforces", CF, blk("x = bytearray(2**31)"), options=FAST)
    assert mle["failure_type"] in ("MLE", "RE") and mle["score"] == 0.0
    nc = grade("codeforces", CF, "I think the answer is to add.", options=FAST)
    assert nc["status"] == "model_failure" and nc["failure_type"] == "no_code"
    # unclosed final block: default options vs the strict options
    unclosed = "```python\na,b=map(int,input().split());print(a+b)\n"
    assert grade("codeforces", CF, unclosed, options=FAST)["score"] == 1.0
    assert grade("codeforces", CF, unclosed, options=GraderOptions.prescreen())["failure_type"] == "no_code"


def test_cf_checker_and_yes_no():
    item = dict(CF, official_tests=[{"input": "x\n", "output": "Yes\n"}])
    assert grade("codeforces", item, blk("print('YES')"), options=FAST)["score"] == 1.0
    chk = ("import sys\nsol=open(sys.argv[3]).read().split()\nprint(1 if sol and int(sol[0])%2==0 else 0)\n")
    item = dict(CF, official_tests=[{"input": "x\n", "output": "2\n"}], generated_checker=chk)
    assert grade("codeforces", item, blk("print(4)"), options=FAST)["score"] == 1.0
    assert grade("codeforces", item, blk("print(5)"), options=FAST)["score"] == 0.0


def test_sandbox_isolation():
    # no network, cannot see the expected output, cannot write outside /tmp, not root
    probe = ("import os,socket\n"
             "try:\n socket.create_connection(('1.1.1.1',53),timeout=2); print('NET')\nexcept OSError: pass\n"
             "try:\n open('/etc/x','w'); print('ROOTFS')\nexcept OSError: pass\n"
             "print('ROOT' if os.getuid()==0 else '')\n"
             "print(sorted(os.listdir('/tmp/w')))\n"
             "import glob; print([p for p in glob.glob('/tmp/**', recursive=True) if 'job' in p or 'correct' in p])\n")
    item = dict(CF, official_tests=[{"input": "", "output": "SECRET-EXPECTED"}])
    r = grade("codeforces", item, blk(probe), options=FAST)
    got = r["details"]["detail"]
    assert "NET" not in got and "ROOTFS" not in got and "ROOT\\n" not in got and "SECRET" not in got.split("expected")[0]


def test_infra_failure_is_null_and_retried():
    images = {"codeforces": "cfgrader-no-such-image:0"}
    r = grade("codeforces", CF, blk("print(3)"), options=FAST, images=images)
    assert r["score"] is None and r["status"] == "infra_failure" and r["attempts"] == 3


def test_cf_generated_tests_flag(tmp_path):
    # generated tests are ignored by default and added with cf_use_generated_tests=True (list or parquet/jsonl path)
    gen = [{"input": "100 200\n", "output": "300\n"}, {"input": "-1 1\n", "output": "1\n"}]  # 2nd one is wrong on purpose
    item = dict(CF, generated_tests=gen)
    code = blk("a,b=map(int,input().split());print(a+b)")
    assert grade("codeforces", item, code, options=FAST)["details"]["n_tests"] == 2
    r = grade("codeforces", item, code, options=FAST.replace(cf_use_generated_tests=True))
    assert r["details"]["n_tests"] == 4 and r["details"]["n_passed"] == 3 and r["failure_type"] == "WA"
    import json
    p = tmp_path / "gen.jsonl"
    p.write_text("\n".join(json.dumps(dict(problem_id="t/A", test_case_i=i, **t)) for i, t in enumerate(gen[:1])))
    item2 = dict(CF, generated_tests_path=str(p))
    r = grade("codeforces", item2, code, options=FAST.replace(cf_use_generated_tests=True))
    assert r["details"]["n_tests"] == 3 and r["score"] == 1.0


def test_tle_is_confirmed_once():
    r = grade("codeforces", CF, blk("while True: pass"), options=FAST)
    assert r["failure_type"] == "TLE" and r["details"]["tle_rerun"]["rerun_verdict"] == "TLE"
    r = grade("codeforces", CF, blk("while True: pass"), options=FAST.replace(tle_confirm=False))
    assert "tle_rerun" not in r["details"]


def test_unfenced_program_graded_in_lenient_mode_only():
    prog = "# reasoning as comments\na,b=map(int,input().split())\nprint(a+b)"
    r = grade("codeforces", CF, prog, options=FAST)
    assert r["score"] == 1.0 and r["details"]["extraction"] == "unfenced"
    r = grade("codeforces", CF, prog, options=GraderOptions.prescreen())
    assert r["status"] == "model_failure" and r["failure_type"] == "no_code"
