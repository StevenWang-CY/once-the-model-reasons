"""Public-example output signatures of single-agent code samples (the answer classes of majority voting on code, L1).

For every sample: extract the program exactly as the formal grader does (graders.extract.extract_code with the default
GraderOptions), run it in the same sandbox (graders.sandbox backend, same rlimits / time limit x3 /
memory limit as the Codeforces grader) on the problem's PUBLIC examples (the "Examples" shown in the prompt), without
early stop, and record per example: status (OK/TLE/RE/MLE), sha1 of the normalised stdout (same normalisation as the
Codeforces comparison), and whether it matches the expected example output (checker if the problem has one).
A TLE on any example is re-run once and the re-run is final (mirrors the grader's tle_confirm).
signature = sha1 of [(status, out_hash if status == OK else None) per example]; None when no code was extracted.
Model code runs only inside the sandbox; nothing else is executed.

Runs only where the sandbox is available (it needs the graders package and its container image). Pipeline:
  1. export:  python analysis/node_code.py export-sa --jobset srcSA_nano --jobset srcE_pilot_effort --out shard.jsonl
              python analysis/node_code.py public-items --shard shard.jsonl --out public_items.jsonl.gz
              (per problem {"id", "official_tests": the statement's Examples, "generated_checker", limits})
  2. sandbox: `python3 -m graders selfcheck`, then, with the environment of the grader
              (GRADERS_BACKEND=apptainer, GRADERS_SIF_DIR=<images>, PYTHONPATH=<repository root>):
                python3 code_sc_sig.py shard.jsonl public_items.jsonl.gz signatures.jsonl --parallel 15
  3. import:  python analysis/node_code.py import-sa --signatures signatures.jsonl
              -> analysis/cache/code_sc_signatures/<jobset>.jsonl (read by ladder.code_signatures)

usage: python3 code_sc_sig.py SHARD PUBLIC_ITEMS OUT [--parallel N]   (resumable; infra failures are re-attempted)
"""
import argparse
import concurrent.futures as cf
import gzip
import hashlib
import json
import os
import sys
import threading

from graders import sandbox
from graders.extract import extract_code
from graders.options import GraderOptions
from graders.sandbox import Limits, default_images, get_backend

SIG_FUNC = r'''
def run_cf_sig(job):
    import hashlib
    os.makedirs(W, exist_ok=True)
    os.chdir(W)
    _write(W + "/sol.py", job["code"])
    cmd = [sys.executable, W + "/sol.py"]
    checker = job.get("checker")
    tl = float(job["time_limit"]) * float(job["tl_mult"])
    mem = int(job["memory_limit"] * job.get("mem_mult", 1.0) * 2 ** 20) if job.get("memory_limit") else None
    fsize = int(job.get("fsize_mb", 256) * 2 ** 20)
    res, max_t = [], 0.0
    for k, t in enumerate(job["tests"]):
        stdin_path = "%s/.stdin_%d" % (W, k)
        _write(stdin_path, t["input"].replace("\r", ""))
        t0 = time.monotonic()
        rc, st = None, None
        with open(stdin_path) as fin, open(W + "/out.txt", "w") as fout, open(W + "/err.txt", "w") as ferr:
            p = subprocess.Popen(cmd, stdin=fin, stdout=fout, stderr=ferr, preexec_fn=_limits(mem, fsize, None))
            try:
                rc = p.wait(timeout=tl)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(p.pid, 9)
                except OSError:
                    p.kill()
                p.wait()
                st = "TLE"
        max_t = max(max_t, time.monotonic() - t0)
        if st is None and rc != 0:
            with open(W + "/err.txt", errors="replace") as f:
                err = f.read()[-400:]
            st = "MLE" if "MemoryError" in err else "RE"
        h, ok = None, False
        if st is None:
            st = "OK"
            with open(W + "/out.txt", errors="replace") as f:
                got = f.read()
            h = hashlib.sha1(_normalize(got).encode("utf-8", "replace")).hexdigest()[:16]
            if checker:
                _write(W + "/checker.py", checker)
                exp = "\n".join(ln for ln in (t["output"].replace("\r", "") + "\n").split("\n") if ln != "") + "\n"
                sol = "\n".join(ln for ln in got.split("\n") if ln != "") + "\n"
                _write(W + "/correct_output.txt", exp)
                _write(W + "/solution_output.txt", sol)
                try:
                    ck = subprocess.run([sys.executable, W + "/checker.py", stdin_path, W + "/correct_output.txt",
                                         W + "/solution_output.txt"], capture_output=True, text=True,
                                        timeout=job.get("checker_timeout", 10))
                    ok = "".join(ck.stdout.split()) in ("1", "100")
                except subprocess.TimeoutExpired:
                    ok = False
                for fn in ("/checker.py", "/correct_output.txt", "/solution_output.txt"):
                    _rm(W + fn)
            else:
                ok = _normalize(got) == _normalize(t["output"])
        _rm(stdin_path)
        res.append([st, h, bool(ok)])
    return dict(verdict="SIG", tests=res, max_time=round(max_t, 3))

'''
src = sandbox.RUNNER_SRC
assert "def main(job):" in src and '"cf": run_cf,' in src
sandbox.RUNNER_SRC = src.replace("def main(job):", SIG_FUNC + "\ndef main(job):", 1).replace(
    '"cf": run_cf,', '"cf": run_cf, "cfsig": run_cf_sig,', 1)


def signature(tests):
    return hashlib.sha1(json.dumps([[s, h if s == "OK" else None] for s, h, _ in tests]).encode()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shard")
    ap.add_argument("items")
    ap.add_argument("out")
    ap.add_argument("--parallel", type=int, default=15)
    a = ap.parse_args()
    opts = GraderOptions()
    items = {}
    with gzip.open(a.items, "rt") as f:
        for line in f:
            it = json.loads(line)
            items[it["id"]] = it
    recs = [json.loads(line) for line in open(a.shard) if line.strip()]
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("status") != "infra_failure":
                done.add(d["run_id"])
    recs = [r for r in recs if r["key"] not in done]
    be = get_backend("apptainer", max_parallel=a.parallel)
    image = default_images(be.name)["codeforces"]
    lock, cnt = threading.Lock(), [0]
    fh = open(a.out, "a")

    def one(r):
        ex = r.get("extra") or {}
        row = dict(run_id=r["key"], jobset=ex.get("jobset"), item=r["item_ref"], config=ex.get("config"),
                   repeat=ex.get("repeat"))
        it = items.get(r["item_ref"][3:] if r["item_ref"].startswith("cf/") else r["item_ref"])
        if it is None:
            return dict(row, status="no_public_tests", signature=None)
        code, xinfo = extract_code(r.get("response_text"), accept_unclosed=opts.code_accept_unclosed,
                                   accept_unfenced=opts.code_accept_unfenced)
        if code is None or not code.strip():
            return dict(row, status="no_code", signature=None, n_examples=len(it["official_tests"]))
        tl = it.get("time_limit") or 2.0
        job = dict(mode="cfsig", code=code, tests=it["official_tests"], checker=it.get("generated_checker"),
                   time_limit=tl, memory_limit=it.get("memory_limit") or 256, tl_mult=opts.cf_tl_mult,
                   mem_mult=opts.cf_mem_mult, checker_timeout=opts.cf_checker_timeout_s, fsize_mb=opts.cf_fsize_mb)
        n = len(it["official_tests"])
        lim = Limits(cpus=1, memory_mb=1024, tmpfs_mb=256, pids=256,
                     host_timeout_s=min(3600.0, 90.0 + (tl * opts.cf_tl_mult + 11.0) * n))
        res, tle_rerun, err = None, False, None
        for attempt in range(4):   # up to 2 infra retries + 1 TLE confirmation
            out = be.run(job, image, lim)
            if out.result is None or out.result.get("verdict") != "SIG":
                err = (out.launch_error or ("host_timeout" if out.host_timeout else None)
                       or "rc=%s %s" % (out.rc, (out.result or {}).get("detail") or out.stderr_tail[-200:]))
                if out.rc == 137 and attempt >= 1:   # killed twice: memory blow-up of the program
                    res = dict(tests=[["MLE", None, False]] * n, max_time=None)
                    break
                continue
            res = out.result
            if not tle_rerun and any(t[0] == "TLE" for t in res["tests"]):
                tle_rerun = True
                continue
            break
        if res is None:
            return dict(row, status="infra_failure", signature=None, error=str(err)[:300])
        tests = res["tests"]
        return dict(row, status="ok", signature=signature(tests), statuses=[t[0] for t in tests],
                    out_hashes=[t[1] for t in tests], public_pass=[t[2] for t in tests],
                    pass_all_public=all(t[2] for t in tests), n_examples=n, max_time=res.get("max_time"),
                    tle_rerun=tle_rerun, extraction=xinfo.get("source"))

    with cf.ThreadPoolExecutor(a.parallel) as ex:
        for d in ex.map(one, recs):
            with lock:
                fh.write(json.dumps(d) + "\n")
                fh.flush()
                cnt[0] += 1
                if cnt[0] % 200 == 0 or cnt[0] == len(recs):
                    print("  signed %d/%d" % (cnt[0], len(recs)), flush=True)
    fh.close()


if __name__ == "__main__":
    sys.exit(main())
