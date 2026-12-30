"""In-sandbox test runner of the code graders.

This file is NEVER executed on the host. The host ships its source, together with one JSON job, on the
stdin of a fresh, locked-down container (Docker or Apptainer/Singularity; see graders/sandbox.py). The
bootstrap (`sandbox.BOOT`) reads the whole stdin, closes fd 0, and exec()s this source with the job in
the global `JOB`. The result is written as one JSON line, prefixed by a per-job nonce, to a private
duplicate of the original stdout; fd 1 itself is pointed at /dev/null so that output of the program
under test can never be mistaken for the result.

Uses the standard library only (image python:3.11-slim).

Modes
  cf   Codeforces stdin/stdout: semantics of open-r1's piston `codeforces` run script (per-test time limit,
       empty lines removed, yes/no upper-cased and whitespace collapsed before comparison), or the
       dataset's generated checker (`python checker.py input correct_output solution_output` -> "1" or "100").
       The program reads `.stdin_<k>` (never `input.txt`, so a program that opens `input.txt` finds nothing).
       Stops at the first failing test.
  selfcheck  sandbox self-test (no model code): uid, network, read-only root, writable /tmp, limits.
"""

import json
import os
import resource
import subprocess
import sys
import time

W = "/tmp/w"


def _write(path, text):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def _rm(path):
    try:
        os.unlink(path)
    except OSError:
        pass


# ------------------------------------------------------------------ cf

def _normalize(text):
    import re
    lines = [ln for ln in text.replace("\r", "").split("\n") if ln != ""]
    s = "\n".join(lines)
    s = re.sub(r"\b(yes)\b", "YES", s, flags=re.I)
    s = re.sub(r"\b(no)\b", "NO", s, flags=re.I)
    return " ".join(s.split())


def _limits(mem_bytes, fsize_bytes, nproc):
    def fn():
        if mem_bytes:
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        try:
            resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
        except (ValueError, OSError):
            pass
        try:
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            if fsize_bytes:
                resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_bytes, fsize_bytes))
            if nproc:
                resource.setrlimit(resource.RLIMIT_NPROC, (nproc, nproc))
        except (ValueError, OSError):
            pass
        os.setsid()
    return fn


def run_cf(job):
    os.makedirs(W, exist_ok=True)
    os.chdir(W)
    tests = job["tests"]
    _write(W + "/sol.py", job["code"])
    cmd = [sys.executable, W + "/sol.py"]
    checker = job.get("checker")
    tl = float(job["time_limit"]) * float(job["tl_mult"])
    mem = int(job["memory_limit"] * job.get("mem_mult", 1.0) * 2 ** 20) if job.get("memory_limit") else None
    fsize = int(job.get("fsize_mb", 256) * 2 ** 20)
    nproc = job.get("nproc")
    early_stop = job.get("early_stop", True)
    n_pass, max_t, verdict, detail, first_fail = 0, 0.0, "AC", None, None
    for k, t in enumerate(tests):
        stdin_path = "%s/.stdin_%d" % (W, k)
        _write(stdin_path, t["input"].replace("\r", ""))
        t0 = time.monotonic()
        rc, v = None, None
        with open(stdin_path) as fin, open(W + "/out.txt", "w") as fout, open(W + "/err.txt", "w") as ferr:
            p = subprocess.Popen(cmd, stdin=fin, stdout=fout, stderr=ferr, preexec_fn=_limits(mem, fsize, nproc))
            try:
                rc = p.wait(timeout=tl)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(p.pid, 9)
                except OSError:
                    p.kill()
                p.wait()
                v, d = "TLE", "test %d" % k
        dt = time.monotonic() - t0
        max_t = max(max_t, dt)
        if v is None and rc != 0:
            with open(W + "/err.txt", errors="replace") as f:
                err = f.read()[-400:]
            v = "MLE" if "MemoryError" in err else "RE"
            d = "test %d: exit %s; %s" % (k, rc, err[-200:])
        if v is None:
            with open(W + "/out.txt", errors="replace") as f:
                got = f.read()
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
                # expected outputs must not stay readable by the next program run
                for fn in ("/checker.py", "/correct_output.txt", "/solution_output.txt"):
                    _rm(W + fn)
            else:
                ok = _normalize(got) == _normalize(t["output"])
            if not ok:
                v, d = "WA", "test %d; got %r; expected %r" % (k, got[:120], t["output"][:120])
        _rm(stdin_path)
        if v is None:
            n_pass += 1
        else:
            if first_fail is None:
                verdict, detail, first_fail = v, d, k
            if early_stop:
                break
    return dict(verdict=verdict, detail=detail, n_tests=len(tests), n_passed=n_pass, max_time=round(max_t, 3),
                pass_at_1x_tl=(verdict == "AC" and max_t <= float(job["time_limit"])))


# ------------------------------------------------------------------ selfcheck

def run_selfcheck(job):
    import socket
    out = dict(verdict="SELFCHECK", uid=os.getuid(), gid=os.getgid(), python=sys.version.split()[0])
    try:
        s = socket.create_connection(("1.1.1.1", 53), timeout=3)
        s.close()
        out["network"] = "REACHABLE"
    except OSError as ex:
        out["network"] = "blocked (%s)" % ex.__class__.__name__
    try:
        socket.getaddrinfo("example.com", 80)
        out["dns"] = "RESOLVES"
    except OSError:
        out["dns"] = "blocked"
    for path in ("/usr/lib/_cf_probe", "/etc/_cf_probe", "/_cf_probe"):
        try:
            open(path, "w").close()
            os.unlink(path)
            out["root_fs_" + path] = "WRITABLE"
        except OSError:
            out["root_fs_" + path] = "read-only"
    try:
        _write(W + "/probe", "x")
        out["tmp"] = "writable"
    except OSError as ex:
        out["tmp"] = "NOT writable (%s)" % ex
    out["home"] = os.environ.get("HOME")
    import datetime
    os.environ["TZ"] = "UTC"
    time.tzset()
    out["tz_utc_ok"] = datetime.datetime.fromtimestamp(0).hour == 0 and time.tzname[0] == "UTC"
    out["env_keys"] = sorted(os.environ)[:40]
    for name in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/pids.max", "/sys/fs/cgroup/cpu.max",
                 "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            out[name] = open(name).read().strip()
        except OSError:
            pass
    out["rlimit_as"] = resource.getrlimit(resource.RLIMIT_AS)
    out["rlimit_nproc"] = resource.getrlimit(resource.RLIMIT_NPROC)
    out["nproc_visible"] = os.cpu_count()
    try:
        with open("/proc/self/status") as f:
            out["cap_eff"] = [ln.split()[1] for ln in f if ln.startswith("CapEff")][0]
    except OSError:
        pass
    return out


def main(job):
    try:
        return {"cf": run_cf, "selfcheck": run_selfcheck}[job["mode"]](job)
    except Exception as ex:  # noqa: BLE001
        import traceback
        return dict(verdict="HARNESS_ERROR", detail=repr(ex)[:500], tb=traceback.format_exc()[-1500:])


if __name__ == "__main__":
    # JOB, RESULT_FD and NONCE are provided by the bootstrap (graders/sandbox.py BOOT).
    _res = main(JOB)  # noqa: F821
    os.write(RESULT_FD, ("\n" + NONCE + json.dumps(_res) + "\n").encode())  # noqa: F821
