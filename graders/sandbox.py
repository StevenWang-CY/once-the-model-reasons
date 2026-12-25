"""Sandboxed execution backends for untrusted (model-generated) code.

Model code is NEVER executed on the host. Every execution is a fresh, ephemeral container:

  Docker (local, macOS arm64 / Linux):
    --rm, --network none, --cpus, --memory == --memory-swap (no swap), --pids-limit, --read-only root,
    tmpfs /tmp (size-capped), --user 65534:65534 (nobody), --cap-drop ALL, no-new-privileges.

  Apptainer / Singularity (cluster, Linux x86_64, rootless; no Docker needed):
    exec --containall --cleanenv (no host $HOME, /tmp, env), --net --network none, SIF root is read-only,
    a per-execution host scratch dir bound to /tmp and deleted afterwards, runs as the invoking (non-root)
    user with no privilege escalation (setuid-free rootless mode), optional cgroup limits
    (--memory/--memory-swap/--cpus/--pids-limit; need cgroups v2 + a user systemd session, which SLURM
    compute nodes may not provide -> falls back to the SLURM job cgroup + the runner's rlimits; see README).

Both backends set TZ=UTC0 (POSIX form: the slim image has no zoneinfo, and Singularity binds the host's
/etc/localtime). Both run `python3 -c BOOT` and send {runner source, job, nonce} on stdin. The result is the
last line on stdout that starts with the nonce; without such a line the execution counts as an infrastructure
failure (code_grader.execute).
"""

import json
import os
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNNER_SRC = (HERE / "runner" / "code_runner.py").read_text()

# Reads the whole stdin, closes it (the expected outputs cannot be re-read through fd 0 or a file), points
# fd 1 at /dev/null and keeps a private duplicate for the result, then execs the runner in-process.
BOOT = (
    "import sys,os,json\n"
    "d=json.loads(sys.stdin.buffer.read().decode('utf-8'))\n"
    "sys.stdin.close();n=os.open('/dev/null',os.O_RDWR);os.dup2(n,0)\n"
    "r=os.dup(1);os.dup2(n,1)\n"
    "g={'__name__':'__main__','JOB':d['job'],'RESULT_FD':r,'NONCE':d['nonce']}\n"
    "src=d['runner'];del d\n"
    "exec(compile(src,'code_runner.py','exec'),g)\n"
)


@dataclass
class Limits:
    cpus: float = 1.0
    memory_mb: int = 1024
    tmpfs_mb: int = 256
    pids: int = 256
    host_timeout_s: float = 900.0


@dataclass
class Outcome:
    """Raw outcome of one sandboxed execution."""
    result: dict = None          # the runner's JSON result (None if it produced none)
    rc: int = None
    stderr_tail: str = ""
    wall_s: float = 0.0
    host_timeout: bool = False
    launch_error: str = None     # backend could not start the container at all
    backend: str = ""
    extra: dict = field(default_factory=dict)


def _disk_guard():
    """Optional host free-space guard (env GRADERS_MIN_FREE_GB, default off): wait while the disk holding
    GRADERS_DISK_PATH (default: cwd) is below the threshold. Container runs make the Docker VM and the host swap
    grow on small laptops; the cluster does not need this."""
    need = float(os.environ.get("GRADERS_MIN_FREE_GB", "0") or 0)
    if need <= 0:
        return
    path = os.environ.get("GRADERS_DISK_PATH", os.getcwd())
    for _ in range(360):
        if shutil.disk_usage(path).free / 2 ** 30 >= need:
            return
        time.sleep(5)
    raise OSError("host disk below %.1f GB for 30 minutes" % need)


class Backend:
    name = "abstract"

    def __init__(self, max_parallel=None):
        n = int(max_parallel or os.environ.get("GRADERS_SANDBOX_PAR", "6"))
        self.slots = threading.BoundedSemaphore(n)
        self.max_parallel = n

    def command(self, image, limits, scratch):
        raise NotImplementedError

    def run(self, job, image, limits):
        nonce = "@@CF-RESULT-" + secrets.token_hex(8) + "@@"
        payload = json.dumps(dict(runner=RUNNER_SRC, job=job, nonce=nonce))
        with self.slots:
            _disk_guard()
            scratch = self._make_scratch()
            try:
                cmd, name = self.command(image, limits, scratch)
                t0 = time.monotonic()
                try:
                    p = subprocess.run(cmd, input=payload.encode(), capture_output=True, timeout=limits.host_timeout_s)
                except subprocess.TimeoutExpired:
                    self._kill(name)
                    return Outcome(host_timeout=True, wall_s=round(time.monotonic() - t0, 2), backend=self.name)
                except (OSError, ValueError) as ex:
                    return Outcome(launch_error=repr(ex)[:300], backend=self.name)
                wall = round(time.monotonic() - t0, 2)
            finally:
                self._cleanup_scratch(scratch)
        out = p.stdout.decode("utf-8", "replace")
        err = p.stderr.decode("utf-8", "replace")[-600:]
        k = out.rfind(nonce)
        res = None
        if k >= 0:
            line = out[k + len(nonce):].strip().splitlines()
            try:
                res = json.loads(line[0]) if line else None
            except ValueError:
                res = None
        return Outcome(result=res, rc=p.returncode, stderr_tail=err, wall_s=wall, backend=self.name)

    # hooks
    def _make_scratch(self):
        return None

    def _cleanup_scratch(self, scratch):
        pass

    def _kill(self, name):
        pass


class DockerBackend(Backend):
    name = "docker"

    def __init__(self, max_parallel=None, docker="docker"):
        super().__init__(max_parallel)
        self.docker = docker

    def command(self, image, limits, scratch):
        name = "cfgrade-%d-%s" % (os.getpid(), secrets.token_hex(5))
        mem = "%dm" % limits.memory_mb
        cmd = [self.docker, "run", "--rm", "-i", "--name", name,
               "--network", "none", "--cpus", str(limits.cpus), "--memory", mem, "--memory-swap", mem,
               "--pids-limit", str(limits.pids), "--read-only",
               "--tmpfs", "/tmp:rw,exec,nosuid,size=%dm" % limits.tmpfs_mb,
               "--user", "65534:65534", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
               "-e", "HOME=/tmp", "-e", "TZ=UTC0", "-e", "MPLBACKEND=Agg", "-e", "PYTHONDONTWRITEBYTECODE=1",
               "--workdir", "/tmp", image, "python3", "-c", BOOT]
        return cmd, name

    def _kill(self, name):
        subprocess.run([self.docker, "kill", name], capture_output=True)

    def available(self):
        try:
            return subprocess.run([self.docker, "info"], capture_output=True, timeout=20).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            return False


class ApptainerBackend(Backend):
    """Rootless Apptainer / SingularityCE. `image` is a path to a .sif file."""
    name = "apptainer"

    def __init__(self, max_parallel=None, binary=None, cgroups=None, scratch_root=None):
        super().__init__(max_parallel)
        self.binary = binary or os.environ.get("GRADERS_APPTAINER") or shutil.which("apptainer") or shutil.which("singularity")
        # cgroup limits: "auto" (default) -> on if a user systemd bus is present; env GRADERS_APPTAINER_CGROUPS=0/1
        env = os.environ.get("GRADERS_APPTAINER_CGROUPS", "auto")
        if cgroups is None:
            if env == "auto":
                cgroups = os.path.exists("/run/user/%d/bus" % os.getuid()) if hasattr(os, "getuid") else False
            else:
                cgroups = env == "1"
        self.cgroups = cgroups
        self.scratch_root = scratch_root or os.environ.get("GRADERS_SCRATCH") or os.environ.get("TMPDIR") or "/tmp"

    def _make_scratch(self):
        return tempfile.mkdtemp(prefix="cfgrade_", dir=self.scratch_root)

    def _cleanup_scratch(self, scratch):
        if scratch:
            shutil.rmtree(scratch, ignore_errors=True)

    def command(self, image, limits, scratch):
        if not self.binary:
            raise OSError("neither apptainer nor singularity found on PATH")
        os.makedirs(os.path.join(scratch, "tmp"), exist_ok=True)
        os.makedirs(os.path.join(scratch, "home"), exist_ok=True)
        cmd = [self.binary, "exec", "--containall", "--cleanenv", "--net", "--network", "none",
               "--bind", "%s:/tmp" % os.path.join(scratch, "tmp"), "--home", "%s:/home/runner" % os.path.join(scratch, "home"),
               "--pwd", "/tmp", "--env", "MPLBACKEND=Agg,PYTHONDONTWRITEBYTECODE=1,TZ=UTC0"]
        zf = self.utc_zonefile()
        if zf:  # undo Singularity's bind of the host /etc/localtime
            cmd += ["--bind", "%s:/etc/localtime:ro" % zf]
        if self.cgroups:
            mem = "%dM" % limits.memory_mb
            cmd += ["--memory", mem, "--memory-swap", mem, "--cpus", str(limits.cpus), "--pids-limit", str(limits.pids)]
        cmd += [image, "python3", "-c", BOOT]
        return cmd, None

    @staticmethod
    def utc_zonefile():
        for p in (os.environ.get("GRADERS_UTC_ZONEFILE"), "/usr/share/zoneinfo/UTC", "/usr/share/zoneinfo/Etc/UTC"):
            if p and os.path.isfile(p):
                return p
        return None

    def run(self, job, image, limits):
        if self.cgroups:
            os.environ.setdefault("XDG_RUNTIME_DIR", "/run/user/%d" % os.getuid())
            os.environ.setdefault("DBUS_SESSION_BUS_ADDRESS", "unix:path=/run/user/%d/bus" % os.getuid())
        # Without cgroups the per-execution caps are the runner's rlimits (address space for Codeforces programs,
        # file size, core) plus the enclosing SLURM job cgroup. RLIMIT_NPROC is NOT set by default: rootless
        # Singularity keeps the real uid, so it would count every process of the user on the node.
        return super().run(job, image, limits)

    def available(self):
        return bool(self.binary)


_BACKENDS = {}
_LOCK = threading.Lock()


def get_backend(name=None, max_parallel=None):
    """Backend by name ('docker' | 'apptainer' | 'singularity' | 'auto'); env GRADERS_BACKEND, default auto."""
    name = (name or os.environ.get("GRADERS_BACKEND", "auto")).lower()
    key = (name, max_parallel)
    with _LOCK:
        if key in _BACKENDS:
            return _BACKENDS[key]
        if name in ("apptainer", "singularity"):
            b = ApptainerBackend(max_parallel)
        elif name == "docker":
            b = DockerBackend(max_parallel)
        elif name == "auto":
            d = DockerBackend(max_parallel)
            if d.available():
                b = d
            else:
                a = ApptainerBackend(max_parallel)
                if not a.available():
                    raise RuntimeError("no sandbox backend: Docker daemon unreachable and no apptainer/singularity")
                b = a
        else:
            raise ValueError("unknown backend %r" % name)
        _BACKENDS[key] = b
        return b


def default_images(backend_name):
    """Execution image of the Codeforces grader. Override with env GRADERS_IMAGE_CF."""
    if backend_name == "docker":
        d = dict(codeforces="python:3.11-slim")
    else:
        sif = os.environ.get("GRADERS_SIF_DIR", os.path.expanduser("~/graders/sif"))
        d = dict(codeforces=os.path.join(sif, "python_3.11-slim.sif"))
    if os.environ.get("GRADERS_IMAGE_CF"):
        d["codeforces"] = os.environ["GRADERS_IMAGE_CF"]
    return d
