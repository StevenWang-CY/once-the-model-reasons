"""Command-line construction of the sandbox backends (no container is started)."""
import os

from graders.sandbox import ApptainerBackend, DockerBackend, Limits


def test_docker_flags():
    cmd, _ = DockerBackend(max_parallel=1).command("img", Limits(cpus=2, memory_mb=1536, tmpfs_mb=384, pids=128), None)
    s = " ".join(cmd)
    for flag in ("--rm", "--network none", "--cpus 2", "--memory 1536m", "--memory-swap 1536m", "--pids-limit 128",
                 "--read-only", "size=384m", "--user 65534:65534", "--cap-drop ALL", "no-new-privileges"):
        assert flag in s, flag


def test_apptainer_flags(tmp_path):
    be = ApptainerBackend(max_parallel=1, binary="/usr/bin/singularity", cgroups=True, scratch_root=str(tmp_path))
    scratch = be._make_scratch()
    cmd, _ = be.command("/sif/x.sif", Limits(cpus=1, memory_mb=1024, pids=256), scratch)
    s = " ".join(cmd)
    for flag in ("exec", "--containall", "--cleanenv", "--net --network none", "--memory 1024M", "--memory-swap 1024M",
                 "--pids-limit 256", "--cpus 1", ":/tmp", "/sif/x.sif python3 -c"):
        assert flag in s, flag
    assert "--writable" not in s.split() and "--fakeroot" not in s
    be._cleanup_scratch(scratch)
    assert not os.path.exists(scratch)
    nocg = ApptainerBackend(max_parallel=1, binary="/usr/bin/singularity", cgroups=False, scratch_root=str(tmp_path))
    s2 = " ".join(nocg.command("/sif/x.sif", Limits(), nocg._make_scratch())[0])
    assert "--memory" not in s2 and "--network none" in s2
