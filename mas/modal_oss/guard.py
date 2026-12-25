"""Modal spend guard (runs on the client machine). Estimates spend from live container uptime and gates the client.

  python -m mas.modal_oss.guard --soft-usd S --hard-usd H [--poll-s 10]     (leave running while jobs run)
  python -m mas.modal_oss.guard --status

Every poll_s seconds it reads the deployed `serve` function's live container count (Modal SDK,
Function.get_current_stats().num_total_runners, which includes starting and idle-before-scale-down containers) and
adds count * dt container-seconds, priced at GPU + requested CPU + memory (default H100 $3.95/h + 4 cores + 32 GiB
~= $4.39/h; +5% margin). The running total is persisted in outputs/modal_oss/budget.json (restarting the guard
continues it; it never resets).
  * usd_est >= soft: over_soft = true -> mas.llm_local refuses to send NEW requests to Modal (requests
    already in flight finish). The client also refuses when the state is older than 90 s (guard not running).
  * usd_est >= hard: `modal app stop` (kills in-flight requests; last resort).
The estimate is a local proxy; the workspace spending limit (Modal dashboard) is the real backstop.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / "outputs" / "modal_oss" / "budget.json"
APP_NAME = "gpt-oss-20b-vllm"
FN = "serve"
STALE_S = 90.0
GPU_USD_H = {"H100": 3.95, "H200": 4.54, "A100-80GB": 2.50}
CPU_USD_CORE_S, MEM_USD_GIB_S = 0.0000131, 0.00000222


def rate_usd_h(gpu="H100", cpu=4.0, mem_gib=32.0, margin=1.05):
    return round((GPU_USD_H[gpu] + 3600 * (cpu * CPU_USD_CORE_S + mem_gib * MEM_USD_GIB_S)) * margin, 4)


def read_state(path=None):
    try:
        return json.loads(Path(path or STATE).read_text())
    except Exception:  # noqa: BLE001
        return None


def allow_new_requests(path=None):
    """(ok, reason) for the client: a fresh guard state under the soft limit is required."""
    s = read_state(path)
    if s is None:
        return False, f"no Modal budget state at {path or STATE}: start `python -m mas.modal_oss.guard`"
    age = time.time() - s.get("t", 0)
    if age > STALE_S:
        return False, f"Modal budget guard not running (state {age:.0f} s old)"
    if s.get("over_soft"):
        return False, f"Modal budget guard: estimated ${s['usd_est']:.2f} >= soft limit ${s['soft_usd']:.2f}"
    return True, ""


def _write(state):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1))
    os.replace(tmp, STATE)


def run(soft, hard, poll_s, gpu, cpu, mem_gib, modal_cli):
    import modal
    fn = modal.Function.from_name(APP_NAME, FN)
    rate = rate_usd_h(gpu, cpu, mem_gib)
    st = read_state() or dict(container_s=0.0, usd_est=0.0, started=time.strftime("%Y-%m-%d %H:%M:%S"), log=[])
    st.update(soft_usd=soft, hard_usd=hard, rate_usd_h=rate, gpu=gpu, app=APP_NAME, guard_pid=os.getpid())
    last, stopped = time.time(), st.get("hard_stopped", False)
    while True:
        try:
            stats = fn.get_current_stats()
            n, backlog, err = int(stats.num_total_runners), int(stats.backlog), None
        except Exception as ex:  # noqa: BLE001 - count conservatively: assume the previous count persists
            n, backlog, err = st.get("runners", 0), st.get("backlog", 0), repr(ex)[:200]
        now = time.time()
        st["container_s"] += n * (now - last)
        last = now
        st.update(t=now, runners=n, backlog=backlog, err=err, usd_est=round(st["container_s"] / 3600 * rate, 4),
                  container_h=round(st["container_s"] / 3600, 4))
        st["over_soft"] = st["usd_est"] >= soft
        if st["usd_est"] >= hard and not stopped:
            subprocess.run([modal_cli, "app", "stop", APP_NAME], check=False)
            stopped = st["hard_stopped"] = True
            st["log"].append(f"{time.strftime('%H:%M:%S')} HARD STOP at ${st['usd_est']:.2f}")
        _write(st)
        time.sleep(poll_s)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mas.modal_oss.guard")
    ap.add_argument("--soft-usd", type=float, default=None, help="no new request is sent above this estimate")
    ap.add_argument("--hard-usd", type=float, default=None, help="the app is stopped above this estimate")
    ap.add_argument("--poll-s", type=float, default=10.0)
    ap.add_argument("--gpu", default=os.environ.get("OSS_MODAL_GPU", "H100"), choices=sorted(GPU_USD_H))
    ap.add_argument("--cpu", type=float, default=4.0)
    ap.add_argument("--mem-gib", type=float, default=32.0)
    ap.add_argument("--modal-cli", default="modal")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args(argv)
    if a.status:
        s = read_state()
        print(json.dumps({k: v for k, v in (s or {}).items() if k != "log"}, indent=1) if s else "no state")
        print("allow new requests:", allow_new_requests())
        return
    if a.soft_usd is None or a.hard_usd is None:
        sys.exit("give both limits: --soft-usd S --hard-usd H")
    if a.hard_usd <= a.soft_usd:
        sys.exit("--hard-usd must exceed --soft-usd")
    run(a.soft_usd, a.hard_usd, a.poll_s, a.gpu, a.cpu, a.mem_gib, a.modal_cli)


if __name__ == "__main__":
    main()
