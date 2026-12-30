"""Build the job sets of the second execution of L2 and L3 (job sets e2d_*).

For gpt-5-nano and the six (task, effort) cells below, every (structure, question unit) of
  L2-chain, L2-star   homogeneous role set (H-A05) on the chain and on the star
  L3-chain, L3-star   default role set (V2) on the default chain and on the star
that has exactly one completed, graded stored run gets one more run: a copy of the stored job with repeat = 2.
After these runs every unit of these 12 L2 / L3 settings has two independent executions.

Cells: question answering at minimal, low, medium, high; mathematics at minimal, low.
The copied jobs keep fold, seed, group, graph and context; meta.json['exec'] (effort, output caps, model) is copied
from the stored role job set of the cell, which equals that of the topology job set. No prompt is new.

Usage (from the repository root; builds only, calls no API):
    python3 experiments/pilot_validation/build_second_execution.py            # job sets e2d_<task>_<effort>
    python3 experiments/pilot_validation/build_second_execution.py --mock     # the same jobs as mock_e2d_*
"""
import argparse
import gzip
import json
import pickle
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from mas import config as C          # noqa: E402
from mas import jobs as Jb           # noqa: E402
from mas.roles import load_library, rng_for   # noqa: E402

CACHE = ROOT / "analysis" / "cache"
SHORT = {"minimal": "min", "low": "low", "medium": "med", "high": "high"}
# (role job set, topology job set) per cell, as in analysis/jobsets.json
CELLS = {("Q", "minimal"): ("srcQ_R_min", "srcQ_T_min"), ("Q", "low"): ("srcQ_R_low", "srcQ_T_low"),
         ("Q", "medium"): ("srcQ_R_med", "srcQ_T_med"), ("Q", "high"): ("srcQ_R_high", "srcQ_T_high"),
         ("M", "minimal"): ("srcR_min_M", "srcT_min_M"), ("M", "low"): ("srcR_low_M", "srcM_pilot_v2_low")}
STRUCTS = ("L2-chain", "L2-star", "L3-chain", "L3-star")


def latest(path):
    data, pos, last = Path(path).read_bytes(), 0, {}
    while pos < len(data):
        d = zlib.decompressobj(16 + zlib.MAX_WBITS)
        try:
            chunk = d.decompress(data[pos:])
        except zlib.error:
            break
        if not d.eof:
            break
        for line in chunk.decode().split("\n"):
            if line.strip():
                try:
                    r = json.loads(line)
                    last[r["run_id"]] = r
                except json.JSONDecodeError:
                    pass
        pos += len(data) - pos - len(d.unused_data)
    return last


def graded_run_ids(js):
    """run_ids of the job set with a completed, graded stored run."""
    cp = CACHE / f"rows_{js}.pkl.gz"
    if cp.exists():
        with gzip.open(cp, "rb") as f:
            _, rows = pickle.load(f)
        return {r["run_id"] for r in rows if r["status"] == "completed" and r["score"] is not None}
    return {rid for rid, r in latest(C.OUT / js / "runs.jsonl.gz").items()
            if r["status"] == "completed" and (r.get("grade") or {}).get("score") is not None}


def is_star(g):
    fin = [v for v in g["nodes"] if all(e[0] != v for e in g["edges"])]
    return len(fin) == 1 and sorted(map(tuple, g["edges"])) == sorted((v, fin[0]) for v in g["nodes"] if v != fin[0])


def build(lib, fold, effort):
    rjs, tjs = CELLS[(fold, effort)]
    rmeta = json.loads((C.OUT / rjs / "meta.json").read_text())
    tmeta = json.loads((C.OUT / tjs / "meta.json").read_text())
    for m, js in ((rmeta, rjs), (tmeta, tjs)):
        if m["library"]["file_sha"] != lib.file_sha:
            raise SystemExit(f"{js} was built with library {m['library']['file_sha']}, loaded {lib.file_sha}")
    ex_r, ex_t = rmeta["exec"], tmeta["exec"]
    assert ex_r["effort"] == ex_t["effort"] == effort and ex_r["max_out_by_type"] == ex_t["max_out_by_type"], (rjs, tjs)
    assert ex_r.get("model", C.MODEL) == ex_t.get("model", C.MODEL) == C.MODEL
    rjobs = [json.loads(x) for x in (C.OUT / rjs / "jobs.jsonl").read_text().splitlines()]
    tjobs = [json.loads(x) for x in (C.OUT / tjs / "jobs.jsonl").read_text().splitlines()]
    ok = {rjs: graded_run_ids(rjs), tjs: graded_run_ids(tjs)}
    role_groups = {g["group_id"] for g in rmeta["groups"]}
    units = {s: defaultdict(list) for s in STRUCTS}                 # structure -> (group, question) -> [(jobset, job)]
    for j in rjobs:
        rs, sh = j.get("role_set"), j.get("shape")
        if rs == "H-A05" and sh in ("chain", "star"):
            units[f"L2-{sh}"][(j["group_id"], j["item_id"])].append((rjs, j))
        elif rs == "V2" and sh in ("chain", "star"):
            units[f"L3-{sh}"][(j["group_id"], j["item_id"])].append((rjs, j))
    in_role = {s: {g for g, _ in units[s]} for s in ("L3-chain", "L3-star")}
    for j in tjobs:                                                 # the default set is borrowed from the topology runs
        g = j.get("graph")
        if not g or j.get("group_id") not in role_groups:
            continue
        sh = {"G0": "chain", "parallel": "star"}.get(g.get("family"))
        if sh is None or (sh == "star" and not is_star(g)) or j["group_id"] in in_role[f"L3-{sh}"]:
            continue
        units[f"L3-{sh}"][(j["group_id"], j["item_id"])].append((tjs, j))
    jobs, stat = [], {}
    for s in STRUCTS:
        n1 = n2 = n0 = 0
        for u, lst in units[s].items():
            done = [(js, j) for js, j in lst if j["run_id"] in ok[js]]
            if len(done) >= 2:
                n2 += 1
                continue
            if not done:
                n0 += 1
                continue
            n1 += 1
            js, j = done[0]
            base = {k: v for k, v in j.items() if k != "run_id"}
            new = Jb._job(**dict(base, repeat=2 if j["repeat"] == 1 else 1, e2d_structure=s, e2d_source=js))
            assert new["run_id"] != j["run_id"]
            jobs.append(new)
        stat[s] = dict(units=len(units[s]), two_runs=n2, one_run=n1, no_graded_run=n0)
    name = f"e2d_{fold}_{SHORT[effort]}"
    rng_for("job-order-e2d", name, C.MAS_SEED).shuffle(jobs)
    meta = dict(exec=dict(ex_r, model=C.MODEL), e2d=dict(fold=fold, effort=effort, role_jobset=rjs, topology_jobset=tjs,
                                                         structures=stat, by_structure=dict(Counter(j["e2d_structure"] for j in jobs))))
    return name, jobs, meta


def build_parallel_fix(lib, fold, effort):
    """The ladder (analysis/ladder.py, mas_rungs) takes L3-star from the 'parallel' graph of the topology job set
    whether or not that graph is a star. build() above skips non-star parallel graphs and copies the V2 star of the
    role batch instead, which the ladder does not read. In two mathematics groups (geometry n4, intermediate algebra
    n7) the parallel graph is not a star, so their L3-star units need a second execution of the structure the paper
    uses. This builds it:
    e2d_<task>_<effort>_p = one repeat of every non-star parallel unit with exactly one graded stored run."""
    _, tjs = CELLS[(fold, effort)]
    tmeta = json.loads((C.OUT / tjs / "meta.json").read_text())
    if tmeta["library"]["file_sha"] != lib.file_sha:
        raise SystemExit(f"{tjs} was built with library {tmeta['library']['file_sha']}, loaded {lib.file_sha}")
    ok = graded_run_ids(tjs)
    units = defaultdict(list)
    for x in (C.OUT / tjs / "jobs.jsonl").read_text().splitlines():
        j = json.loads(x)
        g = j.get("graph")
        if g and g.get("family") == "parallel" and not is_star(g) and not j.get("role_set"):
            units[(j["group_id"], j["item_id"])].append(j)
    jobs = []
    for u, lst in units.items():
        done = [j for j in lst if j["run_id"] in ok]
        if len(done) != 1:
            continue
        j = done[0]
        base = {k: v for k, v in j.items() if k != "run_id"}
        new = Jb._job(**dict(base, repeat=2 if j["repeat"] == 1 else 1, e2d_structure="L3-star", e2d_source=tjs))
        assert new["run_id"] != j["run_id"]
        jobs.append(new)
    name = f"e2d_{fold}_{SHORT[effort]}_p"
    meta = dict(exec=dict(tmeta["exec"], model=C.MODEL),
                e2d=dict(fold=fold, effort=effort, topology_jobset=tjs, supplement="non-star parallel L3-star units",
                         by_group=dict(Counter(j["group_id"] for j in jobs))))
    return name, jobs, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="*", default=None, help="e.g. Q:minimal M:low (default: all six)")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--parallel-fix", action="store_true", help="build the e2d_*_p supplements (see build_parallel_fix)")
    a = ap.parse_args()
    lib = load_library(path=None, which="auto")
    assert lib.file_sha == C.FROZEN_LIBRARY_SHA, lib.file_sha
    if a.parallel_fix:
        for fold, effort in ([tuple(x.split(":")) for x in a.cells] if a.cells else [("M", "minimal"), ("M", "low")]):
            name, jobs, meta = build_parallel_fix(lib, fold, effort)
            if not jobs:
                print(name, "no units")
                continue
            d, m = Jb.write_jobset(name, jobs, meta, lib, dict(builder="experiments/pilot_validation/"
                                                                "build_second_execution.py --parallel-fix", fold=fold, effort=effort,
                                                                seed=C.MAS_SEED), force=a.force)
            print(f"{name:16s} jobs {m['n_jobs']:4d} calls {m['est_calls']:5d} {meta['e2d']['by_group']}")
        return
    cells = [tuple(x.split(":")) for x in a.cells] if a.cells else list(CELLS)
    tot = Counter()
    for fold, effort in cells:
        name, jobs, meta = build(lib, fold, effort)
        if a.mock:
            name = "mock_" + name
        d, m = Jb.write_jobset(name, jobs, meta, lib, dict(builder="experiments/pilot_validation/build_second_execution.py",
                                                           fold=fold, effort=effort, seed=C.MAS_SEED), force=a.force)
        tot[fold] += m["n_jobs"]
        print(f"{name:14s} jobs {m['n_jobs']:5d} calls {m['est_calls']:6d}  " +
              "  ".join(f"{s} {v['one_run']}+/{v['two_runs']}ok/{v['no_graded_run']}none" for s, v in meta["e2d"]["structures"].items()))
    print("runs by task:", dict(tot), "total", sum(tot.values()))


if __name__ == "__main__":
    main()
