"""Build the job sets of the matched role control (job sets e1_*).

For each task (M = mathematics, Q = multi-hop QA) and each effort level, one job set e1_<task>_<effort> holds,
for every question of the stored role lever's n = 4 groups at that effort:

  batch T   (E1b)  the four all-producer triples {A05,A06,A07}, {A05,A06,A11}, {A05,A07,A11}, {A06,A07,A11},
                   each as a star into the LLM Aggregator A14, one run per question (repeat 1);
  batch H3  (E1b)  the homogeneous star with three Direct Solvers (the stored 'H-A05/star' graph), three new
                   runs per question (repeats 3, 4, 5; the stored runs are repeats 1 and 2);
  batch T2  (E1c)  medium effort only: a second run of every triple (repeat 2).
E1b and E1c are the values of the job field `e1_exp`.

Every job is a copy of the stored homogeneous-star job of the same question, so fold, seed, group, context and
effort are identical; only the node set, the graph and the repeat change. meta.json['exec'] is copied from the
source job set, so effort and output caps equal those of the stored role lever. No prompt is new.

Usage (from the repository root; builds only, calls no API):
    python3 experiments/role_control/build_jobsets.py            # the eight job sets e1_*
    python3 experiments/role_control/build_jobsets.py --mock     # the same jobs as mock_e1_* (for --mock runs)
    python3 experiments/role_control/build_jobsets.py --tasks Q --efforts medium
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from mas import config as C          # noqa: E402
from mas import jobs as Jb           # noqa: E402
from mas.roles import load_library, rng_for   # noqa: E402

TRIPLES = {"P3-A05A06A07": ["A05", "A06", "A07"], "P3-A05A06A11": ["A05", "A06", "A11"],
           "P3-A05A07A11": ["A05", "A07", "A11"], "P3-A06A07A11": ["A06", "A07", "A11"]}
EXPECTED_HASH = {"H-A05": "bda77d02b4e3da5e", "P3-A05A06A07": "94249cf6d9ba37d0", "P3-A05A06A11": "b2acf6b9d0796cfa",
                 "P3-A05A07A11": "eaca0b158f3eb2f1", "P3-A06A07A11": "c6d90598f43f2045"}
SOURCE = {("M", "minimal"): "srcR_min_M", ("M", "low"): "srcR_low_M", ("M", "medium"): "srcR_med_M",
          ("M", "high"): "srcR_high_M", ("Q", "minimal"): "srcQ_R_min", ("Q", "low"): "srcQ_R_low",
          ("Q", "medium"): "srcQ_R_med", ("Q", "high"): "srcQ_R_high"}
SHORT = {"minimal": "min", "low": "low", "medium": "med", "high": "high"}
H3_NEW_REPEATS = (3, 4, 5)


def build(lib, task, effort):
    src = SOURCE[(task, effort)]
    meta = json.loads((C.OUT / src / "meta.json").read_text())
    if meta["library"]["file_sha"] != lib.file_sha:
        raise SystemExit(f"{src} was built with library {meta['library']['file_sha']}, loaded {lib.file_sha}")
    templates, stored_repeats = [], Counter()
    for line in (C.OUT / src / "jobs.jsonl").read_text().splitlines():
        j = json.loads(line)
        if j["n"] == 4 and j.get("role_set") == "H-A05" and j.get("shape") == "star":
            stored_repeats[j["repeat"]] += 1
            if j["repeat"] == 1:
                templates.append(j)
    assert templates and set(stored_repeats) <= {1, 2}, (src, stored_repeats)
    assert {t["graph"]["hash"] for t in templates} == {EXPECTED_HASH["H-A05"]}
    assert {t["effort"] for t in templates} == {effort}
    graphs = {}
    for label, roles in TRIPLES.items():
        V = roles + [lib.finalizer]
        assert lib.n48_ok(roles, 4) and all(lib.type[r] == "P" for r in roles), label
        g = Jb.shape_graph(lib, V, "star")
        assert g.hash == EXPECTED_HASH[label], (label, g.hash)
        graphs[label] = (V, g.to_dict())
    jobs = []
    for t in templates:
        base = {k: v for k, v in t.items() if k != "run_id"}
        base["e1_source"] = src
        for rep in H3_NEW_REPEATS:
            jobs.append(Jb._job(**dict(base, repeat=rep, e1_batch="H3", e1_exp="E1b")))
        for label, (V, gd) in graphs.items():
            tb = dict(base, V=V, role_set=label, graph=gd)
            jobs.append(Jb._job(**dict(tb, repeat=1, e1_batch="T", e1_exp="E1b")))
            if effort == "medium":
                jobs.append(Jb._job(**dict(tb, repeat=2, e1_batch="T2", e1_exp="E1c")))
    name = f"e1_{task}_{SHORT[effort]}"
    rng_for("job-order-e1", name, C.MAS_SEED).shuffle(jobs)
    groups = [dict(group_id=g["group_id"], benchmark=g["benchmark"], t_context=g["t_context"], n=g["n"],
                   questions=g["questions"]) for g in meta["groups"] if g["n"] == 4]
    assert sum(len(g["questions"]) for g in groups) == len(templates)
    out_meta = dict(exec=meta["exec"], e1=dict(source=src, task=task, effort=effort, triples=TRIPLES,
                                               graph_hashes=EXPECTED_HASH, h3_new_repeats=list(H3_NEW_REPEATS),
                                               stored_h3_by_repeat={str(k): v for k, v in stored_repeats.items()},
                                               by_batch=dict(Counter(j["e1_batch"] for j in jobs)),
                                               questions=len(templates)),
                    groups=groups)
    return name, jobs, out_meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["M", "Q"], choices=["M", "Q"])
    ap.add_argument("--efforts", nargs="+", default=["minimal", "low", "medium", "high"], choices=list(SHORT))
    ap.add_argument("--mock", action="store_true", help="write the same jobs as mock_e1_* (for `mas run --mock`)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    lib = load_library(path=None, which="auto")
    assert lib.file_sha == C.FROZEN_LIBRARY_SHA, lib.file_sha
    tot_runs = tot_calls = 0
    for task in a.tasks:
        for effort in a.efforts:
            name, jobs, meta = build(lib, task, effort)
            if a.mock:
                name = "mock_" + name
            d, m = Jb.write_jobset(name, jobs, meta, lib, dict(builder="experiments/role_control/build_jobsets.py",
                                                               task=task, effort=effort, seed=C.MAS_SEED), force=a.force)
            tot_runs += m["n_jobs"]
            tot_calls += m["est_calls"]
            print(f"{name:16s} jobs {m['n_jobs']:5d}  calls {m['est_calls']:6d}  dropped {m['n_duplicates_dropped']}  "
                  f"batches {meta['e1']['by_batch']}  questions {meta['e1']['questions']}  exec {meta['exec']['effort']} "
                  f"caps {meta['exec']['max_out_by_type']['P']}")
    print(f"total: {tot_runs} runs, {tot_calls} calls")


if __name__ == "__main__":
    main()
