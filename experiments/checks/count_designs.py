"""Count the designs that were run (gpt-5-nano), read-only from the job files in outputs/mas_runs.

  role-labeled DAG  = distinct (node labels, edge set)
  topology          = isomorphism class of the unlabeled DAG (canonical form by brute force over node orders)
  role set          = distinct multiset of node roles, homogeneous sets (Direct Solver copies, '#') counted apart

Usage: python3 experiments/checks/count_designs.py
"""
import json
from collections import Counter
from itertools import permutations
from pathlib import Path

RUNS = Path(__file__).resolve().parents[2] / "outputs/mas_runs"
SETS = {
    "minimal, topology lever": ["srcT_min_M", "srcT_min_C", "srcQ_T_min"],
    "minimal, role lever": ["srcR_min_M", "srcR_min_C", "srcQ_R_min"],
    "minimal": ["srcT_min_M", "srcT_min_C", "srcQ_T_min", "srcR_min_M", "srcR_min_C", "srcQ_R_min"],
    "all efforts": ["srcT_min_M", "srcT_min_C", "srcQ_T_min", "srcR_min_M", "srcR_min_C", "srcQ_R_min",
                    "srcM_pilot_v2_low", "srcC_pilot_v2_low", "srcQ_T_low", "srcR_low_M", "srcR_low_C", "srcQ_R_low",
                    "srcT_med_M", "srcT_med_C", "srcQ_T_med", "srcR_med_M", "srcR_med_C", "srcQ_R_med",
                    "srcT_high_M", "srcT_high_C", "srcQ_T_high", "srcR_high_M", "srcR_high_C", "srcQ_R_high"],
}
_canon = {}


def canon(nodes, edges):
    n = len(nodes)
    idx = {v: i for i, v in enumerate(nodes)}
    E = [(idx[a], idx[b]) for a, b in edges]
    key = (n, tuple(sorted(E)))
    if key in _canon:
        return _canon[key]
    best = None
    for p in permutations(range(n)):
        f = tuple(sorted((p[a], p[b]) for a, b in E))
        if best is None or f < best:
            best = f
    _canon[key] = (n, best)
    return _canon[key]


def main():
    for label, sets in SETS.items():
        dags, topo, rsets, hom = set(), set(), set(), set()
        groups = set()
        by_n = Counter()
        for js in sets:
            p = RUNS / js / "jobs.jsonl"
            if not p.exists():
                print("missing", js)
                continue
            seen = set()
            for line in open(p):
                j = json.loads(line)
                g = j.get("graph")
                if not g or j.get("single"):
                    continue
                key = (tuple(g["nodes"]), tuple(sorted(map(tuple, g["edges"]))))
                if key in seen:
                    continue
                seen.add(key)
                groups.add(j["group_id"])
                nodes = tuple(g["nodes"])
                if any("#" in v for v in nodes):
                    hom.add(tuple(sorted(nodes)))
                    continue                      # homogeneous sets: counted apart, not in the DAG count
                dags.add((tuple(sorted(nodes)), tuple(sorted(map(tuple, g["edges"])))))
                c = canon(list(nodes), g["edges"])
                if c not in topo:
                    by_n[len(nodes)] += 1
                topo.add(c)
                rsets.add(tuple(sorted(nodes)))
        rs_n = Counter(len(r) for r in rsets)
        print(f"[{label}] groups {len(groups)}  role-labeled DAGs {len(dags)}  topologies {len(topo)} {dict(by_n)}  "
              f"role sets {len(rsets)} {dict(rs_n)}  homogeneous sets {len(hom)}")


if __name__ == "__main__":
    main()
