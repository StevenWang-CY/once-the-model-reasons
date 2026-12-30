"""Build the job sets of the generation experiment (job sets e3_*): structures built to generate a new answer.

Library. library/family_A_generation.json = the frozen library A-v2.3 with two support roles appended, B01
(First-Part Solver) and B02 (Remaining-Parts Solver); the 14 frozen roles are unchanged. Only the PM job sets use it
(run them with `--library library/family_A_generation.json --allow-library-mismatch`).

Job sets, one per effort level e in {min, low, med, high} (gpt-5-nano, output caps of the stored role lever):
  e3_PM_Q_<e>   partition-and-merge  A02 -> B01 -> B02 -> A14 with all six forward edges; QA, 4 runs per question
  e3_PM_M_<e>   the same structure; mathematics subset (128 questions), 2 runs per question
  e3_SC_Q_<e>   scaffolded single call (prompt variant 'scaffold'); QA, 8 samples per question (4 at high)
  e3_SC_M_<e>   scaffolded single call; mathematics subset, 4 samples per question
  e3_DB_Q_<e>   two-round debate A05#1..3 -> A05#4..6 -> A14 (n = 7); QA, 2 runs per question
  e3_N_Q_<e>    the LLM Aggregator A14 alone (single-node graph); QA, 8 runs per question (4 at high)
  e3_SAtop_Q_high    four more single-agent samples per QA question at high effort (for MV7 at high)
Questions: the 128 QA questions and the 128-question mathematics subset of the stored design (the n = 4 groups of
srcQ_R_* and srcR_high_M). Every graph job is a copy of the stored homogeneous-star job of its question; every
single-call job is a copy of the stored single-agent job of its question.

  --mock  the same jobs as mock_e3_* (for `mas run --mock`).

Usage (from the repository root; builds only, calls no API):
    python3 experiments/generation/build_jobsets.py [--mock] [--force]
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from mas import config as C          # noqa: E402
from mas import jobs as Jb           # noqa: E402
from mas.graphs import Graph, validate   # noqa: E402
from mas.roles import load_library, make_aliases, rng_for   # noqa: E402

LIB_E3 = ROOT / "library" / "family_A_generation.json"
SHORT = {"minimal": "min", "low": "low", "medium": "med", "high": "high"}
EFFORTS = list(SHORT)
ROLE_SRC = {"Q": {"minimal": "srcQ_R_min", "low": "srcQ_R_low", "medium": "srcQ_R_med", "high": "srcQ_R_high"},
            "M": {"minimal": "srcR_min_M", "low": "srcR_low_M", "medium": "srcR_med_M", "high": "srcR_high_M"}}
SA_SRC = {"Q": {"minimal": "srcSA_Qn_min", "low": "srcSA_Qn_low", "medium": "srcSA_Qn_med", "high": "srcSA_Qn_high"},
          "M": {"minimal": "srcSA_nano", "low": "srcSA_nano", "medium": "srcSA_nano_med", "high": "srcSA_nano_high"}}


def generation_library():
    """library/family_A_generation.json: the frozen library with two support roles appended, B01 (First-Part Solver) and
    B02 (Remaining-Parts Solver). The 14 frozen roles must be unchanged, which is checked here."""
    d = json.loads(LIB_E3.read_text())
    frozen = json.loads(C.ROLE_LIB_FINAL.read_text())["roles"]
    assert d["roles"][:14] == frozen and [r["id"] for r in d["roles"][14:]] == ["B01", "B02"], LIB_E3
    return load_library(path=LIB_E3)


# ---- templates: stored jobs of the questions
def role_templates(task, effort, contexts=None):
    src = ROLE_SRC[task][effort]
    meta = json.loads((C.OUT / src / "meta.json").read_text())
    out = []
    for line in (C.OUT / src / "jobs.jsonl").read_text().splitlines():
        j = json.loads(line)
        if j["n"] == 4 and j.get("role_set") == "H-A05" and j.get("shape") == "star" and j["repeat"] == 1:
            if contexts is None or (j["benchmark"], j["t_context"]) in contexts:
                out.append(j)
    return src, meta["exec"], out


def sa_templates(task, effort, questions):
    src = SA_SRC[task][effort]
    out = {}
    for line in (C.OUT / src / "jobs.jsonl").read_text().splitlines():
        j = json.loads(line)
        if j["fold"] == task and j["effort"] == effort and j["repeat"] == 1 and j["item_id"] in questions:
            out[j["item_id"]] = j
    assert set(out) == set(questions), (src, len(out), len(questions))
    return src, [out[q] for q in sorted(out)]


def graph_jobs(lib, templates, V, edges, family, label, n, repeats, batch, src):
    g = Graph(V, edges, family, {"aggregator": lib.finalizer})
    errs = validate(g, lib.finalizer, lib)
    assert not errs, errs
    gd = g.to_dict()
    jobs = []
    for t in templates:
        base = {k: v for k, v in t.items() if k not in ("run_id", "roles_of")}
        base.update(purpose="e3", method=family, V=V, role_set=label, shape=family, graph=gd, n=n, e3_batch=batch,
                    e3_source=src)
        for r in repeats:
            jobs.append(Jb._job(**dict(base, repeat=r)))
    return jobs, gd


def pm_graph(lib):
    V = ["A02", "B01", "B02", lib.finalizer]
    E = [("A02", "B01"), ("A02", "B02"), ("B01", "B02"), ("A02", lib.finalizer), ("B01", lib.finalizer),
         ("B02", lib.finalizer)]
    return V, E


def db_graph(lib):
    a = make_aliases("A05", 6)
    V = a + [lib.finalizer]
    E = [(u, v) for u in a[:3] for v in a[3:]] + [(v, lib.finalizer) for v in a[3:]]
    return V, E


def write(name, jobs, meta, lib, mock, force, params):
    if mock:
        name = "mock_" + name
    rng_for("job-order-e3", name, C.MAS_SEED).shuffle(jobs)
    d, m = Jb.write_jobset(name, jobs, meta, lib, dict(builder="experiments/generation/build_jobsets.py",
                                                       seed=C.MAS_SEED, **params), force=force)
    print(f"{name:20s} jobs {m['n_jobs']:5d}  calls {m['est_calls']:6d}  library {lib.file_sha}")
    return m["n_jobs"], m["est_calls"]


def main_sets(lib_frozen, lib_e3, a):
    tot = Counter()
    subset = None
    for effort in ["high"] + [e for e in EFFORTS if e != "high"]:        # high first: it defines the maths subset
        sh = SHORT[effort]
        # ---- QA
        src, ex, tq = role_templates("Q", effort)
        assert len(tq) == 128, len(tq)
        qs = {t["item_id"] for t in tq}
        V, E = pm_graph(lib_e3)
        jobs, _ = graph_jobs(lib_e3, tq, V, E, "pm", "PM", 4, (1, 2, 3, 4), "PM", src)
        tot["E3b"] += write(f"e3_PM_Q_{sh}", jobs, dict(exec=ex, e3=dict(batch="PM", task="Q", effort=effort, source=src)),
                            lib_e3, a.mock, a.force, dict(effort=effort))[1]
        V, E = db_graph(lib_frozen)
        jobs, _ = graph_jobs(lib_frozen, tq, V, E, "debate", "DB", 7, (1, 2), "DB", src)
        tot["E3d"] += write(f"e3_DB_Q_{sh}", jobs, dict(exec=ex, e3=dict(batch="DB", task="Q", effort=effort, source=src)),
                            lib_frozen, a.mock, a.force, dict(effort=effort))[1]
        jobs, _ = graph_jobs(lib_frozen, tq, [lib_frozen.finalizer], [], "single_F", "N", 1,
                             range(1, 5 if effort == "high" else 9), "N", src)
        tot["E3e"] += write(f"e3_N_Q_{sh}", jobs, dict(exec=ex, e3=dict(batch="N", task="Q", effort=effort, source=src)),
                            lib_frozen, a.mock, a.force, dict(effort=effort))[1]
        ssrc, ts = sa_templates("Q", effort, qs)
        jobs = [Jb._job(**dict({k: v for k, v in t.items() if k != "run_id"}, purpose="e3", prompt_version="scaffold",
                               method=f"SC-{effort}", config=f"SC-{effort}", repeat=r, e3_batch="SC", e3_source=ssrc))
                for t in ts for r in range(1, 5 if effort == "high" else 9)]
        tot["E3c"] += write(f"e3_SC_Q_{sh}", jobs, dict(exec=dict(model=C.MODEL), e3=dict(batch="SC", task="Q", effort=effort, source=ssrc)),
                            lib_frozen, a.mock, a.force, dict(effort=effort))[1]
        if effort == "high":
            jobs = [Jb._job(**dict({k: v for k, v in t.items() if k != "run_id"}, repeat=r, e3_batch="SAtop", e3_source=ssrc))
                    for t in ts for r in (5, 6, 7, 8)]
            tot["E3d"] += write("e3_SAtop_Q_high", jobs, dict(exec=dict(model=C.MODEL), e3=dict(batch="SAtop", task="Q", effort=effort, source=ssrc)),
                                lib_frozen, a.mock, a.force, dict(effort=effort))[1]
        # ---- mathematics subset
        if subset is None:
            _, _, th = role_templates("M", "high")
            subset = {(t["benchmark"], t["t_context"]) for t in th}
            subset_q = {t["item_id"] for t in th}
            assert len(subset_q) == 128, len(subset_q)
        src, ex, tm = role_templates("M", effort, subset)
        assert {t["item_id"] for t in tm} == subset_q, (effort, len(tm))
        V, E = pm_graph(lib_e3)
        jobs, _ = graph_jobs(lib_e3, tm, V, E, "pm", "PM", 4, (1, 2), "PM", src)
        tot["E3b"] += write(f"e3_PM_M_{sh}", jobs, dict(exec=ex, e3=dict(batch="PM", task="M", effort=effort, source=src)),
                            lib_e3, a.mock, a.force, dict(effort=effort))[1]
        ssrc, ts = sa_templates("M", effort, subset_q)
        jobs = [Jb._job(**dict({k: v for k, v in t.items() if k != "run_id"}, purpose="e3", prompt_version="scaffold",
                               method=f"SC-{effort}", config=f"SC-{effort}", repeat=r, e3_batch="SC", e3_source=ssrc))
                for t in ts for r in (1, 2, 3, 4)]
        tot["E3c"] += write(f"e3_SC_M_{sh}", jobs, dict(exec=dict(model=C.MODEL), e3=dict(batch="SC", task="M", effort=effort, source=ssrc)),
                            lib_frozen, a.mock, a.force, dict(effort=effort))[1]
    print("calls by batch (E3b partition-and-merge, E3c scaffolded call, E3d debate, E3e LLM Aggregator alone):",
          dict(tot), "total", sum(tot.values()), "(expected: E3b 12,288; E3c 5,632; E3d 7,680; E3e 3,584)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    lib_frozen = load_library(path=None, which="auto")
    assert lib_frozen.file_sha == C.FROZEN_LIBRARY_SHA, lib_frozen.file_sha
    lib_e3 = generation_library()
    print("generation library", LIB_E3.relative_to(ROOT), "sha", lib_e3.file_sha, "roles", len(lib_e3.ids))
    main_sets(lib_frozen, lib_e3, a)


if __name__ == "__main__":
    main()
