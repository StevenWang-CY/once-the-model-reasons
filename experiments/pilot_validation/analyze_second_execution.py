#!/usr/bin/env python3
"""The stratified pilot against a second full execution of L2 and L3.

The second execution (job sets e2d_*, built by build_second_execution.py) gives every (structure, question unit) of L2-chain, L2-star, L3-chain
and L3-star one more run on gpt-5-nano in six task x effort cells, so each unit has two independent executions,
A and B. Pilots drawn from one execution are scored against the verdict of the other on the full population N:

  truth   verdict of execution A on all N units (structure - majority voting >= 3 points)
  pilot   the two-stage stratified pilot of Section 5 (same code path as active.py), outcomes drawn from execution B
Both orders are run, R pilots each, for budgets m = 32 and 64. Majority voting and the strata come from the stored
single-agent samples, as in the procedure of Section 5. Reported for the rungs L2 and L3 (chain and star averaged)
and pooled over the settings: agreement of the pilot, agreement of the rule that always predicts no gain under the
same truth, recall on positive truths, and the calibration of the reported failure probability with the three
finite-population factors (paper 1 - f, none 1, independent 1 + f).

Each summary is given for both orders pooled and for each order separately (new_vs_stored: truth from execution 1,
pilot from execution 2). The job sets e2d_<cell>_p (build_second_execution.py --parallel-fix: non-star parallel
L3-star units)
are added to the topology entries when they exist.

Read-only on the run records: the paper's registry (analysis/jobsets.json) is not edited; the e2d job sets are
added in memory as union sources. Writes results/pilot_second_execution.json and pilot_second_execution.md. Row caches of the
e2d job sets are written by analysis/common.py into analysis/cache/ (as for every analysed job set).

Usage: python3 experiments/pilot_validation/analyze_second_execution.py [--R 400]
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilot_scoring as T1   # noqa: E402  (also puts analysis/ on the path)

K, LD, AC = T1.K, T1.LD, T1.AC
DELTA = T1.DELTA
SHORT = {"minimal": "min", "low": "low", "medium": "med", "high": "high"}
CELLS = [("Q", "minimal"), ("Q", "low"), ("Q", "medium"), ("Q", "high"), ("M", "minimal"), ("M", "low")]
ROLE_TOPO = {("Q", "minimal"): ("srcQ_R_min", "srcQ_T_min"), ("Q", "low"): ("srcQ_R_low", "srcQ_T_low"),
             ("Q", "medium"): ("srcQ_R_med", "srcQ_T_med"), ("Q", "high"): ("srcQ_R_high", "srcQ_T_high"),
             ("M", "minimal"): ("srcR_min_M", "srcT_min_M"), ("M", "low"): ("srcR_low_M", "srcM_pilot_v2_low")}
TASK = {"M": "mathematics", "C": "code", "Q": "question answering"}
BUDGETS = (32, 64)


def patched_registry(prefix="e2d_"):
    """The paper's registry with the e2d job set of each cell added to its nano role and topology entries."""
    reg = copy.deepcopy(K.registry())
    added = []
    for e in reg["entries"]:
        cell = (e["fold"], e["effort"])
        if e.get("model", "nano") != "nano" or e["lever"] not in ("role", "topology") or cell not in ROLE_TOPO \
                or e.get("appendix"):
            continue
        js = f"{prefix}{cell[0]}_{SHORT[cell[1]]}"
        if not K.jobset_exists(js):
            continue
        src = ROLE_TOPO[cell][0 if e["lever"] == "role" else 1]
        first = [s for s in e["sources"] if K.jobset_exists(s["jobset"])][:1]      # the source the paper uses
        e["sources"] = first + [dict(jobset=js, filter=dict(e2d_source=src))]
        if e["lever"] == "topology" and K.jobset_exists(js + "_p"):     # non-star parallel L3-star units (build_second_execution.py --parallel-fix)
            e["sources"].append(dict(jobset=js + "_p", filter=dict(e2d_source=src)))
            added.append((e["lever"], cell, js + "_p", first[0]["jobset"] if first else None))
        e["combine"] = "union"
        added.append((e["lever"], cell, js, first[0]["jobset"] if first else None))
    return reg, added


def settings(cells):
    out = []
    for fold, e in cells:
        if not (K.entries("sa", e, "nano", fold) and K.entries("topology", e, "nano", fold)):
            continue
        Q = LD.ladder_cell(fold, e, "nano", B=50)["_Q"]
        sa, _ = LD.sa_units(fold, e, "nano")
        comp = T1.components("nano", fold, e)
        for name, parts in (("L2", ["L2-chain", "L2-star"]), ("L3", ["L3-chain", "L3-star"])):
            if not all(p in comp for p in parts):
                continue
            full = [u for u in comp[parts[0]] if all(u in comp[p] for p in parts) and u in Q["L1"] and (u[0], u[2]) in sa]
            us = [u for u in full if all(len(comp[p][u]) >= 2 for p in parts)]
            if len(us) < 2 * min(BUDGETS):
                continue
            l1 = np.array([Q["L1"][u] for u in us])
            d = [np.mean([[comp[p][u][r] for u in us] for p in parts], axis=0) - l1 for r in (0, 1)]
            st = []
            for u in us:
                s = sa[(u[0], u[2])]["scores"] >= 1.0
                st.append(0 if not s.any() else 2 if s.all() else 1)
            out.append(dict(fold=fold, effort=e, rung=name, d=d, strata=np.array(st), N_full=len(full), N_two=len(us)))
        print("loaded", fold, e, flush=True)
    return out


ORDERS = {"both": ((0, 1), (1, 0)), "new_vs_stored": ((0, 1),), "stored_vs_new": ((1, 0),)}
# new_vs_stored: truth = execution 1 (stored), pilot outcomes from execution 2 (the new run where the unit had one
# stored run); stored_vs_new: the reverse. "both" pools the two orders (R pilots each).


def summarise(fresh, truth, pf, n_settings):
    s = dict(settings=n_settings, agreement=float(1 - fresh.mean()), always_no=float((~truth).mean()),
             recall=float(1 - fresh[truth].mean()) if truth.any() else None,
             false_alarm=float(fresh[~truth].mean()) if (~truth).any() else None,
             balanced_accuracy=None, observed_error=float(fresh.mean()), mean_pf={}, calibration={})
    if truth.any() and (~truth).any():
        s["balanced_accuracy"] = float(((1 - fresh[truth].mean()) + (1 - fresh[~truth].mean())) / 2)
    for k in T1.G:
        pfk = pf[k]
        s["mean_pf"][k] = float(pfk.mean())
        cal = []
        for b in T1.BINS:
            sel = (pfk >= b[0]) & (pfk < b[1]) if b[1] < 0.5 else (pfk >= b[0])
            cal.append(dict(bin=b, share=float(sel.mean()), mean_p=float(pfk[sel].mean()) if sel.any() else None,
                            realised=float(fresh[sel].mean()) if sel.any() else None))
        s["calibration"][k] = cal
    return s


def run(T, R, seed=20261121):
    rng = np.random.default_rng(seed)
    rows, pool = [], {m: [] for m in BUDGETS}     # pool[m]: list of (order, fresh, truth, {factor: p_fail})
    for t in T:
        d, st = t["d"], t["strata"]
        row = dict(fold=t["fold"], effort=t["effort"], rung=t["rung"], N_full=t["N_full"], N_two=t["N_two"],
                   coverage=t["N_two"] / t["N_full"], Delta=[float(d[0].mean()), float(d[1].mean())],
                   verdict=[bool(d[0].mean() >= DELTA), bool(d[1].mean() >= DELTA)], budgets={})
        for m in BUDGETS:
            if t["N_two"] < 2 * m:
                continue
            per = {}
            for A, B in ((0, 1), (1, 0)):
                V = d[A].mean() >= DELTA
                fresh, pf = [], {k: [] for k in T1.G}
                for _ in range(R):
                    est, terms = T1.pilot(d[B], st, m, rng)
                    fresh.append((est >= DELTA) != V)
                    for k, g in T1.G.items():
                        pf[k].append(T1.p_fail(est, T1.se_of(terms, g)))
                fresh = np.array(fresh)
                per[(A, B)] = (fresh, np.full(R, bool(V)), {k: np.array(v) for k, v in pf.items()})
                pool[m].append(((A, B), *per[(A, B)]))
            row["budgets"][m] = {}
            for oname, orders in ORDERS.items():
                fresh = np.concatenate([per[o][0] for o in orders])
                truth = np.concatenate([per[o][1] for o in orders])
                pf = {k: np.concatenate([per[o][2][k] for o in orders]) for k in T1.G}
                row["budgets"][m][oname] = dict(agreement=float(1 - fresh.mean()), always_no=float((~truth).mean()),
                                                recall=float(1 - fresh[truth].mean()) if truth.any() else None,
                                                false_alarm=float(fresh[~truth].mean()) if (~truth).any() else None,
                                                mean_pf={k: float(v.mean()) for k, v in pf.items()})
        rows.append(row)
    S = {}
    for m in BUDGETS:
        if not pool[m]:
            continue
        S[m] = {}
        for oname, orders in ORDERS.items():
            sel = [p for p in pool[m] if p[0] in orders]
            fresh = np.concatenate([p[1] for p in sel])
            truth = np.concatenate([p[2] for p in sel])
            pf = {k: np.concatenate([p[3][k] for p in sel]) for k in T1.G}
            S[m][oname] = summarise(fresh, truth, pf, len(sel) // len(orders))
    return rows, S


def pc(x, nd=1):
    return "" if x is None else f"{100 * x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", type=int, default=400)
    ap.add_argument("--prefix", default="e2d_", help="job set prefix (mock_e2d_ for a plumbing test)")
    ap.add_argument("--cells", nargs="*", default=None, help="e.g. Q:minimal M:low (default: all six)")
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    reg, added = patched_registry(a.prefix)
    K.registry = lambda: reg
    cells = [tuple(x.split(":")) for x in a.cells] if a.cells else CELLS
    print("e2d sources added:", [(lv, c, js) for lv, c, js, _ in added if c in cells])
    T = settings(cells)
    rows, S = run(T, a.R)
    L = ["# The pilot against a second full execution of L2 and L3 (analyze_second_execution.py)", "",
         f"gpt-5-nano. Truth = verdict of one execution on all units; pilot outcomes from the other execution; both "
         f"orders, {a.R} pilots each. Percentages. `coverage` is the share of the rung's units with two executions.", "",
         "Orders: `both` pools (truth 1, pilot 2) and (truth 2, pilot 1); `new_vs_stored` = truth from execution 1 "
         "(stored), pilot from execution 2 (new); `stored_vs_new` the reverse.", "",
         "## Pooled over settings", "",
         "| m | order | settings | pilot agreement | always no gain | recall on positives | false alarm | balanced accuracy | "
         "mean p_fail, paper factor | mean p_fail, 1 + f | observed error |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, so in S.items():
        for oname, s in so.items():
            L.append(f"| {m} | {oname} | {s['settings']} | {pc(s['agreement'])} | {pc(s['always_no'])} | {pc(s['recall'])} | "
                     f"{pc(s['false_alarm'])} | {pc(s['balanced_accuracy'])} | {pc(s['mean_pf']['paper'])} | "
                     f"{pc(s['mean_pf']['indep'])} | {pc(s['observed_error'])} |")
    for fac, lab in (("indep", "factor 1 + f"), ("paper", "paper factor 1 - f")):
        L += ["", f"## Calibration by reported failure probability ({lab})", "",
              "| m | order | reported p_fail | share of pilots | mean reported | realised error |", "|---|---|---|---|---|---|"]
        for m, so in S.items():
            for oname, s in so.items():
                for c in s["calibration"][fac]:
                    L.append(f"| {m} | {oname} | {100 * c['bin'][0]:.0f}% to {100 * c['bin'][1]:.0f}% | {pc(c['share'])} | "
                             f"{pc(c['mean_p'])} | {pc(c['realised'])} |")
    L += ["", "## Settings (order `both`; `new` columns = order new_vs_stored)", "",
          "| task | effort | rung | N | coverage | gain, execution 1 | gain, execution 2 | verdicts | agreement m=32 | "
          "always no m=32 | agreement m=32 new | mean p_fail 1+f m=32 new | agreement m=64 | agreement m=64 new |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        b32, b64 = r["budgets"].get(32), r["budgets"].get(64)
        L.append(f"| {TASK[r['fold']]} | {r['effort']} | {r['rung']} | {r['N_full']} | {pc(r['coverage'], 0)} | "
                 f"{100 * r['Delta'][0]:+.1f} | {100 * r['Delta'][1]:+.1f} | {'/'.join('gain' if v else 'no' for v in r['verdict'])} | "
                 f"{pc(b32['both']['agreement']) if b32 else ''} | {pc(b32['both']['always_no']) if b32 else ''} | "
                 f"{pc(b32['new_vs_stored']['agreement']) if b32 else ''} | "
                 f"{pc(b32['new_vs_stored']['mean_pf']['indep']) if b32 else ''} | "
                 f"{pc(b64['both']['agreement']) if b64 else ''} | {pc(b64['new_vs_stored']['agreement']) if b64 else ''} |")
    text = "\n".join(L) + "\n"
    print(text)
    if not a.no_write:
        (HERE.parents[1] / "results" / "pilot_second_execution.md").write_text(text)
        (HERE.parents[1] / "results" / "pilot_second_execution.json").write_text(json.dumps(dict(rows=rows, pooled={str(k): v for k, v in S.items()}, R=a.R,
                                                               sources=[list(map(str, x)) for x in added]), indent=1, default=str))


if __name__ == "__main__":
    main()
