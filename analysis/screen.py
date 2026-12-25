"""Within-question randomness as a cap on structure (Section 4.3 and the screen table of the supplement). No API calls.

For every registered (model, fold, effort) with a ladder, from the single-agent samples that majority voting uses:
  Pi    = E_q[p_q(1-p_q)], unbiased per question (K/(K-1) correction)
  H_n   = pass@n - L0, the selection headroom of n samples over one call (Proposition 1: H_n <= (n-1) Pi)
  R_n   = pass@n - L1, the headroom majority voting leaves unused
and the gain of each rung over one call (L0) and over majority voting (L1). Proposition 1 bounds every rung that
selects among n baseline derivations by pass@n, so rung - L1 <= R_n and rung - L0 <= H_n; both checks are the paired
difference rung - pass@n <= 0. The screen: where R_n < DELTA (3 points, the non-superiority margin), no selection-type
rung can beat majority voting by DELTA. It is evaluated at two levels, (model, fold, effort) and (model, fold, effort,
context). Cheapness: Pi from 2 samples per question against Pi from all K.

Usage: python analysis/screen.py [--B 2000]  -> results/screen.json + screen.md
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as K      # noqa: E402
import ladder as LD     # noqa: E402

DELTA = LD.DELTA
MODELS = ("nano", "gpt-oss-20b", "luna", "4.1-nano")
RUNGS = ("L2", "L3", "L3p", "L4")
# Cells whose structure gain does not come from selecting among baseline answers (Section 4.1 of the paper).
NOT_SELECTION = {("nano", "Q", "minimal"): "a call under a node prompt is more accurate than the baseline call"}


def _K(Q, u):
    k = 1
    while u in Q.get(f"pass@{k + 1}", {}):
        k += 1
    return k


def unit_stats(Q):
    """Per unit (ctx, n, q): Pi (unbiased), H_n, R_n."""
    P, H, R = {}, {}, {}
    for u, p in Q["L0"].items():
        k = _K(Q, u)
        if k < 2:
            continue
        P[u] = p * (1 - p) * k / (k - 1)
        if u in Q.get("L1-pass@k-upper", {}):
            H[u] = Q["L1-pass@k-upper"][u] - p
            if u in Q.get("L1", {}):
                R[u] = Q["L1-pass@k-upper"][u] - Q["L1"][u]
    return P, H, R


def pi_two(Q, sa):
    """Pi from 2 samples per question (first two by rep), unbiased: half the disagreement indicator."""
    out = {}
    for u in Q["L0"]:
        x = sa.get((u[0], u[2]))
        if x is None or len(x["scores"]) < 2:
            continue
        s = x["scores"][:2] >= 1.0
        out[u] = 0.5 * float(s[0] != s[1])
    return out


def mean(d, us):
    v = [d[u] for u in us if u in d]
    return float(np.mean(v)) if v else None


def summarise(model, fold, effort, B):
    R_ = LD.ladder_cell(fold, effort, model, B=200)
    Q = R_["_Q"]
    if not Q.get("L0") or not Q.get("L1"):
        return None
    sa, _ = LD.sa_units(fold, effort, model)
    lu = set(Q["L1"])
    P, H, Rn = unit_stats(Q)
    P2 = pi_two(Q, sa)
    Q = dict(Q, _Pi=P, _Pi2=P2, _H=H, _R=Rn)
    out = dict(model=model, fold=fold, effort=effort, n_units=len(lu),
               n_contexts=len({u[0] for u in lu}), K=R_["sa"].get("K"),
               note=NOT_SELECTION.get((model, fold, effort)))
    for tag, d in (("Pi", P), ("Pi_2samples", P2), ("H_n", H), ("R_n", Rn)):
        out[tag] = K.mean_ci_units({u: d[u] for u in lu if u in d}, B=B, seed=11)
    out["acc_L0"] = K.mean_ci_units({u: Q["L0"][u] for u in lu}, B=B, seed=12)
    out["L1-L0"] = K.paired_units(Q["L1"], Q["L0"], B=B, seed=13)
    rungs = {}
    for r in RUNGS:
        if not Q.get(r):
            continue
        rungs[r] = dict(vs_L0=K.paired_units(Q[r], Q["L0"], B=B, seed=14),
                        vs_L1=K.paired_units(Q[r], Q["L1"], B=B, seed=15),
                        vs_passn=K.paired_units(Q[r], Q["L1-pass@k-upper"], B=B, seed=16))
    out["rungs"] = rungs
    best = max(rungs, key=lambda r: rungs[r]["vs_L1"]["diff"]) if rungs else None
    out["best_rung"] = best
    out["best_vs_L1"] = rungs[best]["vs_L1"] if best else None
    # per-context cells
    cells = []
    for ctx in sorted({u[0] for u in lu}):
        us = [u for u in lu if u[0] == ctx]
        c = dict(ctx=ctx, n=us[0][1], n_q=len(us), Pi=mean(P, us), H_n=mean(H, us), R_n=mean(Rn, us),
                 L1_L0=mean(Q["L1"], us) - mean(Q["L0"], us))
        for r in RUNGS:
            ur = [u for u in us if u in Q.get(r, {})]
            if ur:
                c[f"{r}-L1"] = mean(Q[r], ur) - mean(Q["L1"], ur)
                c[f"{r}-passn"] = mean(Q[r], ur) - mean(Q["L1-pass@k-upper"], ur)
        cells.append(c)
    out["contexts"] = cells
    return out


def screen_eval(rows, level):
    """Screen R_n < DELTA => every rung - L1 < DELTA. Counts at the given level (point estimates)."""
    res = dict(level=level, screened_out=0, screened_out_violations=[], passed=0, passed_with_gain=0,
               gains_total=0, gains_caught=0, gains_missed=[])
    for x in rows:
        if x["R_n"] is None:
            continue
        gains = [x[k] for k in x if k.endswith("-L1") and x[k] is not None]
        g = max(gains) if gains else None
        if g is None:
            continue
        if g >= DELTA:
            res["gains_total"] += 1
            if x["R_n"] >= DELTA:
                res["gains_caught"] += 1
            else:
                res["gains_missed"].append(x["id"])
        if x["R_n"] < DELTA:
            res["screened_out"] += 1
            if g >= DELTA:
                res["screened_out_violations"].append(x["id"])
        else:
            res["passed"] += 1
            res["passed_with_gain"] += g >= DELTA
    return res


def main(B):
    out = dict(delta=DELTA, cells=[])
    for model in MODELS:
        for fold in K.ALL_FOLDS:
            for e in K.EFFORT_ORDER:
                if not K.entries("sa", e, model, fold) or not K.entries("topology", e, model, fold):
                    continue
                s = summarise(model, fold, e, B)
                if s:
                    out["cells"].append(s)
                    print(f"{model:8s} {fold} {e:7s} Pi {s['Pi']['mean']:.3f} H {s['H_n']['mean']*100:5.1f} "
                          f"R {s['R_n']['mean']*100:5.1f} MV-L0 {s['L1-L0']['diff']*100:+5.1f} best "
                          f"{s['best_rung']} {s['best_vs_L1']['diff']*100:+5.1f}", flush=True)
    LD.save_mv_cache()
    # level 1: (model, fold, effort)
    agg = []
    for s in out["cells"]:
        row = dict(id=f"{s['model']}|{s['fold']}|{s['effort']}", R_n=s["R_n"]["mean"], note=s["note"])
        for r, d in s["rungs"].items():
            row[f"{r}-L1"] = d["vs_L1"]["diff"]
        agg.append(row)
    ctx = []
    for s in out["cells"]:
        for c in s["contexts"]:
            row = dict(id=f"{s['model']}|{s['fold']}|{s['effort']}|{c['ctx']}", R_n=c["R_n"], note=s["note"])
            row.update({k: v for k, v in c.items() if k.endswith("-L1")})
            ctx.append(row)
    out["screen"] = dict(aggregate=screen_eval(agg, "model x fold x effort"),
                         aggregate_selection_only=screen_eval([r for r in agg if not r["note"]],
                                                              "model x fold x effort, selection cells"),
                         context=screen_eval(ctx, "model x fold x effort x context"),
                         context_selection_only=screen_eval([r for r in ctx if not r["note"]],
                                                            "model x fold x effort x context, selection cells"))
    # bound check: rung - pass@n <= 0
    viol = []
    for s in out["cells"]:
        for r, d in s["rungs"].items():
            v = d["vs_passn"]
            if v and v["ci"][0] > 0:
                viol.append(dict(id=f"{s['model']}|{s['fold']}|{s['effort']}", rung=r, diff=v["diff"], ci=v["ci"],
                                 note=s["note"]))
    out["bound_violations"] = viol
    out["n_rung_checks"] = sum(len(s["rungs"]) for s in out["cells"])
    # rank correlations across (model, fold, effort)
    sel = [s for s in out["cells"] if not s["note"]]
    xs = dict(Pi=[s["Pi"]["mean"] for s in sel], R_n=[s["R_n"]["mean"] for s in sel],
              H_n=[s["H_n"]["mean"] for s in sel])
    ys = dict(best_vs_L1=[s["best_vs_L1"]["diff"] for s in sel], L1_L0=[s["L1-L0"]["diff"] for s in sel])
    out["spearman"] = {f"{a}~{b}": K.spearman(xa, yb) for a, xa in xs.items() for b, yb in ys.items()}
    # cheapness: Pi from 2 samples vs all
    out["pi_two_vs_all"] = dict(spearman=K.spearman([s["Pi"]["mean"] for s in out["cells"]],
                                                    [s["Pi_2samples"]["mean"] for s in out["cells"]]),
                                max_abs_diff=K.rnd(max(abs(s["Pi"]["mean"] - s["Pi_2samples"]["mean"])
                                                       for s in out["cells"])))
    K.dump(out, K.RESULTS / "screen.json")
    md = ["# Screen: within-question randomness and structure gains (screen.py)", "",
          "| model | fold | effort | Pi | H_n | R_n | MV-L0 | best | best-L1 [95% CI] | max rung-pass@n | note |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in out["cells"]:
        b = s["best_vs_L1"]
        mx = max(d["vs_passn"]["diff"] for d in s["rungs"].values())
        md.append(f"| {s['model']} | {s['fold']} | {s['effort']} | {s['Pi']['mean']:.3f} | {s['H_n']['mean']*100:.1f} "
                  f"| {s['R_n']['mean']*100:.1f} | {s['L1-L0']['diff']*100:+.1f} | {s['best_rung']} | "
                  f"{b['diff']*100:+.1f} [{b['ci'][0]*100:+.1f}, {b['ci'][1]*100:+.1f}] | {mx*100:+.1f} | "
                  f"{s['note'] or ''} |")
    md += ["", "## Screen (R_n < 3 pts => no rung beats L1 by 3 pts)", ""]
    for k, v in out["screen"].items():
        md.append(f"- {k}: {v}")
    md += ["", f"## Bound rung <= pass@n: {len(viol)} of {out['n_rung_checks']} rung checks exceed it beyond the CI",
           ""] + [f"- {v}" for v in viol]
    md += ["", "## Spearman across (model, fold, effort), selection cells", ""]
    md += [f"- {k}: {v}" for k, v in out["spearman"].items()]
    md += ["", f"## Pi from 2 samples vs all: {out['pi_two_vs_all']}"]
    (K.RESULTS / "screen.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=K.B_DEFAULT)
    main(ap.parse_args().B)
