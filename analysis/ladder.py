"""The benefit ladder L0-L4 per effort per fold. No API calls.

Unit = (context, n, question): every rung of a (fold, effort) is evaluated on the same 32 questions of the group.
  L0  SA x1                      mean correctness over the SA samples of the question (prescreen prompt)
  L1  CoT-SC, k = n              math: plurality vote over Math-Verify equivalence classes of the last boxed answer,
                                 averaged over ALL size-k subsets of the K samples (unbiased for SC-k; ties -> earliest
                                 sample; no boxed answer in the subset -> first sample).
                                 code: execution-based selection: cache/code_sc_signatures/<jobset>.jsonl holds
                                 {run_id, signature} = hash of the sample's outputs on the public examples (cluster,
                                 node_code.py / code_sc_sig.py); signatures play the role of answer classes (no
                                 program -> no vote). pass@k (oracle upper bound, 1 - C(K-c,k)/C(K,k)) is also reported.
      L1-tok                     SC at the token-matched k (MAS tokens per run / SA tokens per sample; linear
                                 interpolation between floor and ceil k per unit); also the cost-matched k.
  L2  homogeneous MAS (H-A05)    role batch, chain and star shapes (mean of the two shapes; shapes also separately)
  L3  role-specialised MAS (V)   topology batch, G0 and parallel graphs (mean; separately as L3-chain / L3-star)
  L3' CV-best role set           role batch, best of the specialised role sets by 50 random 16/16 splits
  L4  CV-best graph              topology batch, best of the 8 graphs by 50 random 16/16 splits
Paired differences vs L1 with the question-level bootstrap stratified by context; one-sided non-superiority test
(P1, H0: rung - L1 >= +3 pts); $/question per rung; Pareto sets per (fold, effort) and per fold across efforts.
E-pilot configurations (E1 minimal, E2 low, E6 F-medium, E7 P-medium) are added as labelled proxy rows.

Usage: python analysis/ladder.py [--out results/ladder_report.json]
"""
import argparse
import zlib
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as K      # noqa: E402
import variance as VA   # noqa: E402

DELTA = 0.03
EFFORTS = ("minimal", "low", "medium", "high")
MV_CACHE = K.CACHE / "mv_classes.json"
_mv = None


# ---------------------------------------------------------------------- SA samples
def _mv_cache():
    global _mv
    if _mv is None:
        _mv = json.loads(MV_CACHE.read_text()) if MV_CACHE.exists() else {}
    return _mv


def save_mv_cache():
    if _mv is not None:
        K.write_cache(MV_CACHE, lambda p: p.write_text(json.dumps(_mv)))


def mv_equal(a, b):
    if a == b:
        return True
    key = json.dumps([a, b])
    c = _mv_cache()
    if key not in c:
        from graders.math_grader import math_verify_equal
        try:
            c[key] = bool(math_verify_equal(a, "\\boxed{%s}" % b)[0])
        except Exception:  # noqa: BLE001
            c[key] = False
    return c[key]


def answer_classes(boxes):
    """Class label per sample (None when no boxed answer); greedy, first member is the representative (as in
    mas.effort_analysis.sc_curves)."""
    reps, lab = [], []
    for b in boxes:
        if not b:
            lab.append(None)
            continue
        for k, r in enumerate(reps):
            if mv_equal(r, b) or mv_equal(b, r):
                lab.append(k)
                break
        else:
            reps.append(b)
            lab.append(len(reps) - 1)
    return lab


def code_signatures(jobset):
    p = K.CACHE / "code_sc_signatures" / f"{jobset}.jsonl"
    if not p.exists():
        return None
    out = {}
    for line in p.read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            out[d["run_id"]] = d.get("signature")
    return out


def sa_units(fold, effort, model="nano"):
    """{(ctx, q): dict(scores[K], labels[K] or None, cost, tok, bench)} for the SA entry; plus meta."""
    es = K.entries("sa", effort, model, fold)
    if not es:
        return {}, dict(status="not registered")
    info = {}
    rows, used = K.entry_rows(es[0], info=info)
    rows = [r for r in rows if r["single"] and r["score"] is not None]
    if not rows:
        return {}, dict(status="pending", sources=[s["jobset"] for s in es[0]["sources"]])
    by = defaultdict(list)
    for r in rows:
        by[(r["ctx"], r["q"])].append(r)
    sigs = {js: code_signatures(js) for js in used}
    from graders.extract import last_boxed
    out = {}
    for u, rs in by.items():
        rs = sorted(rs, key=lambda r: r["rep"])
        bench = rs[0]["bench"]
        if bench in K.MATH_BENCH:
            boxes = [(last_boxed(r["final_text"] or "") or "").strip() or None for r in rs]
            labels = answer_classes(boxes)
        elif bench in K.QA_BENCH:          # fold Q: plurality over normalised answer strings, ties -> earliest sample
            labels = [K.qa_label(r["final_text"]) for r in rs]
        else:
            sg = sigs.get(rs[0]["source"])
            labels = [sg.get(r["run_id"]) for r in rs] if sg else None
        out[u] = dict(scores=np.array([r["score"] for r in rs], dtype=float), labels=labels,
                      cost=float(np.mean([r["cost"] for r in rs])), tok=float(np.mean([r["tok"] for r in rs])),
                      bench=bench, K=len(rs))
    save_mv_cache()
    return out, dict(status="partial" if info.get("partial") else "available", sources=used, n_units=len(out),
                     coverage=info.get("chosen"),
                     K=dict(sorted(((str(k), v) for k, v in
                                    __import__("collections").Counter(x["K"] for x in out.values()).items()))))


def sc_acc(scores, labels, k):
    """Mean accuracy of plurality vote over all size-k subsets (labels None -> not computable)."""
    n = len(scores)
    if labels is None or k > n:
        return None
    accs = []
    for sub in combinations(range(n), k):
        cand = [i for i in sub if labels[i] is not None]
        if not cand:
            accs.append(scores[sub[0]])
            continue
        cnt = defaultdict(list)
        for i in cand:
            cnt[labels[i]].append(i)
        best = sorted(cnt.values(), key=lambda v: (-len(v), v[0]))[0]
        accs.append(scores[best[0]])
    return float(np.mean(accs))


def pass_at_k(scores, k):
    n, c = len(scores), int(round(float(np.sum(scores >= 1.0))))
    if k > n:
        return None
    return 1.0 - K.comb(n - c, k) / K.comb(n, k)


def mv_binary(scores, k):
    """Unbiased estimate of P(Bin(k, p_q) > k/2) (+ 0.5 P(= k/2)) from the K samples (hypergeometric)."""
    n, c = len(scores), int(round(float(np.sum(scores >= 1.0))))
    if k > n:
        return None
    tot = K.comb(n, k)
    s = 0.0
    for j in range(0, k + 1):
        w = K.comb(c, j) * K.comb(n - c, k - j) / tot
        s += w * (1.0 if 2 * j > k else 0.5 if 2 * j == k else 0.0)
    return s


# ---------------------------------------------------------------------- MAS rungs
def _sub_cell(c, keep_kinds):
    ix = [i for i, k in enumerate(c.kinds) if k in keep_kinds]
    if len(ix) < 2:
        return None
    return VA.Cell(c.key, c.gkey, c.fold, c.effort, c.lever, c.ctx, c.n, [c.labels[i] for i in ix],
                   [c.kinds[i] for i in ix], c.Y[ix], c.R[ix], np.zeros((0, 4)), c.cost[ix], c.tok[ix], c.qs)


def mas_rungs(fold, effort, model="nano"):
    """{rung: {unit: quality}}, {rung: {unit: $/run}}, {rung: {unit: tokens/run}}, meta."""
    Q, Cc, T, meta = defaultdict(dict), defaultdict(dict), defaultdict(dict), {}
    es = K.entries("topology", effort, model, fold)
    trows = []
    if es:
        tinfo = {}
        trows, used = K.entry_rows(es[0], info=tinfo)
        cells = VA.topology_cells(trows, fold, effort) if trows else []
        meta["topology"] = dict(sources=used, n_cells=len(cells),
                                status="partial" if tinfo.get("partial") else "available") if cells else dict(status="pending")
        for c in cells:
            for fam, rung in (("G0", "L3-chain"), ("parallel", "L3-star")):
                i = c.idx(fam)
                if i is None:
                    continue
                for j, q in enumerate(c.qs):
                    u = (c.ctx, c.n, q)
                    Q[rung][u], Cc[rung][u], T[rung][u] = c.Y[i, j], c.cost[i, j], c.tok[i, j]
            _, per_q = VA.cv_best_vs_default(c, "G0", seed=zlib.crc32(str(c.key).encode()))
            for q, (y, cost) in (per_q or {}).items():
                Q["L4"][(c.ctx, c.n, q)], Cc["L4"][(c.ctx, c.n, q)] = y, cost
    es = K.entries("role", effort, model, fold)
    if es:
        rinfo = {}
        rrows, used = K.entry_rows(es[0], info=rinfo)
        cells = VA.role_cells(rrows, trows, fold, effort) if rrows else []
        meta["role"] = dict(sources=used, n_cells=len(cells),
                            status="partial" if rinfo.get("partial") else "available") if cells else dict(status="pending")
        for c in cells:
            shape = c.key[-1]
            i = c.idx("H")
            if i is not None:
                for j, q in enumerate(c.qs):
                    u = (c.ctx, c.n, q)
                    Q[f"L2-{shape}"][u], Cc[f"L2-{shape}"][u], T[f"L2-{shape}"][u] = c.Y[i, j], c.cost[i, j], c.tok[i, j]
            sc = _sub_cell(c, ("V", "spec"))
            if sc is not None:
                _, per_q = VA.cv_best_vs_default(sc, "V", seed=zlib.crc32(str(c.key).encode()))
                for q, (y, cost) in (per_q or {}).items():
                    Q[f"L3p-{shape}"][(c.ctx, c.n, q)], Cc[f"L3p-{shape}"][(c.ctx, c.n, q)] = y, cost
    for a, b, out in (("L3-chain", "L3-star", "L3"), ("L2-chain", "L2-star", "L2"), ("L3p-chain", "L3p-star", "L3p")):
        for u in set(Q[a]) & set(Q[b]):
            Q[out][u] = (Q[a][u] + Q[b][u]) / 2
            Cc[out][u] = (Cc[a][u] + Cc[b][u]) / 2
            if u in T[a] and u in T[b]:
                T[out][u] = (T[a][u] + T[b][u]) / 2
    # E-pilot proxies (G0 / parallel at a per-node effort map, n = 4)
    for ent in K.entries("effort_pilot", effort, model, fold):
        rows, used = K.entry_rows(ent)
        tag = ent.get("label", "").split()[0]
        for r in rows:
            if r["score"] is None:
                continue
            st = "chain" if r["family"] == "G0" else "star" if r["family"] == "parallel" else None
            if st is None:
                continue
            u = (r["ctx"], r["n"], r["q"])
            Q.setdefault(f"P:{tag}-{st}", {}).setdefault(u, []).append(r["score"])
            Cc.setdefault(f"P:{tag}-{st}", {}).setdefault(u, []).append(r["cost"])
            T.setdefault(f"P:{tag}-{st}", {}).setdefault(u, []).append(r["tok"])
        meta.setdefault("proxies", {})[tag] = dict(label=ent.get("label"), proxy=ent.get("proxy"), sources=used)
    for d in (Q, Cc, T):
        for rung in [k for k in d if k.startswith("P:")]:
            d[rung] = {u: float(np.mean(v)) if isinstance(v, list) else v for u, v in d[rung].items()}
    for tag in (meta.get("proxies") or {}):
        a, b = f"P:{tag}-chain", f"P:{tag}-star"
        for u in set(Q.get(a, {})) & set(Q.get(b, {})):
            Q.setdefault(f"P:{tag}", {})[u] = (Q[a][u] + Q[b][u]) / 2
            Cc.setdefault(f"P:{tag}", {})[u] = (Cc[a][u] + Cc[b][u]) / 2
            T.setdefault(f"P:{tag}", {})[u] = (T[a][u] + T[b][u]) / 2
    return Q, Cc, T, meta


# ---------------------------------------------------------------------- ladder per (fold, effort)
def pareto(points):
    for p in points:
        p["pareto"] = not any(o["quality"] >= p["quality"] and o["usd_per_question"] <= p["usd_per_question"]
                              and (o["quality"] > p["quality"] or o["usd_per_question"] < p["usd_per_question"])
                              for o in points if o is not p)
    return points


def ladder_cell(fold, effort, model="nano", B=K.B_DEFAULT):
    sa, sa_meta = sa_units(fold, effort, model)
    Q, Cc, T, mmeta = mas_rungs(fold, effort, model)
    rep = dict(fold=fold, effort=effort, sa=sa_meta, mas=mmeta)
    # units: every (ctx, n, q) with a MAS rung or (if no MAS data) SA with n = 4
    units = set()
    for rung, d in Q.items():
        units |= set(d)
    if not units:
        units = {(c, 4, q) for c, q in sa}
    is_code = fold == "C"
    # SA-derived rungs
    for (ctx, n, q) in list(units):
        x = sa.get((ctx, q))
        if x is None:
            continue
        u = (ctx, n, q)
        Q["L0"][u] = float(x["scores"].mean())
        Cc["L0"][u], T["L0"][u] = x["cost"], x["tok"]
        for k in range(1, x["K"] + 1):
            v = sc_acc(x["scores"], x["labels"], k)
            if v is not None:
                Q[f"SC-k{k}"][u] = v
                Cc[f"SC-k{k}"][u] = k * x["cost"]
            pk = pass_at_k(x["scores"], k)
            Q[f"pass@{k}"][u] = pk
            Cc[f"pass@{k}"][u] = k * x["cost"]
        kk = min(n, x["K"])
        if n <= x["K"]:
            if f"SC-k{n}" in Q and u in Q[f"SC-k{n}"]:
                Q["L1"][u], Cc["L1"][u] = Q[f"SC-k{n}"][u], n * x["cost"]
            Q["L1-pass@k-upper"][u], Cc["L1-pass@k-upper"][u] = pass_at_k(x["scores"], n), n * x["cost"]
        else:
            rep.setdefault("notes", []).append(f"n={n} > K={x['K']} samples for {ctx}: L1 uses k={kk}")
        # token- and cost-matched k (vs L3 of the same unit)
        if u in T.get("L3", {}) and x["tok"] > 0:
            for tag, ratio in (("tok", T["L3"][u] / x["tok"]), ("cost", Cc["L3"][u] / x["cost"] if x["cost"] else None)):
                if ratio is None:
                    continue
                kt = min(max(ratio, 1.0), float(x["K"]))
                kf, kc = int(np.floor(kt)), int(np.ceil(kt))
                a, b = sc_acc(x["scores"], x["labels"], kf), sc_acc(x["scores"], x["labels"], kc)
                if a is not None and b is not None:
                    w = kt - kf
                    Q[f"L1-{tag}"][u] = (1 - w) * a + w * b
                    Cc[f"L1-{tag}"][u] = kt * x["cost"]
                    T.setdefault(f"k_{tag}", {})[u] = kt
    # summaries
    order = ["L0", "L1", "L1-tok", "L1-cost", "L1-pass@k-upper", "L2", "L2-chain", "L2-star", "L3", "L3-chain",
             "L3-star", "L3p", "L3p-chain", "L3p-star", "L4"]
    order += sorted(k for k in Q if k.startswith("P:"))
    order += sorted((k for k in Q if k.startswith("SC-k")), key=lambda s: int(s[4:]))
    rungs = {}
    lu = set(Q.get("L1") or Q.get("L0") or {}) if sa_meta.get("status") == "available" else set()
    # ladder units: where the (complete) SA reference exists
    rep["n_ladder_units"] = len(lu)
    for r in order:
        d = Q.get(r) or {}
        if not d:
            rungs[r] = dict(status="pending")
            continue
        dl = {u: v for u, v in d.items() if u in lu} if lu else d
        if not dl:
            dl = d
        m = K.mean_ci_units(dl, B=B, seed=1)
        if len(dl) != len(d):
            m["all_units"] = K.mean_ci_units(d, B=B, seed=1)
        d = dl
        m["usd_per_question"] = K.rnd(np.mean([Cc[r][u] for u in d if u in Cc.get(r, {})]), 6) if Cc.get(r) else None
        if r in T and T[r]:
            m["tok_per_question"] = K.rnd(np.mean(list(T[r].values())), 0)
        rungs[r] = m
    for tag in ("tok", "cost"):
        if T.get(f"k_{tag}"):
            rep[f"k_{tag}_matched_mean"] = K.rnd(np.mean(list(T[f"k_{tag}"].values())), 2)
    rep["rungs"] = rungs
    # paired differences vs L1 (and successive rungs)
    ref = "L1"
    if is_code and not Q.get("L1"):
        rep["L1_status"] = "pending code SC selection (cluster); bounds: L1 >= SA x1 (L0) and L1 <= pass@k"
    diffs = {}
    for r in [x for x in order if x not in ("L1", "L0", "L1-pass@k-upper") and not x.startswith("SC-k")]:
        if Q.get(r) and Q.get(ref):
            diffs[f"{r}-L1"] = K.paired_units(Q[r], Q[ref], B=B, seed=2, delta=DELTA, CA=Cc.get(r), CB=Cc.get(ref))
        if is_code and Q.get(r) and r.startswith(("L2", "L3", "L4", "P:")):
            diffs[f"{r}-L0 (C: conservative bound for L1)"] = K.paired_units(Q[r], Q["L0"], B=B, seed=2, delta=DELTA,
                                                                          CA=Cc.get(r), CB=Cc.get("L0")) if Q.get("L0") else None
            diffs[f"{r}-pass@k (C: anti-conservative bound for L1)"] = K.paired_units(
                Q[r], Q["L1-pass@k-upper"], B=B, seed=2, delta=DELTA) if Q.get("L1-pass@k-upper") else None
    for a, b in (("L1", "L0"), ("L2", "L1"), ("L3", "L2"), ("L4", "L3"), ("L3p", "L3"), ("L3-star", "L3-chain"),
                 ("L2-star", "L2-chain"), ("L3", "L0"), ("L2", "L0"), ("L4", "L0"), ("L2-star", "L1"), ("L2-chain", "L1")):
        if Q.get(a) and Q.get(b):
            diffs[f"{a}-{b}"] = K.paired_units(Q[a], Q[b], B=B, seed=3, CA=Cc.get(a), CB=Cc.get(b))
    for tag in [k[2:] for k in Q if k.startswith("P:") and "-" not in k[2:]]:
        for a, b in ((f"P:{tag}-star", f"P:{tag}-chain"), (f"P:{tag}", "L0"), (f"P:{tag}-chain", "L0"),
                     (f"P:{tag}-star", "L0")):
            if Q.get(a) and Q.get(b):
                diffs[f"{a}-{b}"] = K.paired_units(Q[a], Q[b], B=B, seed=4, CA=Cc.get(a), CB=Cc.get(b))
    rep["diffs"] = {k: v for k, v in diffs.items() if v}
    # P1 (medium only is primary; computed at every effort as a trend)
    p1 = diffs.get("L3-L1")
    complete = sa_meta.get("status") == "available" and (mmeta.get("topology") or {}).get("status") == "available"
    rep["complete"] = complete
    rep["P1"] = dict(statistic="L3 - L1 (one-sided non-superiority, H0: >= +3 pts)",
                     value=p1, p=p1.get("p_nonsuperiority") if p1 else None,
                     status=("available" if complete else "partial") if p1 else "pending")
    if is_code and not p1:
        cons = diffs.get("L3-L0 (C: conservative bound for L1)")
        rep["P1"]["provisional_with_L1=L0"] = cons
    # Pareto within (fold, effort)
    pts = []
    for r, m in rungs.items():
        virtual = r in ("L2", "L3", "L3p", "SC-k1", "L1") or (r.startswith("P:") and "-" not in r[2:])
        if m.get("mean") is not None and m.get("usd_per_question") is not None and not r.startswith("pass@") \
                and r != "L1-pass@k-upper" and not virtual:
            pts.append(dict(rung=r, effort=effort, quality=m["mean"], usd_per_question=m["usd_per_question"]))
    rep["pareto"] = pareto(pts)
    rep["_Q"], rep["_C"] = Q, Cc
    return rep


def run(model="nano", B=K.B_DEFAULT, efforts=EFFORTS):
    out = dict(model=model, delta=DELTA, folds={})
    for fold in K.ALL_FOLDS:
        F = {}
        for e in efforts:
            F[e] = ladder_cell(fold, e, model, B)
        allpts = [dict(p) for e in F.values() for p in e["pareto"]]
        out["folds"][fold] = dict(by_effort=F, pareto_across_efforts=[p for p in pareto(allpts) if p["pareto"]])
        # H4: SC gain across efforts and equal-cost comparisons
        h4 = {}
        for e, R in F.items():
            d = R["diffs"].get("L1-L0")
            if d:
                h4[f"L1-L0@{e}"] = d
        out["folds"][fold]["H4_sc_gain"] = h4
    return out


def strip(rep):
    """Drop the per-unit tables (kept in memory for other modules) before JSON output."""
    r = dict(rep, folds={})
    for fold, f in rep["folds"].items():
        r["folds"][fold] = dict(f, by_effort={e: {k: v for k, v in R.items() if not k.startswith("_")}
                                              for e, R in f["by_effort"].items()})
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="nano")
    ap.add_argument("--B", type=int, default=K.B_DEFAULT)
    ap.add_argument("--out", default=str(K.RESULTS / "ladder_report.json"))
    a = ap.parse_args()
    rep = run(a.model, a.B)
    for fold, f in rep["folds"].items():
        for e, R in f["by_effort"].items():
            print(f"== {fold} {e}: SA {R['sa'].get('status')} MAS {R['mas']}")
            for r, m in R["rungs"].items():
                if m.get("mean") is not None and not r.startswith("SC-k"):
                    print(f"   {r:18s} {m['mean']:.3f} {m['ci']} n={m['n_units']} ${m.get('usd_per_question')}")
            for k, d in R["diffs"].items():
                print(f"   {k:45s} {d['diff']:+.3f} {d['ci']} p_ns={d.get('p_nonsuperiority')}")
    K.dump(strip(rep), a.out)
    print("wrote", a.out)
