"""Theory quantities of the four propositions (P1-P4 below) from the runs of the registry. No API calls.

Per (fold, effort), with 95% intervals from the question-level bootstrap stratified by context:
  P1  p_q from SA x K (p_hat = mean correctness of the K samples) and from SOURCE nodes pooled across graphs/roles;
      polarisation index Pi = E_q[p(1-p)], unbiased: mean_q K/(K-1) p_hat(1-p_hat); share of questions with
      p_hat in [0.2, 0.8] ("unpolarised share"); H_k = E_q[1 - (1-p_q)^k - p_q] (unbiased hypergeometric
      estimate of (1-p)^k) and its bound (k-1) Pi; binary majority-vote prediction E_q P(Bin(k, p_q) > k/2)
      (+ half the ties) vs observed CoT-SC (plurality over answer classes) and vs every ladder gain over L0.
  P2  rho = Var_q(p_q) / (p_bar (1 - p_bar)) (unbiased Var_q(p) = var(p_hat) - mean p_hat(1-p_hat)/(K-1)),
      checked numerically against (i) 1 - Pi / (p_bar(1-p_bar)) and (ii) the pooled phi correlation between
      independent SA samples; k_eff = k / (1 + (k-1) rho) for k = 4, 7. Node-level rho (sources) from node_level.
  P3  m(G) = number of answering (P/A) source nodes of each graph; between-graph SD upper bound
      (m_max - 1) Pi / 2 per cell (Pi from the SA samples of the context; source-node Pi as a variant) vs the
      observed sqrt(var_a^topo) (variance.py); w_self = 1 - copy rate and rescue rate come from node_level.
  P4  role-diversity metrics come from role_diversity; var_a^role / var_ab^role from variance.
H3e: Spearman(rho_ctx, gain_ctx) across (fold, effort, context) cells for the SC gain (L1 - L0) and the MAS gain
(L3 - L0).

Usage: python analysis/theory.py   (normally called from run_all.py)
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as K      # noqa: E402
import ladder as LD     # noqa: E402

KS = (2, 3, 4, 5, 7, 8)


def _hk_unbiased(c, n, k):
    if k > n:
        return None
    p = c / n
    return 1.0 - K.comb(n - c, k) / K.comb(n, k) - p


def sa_quantities(sa):
    """Per-unit vectors from ladder.sa_units output."""
    units = sorted(sa)
    Kq = np.array([sa[u]["K"] for u in units], dtype=float)
    c = np.array([float(np.sum(sa[u]["scores"] >= 1.0)) for u in units])
    return units, Kq, c


def _stats_from(Kq, c, ks=KS, sa=None, units=None, idx=None):
    if idx is None:
        idx = np.arange(len(Kq))
    Kq, c = Kq[idx], c[idx]
    ok = Kq >= 2
    p = c / Kq
    pbar = float(p.mean())
    Pi = float(np.mean((Kq[ok] / (Kq[ok] - 1)) * p[ok] * (1 - p[ok])))
    varp = float(np.var(p) - np.mean(p[ok] * (1 - p[ok]) / (Kq[ok] - 1)))
    denom = pbar * (1 - pbar)
    out = dict(p_bar=pbar, Pi=Pi, unpolarised_share=float(np.mean((p >= 0.2) & (p <= 0.8))),
               share_p0=float(np.mean(p == 0)), share_p1=float(np.mean(p == 1)),
               var_q_p=varp, rho_identity=varp / denom if denom > 0 else None,
               rho_from_Pi=1 - Pi / denom if denom > 0 else None)
    # pooled phi between independent samples i != j of the same question: (E[x_i x_j] - p_bar^2) / p_bar(1-p_bar)
    exy = np.mean(np.where(Kq >= 2, c * (c - 1) / np.maximum(Kq * (Kq - 1), 1), np.nan)[ok])
    out["rho_phi_samples"] = (exy - pbar ** 2) / denom if denom > 0 else None
    for k in ks:
        hk = [_hk_unbiased(int(ci), int(ni), k) for ci, ni in zip(c, Kq)]
        hk = [h for h in hk if h is not None]
        if len(hk) == len(c):
            out[f"H_{k}"] = float(np.mean(hk))
            out[f"bound_{k}"] = (k - 1) * Pi
            mv = [LD.mv_binary(np.r_[np.ones(int(ci)), np.zeros(int(ni - ci))], k) for ci, ni in zip(c, Kq)]
            out[f"MV_pred_gain_{k}"] = float(np.mean(mv)) - pbar
    if out["rho_identity"] is not None:
        for k in (4, 7):
            out[f"k_eff_{k}"] = k / (1 + (k - 1) * out["rho_identity"])
    return out


def boot(fn, units, B=1000, seed=0):
    strata = defaultdict(list)
    for i, u in enumerate(units):
        strata[u[0]].append(i)
    strata = [np.array(v) for v in strata.values()]
    res = defaultdict(list)
    for ix in K.strat_boot_index(strata, B, seed):
        for k, v in fn(ix).items():
            res[k].append(v)
    return {k: K.rnd(K.pct_ci(v), 4) for k, v in res.items() if any(x is not None for x in v)}


def sa_theory(fold, effort, model="nano", B=1000):
    sa, meta = LD.sa_units(fold, effort, model)
    if not sa:
        return dict(status=meta.get("status", "pending"), sources=meta.get("sources"))
    units, Kq, c = sa_quantities(sa)
    est = _stats_from(Kq, c)
    out = {k: K.rnd(v, 5) for k, v in est.items()}
    out["ci"] = boot(lambda ix: _stats_from(Kq, c, idx=ix), units, B)
    out.update(n_questions=len(units), K=meta.get("K"), sources=meta.get("sources"), status=meta.get("status"),
               coverage=meta.get("coverage"))
    # observed SC gains (plurality) for comparison with H_k and the MV prediction (math)
    if all(sa[u]["labels"] is not None for u in units):
        for k in KS:
            v = [LD.sc_acc(sa[u]["scores"], sa[u]["labels"], k) for u in units]
            if all(x is not None for x in v):
                out[f"SC_obs_gain_{k}"] = K.rnd(float(np.mean(v)) - est["p_bar"], 5)
    # pooled-within-context phi between samples (as the node-level rho is pooled within context)
    byc = defaultdict(list)
    for i, u in enumerate(units):
        byc[u[0]].append(i)
    rc = []
    for ctx, ix in byc.items():
        s = _stats_from(Kq, c, idx=np.array(ix))
        if s["rho_phi_samples"] is not None and np.isfinite(s["rho_phi_samples"]):
            rc.append((s["rho_phi_samples"], len(ix), s["rho_identity"], ctx, s["Pi"], s["p_bar"]))
    if rc:
        w = sum(x[1] for x in rc)
        out["rho_phi_within_context"] = K.rnd(sum(x[0] * x[1] for x in rc) / w, 4)
        out["per_context"] = {x[3]: dict(rho=K.rnd(x[2], 4), Pi=K.rnd(x[4], 4), p_bar=K.rnd(x[5], 4), n=x[1]) for x in rc}
    return out


def source_pi(nodes):
    """Pi and rho identity from source-node correctness pooled per (ctx, q) across graphs / roles / repeats."""
    by = defaultdict(list)
    for x in nodes:
        if x["n_preds"] == 0 and x["type"] != "F" and x["correct"] is not None:
            by[(x["ctx"], x["q"])].append(x["correct"])
    units = sorted(u for u, v in by.items() if len(v) >= 2)
    if not units:
        return dict(status="pending")
    Kq = np.array([len(by[u]) for u in units], dtype=float)
    c = np.array([sum(by[u]) for u in units], dtype=float)
    est = _stats_from(Kq, c, ks=())
    out = {k: K.rnd(v, 5) for k, v in est.items()}
    out["ci"] = boot(lambda ix: _stats_from(Kq, c, ks=(), idx=ix), units, 500)
    out.update(n_questions=len(units), mean_K=K.rnd(Kq.mean(), 1))
    return out


def m_of_graph(graph, types):
    """Answering (P/A) source nodes of the graph; types = {role: type} from the run's calls."""
    preds = {v: 0 for v in graph["nodes"]}
    for a, b in graph["edges"]:
        preds[b] += 1
    return sum(1 for v in graph["nodes"] if preds[v] == 0 and types.get(v) in ("P", "A"))


def graph_m_table(rows):
    """{(group, graph hash): m(G)} from topology rows."""
    out = {}
    for r in rows:
        if r["graph"] and r["calls"]:
            k = (r["group"], r["graph"]["hash"])
            if k not in out:
                out[k] = (m_of_graph(r["graph"], {c["role"]: c["type"] for c in r["calls"]}), r["family"], r["ctx"], r["n"])
    return out


def between_graph_bound(fold, effort, var_rep, sa_th, model="nano"):
    """Per-cell bound (m_max - 1) Pi_ctx / 2 vs observed sqrt(var_a); Pi from SA (context-level if available,
    else fold-level)."""
    es = K.entries("topology", effort, model, fold)
    if not es:
        return dict(status="not registered")
    rows, used = K.entry_rows(es[0])
    if not rows:
        return dict(status="pending")
    mt = graph_m_table(rows)
    fam_m = defaultdict(list)
    cells = defaultdict(list)
    for (g, h), (m, fam, ctx, n) in mt.items():
        fam_m[fam].append(m)
        cells[(g, ctx, n)].append(m)
    out = dict(m_by_family={f: K.rnd(float(np.mean(v)), 2) for f, v in sorted(fam_m.items())})
    pooled = ((var_rep or {}).get("pooled") or {})
    if sa_th.get("status") not in ("available", "partial") or sa_th.get("Pi") is None:
        out["status"] = "pending SA Pi at this effort"
        out["observed_sd_pts"] = pooled.get("var_a_sd_pts")
        return out
    per_ctx = sa_th.get("per_context") or {}
    bounds = []
    for (g, ctx, n), ms in cells.items():
        Pi = (per_ctx.get(ctx) or {}).get("Pi")
        src = "context"
        if Pi is None:
            Pi, src = sa_th["Pi"], "fold"
        bounds.append(dict(group=g, ctx=ctx, n=n, m_max=max(ms), m_min=min(ms), Pi=Pi,
                           sd_bound=(max(ms) - 1) * Pi / 2, range_bound=(max(ms) - 1) * Pi,
                           Pi_source=src))
    if not bounds:
        out["status"] = "no cells"
        return out
    partial = sa_th.get("status") == "partial" or (var_rep or {}).get("status") == "partial"
    out.update(status="partial" if partial else "available", sources=used, n_cells=len(bounds),
               sd_bound_mean_pts=K.rnd(100 * np.mean([b["sd_bound"] for b in bounds]), 2),
               sd_bound_rms_pts=K.rnd(100 * np.sqrt(np.mean([b["sd_bound"] ** 2 for b in bounds])), 2),
               observed_sd_pts=pooled.get("var_a_sd_pts"), observed_sd_upper_pts=pooled.get("var_a_sd_pts_upper"),
               observed_V_obs_sd_pts=K.rnd(100 * np.sqrt(max(pooled.get("V_obs") or 0, 0)), 2),
               bound_uses_Pi="SA context-level where the context has SA samples, else the fold mean",
               per_cell=[{k: K.rnd(v, 4) for k, v in b.items()} for b in bounds])
    return out


def ladder_gain_vs_bound(lad_cell, sa_th):
    """Observed ladder gains over L0 next to H_k (k = n) and the MV prediction (Figure T1)."""
    if not lad_cell or sa_th.get("status") not in ("available", "partial"):
        return dict(status="pending")
    d = lad_cell.get("diffs", {})
    out = dict(status=sa_th.get("status"), H_4=sa_th.get("H_4"), H_7=sa_th.get("H_7"), bound_4=sa_th.get("bound_4"), bound_7=sa_th.get("bound_7"),
               MV_pred_gain_4=sa_th.get("MV_pred_gain_4"), MV_pred_gain_7=sa_th.get("MV_pred_gain_7"),
               SC_obs_gain_4=sa_th.get("SC_obs_gain_4"), SC_obs_gain_7=sa_th.get("SC_obs_gain_7"))
    for r in ("L1", "L2", "L3", "L4"):
        x = d.get(f"{r}-L0")
        if x is None and r == "L1":
            x = d.get("L1-L0")
        if x:
            out[f"{r}_minus_L0"] = dict(diff=x["diff"], ci=x["ci"])
    for k, x in d.items():
        if k.startswith("P:") and k.endswith("-L0") and k.count("-") == 1:
            out[f"{k[:-3]}_minus_L0"] = dict(diff=x["diff"], ci=x["ci"])
    return out


def h3e(sa_by, lad_by):
    """Spearman(rho_ctx, gain_ctx) across (fold, effort, context) cells."""
    pts_sc, pts_mas = [], []
    for (fold, e), th in sa_by.items():
        lc = lad_by.get((fold, e))
        if th.get("status") != "available" or not lc:
            continue                      # partial (still-running) cells are excluded
        Q = lc.get("_Q", {})
        for ctx, pc in (th.get("per_context") or {}).items():
            def gain(a, b):
                us = [u for u in Q.get(a, {}) if u[0] == ctx and u in Q.get(b, {})]
                return float(np.mean([Q[a][u] - Q[b][u] for u in us])) if us else None
            g1, g3 = gain("L1", "L0"), gain("L3", "L0")
            if g1 is not None and pc.get("rho") is not None:
                pts_sc.append((pc["rho"], g1, fold, e, ctx))
            if g3 is not None and pc.get("rho") is not None:
                pts_mas.append((pc["rho"], g3, fold, e, ctx))
    out = {}
    for name, pts in (("rho_vs_SC_gain", pts_sc), ("rho_vs_L3_gain", pts_mas)):
        out[name] = dict(spearman=K.spearman([p[0] for p in pts], [p[1] for p in pts]),
                         cells=[dict(fold=p[2], effort=p[3], ctx=p[4], rho=K.rnd(p[0]), gain=K.rnd(p[1])) for p in pts])
    out["note"] = ("rho per context from the SA samples (identity estimator); prediction (H3e): Spearman < 0. "
                   "Node-level (source) rho per context is added when T-min/T-med are in.")
    return out
