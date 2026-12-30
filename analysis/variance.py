"""Closed-form structural variance decomposition for both levers. No API calls.

Cell = (context, n, effort, lever[, shape]); structures s = graphs (topology lever) or role sets (role lever);
y_sqr = mu + a_s + b_q + (ab)_sq + e_sqr, every structure of a cell sees the same q questions.

Per cell (Y = S x Q matrix of cell means over repeats, R = repeat counts, h = mean(1/R)):
  var_e   = mean over r=2 pairs of (y1 - y2)^2 / 2                                  (single-run noise)
  V_obs   = ddof=1 variance over s of question-centred structure means;  E = var_a + var_ab/q + h var_e/q
  X       = matched-question MSD/2 between different structures, de-noised:
            X = mean_q var_s(Y[:, q]) - h var_e;                         E = var_a + var_ab
            (equivalently (MSD_cross - MSD_same)/2, using every run)
  var_ab  = (X - V_obs + h var_e / q) / (1 - 1/q)
  var_a   = X - var_ab
  R       = V_obs / (h var_e / q)
Pooled per fold = mean over cells (estimators are linear, so this equals the pooled closed form); 95% intervals by
group (cell) bootstrap. Also: permutation test (shuffle structures within each question; statistic = pooled V_obs),
CV best-vs-default (50 random 16/16 splits per cell, both directions, random tie-break), family effects (topology),
parallel - G0, and for the role lever specialised (default V) - homogeneous (H-A05) and mean(specialised) - H.
Across effort levels: group-level paired bootstrap (the same (context, n[, shape]) groups resampled jointly in every
effort), differences, DiD and OLS trend over the effort index.

Usage: python analysis/variance.py [--model nano] [--out results/variance_report.json]
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as K  # noqa: E402

N_SPLITS = 50


# ---------------------------------------------------------------------- cells
class Cell:
    def __init__(self, key, gkey, fold, effort, lever, ctx, n, labels, kinds, Y, R, pairs, cost, tok, qs):
        self.key, self.gkey, self.fold, self.effort, self.lever = key, gkey, fold, effort, lever
        self.ctx, self.n = ctx, n
        self.labels = labels            # structure ids
        self.kinds = kinds              # per structure: family (topology) or role-set kind
        self.Y, self.R, self.pairs, self.cost, self.tok, self.qs = Y, R, pairs, cost, tok, qs

    @property
    def S(self):
        return self.Y.shape[0]

    @property
    def Q(self):
        return self.Y.shape[1]

    def idx(self, kind):
        k = [i for i, x in enumerate(self.kinds) if x == kind]
        return k[0] if k else None


def _mk_cells(rows, key_fn, sid_fn, kind_fn, lever, fold, effort, min_cover=0.8):
    """Group rows into cells; keep structures covering >= min_cover of the cell's questions, then the intersection."""
    by = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    meta, kinds = {}, {}
    for r in rows:
        if r["score"] is None:
            continue
        k = key_fn(r)
        if k is None:
            continue
        s = sid_fn(r)
        by[k][s][r["q"]].append(r)
        kinds[(k, s)] = kind_fn(r)
        meta[k] = (r["ctx"], r["n"])
    cells = []
    for k, d in by.items():
        allq = set().union(*[set(v) for v in d.values()])
        keep = [s for s, v in d.items() if len(v) >= min_cover * len(allq)]
        if len(keep) < 2:
            continue
        qs = sorted(set.intersection(*[set(d[s]) for s in keep]))
        if len(qs) < 4:
            continue
        keep = sorted(keep, key=lambda s: (str(kinds[(k, s)]), str(s)))
        S, Q = len(keep), len(qs)
        Y, Rm, Cm, Tm = np.zeros((S, Q)), np.zeros((S, Q)), np.zeros((S, Q)), np.zeros((S, Q))
        pairs = []
        for i, s in enumerate(keep):
            for j, q in enumerate(qs):
                rs = sorted(d[s][q], key=lambda r: r["rep"])
                sc = [r["score"] for r in rs]
                Y[i, j] = np.mean(sc)
                Rm[i, j] = len(sc)
                Cm[i, j] = np.mean([r["cost"] for r in rs])
                Tm[i, j] = np.mean([r["tok"] for r in rs])
                if len(sc) >= 2:
                    pairs.append((i, j, sc[0], sc[1]))
        ctx, n = meta[k]
        gkey = (ctx, n) + tuple(k[2:]) if isinstance(k, tuple) and len(k) > 2 else (ctx, n)
        cells.append(Cell(k, gkey, fold, effort, lever, ctx, n, keep, [kinds[(k, s)] for s in keep], Y, Rm,
                          np.array(pairs, dtype=float).reshape(-1, 4), Cm, Tm, qs))
    return sorted(cells, key=lambda c: str(c.key))


def topology_cells(rows, fold, effort):
    rows = [r for r in rows if not r["single"] and r["graph"] and not role_set_of(r)]
    return _mk_cells(rows, key_fn=lambda r: (r["group"], r["block"]), sid_fn=lambda r: r["graph"]["hash"],
                     kind_fn=lambda r: r["family"], lever="topology", fold=fold, effort=effort)


# ---------------------------------------------------------------------- role lever
def _conv():
    return K.registry().get("role_conventions", {})


def role_set_of(r):
    for f in _conv().get("role_field_candidates", []):
        v = r["job"].get(f)
        if v:
            return v if isinstance(v, str) else json.dumps(v, sort_keys=True)
    return None


def role_kind(rs_id, nodes=None):
    c = _conv()
    if rs_id in c.get("default_ids", []):
        return "V"
    if any(m in str(rs_id) for m in c.get("homogeneous_markers", [])):
        return "H"
    if nodes and all("#" in v for v in nodes[:-1]):
        return "H"
    return "spec"


def shape_of(r):
    for f in _conv().get("shape_field_candidates", []):
        v = r["job"].get(f)
        if v in ("chain", "star"):
            return v
    g = r["graph"]
    if K.is_star(g):
        return "star"
    if K.is_chain(g):
        return "chain"
    return None


def role_cells(role_rows, topo_rows, fold, effort):
    """Role-set cells (group, shape). Default-V runs are borrowed from the topology job set (G0 -> chain,
    parallel -> star when the parallel graph is a star) unless the role batch carries its own V."""
    rows = []
    for r in role_rows:
        rs = role_set_of(r)
        if rs is None or r["single"]:
            continue
        sh = shape_of(r)
        if sh is None:
            continue
        rows.append(dict(r, _rs=rs, _kind=role_kind(rs, r["graph"]["nodes"] if r["graph"] else None), _shape=sh))
    have_V = {(r["group"], r["_shape"]) for r in rows if r["_kind"] == "V"}
    groups = {(r["group"], r["_shape"]) for r in rows}
    fam_shape = {v: k for k, v in _conv().get("default_from_topology", {"chain": "G0", "star": "parallel"}).items()}
    for r in topo_rows or []:
        if r["single"] or not r["graph"] or role_set_of(r):
            continue
        sh = fam_shape.get(r["family"])
        if sh is None or (sh == "star" and not K.is_star(r["graph"])):
            continue
        if (r["group"], sh) in groups and (r["group"], sh) not in have_V:
            rows.append(dict(r, _rs="V", _kind="V", _shape=sh))
    return _mk_cells(rows, key_fn=lambda r: (r["group"], r["block"], r["_shape"]), sid_fn=lambda r: r["_rs"],
                     kind_fn=lambda r: r["_kind"], lever="role", fold=fold, effort=effort)


# ---------------------------------------------------------------------- estimators
def cell_estimates(c, var_e=None):
    Y, Q = c.Y, c.Q
    h = float(np.mean(1.0 / c.R))
    ve = var_e
    if ve is None:
        ve = float(np.mean((c.pairs[:, 2] - c.pairs[:, 3]) ** 2 / 2)) if len(c.pairs) else np.nan
    d = (Y - Y.mean(axis=0, keepdims=True)).mean(axis=1)
    V_obs = float(np.var(d, ddof=1))
    X = float(np.mean(np.var(Y, axis=0, ddof=1))) - h * ve
    var_ab = (X - V_obs + h * ve / Q) / (1 - 1 / Q)
    var_a = X - var_ab
    floor = h * ve / Q
    return dict(var_e=ve, V_obs=V_obs, X=X, var_ab=var_ab, var_a=var_a, noise_floor=floor, q=Q, S=c.S, h=h,
                n_pairs=len(c.pairs), R=V_obs / floor if floor > 0 else np.nan)


def cv_best_vs_default(c, default_kind, n_splits=N_SPLITS, seed=0, half=None):
    """Mean over random splits (both directions) of Y[best(A), B] - Y[default, B]; also per-question CV-selected
    scores (for ladder L4 / L3')."""
    d = c.idx(default_kind)
    if d is None:
        return None, None
    rng = np.random.default_rng(seed)
    Q = c.Q
    h = half or Q // 2
    gains, sel_sum, sel_cnt, cost_sum = [], np.zeros(Q), np.zeros(Q), np.zeros(Q)
    for _ in range(n_splits):
        perm = rng.permutation(Q)
        for A, B in ((perm[:h], perm[h:2 * h]), (perm[h:2 * h], perm[:h])):
            m = c.Y[:, A].mean(axis=1)
            top = np.flatnonzero(m >= m.max() - 1e-12)
            best = int(rng.choice(top))
            gains.append(c.Y[best, B].mean() - c.Y[d, B].mean())
            sel_sum[B] += c.Y[best, B]
            cost_sum[B] += c.cost[best, B]
            sel_cnt[B] += 1
    ok = sel_cnt > 0
    per_q = {c.qs[j]: (sel_sum[j] / sel_cnt[j], cost_sum[j] / sel_cnt[j]) for j in range(Q) if ok[j]}
    return float(np.mean(gains)), per_q


def perm_stat_null(c, P, rng):
    """P permuted V_obs values for one cell (structures shuffled within each question)."""
    S, Q = c.S, c.Q
    idx = np.argsort(rng.random((P, S, Q)), axis=1)
    Yp = np.take_along_axis(np.broadcast_to(c.Y, (P, S, Q)), idx, axis=1)
    d = (Yp - Yp.mean(axis=1, keepdims=True)).mean(axis=2)
    return np.var(d, axis=1, ddof=1)


def permutation_test(cells, P=1000, seed=6):
    if not cells:
        return None
    rng = np.random.default_rng(seed)
    obs = np.mean([cell_estimates(c)["V_obs"] for c in cells])
    null = np.mean([perm_stat_null(c, P, rng) for c in cells], axis=0)
    return dict(V_obs=K.rnd(obs, 5), null_mean=K.rnd(null.mean(), 5), null_95=K.rnd(np.quantile(null, 0.95), 5),
                p_value=K.rnd((1 + int((null >= obs - 1e-12).sum())) / (1 + P), 4), n_cells=len(cells))


def contrast(c, ka, kb):
    """Per-cell question-mean difference Y[kind a] - Y[kind b] ('spec_mean' = mean over all 'spec'+'V' rows)."""
    def row(k):
        if k == "spec_mean":
            ix = [i for i, x in enumerate(c.kinds) if x in ("spec", "V")]
            return c.Y[ix].mean(axis=0) if ix else None
        i = c.idx(k)
        return c.Y[i] if i is not None else None
    a, b = row(ka), row(kb)
    if a is None or b is None:
        return None, None
    return float((a - b).mean()), {q: float(x) for q, x in zip(c.qs, a - b)}


# ---------------------------------------------------------------------- pooled summaries
FIELDS = ("var_e", "V_obs", "X", "var_ab", "var_a", "noise_floor")


def cell_table(cells, default_kind):
    tab = []
    for c in cells:
        e = cell_estimates(c)
        e["cv_best_minus_default"], _ = cv_best_vs_default(c, default_kind)
        if c.lever == "topology":
            e["parallel_minus_G0"], _ = contrast(c, "parallel", "G0")
        else:
            e["spec_minus_homog"], _ = contrast(c, "V", "H")
            e["specmean_minus_homog"], _ = contrast(c, "spec_mean", "H")
        e["gkey"] = c.gkey
        tab.append(e)
    return tab


def pooled(tab, B=K.B_DEFAULT, seed=1):
    """Mean over cells of each field with a cell-bootstrap CI; R = mean V_obs / mean floor."""
    if not tab:
        return None
    rng = np.random.default_rng(seed)
    fields = [f for f in tab[0] if f not in ("gkey", "q", "S", "h", "n_pairs", "R")]
    M = {f: np.array([t[f] if t[f] is not None else np.nan for t in tab], dtype=float) for f in fields}
    n = len(tab)
    boots = {f: [] for f in fields}
    bR = []
    for _ in range(B):
        ix = rng.integers(0, n, n)
        for f in fields:
            boots[f].append(np.nanmean(M[f][ix]) if np.isfinite(M[f][ix]).any() else np.nan)
        fl = np.nanmean(M["noise_floor"][ix])
        bR.append(np.nanmean(M["V_obs"][ix]) / fl if fl > 0 else np.nan)
    out = dict(n_cells=n, q_mean=K.rnd(np.mean([t["q"] for t in tab]), 1), S_mean=K.rnd(np.mean([t["S"] for t in tab]), 2),
               n_r2_pairs=int(sum(t["n_pairs"] for t in tab)))
    for f in fields:
        v = np.nanmean(M[f]) if np.isfinite(M[f]).any() else None
        out[f] = K.rnd(v, 5)
        out[f + "_ci"] = K.rnd(K.pct_ci(boots[f]), 5) if v is not None else None
    out["R"] = K.rnd(np.nanmean(M["V_obs"]) / np.nanmean(M["noise_floor"]), 3)
    out["R_ci"] = K.rnd(K.pct_ci(bR), 3)
    for f in ("var_a", "var_ab"):
        if out.get(f) is not None:
            out[f + "_sd_pts"] = K.rnd(100 * np.sqrt(max(out[f], 0.0)), 2)
            ci = out.get(f + "_ci")
            out[f + "_sd_pts_upper"] = K.rnd(100 * np.sqrt(max(ci[1], 0.0)), 2) if ci else None
    return out


def family_effects(cells, B=K.B_DEFAULT, seed=3):
    eff = defaultdict(dict)
    for i, c in enumerate(cells):
        d = (c.Y - c.Y.mean(axis=0, keepdims=True)).mean(axis=1)
        by = defaultdict(list)
        for k, x in zip(c.kinds, d):
            by[k].append(x)
        for k, v in by.items():
            eff[k][i] = float(np.mean(v))
    rng = np.random.default_rng(seed)
    out = {}
    for f, d in sorted(eff.items(), key=lambda kv: str(kv[0])):
        xs = np.array(list(d.values()))
        bs = [xs[rng.integers(0, len(xs), len(xs))].mean() for _ in range(B)]
        out[str(f)] = dict(centred_effect=K.rnd(xs.mean()), ci=K.rnd(K.pct_ci(bs)), n_cells=len(xs))
    return out


def question_level_contrast(cells, ka, kb, B=K.B_DEFAULT, seed=4):
    """Pooled contrast over (context, n, shape, q) units with the stratified-by-context question bootstrap."""
    D = {}
    for c in cells:
        _, per_q = contrast(c, ka, kb)
        if per_q:
            for q, x in per_q.items():
                D[(c.ctx, c.n, str(c.key[-1]), q)] = x
    if not D:
        return None
    Z = {u: 0.0 for u in D}
    return K.paired_units(D, Z, B=B, seed=seed, side="greater")


def summarise_lever(cells, lever, B=K.B_DEFAULT):
    default_kind = "G0" if lever == "topology" else "V"
    tab = cell_table(cells, default_kind)
    out = dict(pooled=pooled(tab, B), permutation_test=permutation_test(cells),
               by_n={f"n{n}": pooled([t for t, c in zip(tab, cells) if c.n == n], B)
                     for n in sorted({c.n for c in cells})},
               per_cell=[dict(cell="|".join(map(str, c.key)), ctx=c.ctx, n=c.n, S=c.S, q=c.Q,
                              **{k: K.rnd(v, 5) for k, v in t.items() if k in FIELDS + ("R", "cv_best_minus_default",
                                                                                     "parallel_minus_G0",
                                                                                     "spec_minus_homog",
                                                                                     "specmean_minus_homog")})
                         for t, c in zip(tab, cells)])
    if lever == "topology":
        out["family_effects"] = family_effects(cells)
        out["parallel_minus_G0_qboot"] = question_level_contrast(cells, "parallel", "G0")
    else:
        out["spec_minus_homog_qboot"] = question_level_contrast(cells, "V", "H")
        out["specmean_minus_homog_qboot"] = question_level_contrast(cells, "spec_mean", "H")
        out["role_set_kinds"] = sorted({str(k) for c in cells for k in c.kinds})
    return out, tab


# ---------------------------------------------------------------------- across efforts (group-level paired bootstrap)
def by_group(tab, field):
    d = defaultdict(list)
    for t in tab:
        if t.get(field) is not None and np.isfinite(t[field]):
            d[t["gkey"]].append(t[field])
    return {g: float(np.mean(v)) for g, v in d.items()}


def effort_comparison(tabs, field, pairs=None, B=K.B_DEFAULT, seed=7):
    """tabs: {effort: cell table}. Groups matched on (context, n[, shape]) and resampled jointly in all efforts.
    Returns differences for the requested (e1, e2) pairs (e1 - e2, one-sided p for H0: diff <= 0) and the OLS
    slope over the effort index (per index step)."""
    G = {e: by_group(t, field) for e, t in tabs.items() if t}
    effs = sorted(G, key=K.eidx)
    out = {}
    rng = np.random.default_rng(seed)
    for e1, e2 in pairs or []:
        if e1 not in G or e2 not in G:
            out[f"{e1}-{e2}"] = dict(status="pending", missing=[e for e in (e1, e2) if e not in G])
            continue
        gs = sorted(set(G[e1]) & set(G[e2]), key=str)
        if len(gs) < 2:
            out[f"{e1}-{e2}"] = dict(status="insufficient matched groups", n_groups=len(gs))
            continue
        a, b = np.array([G[e1][g] for g in gs]), np.array([G[e2][g] for g in gs])
        bs = []
        for _ in range(B):
            ix = rng.integers(0, len(gs), len(gs))
            bs.append(a[ix].mean() - b[ix].mean())
        bs = np.array(bs)
        out[f"{e1}-{e2}"] = dict(diff=K.rnd(a.mean() - b.mean(), 5), ci=K.rnd(K.pct_ci(bs), 5), n_groups=len(gs),
                                 p_one_sided_gt0=K.rnd((1 + int((bs <= 0).sum())) / (B + 1), 5),
                                 level_1=K.rnd(a.mean(), 5), level_2=K.rnd(b.mean(), 5))
    if len(effs) >= 2:
        gs = sorted(set.intersection(*[set(G[e]) for e in effs]), key=str)
        if len(gs) >= 2:
            x = np.array([K.eidx(e) for e in effs], dtype=float)
            M = np.array([[G[e][g] for g in gs] for e in effs])     # E x G
            xc = x - x.mean()

            def slope(Mx):
                return float(np.dot(xc, Mx.mean(axis=1)) / np.dot(xc, xc))
            bs = [slope(M[:, rng.integers(0, len(gs), len(gs))]) for _ in range(B)]
            out["trend"] = dict(efforts=effs, slope_per_level=K.rnd(slope(M), 5), ci=K.rnd(K.pct_ci(bs), 5),
                                n_groups=len(gs), p_one_sided_lt0=K.rnd((1 + int((np.array(bs) >= 0).sum())) / (B + 1), 5))
    return out


# ---------------------------------------------------------------------- driver
def lever_rows(lever, effort, fold, model="nano", info=None):
    es = K.entries(lever, effort, model, fold)
    if not es:
        return [], []
    rows, used = K.entry_rows(es[0], info=info)
    return rows, used


def run(model="nano", B=K.B_DEFAULT, efforts=("minimal", "low", "medium", "high", "none")):
    rep = dict(model=model, levers={}, comparisons={})
    tabs = defaultdict(lambda: defaultdict(dict))       # lever -> fold -> effort -> tab (complete cells only)
    tabs_all = defaultdict(lambda: defaultdict(dict))   # incl. partial (still-running) job sets
    cells_out = defaultdict(lambda: defaultdict(dict))
    for lever in ("topology", "role"):
        for fold in K.ALL_FOLDS:
            for e in efforts:
                if not K.entries(lever, e, model, fold):
                    continue
                info, tinfo = {}, {}
                rows, used = lever_rows(lever, e, fold, model, info)
                if lever == "role":
                    trows, _ = lever_rows("topology", e, fold, model, tinfo)
                    cells = role_cells(rows, trows, fold, e) if rows else []
                else:
                    cells = topology_cells(rows, fold, e) if rows else []
                ung = sum(1 for r in rows if r["score"] is None)
                if not cells:
                    rep["levers"].setdefault(lever, {}).setdefault(fold, {})[e] = dict(
                        status="pending" if not rows else "no analysable cells", sources=used, n_runs=len(rows),
                        n_ungraded=ung)
                    continue
                s, tab = summarise_lever(cells, lever, B)
                partial = info.get("partial") or (lever == "role" and tinfo.get("partial"))
                s.update(status="partial" if partial else "available", sources=used, n_runs=len(rows),
                         n_ungraded=ung, coverage=info.get("chosen"))
                rep["levers"].setdefault(lever, {}).setdefault(fold, {})[e] = s
                tabs_all[lever][fold][e] = tab
                if not partial:
                    tabs[lever][fold][e] = tab
                cells_out[lever][fold][e] = cells
    pairs = [("minimal", "low"), ("minimal", "medium"), ("low", "medium"), ("medium", "high")]
    for lever, fields in (("topology", ("var_a", "var_ab", "V_obs", "cv_best_minus_default", "parallel_minus_G0")),
                          ("role", ("var_a", "var_ab", "V_obs", "cv_best_minus_default", "spec_minus_homog",
                                    "specmean_minus_homog"))):
        for fold in K.ALL_FOLDS:
            for f in fields:
                rep["comparisons"].setdefault(lever, {}).setdefault(fold, {})[f] = effort_comparison(
                    tabs[lever][fold], f, pairs, B)
                if set(tabs_all[lever][fold]) != set(tabs[lever][fold]):
                    rep.setdefault("comparisons_incl_partial", {}).setdefault(lever, {}).setdefault(fold, {})[f] = \
                        effort_comparison(tabs_all[lever][fold], f, pairs, B)
    return rep, tabs, cells_out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="nano")
    ap.add_argument("--B", type=int, default=K.B_DEFAULT)
    ap.add_argument("--out", default=str(K.RESULTS / "variance_report.json"))
    a = ap.parse_args()
    rep, _, _ = run(a.model, a.B)
    K.dump(rep, a.out)
    for lever, d in rep["levers"].items():
        for fold, de in d.items():
            for e, s in de.items():
                p = s.get("pooled") or {}
                print(f"{lever:8s} {fold} {e:8s} {s.get('status'):10s} cells {p.get('n_cells')} var_e {p.get('var_e')} "
                      f"V_obs {p.get('V_obs')} X {p.get('X')} var_a {p.get('var_a')} {p.get('var_a_ci')} "
                      f"var_ab {p.get('var_ab')} {p.get('var_ab_ci')} R {p.get('R')} "
                      f"CV {p.get('cv_best_minus_default')} {p.get('cv_best_minus_default_ci')}")
    print("wrote", a.out)
