"""Active pilot: predict the verdict of the full structure experiment from a sample of question and graph size pairs. No API calls.

Setting. At a target (model, task, effort) the single-agent samples that majority voting uses are cheap and available
for every question; one structure s (rung L2, L3, L3', L4) is expensive. The verdict of the full experiment is
  V = 1[Delta >= DELTA],  Delta = mean over all N pairs of (s - L1),
and a pilot samples m << N pairs. Each pair uses the recorded rung score, which can average multiple runs. The samples split the questions into strata by the count c of
correct samples among K: all wrong (c = 0), all right (c = K) and mixed. Proposition 3.1: a selector can differ from
majority voting only where the samples disagree, so the polarized strata carry little of the variance of s - L1 and
need few structure runs; effort moves questions into them, so the pilot gets cheaper as the worker reasons.

Strategies with the same target number m of pairs:
  uniform  m pairs at random; estimate the mean, SE with finite-population correction.
  active   stage 1: m/2 allocated in proportion to stratum size, at least 2 per non-empty stratum; stage 2: the rest
           by Neyman allocation (N_h s_h) with s_h from stage 1 (floored); stratified estimate and SE.
Each pilot reports Delta_hat, the decision 1[Delta_hat >= DELTA] and its estimated failure probability
  p_fail = Phi(-|Delta_hat - DELTA| / SE).
Over R repeated pilots per target we record the realised decision error against V, the mean p_fail (calibration)
and the RMSE of Delta_hat against Delta.

Usage: python analysis/active.py [--R 400] -> results/active.json + active.md
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as K      # noqa: E402
import ladder as LD     # noqa: E402

# The pilot validation treats each registered combination of model, task, effort level and rung as a new setting.
# Its settings are those of jobsets_pilot.json: every rung of gpt-5-nano on the three tasks, and the rungs of the
# other models on mathematics and code.
K.REGISTRY = K.HERE / "jobsets_pilot.json"

DELTA = LD.DELTA
RUNGS = ("L2", "L3", "L3p", "L4")
MODELS = ("nano", "gpt-oss-20b", "luna", "4.1-nano")
BUDGETS = (16, 32, 64)


def cells():
    """One score per (context, graph size, question). A rung can pool multiple executions."""
    out = []
    for model in MODELS:
        for fold in K.ALL_FOLDS:
            for e in K.EFFORT_ORDER:
                if not (K.entries("sa", e, model, fold) and K.entries("topology", e, model, fold)):
                    continue
                R = LD.ladder_cell(fold, e, model, B=50)
                sa, _ = LD.sa_units(fold, e, model)
                Q = R["_Q"]
                for r in RUNGS:
                    us = [u for u in Q.get(r, {}) if u in Q["L1"] and (u[0], u[2]) in sa]
                    if len(us) < 64:
                        continue
                    d = np.array([Q[r][u] - Q["L1"][u] for u in us])
                    st, st_u, ctx = [], [], [u[0] for u in us]
                    for u in us:
                        x = sa[(u[0], u[2])]
                        s = x["scores"] >= 1.0
                        st.append(0 if not s.any() else 2 if s.all() else 1)
                        lab = x["labels"]
                        # label-free strata: the K answers agree (one answer class, none missing) or not
                        st_u.append(0 if lab is not None and None not in lab and len(set(lab)) == 1 else 1)
                    out.append(dict(model=model, fold=fold, effort=e, rung=r, d=d, strata=np.array(st), strata_u=np.array(st_u), ctx=ctx,
                                    K=int(np.median([len(sa[(u[0], u[2])]["scores"]) for u in us]))))
                print("loaded", model, fold, e, flush=True)
    LD.save_mv_cache()
    return out


def p_fail(est, se):
    return float(norm.cdf(-abs(est - DELTA) / max(se, 1e-9)))


def uniform(d, m, rng):
    N = len(d)
    ix = rng.choice(N, m, replace=False)
    x = d[ix]
    se = x.std(ddof=1) / np.sqrt(m) * np.sqrt(1 - m / N)
    return x.mean(), se


def active(d, strata, m, rng):
    N = len(d)
    hs = [h for h in (0, 1, 2) if (strata == h).any()]
    pools = {h: rng.permutation(np.where(strata == h)[0]) for h in hs}
    Nh = {h: len(pools[h]) for h in hs}
    n1 = m // 2
    alloc = {h: min(Nh[h], max(2, int(round(n1 * Nh[h] / N)))) for h in hs}
    used = {h: alloc[h] for h in hs}

    def svar(h, k):
        x = d[pools[h][:k]]
        v = x.var(ddof=1) if k > 1 else 0.25
        return max(v, 1.0 / (4 * (k + 1)))     # floor: an all-equal stage-1 sample is not proof of zero variance

    rest = m - sum(used.values())
    if rest > 0:
        w = {h: Nh[h] * np.sqrt(svar(h, used[h])) for h in hs}
        tot = sum(w.values())
        for h in sorted(hs, key=lambda h: -w[h]):
            add = min(Nh[h] - used[h], int(round(rest * w[h] / tot)))
            used[h] += add
        left = m - sum(used.values())
        for h in sorted(hs, key=lambda h: -w[h]):     # hand out rounding leftovers
            add = min(Nh[h] - used[h], max(left, 0))
            used[h] += add
            left -= add
    est, var = 0.0, 0.0
    for h in hs:
        k = used[h]
        x = d[pools[h][:k]]
        Wh = Nh[h] / N
        est += Wh * x.mean()
        var += Wh ** 2 * svar(h, k) / k * (1 - k / Nh[h])
    return est, np.sqrt(var), sum(used.values())


def main(R):
    rng = np.random.default_rng(20261009)
    T = cells()
    rows = []
    for t in T:
        d, st = t["d"], t["strata"]
        N, Delta = len(d), float(d.mean())
        V = Delta >= DELTA
        by = {}
        for i, c in enumerate(t["ctx"]):
            by.setdefault(c, []).append(i)
        bs = [d[np.concatenate([rng.choice(v, len(v)) for v in by.values()])].mean() for _ in range(1000)]
        ci = [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]
        ambiguous = ci[0] < DELTA <= ci[1]
        shares = [float((st == h).mean()) for h in (0, 1, 2)]
        var_share = [float(((st == h) * (d - Delta) ** 2).sum() / ((d - Delta) ** 2).sum()) for h in (0, 1, 2)]
        su = t["strata_u"]
        shares_u = float((su == 1).mean())
        var_share_u = float(((su == 1) * (d - Delta) ** 2).sum() / ((d - Delta) ** 2).sum())
        for m in BUDGETS:
            if m >= N:
                continue
            for name in ("uniform", "active", "active-unlabelled"):
                est, err, pf = [], [], []
                for _ in range(R):
                    if name == "uniform":
                        e_, se = uniform(d, m, rng)
                    elif name == "active":
                        e_, se, _ = active(d, st, m, rng)
                    else:
                        e_, se, _ = active(d, t["strata_u"], m, rng)
                    est.append(e_)
                    pf.append(p_fail(e_, se))
                    err.append((e_ >= DELTA) != V)
                est = np.array(est)
                rows.append(dict(model=t["model"], fold=t["fold"], effort=t["effort"], rung=t["rung"], N=N, K=t["K"],
                                 m=m, strategy=name, Delta=Delta, verdict=bool(V), Delta_ci=ci,
                                 ambiguous=bool(ambiguous), shares=shares,
                                 var_share=var_share, shares_u=shares_u, var_share_u=var_share_u, rmse=float(np.sqrt(np.mean((est - Delta) ** 2))),
                                 error_rate=float(np.mean(err)), mean_p_fail=float(np.mean(pf)),
                                 p_fail=pf, err=[bool(x) for x in err]))
    # summaries
    S = {}
    for m in BUDGETS:
        for name in ("uniform", "active", "active-unlabelled"):
            v = [x for x in rows if x["m"] == m and x["strategy"] == name]
            pf = np.concatenate([x["p_fail"] for x in v])
            er = np.concatenate([x["err"] for x in v])
            bins = [(0, .01), (.01, .05), (.05, .2), (.2, .5)]
            S[f"m={m} {name}"] = dict(
                targets=len(v), rmse=float(np.mean([x["rmse"] for x in v])),
                error_rate=float(er.mean()), mean_p_fail=float(pf.mean()),
                error_rate_hard=float(np.mean([x["error_rate"] for x in v if abs(x["Delta"] - DELTA) < 0.03]))
                if any(abs(x["Delta"] - DELTA) < 0.03 for x in v) else None,
                n_hard=sum(abs(x["Delta"] - DELTA) < 0.03 for x in v),
                miss_pos=float(np.mean([x["error_rate"] for x in v if x["verdict"]])),
                false_alarm_neg=float(np.mean([x["error_rate"] for x in v if not x["verdict"]])),
                n_pos=sum(x["verdict"] for x in v),
                error_clear=float(np.mean([x["error_rate"] for x in v if not x["ambiguous"]])),
                error_ambiguous=float(np.mean([x["error_rate"] for x in v if x["ambiguous"]])),
                n_ambiguous=sum(x["ambiguous"] for x in v),
                miss_pos_clear=float(np.mean([x["error_rate"] for x in v if x["verdict"] and not x["ambiguous"]]))
                if any(x["verdict"] and not x["ambiguous"] for x in v) else None,
                calibration=[dict(bin=b, n=int(((pf >= b[0]) & (pf < b[1])).sum()),
                                  mean_p=float(pf[(pf >= b[0]) & (pf < b[1])].mean()) if ((pf >= b[0]) & (pf < b[1])).any() else None,
                                  realised=float(er[(pf >= b[0]) & (pf < b[1])].mean()) if ((pf >= b[0]) & (pf < b[1])).any() else None)
                             for b in bins])
    # by effort: share of the variance of s - L1 in the mixed stratum and RMSE ratio active/uniform at m = 32
    by_eff = {}
    for e in K.EFFORT_ORDER:
        v = [x for x in rows if x["effort"] == e and x["m"] == 32]
        if not v:
            continue
        a = {(x["model"], x["fold"], x["rung"]): x for x in v if x["strategy"] == "active"}
        u = {(x["model"], x["fold"], x["rung"]): x for x in v if x["strategy"] == "uniform"}
        au = {(x["model"], x["fold"], x["rung"]): x for x in v if x["strategy"] == "active-unlabelled"}
        ks = [k for k in a if k in u and k in au]
        by_eff[e] = dict(targets=len(ks), mixed_share=float(np.mean([a[k]["shares"][1] for k in ks])),
                         mixed_var_share=float(np.mean([a[k]["var_share"][1] for k in ks])),
                         wrong_var_share=float(np.mean([a[k]["var_share"][0] for k in ks])),
                         right_var_share=float(np.mean([a[k]["var_share"][2] for k in ks])),
                         error_active=float(np.mean([a[k]["error_rate"] for k in ks])),
                         error_uniform=float(np.mean([u[k]["error_rate"] for k in ks])),
                         rmse_active=float(np.mean([a[k]["rmse"] for k in ks])),
                         rmse_uniform=float(np.mean([u[k]["rmse"] for k in ks])),
                         rmse_unlabelled=float(np.mean([au[k]["rmse"] for k in ks])),
                         split_share=float(np.mean([au[k]["shares_u"] for k in ks])),
                         split_var_share=float(np.mean([au[k]["var_share_u"] for k in ks])))
    for x in rows:
        del x["p_fail"], x["err"]
    K.dump(dict(delta=DELTA, R=R, budgets=BUDGETS, summary=S, by_effort=by_eff, targets=rows), K.RESULTS / "active.json")
    md = ["# Active pilot: predicting the verdict of the full structure experiment (active.py)", "",
          f"R = {R} repeated pilots per target; verdict = 1[structure - L1 >= {DELTA*100:.0f} pts] on all questions.", "",
          "| budget / strategy | targets | RMSE (pts) | decision error | mean p_fail | miss (pos) | false alarm (neg) | error clear / ambiguous verdicts |",
          "|---|---|---|---|---|---|---|---|"]
    for k, v in S.items():
        md.append(f"| {k} | {v['targets']} | {v['rmse']*100:.2f} | {v['error_rate']:.3f} | {v['mean_p_fail']:.3f} | "
                  f"{v['miss_pos']:.3f} ({v['n_pos']}) | {v['false_alarm_neg']:.3f} | {v['error_clear']:.3f} / "
                  f"{v['error_ambiguous']:.3f} ({v['n_ambiguous']}) |")
    md += ["", "## Calibration (p_fail bins -> realised error)", ""]
    for k, v in S.items():
        md.append(f"- {k}: " + "; ".join(f"{c['bin']}: n={c['n']} p={c['mean_p'] and round(c['mean_p'], 3)} "
                                          f"real={c['realised'] and round(c['realised'], 3)}" for c in v["calibration"]))
    md += ["", "## By effort at m = 32", ""] + [f"- {e}: {v}" for e, v in by_eff.items()]
    md += ["", "## Positive or ambiguous verdicts, m = 32", ""]
    for x in rows:
        if x["m"] == 32 and (x["verdict"] or x["ambiguous"]):
            md.append(f"- {x['model']} {x['fold']} {x['effort']} {x['rung']} {x['strategy']}: Delta {x['Delta']*100:+.1f}, "
                      f"[{x['Delta_ci'][0]*100:+.1f}, {x['Delta_ci'][1]*100:+.1f}] ambiguous={x['ambiguous']}, "
                      f"var share wrong/mixed/right {[round(v, 2) for v in x['var_share']]}, "
                      f"error {x['error_rate']:.2f}, mean p_fail {x['mean_p_fail']:.2f}, RMSE {x['rmse']*100:.1f}")
    (K.RESULTS / "active.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", type=int, default=400)
    main(ap.parse_args().R)
