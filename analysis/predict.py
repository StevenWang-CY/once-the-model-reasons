"""Forecast the structure gain at a higher effort from one structure run at the cheapest effort. No API calls.

Response-curve transfer. At the fit effort e0 (nano: minimal; gpt-oss-20b: low; luna: none) the curve
  h_s(c) = E[structure s correct | c of K'=4 single-agent samples correct],  c = 0..4,
is estimated with hypergeometric weights (each question's K samples give the distribution of c over all 4-subsets).
At a target effort e only single-agent samples are needed: the forecast accuracy of s is the mean over questions
of sum_c w_q(c) h_s(c), and the forecast gain over majority voting is that minus the observed L1 at e. The
assumption (Proposition 3.1's setting) is that a structure acts on a question only through its answer distribution,
summarised by c, and that h_s does not move with effort. Effort then shrinks the gain only by moving questions to
c = 0 or 4, where every selector agrees.

Failure probability of a forecast decision ("s beats L1 by DELTA or more" vs not) combines
  (i) sampling noise: question-level bootstrap of fit and target units (stratified by context), and
  (ii) misspecification: the residuals observed - forecast of the OTHER models' targets (leave-one-model-out),
so p_fail = P(forecast + residual + noise falls on the other side of DELTA from the decision). Calibration of p_fail is
checked against the realised decision errors (decision vs the observed point estimate).
Baselines: constant gain (Delta(e) = Delta(e0)) and zero gain.

Usage: python analysis/predict.py [--B 1000] -> results/predict.json + predict.md
"""
import argparse
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as K      # noqa: E402
import ladder as LD     # noqa: E402

# The pilot validation treats each registered combination of model, task, effort level and rung as a new setting.
# Its settings are those of jobsets_pilot.json: every rung of gpt-5-nano on the three tasks, and the rungs of the
# other models on mathematics and code.
K.REGISTRY = K.HERE / "jobsets_pilot.json"

DELTA = LD.DELTA
KP = 4
RUNGS = ("L2", "L3", "L3p", "L4")
PLAN = {"nano": ("minimal", ("low", "medium", "high"), ("M", "C", "Q")),
        "gpt-oss-20b": ("low", ("medium", "high"), ("M", "C")),
        "luna": ("none", ("low",), ("M", "C"))}


def weights(scores):
    """P(c of KP drawn without replacement from the K samples are correct), c = 0..KP."""
    k, c = len(scores), int(round(float(np.sum(scores >= 1.0))))
    kp = min(KP, k)
    tot = comb(k, kp)
    return np.array([comb(c, j) * comb(k - c, kp - j) / tot if j <= kp else 0.0 for j in range(KP + 1)])


def load(model, fold, effort):
    R = LD.ladder_cell(fold, effort, model, B=50)
    sa, _ = LD.sa_units(fold, effort, model)
    Q = R["_Q"]
    W = {}
    for u in Q.get("L1", {}):
        x = sa.get((u[0], u[2]))
        if x is not None:
            W[u] = weights(x["scores"])
    return dict(Q={r: Q.get(r, {}) for r in ("L0", "L1") + RUNGS}, W=W)


def fit_h(W, Y, units):
    num, den = np.zeros(KP + 1), np.zeros(KP + 1)
    for u in units:
        num += W[u] * Y[u]
        den += W[u]
    return np.where(den > 0, num / np.maximum(den, 1e-12), np.nan), den


def forecast(h, W, units):
    hh = np.nan_to_num(h, nan=0.0)
    return float(np.mean([W[u] @ hh for u in units]))


def boot_units(units, rng):
    by = defaultdict(list)
    for u in units:
        by[u[0]].append(u)
    out = []
    for v in by.values():
        ix = rng.integers(0, len(v), len(v))
        out += [v[i] for i in ix]
    return out


def run(B):
    data = {}
    for model, (e0, targets, folds) in PLAN.items():
        for fold in folds:
            for e in (e0,) + targets:
                if K.entries("sa", e, model, fold):
                    data[(model, fold, e)] = load(model, fold, e)
                    print("loaded", model, fold, e, flush=True)
    LD.save_mv_cache()
    rng = np.random.default_rng(20261009)
    rows = []
    for model, (e0, targets, folds) in PLAN.items():
        for fold in folds:
            F = data.get((model, fold, e0))
            if F is None:
                continue
            for r in RUNGS:
                Yf = F["Q"][r]
                fu = [u for u in Yf if u in F["W"]]
                if len(fu) < 32:
                    continue
                h, den = fit_h(F["W"], Yf, fu)
                d0 = float(np.mean([Yf[u] - F["Q"]["L1"][u] for u in fu]))
                for e in targets:
                    T = data.get((model, fold, e))
                    if T is None:
                        continue
                    Yt = T["Q"][r]
                    tu = [u for u in Yt if u in T["W"] and u in T["Q"]["L1"]]
                    if len(tu) < 32:
                        continue
                    l1 = float(np.mean([T["Q"]["L1"][u] for u in tu]))
                    pred = forecast(h, T["W"], tu) - l1
                    obs = float(np.mean([Yt[u] for u in tu])) - l1
                    bs = []
                    for _ in range(B):
                        fb, tb = boot_units(fu, rng), boot_units(tu, rng)
                        hb, _ = fit_h(F["W"], Yf, fb)
                        bs.append(forecast(hb, T["W"], tb) - float(np.mean([T["Q"]["L1"][u] for u in tb])))
                    bs = np.array(bs)
                    ob = np.array([np.mean([Yt[u] - T["Q"]["L1"][u] for u in boot_units(tu, rng)]) for _ in range(B)])
                    rows.append(dict(model=model, fold=fold, e0=e0, effort=e, rung=r, n_fit=len(fu), n_target=len(tu),
                                     h=[None if np.isnan(x) else round(float(x), 4) for x in h],
                                     h_mass=[round(float(x), 1) for x in den],
                                     forecast=pred, forecast_sd=float(bs.std(ddof=1)), observed=obs,
                                     observed_ci=[float(np.quantile(ob, .025)), float(np.quantile(ob, .975))],
                                     observed_sd=float(ob.std(ddof=1)), const=d0, boot=bs))
    # leave-one-model-out residuals -> failure probability of the decision 1[gain >= DELTA]
    for x in rows:
        res = np.array([y["observed"] - y["forecast"] for y in rows if y["model"] != x["model"]])
        dec = x["forecast"] >= DELTA
        # predictive draws: forecast noise (bootstrap, centred) + misspecification residual (other models)
        draws = (x["boot"] - x["boot"].mean())[:, None] + x["forecast"] + res[None, :]
        x["decision"] = bool(dec)
        x["p_fail"] = float(np.mean((draws >= DELTA) != dec))
        x["pi90"] = [float(np.quantile(draws, .05)), float(np.quantile(draws, .95))]
        x["realised_wrong"] = bool((x["observed"] >= DELTA) != dec)
        x["covered90"] = bool(x["pi90"][0] <= x["observed"] <= x["pi90"][1])
        x["resid"] = x["observed"] - x["forecast"]
        x["resid_const"] = x["observed"] - x["const"]
        x["resid_zero"] = x["observed"]
        del x["boot"]
    return rows


def summary(rows):
    def mae(k):
        return float(np.mean([abs(x[k]) for x in rows]))
    out = dict(n_targets=len(rows), n_cells=len({(x["model"], x["fold"], x["effort"]) for x in rows}),
               mae_forecast=mae("resid"), mae_const=mae("resid_const"), mae_zero=mae("resid_zero"),
               bias_forecast=float(np.mean([x["resid"] for x in rows])),
               spearman_forecast_observed=K.spearman([x["forecast"] for x in rows], [x["observed"] for x in rows]),
               spearman_const_observed=K.spearman([x["const"] for x in rows], [x["observed"] for x in rows]),
               coverage90=float(np.mean([x["covered90"] for x in rows])),
               decisions_positive=sum(x["decision"] for x in rows),
               realised_errors=sum(x["realised_wrong"] for x in rows),
               mean_p_fail=float(np.mean([x["p_fail"] for x in rows])))
    from scipy.stats import beta
    k, n = out["realised_errors"], out["n_targets"]
    out["error_rate_cp95_upper"] = float(beta.ppf(0.95, k + 1, n - k)) if k < n else 1.0
    # calibration by p_fail bins
    bins = [(0, .05), (.05, .2), (.2, .5), (.5, 1.01)]
    out["calibration"] = [dict(bin=b, n=len(v), mean_p_fail=float(np.mean([x["p_fail"] for x in v])) if v else None,
                               realised=float(np.mean([x["realised_wrong"] for x in v])) if v else None)
                          for b in bins for v in [[x for x in rows if b[0] <= x["p_fail"] < b[1]]]]
    # per model
    out["by_model"] = {m: dict(n=len(v), mae=float(np.mean([abs(x["resid"]) for x in v])),
                               bias=float(np.mean([x["resid"] for x in v])),
                               errors=sum(x["realised_wrong"] for x in v))
                       for m in {x["model"] for x in rows} for v in [[x for x in rows if x["model"] == m]]}
    return out


def main(B):
    rows = run(B)
    S = summary(rows)
    K.dump(dict(delta=DELTA, kp=KP, plan={m: list(map(str, v)) for m, v in PLAN.items()}, summary=S, targets=rows),
           K.RESULTS / "predict.json")
    md = ["# Forecast of structure gains at higher effort (predict.py)", "",
          "| model | fold | e0 -> e | rung | forecast | observed [95% CI] | const | 90% PI | decision | p_fail | wrong |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in rows:
        md.append(f"| {x['model']} | {x['fold']} | {x['e0']}->{x['effort']} | {x['rung']} | {x['forecast']*100:+.1f} | "
                  f"{x['observed']*100:+.1f} [{x['observed_ci'][0]*100:+.1f}, {x['observed_ci'][1]*100:+.1f}] | "
                  f"{x['const']*100:+.1f} | [{x['pi90'][0]*100:+.1f}, {x['pi90'][1]*100:+.1f}] | "
                  f"{'>=3' if x['decision'] else '<3'} | {x['p_fail']:.2f} | {'X' if x['realised_wrong'] else ''} |")
    md += ["", "## Summary", ""] + [f"- {k}: {v}" for k, v in S.items()]
    (K.RESULTS / "predict.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=1000)
    main(ap.parse_args().B)
