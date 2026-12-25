#!/usr/bin/env python3
"""Score the stratified pilot against a truth computed from the questions it did not run.

No API calls, no network. Stored run records only, read through analysis with every cache redirected to a
copy outside the repository (see --cache), so the cache of the repository is not written.

The validation of Section 5 (analysis/active.py) compares a pilot of m questions with the verdict of the full
experiment on all N questions, so the pilot's own runs also enter the truth. Here the truth is the verdict of the
full experiment computed from the N - m questions the pilot did not run, with the same strata and weights:
  truth_ho = sum_h (N_h / N) * mean of d over the unsampled questions of stratum h,  verdict 1[truth_ho >= 3 pts]
(weights renormalised over strata that keep at least one question). Pilot and truth then share no execution.

The pilot is exactly the stratified pilot of active.py (same allocation code). Its failure probability is evaluated
with the paper's factor 1 - m_h/N_h and with the factor 1 / (1 - m_h/N_h) that matches a truth on the held-out
questions (Var(est - truth_ho) = sum_h W_h^2 S_h^2 (1/m_h + 1/(N_h - m_h))).

Also recomputes, on the validation of active.json, the "gain over majority voting" of each decision rule.

Usage: python3 experiments/pilot_validation/heldout_scoring.py --cache <dir with a copy of analysis/cache> [--R 400]
Writes results/pilot_heldout.json and pilot_heldout.md.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

DELTA = 0.03
BUDGETS = (16, 32, 64)
BINS = [(0, .01), (.01, .05), (.05, .2), (.2, .5)]


def load(cache):
    import common as K      # noqa: E402
    K.CACHE = Path(cache)
    import ladder as LD     # noqa: E402
    LD.MV_CACHE = Path(cache) / "mv_classes.json"
    import active as AC     # noqa: E402
    assert AC.DELTA == DELTA
    return AC.cells()


def pilot(d, strata, m, rng):
    """active.active() with the same draws; also returns, per stratum, the pool order and the questions used."""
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
        return max(v, 1.0 / (4 * (k + 1)))

    rest = m - sum(used.values())
    if rest > 0:
        w = {h: Nh[h] * np.sqrt(svar(h, used[h])) for h in hs}
        tot = sum(w.values())
        for h in sorted(hs, key=lambda h: -w[h]):
            used[h] += min(Nh[h] - used[h], int(round(rest * w[h] / tot)))
        left = m - sum(used.values())
        for h in sorted(hs, key=lambda h: -w[h]):
            add = min(Nh[h] - used[h], max(left, 0))
            used[h] += add
            left -= add
    est, v_paper, v_ho = 0.0, 0.0, 0.0
    num, den = 0.0, 0.0
    for h in hs:
        k = used[h]
        Wh = Nh[h] / N
        f = k / Nh[h]
        est += Wh * d[pools[h][:k]].mean()
        base = Wh ** 2 * svar(h, k) / k
        v_paper += base * (1 - f)
        v_ho += base * (1 / (1 - f) if f < 1 else 1.0)
        rest_ix = pools[h][k:]
        if len(rest_ix):
            num += Wh * d[rest_ix].mean()
            den += Wh
    return est, np.sqrt(v_paper), np.sqrt(v_ho), num / den


def pf(est, se):
    return float(norm.cdf(-abs(est - DELTA) / max(se, 1e-9)))


def summarise(rows, key_truth, key_pf):
    """Pooled over settings (equal weight: R pilots each)."""
    say = np.concatenate([r["say"] for r in rows])
    tru = np.concatenate([r[key_truth] for r in rows])
    p = np.concatenate([r[key_pf] for r in rows])
    err = say != tru
    pos, neg = tru, ~tru
    out = dict(agreement=float(1 - err.mean()), always_no=float(1 - tru.mean()),
               recall=float(say[pos].mean()) if pos.any() else None,
               false_alarm=float(say[neg].mean()) if neg.any() else None,
               mean_p_fail=float(p.mean()), share_pos=float(tru.mean()))
    out["balanced"] = (out["recall"] + 1 - out["false_alarm"]) / 2
    out["ppv"] = float(tru[say].mean()) if say.any() else None
    out["calibration"] = []
    for lo, hi in BINS:
        s = (p >= lo) & (p < hi)
        out["calibration"].append(dict(bin=[lo, hi], share=float(s.mean()),
                                       mean_p=float(p[s].mean()) if s.any() else None,
                                       realised=float(err[s].mean()) if s.any() else None))
    s = p < 0.05
    out["below5"] = dict(share=float(s.mean()), realised=float(err[s].mean()) if s.any() else None)
    return out


def gain_over_voting(targets):
    """The validation of active.json: expected gain over majority voting per setting, in points, of each rule.
    A rule that says 'gain' adopts the structure and earns the full-experiment Delta; 'no gain' keeps voting (0)."""
    act = [t for t in targets if t["strategy"] == "active"]
    keyset = {(t["model"], t["fold"], t["effort"], t["rung"]) for t in act}
    n = len(keyset)
    one = {}
    for t in act:
        one.setdefault((t["model"], t["fold"], t["effort"], t["rung"]), t)
    D = np.array([one[k]["Delta"] for k in sorted(one)])
    V = D >= DELTA
    res = dict(settings=n, always_no=0.0, always_gain=float(D.mean() * 100), ideal=float(D[V].sum() / n * 100))
    for m in BUDGETS:
        g = 0.0
        for t in act:
            if t["m"] != m:
                continue
            p_say = (1 - t["error_rate"]) if t["verdict"] else t["error_rate"]
            g += p_say * t["Delta"]
        res[f"pilot_m{m}"] = float(g / n * 100)
        res[f"share_of_ideal_m{m}"] = res[f"pilot_m{m}"] / res["ideal"]
    # mean reported p_fail on the 11 positives, by budget
    for m in BUDGETS:
        v = [t["mean_p_fail"] for t in act if t["m"] == m and t["verdict"]]
        res[f"pos_mean_p_fail_m{m}"] = [float(min(v)), float(max(v)), float(np.mean(v))]
    return res


def main(a):
    J = json.load(open(ROOT / "results" / "active.json"))["targets"]
    ref = {(t["model"], t["fold"], t["effort"], t["rung"]): t for t in J if t["strategy"] == "active" and t["m"] == 32}
    T = load(a.cache)
    rng = np.random.default_rng(20261121)
    checks = dict(settings=len(T), max_abs_delta_diff=0.0, n_mismatch=0)
    per = {m: [] for m in BUDGETS}
    for t in T:
        k = (t["model"], t["fold"], t["effort"], t["rung"])
        d, st = t["d"], t["strata"]
        N, Delta = len(d), float(d.mean())
        r0 = ref.get(k)
        if r0 is None or r0["N"] != N:
            checks["n_mismatch"] += 1
        else:
            checks["max_abs_delta_diff"] = max(checks["max_abs_delta_diff"], abs(r0["Delta"] - Delta))
        for m in BUDGETS:
            if m >= N:
                continue
            say, tru_full, tru_ho, p_paper, p_ho = [], [], [], [], []
            for _ in range(a.R):
                est, se_p, se_h, ho = pilot(d, st, m, rng)
                say.append(est >= DELTA)
                tru_full.append(Delta >= DELTA)
                tru_ho.append(ho >= DELTA)
                p_paper.append(pf(est, se_p))
                p_ho.append(pf(est, se_h))
            per[m].append(dict(key=k, N=N, Delta=Delta, ambiguous=bool(r0["ambiguous"]) if r0 else None,
                               say=np.array(say), full=np.array(tru_full), ho=np.array(tru_ho),
                               p_paper=np.array(p_paper), p_ho=np.array(p_ho)))
    S = {}
    for m in BUDGETS:
        rows = per[m]
        S[m] = dict(
            settings=len(rows),
            original=summarise(rows, "full", "p_paper"),
            heldout_paper_se=summarise(rows, "ho", "p_paper"),
            heldout_ho_se=summarise(rows, "ho", "p_ho"),
            heldout_clear=summarise([r for r in rows if r["ambiguous"] is False], "ho", "p_ho"),
            heldout_ambiguous=summarise([r for r in rows if r["ambiguous"]], "ho", "p_ho"),
            heldout_verdict_flips=float(np.mean([np.mean(r["ho"] != r["full"]) for r in rows])),
        )
    G = gain_over_voting(J)
    out = dict(R=a.R, seed=20261121, checks=checks, summary={str(m): v for m, v in S.items()}, gain_over_voting=G)
    (ROOT / "results" / "pilot_heldout.json").write_text(json.dumps(out, indent=1))

    def pc(x):
        return "n/a" if x is None else f"{100 * x:.1f}"
    md = ["# The pilot scored against a held-out truth (heldout_scoring.py)", "",
          f"Stored runs only, no API calls. R = {a.R} stratified pilots per setting and budget, seed 20261121. "
          "Truth = verdict of the full experiment on the questions the pilot did not run (same strata and weights). "
          "Percent of pilots, pooled over settings.", "",
          f"Checks: {checks['settings']} settings loaded; Delta and N match active.json "
          f"(largest |Delta difference| {checks['max_abs_delta_diff']:.1e}, mismatches {checks['n_mismatch']}).", "",
          "## Verdicts", "",
          "| m | truth | SE factor | agreement | always no gain | recall | false alarm | balanced acc. | PPV | mean p_fail | p_fail < 5%: share -> error |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in BUDGETS:
        for lab, key, fac in (("all N (paper)", "original", "1 - m_h/N_h"), ("held-out", "heldout_paper_se", "1 - m_h/N_h"),
                              ("held-out", "heldout_ho_se", "1/(1 - m_h/N_h)")):
            v = S[m][key]
            md.append(f"| {m} | {lab} | {fac} | {pc(v['agreement'])} | {pc(v['always_no'])} | {pc(v['recall'])} | "
                      f"{pc(v['false_alarm'])} | {pc(v['balanced'])} | {pc(v['ppv'])} | {pc(v['mean_p_fail'])} | "
                      f"{pc(v['below5']['share'])} -> {pc(v['below5']['realised'])} |")
    md += ["", "Share of pilots whose held-out truth differs from the all-N truth: " +
           ", ".join(f"m={m} {pc(S[m]['heldout_verdict_flips'])}" for m in BUDGETS), "",
           "## Held-out truth, clear and ambiguous settings (SE factor 1/(1 - m_h/N_h))", "",
           "| m | subset | agreement | always no gain | recall | false alarm |", "|---|---|---|---|---|---|"]
    for m in BUDGETS:
        for lab, key in (("75 clear", "heldout_clear"), ("15 ambiguous", "heldout_ambiguous")):
            v = S[m][key]
            md.append(f"| {m} | {lab} | {pc(v['agreement'])} | {pc(v['always_no'])} | {pc(v['recall'])} | {pc(v['false_alarm'])} |")
    md += ["", "## Calibration (mean reported p_fail -> realised error, share of pilots)", "",
           "| m | truth, SE factor | <1% | 1-5% | 5-20% | 20-50% |", "|---|---|---|---|---|---|"]
    for m in BUDGETS:
        for lab, key in (("all N, paper", "original"), ("held-out, paper", "heldout_paper_se"),
                         ("held-out, 1/(1-f)", "heldout_ho_se")):
            cells = [f"{pc(c['share'])}%: {pc(c['mean_p'])} -> {pc(c['realised'])}" for c in S[m][key]["calibration"]]
            md.append(f"| {m} | {lab} | " + " | ".join(cells) + " |")
    md += ["", "## Gain over majority voting on the validation of active.json, points per setting", "",
           f"always no gain {G['always_no']:+.2f}; always gain {G['always_gain']:+.2f}; "
           + "; ".join(f"pilot m={m} {G[f'pilot_m{m}']:+.2f} ({100 * G[f'share_of_ideal_m{m}']:.0f}% of ideal)" for m in BUDGETS)
           + f"; ideal (adopt exactly the positives) {G['ideal']:+.2f}.", "",
           "Mean reported p_fail on the 11 positive settings (min / max / mean, percent): " +
           "; ".join(f"m={m} {100 * G[f'pos_mean_p_fail_m{m}'][0]:.0f} / {100 * G[f'pos_mean_p_fail_m{m}'][1]:.0f} / "
                     f"{100 * G[f'pos_mean_p_fail_m{m}'][2]:.0f}" for m in BUDGETS)]
    (ROOT / "results" / "pilot_heldout.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--R", type=int, default=400)
    main(ap.parse_args())
