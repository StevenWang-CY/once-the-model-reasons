"""The pilot of Section 5 on settings that it was not designed on. No API calls.

The pilot (analysis/active.py) was designed and validated on 90 combinations of model, task, effort level and rung, the
settings of results/active.json. The other 30 combinations of Table 2 were run after the pilot was fixed: gpt-6-luna,
gpt-4.1-nano and gpt-oss-20b on question answering (24), and six rungs of gpt-oss-20b on mathematics and code. This script
runs the pilot, unchanged, on these. Nothing of the pilot is fitted to them: strata, allocation, floor of the variance,
threshold of 3 points and the formula of the failure probability come from analysis/active.py. The rule to run it once and
to report whatever it shows was written down before it was run on them.

    python experiments/pilot_validation/new_settings.py            the 30 settings -> results/pilot_new_settings.json
    python experiments/pilot_validation/new_settings.py --known    the 90 settings of active.json, as a check of this
                                                                   script: prints both results, writes nothing
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
AN, RESULTS = ROOT / "analysis", ROOT / "results"
sys.path.insert(0, str(AN))
import active as A      # noqa: E402
import common as K      # noqa: E402

R, SEED, BUDGETS = 400, 20261223, (32, 64)
KNOWN = json.loads((RESULTS / "active.json").read_text())
key = lambda x: (x["model"], x["fold"], x["effort"], x["rung"])  # noqa: E731
SEEN = {key(t) for t in KNOWN["targets"]}


def settings(known):
    """The settings of active.cells(), loaded only for the cells that hold a wanted rung."""
    K.REGISTRY = AN / ("jobsets_pilot.json" if known else "jobsets.json")
    entries = K.entries
    wanted = lambda model, fold, e: any(((model, fold, e, r) in SEEN) == known for r in A.RUNGS)  # noqa: E731
    K.entries = lambda lever, e, model, fold, *a, **kw: entries(lever, e, model, fold, *a, **kw) if wanted(model, fold, e) else []
    return [t for t in A.cells() if (key(t) in SEEN) == known]


def pilots(job):
    """Repeated pilots on one setting at every budget, for the stratified and the uniform pilot."""
    i, t = job
    rng = np.random.default_rng([SEED, i])
    d, st, N = t["d"], t["strata"], len(t["d"])
    delta, groups = float(d.mean()), {}
    for j, c in enumerate(t["ctx"]):
        groups.setdefault(c, []).append(j)
    boot = [d[np.concatenate([rng.choice(v, len(v)) for v in groups.values()])].mean() for _ in range(2000)]
    ci = [float(np.quantile(boot, q)) for q in (.025, .975)]
    out = []
    for m in BUDGETS:
        if m >= N:
            continue
        for name in ("stratified", "uniform"):
            draws = [(A.active(d, st, m, rng)[:2] if name == "stratified" else A.uniform(d, m, rng)) for _ in range(R)]
            said = np.array([e >= A.DELTA for e, _ in draws])
            out.append(dict(zip(("model", "fold", "effort", "rung"), key(t)), N=N, m=m, pilot=name, delta=delta, ci=ci, gain=bool(delta >= A.DELTA),
                            ambiguous=bool(ci[0] < A.DELTA <= ci[1]), says_gain=float(said.mean()),
                            error=float((said != (delta >= A.DELTA)).mean()), p_fail=[A.p_fail(e, se) for e, se in draws],
                            wrong=[bool(x) for x in said != (delta >= A.DELTA)]))
    return out


def summary(rows):
    S = {}
    for m in BUDGETS:
        for name in ("stratified", "uniform"):
            v = [x for x in rows if x["m"] == m and x["pilot"] == name]
            if not v:
                continue
            pos, neg = [x for x in v if x["gain"]], [x for x in v if not x["gain"]]
            pf, wrong = (np.concatenate([x[k] for x in v]) for k in ("p_fail", "wrong"))
            mean = lambda y: float(np.mean(y)) if len(y) else None  # noqa: E731
            sure = pf < .05
            S[f"m={m} {name}"] = dict(settings=len(v), gains=len(pos), ambiguous=sum(x["ambiguous"] for x in v), agreement=1 - mean([x["error"] for x in v]),
                                      recall=mean([x["says_gain"] for x in pos]), false_alarm=mean([x["says_gain"] for x in neg]),
                                      false_alarm_clear=mean([x["says_gain"] for x in neg if not x["ambiguous"]]),
                                      false_alarm_worst=max((x["says_gain"] for x in neg), default=None),
                                      mean_p_fail=mean(pf), fails=mean(wrong), share_sure=mean(sure), sure_fails=mean(wrong[sure]))
    return S


def show(S):
    pc = lambda x: "   --" if x is None else f"{100 * x:5.1f}"  # noqa: E731
    lines = [f"{'pilot':18s} {'settings':>8s} {'gains':>5s} {'ambig.':>6s} {'agrees':>7s} {'recall':>7s} {'false al.':>9s} {'clear':>6s} {'worst':>6s} "
             f"{'p_fail':>7s} {'fails':>6s} {'p<5%':>6s} {'of them wrong':>13s}"]
    for k, s in S.items():
        lines.append(f"{k:18s} {s['settings']:8d} {s['gains']:5d} {s['ambiguous']:6d} {pc(s['agreement']):>7s} {pc(s['recall']):>7s} {pc(s['false_alarm']):>9s} "
                     f"{pc(s['false_alarm_clear']):>6s} {pc(s['false_alarm_worst']):>6s} {pc(s['mean_p_fail']):>7s} {pc(s['fails']):>6s} {pc(s['share_sure']):>6s} {pc(s['sure_fails']):>13s}")
    return lines


def main(known):
    T = settings(known)
    print(f"{len(T)} settings", flush=True)
    with ProcessPoolExecutor(8) as pool:
        rows = [x for part in pool.map(pilots, enumerate(T)) for x in part]
    S = summary(rows)
    if known:
        print("\n".join(show(S)))
        for m in BUDGETS:
            for mine, stored in (("stratified", "active"), ("uniform", "uniform")):
                s, o = S[f"m={m} {mine}"], KNOWN["summary"][f"m={m} {stored}"]
                print(f"active.json, m={m} {mine:10s} agrees {100 * (1 - o['error_rate']):.1f} (here {100 * s['agreement']:.1f}), recall "
                      f"{100 * (1 - o['miss_pos']):.1f} ({100 * s['recall']:.1f}), false alarms {100 * o['false_alarm_neg']:.1f} ({100 * s['false_alarm']:.1f}), "
                      f"p_fail {100 * o['mean_p_fail']:.1f} ({100 * s['mean_p_fail']:.1f})")
        return
    lines = [f"The pilot of Section 5 on {len(T)} settings that it was not designed on; {R} pilots per setting and budget; percent.", "", *show(S), "",
             "Settings, stratified pilot (structure minus L1 in points with its 95% interval; share of pilots that say 'gain'):"]
    by = {(key(x), x["m"]): x for x in rows if x["pilot"] == "stratified"}
    for t in T:
        a, b = (by.get((key(t), m)) for m in BUDGETS)
        lines.append(f"  {t['model']:12s} {t['fold']} {t['effort']:7s} {t['rung']:4s} N={a['N']:3d}  {100 * a['delta']:+5.1f} [{100 * a['ci'][0]:+5.1f}, {100 * a['ci'][1]:+5.1f}]"
                     f"{' ambiguous' if a['ambiguous'] else '          '}  m=32 {100 * a['says_gain']:5.1f}   m=64 {100 * b['says_gain'] if b else float('nan'):5.1f}")
    for x in rows:
        del x["p_fail"], x["wrong"]
    (RESULTS / "pilot_new_settings.json").write_text(json.dumps(dict(R=R, seed=SEED, delta=A.DELTA, summary=S, settings=rows), indent=1) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main("--known" in sys.argv[1:])
