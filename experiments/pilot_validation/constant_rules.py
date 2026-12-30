#!/usr/bin/env python3
"""The agreement of the stratified pilot next to the rules that always, or never, adopt structure.

No API calls, no simulation. Reads results/active.json, the stored output of the validation reported in
Section 5 (90 settings, 400 pilots per setting and budget), and writes results/pilot_rules.json and pilot_rules.md.

Per budget m and pilot type, over the 90 settings with equal weight:
  agreement         share of pilots whose verdict equals the verdict of the full experiment
  always no gain    agreement of the rule that predicts "no gain of 3 points" everywhere = share of negative settings
  recall            share of pilots that say "gain" on the settings whose full experiment says "gain"
  false alarm       share of pilots that say "gain" on the settings whose full experiment says "no gain"
  balanced          (recall + 1 - false alarm) / 2; the rule that always predicts no gain scores 50
  PPV, NPV          share of "gain" (of "no gain") pilot verdicts that the full experiment confirms

Usage: python3 experiments/pilot_validation/constant_rules.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"
J = json.loads((RESULTS / "active.json").read_text())
NAMES = {"uniform": "uniform", "active-unlabelled": "split/unanimous", "active": "stratified"}


def metrics(v):
    err = np.array([x["error_rate"] for x in v])
    pos = np.array([x["verdict"] for x in v])
    tp, fn = (1 - err[pos]).sum(), err[pos].sum()
    tn, fp = (1 - err[~pos]).sum(), err[~pos].sum()
    return dict(settings=len(v), positives=int(pos.sum()), agreement=float(1 - err.mean()),
                always_no=float((~pos).mean()), recall=float(tp / pos.sum()) if pos.any() else None,
                false_alarm=float(fp / (~pos).sum()),
                balanced=float((tp / pos.sum() + tn / (~pos).sum()) / 2) if pos.any() else None,
                ppv=float(tp / (tp + fp)) if tp + fp > 0 else None, npv=float(tn / (tn + fn)))


def main():
    T = J["targets"]
    out = dict(source="results/active.json", R=J["R"], delta=J["delta"], tables={}, confident={}, by_rung={},
               positives=[])
    pc = lambda x: "n/a" if x is None else f"{100 * x:.1f}"   # noqa: E731
    md = ["# The pilot's agreement next to the rule that always predicts no gain (constant_rules.py)", "",
          f"Source: results/active.json (the validation of Section 5; {J['R']} pilots per setting "
          f"and budget; verdict = structure - L1 >= {J['delta'] * 100:.0f} points). No new runs. All numbers in percent.", "",
          "## All 90 settings", "",
          "| m | pilot | agreement | always no gain | recall on the positives | false alarm on the negatives | "
          "balanced accuracy | PPV | NPV |", "|---|---|---|---|---|---|---|---|---|"]
    for m in J["budgets"]:
        for s, name in NAMES.items():
            v = [x for x in T if x["m"] == m and x["strategy"] == s]
            k = metrics(v)
            out["tables"][f"m={m} {name}"] = k
            md.append(f"| {m} | {name} | {pc(k['agreement'])} | {pc(k['always_no'])} | {pc(k['recall'])} | "
                      f"{pc(k['false_alarm'])} | {pc(k['balanced'])} | {pc(k['ppv'])} | {pc(k['npv'])} |")
    md += ["", "The rule that always predicts no gain has recall 0, false alarm 0, balanced accuracy 50, and its NPV "
           "equals its agreement.", "",
           "## Clear and ambiguous settings (stratified pilot)", "",
           "A setting is ambiguous when the 95% interval of the full experiment contains 3 points.", "",
           "| m | settings | positives | agreement | always no gain | recall | false alarm |", "|---|---|---|---|---|---|---|"]
    for m in J["budgets"]:
        for lab, amb in (("clear", False), ("ambiguous", True)):
            v = [x for x in T if x["m"] == m and x["strategy"] == "active" and x["ambiguous"] == amb]
            k = metrics(v)
            out["tables"][f"m={m} stratified {lab}"] = k
            md.append(f"| {m} | {k['settings']} {lab} | {k['positives']} | {pc(k['agreement'])} | {pc(k['always_no'])} | "
                      f"{pc(k['recall'])} | {pc(k['false_alarm'])} |")
    md += ["", "## What the pilot reports about itself (stratified pilot)", "",
           "Pilots grouped by the failure probability they report. The rule that always predicts no gain gives no such "
           "signal.", "", "| m | reported p_fail | share of pilots | realised error |", "|---|---|---|---|"]
    for m in J["budgets"]:
        cal = J["summary"][f"m={m} active"]["calibration"]
        tot = sum(c["n"] for c in cal)
        groups = (("below 5%", cal[:2]), ("5% to 20%", cal[2:3]), ("20% to 50%", cal[3:]))
        for lab, cs in groups:
            n = sum(c["n"] for c in cs)
            real = sum(c["n"] * c["realised"] for c in cs) / n
            out["confident"][f"m={m} {lab}"] = dict(share=n / tot, realised=real)
            md.append(f"| {m} | {lab} | {pc(n / tot)} | {pc(real)} |")
    md += ["", "## By rung (stratified pilot, m = 32)", "",
           "| rung | settings | positives | agreement | always no gain | recall | false alarm |", "|---|---|---|---|---|---|---|"]
    for r in ("L2", "L3", "L3p", "L4"):
        v = [x for x in T if x["m"] == 32 and x["strategy"] == "active" and x["rung"] == r]
        k = metrics(v)
        out["by_rung"][r] = k
        md.append(f"| {r} | {k['settings']} | {k['positives']} | {pc(k['agreement'])} | {pc(k['always_no'])} | "
                  f"{pc(k['recall'])} | {pc(k['false_alarm'])} |")
    md += ["", "## The 11 positive settings (stratified pilot)", "",
           "| model | task | effort | rung | N | gain (points) | 95% interval | ambiguous | missed at m=32 | missed at m=64 |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    key = lambda x: (x["model"], x["fold"], x["effort"], x["rung"])   # noqa: E731
    m64 = {key(x): x for x in T if x["m"] == 64 and x["strategy"] == "active"}
    for x in sorted((x for x in T if x["m"] == 32 and x["strategy"] == "active" and x["verdict"]), key=lambda x: -x["Delta"]):
        y = m64.get(key(x))
        out["positives"].append(dict(model=x["model"], task=x["fold"], effort=x["effort"], rung=x["rung"], N=x["N"],
                                     gain=x["Delta"], ci=x["Delta_ci"], ambiguous=x["ambiguous"],
                                     missed_m32=x["error_rate"], missed_m64=y and y["error_rate"]))
        md.append(f"| {x['model']} | {x['fold']} | {x['effort']} | {x['rung']} | {x['N']} | {100 * x['Delta']:+.1f} | "
                  f"[{100 * x['Delta_ci'][0]:+.1f}, {100 * x['Delta_ci'][1]:+.1f}] | {'yes' if x['ambiguous'] else 'no'} | "
                  f"{pc(x['error_rate'])} | {pc(y and y['error_rate'])} |")
    (RESULTS / "pilot_rules.json").write_text(json.dumps(out, indent=1))
    (RESULTS / "pilot_rules.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
