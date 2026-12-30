"""Ladder and structural variance for the anchor models: gpt-6-luna (none, low) and gpt-4.1-nano (none).

Same estimators as run_all.py (ladder.ladder_cell, variance.run) on the registry entries of each model.
Writes results/report_anchors.json and a short markdown summary. No API calls.
"""
import json
import sys

import common as K
import ladder as LD
import variance as VA

MODELS = {"luna": ("none", "low"), "4.1-nano": ("none",)}
RUNGS = ("L0", "L1", "L2", "L3", "L3p", "L4")
DIFFS = ("L1-L0", "L2-L1", "L3-L1", "L3p-L1", "L4-L1")


def main(B=2000):
    out, md = {}, ["# Anchor models: ladder and structural variance (run_anchors.py)", ""]
    for model, efforts in MODELS.items():
        rep = {"ladder": {}, "variance": {}}
        for fold in K.ALL_FOLDS:           # a fold without registered samples is skipped below
            for e in efforts:
                if not K.entries("sa", e, model, fold):
                    continue
                R = LD.ladder_cell(fold, e, model, B)
                rep["ladder"][f"{fold}|{e}"] = {k: v for k, v in R.items() if not k.startswith("_")}
                rungs = R.get("rungs", {})
                acc = "; ".join(f"{r} {rungs[r]['acc']:.3f}" for r in RUNGS if r in rungs and rungs[r].get("acc") is not None)
                dd = "; ".join(f"{k} {R['diffs'][k]['diff']*100:+.1f} [{R['diffs'][k]['ci'][0]*100:+.1f}, "
                               f"{R['diffs'][k]['ci'][1]*100:+.1f}]" for k in DIFFS if R.get("diffs", {}).get(k))
                md += [f"- **{model} {fold} {e}**: {acc}", f"  - {dd}"]
        var, _, _ = VA.run(model, B, efforts=efforts)
        rep["variance"] = var["levers"]
        for lever, d in var["levers"].items():
            for fold, de in d.items():
                for e, s in de.items():
                    p = s.get("pooled") or {}
                    if p:
                        md.append(f"- {model} {lever} {fold} {e}: SD {p.get('var_a_sd_pts')} pts (upper "
                                  f"{p.get('var_a_sd_pts_upper')}), perm p {(s.get('permutation_test') or {}).get('p_value')}, "
                                  f"CV best-default {p.get('cv_best_minus_default')}")
        out[model] = rep
    (K.RESULTS / "report_anchors.json").write_text(json.dumps(out, indent=1, default=str))
    (K.RESULTS / "report_anchors.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2000)
