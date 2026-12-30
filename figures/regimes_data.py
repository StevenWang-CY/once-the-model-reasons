"""Shared data for the task-regime figure (fig_regimes.py).

Mathematics and code: report_gpt-5-nano.json theory.SA, the single-agent sources of jobsets.json
(srcSA_nano at minimal and low, srcSA_nano_med at medium, srcSA_nano_high at high). Multi-hop QA:
results/regimes.json (format-matched srcSA_Qn_* sets). regimes.py reads the same sources
for M and C, and this module asserts that the two files agree. Same questions at every effort; 8 resamples per
question, 4 at high effort.
"""
import json
import math

import style

EFF = ["minimal", "low", "medium", "high"]
DOM = {"M": ("Mathematics", "#1a1a1a", "o", "-"),
       "C": ("Code", "#1f78d1", "s", (0, (4, 1.6))),
       "Q": ("Multi-hop QA", "#2a9d55", "^", (0, (1, 1.3)))}
REG = json.loads((style.HERE.parent / "results" / "regimes.json").read_text())
SA = json.loads(style.REPORT.read_text())["theory"]["SA"]


def cell(d, e):
    """Point estimate and 95% question-level bootstrap interval of accuracy, Pi and rho for one cell."""
    if d == "Q":
        c = REG[d][e]
        return {"acc": c["acc"], "Pi": c["Pi"], "rho": c["rho"], "ci": {k: c["ci"][k] for k in ("acc", "Pi")}}
    s = SA[f"{d}|{e}"]
    assert s["status"] == "available" and all(cv["graded_coverage"] == 1.0 for cv in s["coverage"]), (d, e)
    out = {"acc": s["p_bar"], "Pi": s["Pi"], "rho": s["rho_identity"],
           "ci": {"acc": s["ci"]["p_bar"], "Pi": s["ci"]["Pi"]}}
    r = REG[d][e]
    assert all(abs(out[k] - r[k]) < 1e-4 for k in ("acc", "Pi", "rho")), (d, e)
    return out


CELLS = {d: {e: cell(d, e) for e in EFF} for d in DOM}


def decomposition(d):
    """Minimal-to-high change in ln Pi = polarization ln(1 - rho) + ceiling ln[p(1 - p)]."""
    lo, hi = CELLS[d]["minimal"], CELLS[d]["high"]
    dec = {"total": math.log(hi["Pi"] / lo["Pi"]), "pol": math.log((1 - hi["rho"]) / (1 - lo["rho"])),
           "ceil": math.log(hi["acc"] * (1 - hi["acc"]) / (lo["acc"] * (1 - lo["acc"])))}
    ref = REG[d]["decomposition_min_to_high"]
    assert abs(dec["total"] - ref["dlnPi"]) < 2e-3 and abs(dec["pol"] - ref["polarisation"]) < 2e-3, d
    return dec
