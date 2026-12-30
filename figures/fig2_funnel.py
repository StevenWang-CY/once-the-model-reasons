"""Funnel figure: every structure against compute-matched majority voting across effort, one panel per domain.

y = accuracy minus CoT majority voting with k = n calls (L1), paired by question, in points.
Open marks: each structure the ladder reports (homogeneous set on the chain and the star; default and
cross-validated role sets on the chain and the star; the six graph families with the default roles).
Filled marks: rungs L2, L3, L3' and L4 (point estimates; no interval bars).
Zero is majority voting (tick "MV"); dotted segments are one call (L0); the gray area is below the +3-point
non-superiority margin. High effort runs at n = 4 (design in the supplement).
Callouts mark the cells Section 4.1 cites: the homogeneous star at minimal effort on mathematics, L3' and the
homogeneous star at high effort on code, and L2 and L3 at minimal effort on multi-hop QA.

Usage: python fig2_funnel.py [report_gpt-5-nano.json]
"""
import json
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from style import BAND, HOMO, INK, PT, REPORT, ROLE, ROLES, TEXT_WIDTH, TOPO, save, setup

setup()
REP = json.loads(open(sys.argv[1] if len(sys.argv) > 1 else REPORT).read())

EFFORTS4 = ["minimal", "low", "medium", "high"]     # style.EFFORTS has three levels; high is the subset
SUBSET = "#ececec"                                   # shade of the high-effort (four-context) column
L3P = ROLES[2]                                       # dark orange: the cross-validated role set
DOT = (0, (1, 1.5))
# x offsets within an effort column: open marks, then the filled rung of the same family
XO = dict(homo=-0.34, L2=-0.23, role=-0.10, L3=0.01, L3p=0.11, graph=0.24, L4=0.35)
YLIM = (-11.8, 15.4)
FILLED = (("L2", HOMO, "*", 6.5), ("L3", ROLE, "s", 3.5), ("L3p", L3P, "D", 3.4), ("L4", TOPO, "o", 3.8))


def rows(fold):
    out = []
    for e in EFFORTS4:
        lv = REP["ladder"]["folds"][fold]["by_effort"][e]
        df, rg = lv["diffs"], lv["rungs"]
        fe = REP["variance"]["levers"]["topology"][fold][e]["family_effects"]
        # family means sit on the topology lever's question set; L3-chain (the default chain G0) anchors them
        assert rg["L3-chain"]["n_units"] == rg["L1"]["n_units"]
        grand = rg["L3-chain"]["mean"] - fe["G0"]["centred_effect"]

        def d(k):
            return 100 * df[k]["diff"], 100 * df[k]["ci"][0], 100 * df[k]["ci"][1]

        out.append({
            "one": -100 * df["L1-L0"]["diff"],
            "homo": [d("L2-chain-L1")[0], d("L2-star-L1")[0]],
            "role": [d(k)[0] for k in ("L3-chain-L1", "L3-star-L1", "L3p-chain-L1", "L3p-star-L1")],
            "graph": [100 * (grand + v["centred_effect"] - rg["L1"]["mean"]) for v in fe.values()],
            "L2": d("L2-L1"), "L3": d("L3-L1"), "L3p": d("L3p-L1"), "L4": d("L4-L1"), "star": d("L2-star-L1"),
        })
    return out


def column(ax, x, vals, col, mk, size):
    """Open marks for one family of structures, nudged apart where values nearly coincide."""
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    xs, prev, k = [x] * len(vals), None, 0
    for i in order:
        k = k + 1 if prev is not None and vals[i] - prev < 0.6 else 0
        xs[i] = x + (0.035 if k % 2 else -0.035) * ((k + 1) // 2)
        prev = vals[i]
    ax.scatter(xs, vals, s=size, marker=mk, facecolor="white", edgecolor=col, lw=0.7, zorder=3)


def panel(ax, fold, title):
    rs = rows(fold)
    ax.axhline(0, color=INK, lw=0.9, zorder=2)
    ax.axhspan(YLIM[0], 3, color=BAND, lw=0, zorder=0)
    for i, r in enumerate(rs):
        ax.plot([i - 0.43, i + 0.43], [r["one"]] * 2, color=INK, lw=1.0, ls=DOT, zorder=2)
        column(ax, i + XO["homo"], r["homo"], HOMO, "*", 24)
        column(ax, i + XO["role"], r["role"], ROLE, "s", 10)
        column(ax, i + XO["graph"], r["graph"], TOPO, "o", 11)
        for key, col, mk, ms in FILLED:
            ax.plot(i + XO[key], r[key][0], ls="", marker=mk, ms=ms, mfc=col, mec=col, zorder=4)
    ax.set_xticks(range(4), EFFORTS4)
    ax.set_xlim(-0.5, 3.62)
    ax.set_ylim(*YLIM)
    ax.set_yticks([-10, -5, 0, 5, 10], ["\u221210", "\u22125", "MV", "+5", "+10"])
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_title(title, loc="left", fontsize=PT + 1, fontweight="bold", pad=3)
    ax.set_xlabel("Reasoning effort", labelpad=2)
    return rs


fig = plt.figure(figsize=(TEXT_WIDTH, 2.2))
gs = fig.add_gridspec(1, 3, wspace=0.07, left=0.062, right=0.995, bottom=0.173, top=0.777)
axes = [fig.add_subplot(gs[0, 0])]
axes += [fig.add_subplot(gs[0, j], sharey=axes[0]) for j in (1, 2)]
data = {}
for ax, fold, lab in zip(axes, "MCQ", ("(a) Mathematics", "(b) Code", "(c) Multi-hop QA")):
    data[fold] = panel(ax, fold, lab)
for ax in axes[1:]:
    plt.setp(ax.get_yticklabels(), visible=False)
    ax.tick_params(axis="y", length=0)
axes[0].set_ylabel("Accuracy minus MV (points)", labelpad=2)

# (a) mathematics, minimal: the homogeneous star is the one structure above SC (interval cited in the text)
a, b, c = axes
m = data["M"][0]["star"][0]
a.text(XO["homo"] + 0.06, m + 0.9, f"homog. star +{m:.1f}", fontsize=PT, color=HOMO, va="bottom")
# (b) code, high: L3' and the homogeneous star
m = data["C"][3]["star"][0]
b.text(3 + XO["homo"] - 0.09, m, f"homog. star +{m:.1f}", fontsize=PT, color=HOMO, ha="right", va="center")
m = data["C"][3]["L3p"][0]
b.text(3 + XO["L3p"], m + 3.6, f"L3\u2032 +{m:.1f}", fontsize=PT, color=L3P, ha="center", va="bottom")
# (c) multi-hop QA, minimal: L2 and L3 well above SC
for key, col, dy in (("L2", INK, 0.9), ("L3", ROLE, -0.9)):
    m = data["Q"][0][key][0]
    c.text(0.47, m + dy, f"{key} +{m:.1f}", fontsize=PT, color=col, va="center")

key = [Line2D([], [], ls="", marker="*", ms=6.5, mfc="white", mec=HOMO, label="homogeneous"),
       Line2D([], [], ls="", marker="*", ms=6.5, mfc=HOMO, mec=HOMO, label="L2 homogeneous"),
       Line2D([], [], ls="", marker="s", ms=3.5, mfc="white", mec=ROLE, label="role set"),
       Line2D([], [], ls="", marker="s", ms=3.5, mfc=ROLE, mec=ROLE, label="L3 default roles"),
       Line2D([], [], ls="", marker="o", ms=3.8, mfc="white", mec=TOPO, label="graph family"),
       Line2D([], [], ls="", marker="D", ms=3.4, mfc=L3P, mec=L3P, label="L3\u2032 best role set"),
       Line2D([], [], ls=DOT, color=INK, lw=1.0, label="single call (L0)"),
       Line2D([], [], ls="", marker="o", ms=3.8, mfc=TOPO, mec=TOPO, label="L4 best graph"),
       Patch(facecolor=BAND, edgecolor="none", label="less than +3 margin")]
fig.legend(handles=key, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.53, 1.01),
           handletextpad=0.4, columnspacing=1.4, handlelength=1.6, labelspacing=0.25)
save(fig, "fig2_funnel")
