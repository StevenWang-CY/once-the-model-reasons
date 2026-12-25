"""Supplement figure: accuracy against cost per question for the benefit ladder, one panel per domain.

For each reasoning effort (gpt-5-nano), the majority-voting (MV) curve over k = 1..K samples of that effort
(K = 8; K = 4 at high effort, which runs on a four-context subset) and the ladder rungs of the same effort:
L0 single call (= SC at k = 1), L2 homogeneous MAS, L3 role-specialised MAS (default role set), L3' cross-validated
best role set, L4 cross-validated best of 8 graphs. L2, L3 and L3' are the means of their chain and star versions,
as in the ladder. High effort is drawn with a dashed grey SC curve and open marks. The configurations of the effort pilot
(E1 to E7) are not drawn.

Data: results/report_gpt-5-nano.json, ladder.folds[F].by_effort[e].rungs (mean, usd_per_question).
Usage: python fig_ladder_cost.py [report_gpt-5-nano.json]  ->  figures/fig_ladder_cost.pdf
"""
import json
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter

from style import HOMO, INK, MUTE, PT, REPORT, ROLE, ROLES, TEXT_WIDTH, TITLE_PT, TOPO, save, setup

setup()
REP = json.loads(open(sys.argv[1] if len(sys.argv) > 1 else REPORT).read())
EFFORTS4 = ["minimal", "low", "medium", "high"]
DOMAINS = [("M", "(a) Mathematics"), ("C", "(b) Code"), ("Q", "(c) Multi-hop QA")]
# rung -> (legend label, marker, colour, marker size)
RUNGS = {"L2": ("L2 homogeneous", "*", HOMO, 7.4),
         "L3": ("L3 role-specialized", "s", ROLE, 4.0),
         "L3p": ("L3′ CV-best role set", "^", ROLES[2], 4.6),
         "L4": ("L4 CV-best graph", "o", TOPO, 5.8)}
DRAW_ORDER = ["L2", "L4", "L3", "L3p"]
L0_MK, L0_MS = "D", 3.4
SC_HIGH = (0, (3.0, 1.6))
# SC curves darken with effort; high effort (a four-context subset) is dashed with open marks.
TONE = {"minimal": "#909090", "low": "#5f5f5f", "medium": INK, "high": INK}

# Effort label beside each SC curve: (anchor k, dx points, dy points, ha, va). Labels sit left of the single call
# (k = 1) or right of the last sample, wherever the panel leaves room.
LEFT, RIGHT = (1, -5, 0, "right", "center"), (None, 5, 0, "left", "center")
LABEL_AT = {
    "M": {"minimal": (1, 5, -4, "left", "top"), "low": LEFT, "medium": LEFT, "high": RIGHT},
    "C": {"minimal": RIGHT, "low": LEFT, "medium": LEFT, "high": RIGHT},
    "Q": {"minimal": RIGHT, "low": LEFT, "medium": (1, -4, 3, "right", "bottom"), "high": LEFT},
}
YLIM = {"M": (48, 83), "C": (53, 93), "Q": (49, 73)}
XLIM = {"M": (3e-4, 8e-2), "C": (3.5e-4, 8.5e-2), "Q": (4e-5, 1.4e-2)}
XTICKS = {"M": [0.001, 0.003, 0.01, 0.03], "C": [0.001, 0.003, 0.01, 0.03], "Q": [0.0001, 0.001, 0.01]}
YTICKS = {"M": [50, 60, 70, 80], "C": [60, 70, 80, 90], "Q": [50, 60, 70]}


def usd(x):
    return f"${x:.2f}" if x >= 0.01 else f"${x:.3f}" if x >= 0.001 else f"${x:.4f}"


def panel(ax, fold, title):
    by = REP["ladder"]["folds"][fold]["by_effort"]
    for e in EFFORTS4:
        cell = by[e]
        assert cell["sa"]["status"] == "available" and cell["complete"], (fold, e)
        rg = cell["rungs"]
        high = e == "high"
        col_sc = TONE[e]
        sc = sorted((int(k[4:]), v) for k, v in rg.items() if k.startswith("SC-k") and v.get("mean") is not None)
        assert sc[0][1]["mean"] == rg["L0"]["mean"]          # L0 is SC at k = 1
        ks = [k for k, _ in sc]
        xs = [v["usd_per_question"] for _, v in sc]
        ys = [100 * v["mean"] for _, v in sc]
        ax.plot(xs, ys, color=col_sc, lw=0.9, ls=SC_HIGH if high else "-", zorder=2)
        ax.plot(xs[1:], ys[1:], ls="", marker="o", ms=2.0, color=col_sc, zorder=2)
        ax.plot(xs[0], ys[0], ls="", marker=L0_MK, ms=L0_MS, mec=col_sc, mew=0.9,
                mfc="white" if high else col_sc, zorder=4)
        for r in DRAW_ORDER:                                   # small marks last, so stacked marks stay visible
            _, mk, col, ms = RUNGS[r]
            v = rg[r]
            ax.plot(v["usd_per_question"], 100 * v["mean"], ls="", marker=mk, ms=ms, mec=col if high else "white",
                    mew=0.9 if high else 0.45, mfc="white" if high else col, zorder=4 if high else 5)
        k, dx, dy, ha, va = LABEL_AT[fold][e]
        i = ks.index(k) if k else len(ks) - 1
        ax.annotate(e, (xs[i], ys[i]), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, color=col_sc,
                    fontsize=PT)
    ax.set_xscale("log")
    ax.set_xlim(*XLIM[fold])
    ax.set_ylim(*YLIM[fold])
    ax.set_xticks(XTICKS[fold], [usd(t) for t in XTICKS[fold]])
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=range(2, 10), numticks=12))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(YTICKS[fold])
    ax.set_title(title, loc="left", fontsize=TITLE_PT, fontweight="bold", pad=3)
    ax.set_xlabel("Cost per question (log scale)", labelpad=2)


fig = plt.figure(figsize=(TEXT_WIDTH, 2.8))
gs = fig.add_gridspec(1, 3, wspace=0.22, left=0.062, right=0.995, bottom=0.15, top=0.79)
axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
for ax, (fold, title) in zip(axes, DOMAINS):
    panel(ax, fold, title)
axes[0].set_ylabel("Accuracy (%)")

# Mathematics: the matched-cost comparison quoted in the text (two medium-effort samples vs eight low-effort ones).
m = REP["ladder"]["folds"]["M"]["by_effort"]
for e, k, xy, ha, va in (("medium", 2, (-2, 3), "right", "bottom"), ("low", 8, (3, -2), "left", "top")):
    v = m[e]["rungs"][f"SC-k{k}"]
    axes[0].annotate(f"k={k}", (v["usd_per_question"], 100 * v["mean"]), xytext=xy, textcoords="offset points",
                     ha=ha, va=va, color=TONE[e], fontsize=PT)

key = [Line2D([], [], ls="-", lw=0.9, color=INK, marker="o", ms=2.0, label="MV, k = 1, …, 8 (darker: more effort)"),
       Line2D([], [], ls="", marker=L0_MK, ms=L0_MS, mfc=INK, mec=INK, label="L0 single call (MV, k = 1)")]
key += [Line2D([], [], ls="", marker=mk, ms=ms, mfc=col, mec=col, label=lab) for lab, mk, col, ms in RUNGS.values()]
key += [Line2D([], [], ls=SC_HIGH, lw=0.9, color=MUTE, marker=L0_MK, ms=L0_MS, mfc="white", mec=MUTE,
               label="high: 4-context subset, k ≤ 4")]
fig.legend(handles=key, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0),
           handletextpad=0.4, columnspacing=1.2, handlelength=1.8, labelspacing=0.3)
save(fig, "fig_ladder_cost")
