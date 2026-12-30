"""Figure: three tasks, three regimes of within-question randomness (gpt-5-nano, single-agent resamples).

Each domain's path through the (accuracy, Pi) plane from minimal to high effort, over curves of constant error
correlation rho, Pi = (1 - rho) p (1 - p) (Equation pidecomp / Proposition 2). Single-column figure: the
curves are labelled with their rho at the left edge, every point with its effort level, no error bars.
The decomposition of the change in ln Pi is given in the text of Section 4.2. Data: regimes_data.py.

Rebuild: python figures/fig_regimes.py
"""
import numpy as np

import style
from regimes_data import CELLS, DOM, EFF
from style import MUTE, RULE, plt

COLUMN_WIDTH = 3.33       # ACM sigconf \\columnwidth, inches (239.76 pt)

style.setup()
fig = plt.figure(figsize=(COLUMN_WIDTH, 2.1))
ax = fig.add_axes([0.150, 0.200, 0.835, 0.675])
X0, X1 = 0.455, 0.915

# Iso-rho curves, labelled at their left ends.
x = np.linspace(X0, X1, 200)
for rho in (0.5, 0.6, 0.7, 0.8, 0.9):
    ax.plot(x, (1 - rho) * x * (1 - x), color=RULE, lw=0.7, zorder=1)
    x_lab = X0 + 0.004
    ax.text(x_lab, (1 - rho) * x_lab * (1 - x_lab) + 0.0012, rf"$\rho={rho:.1f}$", color=MUTE, va="bottom",
            ha="left")

# Paths: one line style and marker per domain.
for d, (name, col, mk, ls) in DOM.items():
    cs = [CELLS[d][e] for e in EFF]
    ax.plot([c["acc"] for c in cs], [c["Pi"] for c in cs], color=col, lw=1.1, ls=ls, zorder=3)
    ax.plot([c["acc"] for c in cs], [c["Pi"] for c in cs], ls="", marker=mk, ms=4.2 if mk != "^" else 4.8,
            color=col, mec="white", mew=0.5, zorder=4)

# Effort labels (accuracy rises with effort, so every path runs minimal -> high from left to right). One
# "minimal" serves the coincident starts of mathematics and code; the QA labels alternate above and below
# the path because its points are close together.
P = {(d, e): (CELLS[d][e]["acc"], CELLS[d][e]["Pi"]) for d in DOM for e in EFF}


def lab(txt, xy, dx, dy, col, ha="left", va="center"):
    ax.text(xy[0] + dx, xy[1] + dy, txt, color=col, ha=ha, va=va)


lab("minimal", ((P["M", "minimal"][0] + P["C", "minimal"][0]) / 2, P["C", "minimal"][1]), 0, 0.0085, MUTE,
    ha="center")
lab("low", P["C", "low"], 0, 0.0085, DOM["C"][1], ha="center")
lab("medium", P["C", "medium"], 0.004, 0.0085, DOM["C"][1], ha="center")
lab("high", P["C", "high"], 0.010, 0.0030, DOM["C"][1])
lab("low", P["M", "low"], 0.008, 0.0060, MUTE)
lab("medium", P["M", "medium"], 0.008, 0.0060, MUTE)
lab("high", P["M", "high"], 0.010, 0.0, MUTE)
lab("minimal", P["Q", "minimal"], 0.004, 0.0085, DOM["Q"][1], ha="left")
lab("low", P["Q", "low"], -0.006, -0.0090, DOM["Q"][1], ha="right")
lab("medium", P["Q", "medium"], 0.0, -0.0185, DOM["Q"][1], ha="center")
lab("high", P["Q", "high"], 0.006, -0.0090, DOM["Q"][1], ha="left")

# Key of the three lines (domains), above the axes.
han = [plt.Line2D([], [], color=col, ls=ls, lw=1.1, marker=mk, ms=4.2 if mk != "^" else 4.8, mec="white",
                  mew=0.5) for (_, col, mk, ls) in DOM.values()]
fig.legend(han, [v[0] for v in DOM.values()], loc="upper center", bbox_to_anchor=(0.565, 1.005), ncol=3,
           frameon=False, handlelength=2.3, columnspacing=1.1, handletextpad=0.5, borderaxespad=0.1)

ax.set_xlim(X0, X1)
ax.set_ylim(0, 0.125)
ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
ax.set_yticks([0, 0.04, 0.08, 0.12])
ax.set_xlabel(r"Single-call accuracy $\bar p$")
ax.set_ylabel(r"Within-question randomness $\Pi$")

style.save(fig, "fig_regimes")
for d in DOM:
    print(d, " ".join(f"{e} acc={CELLS[d][e]['acc']:.3f} Pi={CELLS[d][e]['Pi']:.4f} rho={CELLS[d][e]['rho']:.3f}"
                      for e in EFF))
