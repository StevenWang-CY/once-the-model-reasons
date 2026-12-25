"""Mechanism figure (supplement, checks of the bounds of Section 3): each observed gain against the bound of its proposition, by effort (gpt-5-nano).

(a) Selection headroom (Proposition 1), one small panel per domain. Bars: the headroom H_n = pass@n - pass@1 on
    the ladder's own units, i.e. the rung "L1-pass@k-upper" minus L0 (an oracle choosing among the n
    majority-voting samples; n = 4 or 7 calls per question, n = 4 at high effort). Marks: the paired gains of
    L1 (majority voting), L2 (homogeneous MAS) and L4 (cross-validated best graph) over one call, with 95%
    question-level bootstrap intervals. Dashed: the looser bound (n - 1) Pi on the same units (off the top of the
    axis where it exceeds it). Mathematics and code from report_gpt-5-nano.json; multi-hop QA from the same report
    (ladder fold Q, format-matched single-agent sets srcSA_Qn_*), with Pi from regimes.json.
(b) Between-graph SD (Proposition 3): observed sqrt(var_a^topo) with its one-sided 95% upper bound, against the
    envelope (m_max - 1) Pi / 2 (mean over cells, theory.T2) and the no-harm envelope H_n / 2 (headroom of (a)).
(c) Role surplus (Proposition 4): top, the disagreement surplus S of answering nodes with different roles in the
    parallel graph of the main design (mechanism T-*, 95% interval); bottom, the role contrast (specialised minus
    homogeneous, 95% interval) and the between-role-set SD, in accuracy points.
(b) and (c) are mathematics and code only: the node-level mechanism and theory.T2 were not computed for QA.
High effort runs at n = 4 (design in the supplement).

Rebuild: python figures/fig_mechanism.py [report_gpt-5-nano.json]
"""
import json
import sys

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import style
from style import HOMO, INK, MUTE, PT, ROLE, RULE, TEXT_WIDTH, TITLE_PT, TOPO, plt

REP = json.loads(open(sys.argv[1] if len(sys.argv) > 1 else style.REPORT).read())
REG = json.loads((style.HERE.parent / "results" / "regimes.json").read_text())
EFF = ["minimal", "low", "medium", "high"]            # style.EFFORTS has three levels; high is the subset
TICKS = ["min", "low", "med", "high"]
SUBSET = "#ececec"                                    # shade of the high-effort (four-context) column
DOMAIN = {"M": ("Mathematics", "o"), "C": ("Code", "s"), "Q": ("Multi-hop QA", "^")}
RUNGS = (("L1", "L1 majority voting", "v", INK, 4.6, -0.22),
         ("L2", "L2 homogeneous MAS", "*", HOMO, 6.8, 0.0),
         ("L4", "L4 best graph (CV)", "o", TOPO, 4.2, 0.22))
MS = 4.2                                              # domain marks in (b) and (c)
DOT = (0, (1, 1.4))
LAD = REP["ladder"]["folds"]


def pts(x):
    return None if x is None else 100.0 * x


# ---------------------------------------------------------------------- data
def headroom(f, e):
    """H_n on the ladder units (oracle over the n MV samples minus one call) and (n - 1) Pi on the same units."""
    lv = LAD[f]["by_effort"][e]
    assert lv["complete"] and lv["sa"]["status"] == "available", (f, e)
    assert all(c["graded_coverage"] == 1.0 for c in lv["sa"]["coverage"]), (f, e)
    rg = lv["rungs"]
    hn = rg["L1-pass@k-upper"]["mean"] - rg["L0"]["mean"]
    units = lv["n_ladder_units"]
    if f == "Q":
        nq = REG["Q"][e]["n_q"]
        pi_all = pi_sub = REG["Q"][e]["Pi"]
        n_sub = nq
    else:
        sa = REP["theory"]["SA"][f"{f}|{e}"]
        nq, pi_all = sa["n_questions"], sa["Pi"]
        if e == "high":                               # the four contexts of the high-effort design
            ctxs = sorted({c["ctx"] for c in REP["theory"]["T2"][f"{f}|{e}"]["per_cell"]})
            pc = sa["per_context"]
            n_sub = sum(pc[c]["n"] for c in ctxs)
            pi_sub = sum(pc[c]["Pi"] * pc[c]["n"] for c in ctxs) / n_sub
    if e == "high":                                   # n = 4 only
        assert units == n_sub, (f, e, units, n_sub)
        bound = 3 * pi_sub
    else:                                             # every question once at n = 4 and once at n = 7
        assert units == 2 * nq, (f, e, units, nq)
        bound = (3 + 6) / 2 * pi_all
    return pts(hn), pts(bound)


def gains(f, e):
    d = LAD[f]["by_effort"][e]["diffs"]
    out = {}
    for r, *_ in RUNGS:
        x = d[f"{r}-L0"]
        out[r] = (pts(x["diff"]), pts(x["ci"][0]), pts(x["ci"][1]))
        if f in "MC":                                 # theory.T1 carries the same ladder differences
            t = REP["theory"]["T1"][f"{f}|{e}"][f"{r}_minus_L0"]
            assert abs(t["diff"] - x["diff"]) < 1e-9, (f, e, r)
    return out


def graph_sd(f, e):
    t = REP["theory"]["T2"][f"{f}|{e}"]
    assert t["status"] == "available", (f, e)
    tv = REP["variance"]["levers"]["topology"][f][e]
    assert abs(tv["pooled"]["var_a_sd_pts"] - t["observed_sd_pts"]) < 1e-9, (f, e)
    return t["observed_sd_pts"], t["observed_sd_upper_pts"], t["sd_bound_mean_pts"]


def surplus(f, e):
    tag = f"T-{e}"
    m = REP["mechanism"][f][tag]
    assert m["effort"] == e and not m.get("partial") and m["lever"] == "topology", (f, tag)
    rd = m["role_diversity"]["parallel"]
    return rd["surplus"], rd["ci"]["surplus"][0], rd["ci"]["surplus"][1]


def role_lever(f, e):
    v = REP["variance"]["levers"]["role"][f][e]
    assert v["status"] == "available", (f, e)
    s = v["spec_minus_homog_qboot"]
    return pts(s["diff"]), pts(s["ci"][0]), pts(s["ci"][1]), v["pooled"]["var_a_sd_pts"]


H = {(f, e): headroom(f, e) for f in "MCQ" for e in EFF}
G = {(f, e): gains(f, e) for f in "MCQ" for e in EFF}
SD = {(f, e): graph_sd(f, e) for f in "MC" for e in EFF}
S = {(f, e): surplus(f, e) for f in "MC" for e in EFF}
RL = {(f, e): role_lever(f, e) for f in "MC" for e in EFF}

# ---------------------------------------------------------------------- layout (inches -> figure fractions)
style.setup()
W, HT = TEXT_WIDTH, 2.5
fig = plt.figure(figsize=(W, HT))


def axes(x0, y0, w, h, **kw):
    return fig.add_axes([x0 / W, y0 / HT, w / W, h / HT], **kw)


Y0, PH = 0.20, 1.58                                    # bottom of the plots, plot height
A_X, A_W, A_GAP = 0.40, 0.93, 0.09
B_X, B_W = 3.87, 1.30
C_X, C_W = 5.66, 1.30


def effort_axis(ax, labels=True):
    ax.set_xlim(-0.5, 3.5)
    ax.set_xticks(range(4))
    ax.set_xticklabels(TICKS if labels else [])
    ax.tick_params(axis="x", length=0, pad=2.5)


def ci_mark(ax, x, y, lo, hi, mk, col, ms, mfc=None, z=4):
    ax.plot([x, x], [lo, hi], color=col, lw=0.7, zorder=z - 1, solid_capstyle="butt")
    ax.plot([x], [y], ls="", marker=mk, ms=ms, color=col, mfc=mfc or col, mec=col if mfc else "white",
            mew=0.8 if mfc else 0.3, zorder=z)


# ---------------------------------------------------------------------- (a) headroom
xs = np.arange(4)
a_axes = []
for i, f in enumerate("MCQ"):
    ax = axes(A_X + i * (A_W + A_GAP), Y0, A_W, PH, sharey=a_axes[0] if a_axes else None)
    a_axes.append(ax)
    effort_axis(ax)
    hn = [H[f, e][0] for e in EFF]
    bd = [H[f, e][1] for e in EFF]
    ax.bar(xs, hn, width=0.70, color=RULE, lw=0, zorder=1)
    ax.plot(xs, bd, color=MUTE, lw=0.8, ls=(0, (3, 2)), zorder=2)
    ax.axhline(0, color=MUTE, lw=0.6, zorder=1)
    for r, _, mk, col, ms, off in RUNGS:
        for x, e in zip(xs, EFF):
            y, lo, hi = G[f, e][r]
            ci_mark(ax, x + off, y, lo, hi, mk, col, ms)
    ax.text(0.5, 1.02, DOMAIN[f][0], transform=ax.transAxes, ha="center", va="bottom", color=INK)
    if i:
        ax.tick_params(axis="y", labelleft=False)
a_axes[0].set_ylim(-5.5, 22.5)
a_axes[0].set_yticks([0, 5, 10, 15, 20])
a_axes[0].set_ylabel("Gain over one call (points)", labelpad=2)

# ---------------------------------------------------------------------- (b) graph SD
bx = axes(B_X, Y0, B_W, PH)
effort_axis(bx)
for f, off in (("M", -0.13), ("C", 0.13)):
    mk = DOMAIN[f][1]
    x = xs + off
    env = [SD[f, e][2] for e in EFF]
    hh = [H[f, e][0] / 2 for e in EFF]
    bx.plot(x, hh, color=MUTE, lw=0.8, ls=DOT, marker=mk, ms=2.6, mfc="white", mec=MUTE, mew=0.6, zorder=2)
    bx.plot(x, env, color=MUTE, lw=0.8, marker=mk, ms=3.4, mfc="white", mec=MUTE, mew=0.7, zorder=3)
    for xi, e in zip(x, EFF):
        o, up, _ = SD[f, e]
        ci_mark(bx, xi, o, o, up, mk, TOPO, MS if mk == "o" else MS - 0.3, z=5)
bx.set_ylim(-0.5, 11)
bx.set_yticks([0, 2, 4, 6, 8, 10])
bx.set_ylabel("Between-graph SD (points)", labelpad=2)

# ---------------------------------------------------------------------- (c) role surplus and role lever
C_GAP = 0.10
CH_TOP = 0.66
c_bot = axes(C_X, Y0, C_W, PH - CH_TOP - C_GAP)
c_top = axes(C_X, Y0 + PH - CH_TOP, C_W, CH_TOP, sharex=c_bot)
effort_axis(c_top, labels=False)
effort_axis(c_bot)
c_top.tick_params(axis="x", labelbottom=False)
for f, off in (("M", -0.12), ("C", 0.12)):
    mk = DOMAIN[f][1]
    for x, e in zip(xs + off, EFF):
        s, lo, hi = S[f, e]
        ci_mark(c_top, x, s, lo, hi, mk, ROLE, MS if mk == "o" else MS - 0.3)
        c, clo, chi, _ = RL[f, e]
        ci_mark(c_bot, x, c, clo, chi, mk, ROLE, MS if mk == "o" else MS - 0.3)
    sd = [RL[f, e][3] for e in EFF]
    c_bot.plot(xs + off, sd, color=ROLE, lw=0.8, ls=(0, (3, 1.6)), marker=mk, ms=3.4, mfc="white", mec=ROLE,
               mew=0.7, zorder=3)
for ax in (c_top, c_bot):
    ax.axhline(0, color=MUTE, lw=0.6, zorder=1)
c_top.set_ylim(-0.27, 0.15)
c_top.set_yticks([-0.2, -0.1, 0, 0.1])
c_top.set_yticklabels(["−0.2", "−0.1", "0", "0.1"])
c_top.set_ylabel("Surplus $S$", labelpad=2)
c_bot.set_ylim(-7.5, 5.5)
c_bot.set_yticks([-5, 0, 5])
c_bot.set_ylabel("Points", labelpad=2)

# minus signs on the remaining numeric axes
for ax in a_axes[:1] + [bx, c_bot]:
    ax.set_yticklabels([f"{t:g}".replace("-", "−") for t in ax.get_yticks()])

# ---------------------------------------------------------------------- panel labels and legends
TOP = HT - 0.04
for x, lab in ((0.02, "(a)"), (B_X - 0.42, "(b)"), (C_X - 0.42, "(c)")):
    fig.text(x / W, TOP / HT, lab, fontsize=TITLE_PT, fontweight="bold", va="top", ha="left")

leg_kw = dict(frameon=False, handlelength=1.5, handletextpad=0.4, columnspacing=1.0, labelspacing=0.22,
              borderaxespad=0, borderpad=0, fontsize=PT)
ka = [Line2D([], [], ls="", marker=mk, ms=ms, color=col, mec="white", mew=0.3, label=lab)
      for _, lab, mk, col, ms, _ in RUNGS]
ka += [Patch(color=RULE, lw=0, label="headroom $H_n$"),
       Line2D([], [], color=MUTE, lw=0.8, ls=(0, (3, 2)), label="bound $(n-1)\\Pi$")]
fig.legend(handles=ka, loc="upper left", bbox_to_anchor=(0.36 / W, TOP / HT), ncol=2, **leg_kw)

kb = [Line2D([], [], ls="", marker="o", ms=MS, color=TOPO, mec="white", mew=0.3, label="observed SD"),
      Line2D([], [], color=MUTE, lw=0.8, marker="o", ms=3.4, mfc="white", mec=MUTE, mew=0.7,
             label="envelope $(m_{\\max}-1)\\Pi/2$"),
      Line2D([], [], color=MUTE, lw=0.8, ls=DOT, marker="o", ms=2.6, mfc="white", mec=MUTE, mew=0.6,
             label="envelope $H_n/2$")]
fig.legend(handles=kb, loc="upper left", bbox_to_anchor=((B_X - 0.10) / W, TOP / HT), ncol=1, **leg_kw)
kd = [Line2D([], [], ls="", marker="o", ms=MS, color=INK, mec="white", mew=0.3, label="Mathematics"),
      Line2D([], [], ls="", marker="s", ms=MS - 0.3, color=INK, mec="white", mew=0.3, label="Code")]
bx.legend(handles=kd, loc="upper right", bbox_to_anchor=(1.0, 1.0), **leg_kw)

kc = [Line2D([], [], ls="", marker="o", ms=MS, color=ROLE, mec="white", mew=0.3, label="role contrast"),
      Line2D([], [], color=ROLE, lw=0.8, ls=(0, (3, 1.6)), marker="o", ms=3.4, mfc="white", mec=ROLE, mew=0.7,
             label="role-set SD")]
fig.legend(handles=kc, loc="upper left", bbox_to_anchor=((C_X - 0.10) / W, TOP / HT), ncol=1, **leg_kw)

style.save(fig, "fig_mechanism")

# ---------------------------------------------------------------------- plotted numbers (for checking the text)
for f in "MCQ":
    print(DOMAIN[f][0])
    for e in EFF:
        g = G[f, e]
        print(f"  {e:7s} H_n {H[f, e][0]:5.1f}  (n-1)Pi {H[f, e][1]:5.1f}  " +
              "  ".join(f"{r}-L0 {g[r][0]:+5.1f} [{g[r][1]:+.1f},{g[r][2]:+.1f}]" for r, *_ in RUNGS))
for f in "MC":
    print(DOMAIN[f][0], "graph SD / upper / (m_max-1)Pi/2 / H_n/2:",
          "; ".join(f"{e} {SD[f, e][0]:.1f}/{SD[f, e][1]:.1f}/{SD[f, e][2]:.1f}/{H[f, e][0] / 2:.1f}" for e in EFF))
    print(DOMAIN[f][0], "surplus S [CI]:", "; ".join(f"{e} {S[f, e][0]:+.3f} [{S[f, e][1]:+.3f},{S[f, e][2]:+.3f}]"
                                                    for e in EFF))
    print(DOMAIN[f][0], "role contrast [CI] / role-set SD:",
          "; ".join(f"{e} {RL[f, e][0]:+.1f} [{RL[f, e][1]:+.1f},{RL[f, e][2]:+.1f}] / {RL[f, e][3]:.1f}" for e in EFF))
