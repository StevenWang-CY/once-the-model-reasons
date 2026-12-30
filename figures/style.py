"""Shared style for the paper's figures: the body typeface, one colour per rung, and a legibility gate.

Every figure is authored at the width it is included at (ACM text width 7.0 in, or a stated fraction of it),
sets all text in Libertinus Serif (the open successor of the Linux Libertine body font, SIL OFL 1.1, bundled
in fonts/), and must pass check(): no text box overlapping another, no text outside the canvas, and no glyph
below 8 pt.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from matplotlib.text import Text  # noqa: E402

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent / "results" / "report_gpt-5-nano.json"
TEXT_WIDTH = 7.0          # ACM sigconf \textwidth, inches
MIN_PT = 8.0              # smallest glyph allowed in any figure
PT, TITLE_PT = 8.0, 9.0

# The .ttf files, made from the .otf files by fonts/make_ttf.py: matplotlib embeds a font as a TrueType program, which an
# .otf file is not. They go to the head of the list, before an .otf of the same family installed on the machine.
for f in sorted((HERE / "fonts").glob("LibertinusSerif-*.ttf")):
    fm.fontManager.addfont(str(f))
    fm.fontManager.ttflist.insert(0, fm.fontManager.ttflist.pop())

# One colour per rung, used by every figure: majority voting black, homogeneous gray, roles orange,
# topology blue. Neutrals for text, rules and fills.
INK, MUTE, FAINT, RULE, PANEL, BAND = "#1a1a1a", "#666666", "#b5b5b5", "#d4d4d4", "#f5f5f5", "#ececec"
HOMO, ROLE, TOPO = "#6e6e6e", "#e07020", "#1f78d1"
ROLES = ("#e07020", "#f3b585", "#9c4710")
EFFORTS = ["minimal", "low", "medium"]


def setup():
    plt.rcParams.update({
        "font.family": "Libertinus Serif", "font.size": PT, "axes.labelsize": PT, "xtick.labelsize": PT,
        "ytick.labelsize": PT, "legend.fontsize": PT, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False, "hatch.linewidth": 0.45,
        "mathtext.fontset": "custom", "mathtext.rm": "Libertinus Serif",
        "mathtext.it": "Libertinus Serif:italic", "mathtext.bf": "Libertinus Serif:bold",
    })


def check(fig):
    """Raise SystemExit when a text box overlaps another, leaves the canvas, or is set below MIN_PT."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    boxes = [(t.get_text().replace("\n", " ")[:40], t.get_window_extent(rend), t.get_fontsize()) for t in texts]
    wpx, hpx = fig.canvas.get_width_height()
    problems = [f"overlap: {a[0]!r} / {b[0]!r}" for i, a in enumerate(boxes) for b in boxes[i + 1:]
                if a[1].overlaps(b[1])]
    problems += [f"outside canvas: {b[0]!r}" for b in boxes
                 if b[1].x0 < 0 or b[1].y0 < 0 or b[1].x1 > wpx or b[1].y1 > hpx]
    problems += [f"below {MIN_PT} pt: {b[0]!r} ({b[2]} pt)" for b in boxes if b[2] < MIN_PT - 1e-6]
    if problems:
        raise SystemExit("figure check failed:\n  " + "\n  ".join(problems))


def save(fig, name):
    """Write <name>.pdf beside this file with fixed metadata, so unchanged inputs give unchanged bytes."""
    check(fig)
    out = HERE / f"{name}.pdf"
    fig.savefig(out, metadata={"CreationDate": None, "ModDate": None, "Producer": None, "Creator": None})
    print("wrote", out.relative_to(HERE.parent))
