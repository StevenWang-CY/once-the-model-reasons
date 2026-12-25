#!/usr/bin/env python3
"""Table 2 of the paper (the benefit ladder of every model), generated from the stored analysis results.

One block per domain. Columns are the ten model and effort settings of the study. Rows:

  cap         pass@n minus L1: the most that selecting among n             results/screen.json  cells[].R_n
              single-agent answers can add over majority voting
  L2..L4 - L1 each rung minus majority voting at equal calls               results/screen.json  cells[].rungs[].vs_L1
              the 95% interval that decides the bold                       results/report_gpt-5-nano.json,
                                                                           report_gpt-oss-20b.json and
                                                                           report_anchors.json (gpt-6-luna, gpt-4.1-nano)
  tokens      tokens per question, in thousands: majority voting           the same three reports, rungs[].tok_per_question
              (k_bar single calls) and the role-specialized MAS (L3)
  (Pi, L1 - L0)  only with --all-rows; the screen table of the supplement prints them

Values. screen.json stores every pooled value rounded to four decimals and, beside it, the value of each context at
full precision. The script pools the contexts (weights: questions per context) and prints that value, so each cell
is rounded once. The pooled value is used where it reproduces the stored four-decimal value; elsewhere (four cells
of gpt-6-luna without reasoning, where a few units are missing and the weights differ) the stored value is printed.

Nothing is typed by hand: rerun this script when a result file changes.

The table is written as Markdown, with its legend below it.

    python3 -I tables/tab_ladder.py                 # writes tables/tab_ladder.md
    python3 -I tables/tab_ladder.py --all-rows      # also prints Pi and L1 - L0
    python3 -I tables/tab_ladder.py --dry-run       # writes nothing; exit 1 if the stored table is out of date
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
AN = ROOT / "results"
OUT = HERE / "tab_ladder.md"

NANO = json.loads((AN / "report_gpt-5-nano.json").read_text())["ladder"]["folds"]
OSS = json.loads((AN / "report_gpt-oss-20b.json").read_text())["ladder"]["folds"]
ANCH = json.loads((AN / "report_anchors.json").read_text())
SCREEN = {(c["model"], c["fold"], c["effort"]): c
          for c in json.loads((AN / "screen.json").read_text())["cells"]}

# (key in screen.json, effort): the ten columns, in the order of the table.
COLS = [("nano", "minimal"), ("nano", "low"), ("nano", "medium"), ("nano", "high"),
        ("gpt-oss-20b", "low"), ("gpt-oss-20b", "medium"), ("gpt-oss-20b", "high"),
        ("luna", "none"), ("luna", "low"), ("4.1-nano", "none")]
FOLDS = [("M", "Mathematics"), ("C", "Code"), ("Q", "Multi-hop QA")]
MODEL_NAMES = {"nano": "gpt-5-nano", "gpt-oss-20b": "gpt-oss-20b", "luna": "gpt-6-luna", "4.1-nano": "gpt-4.1-nano"}
RUNGS = [("L2", "L2 - L1"), ("L3", "L3 - L1"), ("L3p", "L3' - L1"), ("L4", "L4 - L1")]
NOT_RUN = "\u2013"   # an en dash: the cell was not run
# Cells whose two stored 95% intervals fall on different sides of zero: {cell: (report, screen.json)}.
BORDERLINE = {}


def ladder_cell(model, fold, effort):
    """The ladder cell of one setting in the report of its model, or None."""
    if model == "nano":
        return NANO.get(fold, {}).get("by_effort", {}).get(effort)
    if model == "gpt-oss-20b":
        return OSS.get(fold, {}).get("by_effort", {}).get(effort)
    return ANCH[model]["ladder"].get(f"{fold}|{effort}")


def points(x):
    """A stored proportion as points with one decimal, formatted as the analysis reports and the submitted
    tables format it (the float times 100, then one decimal), so that every printed value is reproduced."""
    return f"{x * 100:.1f}"


def pts(x):
    """Signed points for a contrast."""
    return f"{x * 100:+.1f}"


def pts_plain(x):
    return points(x)


def pooled(sc, key, stored):
    """The pooled value of one quantity at full precision: the mean of the per-context values of screen.json,
    weighted by the questions of each context. Returned only if it reproduces the stored four-decimal value;
    otherwise the stored value is returned."""
    num = den = 0.0
    for c in sc["contexts"]:
        v = c.get(key)
        if v is None:
            continue
        num += c["n_q"] * v
        den += c["n_q"]
    if den and abs(num / den - stored) <= 5.0e-5 + 1e-12:
        return num / den
    return stored


def cell_values(model, fold, effort):
    """(cap, {rung: (difference to L1, bold)}) of one setting, or None when the setting was not run."""
    sc = SCREEN.get((model, fold, effort))
    cell = ladder_cell(model, fold, effort)
    if sc is None or cell is None:
        return None
    cap = pooled(sc, "R_n", sc["R_n"]["mean"])
    rungs = {}
    for rung, _ in RUNGS:
        d = cell["diffs"].get(f"{rung}-L1")
        if d is None or d.get("diff") is None or not has_runs(cell, rung):
            continue
        lo, hi = d["ci"]
        s = sc["rungs"].get(rung)
        if s is None:
            value = d["diff"]
        else:
            value = pooled(sc, f"{rung}-L1", s["vs_L1"]["diff"])
            slo, shi = s["vs_L1"]["ci"]
            # The interval of the report decides the bold. screen.json holds another bootstrap draw, whose interval can
            # end on the other side of zero when it nearly touches it; main() names such cells.
            if (lo > 0 or hi < 0) != (slo > 0 or shi < 0):
                BORDERLINE[(model, fold, effort, rung)] = ((lo, hi), (slo, shi))
        rungs[rung] = (value, lo > 0 or hi < 0)
    return cap, rungs


def has_runs(cell, rung):
    return cell is not None and rung in cell.get("rungs", {}) and cell["rungs"][rung].get("mean") is not None


def k_bar(model, fold, effort, cell):
    """Mean number of calls of majority voting over the setting's units: 5.5 when every question appears at
    both graph sizes (n = 4 and n = 7), 4 when the setting runs at n = 4 only. Checked against the cost ratio
    L1 / L0 where calls are priced, and against the unit count otherwise."""
    both = (model, effort) in {("nano", "minimal"), ("nano", "low"), ("nano", "medium"),
                               ("gpt-oss-20b", "low"), ("luna", "none"), ("luna", "low"), ("4.1-nano", "none")}
    k = 5.5 if both else 4.0
    r = cell["rungs"]
    if r["L0"].get("usd_per_question") and r["L1"].get("usd_per_question"):
        # Stored costs carry six decimals, so the ratio of two small costs is exact only to a few percent.
        ratio = r["L1"]["usd_per_question"] / r["L0"]["usd_per_question"]
        assert abs(ratio - k) < 0.15, (model, fold, effort, ratio, k)
    else:
        questions = sum(cell["sa"]["K"].values())
        assert abs(cell["n_ladder_units"] - (2 if both else 1) * questions) <= 2, (model, fold, effort)
    return k


def build():
    disagreements = []
    lines = []
    for fold, fold_name in FOLDS:
        rows = {"pi": [], "mv": [], "cap": [], "tok1": [], "tok3": []}
        rows.update({r: [] for r, _ in RUNGS})
        for model, effort in COLS:
            sc = SCREEN.get((model, fold, effort))
            cell = ladder_cell(model, fold, effort)
            if sc is None or cell is None:
                for k in rows:
                    rows[k].append(NOT_RUN)
                continue
            cap, rungs = cell_values(model, fold, effort)
            full = lambda key, stored: pooled(sc, key, stored)  # noqa: E731
            rows["pi"].append(f"{full('Pi', sc['Pi']['mean']):.3f}")
            rows["mv"].append(pts(full("L1_L0", sc["L1-L0"]["diff"])))
            rows["cap"].append(pts_plain(cap))
            for rung, _ in RUNGS:
                if rung not in rungs:
                    rows[rung].append(NOT_RUN)
                    continue
                value, bold = rungs[rung]
                txt = pts(value)
                if bold:
                    txt = f"**{txt}**"
                # A rung above the cap in point estimate is marked.
                if value > cap:
                    txt += "\u2020"
                rows[rung].append(txt)
                d = cell["diffs"][f"{rung}-L1"]["diff"]
                if pts(d) != pts(value):
                    disagreements.append((model, fold, effort, rung, d, value))
            k = k_bar(model, fold, effort, cell)
            t0 = cell["rungs"]["L0"].get("tok_per_question")
            t3 = cell["rungs"].get("L3", {}).get("tok_per_question")
            rows["tok1"].append(f"{k * t0 / 1000:.1f}" if t0 else NOT_RUN)
            rows["tok3"].append(f"{t3 / 1000:.1f}" if t3 else NOT_RUN)
        # Rows of the main-text table. Pi and L1 - L0 of every setting are in the screen table of the
        # supplement; pass --all-rows to print them here as well.
        label = [("cap", "cap: pass@n - L1")] + RUNGS
        label += [("tok1", "tokens, L1"), ("tok3", "tokens, L3")]
        if "--all-rows" in sys.argv:
            label = [("pi", "randomness \u03a0"), ("mv", "L1 - L0")] + label
        for i, (key, name) in enumerate(label):
            lead = fold_name if i == 0 else ""
            lines.append(f"| {lead} | {name} | " + " | ".join(rows[key]) + " |")
    return lines, disagreements


TITLE = """# Table 2: each rung against majority voting at equal calls

Generated by `tables/tab_ladder.py` from `results/screen.json` and the three reports. Do not edit by hand: rerun
the script.

"""

LEGEND = """
Points of accuracy; tokens in thousands per question. `cap` is pass@n minus L1, the most that selecting among n
single-agent answers can add over majority voting. **Bold**: the 95% interval excludes zero. \u2020: above the cap
in point estimate. \u2013: not run. Questions: all of them for gpt-5-nano up to medium effort, except L2 and L3' at
medium effort; the four-context subset for these and for all other columns. `results/README.md` explains the
names of the rungs.
"""


def header():
    cols = " | ".join(f"{MODEL_NAMES[m]}<br>{e}" for m, e in COLS)
    return f"| Domain | Quantity | {cols} |\n|---|---|" + "---:|" * len(COLS) + "\n"


def main():
    lines, disagreements = build()
    text = TITLE + header() + "\n".join(lines) + "\n" + LEGEND
    if "--dry-run" in sys.argv:
        same = OUT.exists() and OUT.read_text() == text
        print(f"{OUT.relative_to(ROOT)} is {'up to date' if same else 'OUT OF DATE'}")
        return 0 if same else 1
    OUT.write_text(text)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(lines)} lines)")
    for (model, fold, effort, rung), (a, b) in BORDERLINE.items():
        print(f"  borderline cell, the report decides the bold: {model} {fold} {effort} {rung}: "
              f"[{100 * a[0]:+.2f}, {100 * a[1]:+.2f}] in the report, [{100 * b[0]:+.2f}, {100 * b[1]:+.2f}] in screen.json")
    for model, fold, effort, rung, a, b in disagreements:
        print(f"  note: {model} {fold} {effort} {rung}: {100 * b:+.4f} in screen.json (printed), "
              f"{100 * a:+.2f} in the report of the model")
    return 0


if __name__ == "__main__":
    sys.exit(main())
