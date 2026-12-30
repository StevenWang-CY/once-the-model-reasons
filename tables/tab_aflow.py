"""Render Table S9 from the two AFlow reports in their prespecified order."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARMS = (("SA", "Single-agent prompt"), ("AF", "Workflow answering prompts"), ("last", "Final prompt"))


def points(value):
    return f"{value:+.1f}" if abs(value) >= 0.05 else "0.0"


def cells(calls, accuracy, difference=None):
    gap = "—"
    if difference is not None:
        est, lo, hi = (points(difference[key]) for key in ("est", "lo", "hi"))
        gap = f"{est} [{lo}, {hi}]"
    return f"{calls} | {accuracy:.1f} | {gap}"


def table(reports):
    first, second = reports
    rows = [
        "# Table S9. AFlow and majority voting on multi-hop QA",
        "",
        "Each search selected a workflow on 200 validation questions. Both workflows ran on the same "
        "256 held-out questions with gpt-5-nano at medium effort. After filtering, the primary search "
        f"retained {first['questions']} questions and the independent repeat retained {second['questions']}.",
        "",
        "Calls are averages per question. Each difference is the selected workflow's accuracy minus "
        "the row's accuracy in percentage points, with a paired 95% interval.",
        "",
        "| Method | Calls | First (%) | Difference [95% CI] | Calls | Second (%) | Difference [95% CI] |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    def row(label, values):
        rows.append(f"| {label} | " + " | ".join(values) + " |")

    row("Selected workflow", [cells(f"{r['calls_per_question']:.2f}", r["accuracy"]["workflow"]) for r in reports])
    row("One-call start", [cells(1, r["accuracy"]["seed"], r["D_seed"]) for r in reports])
    for key, label in (("by_calls", "Votes at matched calls"), ("by_dollars", "Votes at matched cost")):
        rows.append(f"| **{label}** | | | | | | |")
        for arm, prompt in ARMS:
            row(prompt, [cells(m["k"][arm], m["accuracy"][arm], m["all"]["D_" + arm])
                         for m in (first[key], second[key])])
    rows.extend([
        "",
        "The matched-call votes round the workflow's mean call count down. The first two votes are the "
        "prespecified comparisons. The final-prompt vote is a diagnostic.",
        "",
        "[First search](../results/aflow_Q_medium.json) · [Second search](../results/aflow_Q_medium_seed2.json)"
        " · [Question IDs](../pools/aflow_questions.json)",
    ])
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    reports = [json.loads((ROOT / "results" / f"aflow_Q_medium{tag}.json").read_text()) for tag in ("", "_seed2")]
    Path(__file__).with_suffix(".md").write_text(table(reports))
