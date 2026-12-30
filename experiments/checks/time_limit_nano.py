"""Estimate the effect of the 900-second limit on gpt-5-nano in Appendix C.

    PYTHONHASHSEED=0 python experiments/checks/time_limit_nano.py

Use the high-effort mathematics and code questions in Table 2. Timed-out
answers were never returned. The sensitivity calculation substitutes the
accuracy of long answers and at least 68k output tokens for each replacement.
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analysis"))
import common as K
import ladder as L
from regimes import latest

LONG = 45_000


def timed_out(call):
    return any(e.get("kind") == "APITimeoutError" for e in call.get("errors") or [] if isinstance(e, dict))


def interval(deltas):
    rng = np.random.default_rng(0)
    means = rng.choice(deltas, (4000, len(deltas))).mean(axis=1)
    return 100 * np.quantile(means, [0.025, 0.975])


def sensitivity(rows):
    """One row per question, with scores, timeout flags and output lengths."""
    # Estimate the long-minus-short gap within questions that have both.
    gaps, weights = [], []
    for scores, _, tokens in rows:
        long = tokens >= LONG
        if long.any() and not long.all():
            gaps.append(scores[long].mean() - scores[~long].mean())
            weights.append(long.sum() * (~long).sum() / len(scores))
    gap = np.average(gaps, weights=weights)
    deltas, before, after = [], [], []
    for scores, retry, tokens in rows:
        long = tokens >= LONG
        if long.any():
            rate = scores[long].mean()
        else:
            base = scores[~retry].mean() if not retry.all() else scores.mean()
            rate = np.clip(base + gap, 0, 1)
        deltas.append(np.where(retry, rate, scores).mean() - scores.mean())
        before.append(tokens.mean())
        after.append(np.where(retry, np.maximum(tokens, 68_000), tokens).mean())
    lo, hi = interval(deltas)
    print(f"  Estimated change in accuracy (points): {100*np.mean(deltas):+.1f} [{lo:+.1f}, {hi:+.1f}]")
    print(f"  Output tokens per call: {np.mean(before):,.0f} to {np.mean(after):,.0f} "
          f"({100*(np.mean(after)/np.mean(before)-1):+.0f}%)")


def report(fold, calls):
    entry = next(e for e in K.entries("sa", "high", "nano", fold) if not e.get("appendix"))
    by_question = defaultdict(list)
    for row in K.entry_rows(entry)[0]:
        if row["single"] and row["score"] is not None:
            by_question[row["ctx"], row["q"]].append(row)
    questions = {(c, q) for c, _, q in L.mas_rungs(fold, "high")[0]["L3"]}
    units = L.sa_units(fold, "high")[0]
    rows = []
    for q in sorted(questions):
        records = sorted(by_question[q], key=lambda r: r["rep"])
        samples = [calls[r["run_id"]] for r in records]
        scores = units[q]["scores"]
        np.testing.assert_array_equal(scores, [float(r["score"]) for r in records])
        rows.append((scores, np.array([timed_out(c) for c in samples]),
                     np.array([c["usage"]["output_tokens"] for c in samples])))
    hits, total = sum(r.sum() for _, r, _ in rows), sum(len(r) for _, r, _ in rows)
    print(f"{fold}, {len(rows)} questions, single calls: {hits}/{total} ({100*hits/total:.1f}%)")
    sensitivity(rows)
    for lever in ("topology", "role"):
        jobset = K.entries(lever, "high", "nano", fold)[0]["sources"][0]["jobset"]
        flags = [timed_out(c) for r in latest(jobset) if r["status"] == "completed" for c in r["calls"]]
        print(f"  {lever}: {sum(flags)}/{len(flags)} ({100*np.mean(flags):.1f}%)")


if __name__ == "__main__":
    calls = {r["run_id"]: r["calls"][0] for r in latest("srcSA_nano_high") if r["status"] == "completed"}
    for fold in "MC":
        report(fold, calls)
