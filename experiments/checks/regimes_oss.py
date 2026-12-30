"""Do the regimes of Section 4.2 repeat on the second reasoning model? No API calls.

Accuracy, Pi, Var_q and rho of gpt-oss-20b by task and effort level, from its registered single calls, and the split of the
change of ln Pi from low to high effort into its polarization and ceiling terms (regimes.py does the same for gpt-5-nano).
gpt-oss-20b has no minimal effort, so gpt-5-nano is printed on the same questions from low to high effort beside it.
Intervals: 2,000 bootstrap samples of questions.

    python experiments/checks/regimes_oss.py
"""
import collections
import json
import math
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
AN = HERE.parents[1] / "analysis"
sys.path.insert(0, str(AN))
import regimes as G      # noqa: E402

LEVELS, B, SEED = ("low", "medium", "high"), 2000, 20261224
REGISTRY = json.loads((AN / "jobsets.json").read_text())["entries"]
OSS = {(e["fold"], e["effort"]): e["sources"][0]["jobset"] for e in REGISTRY if e["model"] == "gpt-oss-20b" and e["lever"] == "sa"}


def answers(jobset, fold, effort):
    """question -> list of right (1.0) and wrong (0.0) single calls."""
    out = collections.defaultdict(list)
    for r in G.latest(jobset):
        j, g = r["job"], r.get("grade") or {}
        if j.get("fold") == fold and j.get("effort") == effort and r["status"] == "completed" and g.get("score") is not None:
            out[j["item_id"]].append(1.0 if float(g["score"]) >= 1 else 0.0)
    return out


def split(a, b):
    a, b = G.stats(a), G.stats(b)
    return (math.log(b["Pi"] / a["Pi"]), math.log((1 - b["rho"]) / (1 - a["rho"])),
            math.log(b["acc"] * (1 - b["acc"]) / (a["acc"] * (1 - a["acc"]))))


def report(fold):
    models = {"gpt-oss-20b": {e: answers(OSS[fold, e], fold, e) for e in LEVELS}, "gpt-5-nano": {e: answers(G.SETS[fold][e], fold, e) for e in LEVELS}}
    qs = sorted(q for q in models["gpt-oss-20b"]["low"] if all(len(c[e].get(q, ())) >= 2 for c in models.values() for e in LEVELS))
    if not qs:
        raise ValueError(f"No shared {fold} questions. Fetch records-v1 with python -m mas.fetch_records.")
    lines = []
    for name, cell in models.items():
        for e in LEVELS:
            s = G.stats([cell[e][q] for q in qs])
            lines.append(f"{fold}  {name:12s} {e:7s} {len(qs)} questions   accuracy {100 * s['acc']:.1f}   Pi {s['Pi']:.3f}   Var_q {s['Varq']:.3f}   rho {s['rho']:.2f}")
        rng, boot = random.Random(SEED), []
        while len(boot) < B:
            ix = [rng.choice(qs) for _ in qs]
            try:
                boot.append(split([cell["low"][q] for q in ix], [cell["high"][q] for q in ix]))
            except (ValueError, ZeroDivisionError):
                continue
        for k, (part, v) in enumerate(zip(("ln Pi", "polarization", "ceiling"), split([cell["low"][q] for q in qs], [cell["high"][q] for q in qs]))):
            b = sorted(x[k] for x in boot)
            lines.append(f"     low to high, {part:12s} {v:+.2f} [{b[int(.025 * B)]:+.2f}, {b[int(.975 * B) - 1]:+.2f}]")
    return lines


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        parts = list(pool.map(report, "MCQ"))
    text = "\n\n".join("\n".join(p) for p in parts) + "\n"
    print(text, end="")
