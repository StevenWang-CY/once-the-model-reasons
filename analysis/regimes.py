"""Within-question randomness by task: accuracy, Pi, Var_q and rho per domain and effort (gpt-5-nano).

Reads the single-agent resamples (SA sets of folds M, C and the format-matched QA set), and writes
results/regimes.json with, per (fold, effort): mean accuracy p, Pi = E[p_q(1-p_q)] (unbiased per
question, k/(k-1)), Var_q = p(1-p) - Pi, rho = 1 - Pi/[p(1-p)], 95% question-level bootstrap intervals, and the
log decomposition of the minimal-to-high change, ln Pi = ln(1-rho) + ln[p(1-p)]. No API calls.
"""
import collections
import gzip
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs" / "mas_runs"
OUT = ROOT / "results" / "regimes.json"
EFFORTS = ["minimal", "low", "medium", "high"]
# Registered source per (fold, effort), as in jobsets.json. srcSA_nano also holds older medium samples (16k cap,
# fallback only), so each effort reads exactly one job set.
_NANO = {"minimal": "srcSA_nano", "low": "srcSA_nano", "medium": "srcSA_nano_med", "high": "srcSA_nano_high"}
SETS = {"M": _NANO, "C": _NANO,
        "Q": {"minimal": "srcSA_Qn_min", "low": "srcSA_Qn_low", "medium": "srcSA_Qn_med", "high": "srcSA_Qn_high"}}
B, SEED = 2000, 20261007


def latest(jobset):
    """Last record per run_id (records split on newlines only; model text may hold U+2028)."""
    last = {}
    with gzip.open(RUNS / jobset / "runs.jsonl.gz", "rt") as f:
        for line in f.read().split("\n"):
            if line.strip():
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                last[r["run_id"]] = r
    return last.values()


def stats(qs):
    ps = [sum(v) / len(v) for v in qs]
    pi = sum(p * (1 - p) * len(v) / (len(v) - 1) for p, v in zip(ps, qs)) / len(qs)
    pbar = sum(ps) / len(ps)
    tot = pbar * (1 - pbar)
    return {"acc": pbar, "Pi": pi, "Varq": tot - pi, "rho": 1 - pi / tot}


def main():
    cache, out = {}, {}
    for fold, sets in SETS.items():
        cells = collections.defaultdict(lambda: collections.defaultdict(list))
        for s in sorted(set(sets.values())):
            if s not in cache:
                cache[s] = list(latest(s))
            for r in cache[s]:
                j, g = r["job"], r.get("grade") or {}
                if j.get("fold") != fold or r.get("status") != "completed" or g.get("score") is None:
                    continue
                if sets.get(j.get("effort")) != s:
                    continue
                cells[j["effort"]][j["item_id"]].append(1.0 if float(g["score"]) >= 1 else 0.0)
        out[fold] = {}
        rng = random.Random(SEED)
        for e in EFFORTS:
            qs = [v for v in cells[e].values() if len(v) >= 2]
            if not qs:
                continue
            est = stats(qs)
            boot = [stats([qs[rng.randrange(len(qs))] for _ in qs]) for _ in range(B)]
            ci = {k: [sorted(b[k] for b in boot)[int(0.025 * B)], sorted(b[k] for b in boot)[int(0.975 * B) - 1]]
                  for k in est}
            k_mode = collections.Counter(len(v) for v in qs).most_common(1)[0][0]
            out[fold][e] = {**est, "ci": ci, "n_q": len(qs), "k": k_mode}
        lo, hi = out[fold]["minimal"], out[fold]["high"]
        d_pi = math.log(hi["Pi"] / lo["Pi"])
        d_pol = math.log((1 - hi["rho"]) / (1 - lo["rho"]))
        d_ceil = math.log(hi["acc"] * (1 - hi["acc"]) / (lo["acc"] * (1 - lo["acc"])))
        out[fold]["decomposition_min_to_high"] = {"dlnPi": d_pi, "polarisation": d_pol, "ceiling": d_ceil}
    OUT.write_text(json.dumps(out, indent=1))
    for fold in out:
        for e in EFFORTS:
            c = out[fold].get(e)
            if c:
                print(f"{fold} {e:7s} acc {c['acc']:.3f} Pi {c['Pi']:.3f} Varq {c['Varq']:.3f} rho {c['rho']:.2f}")
        print(fold, {k: round(v, 3) for k, v in out[fold]["decomposition_min_to_high"].items()})
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
