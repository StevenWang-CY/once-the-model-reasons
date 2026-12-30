"""The medium-effort ladder on the four-context subset on which high effort runs, next to the full design.

Read-only, no API calls, no cache writes. Re-implements the L1 and L3 rungs of analysis/ladder.py on the
stored run records (gpt-5-nano), so that the medium-effort contrasts can be computed on the full design and on the
high-effort subset (four contexts per domain, n = 4) side by side.

  L1  majority voting over k = n single-agent samples, averaged over all size-k subsets of the K = 8 samples
      (math: answer classes = last boxed answer, equivalence from analysis/cache/mv_classes.json, read only;
       code: classes = signatures on the public examples, analysis/cache/code_sc_signatures, read only)
  L3  default role set V, mean of the default chain (G0) and the parallel graph, repeats averaged
  G   mean over all eight graphs (default role set)
  pass@n, Pi = E_q[p(1-p)] with the unbiased correction K/(K-1)

Usage: python3 experiments/checks/subset_check.py
"""
import gzip
import json
import re
from collections import defaultdict
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "outputs/mas_runs"
CACHE = ROOT / "analysis/cache"
SUB = {"M": {"geometry|L5", "Algebra|high", "Applied Mathematics|high", "Discrete Mathematics|low"},
       "C": {"data_structures|high", "dp|high", "greedy_constructive|high", "math|low"}}
SA = {"minimal": "srcSA_nano", "low": "srcSA_nano", "medium": "srcSA_nano_med", "high": "srcSA_nano_high"}
TOPO = {("M", "minimal"): "srcT_min_M", ("C", "minimal"): "srcT_min_C",
        ("M", "low"): "srcM_pilot_v2_low", ("C", "low"): "srcC_pilot_v2_low",
        ("M", "medium"): "srcT_med_M", ("C", "medium"): "srcT_med_C",
        ("M", "high"): "srcT_high_M", ("C", "high"): "srcT_high_C"}
MV = json.load(open(CACHE / "mv_classes.json"))


def _box_spans(text):
    for m in re.finditer(r"\\(?:boxed|fbox)", text):
        i = m.end()
        if i < len(text) and text[i] == " ":
            mm = re.match(r"([^\s$]+)", text[i + 1:])
            yield (mm.group(1) if mm else None)
            continue
        j = i
        while j < len(text) and text[j] in " \t":
            j += 1
        if j >= len(text) or text[j] != "{":
            yield None
            continue
        depth, content = 0, None
        for k in range(j, len(text)):
            if text[k] == "{":
                depth += 1
            elif text[k] == "}":
                depth -= 1
                if depth == 0:
                    content = text[j + 1:k]
                    break
        yield content


def last_boxed(text):
    last = None
    for c in _box_spans(text or ""):
        if c is not None:
            last = c
    return last


def eq(a, b):
    return a == b or MV.get(json.dumps([a, b]), False) or MV.get(json.dumps([b, a]), False)


def classes(boxes):
    reps, lab = [], []
    for b in boxes:
        if not b:
            lab.append(None)
            continue
        for k, r in enumerate(reps):
            if eq(r, b):
                lab.append(k)
                break
        else:
            reps.append(b)
            lab.append(len(reps) - 1)
    return lab


def sc_acc(scores, labels, k):
    accs = []
    for sub in combinations(range(len(scores)), k):
        cand = [i for i in sub if labels[i] is not None]
        if not cand:
            accs.append(scores[sub[0]])
            continue
        cnt = defaultdict(list)
        for i in cand:
            cnt[labels[i]].append(i)
        best = sorted(cnt.values(), key=lambda v: (-len(v), v[0]))[0]
        accs.append(scores[best[0]])
    return float(np.mean(accs))


def pass_at(scores, k):
    n, c = len(scores), int(sum(s >= 1 for s in scores))
    return 1 - comb(n - c, k) / comb(n, k)


def read(js):
    with gzip.open(RUNS / js / "runs.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            if r.get("status") == "completed" and (r.get("grade") or {}).get("score") is not None:
                yield r


def sa_units(fold, effort):
    sig = {}
    if fold == "C":
        for line in open(CACHE / "code_sc_signatures" / f"{SA[effort]}.jsonl"):
            d = json.loads(line)
            sig[d["run_id"]] = d.get("signature")
    by = defaultdict(list)
    for r in read(SA[effort]):
        j = r["job"]
        if j["fold"] != fold or j["effort"] != effort:
            continue
        by[(j["t_context"], j["item_id"])].append(r)
    out = {}
    for u, rs in by.items():
        rs.sort(key=lambda r: r["job"]["repeat"])
        sc = [float(r["grade"]["score"]) for r in rs]
        if fold == "M":
            lab = classes([(last_boxed((r.get("final") or {}).get("text")) or "").strip() or None for r in rs])
        else:
            lab = [sig.get(r["run_id"]) for r in rs]
        out[u] = (sc, lab)
    return out


def topo_units(fold, effort):
    acc = defaultdict(lambda: defaultdict(list))
    for r in read(TOPO[(fold, effort)]):
        j = r["job"]
        if j.get("fold") != fold or j.get("effort") != effort or not j.get("graph"):
            continue
        fam = j["graph"]["family"]
        acc[(j["t_context"], j["n"], j["item_id"])][(fam, j["graph"]["hash"])].append(float(r["grade"]["score"]))
    return acc


def boot(diffs, ctx, B=4000, seed=0):
    rng = np.random.default_rng(seed)
    diffs, ctx = np.asarray(diffs), np.asarray(ctx)
    groups = [np.where(ctx == c)[0] for c in sorted(set(ctx))]
    est = diffs.mean()
    bs = np.empty(B)
    for b in range(B):
        idx = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        bs[b] = diffs[idx].mean()
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5), np.percentile(bs, 95)


def pi_hat(sa, keep):
    v = []
    for (ctx, q), (sc, _) in sa.items():
        if not keep(ctx):
            continue
        K = len(sc)
        p = np.mean(sc)
        v.append(p * (1 - p) * K / (K - 1))
    return float(np.mean(v)), len(v)


def main():
    res = {}
    for fold in ("M", "C"):
        for effort in ("minimal", "low", "medium", "high"):
            sa = sa_units(fold, effort)
            topo = topo_units(fold, effort)
            rows = []
            for (ctx, n, q), g in topo.items():
                if (ctx, q) not in sa:
                    continue
                sc, lab = sa[(ctx, q)]
                if lab is None or n > len(sc):
                    continue
                fam_mean = {}
                for (fam, h), v in g.items():
                    fam_mean.setdefault(fam, []).append(np.mean(v))
                if "G0" not in fam_mean or "parallel" not in fam_mean:
                    continue
                l3 = (np.mean(fam_mean["G0"]) + np.mean(fam_mean["parallel"])) / 2
                gall = np.mean([np.mean(v) for v in g.values()])
                l1 = sc_acc(sc, [x if x is not None else None for x in lab], n)
                rows.append(dict(ctx=ctx, n=n, q=q, L0=np.mean(sc), L1=l1, L3=l3, G=gall, pn=pass_at(sc, n)))
            for name, keep in (("all", lambda r: True),
                               ("subset_n4", lambda r: r["ctx"] in SUB[fold] and r["n"] == 4),
                               ("rest", lambda r: not (r["ctx"] in SUB[fold] and r["n"] == 4))):
                rr = [r for r in rows if keep(r)]
                if not rr:
                    continue
                ctxs = [f'{r["ctx"]}|{r["n"]}' for r in rr]
                out = dict(units=len(rr), L1=100 * np.mean([r["L1"] for r in rr]))
                for rung in ("L3", "G"):
                    e, lo, hi, ub = boot([100 * (r[rung] - r["L1"]) for r in rr], ctxs)
                    out[f"{rung}-L1"] = (round(e, 1), round(lo, 1), round(hi, 1), round(ub, 1))
                out["headroom pass@n-L1"] = round(100 * np.mean([r["pn"] - r["L1"] for r in rr]), 1)
                out["L1-L0"] = round(100 * np.mean([r["L1"] - r["L0"] for r in rr]), 1)
                res[(fold, effort, name)] = out
            pa = pi_hat(sa, lambda c: True)
            ps = pi_hat(sa, lambda c: c in SUB[fold])
            res[(fold, effort, "Pi")] = dict(all=(round(pa[0], 3), pa[1]), subset=(round(ps[0], 3), ps[1]))
    for k, v in res.items():
        print(k, v)


if __name__ == "__main__":
    main()
