"""Ladder contrasts by stratum: contest date (code) and difficulty band (mathematics, code). No API calls.

For every registered (model, fold, effort) with a ladder, each rung's paired contrast to majority voting (rung - L1, as
in ladder.py) is computed separately on two strata of questions, together with the difference between the strata:
  date  (fold C)    Codeforces problems from contests that started on or after CUTOFF (the training cutoff of
                    gpt-5-nano is 2024-05-30) against earlier ones; contest start dates from cf_contest_dates.json
                    (Codeforces API contest.list).
  band  (folds M, C) the high against the low difficulty band of the context (Omni-MATH difficulty band, Codeforces
                    rating band); the MATH level-5 contexts carry no band and are left out of this split.
Intervals: question-level bootstrap. The band split is stratified by context, as for the ladder; the date split cuts
across contexts and leaves one or two recent problems per context, so it resamples the questions of each stratum
(both units n = 4 and n = 7 of a question together).

Usage: python analysis/strata.py [--B 2000]  -> results/strata.json + strata.md
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as K      # noqa: E402
import ladder as LD     # noqa: E402

CUTOFF = "2024-06-01"
MODELS = ("nano", "gpt-oss-20b", "luna", "4.1-nano")
RUNGS = ("L2", "L3", "L3p", "L4")
DATES = {k: v["start"] for k, v in json.loads((K.HERE / "cf_contest_dates.json").read_text())["contests"].items()}


def date_stratum(u):
    ctx, _, q = u
    if not ctx.startswith("codeforces:"):
        return None
    start = DATES.get(q.split("/")[1])
    return None if start is None else ("after" if start >= CUTOFF else "before")


def band_stratum(u):
    band = u[0].rsplit("|", 1)[-1]
    return band if band in ("high", "low") else None


SPLITS = dict(date=(date_stratum, ("before", "after"), ("C",), False),
              band=(band_stratum, ("low", "high"), ("M", "C"), True))


def contrast(Q, rung, us, labels, B, seed, by_context):
    """rung - L1 on each stratum and (second - first). by_context: bootstrap units stratified by (context, stratum);
    otherwise resample questions (clusters of units) within each stratum."""
    us = [u for u in us if u in Q[rung] and u in Q["L1"]]
    d = np.array([Q[rung][u] - Q["L1"][u] for u in us], dtype=float)
    lab = np.array([labels[u] for u in us])
    a, b = sorted(set(lab), key=lambda s: SPLIT_ORDER[s])
    if by_context:
        cells = defaultdict(list)
        for i, u in enumerate(us):
            cells[(u[0], labels[u])].append(i)
        draws = K.strat_boot_index([np.array(v) for v in cells.values()], B, seed)
    else:
        clus = defaultdict(list)
        for i, u in enumerate(us):
            clus[(labels[u], u[0], u[2])].append(i)
        groups = {s: [np.array(v) for k, v in clus.items() if k[0] == s] for s in (a, b)}
        rng = np.random.default_rng(seed)
        draws = (np.concatenate([g[j] for s in (a, b) for g in [groups[s]]
                                 for j in rng.integers(0, len(g), len(g))]) for _ in range(B))
    bs = defaultdict(list)
    for ix in draws:
        ma, mb = d[ix][lab[ix] == a].mean(), d[ix][lab[ix] == b].mean()
        bs[a].append(ma)
        bs[b].append(mb)
        bs["diff"].append(mb - ma)
    out = {}
    for s in (a, b):
        m = lab == s
        out[s] = dict(diff=K.rnd(d[m].mean()), ci=K.rnd(K.pct_ci(np.array(bs[s]))), n_units=int(m.sum()),
                      n_questions=len({(u[0], u[2]) for u, x in zip(us, m) if x}))
    out["difference"] = dict(diff=K.rnd(d[lab == b].mean() - d[lab == a].mean()),
                             ci=K.rnd(K.pct_ci(np.array(bs["diff"]))), of=f"{b} - {a}")
    return out


SPLIT_ORDER = {"before": 0, "after": 1, "low": 0, "high": 1}


def main(B):
    out = dict(cutoff=CUTOFF, cells=[])
    for model in MODELS:
        for fold in K.ALL_FOLDS:
            for e in K.EFFORT_ORDER:
                if not K.entries("sa", e, model, fold) or not K.entries("topology", e, model, fold):
                    continue
                splits = [s for s, (_, _, folds, _) in SPLITS.items() if fold in folds]
                if not splits:
                    continue
                Q = LD.ladder_cell(fold, e, model, B=200)["_Q"]
                if not Q.get("L1"):
                    continue
                lu = set(Q["L1"])
                for split in splits:
                    fn, names, _, by_ctx = SPLITS[split]
                    labels = {u: fn(u) for u in lu}
                    us = [u for u in lu if labels[u] in names]
                    if len({labels[u] for u in us}) < 2:
                        continue
                    for r in RUNGS:
                        if not Q.get(r):
                            continue
                        c = contrast(Q, r, us, labels, B, seed=21, by_context=by_ctx)
                        out["cells"].append(dict(model=model, fold=fold, effort=e, split=split, rung=r, **c))
                        dd = c["difference"]
                        print(f"{model:11s} {fold} {e:7s} {split:4s} {r:3s} "
                              + " ".join(f"{s} {c[s]['diff']*100:+5.1f} (n={c[s]['n_units']})" for s in names)
                              + f"  diff {dd['diff']*100:+5.1f} [{dd['ci'][0]*100:+.1f}, {dd['ci'][1]*100:+.1f}]",
                              flush=True)
    LD.save_mv_cache()
    summ = {}
    for split in SPLITS:
        cs = [c for c in out["cells"] if c["split"] == split]
        if not cs:
            continue
        big = max(cs, key=lambda c: abs(c["difference"]["diff"]))
        excl = [c for c in cs if c["difference"]["ci"][0] > 0 or c["difference"]["ci"][1] < 0]
        nano = [c for c in cs if c["model"] == "nano"]
        bign = max(nano, key=lambda c: abs(c["difference"]["diff"])) if nano else None
        summ[split] = dict(n_contrasts=len(cs), max_abs_difference=K.rnd(abs(big["difference"]["diff"])),
                           max_at=f"{big['model']}|{big['fold']}|{big['effort']}|{big['rung']}",
                           max_abs_difference_nano=K.rnd(abs(bign["difference"]["diff"])) if bign else None,
                           max_at_nano=f"{bign['fold']}|{bign['effort']}|{bign['rung']}" if bign else None,
                           ci_excludes_zero=[f"{c['model']}|{c['fold']}|{c['effort']}|{c['rung']}: "
                                             f"{c['difference']['diff']:+.3f} {c['difference']['ci']}" for c in excl])
    out["summary"] = summ
    K.dump(out, K.RESULTS / "strata.json")
    md = ["# Ladder contrasts by stratum (strata.py)", "",
          f"Contest-date split at {CUTOFF} (code); difficulty-band split (Omni-MATH and Codeforces bands). "
          "Contrast = rung - L1 in points; difference = second stratum - first, 95% bootstrap interval.", ""]
    for split, s in summ.items():
        md.append(f"* **{split}**: {s['n_contrasts']} contrasts; largest |difference| "
                  f"{s['max_abs_difference']*100:.1f} pts at {s['max_at']} (gpt-5-nano: "
                  f"{(s['max_abs_difference_nano'] or 0)*100:.1f} at {s['max_at_nano']}); interval excludes zero in "
                  f"{len(s['ci_excludes_zero'])}: {'; '.join(s['ci_excludes_zero']) or 'none'}")
    md += ["", "| model | fold | effort | split | rung | stratum 1 | stratum 2 | difference [95%] |",
           "|---|---|---|---|---|---|---|---|"]
    for c in out["cells"]:
        a, b = c["difference"]["of"].split(" - ")[::-1]
        d = c["difference"]
        md.append(f"| {c['model']} | {c['fold']} | {c['effort']} | {c['split']} | {c['rung']} | "
                  f"{a} {c[a]['diff']*100:+.1f} ({c[a]['n_questions']} q) | {b} {c[b]['diff']*100:+.1f} "
                  f"({c[b]['n_questions']} q) | {d['diff']*100:+.1f} [{d['ci'][0]*100:+.1f}, {d['ci'][1]*100:+.1f}] |")
    (K.RESULTS / "strata.md").write_text("\n".join(md) + "\n")
    print("wrote strata.json, strata.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=K.B_DEFAULT)
    main(ap.parse_args().B)
