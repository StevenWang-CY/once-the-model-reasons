"""Question-clustered bootstrap of the ladder contrasts and of the group-level effort comparisons. Read-only, no
API calls.

Why: every (context, n) pair of groups shares its 32 questions, so a question appears twice in the ladder (n = 4
and n = 7). The ladder bootstrap of the paper (analysis/common.py: paired_units) resamples the
(context, n, question) units independently within each context. The two units of a question are correlated:
the structure runs are separate executions, but majority voting at k = 4 and k = 7 is computed from the same
eight single-agent samples of the question (ladder.py: sc_acc). Here the cluster is (context, question): a drawn
question brings both of its sizes. Strata (contexts), B and the seed are the same for both versions, so the SE
ratio isolates the clustering.

Effort comparisons: the group-level paired bootstrap of the between-graph variance test (P3: var_a^topo(minimal) -
var_a^topo(medium)) and of the sign-free role test resamples (context, n[, shape]) groups; the clustered version
resamples contexts and brings all groups of a drawn context.

Isolation: the pipeline modules (common, ladder, variance) are reused for loading the run records, but their
on-disk cache is redirected to a temporary copy, and bytecode writing is off, so nothing in the repository is
written. Run from anywhere:

    python3 experiments/checks/ladder_clustered.py [--B 4000] [--json out.json]

Python: numpy; Math-Verify from the environment or from outputs/graders/pydeps (added by common.py).
"""
import sys
sys.dont_write_bytecode = True

import argparse
import contextlib
import io
import json
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
AN = ROOT / "analysis"
for p in (str(AN), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import common as K          # noqa: E402  (CACHE already exists, so its mkdir is a no-op)

_TMP = Path(tempfile.mkdtemp(prefix="ladder_clustered_"))
shutil.copytree(AN / "cache", _TMP / "cache")
K.CACHE = _TMP / "cache"    # every cache read/write of common/ladder now goes to the copy

import ladder as L          # noqa: E402
import variance as VA       # noqa: E402
L.MV_CACHE = K.CACHE / "mv_classes.json"

DELTA = 0.03
RUNGS = ("L2", "L2-star", "L2-chain", "L3", "L3p", "L4")
MODELS = (("nano", ("minimal", "low", "medium", "high"), ("M", "C", "Q")),
          ("gpt-oss-20b", ("low", "medium", "high"), ("M", "C")),
          ("luna", ("none", "low"), ("M", "C")),
          ("4.1-nano", ("none",), ("M", "C")))


def boot(d, strata_ids, cluster_ids, B, seed):
    """Stratified bootstrap of mean(d): clusters resampled with replacement within strata (ratio estimator).
    cluster = unit index reproduces the unit bootstrap of the paper."""
    rng = np.random.default_rng(seed)
    cl = defaultdict(list)
    for i, c in enumerate(cluster_ids):
        cl[c].append(i)
    keys = list(cl)
    csum = np.array([d[cl[c]].sum() for c in keys])
    cn = np.array([len(cl[c]) for c in keys], float)
    st = defaultdict(list)
    for j, c in enumerate(keys):
        st[strata_ids[cl[c][0]]].append(j)
    st = [np.array(v) for v in st.values()]
    out = np.empty(B)
    for b in range(B):
        ix = np.concatenate([s[rng.integers(0, len(s), len(s))] for s in st])
        out[b] = csum[ix].sum() / cn[ix].sum()
    return out


def summ(bs, B):
    return dict(lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)), up95=float(np.quantile(bs, .95)),
                se=float(bs.std(ddof=1)), p_nonsup=(1 + int((bs >= DELTA).sum())) / (B + 1))


def excl0(s):
    return s["lo"] > 0 or s["hi"] < 0


def ladder_part(B):
    rows = []
    for model, efforts, folds in MODELS:
        for fold in folds:
            for eff in efforts:
                with contextlib.redirect_stdout(io.StringIO()):
                    rep = L.ladder_cell(fold, eff, model, B=10)
                Q = rep["_Q"]
                if not Q.get("L1"):
                    continue
                for r in RUNGS:
                    if not Q.get(r):
                        continue
                    us = sorted((u for u in Q[r] if u in Q["L1"] and Q[r][u] is not None and Q["L1"][u] is not None),
                                key=str)   # fixed order: the resample does not depend on PYTHONHASHSEED
                    if not us:
                        continue
                    d = np.array([Q[r][u] - Q["L1"][u] for u in us], float)
                    strata = [u[0] for u in us]
                    a = summ(boot(d, strata, list(range(len(us))), B, 2), B)
                    c = summ(boot(d, strata, [(u[0], u[2]) for u in us], B, 2), B)
                    rows.append(dict(model=model, fold=fold, effort=eff, rung=r, n_units=len(us),
                                     n_questions=len({(u[0], u[2]) for u in us}), diff=float(d.mean()),
                                     unit=a, clustered=c, se_ratio=c["se"] / a["se"],
                                     changes=excl0(a) != excl0(c)))
    return rows


def group_test(G1, G2, cluster_of, B, seed=7):
    """One-sided group-level paired bootstrap of mean(G1) - mean(G2) (H0: <= 0), groups vs clusters of groups."""
    gs = sorted(set(G1) & set(G2), key=str)
    a, b = np.array([G1[g] for g in gs]), np.array([G2[g] for g in gs])
    d = a - b
    out = {}
    for tag, cid in (("groups", list(range(len(gs)))), ("contexts", [cluster_of(g) for g in gs])):
        bs = boot(d, [0] * len(gs), cid, B, seed)
        out[tag] = dict(n=len(set(cid)), diff=float(d.mean()), lo=float(np.quantile(bs, .025)),
                        hi=float(np.quantile(bs, .975)), p=(1 + int((bs <= 0).sum())) / (B + 1))
    return out


def variance_part(B):
    res = {}
    for fold in ("M", "C"):
        tabs = {}
        for e in ("minimal", "medium"):
            rows, _ = VA.lever_rows("topology", e, fold, "nano")
            cells = VA.topology_cells(rows, fold, e)
            with contextlib.redirect_stdout(io.StringIO()):
                tabs[e] = VA.cell_table(cells, "G0")
        G = {e: VA.by_group(t, "var_a") for e, t in tabs.items()}
        res[f"P3_{fold} var_a topo minimal-medium"] = group_test(G["minimal"], G["medium"], lambda g: g[0], B)
        rt = {}
        for e in ("minimal", "medium"):
            rrows, _ = VA.lever_rows("role", e, fold, "nano")
            trows, _ = VA.lever_rows("topology", e, fold, "nano")
            cells = VA.role_cells(rrows, trows, fold, e)
            with contextlib.redirect_stdout(io.StringIO()):
                rt[e] = VA.cell_table(cells, "V")
        R = {e: VA.by_group(t, "spec_minus_homog") for e, t in rt.items()}
        gs = set(R["minimal"]) & set(R["medium"])
        # sign-free: |mean Delta|(minimal) - |mean Delta|(medium) is a ratio of means, not a mean of a per-group
        # difference, so it gets its own resampler (same scheme as role_signfree.py, groups vs contexts).
        gl = sorted(gs, key=str)
        a = np.array([R["minimal"][g] for g in gl]); b = np.array([R["medium"][g] for g in gl])
        out = {}
        for tag, cid in (("groups", list(range(len(gl)))), ("contexts", [g[0] for g in gl])):
            rng = np.random.default_rng(7)
            cl = defaultdict(list)
            for i, c in enumerate(cid):
                cl[c].append(i)
            keys = list(cl)
            bs = []
            for _ in range(B):
                ix = np.concatenate([cl[keys[j]] for j in rng.integers(0, len(keys), len(keys))])
                bs.append(abs(a[ix].mean()) - abs(b[ix].mean()))
            bs = np.array(bs)
            out[tag] = dict(n=len(keys), diff=float(abs(a.mean()) - abs(b.mean())), lo=float(np.quantile(bs, .025)),
                            hi=float(np.quantile(bs, .975)), p=(1 + int((bs <= 0).sum())) / (B + 1))
        res[f"signfree_{fold} |role contrast| minimal-medium"] = out
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=4000)
    ap.add_argument("--json", default=None, help="optional output path (outside the repository by default: none)")
    a = ap.parse_args()
    rows = ladder_part(a.B)
    print("== rung - L1 (points): unit bootstrap of the paper vs question-clustered bootstrap, B =", a.B)
    print("model        fold eff      rung      units  q |  diff | unit CI95        | clustered CI95   | SE x  "
          "| up95 unit/clus | p_ns unit/clus")
    for r in rows:
        u, c = r["unit"], r["clustered"]
        flag = "  <-- zero exclusion changes" if r["changes"] else ""
        print(f"{r['model']:12s} {r['fold']}    {r['effort']:8s} {r['rung']:8s} {r['n_units']:5d} {r['n_questions']:4d} | "
              f"{100*r['diff']:+5.1f} | [{100*u['lo']:+5.1f}, {100*u['hi']:+5.1f}] | [{100*c['lo']:+5.1f}, {100*c['hi']:+5.1f}] "
              f"| {r['se_ratio']:.2f} | {100*u['up95']:+.1f}/{100*c['up95']:+.1f} | {u['p_nonsup']:.4f}/{c['p_nonsup']:.4f}{flag}")
    rep = [r for r in rows if r["n_units"] != r["n_questions"]]
    for m in sorted({r["model"] for r in rep}):
        x = [r["se_ratio"] for r in rep if r["model"] == m]
        print(f"   {m}: contrasts with repeated questions {len(x)}, SE ratio range {min(x):.2f}-{max(x):.2f}")
    var = variance_part(a.B)
    print("\n== group-level effort tests: (context, n[, shape]) groups vs contexts as the resampling unit")
    for k, v in var.items():
        for tag, s in v.items():
            print(f"{k:45s} {tag:8s} n={s['n']:2d} diff={s['diff']:+.5f} CI95=[{s['lo']:+.5f}, {s['hi']:+.5f}] "
                  f"p_one_sided={s['p']:.4f}")
    # Holm family of the paper (m = 6) with the clustered p-values for P1 and P3; P2 (role DiD) unchanged from
    # results/report_gpt-5-nano.md (p = 0.998 on M, 0.597 on C; neither rejects in either version).
    p1 = {f: next(r["clustered"]["p_nonsup"] for r in rows
                  if r["model"] == "nano" and r["fold"] == f and r["effort"] == "medium" and r["rung"] == "L3")
          for f in ("M", "C")}
    fam = {"P1_M": p1["M"], "P1_C": p1["C"], "P2_M": 0.998, "P2_C": 0.5972,
           "P3_M": var["P3_M var_a topo minimal-medium"]["contexts"]["p"],
           "P3_C": var["P3_C var_a topo minimal-medium"]["contexts"]["p"]}
    print("\n== Holm (m = 6) with clustered P1 and P3:",
          {k: round(v, 4) for k, v in K.holm(fam).items()})
    if a.json:
        Path(a.json).write_text(json.dumps(dict(ladder=rows, effort_tests=var), indent=1, default=str))
    shutil.rmtree(_TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
