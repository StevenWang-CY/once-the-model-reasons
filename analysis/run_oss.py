"""Second reasoning model: the same pipeline for gpt-oss-20b, kept apart from the gpt-5-nano report. No API calls.

    python analysis/run_oss.py [--B 2000]
      -> results/report_gpt-oss-20b.json + report_gpt-oss-20b.md

gpt-oss-20b has efforts low / medium / high only (no minimal), so the tests that need minimal effort (P2, P3)
stay "pending" by construction. Medium and high use the reduced design (n = 4; topology G0 / chain / parallel /
dense; the six role sets); the low batch is the four-context design at both sizes.
"""
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _gpu(rec):
    """The GPU type of a record. The name of a cluster in parentheses after it is left out."""
    return re.sub(r" \((?!Modal\))[^()]*\)$", "", rec.get("hardware") or "") or "A100-80G (unstamped)"


def _trunc_stats(recs):
    """Truncation summary of the latest records of one registry entry."""
    from collections import Counter
    calls, tcalls = Counter(), Counter()
    for r in recs:
        for c in r.get("calls") or []:
            g = "PAF" if c["type"] in ("P", "A", "F") else c["type"]
            calls[g] += 1
            tcalls[g] += bool(c.get("truncated"))
    return dict(runs=len(recs), runs_with_trunc=sum(1 for r in recs if r.get("n_truncated")),
                final_trunc=sum(1 for r in recs if (r.get("final") or {}).get("truncated") in (True, "True", "true", 1)),
                call_trunc={g: f"{tcalls[g]}/{calls[g]}" for g in sorted(calls)},
                call_trunc_rate=round(sum(tcalls.values()) / max(1, sum(calls.values())), 4),
                rerun=sum(1 for r in recs if r.get("rerun")),
                rerun_still_trunc=sum(1 for r in recs if r.get("rerun") and r.get("n_truncated")),
                hardware=dict(Counter(_gpu(r) for r in recs)))


def truncation_report(effort="high"):
    """One effort level, {lever: {fold: summary}}: the job sets that the registry names, latest record per run_id."""
    sys.path.insert(0, str(HERE))
    import common as K
    bench = dict(M=K.MATH_BENCH, C=K.CODE_BENCH, Q=K.QA_BENCH)
    rep = {}
    for lever in ("topology", "role", "sa"):
        for fold in K.ALL_FOLDS:
            for e in K.entries(lever, effort, "gpt-oss-20b", fold):
                recs = [r for s in e["sources"] if K.jobset_exists(s["jobset"])
                        for r in K.latest_runs(K.OUT / s["jobset"] / "runs.jsonl.gz").values()
                        if r["status"] == "completed" and r["job"]["benchmark"] in bench[fold]]
                if recs:
                    rep.setdefault(lever, {})[fold] = _trunc_stats(recs)
    return rep


RUNGS = ("L0", "L1", "L2", "L3", "L3p", "L4")
CONTRASTS = ("L1-L0", "L2-L1", "L3-L1", "L3p-L1", "L4-L1")


def _empty_rates(effort):
    """Empty-final rate (completed, empty final text, not truncated) of the runs behind each code-fold rung."""
    import common as K
    import variance as VA
    model, out = "gpt-oss-20b", {}

    def rate(rows):
        return dict(empty=sum(1 for r in rows if r.get("empty_final")), n=len(rows),
                    rate=round(sum(1 for r in rows if r.get("empty_final")) / max(1, len(rows)), 4)) if rows else None
    es = K.entries("sa", effort, model, "C")
    sa = [r for r in (K.entry_rows(es[0])[0] if es else []) if r["single"]]
    out["L0/L1 (SA samples)"] = rate(sa)
    es = K.entries("topology", effort, model, "C")
    tr = [r for r in (K.entry_rows(es[0])[0] if es else []) if not r["single"]]
    out["L3 (topology G0 + parallel)"] = rate([r for r in tr if r["family"] in ("G0", "parallel")])
    out["L4 (topology, all graphs)"] = rate(tr)
    es = K.entries("role", effort, model, "C")
    rr = [r for r in (K.entry_rows(es[0])[0] if es else []) if not r["single"]]
    out["L2 (role H runs)"] = rate([r for r in rr if VA.role_kind(VA.role_set_of(r), (r["graph"] or {}).get("nodes")) == "H"])
    return out


def empty_final_sensitivity(B=2000, efforts=("low", "medium", "high")):
    """code-fold ladder with empty-final answers counted as failures (primary) vs treated as missing."""
    import common as K
    import ladder as LD
    res = {}
    for e in efforts:
        row = dict(empty_final_rate=_empty_rates(e))
        for tag, drop in (("primary", False), ("empty_as_missing", True)):
            K.DROP_EMPTY_FINAL_CODE = drop
            try:
                R = LD.ladder_cell("C", e, "gpt-oss-20b", B)
            finally:
                K.DROP_EMPTY_FINAL_CODE = False
            rg = R.get("rungs") or {}
            row[tag] = dict(
                rungs={r: dict(mean=(rg.get(r) or {}).get("mean"), ci=(rg.get(r) or {}).get("ci"),
                               n_units=(rg.get(r) or {}).get("n_units")) for r in RUNGS},
                diffs={d: {k: (R.get("diffs") or {}).get(d, {}).get(k) for k in ("diff", "ci", "p_nonsuperiority", "n_units")}
                       if (R.get("diffs") or {}).get(d) else None for d in CONTRASTS})
        res[e] = row
    return res


def _fmt(m):
    return "-" if not m or m.get("mean") is None else f"{m['mean']:.3f}"


def _fmtd(d):
    return "-" if not d or d.get("diff") is None else f"{d['diff']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]"


def main():
    rest = sys.argv[1:]
    out, md = ROOT / "results" / "report_gpt-oss-20b.json", ROOT / "results" / "report_gpt-oss-20b.md"
    subprocess.run([sys.executable, str(HERE / "run_all.py"), "--model", "gpt-oss-20b", "--out", str(out),
                    "--md", str(md)] + rest, check=True)
    import json
    rep = json.loads(out.read_text())
    lines = []
    for effort in ("medium", "high"):
        tr = rep[f"truncation_{effort}"] = truncation_report(effort)
        lines += ["", f"## Truncation, gpt-oss-20b at {effort} effort", "",
                  "| lever | fold | runs | runs w/ trunc call | trunc finals | call trunc (by node type) | re-run | re-run still trunc | hardware |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for lever, folds in tr.items():
            for fold, st in folds.items():
                lines.append(f"| {lever} | {fold} | {st['runs']} | {st['runs_with_trunc']} | {st['final_trunc']} | "
                             f"{', '.join(f'{k} {v}' for k, v in st['call_trunc'].items())} ({st['call_trunc_rate']:.1%}) | "
                             f"{st['rerun']} | {st['rerun_still_trunc']} | "
                             f"{'; '.join(f'{k}: {v}' for k, v in st['hardware'].items())} |")
    out.write_text(json.dumps(rep, indent=1))
    B = int(rest[rest.index("--B") + 1]) if "--B" in rest else 2000
    sens = empty_final_sensitivity(B=B)
    rep["empty_final_sensitivity_C"] = sens
    out.write_text(json.dumps(rep, indent=1, default=str))
    lines += ["", "## Code fold: empty final answers, primary vs treated as missing", "",
              "Primary: an empty, non-truncated final answer (the model ended on a python tool call) is a model "
              "failure. Sensitivity: such SA samples are dropped before SC voting and L0; MAS runs whose Finalizer "
              "output is empty are dropped (their question then leaves the paired cell).", "",
              "| effort | analysis | " + " | ".join(RUNGS) + " | " + " | ".join(f"{d} [95% CI]" for d in CONTRASTS) + " |",
              "|---|---|" + "---|" * (len(RUNGS) + len(CONTRASTS))]
    for e, row in sens.items():
        for tag in ("primary", "empty_as_missing"):
            x = row[tag]
            lines.append(f"| {e} | {tag} | " + " | ".join(_fmt(x["rungs"][r]) for r in RUNGS) +
                         " | " + " | ".join(_fmtd(x["diffs"][d]) for d in CONTRASTS) + " |")
    lines += ["", "| effort | " + " | ".join(next(iter(sens.values()))["empty_final_rate"]) + " |",
              "|---|" + "---|" * len(next(iter(sens.values()))["empty_final_rate"])]
    for e, row in sens.items():
        lines.append(f"| {e} | " + " | ".join("-" if v is None else f"{v['empty']}/{v['n']} ({v['rate']:.1%})"
                                             for v in row["empty_final_rate"].values()) + " |")
    with open(md, "a") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
