"""One command for the analysis. No API calls.

    python analysis/run_all.py                 # -> results/report_gpt-5-nano.json + report_gpt-5-nano.md
    python analysis/run_all.py --B 500         # faster bootstrap (default 2000 for primary tests)

Reads the job-set registry (analysis/jobsets.json); every missing cell is reported as "pending".
Contents: registry status; variance decomposition (variance.py); ladder (ladder.py); node-level mechanism
(node_level.py); role diversity (role_diversity.py); theory quantities (theory.py); the Holm family of six tests
{P1, P2, P3} x {M, C}; the mechanism metrics (H3); and the gain of majority voting (H4).
results/README.md names each block.
"""
import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as K           # noqa: E402
import ladder as LD          # noqa: E402
import node_level as NL      # noqa: E402
import role_diversity as RD  # noqa: E402
import theory as TH          # noqa: E402
import variance as VA        # noqa: E402

FOLDS = ("M", "C")
EFFORTS = ("minimal", "low", "medium", "high")


# ---------------------------------------------------------------------- registry status
def registry_status(model="nano"):
    out = []
    for e in K.registry()["entries"]:
        st = K.entry_status(e)
        out.append(dict(lever=e["lever"], effort=e["effort"], model=e.get("model", "nano"), fold=e["fold"],
                        label=e.get("label"), appendix=bool(e.get("appendix")), **st))
    return out


# ---------------------------------------------------------------------- mechanism (node level + role diversity)
def role_arm(r):
    rs = VA.role_set_of(r)
    if rs is None:
        return None
    sh = VA.shape_of(r)
    return f"{VA.role_kind(rs, r['graph']['nodes'] if r['graph'] else None)}/{sh}"


def mechanism_sources(fold, model="nano"):
    """[(tag, effort, proxy, lever, rows, arm_fn)] for every available MAS entry of the fold."""
    out = []
    for e in EFFORTS:
        for ent in K.entries("effort_pilot", e, model, fold):
            rows, used = K.entry_rows(ent)
            if rows:
                out.append((ent["label"].split()[0], e, ent.get("proxy"), "effort_pilot", rows,
                            lambda r: r["structure"], used))
        for lever, fn in (("topology", lambda r: r["family"] if not VA.role_set_of(r) else None), ("role", role_arm)):
            for ent in K.entries(lever, e, model, fold):
                info = {}
                rows, used = K.entry_rows(ent, info=info)
                if rows:
                    out.append((("T" if lever == "topology" else "R") + f"-{e}", e,
                                "partial" if info.get("partial") else None, lever, rows, fn, used))
    return out


def mechanism(fold, model="nano", B=500):
    res = {}
    for tag, e, proxy, lever, rows, fn, used in mechanism_sources(fold, model):
        nodes = NL.nodes_from_rows(rows, fn)
        partial = proxy == "partial"
        d = dict(effort=e, proxy=None if partial else proxy, partial=partial, lever=lever, sources=used)
        d["node_level"] = NL.mechanism(nodes, B=B)
        d["source_Pi"] = TH.source_pi(nodes)
        src = RD.source_answers_from_nodes(nodes)
        if lever == "effort_pilot":
            d["role_diversity"] = {"parallel": RD.diversity([x for x in src if x["arm"] == "parallel"], B)}
        elif lever == "topology":
            d["role_diversity"] = {"parallel": RD.diversity([x for x in src if x["arm"] == "parallel"], B),
                                   "all_graphs": RD.diversity([dict(x, arm="all") for x in src], B)}
        else:
            rdv = {}
            for shape in ("chain", "star"):
                spec = [x for x in src if x["arm"] in (f"spec/{shape}", f"V/{shape}")]
                hom = [x for x in src if x["arm"] == f"H/{shape}"]
                if spec:
                    rdv[f"specialised/{shape}"] = RD.diversity(spec, B, homog_xs=hom)
                if hom:
                    rdv[f"homogeneous/{shape}"] = RD.diversity(hom, B)
            d["role_diversity"] = rdv
        res[tag] = d
    return res


# ---------------------------------------------------------------------- primary family, H3
def primary_family(lad, var):
    tests, detail = {}, {}
    for f in FOLDS:
        P1 = lad["folds"][f]["by_effort"]["medium"]["P1"]
        tests[f"P1_{f}"] = P1.get("p") if P1.get("status") == "available" else None
        detail[f"P1_{f}"] = dict(P1, statistic="L3 - L1 at medium, one-sided non-superiority, H0: >= +3 pts")
        if f == "C" and P1.get("p") is not None and not lad["folds"]["C"]["by_effort"]["medium"]["rungs"]["L1"].get("mean"):
            tests[f"P1_{f}"] = None
        c2 = var["comparisons"]["role"][f]["spec_minus_homog"].get("minimal-medium", {})
        tests[f"P2_{f}"] = c2.get("p_one_sided_gt0")
        detail[f"P2_{f}"] = dict(c2, statistic="DiD of (specialised V - homogeneous H-A05), minimal - medium, H0: <= 0; "
                                               "group-level paired bootstrap")
        c3 = var["comparisons"]["topology"][f]["var_a"].get("minimal-medium", {})
        tests[f"P3_{f}"] = c3.get("p_one_sided_gt0")
        detail[f"P3_{f}"] = dict(c3, statistic="var_a^topo(minimal) - var_a^topo(medium), H0: <= 0; group-level paired "
                                               "bootstrap")
    inc = var.get("comparisons_incl_partial", {})
    for f in FOLDS:
        for k, lever, fld in (("P2", "role", "spec_minus_homog"), ("P3", "topology", "var_a")):
            pv = ((inc.get(lever) or {}).get(f) or {}).get(fld, {}).get("minimal-medium")
            if pv and pv.get("diff") is not None:
                detail[f"{k}_{f}"]["preview_incl_partial"] = pv
    adj = K.holm(tests)
    for k in tests:
        detail[k]["p"] = tests[k]
        detail[k]["p_holm"] = adj[k]
        detail[k]["status"] = ("available" if tests[k] is not None else
                               "partial" if (detail[k].get("status") == "partial" or detail[k].get("preview_incl_partial"))
                               else "pending")
        detail[k]["reject_at_0.05"] = (adj[k] < 0.05) if adj[k] is not None else None
    # previews from existing data (not part of the family)
    preview = {}
    for f in FOLDS:
        for e in ("low",):
            P = lad["folds"][f]["by_effort"][e]["P1"]
            preview[f"P1-analogue_{f}@{e}"] = P.get("value") or P.get("provisional_with_L1=L0")
        for e in ("low",):
            s = (var["levers"]["topology"][f].get(e) or {}).get("pooled")
            if s:
                preview[f"var_a_topo_{f}@{e}"] = dict(var_a=s["var_a"], ci=s["var_a_ci"], sd_pts=s.get("var_a_sd_pts"),
                                                     sd_upper_pts=s.get("var_a_sd_pts_upper"))
    return dict(family="{P1, P2, P3} x {M, C}; Holm over m = 6 slots (pending slots keep their place)",
                tests=detail, preview_not_in_family=preview)


def h3_summary(mech, sa_th, var):
    """Every H3 metric by fold x effort (with the source of each estimate)."""
    out = {}
    for f in FOLDS:
        rows = []
        for tag, d in mech[f].items():
            nl = d["node_level"]
            for a, m in nl.items():
                if m.get("status"):
                    continue
                if d["lever"] != "role" and a not in ("parallel", "G0"):
                    continue
                rd = (d.get("role_diversity") or {}).get("parallel") or {}
                rows.append(dict(source=tag + (" [partial]" if d.get("partial") else ""), effort=d["effort"],
                                 proxy=d["proxy"], arm=a,
                                 rho=m.get("rho"), rho_ci=(m.get("ci") or {}).get("rho"),
                                 k_eff=m.get("k_eff"), k_eff_ci=(m.get("ci") or {}).get("k_eff"), k=m.get("k_sources"),
                                 copy_rate=m.get("copy_rate"), copy_ci=(m.get("ci") or {}).get("copy_rate"),
                                 w_self=m.get("w_self"), rescue_rate=m.get("rescue_rate"),
                                 rescue_ci=(m.get("ci") or {}).get("rescue_rate"),
                                 headroom=m.get("headroom"), realised_gain=m.get("realised_gain"),
                                 Pi_source=d["source_Pi"].get("Pi"), Pi_source_ci=(d["source_Pi"].get("ci") or {}).get("Pi"),
                                 diff_roles_differ=((rd.get("different_roles_same_run") or {}).get("p_differ")
                                                    if a == "parallel" else None),
                                 same_role_differ=((rd.get("same_role_other_runs") or {}).get("p_differ")
                                                   if a == "parallel" else None),
                                 surplus=rd.get("surplus") if a == "parallel" else None,
                                 surplus_ci=(rd.get("ci") or {}).get("surplus") if a == "parallel" else None,
                                 complementarity=((rd.get("different_roles_same_run") or {}).get("p_exactly_one_correct")
                                                  if a == "parallel" else None),
                                 node_grades=("pending (code nodes need cluster grading)" if m.get("runs_pending_node_grades")
                                              else "ok")))
            if not any(r["source"].split(" ")[0] == tag for r in rows):
                pend = sum((m.get("runs_pending_node_grades") or 0) for m in nl.values())
                rows.append(dict(source=tag, effort=d["effort"], proxy=d["proxy"],
                                 status=f"pending node grades ({pend} runs)" if pend else "no source pairs"))
        sa = {e: dict(Pi=s.get("Pi"), Pi_ci=(s.get("ci") or {}).get("Pi"), unpolarised_share=s.get("unpolarised_share"),
                      rho_identity=s.get("rho_identity"), rho_phi_samples=s.get("rho_phi_samples"),
                      k_eff_4=s.get("k_eff_4"), status=s.get("status"))
              for (ff, e), s in sa_th.items() if ff == f}
        role_var = {e: ((var["levers"]["role"][f].get(e) or {}).get("pooled") or {}).get("var_ab")
                    for e in EFFORTS}
        out[f] = dict(a_polarisation_SA=sa, bcd_node_and_role=sorted(rows, key=lambda r: (K.eidx(r["effort"]), r["source"])),
                      d_role_x_question_var_ab=role_var)
    return out


def parallel_minus_g0_epilot(model="nano", B=2000):
    out = defaultdict(dict)
    for f in FOLDS:
        for e in EFFORTS:
            for ent in K.entries("effort_pilot", e, model, f):
                rows, _ = K.entry_rows(ent)
                Q = defaultdict(lambda: defaultdict(list))
                for r in rows:
                    if r["score"] is not None and r["family"] in ("G0", "parallel"):
                        Q[r["family"]][(r["ctx"], r["q"])].append(r["score"])
                A = {u: np.mean(v) for u, v in Q["parallel"].items()}
                Bq = {u: np.mean(v) for u, v in Q["G0"].items()}
                d = K.paired_units(A, Bq, B=B, seed=21)
                if d:
                    d.update(effort=e, label=ent.get("label"), proxy=ent.get("proxy"))
                    out[f][ent["label"].split()[0]] = d
    return dict(out)


# ---------------------------------------------------------------------- markdown summary
def fmt(x, pct=False, k=3):
    if x is None:
        return "-"
    if isinstance(x, (list, tuple)):
        return "[" + ", ".join(fmt(v, pct, k) for v in x) + "]"
    return f"{100 * x:+.1f}" if pct else f"{x:.{k}f}"


def markdown(rep):
    L = []
    L.append("# Analysis report (generated by `run_all.py`)\n")
    L.append(f"Generated {rep['generated']}; no API calls; data: the job sets listed in `jobsets.json`. "
             "A missing cell is marked pending. All intervals are 95% bootstrap intervals.\n")
    # data status
    av = [r for r in rep["registry_status"] if r["status"] == "available" and not r["appendix"] and r["model"] == "nano"]
    pend = [r for r in rep["registry_status"] if r["status"] == "pending" and not r["appendix"] and r["model"] == "nano"]
    L.append("## 1. Data status\n")
    L.append("Available: " + "; ".join(sorted({f"{r['lever']}/{r['effort']}/{r['fold']}" + (f"({r['label']})" if r.get("label") else "")
                                           + f" <- {','.join(r.get('sources') or [])}" for r in av})) + ".\n")
    part = [r for r in rep["registry_status"] if r["status"] == "partial" and not r["appendix"] and r["model"] == "nano"]
    L.append("In progress (graded coverage below 95%; preview only, not in the tests): " + ("; ".join(sorted(
        f"{r['lever']}/{r['effort']}/{r['fold']} <- {','.join(r['sources'])} {100 * r['coverage'][0]['graded_coverage']:.0f}%"
        for r in part)) or "none") + ".\n")
    L.append("Pending: " + "; ".join(sorted({f"{r['lever']}/{r['effort']}/{r['fold']}" for r in pend})) + ".\n")
    # primary family
    L.append("## 2. Test family {P1, P2, P3} x {M, C} (Holm, m = 6)\n")
    L.append("| test | statistic | estimate | interval | p | Holm p | status |\n|---|---|---:|---|---:|---:|---|")
    for k, d in rep["primary_family"]["tests"].items():
        v = d.get("value") or d
        est = v.get("diff") if isinstance(v, dict) else None
        ci = v.get("ci") if isinstance(v, dict) else None
        L.append(f"| {k} | {d['statistic'].split(',')[0]} | {fmt(est, True) if k.startswith('P1') or k.startswith('P2') else fmt(est, k=5)} "
                 f"| {fmt(ci, True) if k.startswith('P1') or k.startswith('P2') else fmt(ci, k=5)} | {fmt(d.get('p'), k=4)} "
                 f"| {fmt(d.get('p_holm'), k=4)} | {d['status']} |")
    pv = rep["primary_family"]["preview_not_in_family"]
    L.append("\nPreview (not in the family):")
    for k, v in pv.items():
        if not v:
            L.append(f"- {k}: -")
        elif "diff" in v:
            L.append(f"- {k}: {fmt(v['diff'], True)} points {fmt(v['ci'], True)}, non-superiority p = {fmt(v.get('p_nonsuperiority'), k=4)}")
        else:
            L.append(f"- {k}: var_a = {fmt(v['var_a'], k=5)} {fmt(v['ci'], k=5)} (SD {v.get('sd_pts')} points, upper bound {v.get('sd_upper_pts')} points)")
    # ladder
    L.append("\n## 3. Ladder (L0 to L4: accuracy and dollars per question; paired differences to L1 in points; "
             "Q = question answering, outside the Holm family)\n")
    for f in rep["ladder"]["folds"]:
        for e in EFFORTS:
            R = rep["ladder"]["folds"][f]["by_effort"][e]
            rs = [(r, m) for r, m in R["rungs"].items() if m.get("mean") is not None and not r.startswith("SC-k")
                  and not r.startswith("pass@")]
            if not rs:
                L.append(f"- {f} {e}: pending")
                continue
            s = "; ".join(f"{r} {m['mean']:.3f} (${m['usd_per_question']})" for r, m in rs)
            ds = "; ".join(f"{k} {fmt(d['diff'], True)} {fmt(d['ci'], True)}" for k, d in R["diffs"].items()
                          if k.endswith("-L1") or k in ("L1-L0", "L3-L0", "L3-star-L3-chain"))
            L.append(f"- **{f} {e}**: {s}\n  - differences: {ds or '-'}")
    # variance
    L.append("\n## 4. Structural variance decomposition (closed form; SDs in points)\n")
    L.append("| lever | fold | effort | cells | var_e | V_obs | var_a [interval] | var_ab [interval] | R | permutation p | "
             "CV best - default |\n|---|---|---|---:|---:|---:|---|---|---:|---:|---|")
    for lever, d in rep["variance"]["levers"].items():
        for f, de in d.items():
            for e, s in de.items():
                p = s.get("pooled")
                if not p:
                    continue
                L.append(f"| {lever} | {f} | {e} | {p['n_cells']} | {fmt(p['var_e'], k=4)} | {fmt(p['V_obs'], k=5)} | "
                         f"{fmt(p['var_a'], k=5)} {fmt(p['var_a_ci'], k=5)} | {fmt(p['var_ab'], k=4)} {fmt(p['var_ab_ci'], k=4)} | "
                         f"{p['R']} | {s['permutation_test']['p_value']} | {fmt(p['cv_best_minus_default'], True)} "
                         f"{fmt(p['cv_best_minus_default_ci'], True)} |")
    L.append("\nParallel - G0 (effort pilot, paired, points): " + "; ".join(
        f"{f} {cfg} {fmt(d['diff'], True)} {fmt(d['ci'], True)}" for f, dd in rep["parallel_minus_G0_E_pilot"].items()
        for cfg, d in dd.items()))
    # H3
    L.append("\n## 5. Mechanism metrics (H3)\n")
    for f in FOLDS:
        h = rep["H3"][f]
        L.append(f"**{f}** within-question randomness (single-agent samples): " + "; ".join(
            f"{e} Pi={fmt(v['Pi'], k=3)} {fmt(v['Pi_ci'], k=3)}, share of questions with p in [0.2, 0.8] "
            f"{fmt(v['unpolarised_share'], k=2)}, rho={fmt(v['rho_identity'], k=2)}"
            for e, v in h["a_polarisation_SA"].items() if v.get("status") == "available") + "\n")
        L.append("| source | effort | arm | rho [interval] | k_eff | copy rate | w_self | rescue rate | different roles differ | "
                 "surplus [interval] | complementarity | Pi(source) |\n|---|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|")
        for r in h["bcd_node_and_role"]:
            if r.get("status"):
                L.append(f"| {r['source']} | {r['effort']} | - | {r['status']} | | | | | | | | |")
                continue
            L.append(f"| {r['source']}{'(' + r['proxy'] + ')' if r.get('proxy') else ''} | {r['effort']} | {r['arm']} | "
                     f"{fmt(r['rho'], k=2)} {fmt(r['rho_ci'], k=2)} | {fmt(r['k_eff'], k=2)} | {fmt(r['copy_rate'], k=2)} | "
                     f"{fmt(r['w_self'], k=2)} | {fmt(r['rescue_rate'], k=2)} | {fmt(r['diff_roles_differ'], k=2)} | "
                     f"{fmt(r['surplus'], k=2)} {fmt(r['surplus_ci'], k=2)} | {fmt(r['complementarity'], k=2)} | {fmt(r['Pi_source'], k=3)} |")
        L.append("")
    e3 = rep["theory"]["H3e"]
    L.append("Spearman(rho, gain) across cells (predicted < 0): " + "; ".join(
        f"{k}: {v['spearman']}" for k, v in e3.items() if isinstance(v, dict)) + "\n")
    # theory
    L.append("## 6. Theory quantities\n")
    for f in FOLDS:
        for e in EFFORTS:
            t = rep["theory"]["T1"].get(f"{f}|{e}") or {}
            if t.get("status") == "pending":
                continue
            L.append(f"- {f} {e}: H_4={fmt(t.get('H_4'), k=3)} (bound 3 Pi={fmt(t.get('bound_4'), k=3)}), predicted "
                     f"majority-vote gain {fmt(t.get('MV_pred_gain_4'), True)}, observed gain of majority voting "
                     f"{fmt(t.get('SC_obs_gain_4'), True)} points; "
                     + ", ".join(f"{k} {fmt(v['diff'], True)}" for k, v in t.items() if isinstance(v, dict) and "diff" in v))
        for e in EFFORTS:
            t = rep["theory"]["T2"].get(f"{f}|{e}") or {}
            if t.get("status") == "available":
                L.append(f"- {f} {e} between-graph SD: bound (m_max-1) Pi/2 = {t['sd_bound_mean_pts']} points against "
                         f"{t['observed_sd_pts']} points observed (upper bound {t['observed_sd_upper_pts']}); "
                         f"m(G) by family {t['m_by_family']}")
    ident = [(k, v.get("rho_identity"), v.get("rho_from_Pi"), v.get("rho_phi_samples")) for k, v in rep["theory"]["SA"].items()
             if v.get("status") == "available"]
    L.append("- identity rho = Var_q(p)/(p(1-p)), numerical check (identity / 1 - Pi/(p(1-p)) / phi between samples): " +
             "; ".join(f"{k} {fmt(a, k=3)}/{fmt(b, k=3)}/{fmt(c, k=3)}" for k, a, b, c in ident))
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="nano")
    ap.add_argument("--B", type=int, default=K.B_DEFAULT)
    ap.add_argument("--B-mech", type=int, default=500)
    ap.add_argument("--out", default=str(K.RESULTS / "report_gpt-5-nano.json"))
    ap.add_argument("--md", default=str(K.RESULTS / "report_gpt-5-nano.md"))
    a = ap.parse_args()
    t0 = time.time()
    rep = dict(generated=time.strftime("%Y-%m-%d %H:%M %Z"), model=a.model, registry_status=registry_status(a.model))
    print("[run_all] variance ...", file=sys.stderr)
    var, tabs, _ = VA.run(a.model, a.B)
    rep["variance"] = var
    print("[run_all] ladder ...", file=sys.stderr)
    lad = LD.run(a.model, a.B)
    print("[run_all] mechanism ...", file=sys.stderr)
    mech = {f: mechanism(f, a.model, a.B_mech) for f in FOLDS}
    print("[run_all] theory ...", file=sys.stderr)
    sa_th = {(f, e): TH.sa_theory(f, e, a.model, 1000) for f in FOLDS for e in EFFORTS}
    T1 = {f"{f}|{e}": TH.ladder_gain_vs_bound(lad["folds"][f]["by_effort"][e], sa_th[(f, e)]) for f in FOLDS for e in EFFORTS}
    T2 = {f"{f}|{e}": TH.between_graph_bound(f, e, (var["levers"]["topology"][f].get(e)), sa_th[(f, e)], a.model)
          for f in FOLDS for e in EFFORTS}
    lad_by = {(f, e): lad["folds"][f]["by_effort"][e] for f in FOLDS for e in EFFORTS}
    rep["theory"] = dict(SA={f"{f}|{e}": v for (f, e), v in sa_th.items()}, T1=T1, T2=T2, H3e=TH.h3e(sa_th, lad_by),
                         source_Pi={f: {tag: d["source_Pi"] for tag, d in mech[f].items()} for f in FOLDS})
    rep["ladder"] = LD.strip(lad)
    rep["mechanism"] = mech
    rep["parallel_minus_G0_E_pilot"] = parallel_minus_g0_epilot(a.model, a.B)
    rep["primary_family"] = primary_family(lad, var)
    rep["H3"] = h3_summary(mech, sa_th, var)
    rep["H4"] = {f: lad["folds"][f]["H4_sc_gain"] for f in FOLDS}
    rep["runtime_s"] = round(time.time() - t0, 1)
    K.dump(rep, a.out)
    Path(a.md).write_text(markdown(rep))
    print(f"wrote {a.out} and {a.md} ({rep['runtime_s']} s)")


if __name__ == "__main__":
    main()
