"""Sign-free role test (outside the Holm family).

The role hypothesis (Prop. 4) is that the role contrast Delta = specialised V - homogeneous H-A05 vanishes as
effort rises, whatever its sign. Per fold and effort pair we report |mean Delta|(e1) - |mean Delta|(e2) over
groups matched on (context, n, shape), with a group-level paired bootstrap (same resampling as test P2),
and the question-level contrast with its 95% interval at every effort, checked against the +-3 point margin.
Writes results/role_signfree.json. No API calls.
"""
import json
import sys

import numpy as np

import common as K
import variance as VA

PAIRS = [("minimal", "medium"), ("minimal", "high"), ("minimal", "low")]


def main(B=2000, seed=7):
    rep, tabs, _ = VA.run("nano", B)
    out = {}
    for fold in K.ALL_FOLDS:
        T = tabs["role"][fold]
        G = {e: VA.by_group(t, "spec_minus_homog") for e, t in T.items() if t}
        res = {"by_effort": {}, "signfree": {}}
        for e in ("minimal", "low", "medium", "high"):
            c = rep["levers"]["role"].get(fold, {}).get(e, {})
            q = c.get("spec_minus_homog_qboot")
            if q:
                lo, hi = q["ci"]
                res["by_effort"][e] = dict(diff=q["diff"], ci=q["ci"], within_3pts=bool(lo > -0.03 and hi < 0.03),
                                           n_contexts=q["n_contexts"])
        rng = np.random.default_rng(seed)
        for e1, e2 in PAIRS:
            if e1 not in G or e2 not in G:
                continue
            gs = sorted(set(G[e1]) & set(G[e2]), key=str)
            if len(gs) < 2:
                continue
            a, b = np.array([G[e1][g] for g in gs]), np.array([G[e2][g] for g in gs])
            stat = abs(a.mean()) - abs(b.mean())
            bs = np.array([abs(a[ix].mean()) - abs(b[ix].mean())
                           for ix in (rng.integers(0, len(gs), len(gs)) for _ in range(B))])
            res["signfree"][f"{e1}-{e2}"] = dict(
                abs_level_1=K.rnd(abs(a.mean()), 5), abs_level_2=K.rnd(abs(b.mean()), 5), diff=K.rnd(stat, 5),
                ci=K.rnd(K.pct_ci(bs), 5), p_one_sided_gt0=K.rnd((1 + int((bs <= 0).sum())) / (B + 1), 5),
                n_groups=len(gs), signed_level_1=K.rnd(a.mean(), 5), signed_level_2=K.rnd(b.mean(), 5))
        out[fold] = res
    path = K.RESULTS / "role_signfree.json"
    path.write_text(json.dumps(out, indent=1))
    for fold, r in out.items():
        print(fold, json.dumps(r))
    print("wrote", path)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2000)
