"""Unit tests for the closed-form variance estimators (variance.cell_estimates) on simulated data with known
var_a, var_ab and var_e.  Run:  python -m pytest analysis/tests -q   (or  python analysis/tests/test_variance.py)

y_sqr = mu + a_s + b_q + ab_sq + e_sqr, Gaussian components, S structures x Q questions, a random ~r2_frac of
(s, q) cells get a second repeat. Averaged over many simulated cells, each estimator must hit its target within
4 Monte-Carlo standard errors."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import variance as V  # noqa: E402


def sim_cell(rng, S, Q, var_a, var_ab, var_e, r2_frac=0.25, var_b=0.04, mu=0.6):
    a = rng.normal(0, np.sqrt(var_a), S)
    b = rng.normal(0, np.sqrt(var_b), Q)
    ab = rng.normal(0, np.sqrt(var_ab), (S, Q))
    base = mu + a[:, None] + b[None, :] + ab
    R = 1 + (rng.random((S, Q)) < r2_frac)
    y1 = base + rng.normal(0, np.sqrt(var_e), (S, Q))
    y2 = base + rng.normal(0, np.sqrt(var_e), (S, Q))
    Y = np.where(R == 2, (y1 + y2) / 2, y1)
    ii, jj = np.nonzero(R == 2)
    pairs = np.stack([ii, jj, y1[ii, jj], y2[ii, jj]], axis=1).astype(float)
    return V.Cell(key=("sim",), gkey=("sim",), fold="M", effort="x", lever="topology", ctx="sim", n=4,
                  labels=list(range(S)), kinds=["G0"] + ["other"] * (S - 1), Y=Y, R=R.astype(float), pairs=pairs,
                  cost=np.zeros((S, Q)), tok=np.zeros((S, Q)), qs=list(range(Q)))


def check(S, Q, var_a, var_ab, var_e, r2_frac, n_cells=4000, seed=0):
    rng = np.random.default_rng(seed)
    est = {k: [] for k in ("var_e", "V_obs", "X", "var_ab", "var_a")}
    for _ in range(n_cells):
        e = V.cell_estimates(sim_cell(rng, S, Q, var_a, var_ab, var_e, r2_frac))
        for k in est:
            est[k].append(e[k])
    h = 1 - r2_frac / 2                      # E[1/R]
    target = dict(var_e=var_e, V_obs=var_a + (var_ab + h * var_e) / Q, X=var_a + var_ab, var_ab=var_ab, var_a=var_a)
    res = {}
    for k, v in est.items():
        v = np.array(v)
        m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
        res[k] = (m, se, target[k])
        assert abs(m - target[k]) < 4 * se + 1e-6, f"{k}: mean {m:.5f} target {target[k]:.5f} se {se:.5f}"
    return res


def test_topology_like():          # 8 graphs x 32 questions, r2 = 0.25 (v2 design)
    check(S=8, Q=32, var_a=0.002, var_ab=0.010, var_e=0.05, r2_frac=0.25)


def test_minimal_r2_half():        # minimal batch: r2 = 0.5, larger interaction
    check(S=8, Q=32, var_a=0.004, var_ab=0.020, var_e=0.08, r2_frac=0.5, seed=1)


def test_role_like_null():         # 6 role sets, no true structural variance
    check(S=6, Q=32, var_a=0.0, var_ab=0.0, var_e=0.09, r2_frac=0.25, seed=2)


def test_cv_and_contrast():
    rng = np.random.default_rng(5)
    c = sim_cell(rng, 8, 32, 0.0, 0.0, 0.05)
    c.Y[3] += 0.2                     # structure 3 clearly best
    g, per_q = V.cv_best_vs_default(c, "G0", n_splits=20)
    assert g > 0.1 and len(per_q) == 32
    d, _ = V.contrast(c, "other", "G0")
    assert d is not None


if __name__ == "__main__":
    for name, kw in (("topology_like", dict(S=8, Q=32, var_a=0.002, var_ab=0.010, var_e=0.05, r2_frac=0.25)),
                     ("minimal_r2_half", dict(S=8, Q=32, var_a=0.004, var_ab=0.020, var_e=0.08, r2_frac=0.5, seed=1)),
                     ("role_like_null", dict(S=6, Q=32, var_a=0.0, var_ab=0.0, var_e=0.09, r2_frac=0.25, seed=2))):
        r = check(**kw)
        print(name, {k: f"{m:.5f}±{se:.5f} (target {t:.5f})" for k, (m, se, t) in r.items()})
    test_cv_and_contrast()
    print("all variance tests passed")
