#!/usr/bin/env python3
"""Shared code of the pilot checks: the stored runs of each fixed structure, and the stratified pilot with the terms
of its standard error kept apart.

The pilot of Section 5 (analysis/active.py) reports a failure probability p_fail = Phi(-|estimate - delta| / SE). The
standard error applies a finite-population factor g to the variance term of each stratum, and the right factor
depends on what the pilot is scored against:
  paper   g = 1 - m_h / N_h    exact when the full experiment contains the runs of the pilot
  none    g = 1                the pilot against the expected gain on the N questions
  indep   g = 1 + m_h / N_h    the pilot against an independent full experiment on the same questions
`pilot` repeats the two-stage procedure of active.py with the same random draws and returns the estimate together
with the per-stratum terms, so that `se_of` can form the standard error under any factor. `components` returns, for
one model, task and effort level, every stored run of each fixed structure by question unit. Both are used by
analyze_second_execution.py. No API calls.
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "analysis"))
import common as K      # noqa: E402
import ladder as LD     # noqa: E402,F401  (re-exported to analyze_second_execution.py)
import variance as VA   # noqa: E402
import active as AC     # noqa: E402

DELTA = AC.DELTA
TOPO_KINDS = (("G0", "L3-chain"), ("parallel", "L3-star"), ("chain", "graph:chain"), ("dense", "graph:dense"),
              ("hierarchy", "graph:hierarchy"))
G = {"paper": lambda f: 1 - f, "none": lambda f: 1.0, "indep": lambda f: 1 + f}
BINS = [(0, .01), (.01, .05), (.05, .2), (.2, .5)]


# ---------------------------------------------------------------------- stored runs, one list of scores per unit
def _runs(c, i):
    two = {int(j): (a, b) for ii, j, a, b in c.pairs if int(ii) == i}
    return {(c.ctx, c.n, q): list(two[j]) if j in two else [float(c.Y[i, j])] for j, q in enumerate(c.qs)}


def components(model, fold, effort):
    """{structure name: {unit: [score of each stored run]}} for the fixed structures of the stored design."""
    comp = defaultdict(dict)
    es = K.entries("topology", effort, model, fold)
    trows, _ = K.entry_rows(es[0], info={})
    for c in VA.topology_cells(trows, fold, effort):
        for kind, name in TOPO_KINDS:
            ix = [i for i, k in enumerate(c.kinds) if k == kind]
            if len(ix) == 1:
                comp[name].update(_runs(c, ix[0]))
    er = K.entries("role", effort, model, fold)
    if er:
        rrows, _ = K.entry_rows(er[0], info={})
        for c in (VA.role_cells(rrows, trows, fold, effort) if rrows else []):
            shape = c.key[-1]
            for i, (kind, lab) in enumerate(zip(c.kinds, c.labels)):
                if kind == "H":
                    comp[f"L2-{shape}"].update(_runs(c, i))
                elif kind == "spec":
                    comp[f"roles:{lab}-{shape}"].update(_runs(c, i))
    return comp


# ---------------------------------------------------------------------- the pilot of active.py, with its SE terms
def pilot(d, strata, m, rng):
    """Same procedure and same random draws as active.active(); returns the estimate and, per stratum, the terms
    (W_h^2 s_h^2 / m_h, m_h / N_h) so that the standard error can be formed with any finite-population factor."""
    N = len(d)
    hs = [h for h in (0, 1, 2) if (strata == h).any()]
    pools = {h: rng.permutation(np.where(strata == h)[0]) for h in hs}
    Nh = {h: len(pools[h]) for h in hs}
    n1 = m // 2
    alloc = {h: min(Nh[h], max(2, int(round(n1 * Nh[h] / N)))) for h in hs}
    used = {h: alloc[h] for h in hs}

    def svar(h, k):
        x = d[pools[h][:k]]
        v = x.var(ddof=1) if k > 1 else 0.25
        return max(v, 1.0 / (4 * (k + 1)))

    rest = m - sum(used.values())
    if rest > 0:
        w = {h: Nh[h] * np.sqrt(svar(h, used[h])) for h in hs}
        tot = sum(w.values())
        for h in sorted(hs, key=lambda h: -w[h]):
            add = min(Nh[h] - used[h], int(round(rest * w[h] / tot)))
            used[h] += add
        left = m - sum(used.values())
        for h in sorted(hs, key=lambda h: -w[h]):
            add = min(Nh[h] - used[h], max(left, 0))
            used[h] += add
            left -= add
    est, terms = 0.0, []
    for h in hs:
        k = used[h]
        Wh = Nh[h] / N
        est += Wh * d[pools[h][:k]].mean()
        terms.append((Wh ** 2 * svar(h, k) / k, k / Nh[h]))
    return est, terms


def se_of(terms, g):
    return float(np.sqrt(sum(v * g(f) for v, f in terms)))


def p_fail(est, se):
    return float(norm.cdf(-abs(est - DELTA) / max(se, 1e-9)))
