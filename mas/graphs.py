"""Graph space, validator, canonical form and the graph sampler.

A MAS graph is a DAG over a node set V of distinct roles (labelled nodes) drawn from one family library; a node may
also be an alias 'X#k' of library role X (homogeneous MAS: several nodes running the same role prompt).
Legal iff
  * every edge joins two distinct nodes of V, no duplicates, no cycles;
  * the Finalizer has no out-edges and every other node has >= 1 out-edge.
In a DAG the second condition is equivalent to "the Finalizer is the unique sink and every node reaches it".
Because roles are distinct, the canonical form is (sorted nodes, sorted edges) -- no isomorphism reduction
(coloured-node canonicalisation is the identity here). With n = 3 this gives exactly 5 legal graphs.
"""
import hashlib
import json
from itertools import combinations

from .roles import base_role

STRUCT_FAMILIES = ("chain", "parallel", "hierarchy", "dense")
DENSITIES = (0.2, 0.5, 0.8)
TYPE_RANK = {"S": 0, "P": 1, "C": 2, "A": 3, "F": 9}


class Graph:
    __slots__ = ("nodes", "edges", "family", "meta")

    def __init__(self, nodes, edges, family="", meta=None):
        self.nodes = tuple(nodes)
        self.edges = tuple(sorted({(u, v) for u, v in edges}))
        self.family = family
        self.meta = meta or {}

    def canonical(self):
        return {"nodes": sorted(self.nodes), "edges": [list(e) for e in self.edges]}

    @property
    def hash(self):
        return hashlib.sha256(json.dumps(self.canonical(), separators=(",", ":")).encode()).hexdigest()[:16]

    def to_dict(self):
        d = self.canonical()
        d.update(hash=self.hash, family=self.family, n=len(self.nodes), n_edges=len(self.edges))
        if self.meta:
            d["meta"] = self.meta
        return d

    @classmethod
    def from_dict(cls, d):
        return cls(d["nodes"], [tuple(e) for e in d["edges"]], d.get("family", ""), d.get("meta"))

    def preds(self, v):
        return [u for u, w in self.edges if w == v]

    def succs(self, v):
        return [w for u, w in self.edges if u == v]

    def density(self):
        n = len(self.nodes)
        return len(self.edges) / (n * (n - 1) / 2) if n > 1 else 0.0

    def __eq__(self, other):
        return isinstance(other, Graph) and self.canonical() == other.canonical()

    def __hash__(self):
        return hash(self.hash)

    def __repr__(self):
        return f"Graph({self.family}, n={len(self.nodes)}, e={len(self.edges)}, {self.hash})"


def validate(g, finalizer, lib=None):
    """Return a list of violations (empty = legal)."""
    errs = []
    nodes = list(g.nodes)
    ns = set(nodes)
    if len(ns) != len(nodes):
        errs.append("duplicate nodes")
    if finalizer not in ns:
        errs.append("Finalizer missing")
    if lib is not None:
        bad = [v for v in nodes if v not in lib.by_id]          # node aliases 'X#k' resolve to role X (E4)
        if bad:
            errs.append(f"unknown roles {bad}")
    fin_alias = [v for v in nodes if v != finalizer and base_role(v) == base_role(finalizer)]
    if fin_alias:
        errs.append(f"Finalizer aliases {fin_alias} (exactly one Finalizer node)")
    for u, v in g.edges:
        if u not in ns or v not in ns:
            errs.append(f"edge {u}->{v} outside V")
        if u == v:
            errs.append(f"self-loop {u}")
    if errs:
        return errs
    if topo_order(g) is None:
        errs.append("cycle")
    outdeg = {v: 0 for v in nodes}
    for u, _ in g.edges:
        outdeg[u] += 1
    if outdeg.get(finalizer, 0):
        errs.append("Finalizer has out-edges")
    sinks = [v for v in nodes if v != finalizer and outdeg[v] == 0]
    if sinks:
        errs.append(f"non-Finalizer sinks {sinks} (do not reach the Finalizer)")
    return errs


def topo_order(g):
    indeg = {v: 0 for v in g.nodes}
    for _, v in g.edges:
        indeg[v] += 1
    order, ready = [], [v for v in g.nodes if indeg[v] == 0]
    while ready:
        v = ready.pop(0)
        order.append(v)
        for w in g.succs(v):
            indeg[w] -= 1
            if indeg[w] == 0:
                ready.append(w)
    return order if len(order) == len(g.nodes) else None


def depth_layers(g, key=None):
    """Nodes grouped by longest-path depth from the sources; nodes in one layer can run concurrently."""
    order = topo_order(g)
    depth = {}
    for v in order:
        ps = g.preds(v)
        depth[v] = 1 + max(depth[p] for p in ps) if ps else 0
    layers = [[] for _ in range(max(depth.values()) + 1)]
    for v in order:
        layers[depth[v]].append(v)
    if key:
        layers = [sorted(layer, key=key) for layer in layers]
    return layers, depth


# ---------------------------------------------------------------------- generators
def g0(V, lib):
    """chain in library order, Finalizer at the end."""
    vs = lib.sort([v for v in V if v != lib.finalizer]) + [lib.finalizer]
    return Graph(vs, list(zip(vs, vs[1:])), "G0")


def _workers(V, lib):
    return [v for v in V if v != lib.finalizer]


def _type_order(ws, lib, rng):
    """Pipeline-sensible order: support < producer < critic < aggregator, random tie-break."""
    keyed = [(TYPE_RANK[lib.type[w]], rng.random(), w) for w in ws]
    return [w for *_, w in sorted(keyed)]


def chain(V, lib, rng):
    ws = _workers(V, lib)
    rng.shuffle(ws)
    vs = ws + [lib.finalizer]
    return Graph(V, list(zip(vs, vs[1:])), "chain")


def parallel(V, lib, rng):
    """Parallel then aggregate: workers in parallel -> (an aggregator-type role if V has one, 50%) -> Finalizer."""
    ws = _workers(V, lib)
    aggs = [w for w in ws if lib.type[w] == "A"]
    F = lib.finalizer
    if aggs and len(ws) > 1 and rng.random() < 0.5:
        a = rng.choice(aggs)
        edges = [(w, a) for w in ws if w != a] + [(a, F)]
        return Graph(V, edges, "parallel", {"aggregator": a})
    return Graph(V, [(w, F) for w in ws], "parallel", {"aggregator": F})


def hierarchy(V, lib, rng):
    """2-3 layers (type-sensible order, random cut points), complete bipartite links between consecutive layers."""
    ws = _type_order(_workers(V, lib), lib, rng)
    F = lib.finalizer
    if len(ws) < 2:
        return Graph(V, [(w, F) for w in ws], "hierarchy", {"layers": 1})
    L = rng.choice([2, 3]) if len(ws) >= 3 else 2
    cuts = sorted(rng.sample(range(1, len(ws)), L - 1))
    layers, prev = [], 0
    for c in cuts + [len(ws)]:
        layers.append(ws[prev:c])
        prev = c
    edges = []
    for a, b in zip(layers, layers[1:]):
        edges += [(u, v) for u in a for v in b]
    edges += [(u, F) for u in layers[-1]]
    return Graph(V, edges, "hierarchy", {"layers": [len(x) for x in layers]})


def dense(V, lib, rng):
    """Complete DAG (every forward edge) over a type-sensible topological order."""
    vs = _type_order(_workers(V, lib), lib, rng) + [lib.finalizer]
    return Graph(V, list(combinations(vs, 2)), "dense")


def random_dag(V, lib, rng, p):
    """Random topological order; each forward pair is an edge with probability p; sinks are repaired by linking
    them (back to front) to a random later node, which keeps every node reaching the Finalizer."""
    ws = _workers(V, lib)
    rng.shuffle(ws)
    vs = ws + [lib.finalizer]
    edges = {(vs[i], vs[j]) for i, j in combinations(range(len(vs)), 2) if rng.random() < p}
    out = {v: 0 for v in vs}
    for u, _ in edges:
        out[u] += 1
    for i in range(len(vs) - 2, -1, -1):
        if out[vs[i]] == 0:
            j = rng.randrange(i + 1, len(vs))
            edges.add((vs[i], vs[j]))
            out[vs[i]] += 1
    return Graph(V, edges, f"random_p{p}", {"p": p})


GENERATORS = {"chain": chain, "parallel": parallel, "hierarchy": hierarchy, "dense": dense}


def rulegen_group(V, lib, J, rng, max_tries=60):
    """A group of J distinct legal graphs over one V: always G0 + one of each structural family; the structural
    half is max(5, J//2) graphs (extra slots cycle chain/parallel/hierarchy/dense), the rest are random DAGs with
    densities stratified over {0.2, 0.5, 0.8} (seeded shuffle). Duplicates are re-drawn; in tiny spaces the slot falls
    back to any random DAG, and the group can be shorter than J if the space is exhausted."""
    want = [("G0", None)] + [(f, None) for f in STRUCT_FAMILIES]
    n_struct = max(5, J // 2)
    k = 0
    while len(want) < min(n_struct, J):
        want.append((STRUCT_FAMILIES[k % 4], None))
        k += 1
    want = want[:J]
    dens = []
    while len(dens) < J - len(want):
        d = list(DENSITIES)
        rng.shuffle(d)
        dens += d
    want += [("random", p) for p in dens[:J - len(want)]]
    out, seen = [], set()
    for fam, p in want:
        g = None
        for t in range(max_tries):
            if fam == "G0":
                cand = g0(V, lib)
            elif fam == "random":
                cand = random_dag(V, lib, rng, p if t < max_tries // 2 else rng.choice(DENSITIES))
            elif t < max_tries // 2:
                cand = GENERATORS[fam](V, lib, rng)
            else:  # structural space exhausted for this V -> fall back to a random DAG
                cand = random_dag(V, lib, rng, rng.choice(DENSITIES))
                cand.meta["fallback_for"] = fam
            if cand.hash not in seen:
                g = cand
                break
        if g is None:
            continue
        assert not validate(g, lib.finalizer, lib), validate(g, lib.finalizer, lib)
        seen.add(g.hash)
        out.append(g)
    return out


def enumerate_all(V, lib):
    """Every legal graph over V (only for small n; n=3 -> 5, n=4 -> ?)."""
    ws = _workers(V, lib)
    F = lib.finalizer
    pairs = [(u, v) for u in ws for v in ws if u != v] + [(u, F) for u in ws]
    out = []
    for mask in range(1 << len(pairs)):
        es = [pairs[i] for i in range(len(pairs)) if mask >> i & 1]
        if any((v, u) in es for u, v in es):
            continue
        g = Graph(V, es)
        if not validate(g, F):
            out.append(g)
    return out
