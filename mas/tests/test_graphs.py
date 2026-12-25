"""Unit tests: validator, canonical form, V sampling, RuleGen sampler.
Run from the repository root:  python -m unittest discover -s mas/tests -t .
"""
import unittest
from collections import Counter

from mas.graphs import (STRUCT_FAMILIES, Graph, depth_layers, enumerate_all, g0, random_dag, rulegen_group, validate)
from mas.roles import load_library, rng_for


class TestGraphs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = load_library()
        cls.F = cls.lib.finalizer

    def test_n3_has_five_graphs(self):
        for s in range(5):
            V = self.lib.sample_V(3, rng_for("t3", s))
            self.assertEqual(len(enumerate_all(V, self.lib)), 5)

    def test_validator(self):
        F = self.F
        ok = Graph(["A01", "A05", F], [("A01", "A05"), ("A05", F)])
        self.assertEqual(validate(ok, F, self.lib), [])
        self.assertTrue(any("sink" in e for e in validate(Graph(["A01", "A05", F], [("A05", F)]), F)))
        self.assertIn("cycle", validate(Graph(["A01", "A05", F], [("A01", "A05"), ("A05", "A01"), ("A05", F)]), F))
        self.assertTrue(any("Finalizer has" in e for e in validate(Graph(["A05", F], [("A05", F), (F, "A05")]), F)))
        self.assertTrue(any("outside" in e for e in validate(Graph(["A05", F], [("A05", F), ("A06", F)]), F)))
        self.assertTrue(any("missing" in e for e in validate(Graph(["A05", "A06"], [("A05", "A06")]), F)))
        self.assertEqual(validate(Graph([F], []), F), [])           # single-agent baseline graph

    def test_canonical_hash(self):
        F = self.F
        a = Graph(["A05", "A01", F], [("A05", F), ("A01", "A05")])
        b = Graph([F, "A01", "A05"], [("A01", "A05"), ("A05", F)])
        self.assertEqual(a.hash, b.hash)
        self.assertEqual(Graph.from_dict(a.to_dict()).hash, a.hash)

    def test_g0(self):
        V = self.lib.sample_V(7, rng_for("g0"))
        g = g0(V, self.lib)
        order = [v for v in self.lib.ids if v in V and v != self.F] + [self.F]
        self.assertEqual(list(g.edges), sorted(zip(order, order[1:])))
        self.assertEqual(validate(g, self.F, self.lib), [])

    def test_sample_V_constraints_and_uniformity(self):
        for n in range(3, 11):
            for s in range(30):
                V = self.lib.sample_V(n, rng_for("V", n, s))
                self.assertEqual(len(V), n)
                self.assertEqual(V[-1], self.F)
                self.assertTrue(self.lib.n48_ok(V[:-1], n))
        # rough uniformity check at n=4 (186 valid subsets)
        c = Counter(tuple(self.lib.sample_V(4, rng_for("U", s))) for s in range(186 * 30))
        self.assertEqual(len(c), self.lib.count_valid(4))
        self.assertLess(max(c.values()) / min(c.values()), 4.0)

    def test_rulegen_group(self):
        for n in (4, 5, 6, 7):
            for s in range(25):
                rng = rng_for("grp", n, s)
                V = self.lib.sample_V(n, rng)
                gs = rulegen_group(V, self.lib, 8, rng)
                self.assertEqual(len(gs), 8)
                self.assertEqual(len({g.hash for g in gs}), 8)
                fams = [g.family for g in gs]
                self.assertEqual(fams[0], "G0")
                for f in STRUCT_FAMILIES:
                    self.assertTrue(f in fams or any(g.meta.get("fallback_for") == f for g in gs), (n, s, fams))
                self.assertEqual(sum(f.startswith("random") for f in fams), 3)
                self.assertEqual(sorted(g.meta["p"] for g in gs if g.family.startswith("random")), [0.2, 0.5, 0.8])
                for g in gs:
                    self.assertEqual(validate(g, self.F, self.lib), [])
                    self.assertEqual(set(g.nodes), set(V))

    def test_rulegen_deterministic(self):
        V = self.lib.sample_V(6, rng_for("det"))
        a = [g.hash for g in rulegen_group(V, self.lib, 12, rng_for("same"))]
        b = [g.hash for g in rulegen_group(V, self.lib, 12, rng_for("same"))]
        self.assertEqual(a, b)
        self.assertEqual(len(a), 12)

    def test_random_dag_density_ordering(self):
        V = self.lib.sample_V(7, rng_for("dens"))
        mean = {}
        for p in (0.2, 0.5, 0.8):
            ds = [random_dag(V, self.lib, rng_for("d", p, s), p).density() for s in range(200)]
            mean[p] = sum(ds) / len(ds)
        self.assertLess(mean[0.2], mean[0.5])
        self.assertLess(mean[0.5], mean[0.8])

    def test_depth_layers(self):
        F = self.F
        g = Graph(["A01", "A05", "A06", F], [("A01", "A05"), ("A01", "A06"), ("A05", F), ("A06", F)])
        layers, depth = depth_layers(g, key=lambda v: self.lib.order[v])
        self.assertEqual(layers, [["A01"], ["A05", "A06"], [F]])


if __name__ == "__main__":
    unittest.main()
