"""Unit tests for inet-vm: rewrite rules, Strong Confluence, N-Queens, and Spatial Mesh."""

import unittest

from engine import (
    InteractionNet,
    church_num,
    compile_lambda_to_net,
    read_church_num,
    simulate_spatial_mesh,
)
from experiments import build_fib_net, build_nqueens_net


class TestInteractionNets(unittest.TestCase):
    def test_annihilation_and_erasure(self):
        # (λx. x) applied to 42 -> 42 via CON ⋈ CON annihilation
        net = InteractionNet()
        lam = net.con()
        net.connect((lam, 1), (lam, 2))  # identity
        app = net.con()
        num = net.num(42)
        net.connect((lam, 0), (app, 0))
        net.connect((num, 0), (app, 1))
        net.connect((app, 2), net.root_port)
        stats = net.reduce("parallel")
        self.assertEqual(net.read_num(), 42)
        self.assertEqual(stats.annihilations, 1)

        # (λx. 7) applied to a big pair -> 7 via CON ⋈ CON + ERA ⋈ CON
        net2 = InteractionNet()
        k_lam = net2.con()
        e = net2.era()
        seven = net2.num(7)
        net2.connect((k_lam, 1), (e, 0))
        net2.connect((k_lam, 2), (seven, 0))
        garbage = net2.con()
        net2.connect((garbage, 1), (net2.num(1), 0))
        net2.connect((garbage, 2), (net2.num(2), 0))
        app2 = net2.con()
        net2.connect((k_lam, 0), (app2, 0))
        net2.connect((garbage, 0), (app2, 1))
        net2.connect((app2, 2), net2.root_port)
        stats2 = net2.reduce("parallel")
        self.assertEqual(net2.read_num(), 7)
        self.assertGreaterEqual(stats2.erasures, 3)

    def test_church_arithmetic_and_strong_confluence(self):
        # Test 2^3 = 8 and 3^2 = 9 across 20 random schedules + FIFO + LIFO + parallel
        for base, exp in [(2, 3), (3, 2)]:
            term = ("app", church_num(exp), church_num(base))
            base_net = compile_lambda_to_net(term)
            base_stats = base_net.reduce("parallel")
            base_sig = base_net.canonical_signature()
            self.assertEqual(read_church_num(base_net), base ** exp)

            for strat in ("fifo", "lifo"):
                g = compile_lambda_to_net(term)
                s = g.reduce(strat)
                self.assertEqual(s.interactions, base_stats.interactions)
                self.assertEqual(g.canonical_signature(), base_sig)

            for seed in range(20):
                g = compile_lambda_to_net(term)
                s = g.reduce("random", seed=seed)
                self.assertEqual(s.interactions, base_stats.interactions)
                self.assertEqual(g.canonical_signature(), base_sig)

    def test_parallel_fib_strong_confluence(self):
        g_par = build_fib_net(10)
        s_par = g_par.reduce("parallel")
        self.assertEqual(g_par.read_num(), 55)
        self.assertGreater(s_par.interactions / s_par.parallel_steps, 5.0)

        for seed in range(10):
            g_rnd = build_fib_net(10)
            s_rnd = g_rnd.reduce("random", seed=seed)
            self.assertEqual(g_rnd.read_num(), 55)
            self.assertEqual(s_rnd.interactions, s_par.interactions)

    def test_nqueens_exact_counts_and_implicit_parallelism(self):
        for n, expected in [(4, 2), (5, 10)]:
            g = build_nqueens_net(n)
            s = g.reduce("parallel")
            self.assertEqual(g.read_num(), expected)
            # Verify FIFO gives exact same answer and exact same interaction count
            g2 = build_nqueens_net(n)
            s2 = g2.reduce("fifo")
            self.assertEqual(g2.read_num(), expected)
            self.assertEqual(s2.interactions, s.interactions)

    def test_spatial_work_stealing_mesh_exactness_and_speedup(self):
        g1 = build_nqueens_net(5)
        m1 = simulate_spatial_mesh(g1, rows=1, cols=1, steal_latency=1)
        self.assertEqual(g1.read_num(), 10)
        self.assertEqual(m1.total_steals, 0)

        g4 = build_nqueens_net(5)
        m4 = simulate_spatial_mesh(g4, rows=2, cols=2, steal_latency=1)
        self.assertEqual(g4.read_num(), 10)
        self.assertEqual(m4.total_interactions, m1.total_interactions)
        self.assertGreater(m4.speedup, 2.5)
        self.assertGreater(m4.total_steals, 0)

        g16 = build_nqueens_net(5)
        m16 = simulate_spatial_mesh(g16, rows=4, cols=4, steal_latency=1)
        self.assertEqual(g16.read_num(), 10)
        self.assertEqual(m16.total_interactions, m1.total_interactions)
        self.assertGreater(m16.speedup, m4.speedup)


if __name__ == "__main__":
    unittest.main()
