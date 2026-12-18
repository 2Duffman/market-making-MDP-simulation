import unittest
from dataclasses import replace
from math import exp

import numpy as np

from market_making.market import ACTIONS, BASE, MEAN_ABS, MOVES, Market, events
from market_making.solver import evaluate, solve


class MarketTests(unittest.TestCase):
    def test_invalid_parameters(self):
        for args in (dict(horizon=0), dict(alpha=1.1), dict(arrival=-.1),
                     dict(fee=float("nan")), dict(limit=1.2)):
            with self.assertRaises(ValueError):
                Market(**args)

    def test_move_marginals(self):
        for alpha in (0, .35, 1):
            m = Market(alpha=alpha)
            for z in range(2):
                laws = np.array([m.move_law(z, u) for u in (-1, 0, 1)])
                self.assertTrue((laws >= 0).all())
                np.testing.assert_allclose(laws.sum(axis=1), 1)
                np.testing.assert_allclose([.4, .2, .4] @ laws, BASE[z])
                np.testing.assert_allclose(laws @ MOVES, alpha * MEAN_ABS[z]
                                           * np.array([-1, 0, 1]), atol=1e-14)

    def test_ledger_and_inventory_boundaries(self):
        m = Market()
        self.assertEqual(m.legal.sum() * 2 * m.horizon, 139200)
        bid = ACTIONS.index((2, 0))
        ask = ACTIONS.index((0, 2))
        for q, action in [(m.limit, bid), (-m.limit, ask)]:
            with self.assertRaises(ValueError):
                list(events(m, q, 0, action))
        outcomes = list(events(m, 0, 0, bid))
        self.assertAlmostEqual(sum(e[0] for e in outcomes if e[1] == 1), .32 / exp(1))
        _, _, _, _, pnl, reward = next(e for e in outcomes if e[1] == 1 and e[3] == -1)
        self.assertAlmostEqual(pnl, .9)
        self.assertAlmostEqual(reward, .896)

    def test_final_step(self):
        for alpha, distance, expected in [(0, 3, [.270755, .268470]),
                                           (1, 4, [.216190, .145512])]:
            result = solve(Market(horizon=1, limit=1, alpha=alpha))
            np.testing.assert_allclose(result.values[0, 1], expected, atol=5e-7)
            self.assertTrue((result.policy[0, 1] == ACTIONS.index((distance, distance))).all())

    def test_two_step_exhaustive_event_tree(self):
        # Independently evaluate all final choices, then every possible first
        # action with its best continuation for each observed successor.
        m = Market(limit=1, horizon=2, alpha=.65)
        result = solve(m)
        future = {(q, z): -abs(q) * m.close_cost for q in m.inventory for z in range(2)}
        for t in (1, 0):
            best = {}
            for q, z in future:
                values = []
                for action in np.flatnonzero(m.legal[q + m.limit]):
                    outcomes = list(events(m, q, z, action))
                    self.assertAlmostEqual(sum(e[0] for e in outcomes), 1)
                    self.assertTrue(all(abs(e[1]) <= m.limit for e in outcomes))
                    score = sum(p * (r + future[new_q, new_z])
                                for p, new_q, new_z, _, _, r in outcomes)
                    self.assertAlmostEqual(result.action_values[t, q + m.limit, z, action], score)
                    values.append(score)
                best[q, z] = max(values)
                self.assertAlmostEqual(result.values[t, q + m.limit, z], best[q, z])
            future = best

    def test_symmetry_including_ties(self):
        m = Market(horizon=5, limit=3, alpha=.5)
        result = solve(m)
        np.testing.assert_allclose(result.values, result.values[:, ::-1])
        mirror = [ACTIONS.index((ask, bid)) for bid, ask in ACTIONS]
        scores = result.action_values
        np.testing.assert_allclose(scores, scores[:, ::-1, :, mirror], atol=1e-12)

    def test_forward_evaluation_and_model_error(self):
        m = Market()
        optimal = solve(m)
        base = evaluate(m, optimal.policy)
        self.assertAlmostEqual(base.objective, optimal.values[0, m.limit, 0])
        self.assertAlmostEqual(base.terminal_inventory_mass.sum(), 1)
        for alpha in (0, .4, 1):
            actual = replace(m, alpha=alpha)
            frozen = evaluate(actual, optimal.policy)
            expected = base.objective - alpha * (base.fills @ MEAN_ABS)
            self.assertAlmostEqual(frozen.objective, expected)
            self.assertGreaterEqual(solve(actual).values[0, m.limit, 0] + 1e-10, frozen.objective)

    def test_no_trades_and_invalid_policy(self):
        m = Market(horizon=3, limit=1)
        policy = np.zeros((3, 3, 2), dtype=int)
        self.assertEqual(evaluate(m, policy).objective, 0)
        self.assertAlmostEqual(evaluate(m, policy, q0=-1).pnl, -m.close_cost)
        policy[-1, -1, 1] = ACTIONS.index((1, 0))
        with self.assertRaises(ValueError):
            evaluate(m, policy)
