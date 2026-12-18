import unittest

import numpy as np

from market_making.experiment import run
from market_making.learning import train
from market_making.market import ACTIONS, Market
from market_making.report import adjusted_skew, advantages, compare, heuristic, score, summarize
from market_making.solver import evaluate, solve


class ExperimentTests(unittest.TestCase):
    def test_checkpoints_are_independent_snapshots(self):
        m = Market(horizon=5, limit=2)
        snapshots, times = run(m, 11, (1, 5, 12))
        self.assertTrue(np.all(np.diff(times) >= 0))
        for policy, k in zip(snapshots, (1, 5, 12)):
            expected = train(m, k, 11).argmax(axis=-1)
            np.testing.assert_array_equal(policy, expected)

    def test_heuristics_and_state_attribution(self):
        m = Market(horizon=6, limit=2, alpha=.7)
        optimum = solve(m)
        skew = heuristic(m, True)
        self.assertEqual([ACTIONS[a] for a in skew[0, :, 0]],
                         [(1, 0), (1, 3), (2, 2), (3, 1), (0, 1)])
        for policy in (skew, heuristic(m, False), optimum.policy):
            ev = evaluate(m, policy)
            np.testing.assert_allclose(ev.occupancy.sum(axis=(1, 2)), 1)
            self.assertEqual(ev.occupancy[0, m.limit, 0], 1)
            costs = advantages(optimum, policy)
            self.assertGreaterEqual(costs.min(), 0.)
            self.assertAlmostEqual((costs * ev.occupancy).sum(),
                                   optimum.values[0, m.limit, 0] - ev.objective)

    def test_adjusted_skew_changes_only_unit_inventory(self):
        m = Market(horizon=3, limit=3)
        policy = adjusted_skew(m)
        same = abs(m.inventory) != 1
        np.testing.assert_array_equal(policy[:, same], heuristic(m, True)[:, same])
        self.assertTrue((policy[:, m.limit + 1] == ACTIONS.index((3, 2))).all())
        self.assertTrue((policy[:, m.limit - 1] == ACTIONS.index((2, 3))).all())

    def test_adjusted_skew_respects_unit_limit(self):
        m = Market(horizon=3, limit=1)
        policy = adjusted_skew(m)
        self.assertEqual([ACTIONS[a] for a in policy[0, :, 0]], [(2, 0), (2, 2), (0, 2)])
        evaluate(m, policy)  # validates every action, including unvisited states

    def test_adjusted_skew_scores(self):
        for alpha, expected in [(0., 39.3737063105), (1., 26.3670159241)]:
            m = Market(alpha=alpha)
            self.assertAlmostEqual(evaluate(m, adjusted_skew(m)).objective, expected)

    def test_tied_quotes_receive_full_credit(self):
        m = Market(arrival=0, horizon=3)
        policy = heuristic(m, False)
        optimum = solve(m)
        self.assertFalse(np.array_equal(optimum.policy, policy))
        row = score(m, optimum, policy, "fixed")
        self.assertAlmostEqual(row["optimal_action_share"], 1.)
        self.assertEqual(row["gap"], 0.)

    def test_frozen_policy_is_evaluated_in_changed_market(self):
        m = Market()
        baseline = solve(m).policy
        stress = solve(Market(alpha=1)).policy
        policies = np.array([baseline, stress])[:, None, None, ...]
        data = dict(alphas=[0., 1.], seeds=[42], sweeps=[16],
                    policies=policies, seconds=np.zeros((2, 1, 1)))
        rows = list(compare(data))
        self.assertEqual(len(rows), 14)
        self.assertEqual([r["test_alpha"] for r in rows if r["method"] == "adjusted_skew"],
                         [0., 1.])
        by_method = {r["method"]: r for r in rows if r["test_alpha"] == 1}
        self.assertEqual(by_method["q"]["gap"], 0)
        self.assertAlmostEqual(by_method["frozen_q"]["gap"], by_method["frozen_dp"]["gap"])
        self.assertGreater(by_method["frozen_q"]["gap"], 0)
        self.assertEqual(by_method["q"]["updates"], 139200 * 16)
        raw = by_method["frozen_q"]
        sample = [dict(raw, seed=j, gap=g) for j, g in enumerate((3., 1., 9.))]
        self.assertEqual(next(summarize(sample))["median_gap"], 3.)
