import unittest

import numpy as np

from market_making.learning import compact_run, train
from market_making.market import Market
from market_making.rate_report import compare_rates, diagnose
from market_making.report import heuristic
from market_making.solver import evaluate, solve


class RateTests(unittest.TestCase):
    def test_compact_actions_maximize_full_table_even_with_ties(self):
        for c in (1, 5, 10, 20, 40):
            for alpha in (0., .7):
                m = Market(limit=2, horizon=5, alpha=alpha)
                steps = (1, 4, 17, 100)
                policies = compact_run(m, 3, steps, c)

                def check(k, q):
                    if k in steps:
                        action = policies[steps.index(k)]
                        selected = np.take_along_axis(q, action[..., None], axis=-1)[..., 0]
                        np.testing.assert_allclose(selected, q.max(axis=-1), rtol=0, atol=1e-10)

                train(m, steps[-1], 3, rate_scale=c, on_sweep=check)

    def test_invalid_rate(self):
        for c in (0, -1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                train(Market(), 1, 1, rate_scale=c)
            with self.assertRaises(ValueError):
                compact_run(Market(), 1, (1,), c)

    def test_diagnosis_and_flat_intervention(self):
        m = Market(limit=3, horizon=12)
        optimum = solve(m)
        skew = heuristic(m, True)
        policy = skew.copy()
        policy[:, m.limit, :] = 0  # stay flat forever
        result = diagnose(m, optimum, skew, policy)
        self.assertAlmostEqual(result["objective"], 0)
        self.assertAlmostEqual(result["flat_loss"], result["gap"])
        self.assertAlmostEqual(result["flat_swap_gain"], evaluate(m, skew).objective)

    def test_counts_use_individual_scores(self):
        m = Market()
        best = solve(m).policy
        skew = heuristic(m, True)
        data = dict(scales=[5], seeds=[1, 2, 3], sweeps=[8],
                    policies=np.stack([best, skew, np.zeros_like(best)])[None, :, None])
        rows, summary, rule = compare_rates(data)
        self.assertEqual(len(rows), 3)
        self.assertEqual(summary[0]["beat_skew"], 1)
        self.assertEqual(summary[0]["reach_95"], 2)
        self.assertEqual(summary[0]["reach_99"], 1)
        self.assertAlmostEqual(summary[0]["median_objective"], rule["objective"])
