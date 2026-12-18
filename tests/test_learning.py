import unittest

import numpy as np

from market_making.learning import sample_steps, train
from market_making.market import ACTIONS, Market
from market_making.solver import evaluate, solve


class LearningTests(unittest.TestCase):
    def test_reproducibility_and_mask(self):
        m = Market(horizon=7, limit=2, alpha=.7)
        q = train(m, sweeps=12, seed=7)
        np.testing.assert_array_equal(q, train(m, sweeps=12, seed=7))
        legal = np.broadcast_to(m.legal[None, :, None, :], q.shape)
        self.assertTrue(np.isfinite(q[legal]).all())
        self.assertTrue(np.isneginf(q[~legal]).all())
        score = evaluate(m, q.argmax(axis=-1)).objective
        self.assertLessEqual(score, solve(m).values[0, m.limit, 0] + 1e-10)

    def test_last_reward_and_bootstrap(self):
        class Draws:
            def random(self, shape):
                # Incoming sell, filled, zero move, low regime next.
                return np.broadcast_to(np.array([.1, .01, .5, .01])[:, None, None, None, None],
                                       shape)

        m = Market(horizon=2, limit=1)
        reward, inventory, regime = sample_steps(m, Draws())
        b = ACTIONS.index((2, 0))
        self.assertTrue((inventory[:, 1, 0, b] == 1).all())
        self.assertTrue((regime == 0).all())
        np.testing.assert_allclose(reward[:, 1, 0, b], [1.896, .896])
        # Every legal action has the same outcome with no arrivals.
        quiet = Market(horizon=2, limit=1, arrival=0, risk=0)
        rng = np.random.default_rng(99)
        r1, _, _ = sample_steps(quiet, rng)
        r2, _, z2 = sample_steps(quiet, rng)
        learned = train(quiet, sweeps=2, seed=99)
        target = r2[0, 2, 0, 0] + r1[1, 2, z2[0, 0, 0, 0], 0]
        self.assertAlmostEqual(learned[0, 2, 0, 0], (r1[0, 2, 0, 0] + 20 * target) / 21)

    def test_one_step_learning(self):
        # With certain execution given arrival and no costs, both sides
        # should learn to quote the largest distance from flat.
        m = Market(horizon=1, limit=1, arrival=1, fill_scale=1, decay=0,
                   fee=0, risk=0, close_cost=0)
        q = train(m, sweeps=100, seed=17)
        self.assertTrue((q[0, 1].argmax(axis=-1) == ACTIONS.index((5, 5))).all())
