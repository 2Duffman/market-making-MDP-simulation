import unittest

import numpy as np

from market_making.certificate import UNIT, certify, kernel
from market_making.experiment import run
from market_making.learning import compact_run, train
from market_making.market import Market
from market_making.monte_carlo import simulate
from market_making.solver import solve


class VerificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = kernel(0)
        cls.policy = solve(Market()).policy

    def test_strict_optimum_and_rejection_of_wrong_decision(self):
        (lo, hi), margin = certify(self.rows, self.policy, optimal=True)
        self.assertGreater(margin, 0)
        self.assertLess(hi - lo, UNIT // 10**15)
        self.assertLess(39552 * UNIT, 1000 * lo)
        self.assertLess(1000 * hi, 39553 * UNIT)
        bad = self.policy.copy()
        bad[-1, 10, 0] = 0  # withdraw both quotes when flat at the last decision
        with self.assertRaises(ArithmeticError):
            certify(self.rows, bad, optimal=True)
        bad[-1, -1, 0] = 6  # buy at the long limit
        with self.assertRaises(ValueError):
            certify(self.rows, bad)

    def test_mass_bounds_and_absence_of_trading(self):
        self.assertEqual(sum(map(len, self.rows)), 1392)
        for row in self.rows:
            for branches in row.values():
                self.assertLessEqual(sum(b[0] for b in branches), UNIT)
                self.assertGreaterEqual(sum(b[1] for b in branches), UNIT)
        hold = np.zeros_like(self.policy)
        self.assertEqual(certify(self.rows, hold)[0], (0, 0))
        self.assertTrue((simulate(hold, 1, sessions=50) == 0).all())

    def test_checkpoint_validation(self):
        m = Market(limit=1, horizon=1)
        for invalid in [(), (2, 1), (0,), (-1, 4), (1, 1), (1.5,), (True,)]:
            with self.assertRaises(ValueError):
                run(m, 1, invalid)
            with self.assertRaises(ValueError):
                compact_run(m, 1, invalid, 5)

    def test_rate_rounding_preserves_masks(self):
        m = Market(limit=1, horizon=3)
        with np.errstate(invalid="raise"):
            policy = compact_run(m, 42, (4,), 1e18)[0]
            table = train(m, 4, 42, rate_scale=1e18)
        chosen = np.take_along_axis(table, policy[..., None], axis=-1)[..., 0]
        np.testing.assert_allclose(chosen, table.max(axis=-1), atol=1e-10, rtol=0)
