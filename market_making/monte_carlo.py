"""Independent cash-ledger smoke check for the published synthetic market."""

import numpy as np

from .market import Market
from .rates import CONFIRMATION
from .solver import evaluate, solve


def simulate(policy, alpha, sessions=100_000, seed=2026):
    """Simulate executable prices, cash and final liquidation in milliticks."""
    rng = np.random.default_rng(seed)
    q = np.zeros(sessions, dtype=int)
    high = np.zeros_like(q)
    mark = np.full_like(q, 10_000)
    cash = np.zeros_like(q)
    penalty = np.zeros_like(q)
    for actions in policy:
        order, fill, size, sign, transition = rng.random((5, sessions))
        bid, ask = np.divmod(actions[q + 10, high].astype(int), 6)
        buy = (order < .4) & (bid > 0) & (fill < .8 * np.exp(-.5 * bid))
        sell = (order >= .6) & (ask > 0) & (fill < .8 * np.exp(-.5 * ask))
        cash -= buy * (1000 * (mark - bid) + 100)
        cash += sell * (1000 * (mark + ask) - 100)
        q += buy
        q -= sell
        if np.any(abs(q) > 10):
            raise ArithmeticError("inventory limit breached")
        penalty += np.where(high, 20, 4) * q**2
        # Magnitude and sign are sampled separately, unlike the training code.
        magnitude = np.where(high, (size < .8).astype(int) + (size < .4), size < .4)
        direction = np.where(order < .4, -1, np.where(order >= .6, 1, 0))
        mark += magnitude * np.where(sign < (1 + alpha * direction) / 2, 1, -1)
        high = (transition < np.where(high, .85, .05)).astype(int)
    cash += 1000 * (mark * q - abs(q))
    return (cash - penalty) / 1000


def describe(name, expected, sample):
    mean = sample.mean()
    radius = 1.96 * sample.std(ddof=1) / np.sqrt(len(sample))
    print(f"{name} ({len(sample):,}): expected={expected:.5f} simulated={mean:.5f} "
          f"95% interval=[{mean-radius:.5f}, {mean+radius:.5f}]")


def main():
    stress = solve(Market(alpha=1)).policy
    with np.load(CONFIRMATION) as data:
        learner = data["policies"][0, list(data["seeds"]).index(105), -1]
    for name, a, policy in [("Baseline DP", 0, solve(Market()).policy),
                            ("Stress DP", 1, stress),
                            ("Baseline Q, seed 105", 0, learner)]:
        expected = evaluate(Market(alpha=a), policy).objective
        describe(name, expected, simulate(policy, a))
    # Separate follow-up after the initial stress interval missed its target.
    extra = np.concatenate([simulate(stress, 1, seed=s) for s in range(2027, 2037)])
    describe("Stress DP follow-up", evaluate(Market(alpha=1), stress).objective, extra)


if __name__ == "__main__":
    main()
