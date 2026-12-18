"""Check the published DP solutions and score files against the reference model."""

import csv
from fractions import Fraction
from pathlib import Path
from statistics import median

import numpy as np

from .certificate import UNIT, certify, kernel
from .experiment import ARCHIVE
from .market import Market
from .rates import CONFIRMATION, OUTPUT
from .report import adjusted_skew, heuristic
from .solver import solve

RESULTS = Path("results")


def recorded(filename):
    with (RESULTS / filename).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check_number(value, interval):
    """Only the agreement check with displayed floats uses a tolerance."""
    lo, hi = interval
    x = Fraction(str(value)) * UNIT
    if not lo - UNIT // 10**10 <= x <= hi + UNIT // 10**10:
        raise ArithmeticError(f"score {value} disagrees with the independent calculation")


def audit():
    kernels = {i/4: kernel(i) for i in range(5)}
    solutions = {a: solve(Market(alpha=a)) for a in kernels}
    baseline = solutions[0].policy
    for alpha, solution in solutions.items():
        interval, margin = certify(kernels[alpha], solution.policy, optimal=True)
        check_number(solution.values[0, 10, 0], interval)
        print(f"alpha={alpha:.2f} optimum={interval[0]/UNIT:.12f} "
              f"minimum advantage={margin/UNIT:.8g} ticks")
        if alpha == 0:
            baseline_interval = interval

    # Match each CSV row to its original policy by labels, independently of row order.
    expected = {}
    with np.load(ARCHIVE) as data:
        policies = data["policies"]
        for i, a in enumerate(data["alphas"]):
            for name, policy in [("dp", solutions[a].policy), ("frozen_dp", baseline),
                                 ("fixed", heuristic(Market(), False)),
                                 ("skew", heuristic(Market(), True)),
                                 ("adjusted_skew", adjusted_skew(Market()))]:
                expected[name, a, None, None] = policy
            for j, seed in enumerate(data["seeds"]):
                for k, step in enumerate(data["sweeps"]):
                    expected["q", a, seed, step] = policies[i, j, k]
                expected["frozen_q", a, seed, data["sweeps"][-1]] = policies[0, j, -1]
    count = 0
    for row in recorded("scores.csv"):
        alpha = float(row["test_alpha"])
        policy = expected.pop((row["method"], alpha, int(row["seed"] or 0) or None,
                               int(row["sweeps"] or 0) or None))
        interval, _ = certify(kernels[alpha], policy)
        check_number(row["objective"], interval)
        count += 1
    if expected:
        raise ValueError("missing market scores")

    confirmed = {}
    for path, filename in [(OUTPUT, "rate_scores.csv"), (CONFIRMATION, "confirmation_scores.csv")]:
        with np.load(path) as data:
            policies = data["policies"]
            expected = {(c, seed, step): policies[i, j, k]
                        for i, c in enumerate(data["scales"])
                        for j, seed in enumerate(data["seeds"])
                        for k, step in enumerate(data["sweeps"])}
        for row in recorded(filename):
            key = tuple(int(row[field]) for field in ("scale", "seed", "sweeps"))
            interval, _ = certify(kernels[0], expected.pop(key))
            check_number(row["objective"], interval)
            count += 1
            if path == CONFIRMATION and key[0] == 5 and key[2] == 8192:
                confirmed[key[1]] = interval
        if expected:
            raise ValueError(f"missing scores in {filename}")

    # Compare lower and upper bounds by integer cross multiplication.
    if set(confirmed) != set(range(101, 106)):
        raise ValueError("confirmation seeds must be 101 through 105")
    if any(100 * lo <= 99 * baseline_interval[1] for lo, _ in confirmed.values()):
        raise ArithmeticError("unable to certify the 99% threshold on all five saved policies")
    low = median([lo for lo, _ in confirmed.values()])
    high = median([hi for _, hi in confirmed.values()])
    if not (20000 * low > 19863 * baseline_interval[1]
            and 20000 * high < 19865 * baseline_interval[0]):
        raise ArithmeticError("median does not round to 99.32%")
    percent = 100 * low / baseline_interval[1]
    print(f"Checked {count} objective rows. Confirmed median {percent:.6f}%.")


if __name__ == "__main__":
    audit()
