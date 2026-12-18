"""Independent, integer interval check of the five published 100-step markets.

Only the policy is supplied by the program under review. Prices, transition
laws, action encoding and costs below are transcribed from the specification.
All bounds use Python integers in units of 10^-22 ticks, rounded outwards.
"""

from fractions import Fraction
from math import ceil, floor

UNIT = 10**22
STATES = [(q, z) for q in range(-10, 11) for z in range(2)]


def fill_bounds():
    """Bracket exp(-1/2) by odd/even alternating sums, then raise to d."""
    term = total = Fraction(1)
    for k in range(1, 21):
        term *= Fraction(-1, 2 * k)
        total += term
    low, high = total - term, total
    scale = Fraction(4, 5) * UNIT
    return [(0, 0)] + [(floor(scale * low**d), ceil(scale * high**d)) for d in range(1, 6)]


def kernel(level):
    """Enumerate incoming side and execution. Average the five price moves exactly.

    level is four times alpha. Each branch has probability bounds in units
    of 1/UNIT, the next inventory index and an exact conditional reward.
    """
    if type(level) is not int or level not in range(5):
        raise ValueError("level must be an integer from 0 to 4")
    fills = fill_bounds()
    rows = []
    for q, z in STATES:
        moves = range(-2, 3)
        base = (0, 1, 3, 1, 0) if z == 0 else (1, 1, 1, 1, 1)
        variance = sum(p * x*x for p, x in zip(base, moves)) * (UNIT // 5)
        row = {}
        for bid in range(1 if q == 10 else 6):
            for ask in range(1 if q == -10 else 6):
                branches = []
                for u, d, weight in ((-1, bid, 2), (0, 0, 1), (1, ask, 2)):
                    # Conditional price probabilities have denominator 20.
                    law = [p * (4 + level * u * ((x > 0) - (x < 0)))
                           for p, x in zip(base, moves)]
                    if min(law) < 0 or sum(law) != 20:
                        raise ArithmeticError("invalid conditional distribution")
                    move = sum(p * x for p, x in zip(law, moves)) * (UNIT // 20)
                    lo, hi = fills[d]
                    for n, (left, right) in enumerate(((UNIT - hi, UNIT - lo), (lo, hi))):
                        if right == 0:
                            continue
                        new = q - u * n
                        if not -10 <= new <= 10 or not 0 <= left <= right <= UNIT:
                            raise ArithmeticError("invalid execution branch")
                        # Start at a nonzero mark. Buy at the bid or sell at the ask.
                        cash = n * (u * (10000 + u*d) * UNIT - UNIT // 10)
                        wealth = cash + new * (10000 * UNIT + move) - q * 10000 * UNIT
                        reward = wealth - variance * new**2 // 100
                        branches.append((weight * left // 5, -(-weight * right // 5),
                                         new + 10, reward))
                row[6 * bid + ask] = branches
        rows.append(row)
    return rows


def _bound(branches, future):
    lower = upper = 0
    for p, P, i, reward in branches:
        a, b = future[i]
        a += reward
        b += reward
        # The probability is nonnegative, but the payoff may change sign.
        lower += (p if a >= 0 else P) * a
        upper += (P if b >= 0 else p) * b
    return lower // UNIT, -(-upper // UNIT)


def certify(rows, policy, *, optimal=False):
    """Return starting value bounds and, optionally, the least strict margin.

    Reject if the chosen action cannot be separated from every competitor.
    No tie-breaking rule or numerical tolerance is used to prove dominance.
    """
    if policy.shape != (100, 21, 2) or policy.dtype.kind not in "iu":
        raise ValueError("expected integer action IDs of shape (100, 21, 2)")
    choices = policy.reshape(100, 42).tolist()
    values = [(-abs(q) * UNIT,) * 2 for q, _ in STATES]
    margin = None
    for t in reversed(range(100)):
        # Average over the next regime using rows (19,1)/20 and (3,17)/20.
        future = []
        for l, h in ((19, 1), (3, 17)):
            future.append([((l * a + h * c) // 20, -(-(l * b + h * d) // 20))
                           for (a, b), (c, d) in zip(values[::2], values[1::2])])
        values = []
        for j, (row, selected) in enumerate(zip(rows, choices[t])):
            if selected not in row:
                raise ValueError(f"illegal action {selected} at t={t}, state={STATES[j]}")
            continuation = future[j % 2]
            interval = _bound(row[selected], continuation)
            if optimal:
                other = max(_bound(branches, continuation)[1]
                            for action, branches in row.items() if action != selected)
                gap = interval[0] - other
                if gap <= 0:
                    raise ArithmeticError(f"optimality unproved at t={t}, state={STATES[j]}")
                margin = gap if margin is None else min(margin, gap)
            values.append(interval)
    return values[STATES.index((0, 0))], margin
