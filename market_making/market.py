"""Shared market rules. Inventory index i represents q = i - limit."""

from dataclasses import dataclass
from itertools import product
from math import isfinite

import numpy as np

LOW, HIGH = 0, 1
REGIME = np.array([[0.95, 0.05], [0.15, 0.85]])
MOVES = np.arange(-2, 3)
BASE = np.array([[0, .2, .6, .2, 0], [.2, .2, .2, .2, .2]])
VARIANCE = BASE @ (MOVES ** 2)
MEAN_ABS = BASE @ abs(MOVES)

# Zero is an inactive side, never a quote at the reference price.
ACTIONS = tuple(product(range(6), repeat=2))
BID, ASK = np.array(ACTIONS).T


@dataclass(frozen=True)
class Market:
    horizon: int = 100
    limit: int = 10
    arrival: float = 0.8
    fill_scale: float = 0.8
    decay: float = 0.5
    fee: float = 0.1
    close_cost: float = 1.0
    risk: float = 0.01
    alpha: float = 0.0

    def __post_init__(self):
        for x in (self.limit, self.horizon):
            if type(x) is not int or x < 1:
                raise ValueError("limit and horizon must be positive integers")
        for x in (self.arrival, self.fill_scale, self.alpha):
            if not 0 <= x <= 1:
                raise ValueError("arrival, fill_scale and alpha must be in [0, 1]")
        for x in (self.decay, self.fee, self.close_cost, self.risk):
            if not isfinite(x) or x < 0:
                raise ValueError("decay, fees and penalties must be finite and nonnegative")

    @property
    def inventory(self):
        return np.arange(-self.limit, self.limit + 1)

    @property
    def legal(self):
        """Mask indexed by inventory index and action ID."""
        q = self.inventory[:, None]
        return ((q < self.limit) | (BID == 0)) & ((q > -self.limit) | (ASK == 0))

    def fill(self, distance):
        """Conditional on an incoming order on this side."""
        return np.where(distance == 0, 0.0, self.fill_scale * np.exp(-self.decay * distance))

    def move_law(self, z, order):
        """Order +1 is an incoming buyer, -1 a seller and 0 no order."""
        return BASE[z] * (1 + self.alpha * np.asarray(order)[..., None] * np.sign(MOVES))


def events(market: Market, q: int, z: int, action: int):
    """Enumerate (probability, next q, next regime, move, net P&L, reward).

    This readable reference uses the cash ledger at a starting mark of zero.
    The terminal close is handled by the caller.
    """
    if not -market.limit <= q <= market.limit or z not in (LOW, HIGH):
        raise ValueError("unknown state")
    if not 0 <= action < len(ACTIONS) or not market.legal[q + market.limit, action]:
        raise ValueError("inadmissible action")
    bid, ask = ACTIONS[action]
    side = market.arrival / 2
    for order, distance, p_order in [(-1, bid, side), (0, 0, 1 - 2*side), (1, ask, side)]:
        p = float(market.fill(distance))
        for filled, p_fill in enumerate((1 - p, p)):
            q_next = q - order * filled
            cash = filled * (distance - market.fee)
            for move, p_move in zip(MOVES, market.move_law(z, order)):
                pnl = cash + q_next * move
                reward = pnl - market.risk * VARIANCE[z] * q_next**2
                for new_z, p_z in enumerate(REGIME[z]):
                    prob = p_order * p_fill * p_move * p_z
                    if prob:
                        yield prob, q_next, new_z, move, pnl, reward
