"""Exact control and policy evaluation. Arrays use [time, inventory index, regime]."""

from dataclasses import dataclass

import numpy as np

from .market import ACTIONS, ASK, BID, LOW, MEAN_ABS, REGIME, VARIANCE, Market


@dataclass
class Solution:
    values: np.ndarray
    action_values: np.ndarray
    policy: np.ndarray


@dataclass
class Evaluation:
    pnl: float
    risk_charge: float
    fills: np.ndarray  # expected count in each regime
    terminal_inventory_mass: np.ndarray
    occupancy: np.ndarray  # probability of each state just before quoting

    @property
    def objective(self):
        return self.pnl - self.risk_charge


def solve(m: Market) -> Solution:
    """Backward induction, integrating out the price move analytically."""
    q = m.inventory[:, None, None]
    buy = m.arrival / 2 * m.fill(BID)
    sell = m.arrival / 2 * m.fill(ASK)
    # E[q' D] = -alpha * E[abs(D) | z] * P(fill).
    cost = m.fee + m.alpha * MEAN_ABS[:, None]
    expected_square = q**2 + (2*q + 1)*buy + (1 - 2*q)*sell
    reward = (buy * (BID - cost) + sell * (ASK - cost)
              - m.risk * VARIANCE[:, None] * expected_square)
    reward = np.where(m.legal[:, None, :], reward, -np.inf)

    v = np.empty((m.horizon + 1, len(q), 2))
    scores = np.empty((m.horizon, len(q), 2, len(ACTIONS)))
    v[-1] = -m.close_cost * abs(m.inventory[:, None])
    for t in reversed(range(m.horizon)):
        # Boundary-crossing actions are masked. Pad only for aligned array slices.
        future = np.pad(v[t + 1] @ REGIME.T, ((1, 1), (0, 0)))[:, :, None]
        scores[t] = (reward + buy * future[2:] + sell * future[:-2]
                     + (1 - buy - sell) * future[1:-1])
        v[t] = scores[t].max(axis=-1)
    return Solution(v, scores, scores.argmax(axis=-1))


def evaluate(m: Market, policy: np.ndarray, q0: int = 0, z0: int = LOW) -> Evaluation:
    """Propagate probability mass forward under a frozen deterministic policy."""
    n = len(m.inventory)
    if not -m.limit <= q0 <= m.limit or z0 not in (0, 1):
        raise ValueError("invalid initial state")
    if policy.shape != (m.horizon, n, 2) or not np.issubdtype(policy.dtype, np.integer):
        raise ValueError("policy must contain one integer action ID per decision state")
    if np.any((policy < 0) | (policy >= len(ACTIONS))):
        raise ValueError("invalid action ID")
    if not m.legal[np.arange(n)[:, None], policy].all():
        raise ValueError("policy violates the inventory limit")

    mass = np.zeros((n, 2))
    mass[q0 + m.limit, z0] = 1.0
    pnl = risk_charge = 0.0
    fills = np.zeros(2)
    occupancy = np.empty(policy.shape)
    for t, actions in enumerate(policy):
        occupancy[t] = mass
        bid, ask = BID[actions], ASK[actions]
        bought = mass * (m.arrival / 2) * m.fill(bid)
        sold = mass * (m.arrival / 2) * m.fill(ask)
        filled = bought + sold
        fills += filled.sum(axis=0)
        pnl += (bought * bid + sold * ask - filled * (m.fee + m.alpha * MEAN_ABS)).sum()
        # Positions change before the exposure charge and the regime transition.
        after = mass - filled
        after[1:] += bought[:-1]
        after[:-1] += sold[1:]
        risk_charge += m.risk * (after * m.inventory[:, None]**2 * VARIANCE).sum()
        mass = after @ REGIME
    terminal = mass.sum(axis=1)
    pnl -= m.close_cost * (terminal @ abs(m.inventory))
    return Evaluation(float(pnl), float(risk_charge), fills, terminal, occupancy)
