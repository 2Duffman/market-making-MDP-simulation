"""Tabular Q-learning with simulator resets and synchronous updates."""

import numpy as np

from .market import ACTIONS, ASK, BID, MOVES, REGIME, VARIANCE, Market


def validate_checkpoints(checkpoints):
    steps = tuple(checkpoints)
    if (not steps or any(isinstance(k, bool) or not isinstance(k, (int, np.integer))
                         or k < 1 for k in steps)
            or any(a >= b for a, b in zip(steps, steps[1:]))):
        raise ValueError("checkpoints must be strictly increasing positive integers")
    return tuple(map(int, steps))


def sample_steps(m: Market, rng: np.random.Generator, *, bids=BID, asks=ASK):
    """Sample a transition for every state and action, including terminal close.

    Reuse a shock across inventories and quotes at the same time and regime.
    Only the entries for legal actions are used. No solver values enter training.
    """
    shape = (m.horizon, 1, 2, 1)
    z = np.arange(2)[None, None, :, None]
    order_draw, fill_draw, move_draw, regime_draw = rng.random((4, *shape))
    u = np.where(order_draw < m.arrival / 2, -1, np.where(order_draw < m.arrival, 1, 0))
    distance = np.where(u < 0, bids, np.where(u > 0, asks, 0))
    filled = fill_draw < m.fill(distance)
    move_cdf = m.move_law(z, u).cumsum(axis=-1)
    move = MOVES[(move_draw[..., None] >= move_cdf[..., :-1]).sum(axis=-1)]
    next_z = (regime_draw >= REGIME[z, 0]).astype(int)
    next_q = m.inventory[None, :, None, None] - u * filled
    reward = (filled * (distance - m.fee) + next_q * move
              - m.risk * VARIANCE[z] * next_q**2)
    reward[-1] -= m.close_cost * abs(next_q[-1])
    return reward, next_q, next_z


def train(m: Market, sweeps: int, seed: int, *, on_sweep=None, rate_scale=20) -> np.ndarray:
    """Return learned Q values indexed by time, inventory, regime and action.

    A sweep samples each legal pair once, including rarely visited states.
    A diminishing step size gives more weight to later bootstrap targets.
    The optional callback receives (sweep, live Q table) after each update.
    """
    if (isinstance(sweeps, bool) or not isinstance(sweeps, (int, np.integer))
            or sweeps < 1 or not np.isfinite(rate_scale) or rate_scale <= 0):
        raise ValueError("sweeps and rate_scale must be positive")
    rng = np.random.default_rng(seed)
    q = np.zeros((m.horizon, len(m.inventory), 2, len(ACTIONS)))
    legal = m.legal[None, :, None, :]
    q = np.where(legal, q, -np.inf)
    t = np.arange(m.horizon)[:, None, None, None]
    for k in range(1, sweeps + 1):
        reward, next_q, next_z = sample_steps(m, rng)
        # Terminal closing cost is included in the last reward, so V_T = 0 here.
        v = np.concatenate((q.max(axis=-1), np.zeros((1, len(m.inventory), 2))))
        i = np.where(legal, next_q + m.limit, 0)
        target = reward + v[t + 1, i, next_z]
        rate = rate_scale / (rate_scale + (k - 1))
        np.copyto(q, (1 - rate) * np.where(legal, q, 0) + rate * target, where=legal)
        if on_sweep is not None:
            on_sweep(k, q)
    return q


def compact_run(m: Market, seed: int, checkpoints, rate_scale):
    """Same sampled updates as train, keeping only hold and one-sided actions.

    All actions share the same order, which can hit at most one side. Hence
    each sampled target for (b,a) equals target(b,0) + target(0,a) - target(0,0).
    Zero initialization and a common step size preserve this identity for Q.
    """
    checkpoints = validate_checkpoints(checkpoints)
    if not np.isfinite(rate_scale) or rate_scale <= 0:
        raise ValueError("rate_scale must be positive")
    rng = np.random.default_rng(seed)
    # Columns: bid 5..1, hold, ask 1..5. Reverse the bid slice for tie breaking.
    ids = np.flatnonzero((BID == 0) | (ASK == 0))
    ids = ids[np.argsort(ASK[ids] - BID[ids])]
    bids, asks = BID[ids], ASK[ids]
    legal = m.legal[None, :, None, ids]
    q = np.zeros((m.horizon, len(m.inventory), 2, len(ids)))
    q[:] = np.where(legal, 0., -np.inf)
    v = np.empty(q.shape[:-1])
    t = np.arange(m.horizon - 1)[:, None, None, None]
    saved = []
    for k in range(1, checkpoints[-1] + 1):
        target, next_q, next_z = sample_steps(m, rng, bids=bids, asks=asks)
        v[:] = q[..., :6].max(axis=-1) + q[..., 5:].max(axis=-1) - q[..., 5]
        i = np.clip(next_q[:-1] + m.limit, 0, 2 * m.limit)
        target[:-1] += v[t + 1, i, next_z[:-1]]
        rate = rate_scale / (rate_scale + (k - 1))
        # A large scale can round the rate to one even after the first sweep.
        # Multiplying masked -inf entries by zero would introduce NaNs.
        if rate == 1:
            np.copyto(q, target, where=legal)
        else:
            q *= 1 - rate
            q += rate * target
        if k in checkpoints:
            bid = q[..., 5::-1].argmax(axis=-1)
            ask = q[..., 5:].argmax(axis=-1)
            saved.append((6 * bid + ask).astype(np.uint8))
    return np.stack(saved)
