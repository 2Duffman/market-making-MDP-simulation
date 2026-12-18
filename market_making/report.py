"""Score checkpoint policies exactly. Run from the repository root."""

import csv
from pathlib import Path
from statistics import median

import numpy as np

from .experiment import ARCHIVE
from .market import ACTIONS, Market
from .solver import evaluate, solve


def heuristic(m: Market, skew: bool) -> np.ndarray:
    """Start two ticks away. Optionally favor reducing nonzero inventory."""
    actions = []
    for q in m.inventory:
        offset = int(np.sign(q)) if skew else 0
        bid = 0 if q == m.limit else 2 + offset
        ask = 0 if q == -m.limit else 2 - offset
        actions.append(ACTIONS.index((bid, ask)))
    return np.broadcast_to(np.array(actions)[None, :, None], (m.horizon, len(actions), 2))


def adjusted_skew(m: Market) -> np.ndarray:
    """At inventory +/-1, quote two ticks away on the side that reduces inventory."""
    policy = heuristic(m, True).copy()
    # If the limit is one, the side that adds inventory must still be off.
    outer = 0 if m.limit == 1 else 3
    policy[:, m.limit + 1, :] = ACTIONS.index((outer, 2))
    policy[:, m.limit - 1, :] = ACTIONS.index((2, outer))
    return policy


def advantages(optimum, policy):
    """Opportunity cost of each chosen action assuming optimal play thereafter."""
    chosen = np.take_along_axis(optimum.action_values, policy[..., None], axis=-1)[..., 0]
    loss = optimum.values[:-1] - chosen
    return np.where(abs(loss) <= 1e-10, 0., loss)


def score(m, optimum, policy, method, source=None, seed=None, sweeps=None, seconds=None):
    ev = evaluate(m, policy)
    loss = advantages(optimum, policy)
    gap = optimum.values[0, m.limit, 0] - ev.objective
    # Telescoping Bellman residuals must recover the full objective gap.
    if not np.isclose((ev.occupancy * loss).sum(), gap, atol=1e-8, rtol=0):
        raise ArithmeticError("State losses do not reconcile with the objective gap")
    return dict(method=method, train_alpha=source, test_alpha=m.alpha, seed=seed,
                sweeps=sweeps, updates=sweeps * 2 * m.horizon * m.legal.sum() if sweeps else None,
                training_seconds=seconds, net_pnl=ev.pnl, objective=ev.objective,
                gap=0. if abs(gap) < 1e-10 else gap,
                optimal_action_share=(ev.occupancy * (loss == 0)).sum() / m.horizon)


def compare(data):
    alphas, seeds, steps = data["alphas"], data["seeds"], data["sweeps"]
    policies, times = data["policies"], data["seconds"]
    baseline = solve(Market()).policy
    for i, a in enumerate(alphas):
        m = Market(alpha=a)
        optimum = solve(m)
        yield score(m, optimum, optimum.policy, "dp", a)
        yield score(m, optimum, baseline, "frozen_dp", 0.)
        yield score(m, optimum, heuristic(m, False), "fixed")
        yield score(m, optimum, heuristic(m, True), "skew")
        yield score(m, optimum, adjusted_skew(m), "adjusted_skew")
        for j, seed in enumerate(seeds):
            for k, count in enumerate(steps):
                yield score(m, optimum, policies[i, j, k], "q", a, seed, count, times[i, j, k])
            yield score(m, optimum, policies[0, j, -1], "frozen_q", 0., seed,
                        steps[-1], times[0, j, -1])


def summarize(rows):
    groups = {}
    for row in rows:
        key = (row["method"], row["test_alpha"], row["sweeps"])
        groups.setdefault(key, []).append(row)
    for (method, alpha, sweeps), group in groups.items():
        gaps = [r["gap"] for r in group]
        summary = dict(method=method, test_alpha=alpha, sweeps=sweeps, runs=len(group),
                       updates_per_run=group[0]["updates"], min_gap=min(gaps), max_gap=max(gaps))
        for name in ("net_pnl", "objective", "gap", "optimal_action_share", "training_seconds"):
            values = [r[name] for r in group if r[name] is not None]
            summary["median_" + name] = median(values) if values else None
        yield summary


def write_csv(path: Path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def examples(data):
    """Find the largest single contribution to each baseline learner's gap."""
    m = Market()
    optimum = solve(m)
    for seed, policy in zip(data["seeds"], data["policies"][0, :, -1]):
        ev = evaluate(m, policy)
        loss = advantages(optimum, policy)
        contribution = ev.occupancy * loss
        state = np.unravel_index(contribution.argmax(), contribution.shape)
        t, i, z = state
        yield dict(seed=seed, step=t, inventory=i - m.limit, regime=("low", "high")[z],
                   learned_bid_ask=ACTIONS[policy[state]],
                   optimal_bid_ask=ACTIONS[optimum.policy[state]],
                   visit_probability=ev.occupancy[state], loss_if_visited=loss[state],
                   contribution=contribution[state])


def main():
    with np.load(ARCHIVE) as data:
        rows = list(compare(data))
        summary = list(summarize(rows))
        write_csv(ARCHIVE.with_name("scores.csv"), rows)
        write_csv(ARCHIVE.with_name("summary.csv"), summary)
        write_csv(ARCHIVE.with_name("examples.csv"), list(examples(data)))
        print(f"Checked {len(rows)} policies. Training wall time: {data['wall_seconds']:.1f}s")
        for r in summary:
            if r["sweeps"] in (None, data["sweeps"][-1]):
                print(f"{r['test_alpha']:.2f} {r['method']:10s} "
                      f"P&L {r['median_net_pnl']:6.3f} objective {r['median_objective']:6.3f} "
                      f"gap {r['median_gap']:6.3f} [{r['min_gap']:.3f}, {r['max_gap']:.3f}]")


if __name__ == "__main__":
    main()
