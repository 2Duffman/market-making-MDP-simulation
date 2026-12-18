"""Score baseline learning schedules and attribute errors to inventory bands."""

from statistics import median

import numpy as np

from .market import Market
from .rates import CONFIRMATION, OUTPUT
from .report import advantages, heuristic, write_csv
from .solver import evaluate, solve


def diagnose(m, optimum, skew, policy):
    """Compare the policy to DP and swap only the flat-state quotes as a check."""
    ev = evaluate(m, policy)
    cost = advantages(optimum, policy)
    contribution = ev.occupancy * cost
    gap = optimum.values[0, m.limit, 0] - ev.objective
    # Group by absolute inventory before each quote. The bands partition the gap.
    bands = np.minimum(abs(m.inventory), 3)
    losses = np.bincount(bands, weights=contribution.sum(axis=(0, 2)), minlength=4)
    if not np.isclose(losses.sum(), gap, atol=1e-8, rtol=0):
        raise ArithmeticError("Inventory bands do not explain the gap")
    hybrid = np.where((m.inventory == 0)[None, :, None], skew, policy)
    return dict(objective=ev.objective, gap=gap, net_pnl=ev.pnl, risk_charge=ev.risk_charge,
                flat_loss=losses[0], one_loss=losses[1], two_loss=losses[2],
                three_plus_loss=losses[3],
                optimal_action_share=(ev.occupancy * (cost == 0)).sum() / m.horizon,
                flat_swap_gain=evaluate(m, hybrid).objective - ev.objective)


def compare_rates(data):
    m = Market()
    optimum = solve(m)
    best = optimum.values[0, m.limit, 0]
    skew = heuristic(m, True)
    rule = diagnose(m, optimum, skew, skew)
    policies = data["policies"]
    rows, summary = [], []
    for i, c in enumerate(data["scales"]):
        for k, count in enumerate(data["sweeps"]):
            batch = []
            for j, seed in enumerate(data["seeds"]):
                metrics = diagnose(m, optimum, skew, policies[i, j, k])
                value = metrics["objective"]
                batch.append(dict(scale=c, sweeps=count, seed=seed, **metrics,
                                  share_of_optimum=value / best,
                                  lead_over_skew=value - rule["objective"]))
            rows.extend(batch)
            values = [r["objective"] for r in batch]
            summary.append(dict(scale=c, sweeps=count, runs=len(values),
                                median_objective=median(values), min_objective=min(values),
                                max_objective=max(values), median_gap=best - median(values),
                                median_share=median(values) / best,
                                beat_skew=sum(v > rule["objective"] for v in values),
                                reach_95=sum(v >= .95 * best for v in values),
                                reach_99=sum(v >= .99 * best for v in values)))
    return rows, summary, rule


def report(path):
    with np.load(path) as data:
        rows, summary, rule = compare_rates(data)
        print(f"{path}: training time {data['wall_seconds']:.1f}s. "
              f"Skew objective {rule['objective']:.4f}")
    prefix = "rate" if path == OUTPUT else "confirmation"
    write_csv(path.with_name(prefix + "_scores.csv"), rows)
    write_csv(path.with_name(prefix + "_summary.csv"), summary)
    # Use means for the decomposition so the four contributions add up exactly.
    bands = []
    for group in summary:
        c, k = group["scale"], group["sweeps"]
        batch = [r for r in rows if r["scale"] == c and r["sweeps"] == k]
        means = {key: np.mean([r[key] for r in batch]) for key in rule}
        bands.append(dict(scale=c, sweeps=k, **means))
        if k >= 2048:
            print(f"c={c:2d} k={k:4d} median={group['median_objective']:.4f} "
                  f"({group['median_share']:.2%}) beats skew {group['beat_skew']}/{len(batch)}")
    if path == OUTPUT:
        skew = dict(scale="skew", sweeps=None, **rule)
        write_csv(path.with_name("inventory_costs.csv"), [skew, *bands])


def main():
    report(OUTPUT)
    if CONFIRMATION.exists():
        report(CONFIRMATION)


if __name__ == "__main__":
    main()
