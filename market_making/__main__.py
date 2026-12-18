"""Small reproducible comparison. All reported scores use exact evaluation."""

import argparse
from dataclasses import replace
from math import isfinite

from .learning import train
from .market import Market
from .solver import evaluate, solve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweeps", type=int, default=256, help="training sweeps per market")
    parser.add_argument("--seed", type=int, default=42, help="shared seed for both training runs")
    parser.add_argument("--rate-scale", type=float, default=20, help="c in c/(c+k-1)")
    parser.add_argument("--stress", type=float, default=1.0, help="stress alpha in (0, 1]")
    args = parser.parse_args()
    if not isfinite(args.rate_scale) or args.rate_scale <= 0:
        parser.error("--rate-scale must be finite and positive")
    if args.sweeps < 1 or args.seed < 0 or not 0 < args.stress <= 1:
        parser.error("Require positive sweeps, nonnegative seed and 0 < stress <= 1")

    baseline = Market()
    stress = replace(baseline, alpha=args.stress)
    solutions = {m: solve(m) for m in (baseline, stress)}
    print(f"Synthetic market | sweeps={args.sweeps} seed={args.seed} "
          f"c={args.rate_scale:g} | ticks per session")
    print("policy       train alpha   test alpha    net P&L    objective    optimal gap")
    for source, dp in solutions.items():
        learned = train(source, args.sweeps, args.seed, rate_scale=args.rate_scale).argmax(axis=-1)
        for actual in ((baseline, stress) if source == baseline else (stress,)):
            best = solutions[actual].values[0, actual.limit, 0]
            for name, policy in [("DP", dp.policy), ("Q-learning", learned)]:
                result = evaluate(actual, policy)
                gap = best - result.objective
                if abs(gap) < 1e-10:
                    gap = 0.0
                print(f"{name:<12} {source.alpha:11.2f} {actual.alpha:12.2f}"
                      f" {result.pnl:10.4f} {result.objective:12.4f}"
                      f" {gap:14.4f}")


if __name__ == "__main__":
    main()
