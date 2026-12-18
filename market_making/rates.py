"""Matched-seed learning-rate experiment in the baseline market."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from .experiment import CHECKPOINTS, SEEDS
from .learning import compact_run
from .market import Market

RATES = (1, 5, 10, 20, 40)
STEPS = CHECKPOINTS + (4096, 8192)
OUTPUT = Path("results/rates.npz")
CONFIRMATION = Path("results/confirmation.npz")
FRESH_SEEDS = (101, 102, 103, 104, 105)


def run_grid(workers, *, confirm=False):
    scales, seeds, path = (([5], FRESH_SEEDS, CONFIRMATION) if confirm
                           else (RATES, SEEDS, OUTPUT))
    start = perf_counter()
    jobs = [(c, seed) for c in scales for seed in seeds]
    snapshots = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = [pool.submit(compact_run, Market(), seed, STEPS, c) for c, seed in jobs]
        for (c, seed), task in zip(jobs, pending):
            snapshots.append(task.result())
            print(f"Completed c={c} seed={seed} at {perf_counter()-start:.1f}s", flush=True)
    policies = np.stack(snapshots).reshape(len(scales), len(seeds), *snapshots[0].shape)
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, policies=policies, scales=scales, seeds=seeds, sweeps=STEPS,
                        workers=workers, wall_seconds=perf_counter() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--confirm", action="store_true",
                        help="check the selected c=5 on fresh seeds")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    run_grid(args.workers, confirm=args.confirm)


if __name__ == "__main__":
    main()
