"""Train once per market and seed. Save small greedy policy snapshots for reuse."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from .learning import train, validate_checkpoints
from .market import Market

SEEDS = (1, 2, 3, 4, 42)
ALPHAS = (0., .25, .5, .75, 1.)
CHECKPOINTS = (16, 64, 256, 1024, 2048)
ARCHIVE = Path("results/checkpoints.npz")


def run(market, seed, checkpoints):
    checkpoints = validate_checkpoints(checkpoints)
    policies, times = [], []
    start = perf_counter()

    def record(k, table):
        if k in checkpoints:
            times.append(perf_counter() - start)
            policies.append(table.argmax(axis=-1).astype(np.uint8))

    train(market, checkpoints[-1], seed, on_sweep=record)
    return np.stack(policies), times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    jobs = [(Market(alpha=a), seed) for a in ALPHAS for seed in SEEDS]
    start = perf_counter()
    snapshots, seconds = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run, m, seed, CHECKPOINTS) for m, seed in jobs]
        for (m, seed), job in zip(jobs, futures):
            policies, times = job.result()
            snapshots.append(policies)
            seconds.append(times)
            print(f"alpha={m.alpha:.2f} seed={seed:2d} time={times[-1]:.1f}s", flush=True)

    ARCHIVE.parent.mkdir(exist_ok=True)
    shape = (len(ALPHAS), len(SEEDS), len(CHECKPOINTS))
    np.savez_compressed(ARCHIVE, alphas=ALPHAS, seeds=SEEDS, sweeps=CHECKPOINTS,
                        workers=args.workers, wall_seconds=perf_counter() - start,
                        seconds=np.array(seconds).reshape(shape),
                        policies=np.array(snapshots).reshape(*shape, *snapshots[0].shape[1:]))
    print(f"Saved {ARCHIVE} in {perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
