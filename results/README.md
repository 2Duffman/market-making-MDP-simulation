# Experiments

Commands below assume the repository root. The saved policies are small enough to include here, so you can check the numbers without retraining.

## Run the checks

```sh
python -m pip install ".[plots]"
python -m unittest discover -s tests -v
python -m market_making.verify
```

The [independent checker](../VERIFICATION.md) evaluates the saved policies against the model. For a separate simulation using cash balances and execution prices, run `python -m market_making.monte_carlo`.

## Rebuild the tables and plots

```sh
python -m market_making.report
python -m market_making.rate_report
python -m market_making.figures
```

These commands replace the generated CSV and PNG files. The first two read the saved policies. The third uses those tables and the market checkpoints.

## Train from scratch

Run these before rebuilding the tables if you want to replace the saved policies. Each command uses three worker processes (omit `--workers 3` to use one).

```sh
python -m market_making.experiment --workers 3
python -m market_making.rates --workers 3
python -m market_making.rates --confirm --workers 3
```

Original run environment (Python 3.10.5, NumPy 1.23.2, Matplotlib 3.7.1). The three runs took about 193, 146 and 40 seconds respectively. Runtime depends on the machine. Floating-point ties can change some early decisions.

## How to read the results

- One session = 100 quoting decisions (start with zero lemons in the low volatility regime).
- One sweep = one sampled update per legal state-action pair. Each sweep shares 200 market shocks across inventories and quotes (one per time step and regime).
- Objective = expected net P&L minus the inventory charge.
- Gap = optimal objective in the test market minus the policy's objective.
- A policy's score comes from propagating state probabilities exactly (up to rounding). Seed ranges measure variation in training.

### Learning rates

I tried five values of *c* (1, 5, 10, 20 and 40) with the same draws for each schedule (seeds 1, 2, 3, 4 and 42). The baseline market has no adverse selection. The step size at sweep *k* is

```math
\eta_k = \frac{c}{c+k-1}
```

| Median objective in ticks | 2,048 sweeps | 4,096 | 8,192 |
| --- | ---: | ---: | ---: |
| Original schedule (*c* = 20) | 37.39 | 38.33 | 38.85 |
| Best at 8,192 sweeps (*c* = 5) | 38.59 | 39.03 | 39.27 |
| Same choice on fresh seeds (101 to 105) | 38.64 | 39.08 | 39.28 |

The original inventory rule (skew) scores 38.06. The learning-rate tables retain this original benchmark in the `beat_skew` and `lead_over_skew` columns. The original schedule beat it on all five seeds by 4,096 sweeps. With *c* = 5 that happened by 2,048. Lowering *c* further to 1 left every run below the rule even after 8,192 sweeps.

- [Learning-rate comparison](rate_summary.csv) ([each run](rate_scores.csv), [saved policies](rates.npz))
- [Fresh seeds](confirmation_summary.csv) ([each run](confirmation_scores.csv), [saved policies](confirmation.npz))
- [Cost by inventory](inventory_costs.csv) (means so the contributions add up)

![Learning rates and the cost of quote mistakes by position](../figures/rates.png)

### Adjusted skew across five markets

In the [inventory breakdown](inventory_costs.csv), the original skew row attributes 1.3366 of its 1.4954 ticks of lost score to positions of one unit in either direction. This is a diagnostic based on visits under the original policy. To measure the actual improvement, the report evaluates the adjusted policy again with its own state probabilities.

The adjusted rule (`adjusted_skew`) changes the bid and ask distances from (3, 1) to (3, 2) at inventory +1 and from (1, 3) to (2, 3) at −1. All other states and the inventory limits follow the original rule. The adjustment was selected after inspecting the baseline.

| Adverse selection α | Original skew | Adjusted skew | Retrained Q-learning, median | Q runs beating adjusted skew | Optimal DP |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 38.06 | 39.37 | 37.39 | 0/5 | 39.55 |
| 0.25 | 34.30 | 36.12 | 34.53 | 0/5 | 36.59 |
| 0.50 | 30.55 | 32.87 | 31.96 | 0/5 | 33.83 |
| 0.75 | 26.80 | 29.62 | 29.66 | 4/5 | 31.49 |
| 1.00 | 23.04 | 26.37 | 27.57 | 5/5 | 29.30 |

Scores are expected objectives in ticks per session. The table uses the [original market experiment](scores.csv) with 2,048 sweeps, *c* = 20 and seeds 1, 2, 3, 4 and 42. Counts compare unrounded objectives. The [baseline confirmation experiment](confirmation_summary.csv) used 8,192 sweeps at its final checkpoint, *c* = 5 and seeds 101–105, giving a median of 39.28. Both experiments appear in the [comparison figure](../figures/comparison.png).

### Adverse selection

This experiment uses the original schedule (*c* = 20, 2,048 sweeps) throughout. The parameter *α* controls the link between incoming orders and the next price move. At 1, every nonzero move following an order goes in that order's direction.

| Policy | Baseline objective | Strong selection objective | Strong selection net P&L |
| --- | ---: | ---: | ---: |
| Dynamic programming (correct probabilities) | 39.55 | 29.30 | 30.59 |
| Q-learning (trained in the test market) | 37.39 | 27.57 | 29.02 |
| Dynamic programming (baseline probabilities) | 39.55 | 26.94 | 28.77 |
| Q-learning (trained in the baseline) | 37.39 | 25.89 | 27.54 |
| Adjusted skew | 39.37 | 26.37 | 28.12 |
| Original skew | 38.06 | 23.04 | 24.56 |
| Fixed quotes (two ticks on both sides) | 31.67 | 17.84 | 26.95 |

All values in ticks per session (medians for Q-learning). Retraining starts from scratch. No policy updates during evaluation.

![Learning curves and performance when the market changes](../figures/performance.png)

- [All five markets](summary.csv) ([each run](scores.csv), [saved policies](checkpoints.npz))
- [Largest individual quote mistakes](examples.csv) (weighted by the probability of reaching that state)

### How often were the quotes optimal?

After 2,048 sweeps with the original schedule, the median learner chose an optimal quote on 25.1% of baseline decisions (weighted by visits). A different quote can still earn almost the same score. For seed 2, bidding four ticks below the opening price instead of two cost only 0.042 expected ticks.

![Share of seeds choosing a suboptimal quote by inventory, time and volatility](../figures/policy.png)

The arrays in the NPZ files store greedy action IDs. The last three dimensions index decision step, inventory offset (`q + 10`, where `q` is the signed number of lemons) and regime (0 for low, 1 for high). Decode an action with `divmod(int(action), 6)` to get bid and ask distances (0 means no quote).
