# Can Q-learning beat a simple market maker?

I built a synthetic market small enough to solve exactly with dynamic programming (DP). That lets me measure how much a trader gives up by learning from simulated trades or following a simple inventory rule.

**Q-learning beat my original rule. Changing one quote when the trader held a single unit put the rule back ahead.** Under the strongest adverse selection, a learner retrained in that market beat the adjusted rule on all five seeds.

## Baseline results

| Strategy | Score (ticks per session) | Share of optimum |
| --- | ---: | ---: |
| Dynamic programming | 39.5521 | 100.00% |
| Adjusted skew | 39.3737 | 99.55% |
| Q-learning, median of five confirmation runs | 39.2845 | 99.32% |
| Original skew | 38.0567 | 96.22% |

The score is expected net P&L after fees and liquidation, minus an inventory penalty. Each session lasts 100 steps. These percentages compare scores in the simulator, not investment returns.

The baseline learner used 8,192 training sweeps and learning-rate scale *c* = 5. The adjusted rule beat all five [confirmation runs](results/confirmation_scores.csv), including the best at 39.3105 ticks.

![Left, the adjusted rule stays ahead of Q-learning in the baseline. Right, retraining beats the adjusted rule at high adverse selection.](figures/comparison.png)

## Why change just one quote?

The trader buys and sells a fictional asset, lemons, one at a time. When flat, the original rule quotes two ticks on either side of the reference price. When long, it lowers both quotes by one tick to sell sooner. When short, it raises both quotes.

The [breakdown by inventory](results/inventory_costs.csv) shows that **89.4% of the original rule’s gap to the optimum** comes from being exactly one lemon long or short. Is it worth giving up a tick to close such a small position quickly?

At a reference price of 100, the adjusted rule changes only the quote that reduces that position.

| Position | Original bid / ask | Adjusted bid / ask |
| --- | ---: | ---: |
| Long one lemon | 97 / 101 | 97 / **102** |
| Short one lemon | 99 / 103 | **98** / 103 |

Every other quote stays the same. The change earns more per fill on that side but makes a fill less likely. It improved the baseline score by **1.3170 ticks per session**. The rule was developed after inspecting the baseline results, so this is an exploratory comparison.

## What happens when fills predict losses?

Adverse selection makes a purchase more likely to precede a price drop and a sale more likely to precede a rise. The adjusted rule stays fixed. Q-learning starts from scratch in each of five markets.

This separate experiment uses the original training budget of **2,048 sweeps and *c* = 20** throughout. At the strongest setting, the median retrained learner scored **27.57** against **26.37** for adjusted skew. DP with the correct probabilities scored **29.30**. [See all five markets and seed counts](results/README.md#adjusted-skew-across-five-markets).

The simulator can reset to any state. The learner sees the new market during retraining and its policy stays fixed during evaluation. This experiment leaves open how a trader would detect and respond to a change while trading.

## Reproduce the results

From the repository root with Python 3.10 or later, check the saved scores without retraining.

```sh
python -m pip install .
python -m unittest discover -s tests -v
python -m market_making.verify
```

For a short training run comparing Q-learning with DP, run `python -m market_making --sweeps 256 --seed 42 --rate-scale 5`.

- [Market model and assumptions](MODEL.md)
- [Experiments, saved policies and instructions to rebuild the tables and figures](results/README.md)
- [How the optimal policy and reported scores are checked](VERIFICATION.md)

I used AI assistance for the implementation, tests and documentation. An AI-assisted review of the inventory losses suggested the adjusted skew benchmark.
