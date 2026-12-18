# What the verification establishes

**The DP policy is optimal in each of the five specified markets.** An independent checker bounds the expected return of each legal quote using integer arithmetic. It also confirms that all five saved confirmation policies exceed 99% of the baseline optimum and that their median rounds to 99.32%.

This is a computer-assisted check of fixed finite models. It relies on the [model specification](MODEL.md), the checker and Python integer arithmetic. There is no proof assistant verifying the Python implementation, the random number generator or training on arbitrary markets.

## Reproduce from the project root

```sh
python -m unittest discover -s tests -v
python -m market_making.verify
python -m market_making.monte_carlo
```

The last two commands read the saved policies. Neither command retrains or replaces them.

## Why the optimality check works

1. **Independent event model.** The [checker](market_making/certificate.py) constructs orders, fills, cash transfers at a 10,000-tick reference price, price changes and regime transitions independently of the NumPy solver. A bid is disabled at the long limit and an ask at the short limit. Every permitted execution stays inside the inventory bounds. Symmetry of the base price law cancels the signed tilt. Each conditional distribution sums to one. The fill and miss probabilities are complementary.
2. **Bound the fill probability.** The alternating Taylor sums through degrees 19 and 20 bound exp(−1/2) because the terms decrease in magnitude. Both endpoints are positive. Raising each endpoint to the power *d* (the quote distance) and multiplying by 4/5 gives bounds on the conditional fill probability. The checker uses rational sums and integer endpoints on a 10⁻²² grid. It rounds lower bounds down and upper bounds up, reversing the probability endpoint for negative payoffs.
3. **Prove the chosen actions by induction.** The terminal value is minus one tick for each lemon held or owed. Assume the next-step intervals contain the optimal values. Average each legal action's reward and continuation over its events. If the chosen action's lower bound exceeds every alternative's upper bound, it is the unique maximizer and its interval contains the current optimum. Otherwise verification stops. Repeating this argument backwards proves dominance over all admissible strategies in the model, including randomized choices.
4. **Check learned policies separately.** Fix each saved decision instead of maximizing. The same recursion encloses its expected objective. The [audit](market_making/verify.py) compares 385 recorded objectives (175 market comparisons, including the adjusted skew in all five markets, 175 learning-rate comparisons and 35 confirmation results) with the bounds to within 10⁻¹⁰ ticks for floating-point reporting. It uses integer cross multiplication without that tolerance to verify the 99% threshold and the rounding of the median.

| Adverse selection | Optimal starting objective | Smallest guaranteed lead over a competing action, rounded down |
| ---: | ---: | ---: |
| 0 | 39.55209950 | 0.00002630 |
| 0.25 | 36.58521419 | 0.00001141 |
| 0.50 | 33.83225242 | 0.00009415 |
| 0.75 | 31.48653466 | 0.00001952 |
| 1 | 29.30457574 | 0.00006055 |

All quantities are in ticks. Each market has 4,200 decision states and 139,200 legal state-action pairs. The check covers unreachable states as well. A regression test changes a last-step quote to withdrawal and confirms that the checker refuses the altered policy.

## Other checks and limits

- **State reduction.** Immediate wealth changes and the terminal cost depend only on inventory, time, regime, quotes and new events. The same holds for the continuation value by backward induction. Cash and the absolute mark can therefore be omitted under the stated assumptions.
- **Reflection.** Negating inventory, order side and price change while swapping quotes preserves the event probability, wealth change and squared position. The terminal cost is even. By induction the values are symmetric and maximizing action sets reflect. Tests compare both sides numerically.
- **Learning.** The [model guide](MODEL.md) derives the compact update. Tests compare it with the full table and check the last-step target. Retraining seed 105 with the full table at scale 5 for 8,192 sweeps reproduced all 4,200 saved actions. The certificate evaluates the selected policies without proving how they were trained or guaranteeing a score on new seeds.
- **Review fixes.** Invalid checkpoint sequences now fail explicitly. Previously they could silently drop requested snapshots. A large learning-rate scale could round the step size to one after the first sweep and corrupt masked values. The published runs used strictly increasing checkpoints and scales from 1 to 40.

## Separate Monte Carlo cross-check

The [simulation](market_making/monte_carlo.py) tracks executable prices and cash in milliticks, draws movement magnitude and direction separately, and liquidates remaining inventory at the end. Approximate 95% intervals use the sample mean plus or minus 1.96 standard errors. These intervals describe simulation noise for a fixed policy.

| Policy | Sessions | Expected | Simulated | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Baseline DP | 100,000 | 39.55210 | 39.53708 | 39.43872–39.63545 |
| Strong-selection DP | 100,000 | 29.30458 | 29.21584 | 29.12779–29.30389 |
| Baseline learner, seed 105 | 100,000 | 39.28450 | 39.26611 | 39.16707–39.36515 |
| Strong-selection DP follow-up | 1,000,000 | 29.30458 | 29.31061 | 29.28286–29.33837 |

The first three checks used simulation seed 2026. The strong-selection interval missed the exact value by about 0.00069 ticks. That prompted a separate follow-up with seeds 2027 through 2036. Both results are shown. The optimality claim rests on the interval calculation above.
