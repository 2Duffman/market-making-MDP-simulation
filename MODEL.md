# The market model in five decisions

One trader quotes a bid and an ask for lemons. Prices are in ticks per lemon. Each trade is for exactly one lemon. The [README](README.md) shows how to run the experiment.

## 1. What does the trader know?

The **state** has three components.

```math
s = (t, q, z)
```

| Variable | Values | Why it matters |
| --- | --- | --- |
| Time *t* | 0 to 99 | Fewer chances to close a position as the session ends. |
| Inventory *q* | −10 to +10 lemons | Buying adds a lemon. A negative position means the trader owes lemons (a short position). |
| Observed regime *z* | Low or high volatility | The regime determines the distribution of price moves and the inventory charge. |

That gives 4,200 decision states (100 steps × 21 inventory levels × 2 regimes). At step 100 the 42 possible terminal states only incur closing costs. Each session starts flat in the low regime.

**Why omit cash and price?** We measure changes in wealth. All quotes are relative to the reference price, and neither fills nor allowed actions depend on wealth or the price level. The accounting below shows how the level cancels. A cash constraint or price-dependent fill model would require revisiting this choice.

## 2. What can it do?

An **action** specifies how far the bid and ask sit from the reference price *S*. The code uses 0 to turn a side off. For active quotes the distances are 1 to 5 ticks.

```math
a = (d_b,d_a), \qquad P_b = S - d_b, \qquad P_a = S + d_a
```

For instance, with a reference price of 100 ticks, the action (4, 1) offers to buy a lemon at 96 and sell one at 101. This makes selling more likely than buying.

At +10 lemons the bid must be off. At −10 lemons the ask must be off. Both may be off anywhere. There are 36 actions at interior positions and 6 at either limit, giving 139,200 legal state-action pairs over the horizon.

## 3. What happens after a quote?

1. An incoming seller (*U* = −1) or buyer (*U* = +1) arrives with probability 0.4 each. No order (*U* = 0) arrives with probability 0.2.
2. A seller can hit the bid and a buyer can hit the ask. A fill trades one lemon. Quotes expire each step.
3. Inventory changes if the order fills (*N* = 1 for a fill, 0 otherwise). The reference price then moves by *D* ticks. A missed order can still carry information.
4. The regime switches with probability 0.05 from low to high and 0.15 from high to low, independently of the other draws given the current regime.

Given an incoming order on an active side, the fill probability depends on the distance *d* from the reference price. The new inventory is *q′*.

```math
p(d) = 0.8 e^{-0.5d}, \qquad q' = q - UN
```

A bid two ticks below the reference price fills about 29.4% of the time **given a seller arrives** (about 11.8% of all steps). An inactive quote never fills.

Each row gives the probability *g*<sub>z</sub>(*x*) of a move of *x* ticks in regime *z*, and the variance *v*<sub>z</sub> of those moves.

| Regime | −2 ticks | −1 tick | 0 | +1 tick | +2 ticks | Variance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Low | 0 | 0.2 | 0.6 | 0.2 | 0 | 0.4 |
| High | 0.2 | 0.2 | 0.2 | 0.2 | 0.2 | 2 |

**Adverse selection** means a fill tends to precede a move against the trader. We vary its strength *α* from 0 to 1 by conditioning the price move on the incoming order.

```math
P(D=x \mid U=u,z) = g_z(x)\bigl(1+\alpha u\,\operatorname{sgn}(x)\bigr)
```

At zero, orders and moves are independent. At one, after an incoming sell, any nonzero move is down. Symmetric order directions cancel the tilt on average, keeping the base distribution unchanged. The price has zero expected change overall, yet a filled bid can predict a loss.

## 4. What counts as a good outcome?

Wealth *W* is cash *X* plus the value of the lemons at the reference price. The fee *f* is 0.1 ticks per trade.

```math
W = X + qS, \qquad \Delta X = UNS + N(d-f)
```

The change in inventory cancels the cash term involving *S*. The reward *r* uses the variance in the current regime and the position held when the price moves.

```math
\Delta W = N(d-f) + q'D, \qquad r = \Delta W - 0.01\,v_z(q')^2
```

With no fill, the first term in the wealth change is zero. At the end, closing the position costs one tick per lemon (including any lemons the trader owes).

```math
C(q) = \lvert q \rvert
```

- **Net P&L** is the sum of wealth changes minus closing costs.
- **Objective** is expected net P&L minus expected inventory charges. Both algorithms target this quantity. The risk charge is a modeling preference and never leaves the cash account.

Suppose I start flat, buy a lemon two ticks below the reference price and then see the price fall one tick.

- Wealth change after the fee (2 − 0.1 − 1) = 0.9 ticks
- Reward in the low volatility regime (0.9 − 0.004) = 0.896 ticks
- If this is the last step, reward after closing the position (0.896 − 1) = −0.104 ticks

## 5. How do the methods differ?

**Dynamic programming** knows the event probabilities. Start with the closing cost at the end of the session and work backwards over legal actions.

```math
V_T(q,z) = -C(q)
```

```math
V_t(q,z) = \max_a \mathbb{E}\bigl[r + V_{t+1}(q',z') \mid t,q,z,a\bigr]
```

**Tabular Q-learning** sees sampled transitions. It stores one estimate per legal state-action pair. Each sweep draws one outcome per pair, reusing market shocks across quotes and inventories at the same time and regime. This requires a simulator that can reset to any state. A sweep is different from one trading session.

```math
Q(s,a) \leftarrow Q(s,a) + \eta_k \bigl[r + \max_{a'} Q(s',a') - Q(s,a)\bigr]
```

We initialize legal entries to zero and mask illegal actions. Updates use the previous sweep's table and no discounting. On the final step the target is the reward minus the closing cost of the new inventory (no future value).

**Learning rate.** Sweep numbers start at 1. The scale *c* controls how quickly the step size decreases.

```math
\eta_k = \frac{c}{c+k-1}
```

The original scale is 20. The baseline experiment also tries 1, 5, 10 and 40. Every schedule gives the first sample full weight. Lower scales average out more noise but retain early estimates longer as future values improve. We reuse the same draws for each scale within a seed.

**Faster sweeps.** For a given state, every action sees the same sampled order. Only one side can fill. Denote an inactive side by 0. For any legal bid and ask, the sampled update target satisfies

```math
Y(d_b,d_a) = Y(d_b,0) + Y(0,d_a) - Y(0,0)
```

For example, an incoming seller makes the ask-only target identical to the no-quote target. The identity also holds for Q after every update because all entries start at zero and use the same learning rate. The longer runs therefore store 11 entries per interior state and maximize each side separately. The original 36-action implementation remains a reference. This shortcut depends on the shared draws and single-order rule.

**Evaluation** freezes each policy and propagates the probabilities of inventory and regime forward. This gives its exact expected score up to rounding. The gap is the correct-market optimum minus that score. The variation across seeds comes from training.

To locate the mistakes, weight the cost of each quote by the probability of reaching that state under policy *π*. The cost is the loss from taking that action once and then following the optimum. The star marks optimal values.

```math
J^{\ast} - J^{\pi} = \sum_{t,s} p_t^{\pi}(s) \bigl[V_t^{\ast}(s) - Q_t^{\ast}(s,\pi(s))\bigr]
```

The future values cancel between consecutive steps. This identity lets us check the reported gap and distinguish costly mistakes from harmless ties. We count actions within 10⁻¹⁰ ticks of the best value as optimal.

The model draws on [Avellaneda and Stoikov on inventory](https://math.nyu.edu/~avellane/HighFrequencyTrading.pdf) and [Fodra and Pham on adverse selection](https://arxiv.org/abs/1310.1756). The discrete rules and numbers here are synthetic choices.
