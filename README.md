# Deep hedging, scored against the exact answer

[![tests](https://github.com/aliislamali/deep-hedging-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/aliislamali/deep-hedging-lab/actions/workflows/ci.yml)

**Deep hedging** trains a neural network to hedge an option by simulating thousands of
market paths and minimising the risk of the final profit and loss. The method is popular
because it handles what the textbook cannot: transaction costs, discrete trading and
markets that cannot be hedged perfectly. Papers usually show that the network beats
Black-Scholes delta hedging. That alone is hard to judge. It does not tell you whether
the network is close to the best possible hedge, or just better than a weak baseline.

This repo builds a setting where **the best possible hedge is known exactly**. In a
Black-Scholes market with daily rebalancing and proportional transaction costs, the
optimal hedge under an entropic risk measure solves a two-dimensional **dynamic
programme**. We solve it on a fine grid (Richardson-extrapolated, and checked by Monte
Carlo), then score three neural architectures and three classical hedges against it.
A Heston experiment adds a market that **cannot** be hedged with the stock alone, plus a
variance swap that completes it.

| | |
|---|---|
| ![](figures/policy_bands.png) | ![](figures/cost_sweep.png) |

**Headline results** (4 seeds per configuration; 131,072 training paths; every number is
on 262,144 fresh test paths; costs from 0 to 1% of notional):

1. **The right architecture is within 0.2% of the optimum at every cost level.** The
   *no-transaction-band* network (Imaki et al., 2021) is told only the *shape* of the
   answer: "keep yesterday's position unless it leaves a band around delta". It learns the
   band's width and lands **0.03-0.21%** above the exact indifference price. Its learned
   band sits on top of the exact one (left figure).
2. **Generic networks leave a lot on the table, and more as costs grow.** A plain
   feed-forward network that does not see yesterday's position cannot express "do
   nothing", and ends **0.5% (no costs) to 9.9% (1% costs)** above the optimum. Giving it
   yesterday's position as an input (the "recurrent" network) helps at high costs (4.7%)
   but is *worse* than Black-Scholes delta when costs are low (1.3% vs 0.1% at zero cost).
3. **Classical rules are good in their own regime only.** Black-Scholes delta is
   near-optimal without costs (+0.10%) and 32% too expensive at 1% costs. Leland's
   inflated volatility is the best simple rule at the smallest cost (+0.57%) and poor
   above it. The Whalley-Wilmott band beats both generic networks at 0.2% and 0.5%
   costs, yet its band is **too wide** (about twice the exact one). Its theory
   assumes continuous trading, and daily rebalancing already gives part of the protection
   that a band buys.
4. **More data does not fix the generic network.** The recurrent network's gap is an
   *optimisation* problem, not a data problem. With 16k or 131k paths, in-sample and
   out-of-sample risk agree (3.246), and both sit 2.2% above the optimum. With 1,024 paths,
   in-sample risk *flatters* by 0.04 (it looks better than with 100x the data) while the
   true risk gets worse.
5. **Without the right instrument, no network can hedge volatility risk.** In Heston, the
   network that trades only the stock reaches 2.914, about the same as the analytical
   *minimum-variance delta* (2.904). Add a variance swap and the network reaches 2.789,
   about the same as the model's delta + swap hedge (2.772). The true price is 2.672. The
   network learns what the market allows; it does not create hedging power.
6. **Networks are not more robust to a wrong model.** Moved to a market with a different
   vol-of-vol and correlation, the trained networks degrade about as much as hedges
   computed from the (now wrong) model, and stay slightly behind the matching model hedge.

---

## Contents

1. [Hedging an option, from first principles](#1-hedging-an-option-from-first-principles)
2. [Measuring risk: the entropic risk measure and indifference prices](#2-measuring-risk-the-entropic-risk-measure-and-indifference-prices)
3. [The exact answer: dynamic programming](#3-the-exact-answer-dynamic-programming)
4. [Classical approximations](#4-classical-approximations)
5. [Deep hedging](#5-deep-hedging)
6. [Results](#6-results)
7. [Lessons](#7-lessons)
8. [What this does not show](#8-what-this-does-not-show)
9. [Code map, tests, how to run](#9-code-map-tests-how-to-run)
10. [Questions to be able to answer](#10-questions-to-be-able-to-answer)

**Setting used throughout**: a 30-trading-day at-the-money call (`S0 = K = 100`), 20%
volatility, rebalanced once a day, zero interest and zero drift, entropic risk aversion
`lambda = 1`, proportional cost `c` charged on `c * S * |shares traded|` (the initial
purchase included; no cost at expiry).

---

## 1. Hedging an option, from first principles

You sell a call option: at maturity `T` you must pay `Z = max(S_T - K, 0)`. To protect
yourself you hold `delta_k` shares between rebalancing dates `t_k` and `t_{k+1}`. Your
**hedging loss** at maturity is

```
L = Z  -  sum_k delta_k (S_{k+1} - S_k)  +  sum_k c S_k |delta_k - delta_{k-1}|
        (pay the     (gains from the         (proportional transaction
         payoff)      shares you held)         costs, c per unit of notional)
```

In the textbook Black-Scholes world you trade **continuously** and **for free**. Then
holding `delta = dC/dS` shares makes `L` equal to the option price with certainty:
the option is *replicated*, and the price is not a matter of opinion.

Both assumptions fail in practice, and each one breaks replication differently:

* **Discrete trading** (here: once a day for 30 days). Between dates the delta drifts,
  so `L` is random even with the "right" delta. Its standard deviation shrinks like
  `1/sqrt(number of rebalances)`.
* **Transaction costs.** Now trading more often makes things *worse*: if you rebalance
  every `dt`, the shares you trade scale like `1/sqrt(dt)` and so do the costs. Perfect
  hedging would cost an infinite amount. You must trade off risk against cost.

Once replication fails, "the price" needs a definition: how much would *you* have to be
paid to be happy to carry the risk that remains? That depends on how you measure risk.

## 2. Measuring risk: the entropic risk measure and indifference prices

We measure the risk of a loss `L` with the **entropic risk measure**

```
rho(L) = (1/lambda) * log E[ exp(lambda * L) ]          (lambda > 0: risk aversion)
```

Three facts make it the right tool here:

1. **It is a price.** `rho(L + c) = rho(L) + c` for any cash amount `c` (cash invariance).
   So if you are paid `p` up front, your risk is `rho(L) - p`, which is zero exactly when
   `p = rho(L)`. The smallest risk you can reach by hedging, `min over strategies of rho(L)`,
   is therefore the **indifference price**: the premium that makes you indifferent between
   writing the option and not. (Strictly, minus the risk of trading without the option,
   which is 0 here; see the next point.)
2. **It penalises spread, not just the average.** For a normal loss,
   `rho(L) = mean + (lambda/2) * variance`. It is the certainty equivalent of an investor
   with exponential utility `-exp(-lambda * wealth)`.
3. **It is time-consistent.** `exp(lambda L)` splits into a product of per-step factors,
   so today's risk is the risk of tomorrow's risk. This is what makes the exact
   dynamic-programming solution in section 3 possible.

**Why the stock has zero drift here.** We simulate with drift 0 and interest 0, so the
stock is a martingale under the real-world measure. Two consequences:
holding *no* option, any trading has `E[exp(-lambda * gains)] >= 1` by Jensen, so the
best risk without the option is exactly 0 (do nothing); and with no costs and
continuous trading the indifference price is exactly the Black-Scholes price. With a
non-zero drift the hedger would also want to speculate on the stock, and the price is
the *difference* of two optimisations; that is a fine extension but muddies the
benchmark.

## 3. The exact answer: dynamic programming

Let `u_k(S, d)` be the smallest achievable risk of the remaining loss when the spot is
`S` at date `k` and you currently hold `d` shares. Because of time consistency,

```
G_k(S, a)  = (1/lambda) log E[ exp( lambda * ( -a (S' - S) + u_{k+1}(S', a) ) ) | S ]
u_k(S, d)  = min over a of {  c S |a - d|  +  G_k(S, a)  }            u_n(S, d) = Z(S)
```

Read it as: choose the new position `a`; pay the cost of moving from `d` to `a`; then face
one day of stock moves (`S -> S'`) plus the best you can do from tomorrow onwards.

**A theorem we get for free: the no-trade band.** `G_k(S, a)` is convex in `a` (a
log-sum-exp of convex functions; convexity propagates backwards). Minimising a convex
function plus `c S |a - d|` gives

```
a* = clip(d, b_lo(S), b_hi(S))      b_lo = argmin_a [G + c S a],   b_hi = argmin_a [G - c S a]
```

So the optimal strategy is: **if your position is inside the band, do nothing; if it is
outside, trade to the nearest edge.** With `c = 0` the band collapses to a single line,
the cost-free optimal hedge.

**Numerics.** The state is two-dimensional, so the recursion is solved on a grid:
1,601 log-spot points x 221 positions, Gauss-Hermite quadrature (40 nodes) for the
one-day move, parabolic refinement of the band edges. Linear interpolation in spot
overstates the value of a convex function by `O(dx^2)`, so the price is also computed
on a grid half as fine and **Richardson-extrapolated**. The test suite checks the
second-order convergence and that **Monte Carlo evaluation of the DP policy on fresh
paths reproduces the DP value** to within a few standard errors.

The DP value is the benchmark every other strategy is scored against: nothing can do
better on average, so the gap to it is a clean measure of how much each method leaves
on the table.

## 4. Classical approximations

* **Black-Scholes delta**: ignore costs, rebalance to `N(d1)` every day.
* **Variance-optimal hedge** (no costs). With a martingale stock, the strategy that
  minimises `E[(L - p)^2]` is known date by date (Follmer-Schweizer):
  `phi_k = Cov(C_{k+1} - C_k, S_{k+1} - S_k | S_k) / Var(S_{k+1} - S_k | S_k)`, with `C`
  the Black-Scholes price. Both moments are one-dimensional integrals, so we compute it
  exactly. It is the ground truth for experiment E1.
* **Leland (1985)**: keep delta hedging, but with an inflated volatility
  `sigma^2 (1 + sqrt(2/pi) * 2c / (sigma sqrt(dt)))` to pay for the costs.
* **Whalley-Wilmott (1997)**: the small-cost asymptotic of the exponential-utility
  problem: a band `delta +- (3 c S Gamma^2 / (2 lambda))^(1/3)` around Black-Scholes delta.
  The cube root is the signature of costs: halving the cost shrinks the band by only 21%.

## 5. Deep hedging

Deep hedging (Buehler, Gonon, Teichmann and Wood, 2019) skips the theory: write the
strategy as a neural network `delta_k = f_theta(information at t_k)`, simulate many paths,
compute the loss `L` on each, and minimise the sample entropic risk by stochastic
gradient descent. Gradients flow through the whole 30-step trading simulation.

One network is shared across dates (time to maturity is an input). Three variants:

| network | inputs | output | can it express a band? |
|---|---|---|---|
| `markov` | log-moneyness, time to maturity | position | **no**: same input always gives the same position |
| `recurrent` | the same **plus yesterday's position** | change in position | yes, if it learns to output zero inside a region |
| `band` (Imaki et al., 2021) | log-moneyness, time to maturity | two widths `a, b >= 0` | **by construction**: position = clip(yesterday, delta - a, delta + b) |

Training: 131,072 training paths, 2,000 Adam steps on minibatches of 4,096, cosine
learning-rate decay, 3 x 32 SiLU layers. Every number reported is on 262,144 **fresh**
test paths, and every configuration is repeated with 4 seeds (different training
paths, test paths and initialisation).

## 6. Results

### E1. No costs, quadratic objective: does the network find the known answer?

The network minimises the variance of the hedged loss; the optimal initial capital is then
the mean loss. The ground truth is the exact variance-optimal hedge of section 4.

| quantity | network | exact optimum | Black-Scholes delta |
|---|---|---|---|
| initial capital (price) | 2.7521 ± 0.0008 | 2.7524 (BS price) | - |
| std of hedging error | 0.4447 ± 0.0031 | 0.4313 | 0.4313 |
| RMS distance from the optimal hedge | 0.016 ± 0.002 | 0 | 0.0006 |

The network recovers the Black-Scholes price to four digits and gets within 3% of the
minimal standard deviation. It also shows that for daily rebalancing the variance-optimal
hedge is almost exactly Black-Scholes delta (they differ by 0.0006 shares).

### E2. Proportional costs: everyone against the exact optimum

Indifference price (entropic risk of the hedged short call), mean ± std over 4 seeds:

| strategy | c = 0 | 0.05% | 0.1% | 0.2% | 0.5% | 1% |
|---|---|---|---|---|---|---|
| **exact DP (grid value)** | **2.849** | **2.947** | **3.030** | **3.177** | **3.552** | **4.091** |
| DP policy on test paths | 2.849 | 2.947 | 3.031 | 3.177 | 3.553 | 4.093 |
| network: band | 2.851 | 2.948 | 3.032 | 3.179 | 3.560 | 4.098 |
| network: recurrent | 2.886 | 2.987 | 3.079 | 3.246 | 3.677 | 4.284 |
| network: markov | 2.863 | 2.971 | 3.074 | 3.267 | 3.775 | 4.497 |
| Whalley-Wilmott | - | 2.985 | 3.075 | 3.232 | 3.647 | 4.293 |
| Leland delta | - | 2.964 | 3.074 | 3.287 | 3.889 | 4.804 |
| Black-Scholes delta | 2.852 | 2.968 | 3.085 | 3.323 | 4.063 | 5.386 |
| no hedge | 24.0 | 24.0 | 24.0 | 24.0 | 24.0 | 24.0 |

(The Black-Scholes price is 2.752. The 0.10 gap at zero cost is the price of hedging
only once a day.) The DP row and the "DP policy on test paths" row are computed
completely differently: one on a grid, one by simulating the policy. They agree to
0.001-0.002, which is the main check that the benchmark is right. Full table with
seed spreads and the % excess: [`results/summary_table.md`](results/summary_table.md).

Excess over the exact optimum:

| strategy | c = 0 | 0.05% | 0.1% | 0.2% | 0.5% | 1% |
|---|---|---|---|---|---|---|
| network: band | +0.06% | +0.03% | +0.04% | +0.06% | +0.21% | +0.17% |
| network: recurrent | +1.28% | +1.35% | +1.61% | +2.17% | +3.50% | +4.71% |
| network: markov | +0.49% | +0.81% | +1.44% | +2.83% | +6.26% | +9.90% |
| Whalley-Wilmott | - | +1.28% | +1.47% | +1.72% | +2.66% | +4.93% |
| Leland delta | - | +0.57% | +1.42% | +3.45% | +9.47% | +17.41% |
| Black-Scholes delta | +0.10% | +0.71% | +1.81% | +4.59% | +14.38% | +31.65% |

**What the exact optimum looks like.** The first figure shows the no-trade band on day 15
at 0.2% cost. The exact band is centred slightly *above* Black-Scholes delta and is about
±0.055 shares wide at the money. The Whalley-Wilmott band is about twice as wide. The band network's band lies on
top of the exact band. The recurrent network learned only a narrow sliver around delta,
which is why it over-trades.

| | |
|---|---|
| ![](figures/loss_distributions.png) | ![](figures/band_scaling.png) |

**The loss distributions** (left) show what the optimum trades off. Delta hedging has the
tightest distribution but pays 0.18 more in average costs. Whalley-Wilmott saves costs
but its loose band lets the error spread. The optimum sits between them.

**How the band scales with cost** (right). Continuous-time theory says the band
half-width grows like `c^(1/3)`. The exact discrete-time band grows faster at small costs
(local slope about 0.7) and only approaches 1/3 at the largest costs (local slope 0.28-0.29).
The reason is the size of the daily move: delta moves by about
`Gamma * S * sigma * sqrt(dt)`, which is 0.07-0.10 shares per day here. That is larger than
the band itself at small costs. When the band is narrower than one day's move, the
continuous-time asymptotics do not apply. This is why Whalley-Wilmott over-widens.

### E3. Training-set size

Recurrent network, 0.2% cost, same 2,000 training steps, 4 seeds:

| training paths | in-sample risk | out-of-sample risk | optimism |
|---|---|---|---|
| 1,024 | 3.222 ± 0.030 | 3.266 ± 0.029 | 0.044 ± 0.044 |
| 4,096 | 3.235 ± 0.009 | 3.261 ± 0.025 | 0.026 ± 0.027 |
| 16,384 | 3.242 ± 0.005 | 3.246 ± 0.005 | 0.004 ± 0.002 |
| 131,072 | 3.245 ± 0.005 | 3.246 ± 0.005 | 0.001 ± 0.002 |
| *exact optimum* | | *3.177* | |

| | |
|---|---|
| ![](figures/sample_size.png) | ![](figures/training_curves.png) |

Two separate problems show up here. **Overfitting**: with few paths, the risk measured
on the training paths improves while the true risk gets worse. A price quoted from
in-sample risk would be too low, so the hedger would undercharge. **Optimisation bias**:
even with unlimited data the recurrent network stays 2.2% above the optimum. The training
curves (right) show why the band network is so far ahead. It starts at delta with a
narrow band, which is already close to optimal, while the generic networks spend
most of their budget just learning to hedge at all.

### E4. Heston: incomplete markets and model risk

Stochastic volatility (`kappa = 2`, `theta = v0 = 0.04`, vol-of-vol `xi = 0.5`,
`rho = -0.7`), simulated with Andersen's QE scheme (8 sub-steps per day), no costs. The
hedger sees spot, time and the current variance. Optionally it can also trade a variance
swap, whose value `N (I_t + theta tau + (v_t - theta)(1 - e^{-kappa tau})/kappa)` is a
martingale. With the swap the market is complete, and the price should approach the
Heston price (computed by Lewis' formula, matched to QuantLib to 1e-9).

Indifference price; the second column applies the *same* trained networks and the same
model hedges (built with the trained-world parameters) to a market with `xi = 1.0` and
`rho = -0.9`. "Oracle" hedges use the true parameters of that market.

| strategy | trained world (Heston price 2.672) | different world (Heston price 2.439) |
|---|---|---|
| Heston delta | 3.026 | 3.227 |
| minimum-variance delta `C_S + rho xi C_v / S` | 2.904 | 2.861 |
| **network, stock only** | **2.914** | **2.881** |
| delta + variance swap | 2.772 | 2.543 |
| **network, stock + variance swap** | **2.789** | **2.577** |
| oracle: minimum-variance delta | - | 2.715 |
| oracle: delta + variance swap | - | 2.518 |
| oracle: Heston delta | - | 3.583 |

![](figures/heston.png)

* With the stock only, the network learns a hedge as good as the analytical
  minimum-variance delta (within 0.01). Both are far above the Heston price, because
  volatility risk cannot be hedged with the stock. The network finds the *volatility
  correction* `rho xi C_v / S` on its own: plain Heston delta is 0.11 worse.
* With the variance swap, the network gets within 0.12 of the Heston price. Most of that
  gap is the cost of rebalancing only once a day, and the model hedge has the same gap.
* In the different world, each network loses about as much as the matching wrong-model
  hedge and stays slightly behind it (0.02-0.03). One more lesson is in the oracle row. With the *true* parameters, plain
  Heston delta does **worse** (3.583 vs 3.227). Knowing the right model does not help if
  the hedging rule ignores the risk that matters.

## 7. Lessons

1. **Put the structure you know into the architecture.** The band network is told the
   shape of the solution, which the theory guarantees here. It is then essentially
   optimal. Generic networks that must discover "sometimes do nothing" do not manage it
   in a normal training budget.
2. **Benchmark against the optimum, not against delta.** "Beats delta hedging by 20%" is
   true for every method in E2 at 1% costs, including the worst network. Against the
   exact answer, the methods differ by a factor of 50.
3. **Asymptotic formulas have a domain.** Whalley-Wilmott is the right formula for small
   costs with *continuous* trading. With daily trading it gives a band twice too wide.
4. **In-sample risk is a biased price.** With small training sets the network looks
   cheaper than it is. Always quote prices from independent paths.
5. **A hedge is only as good as its instruments.** No architecture removes volatility
   risk without something that trades volatility.

## 8. What this does not show

* **The band network had a head start.** Its centre is Black-Scholes delta, which is
  exactly right in this market, and its initial width happens to be close to the optimum
  at 0.2% cost. In a market where the correct centre is unknown (Heston with costs,
  real data), it would need a learned centre too. At 1% cost its band had to grow from
  0.05 to about 0.1, and it did (training risk 4.49 -> 4.12), so the width is genuinely
  learned.
* **The generic networks could do better** with more training steps, learning-rate
  tuning or richer inputs. The recurrent loss was still falling at 2,000 steps. Our point
  is the gap under a fixed and typical budget, not that the gap cannot be closed.
* **Synthetic, frictionless apart from proportional costs.** No market impact, no
  fixed costs, no bid-ask that depends on volatility, no model calibration. Real-data
  deep hedging adds the problem of *where the training paths come from*, which this repo
  side-steps on purpose.
* **One payoff, one maturity, one risk aversion.** The entropic measure with
  `lambda = 1` is one choice. CVaR is implemented in `risk.py` but not reported.
* **Zero drift.** With a drift, the hedger also speculates, and the indifference price is
  the difference of two optimisations (with and without the option). It is a natural
  extension, but it makes the benchmark harder to read.

## 9. Code map, tests, how to run

```
hedgelab/
  bs.py          Black-Scholes price and greeks, Leland volatility, Whalley-Wilmott band
  heston.py      Lewis-formula Heston pricer with analytic delta and dC/dv; greek grids
  markets.py     GBM and Heston (Andersen QE with martingale correction) simulators; variance swap
  risk.py        entropic risk (+ standard error), CVaR in two forms, torch versions
  dp.py          exact entropic DP with costs, no-trade bands, Richardson extrapolation
  hedging.py     P&L accounting, delta / band / Whalley-Wilmott / variance-optimal hedges
  deep.py        markov, recurrent and band networks; training loop (torch)
  experiment.py  E1-E4, multi-process, resumable
  report.py      results.json -> markdown tables
scripts/
  run_experiments.py   full run: python scripts/run_experiments.py --seeds 4 --workers 4 --cache .cache
  make_figures.py      figures/ from results/results.json
tests/                 31 tests
```

The tests check every building block against an independent answer:

* Black-Scholes price, delta and gamma against **QuantLib** (1e-10), greeks against finite differences.
* Heston (Lewis) prices against **QuantLib's** analytic engine (1e-7, short and long maturities,
  deep out of the money), analytic greeks against finite differences, the Black-Scholes limit.
* QE simulation is a martingale, matches Lewis prices within Monte Carlo error, and the
  variance mean-reverts at the right speed; the variance swap is a martingale.
* Entropic risk against the Gaussian closed form, cash invariance, the delta-method
  standard error; both CVaR formulas agree.
* **DP**: the grid value matches Monte Carlo evaluation of the DP policy; the policy beats
  delta, scaled delta and Whalley-Wilmott; the band collapses without costs and widens with
  them; the grid converges at second order.
* The exact variance-optimal hedge matches a Monte Carlo regression.
* The torch P&L matches the numpy P&L; the band network stays inside its band; a short
  training run beats no hedging and approaches delta.

```bash
pip install -r requirements.txt
pytest -q                                   # about a minute
python scripts/run_experiments.py --quick --seeds 1 --workers 2 --out /tmp/quick/results.json   # smoke run
python scripts/run_experiments.py --seeds 4 --workers 4 --cache .cache   # full run, about 1 hour on 4 cores
python scripts/make_figures.py
```

## 10. Questions to be able to answer

* Why does a hedged short option have a *random* final loss in the Black-Scholes model
  if you rebalance daily? What happens to its standard deviation if you rebalance twice as often?
* Why do transaction costs make "rebalance more often" a bad idea?
* What does cash invariance of a risk measure have to do with pricing?
* Why is the entropic risk measure time-consistent, and why does dynamic programming need that?
* Prove that the optimal policy is "trade to the nearest edge of a band". Where does
  convexity come in?
* Why can a network whose inputs are only spot and time never learn a no-trade band?
* Why is the Whalley-Wilmott band too wide in this experiment?
* If in-sample risk is 3.22 and out-of-sample risk is 3.27, what price would you quote and why?
* Why can no hedge using only the stock remove volatility risk in Heston? What does
  the variance swap add?
* Why can the hedge using the *true* Heston parameters do worse than the one using wrong ones?

## References

* H. Buehler, L. Gonon, J. Teichmann, B. Wood (2019). *Deep hedging.* Quantitative Finance 19(8).
* S. Imaki, K. Imajo, K. Ito, K. Minami, K. Nakagawa (2021). *No-transaction band network:
  a neural network architecture for efficient deep hedging.* arXiv:2103.01775.
* A. E. Whalley, P. Wilmott (1997). *An asymptotic analysis of an optimal hedging model
  for option pricing with transaction costs.* Mathematical Finance 7(3).
* H. E. Leland (1985). *Option pricing and replication with transactions costs.* Journal of Finance 40(5).
* M. Schweizer (1995). *Variance-optimal hedging in discrete time.* Mathematics of Operations Research 20(1).
* A. Lewis (2000). *Option Valuation under Stochastic Volatility.* Finance Press.
* L. Andersen (2008). *Simple and efficient simulation of the Heston stochastic volatility model.*
  Journal of Computational Finance 11(3).
* M. H. A. Davis, V. G. Panas, T. Zariphopoulou (1993). *European option pricing with transaction costs.*
  SIAM Journal on Control and Optimization 31(2).
