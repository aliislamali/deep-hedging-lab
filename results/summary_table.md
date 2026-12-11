## E1  No costs, quadratic objective (Black-Scholes, 30 daily rebalances)

Black-Scholes price 2.7524

| quantity | network | exact optimum | BS delta |
|---|---|---|---|
| initial capital p0 | 2.7521 ± 0.0008 | 2.7524 | - |
| std of hedging error | 0.4447 ± 0.0031 | 0.4313 ± 0.0007 | 0.4313 ± 0.0007 |
| RMS distance to optimal hedge | 0.0157 ± 0.0015 | 0 | 0.0006 ± 0.0000 |

## E2  Proportional costs, entropic risk (lambda = 1): indifference price on test paths

| strategy | c = 0 | c = 0.0005 | c = 0.001 | c = 0.002 | c = 0.005 | c = 0.01 |
|---|---|---|---|---|---|---|
| DP value (grid) | 2.849 | 2.947 | 3.030 | 3.177 | 3.552 | 4.091 |
| DP optimal | 2.849 ± 0.001 | 2.947 ± 0.001 | 3.031 ± 0.001 | 3.177 ± 0.001 | 3.553 ± 0.002 | 4.093 ± 0.003 |
| net: band | 2.851 ± 0.001 | 2.948 ± 0.001 | 3.032 ± 0.001 | 3.179 ± 0.001 | 3.560 ± 0.002 | 4.098 ± 0.003 |
| net: recurrent | 2.886 ± 0.008 | 2.987 ± 0.004 | 3.079 ± 0.004 | 3.246 ± 0.005 | 3.677 ± 0.009 | 4.284 ± 0.014 |
| net: markov | 2.863 ± 0.005 | 2.971 ± 0.005 | 3.074 ± 0.005 | 3.267 ± 0.005 | 3.775 ± 0.003 | 4.497 ± 0.006 |
| Whalley-Wilmott | - | 2.985 ± 0.001 | 3.075 ± 0.001 | 3.232 ± 0.002 | 3.647 ± 0.004 | 4.293 ± 0.007 |
| Leland delta | - | 2.964 ± 0.001 | 3.074 ± 0.001 | 3.287 ± 0.001 | 3.889 ± 0.001 | 4.804 ± 0.001 |
| BS delta | 2.852 ± 0.001 | 2.968 ± 0.001 | 3.085 ± 0.001 | 3.323 ± 0.001 | 4.063 ± 0.001 | 5.386 ± 0.002 |
| variance-optimal | 2.852 ± 0.001 | - | - | - | - | - |
| no hedge | 24.039 ± 1.681 | 24.039 ± 1.681 | 24.039 ± 1.681 | 24.039 ± 1.681 | 24.039 ± 1.681 | 24.039 ± 1.681 |

Excess over the DP value, as % of the DP value (mean over seeds):

| strategy | c = 0 | c = 0.0005 | c = 0.001 | c = 0.002 | c = 0.005 | c = 0.01 |
|---|---|---|---|---|---|---|
| net: band | +0.06% | +0.03% | +0.04% | +0.06% | +0.21% | +0.17% |
| net: recurrent | +1.28% | +1.35% | +1.61% | +2.17% | +3.50% | +4.71% |
| net: markov | +0.49% | +0.81% | +1.44% | +2.83% | +6.26% | +9.90% |
| Whalley-Wilmott | - | +1.28% | +1.47% | +1.72% | +2.66% | +4.93% |
| Leland delta | - | +0.57% | +1.42% | +3.45% | +9.47% | +17.41% |
| BS delta | +0.10% | +0.71% | +1.81% | +4.59% | +14.38% | +31.65% |
| variance-optimal | +0.10% | - | - | - | - | - |

## E3  Training-set size (recurrent net, c = 0.002)

DP value 3.177

| training paths | in-sample risk | out-of-sample risk | optimism |
|---|---|---|---|
| 1,024 | 3.222 ± 0.030 | 3.266 ± 0.029 | 0.044 ± 0.044 |
| 4,096 | 3.235 ± 0.009 | 3.261 ± 0.025 | 0.026 ± 0.027 |
| 16,384 | 3.242 ± 0.005 | 3.246 ± 0.005 | 0.004 ± 0.002 |
| 131,072 | 3.245 ± 0.005 | 3.246 ± 0.005 | 0.001 ± 0.002 |

## E4  Heston, no costs: indifference price

Heston model price: trained world 2.672, alternative world 2.439

| strategy | trained world | alternative world (xi, rho changed) |
|---|---|---|
| model: no hedge | 15.133 ± 0.696 | 7.625 ± 0.841 |
| model: Heston delta | 3.026 ± 0.003 | 3.227 ± 0.007 |
| model: min-variance delta | 2.904 ± 0.002 | 2.861 ± 0.006 |
| net: stock only | 2.914 ± 0.005 | 2.881 ± 0.020 |
| model: delta + variance swap | 2.772 ± 0.002 | 2.543 ± 0.001 |
| net: stock + variance swap | 2.789 ± 0.007 | 2.577 ± 0.001 |
| oracle: Heston delta | - | 3.583 ± 0.008 |
| oracle: min-variance delta | - | 2.715 ± 0.005 |
| oracle: delta + variance swap | - | 2.518 ± 0.001 |
