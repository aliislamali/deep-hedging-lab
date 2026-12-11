"""Turn results.json into the markdown tables quoted in the README."""
from __future__ import annotations

from collections import defaultdict

import numpy as np


def _ms(xs, fmt="{:.3f}"):
    xs = np.asarray(xs, float)
    if len(xs) == 1:
        return fmt.format(xs[0])
    return (fmt + " ± " + fmt).format(xs.mean(), xs.std(ddof=1))


def tables(res):
    T = {}
    costs = res["config"]["costs"]
    dp_price = {float(c): v["price"] for c, v in res["dp"].items()}
    T["bs_price"] = res["bs_price"]
    T["dp_price"] = dp_price

    # E1
    e1 = [r for r in res["deep_bs"] if r["objective"] == "mse"]
    base0 = [r for r in res["bs_baselines"] if r["cost"] == 0.0]
    T["e1"] = dict(
        p0=[r["p0"] for r in e1],
        net_std=[r["test"]["std"] for r in e1],
        net_rmse=[r["policy_rmse_vs_optimal"] for r in e1],
        delta_rmse=[r["bs_delta_rmse_vs_optimal"] for r in e1],
        opt_std=[r["std"] for r in base0 if r["strategy"] == "variance-optimal"],
        delta_std=[r["std"] for r in base0 if r["strategy"] == "BS delta"],
    )

    # E2: indifference price (entropic risk) by cost and strategy
    big = max(res["config"]["sizes"] + [res["config"]["n_train"]])
    e2 = defaultdict(list)
    for r in res["bs_baselines"]:
        e2[(r["cost"], r["strategy"])].append(r["entropic"])
    for r in res["deep_bs"]:
        if r["objective"] == "entropic" and r["n_train"] == res["config"]["n_train"]:
            e2[(r["cost"], "net: " + r["kind"])].append(r["test"]["entropic"])
    T["e2"] = dict(e2)

    # E3: training-set size
    e3 = defaultdict(lambda: dict(train=[], test=[]))
    for r in res["deep_bs"]:
        if r["objective"] == "entropic" and r["kind"] == "recurrent" and r["cost"] == 0.002:
            e3[r["n_train"]]["train"].append(r["train"]["entropic"])
            e3[r["n_train"]]["test"].append(r["test"]["entropic"])
    T["e3"] = dict(e3)

    # E4
    e4 = defaultdict(list)
    for r in res["heston_baselines"]:
        e4[(r["world"], r["params"] + ": " + r["strategy"])].append(r["entropic"])
    for r in res["deep_heston"]:
        name = "net: stock + variance swap" if r["two"] else "net: stock only"
        e4[("test", name)].append(r["test"]["entropic"])
        e4[("alt", name)].append(r["alt"]["entropic"])
    T["e4"] = dict(e4)
    T["heston_prices"] = res["heston_prices"]
    return T


def summary_markdown(res):
    T = tables(res)
    out = []
    e1 = T["e1"]
    out.append("## E1  No costs, quadratic objective (Black-Scholes, 30 daily rebalances)\n")
    out.append(f"Black-Scholes price {T['bs_price']:.4f}\n")
    out.append("| quantity | network | exact optimum | BS delta |\n|---|---|---|---|")
    out.append(f"| initial capital p0 | {_ms(e1['p0'], '{:.4f}')} | {T['bs_price']:.4f} | - |")
    out.append(f"| std of hedging error | {_ms(e1['net_std'], '{:.4f}')} | {_ms(e1['opt_std'], '{:.4f}')} | {_ms(e1['delta_std'], '{:.4f}')} |")
    out.append(f"| RMS distance to optimal hedge | {_ms(e1['net_rmse'], '{:.4f}')} | 0 | {_ms(e1['delta_rmse'], '{:.4f}')} |\n")

    out.append("## E2  Proportional costs, entropic risk (lambda = 1): indifference price on test paths\n")
    costs = sorted({c for c, _ in T["e2"]})
    strats = ["DP optimal", "net: band", "net: recurrent", "net: markov", "Whalley-Wilmott",
              "Leland delta", "BS delta", "variance-optimal", "no hedge"]
    out.append("| strategy | " + " | ".join(f"c = {c:g}" for c in costs) + " |")
    out.append("|---|" + "---|" * len(costs))
    out.append("| DP value (grid) | " + " | ".join(f"{T['dp_price'][c]:.3f}" for c in costs) + " |")
    for s in strats:
        cells = [(_ms(T["e2"][(c, s)]) if (c, s) in T["e2"] else "-") for c in costs]
        out.append(f"| {s} | " + " | ".join(cells) + " |")
    out.append("\nExcess over the DP value, as % of the DP value (mean over seeds):\n")
    out.append("| strategy | " + " | ".join(f"c = {c:g}" for c in costs) + " |")
    out.append("|---|" + "---|" * len(costs))
    for s in strats[1:-1]:
        cells = []
        for c in costs:
            if (c, s) in T["e2"]:
                cells.append(f"{100 * (np.mean(T['e2'][(c, s)]) / T['dp_price'][c] - 1):+.2f}%")
            else:
                cells.append("-")
        out.append(f"| {s} | " + " | ".join(cells) + " |")

    out.append("\n## E3  Training-set size (recurrent net, c = 0.002)\n")
    out.append(f"DP value {T['dp_price'].get(0.002, float('nan')):.3f}\n")
    out.append("| training paths | in-sample risk | out-of-sample risk | optimism |\n|---|---|---|---|")
    for n in sorted(T["e3"]):
        tr, te = np.array(T["e3"][n]["train"]), np.array(T["e3"][n]["test"])
        out.append(f"| {n:,} | {_ms(tr)} | {_ms(te)} | {_ms(te - tr)} |")

    out.append("\n## E4  Heston, no costs: indifference price\n")
    hp = T["heston_prices"]
    out.append(f"Heston model price: trained world {hp['test']:.3f}, alternative world {hp['alt']:.3f}\n")
    names = ["model: no hedge", "model: Heston delta", "model: min-variance delta", "net: stock only",
             "model: delta + variance swap", "net: stock + variance swap",
             "oracle: Heston delta", "oracle: min-variance delta", "oracle: delta + variance swap"]
    out.append("| strategy | trained world | alternative world (xi, rho changed) |\n|---|---|---|")
    for nm in names:
        a = _ms(T["e4"][("test", nm)]) if ("test", nm) in T["e4"] else "-"
        b = _ms(T["e4"][("alt", nm)]) if ("alt", nm) in T["e4"] else "-"
        out.append(f"| {nm} | {a} | {b} |")
    return "\n".join(out) + "\n"
