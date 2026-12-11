"""Draw the README figures from results/results.json."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from hedgelab import bs, dp, hedging, report, risk  # noqa: E402
from hedgelab.markets import BSMarket  # noqa: E402

C = dict(blue="#257de0", orange="#f47230", aqua="#00b894", yellow="#f2a600", magenta="#ee7fac",
         green="#008a17", violet="#6a4ce2", red="#ec4647", grey="#666666", ink="#191919")
STRAT_COL = {"DP optimal": C["ink"], "net: band": C["aqua"], "net: recurrent": C["magenta"],
             "net: markov": C["violet"], "Whalley-Wilmott": C["orange"], "Leland delta": C["yellow"],
             "BS delta": C["blue"]}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "axes.labelcolor": C["ink"], "xtick.color": C["grey"],
                     "ytick.color": C["grey"], "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "lines.linewidth": 2, "legend.frameon": False, "figure.dpi": 130})

res_path = sys.argv[1] if len(sys.argv) > 1 else "results/results.json"
outdir = sys.argv[2] if len(sys.argv) > 2 else "figures"
os.makedirs(outdir, exist_ok=True)
res = json.load(open(res_path))
T = report.tables(res)
mkt = BSMarket()
K = res["config"]["K"]
lam = res["config"]["lam"]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, name), bbox_inches="tight")
    plt.close(fig)


# 1. policy bands at c = 0.002, date 15 ---------------------------------------------------
cost = 0.002
k = 15
d = res["dp"][str(cost)]
x = np.array(d["x"])
S_dp = np.exp(x)
sel = (S_dp > 90) & (S_dp < 110)
fig, ax = plt.subplots(figsize=(7.2, 4.4))
ax.fill_between(S_dp[sel], np.array(d["b_lo"][1])[sel], np.array(d["b_hi"][1])[sel], color=C["ink"], alpha=0.12,
                lw=0, label="exact optimum (DP): no-trade band")
ax.plot(S_dp[sel], np.array(d["b_lo"][1])[sel], color=C["ink"], lw=1.2)
ax.plot(S_dp[sel], np.array(d["b_hi"][1])[sel], color=C["ink"], lw=1.2)
S = np.linspace(90, 110, 200)
tau = mkt.T - k * mkt.dt
delta = bs.call_delta(S, K, mkt.sigma, tau)
h = bs.ww_halfwidth(S, K, mkt.sigma, tau, cost, lam)
ax.plot(S, delta, color=C["blue"], lw=1.5, label="Black-Scholes delta")
ax.plot(S, delta - h, color=C["orange"], ls="--", lw=1.5, label="Whalley-Wilmott band")
ax.plot(S, delta + h, color=C["orange"], ls="--", lw=1.5)
for r in res["deep_bs"]:
    if r.get("policy_map") and r["cost"] == cost and r["kind"] in ("band", "recurrent"):
        pm = r["policy_map"]
        col = STRAT_COL["net: " + r["kind"]]
        ax.plot(pm["S"], pm["lo"], color=col, lw=1.6, ls=":" if r["kind"] == "recurrent" else "-",
                label=f"network ({r['kind']}): learned band")
        ax.plot(pm["S"], pm["hi"], color=col, lw=1.6, ls=":" if r["kind"] == "recurrent" else "-")
ax.set_xlabel("spot S")
ax.set_ylabel("position (shares per option)")
ax.set_title(f"Where not to trade: cost {cost:.1%} of notional, day {k} of {mkt.n_steps}", loc="left")
ax.legend(fontsize=8.5, loc="upper left")
save(fig, "policy_bands.png")

# 2. cost sweep: excess over DP -------------------------------------------------------------
costs = sorted({c for c, _ in T["e2"]})
fig, ax = plt.subplots(figsize=(7.2, 4.2))
for s, col in STRAT_COL.items():
    if s == "DP optimal":
        continue
    cs = [c for c in costs if (c, s) in T["e2"]]
    ex = [100 * (np.mean(T["e2"][(c, s)]) / T["dp_price"][c] - 1) for c in cs]
    ax.plot([c * 1e4 for c in cs], np.maximum(ex, 0.02), marker="o", ms=5, color=col, label=s,
            ls=":" if s.startswith("net") is False else "-")
ax.set_xlabel("proportional cost (basis points of notional)")
ax.set_ylabel("indifference price above exact optimum (%)")
ax.set_yscale("log")
ax.set_ylim(0.02, 50)
ax.set_title("Price a hedger must charge, relative to the exact optimum", loc="left")
ax.legend(fontsize=8.5, ncol=2)
save(fig, "cost_sweep.png")

# 3. band width scaling --------------------------------------------------------------------
cs = [c for c in costs if c > 0]
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for j, (date, col) in enumerate([(0, C["blue"]), (15, C["aqua"])]):
    i = np.argmin(np.abs(np.array(res["dp"][str(cs[0])]["x"]) - np.log(100)))
    row = 0 if date == 0 else 1
    w = [0.5 * (res["dp"][str(c)]["b_hi"][row][i] - res["dp"][str(c)]["b_lo"][row][i]) for c in cs]
    ww = [float(bs.ww_halfwidth(100, K, mkt.sigma, mkt.T - date * mkt.dt, c, lam)) for c in cs]
    ax.loglog(cs, w, marker="o", ms=6, color=col, label=f"exact DP, day {date}")
    ax.loglog(cs, ww, ls="--", color=col, lw=1.4, label=f"Whalley-Wilmott, day {date}")
    lo_s = np.log(w[1] / w[0]) / np.log(cs[1] / cs[0])
    hi_s = np.log(w[-1] / w[-2]) / np.log(cs[-1] / cs[-2])
    ax.annotate(f"local slope {lo_s:.2f} -> {hi_s:.2f}", (cs[-1], w[-1]), textcoords="offset points",
                xytext=(-150, -20 if j == 0 else 10), color=col, fontsize=8.5)
ax.set_xlabel("proportional cost")
ax.set_ylabel("half-width of no-trade band at S = K")
ax.set_title("Band width vs cost (continuous-time theory: slope 1/3)", loc="left")
ax.legend(fontsize=8.5, loc="upper left")
save(fig, "band_scaling.png")

# 4. training-set size ---------------------------------------------------------------------
ns = sorted(T["e3"], key=int)
fig, ax = plt.subplots(figsize=(6.4, 4.2))
tr = np.array([np.mean(T["e3"][n]["train"]) for n in ns])
te = np.array([np.mean(T["e3"][n]["test"]) for n in ns])
nn = [int(n) for n in ns]
ax.semilogx(nn, te, marker="o", ms=6, color=C["orange"], label="out of sample (fresh paths)")
ax.semilogx(nn, tr, marker="o", ms=6, color=C["blue"], label="in sample (training paths)")
ax.axhline(T["dp_price"][0.002], color=C["ink"], lw=1.2, ls="--", label="exact optimum (DP)")
ax.set_xlabel("number of training paths")
ax.set_ylabel("indifference price (entropic risk)")
ax.set_title("Recurrent network, cost 0.2%: in-sample risk flatters", loc="left")
ax.legend(fontsize=8.5)
save(fig, "sample_size.png")

# 5. Heston -----------------------------------------------------------------------------------
names = ["model: Heston delta", "model: min-variance delta", "net: stock only",
         "model: delta + variance swap", "net: stock + variance swap"]
labels = ["Heston delta", "min-variance delta", "network, stock only",
          "delta + variance swap", "network, stock + var swap"]
cols = [C["blue"], C["violet"], C["magenta"], C["orange"], C["aqua"]]
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=True)
for ax, world, title in [(axes[0], "test", "trained world"), (axes[1], "alt", "different world (vol-of-vol 1.0, rho -0.9)")]:
    p = T["heston_prices"][world]
    vals = [np.mean(T["e4"][(world, n)]) - p for n in names]
    ax.barh(range(len(names)), vals, color=cols, height=0.6)
    if world == "alt":
        o = np.mean(T["e4"][("alt", "oracle: delta + variance swap")]) - p
        ax.axvline(o, color=C["ink"], ls="--", lw=1.2)
        ax.annotate("oracle delta + var swap", (o, 4.4), fontsize=8, color=C["ink"], xytext=(3, 0),
                    textcoords="offset points")
    for i, v in enumerate(vals):
        ax.annotate(f"{v:.2f}", (v, i), xytext=(3, -3), textcoords="offset points", fontsize=8, color=C["ink"])
    ax.set_yticks(range(len(names)), labels)
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_xlabel("indifference price minus Heston price")
    ax.grid(axis="y", visible=False)
axes[0].invert_yaxis()
save(fig, "heston.png")

# 6. loss distributions at c = 0.002 (recomputed; DP on a coarser grid for speed) --------------
rng = np.random.default_rng(123)
P = mkt.simulate(200_000, rng)
Z = np.maximum(P[:, -1] - K, 0)
sol = dp.solve(mkt, K, cost, lam, nx=801)
tm = mkt.times()
strategies = {"exact optimum (DP)": (sol.run(P), C["ink"]),
              "Whalley-Wilmott band": (hedging.ww_positions(P, K, mkt.sigma, tm, mkt.T, cost, lam), C["orange"]),
              "Black-Scholes delta": (hedging.bs_delta_positions(P, K, mkt.sigma, tm, mkt.T), C["blue"])}
fig, ax = plt.subplots(figsize=(7.2, 4.0))
bins = np.linspace(0, 6, 121)
for name, (pos, col) in strategies.items():
    L = hedging.hedge_loss(P, pos, Z, cost)
    ax.hist(L, bins=bins, histtype="step", lw=1.8, color=col, density=True,
            label=f"{name}: mean {L.mean():.2f}, sd {L.std():.2f}, risk {risk.entropic(L, lam):.2f}")
ax.set_xlabel("hedging loss of the short call (payoff - trading gains + costs)")
ax.set_ylabel("density")
ax.set_title("Loss distributions, cost 0.2%", loc="left")
ax.legend(fontsize=8)
save(fig, "loss_distributions.png")

# 7. training curves -----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.4, 4.0))
for r in res["deep_bs"]:
    if r["seed"] == 0 and r["cost"] == cost and r["objective"] == "entropic" and r["n_train"] == res["config"]["n_train"]:
        hst = np.array(r["hist"])
        ax.plot(np.arange(len(hst)) * 20, hst, color=STRAT_COL["net: " + r["kind"]], lw=1.4, label=r["kind"])
ax.axhline(T["dp_price"][cost], color=C["ink"], ls="--", lw=1.2, label="exact optimum")
ax.set_ylim(T["dp_price"][cost] - 0.1, T["dp_price"][cost] + 0.6)
ax.set_xlabel("training step")
ax.set_ylabel("minibatch entropic risk")
ax.set_title("Training, cost 0.2% (seed 0)", loc="left")
ax.legend(fontsize=8.5)
save(fig, "training_curves.png")
print("figures written to", outdir)
