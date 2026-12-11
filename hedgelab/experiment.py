"""The experiments behind the README. Every number in results/ is produced here.

E1  no costs, quadratic objective: does a network recover the exact discrete-time
    variance-optimal hedge (and the Black-Scholes price as the learned initial capital)?
E2  proportional costs, entropic risk: networks (markov / recurrent / band) vs the exact
    dynamic-programming optimum, Black-Scholes delta, Leland and Whalley-Wilmott.
E3  finite training data: in-sample risk is optimistic; how big is the gap?
E4  Heston, zero costs: one instrument (incomplete market) vs stock + variance swap
    (complete), against model hedges; then the same hedges in a *different* Heston market.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace

import numpy as np

from . import bs, dp, hedging, risk
from .markets import BSMarket, HestonMarket

K = 100.0
LAM = 1.0
COSTS = [0.0, 0.0005, 0.001, 0.002, 0.005, 0.01]
KINDS = ["markov", "recurrent", "band"]
SIZES = [1024, 4096, 16384, 131072]
SIZE_COST = 0.002
HESTON_ALT = dict(xi=1.0, rho=-0.9)   # the "wrong world" for E4


def _init_worker():
    import torch

    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"


def _bs_sets(seed, n_train, n_test, mkt=BSMarket()):
    tr = mkt.simulate(n_train, np.random.default_rng(1000 + seed))
    te = mkt.simulate(n_test, np.random.default_rng(2000 + seed))
    return tr, te


def _heston_sets(seed, n_train, n_test, mkt):
    tr = mkt.simulate(n_train, np.random.default_rng(3000 + seed))
    te = mkt.simulate(n_test, np.random.default_rng(4000 + seed))
    return tr, te


# ----------------------------------------------------------------------------- workers
def task_bs(args):
    """Train one network on BS paths; return test losses' summary and a policy map."""
    from . import deep

    seed, kind, cost, objective, n_train, n_test, steps = args
    mkt = BSMarket()
    tr_p, te_p = _bs_sets(seed, n_train, n_test, mkt)
    tr = deep.bs_data(tr_p, K, mkt.sigma, mkt.times(), mkt.T)
    te = deep.bs_data(te_p, K, mkt.sigma, mkt.times(), mkt.T)
    cfg = deep.TrainConfig(kind=kind, objective=objective, lam=LAM, cost=cost, steps=steps, seed=seed)
    t0 = time.time()
    pol, hist, p0 = deep.train(tr, cfg)
    out = dict(seed=seed, kind=kind, cost=cost, objective=objective, n_train=n_train,
               train_seconds=time.time() - t0, p0=p0, hist=hist[::20].tolist())
    for name, data, paths in [("test", te, te_p), ("train", tr, tr_p)]:
        pos = deep.positions(pol, data)[..., 0]
        L = hedging.hedge_loss(paths, pos, data.payoff.numpy(), cost)
        out[name] = _summ(L)
        if name == "test":
            out["test"]["turnover"] = float(np.mean(np.abs(np.diff(np.concatenate(
                [np.zeros((pos.shape[0], 1)), pos], 1), axis=1)).sum(1)))
            if objective == "mse":
                star = hedging.variance_optimal_positions(paths, K, mkt.sigma, mkt.times(), mkt.T)
                delta = hedging.bs_delta_positions(paths, K, mkt.sigma, mkt.times(), mkt.T)
                out["policy_rmse_vs_optimal"] = float(np.sqrt(np.mean((pos - star) ** 2)))
                out["bs_delta_rmse_vs_optimal"] = float(np.sqrt(np.mean((delta - star) ** 2)))
    if seed == 0 and objective == "entropic" and n_train == max(SIZES):
        out["policy_map"] = policy_map(pol, kind, mkt)
    return out


def policy_map(pol, kind, mkt, k=15, n_s=61, n_d=201):
    """New position as a function of (spot, previous position) at hedging date k."""
    import torch

    from . import deep

    S = np.linspace(90, 110, n_s)
    d = np.linspace(-0.05, 1.05, n_d)
    SS, DD = np.meshgrid(S, d, indexing="ij")
    tau = mkt.T - k * mkt.dt
    feats = np.stack([np.log(SS / K) / (mkt.sigma * np.sqrt(mkt.T)), np.full_like(SS, tau / mkt.T)], -1)
    x = deep.to_t(feats.reshape(-1, 2))
    prev = deep.to_t(DD.reshape(-1, 1))
    with torch.no_grad():
        if kind == "markov":
            new = pol.net(x)
        elif kind == "recurrent":
            new = prev + pol.net(torch.cat([x, prev], 1))
        else:
            ab = torch.nn.functional.softplus(pol.net(x))
            c = deep.to_t(bs.call_delta(SS, K, mkt.sigma, tau).reshape(-1, 1))
            new = torch.minimum(torch.maximum(prev, c - ab[:, :1]), c + ab[:, 1:])
    new = new.numpy().reshape(n_s, n_d)
    # no-trade region: previous positions the policy leaves (almost) unchanged
    still = np.abs(new - DD) < 2e-3
    lo = np.array([d[r].min() if r.any() else np.nan for r in still])
    hi = np.array([d[r].max() if r.any() else np.nan for r in still])
    return dict(S=S.tolist(), lo=lo.tolist(), hi=hi.tolist(), k=k)


def task_heston(args):
    from . import deep

    seed, two, n_train, n_test, steps = args
    mkt = HestonMarket()
    alt = replace(mkt, **HESTON_ALT)
    (trS, trv, trI), (teS, tev, teI) = _heston_sets(seed, n_train, n_test, mkt)
    tr = deep.heston_data(mkt, trS, trv, trI, K, two)
    cfg = deep.TrainConfig(kind="markov", objective="entropic", lam=LAM, cost=0.0, steps=steps, seed=seed)
    t0 = time.time()
    pol, hist, _ = deep.train(tr, cfg)
    out = dict(seed=seed, two=two, train_seconds=time.time() - t0, hist=hist[::20].tolist())
    for name, m in [("test", mkt), ("alt", alt)]:
        S, v, I = (teS, tev, teI) if name == "test" else alt.simulate(n_test, np.random.default_rng(5000 + seed))
        # the hedger keeps using its own (trained-in) model of the swap: the swap's
        # *market* value follows the true dynamics, which is what P&L is made of
        data = deep.heston_data(m, S, v, I, K, two)
        pos = deep.positions(pol, data)
        instr = [(data.extra[0].numpy(), pos[..., 1])] if two else None
        out[name] = _summ(hedging.hedge_loss(S, pos[..., 0], data.payoff.numpy(), 0.0, instr))
    return out


def _summ(L):
    return dict(entropic=float(risk.entropic(L, LAM)), entropic_se=float(risk.entropic_se(L, LAM)),
                mean=float(L.mean()), std=float(L.std()), cvar95=float(risk.cvar(L, 0.95)))


# ----------------------------------------------------------------------------- main-process baselines
def bs_baselines(seeds, n_test, costs, sols):
    mkt = BSMarket()
    rows = []
    for seed in seeds:
        _, P = _bs_sets(seed, 1, n_test, mkt)
        Z = np.maximum(P[:, -1] - K, 0)
        times = mkt.times()
        for c in costs:
            strat = {
                "no hedge": np.zeros((P.shape[0], mkt.n_steps)),
                "BS delta": hedging.bs_delta_positions(P, K, mkt.sigma, times, mkt.T),
                "DP optimal": sols[c].run(P),
            }
            if c > 0:
                strat["Leland delta"] = hedging.bs_delta_positions(
                    P, K, bs.leland_sigma(mkt.sigma, c, mkt.dt), times, mkt.T)
                strat["Whalley-Wilmott"] = hedging.ww_positions(P, K, mkt.sigma, times, mkt.T, c, LAM)
            else:
                strat["variance-optimal"] = hedging.variance_optimal_positions(P, K, mkt.sigma, times, mkt.T)
            for name, pos in strat.items():
                L = hedging.hedge_loss(P, pos, Z, c)
                rows.append(dict(seed=seed, cost=c, strategy=name, **_summ(L)))
    return rows


def heston_baselines(seeds, n_test):
    from .heston import HestonGreekGrid, lewis

    mkt = HestonMarket()
    alt = replace(mkt, **HESTON_ALT)
    grid = HestonGreekGrid(mkt, K)
    grid_alt = HestonGreekGrid(alt, K)
    rows = []
    for seed in seeds:
        for world, m, rng_seed in [("test", mkt, 4000 + seed), ("alt", alt, 5000 + seed)]:
            S, v, I = m.simulate(n_test, np.random.default_rng(rng_seed))
            Z = np.maximum(S[:, -1] - K, 0)
            V = m.var_swap_value(v, I, m.T - m.times()[None, :])
            for model_name, g, mm in [("model", grid, mkt)] + ([("oracle", grid_alt, alt)] if world == "alt" else []):
                n = m.n_steps
                d = np.stack([g(k, S[:, k], v[:, k], 1) for k in range(n)], 1)
                cv = np.stack([g(k, S[:, k], v[:, k], 2) for k in range(n)], 1)
                dmv = d + mm.rho * mm.xi * cv / S[:, :-1]
                q = cv / np.array([m.var_swap_dv(m.T - t) for t in m.times()[:-1]])[None, :]
                strat = {"Heston delta": (d, None), "min-variance delta": (dmv, None),
                         "delta + variance swap": (d, [(V, q)])}
                if model_name == "model":
                    strat["no hedge"] = (np.zeros_like(d), None)
                for name, (pos, instr) in strat.items():
                    L = hedging.hedge_loss(S, pos, Z, 0.0, instr)
                    rows.append(dict(seed=seed, world=world, params=model_name, strategy=name, **_summ(L)))
    prices = dict(test=float(lewis(100.0, K, mkt.v0, mkt.T, mkt.kappa, mkt.theta, mkt.xi, mkt.rho)),
                  alt=float(lewis(100.0, K, alt.v0, alt.T, alt.kappa, alt.theta, alt.xi, alt.rho)))
    return rows, prices


def _cached(cache_dir, key, fn, *args):
    """Run fn(*args) unless its result is already on disk (lets a long run resume)."""
    import json

    if cache_dir is None:
        return fn(*args)
    path = os.path.join(cache_dir, key + ".json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    out = fn(*args)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f)
    os.replace(tmp, path)
    return out


def _key(prefix, args):
    return prefix + "_" + "_".join(str(a) for a in args)


def run(seeds=range(4), n_train=131072, n_test=262144, steps=2000, workers=4, quick=False, log=print,
        cache_dir=None):
    t_start = time.time()
    costs = COSTS
    sizes = SIZES
    if quick:
        costs, sizes, n_train, n_test, steps = [0.0, 0.002], [1024, 8192], 8192, 16384, 60
    mkt = BSMarket()
    res = dict(config=dict(seeds=list(seeds), n_train=n_train, n_test=n_test, steps=steps, lam=LAM, K=K,
                           costs=costs, sizes=sizes, bs=asdict(mkt), heston=asdict(HestonMarket()),
                           heston_alt=HESTON_ALT, quick=quick))
    sizes = [s for s in sizes if s != n_train] + [n_train]

    log("solving dynamic programmes ...")
    sols = {c: dp.solve(mkt, K, c, LAM, nx=401 if quick else 1601) for c in costs}
    res["dp"] = {str(c): dict(price=s.price, b_lo=s.b_lo[[0, 15, 25]].tolist(), b_hi=s.b_hi[[0, 15, 25]].tolist(),
                              x=s.x.tolist()) for c, s in sols.items()}
    res["bs_price"] = float(bs.call_price(mkt.S0, K, mkt.sigma, mkt.T))

    tasks = [(s, "markov", 0.0, "mse", n_train, n_test, steps) for s in seeds]
    tasks += [(s, k, c, "entropic", n_train, n_test, steps) for s in seeds for c in costs for k in KINDS]
    tasks += [(s, "recurrent", SIZE_COST, "entropic", n, n_test, steps) for s in seeds for n in sizes[:-1]]
    htasks = [(s, two, n_train, n_test, steps) for s in seeds for two in (False, True)]
    log(f"{len(tasks)} BS trainings + {len(htasks)} Heston trainings on {workers} workers")
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
    with ProcessPoolExecutor(workers, initializer=_init_worker) as ex:
        hfut = [ex.submit(_cached, cache_dir, _key("heston", a), task_heston, a) for a in htasks]
        bfut = [ex.submit(_cached, cache_dir, _key("bs", a), task_bs, a) for a in tasks]
        res["bs_baselines"] = _cached(cache_dir, _key("bsbase", [len(seeds), n_test] + costs),
                                      bs_baselines, list(seeds), n_test, costs, sols)
        log(f"  BS baselines done ({time.time() - t_start:.0f}s)")
        res["heston_baselines"], res["heston_prices"] = _cached(
            cache_dir, _key("hestonbase", [len(seeds), n_test]), heston_baselines, list(seeds), n_test)
        log(f"  Heston baselines done ({time.time() - t_start:.0f}s)")
        res["deep_bs"] = []
        for i, f in enumerate(bfut):
            res["deep_bs"].append(f.result())
            if (i + 1) % 10 == 0:
                log(f"  {i + 1}/{len(bfut)} BS nets ({time.time() - t_start:.0f}s)")
        res["deep_heston"] = [f.result() for f in hfut]
    res["elapsed_seconds"] = time.time() - t_start
    return res
