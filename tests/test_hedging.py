import numpy as np

from hedgelab import bs, hedging
from hedgelab.markets import BSMarket


def test_hedge_loss_accounting_by_hand():
    S = np.array([[100.0, 102.0, 99.0]])
    pos = np.array([[0.5, 0.8]])
    payoff = np.array([0.0])
    gains = 0.5 * 2 + 0.8 * (-3)
    costs = 0.01 * (100 * 0.5 + 102 * 0.3)
    assert np.isclose(hedging.hedge_loss(S, pos, payoff, 0.01)[0], -gains + costs)
    V = np.array([[1.0, 2.0, 4.0]])
    q = np.array([[1.0, -1.0]])
    assert np.isclose(hedging.hedge_loss(S, pos, payoff, 0.0, [(V, q)])[0], -gains - (1 - 2))


def test_band_positions_only_trade_to_the_edge():
    S = np.ones((1, 4))
    centre = np.array([[0.5, 0.5, 0.9, 0.2]])
    h = np.full_like(centre, 0.1)
    pos = hedging.band_positions(S, centre, h)
    assert np.allclose(pos, [[0.4, 0.4, 0.8, 0.3]])


def test_variance_optimal_hedge_matches_regression_and_beats_delta():
    m = BSMarket(n_steps=6, T=6 / 252)
    K, rng = 100.0, np.random.default_rng(0)
    P = m.simulate(400_000, rng)
    t = m.times()
    star = hedging.variance_optimal_positions(P, K, m.sigma, t, m.T)
    # regression check at one date: phi = Cov(dC, dS | S) / Var(dS | S), local in S
    k = 3
    C1 = bs.call_price(P[:, k + 1], K, m.sigma, m.T - t[k + 1])
    sel = np.abs(P[:, k] - 100.0) < 0.05
    dS, dC = P[sel, k + 1] - P[sel, k], C1[sel]
    phi_mc = np.cov(dC, dS)[0, 1] / dS.var(ddof=1)
    assert abs(phi_mc - star[sel, k].mean()) < 0.01
    Z = np.maximum(P[:, -1] - K, 0)
    d = hedging.bs_delta_positions(P, K, m.sigma, t, m.T)
    assert hedging.hedge_loss(P, star, Z).var() <= hedging.hedge_loss(P, d, Z).var()
