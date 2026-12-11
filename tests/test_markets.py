import numpy as np

from hedgelab.heston import lewis
from hedgelab.markets import BSMarket, HestonMarket


def test_gbm_is_a_martingale_with_right_variance():
    m = BSMarket()
    P = m.simulate(400_000, np.random.default_rng(0))
    assert P.shape == (400_000, m.n_steps + 1)
    assert abs(P[:, -1].mean() - m.S0) < 4 * P[:, -1].std() / np.sqrt(len(P))
    r = np.diff(np.log(P), axis=1)
    assert abs(r.std() - m.sigma * np.sqrt(m.dt)) < 1e-4


def test_heston_qe_is_martingale_and_prices_match_lewis():
    m = HestonMarket()
    S, v, I = m.simulate(200_000, np.random.default_rng(1))
    se = S[:, -1].std() / np.sqrt(len(S))
    assert abs(S[:, -1].mean() - m.S0) < 4 * se
    # E[v_T] = theta + (v0 - theta) e^{-kappa T}; here v0 = theta, so also check a v0 != theta case
    assert np.all(v >= 0)
    for K in (95.0, 100.0, 105.0):
        Z = np.maximum(S[:, -1] - K, 0)
        ref = lewis(m.S0, K, m.v0, m.T, m.kappa, m.theta, m.xi, m.rho)
        assert abs(Z.mean() - ref) < 4 * Z.std() / np.sqrt(len(Z))


def test_heston_variance_mean_reverts_and_swap_is_martingale():
    from dataclasses import replace

    m = replace(HestonMarket(), v0=0.09, T=0.5, n_steps=20)
    S, v, I = m.simulate(200_000, np.random.default_rng(2))
    Ev = m.theta + (m.v0 - m.theta) * np.exp(-m.kappa * m.T)
    assert abs(v[:, -1].mean() - Ev) < 4 * v[:, -1].std() / np.sqrt(len(v))
    V0 = m.var_swap_value(m.v0, 0.0, m.T)
    VT = m.var_swap_value(v[:, -1], I[:, -1], 0.0)
    assert abs(VT.mean() - V0) < 4 * VT.std() / np.sqrt(len(VT))
