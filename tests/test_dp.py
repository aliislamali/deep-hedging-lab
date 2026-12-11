import numpy as np
import pytest

from hedgelab import bs, dp, hedging, risk
from hedgelab.markets import BSMarket

M = BSMarket(n_steps=10, T=10 / 252)
K = 100.0


@pytest.fixture(scope="module")
def paths():
    return M.simulate(200_000, np.random.default_rng(0))


@pytest.fixture(scope="module")
def sols():
    return {c: dp.solve(M, K, c, 1.0, nx=801) for c in (0.0, 0.002, 0.01)}


def test_dp_value_equals_monte_carlo_value_of_its_policy(paths, sols):
    Z = np.maximum(paths[:, -1] - K, 0)
    for c, s in sols.items():
        L = hedging.hedge_loss(paths, s.run(paths), Z, c)
        assert abs(risk.entropic(L, 1.0) - s.price) < 4 * risk.entropic_se(L, 1.0) + 2e-3


def test_dp_beats_every_other_strategy(paths, sols):
    Z = np.maximum(paths[:, -1] - K, 0)
    t = M.times()
    for c, s in sols.items():
        best = risk.entropic(hedging.hedge_loss(paths, s.run(paths), Z, c), 1.0)
        others = [hedging.bs_delta_positions(paths, K, M.sigma, t, M.T),
                  0.9 * hedging.bs_delta_positions(paths, K, M.sigma, t, M.T)]
        if c > 0:
            others.append(hedging.ww_positions(paths, K, M.sigma, t, M.T, c, 1.0))
        for pos in others:
            assert risk.entropic(hedging.hedge_loss(paths, pos, Z, c), 1.0) > best - 1e-3


def test_band_structure(sols):
    s0, s1, s2 = sols[0.0], sols[0.002], sols[0.01]
    i = np.argmin(np.abs(s0.x - np.log(100)))
    # no costs: band collapses and sits close to the Black-Scholes delta
    assert np.all(np.abs(s0.b_hi - s0.b_lo) < 1e-9)
    assert abs(s0.b_lo[3, i] - bs.call_delta(100, K, M.sigma, M.T - 3 * M.dt)) < 0.02
    # costs: band is non-empty and widens with cost
    w1 = s1.b_hi[3, i] - s1.b_lo[3, i]
    w2 = s2.b_hi[3, i] - s2.b_lo[3, i]
    assert 0 < w1 < w2
    assert np.all(s1.b_hi >= s1.b_lo - 1e-9)
    # price increases with cost and exceeds the Black-Scholes price
    assert bs.call_price(100, K, M.sigma, M.T) < s0.price < s1.price < s2.price


def test_policy_is_clip_to_band(sols):
    s = sols[0.002]
    S = np.full(5, 100.0)
    prev = np.array([-0.2, 0.3, 0.5, 0.7, 1.2])
    new = s.policy(2, S, prev)
    lo, hi = np.interp(np.log(100), s.x, s.b_lo[2]), np.interp(np.log(100), s.x, s.b_hi[2])
    assert np.allclose(new, np.clip(prev, lo, hi))


def test_richardson_extrapolation_converges():
    coarse = dp.solve(M, K, 0.0, 1.0, nx=201, richardson=False).price
    mid = dp.solve(M, K, 0.0, 1.0, nx=401, richardson=False).price
    fine = dp.solve(M, K, 0.0, 1.0, nx=801, richardson=False).price
    rich = dp.solve(M, K, 0.0, 1.0, nx=801).price
    assert abs(fine - rich) < abs(mid - rich) < abs(coarse - rich)
    assert abs((mid - coarse) / (fine - mid) - 4) < 1.0   # second-order convergence
