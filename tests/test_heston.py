import numpy as np
import pytest

from hedgelab import bs
from hedgelab.heston import HestonGreekGrid, lewis
from hedgelab.markets import HestonMarket

P = dict(kappa=2.0, theta=0.04, xi=0.5, rho=-0.7)


def _ql_price(S, K, v0, days):
    ql = pytest.importorskip("QuantLib")
    today = ql.Date(1, 1, 2025)
    ql.Settings.instance().evaluationDate = today
    dc = ql.Actual365Fixed()
    r = ql.YieldTermStructureHandle(ql.FlatForward(today, 0.0, dc))
    proc = ql.HestonProcess(r, r, ql.QuoteHandle(ql.SimpleQuote(S)), v0, P["kappa"], P["theta"], P["xi"], P["rho"])
    opt = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Call, K), ql.EuropeanExercise(today + days))
    opt.setPricingEngine(ql.AnalyticHestonEngine(ql.HestonModel(proc), 1e-13, 1_000_000))
    return opt.NPV()


@pytest.mark.parametrize("S,K,v0,days", [(100, 100, 0.04, 43), (100, 90, 0.09, 10), (100, 100, 0.04, 1),
                                         (80, 100, 0.2, 365), (100, 110, 0.02, 20)])
def test_lewis_matches_quantlib(S, K, v0, days):
    ref = _ql_price(S, K, v0, days)
    assert abs(lewis(S, K, v0, days / 365, **P) - ref) < 1e-7


def test_lewis_greeks_match_finite_differences():
    p, d, dv = lewis(100.0, 100.0, 0.04, 0.1, greeks=True, **P)
    h = 1e-3
    fd = (lewis(100 + h, 100, 0.04, 0.1, **P) - lewis(100 - h, 100, 0.04, 0.1, **P)) / (2 * h)
    fv = (lewis(100, 100, 0.04 + 1e-5, 0.1, **P) - lewis(100, 100, 0.04 - 1e-5, 0.1, **P)) / 2e-5
    assert abs(d - fd) < 1e-7 and abs(dv - fv) < 1e-4


def test_black_scholes_limit():
    # vol-of-vol -> 0 with v0 = theta: constant variance
    for K in (90.0, 100.0, 115.0):
        h = lewis(100.0, K, 0.04, 0.25, kappa=1.0, theta=0.04, xi=1e-4, rho=0.0)
        assert abs(h - bs.call_price(100.0, K, 0.2, 0.25)) < 1e-5


def test_greek_grid_interpolates_direct_values():
    m = HestonMarket(n_steps=3)
    g = HestonGreekGrid(m, 100.0, nx=161, nv=80)
    S = np.array([97.0, 101.5, 104.0])
    v = np.array([0.03, 0.045, 0.06])
    p, d, dv = lewis(S, 100.0, v, m.T, greeks=True, kappa=m.kappa, theta=m.theta, xi=m.xi, rho=m.rho)
    assert np.allclose(g(0, S, v, 0), p, atol=5e-3)
    assert np.allclose(g(0, S, v, 1), d, atol=2e-3)
    assert np.allclose(g(0, S, v, 2), dv, rtol=1e-2)
    assert np.allclose(g(m.n_steps, S, v, 0), np.maximum(S - 100, 0))
