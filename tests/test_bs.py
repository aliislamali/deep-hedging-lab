import numpy as np
import pytest

from hedgelab import bs


def test_call_price_matches_quantlib():
    ql = pytest.importorskip("QuantLib")
    today = ql.Date(1, 1, 2025)
    ql.Settings.instance().evaluationDate = today
    dc = ql.Actual365Fixed()
    for S, K, sig, days in [(100, 100, 0.2, 30), (90, 100, 0.35, 200), (120, 100, 0.1, 5)]:
        r = ql.YieldTermStructureHandle(ql.FlatForward(today, 0.0, dc))
        vol = ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.NullCalendar(), sig, dc))
        proc = ql.BlackScholesMertonProcess(ql.QuoteHandle(ql.SimpleQuote(S)), r, r, vol)
        opt = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Call, K), ql.EuropeanExercise(today + days))
        opt.setPricingEngine(ql.AnalyticEuropeanEngine(proc))
        tau = days / 365
        assert abs(bs.call_price(S, K, sig, tau) - opt.NPV()) < 1e-10
        assert abs(bs.call_delta(S, K, sig, tau) - opt.delta()) < 1e-10
        assert abs(bs.call_gamma(S, K, sig, tau) - opt.gamma()) < 1e-10


def test_greeks_by_finite_differences():
    S, K, sig, tau, h = 103.0, 100.0, 0.25, 0.3, 1e-3
    d = (bs.call_price(S + h, K, sig, tau) - bs.call_price(S - h, K, sig, tau)) / (2 * h)
    g = (bs.call_price(S + h, K, sig, tau) - 2 * bs.call_price(S, K, sig, tau) + bs.call_price(S - h, K, sig, tau)) / h**2
    v = (bs.call_price(S, K, sig + 1e-6, tau) - bs.call_price(S, K, sig - 1e-6, tau)) / 2e-6
    assert abs(d - bs.call_delta(S, K, sig, tau)) < 1e-8
    assert abs(g - bs.call_gamma(S, K, sig, tau)) < 1e-5
    assert abs(v - bs.call_vega(S, K, sig, tau)) < 1e-6


def test_expiry_gives_payoff_and_implied_vol_roundtrip():
    S = np.array([90.0, 100.0, 110.0])
    assert np.allclose(bs.call_price(S, 100, 0.2, 0.0), [0, 0, 10])
    p = bs.call_price(S, 100, 0.27, 0.5)
    assert np.allclose(bs.implied_vol(p, S, 100, 0.5), 0.27, atol=1e-9)


def test_leland_and_whalley_wilmott_formulas():
    sig, c, dt = 0.2, 0.002, 1 / 252
    le = np.sqrt(2 / np.pi) * 2 * c / (sig * np.sqrt(dt))
    assert np.isclose(bs.leland_sigma(sig, c, dt), sig * np.sqrt(1 + le))
    assert bs.leland_sigma(sig, 0.0, dt) == sig
    # band scales like cost^(1/3) and risk_aversion^(-1/3)
    h1 = bs.ww_halfwidth(100, 100, 0.2, 0.1, 0.001, 1.0)
    assert np.isclose(bs.ww_halfwidth(100, 100, 0.2, 0.1, 0.008, 1.0), 2 * h1)
    assert np.isclose(bs.ww_halfwidth(100, 100, 0.2, 0.1, 0.001, 8.0), h1 / 2)
