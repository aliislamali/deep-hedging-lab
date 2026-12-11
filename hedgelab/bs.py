"""Black-Scholes formulas (zero rates), plus the classic cost-aware hedges.

Everything is written for r = q = 0, which is the setting of the whole repo: the
stock is then a martingale under the pricing measure and prices are expectations
of payoffs. All functions broadcast over numpy arrays.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

SQRT2PI = np.sqrt(2.0 * np.pi)


def _d1(S, K, sigma, tau):
    S, K, sigma, tau = np.broadcast_arrays(*map(np.asarray, (S, K, sigma, tau)))
    tau = np.maximum(tau, 1e-300)
    vol = sigma * np.sqrt(tau)
    return (np.log(S / K) + 0.5 * vol**2) / vol, vol


def npdf(x):
    return np.exp(-0.5 * x * x) / SQRT2PI


def call_price(S, K, sigma, tau):
    """Call price; at tau == 0 returns the payoff exactly."""
    d1, vol = _d1(S, K, sigma, tau)
    price = S * ndtr(d1) - K * ndtr(d1 - vol)
    return np.where(np.asarray(tau) > 0, price, np.maximum(np.asarray(S) - K, 0.0))


def call_delta(S, K, sigma, tau):
    d1, _ = _d1(S, K, sigma, tau)
    return np.where(np.asarray(tau) > 0, ndtr(d1), (np.asarray(S) > K).astype(float))


def call_gamma(S, K, sigma, tau):
    d1, vol = _d1(S, K, sigma, tau)
    return np.where(np.asarray(tau) > 0, npdf(d1) / (np.asarray(S) * vol), 0.0)


def call_vega(S, K, sigma, tau):
    """dC/dsigma."""
    d1, _ = _d1(S, K, sigma, tau)
    return np.asarray(S) * npdf(d1) * np.sqrt(np.asarray(tau))


def leland_sigma(sigma, cost, dt):
    """Leland (1985) adjusted volatility for a *short* option hedged every dt.

    Proportional cost `cost` per unit of notional traded. The writer pays costs,
    so the hedge uses a higher volatility: sigma^2 (1 + Le), Le = sqrt(2/pi) * 2k/(sigma sqrt(dt)),
    where k = cost is the one-way cost (Leland's round-trip k_L = 2 * cost).
    """
    le = np.sqrt(2.0 / np.pi) * (2.0 * cost) / (sigma * np.sqrt(dt))
    return sigma * np.sqrt(1.0 + le)


def ww_halfwidth(S, K, sigma, tau, cost, risk_aversion):
    """Whalley-Wilmott (1997) asymptotic no-trade band half-width (r = 0).

    H = (3 cost S Gamma^2 / (2 gamma))^(1/3): for small proportional costs the
    exponential-utility-optimal hedge keeps the position inside
    [Delta - H, Delta + H] and trades only to the nearest edge.
    """
    g = call_gamma(S, K, sigma, tau)
    return np.cbrt(1.5 * cost * np.asarray(S) * g**2 / risk_aversion)


def implied_vol(price, S, K, tau, lo=1e-4, hi=5.0, tol=1e-12):
    """Bisection implied vol (robust, vectorised). Used only for diagnostics."""
    price = np.asarray(price, float)
    a = np.full_like(price, lo)
    b = np.full_like(price, hi)
    for _ in range(100):
        m = 0.5 * (a + b)
        too_high = call_price(S, K, m, tau) > price
        b = np.where(too_high, m, b)
        a = np.where(too_high, a, m)
        if np.max(b - a) < tol:
            break
    return 0.5 * (a + b)
