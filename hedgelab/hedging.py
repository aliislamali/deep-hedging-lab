"""P&L of a hedging strategy along simulated paths, plus the classic model hedges."""
from __future__ import annotations

import numpy as np

from . import bs


def hedge_loss(paths, pos, payoff, cost=0.0, instruments=None):
    """Loss of a short claim hedged with positions `pos`.

    paths:  (N, n+1) stock prices.  pos: (N, n) stock positions held on [t_k, t_{k+1}).
    instruments: optional list of (prices (N, n+1), positions (N, n)) for extra
    hedging instruments (costs only charged on the stock).
    Returns loss = payoff - trading gains + costs, shape (N,).
    """
    gains = np.sum(pos * np.diff(paths, axis=1), 1)
    prev = np.concatenate([np.zeros((pos.shape[0], 1)), pos[:, :-1]], 1)
    costs = cost * np.sum(paths[:, :-1] * np.abs(pos - prev), 1)
    if instruments:
        for P, q in instruments:
            gains = gains + np.sum(q * np.diff(P, axis=1), 1)
    return payoff - gains + costs


def bs_delta_positions(paths, K, sigma, times, T):
    tau = T - times[:-1]
    return bs.call_delta(paths[:, :-1], K, sigma, tau[None, :])


def band_positions(paths, centre, halfwidth):
    """Trade only to the nearest edge of [centre - h, centre + h]."""
    pos = np.empty_like(centre)
    prev = np.zeros(paths.shape[0])
    for k in range(centre.shape[1]):
        prev = pos[:, k] = np.clip(prev, centre[:, k] - halfwidth[:, k], centre[:, k] + halfwidth[:, k])
    return pos


def ww_positions(paths, K, sigma, times, T, cost, lam):
    tau = T - times[:-1]
    S = paths[:, :-1]
    centre = bs.call_delta(S, K, sigma, tau[None, :])
    h = bs.ww_halfwidth(S, K, sigma, tau[None, :], cost, lam)
    return band_positions(paths, centre, h)


def variance_optimal_positions(paths, K, sigma, times, T, n_gh=64):
    """Exact discrete-time variance-optimal hedge for a martingale GBM stock.

    With S a martingale the price process C_k = E[Z | F_k] is the Black-Scholes price,
    and the hedge minimising E[(Z - p - sum phi dS)^2] is, date by date,

        phi_k = E[(C_{k+1} - C_k)(S_{k+1} - S_k) | S_k] / E[(S_{k+1} - S_k)^2 | S_k]

    (Follmer-Schweizer; local-risk-minimisation and mean-variance coincide for martingales).
    Both expectations are one-dimensional, evaluated by Gauss-Hermite quadrature.
    """
    z, w = np.polynomial.hermite_e.hermegauss(n_gh)
    w = w / w.sum()
    dt = times[1] - times[0]
    pos = np.empty((paths.shape[0], len(times) - 1))
    for k in range(len(times) - 1):
        S = paths[:, k][:, None]
        Sn = S * np.exp(sigma * np.sqrt(dt) * z - 0.5 * sigma**2 * dt)
        Cn = bs.call_price(Sn, K, sigma, T - times[k + 1])
        num = ((Cn * (Sn - S)) * w).sum(1)
        den = S[:, 0] ** 2 * np.expm1(sigma**2 * dt)
        pos[:, k] = num / den
    return pos
