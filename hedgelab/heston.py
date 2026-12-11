"""Heston call prices and greeks by Lewis' (2000) single-integral formula (r = q = 0).

    C(S, K, v, tau) = S - sqrt(S K)/pi * int_0^inf Re[ e^{i u X} phi(u - i/2) ] / (u^2 + 1/4) du,
    X = log(S/K),   phi(u) = E[exp(i u log(S_tau/S))] = exp(C(u, tau) + D(u, tau) v).

Because phi is exponential-affine in v, dC/dv just multiplies the integrand by D,
and dC/dS is a similar closed form, so greeks need no finite differences.

Pricing at every node of every simulated path would be slow, so `HestonGreekGrid`
precomputes price, delta and vega-in-variance on a (log-moneyness, v) grid for every
hedging date and interpolates bilinearly.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import RegularGridInterpolator


def char_coeffs(u, tau, kappa, theta, xi, rho):
    """C(u, tau), D(u, tau) for log(S_tau / S_0), 'little Heston trap' form (stable branch)."""
    iu = 1j * u
    b = kappa - rho * xi * iu
    d = np.sqrt(b * b + xi**2 * (iu + u * u))
    g = (b - d) / (b + d)
    edt = np.exp(-d * tau)
    D = (b - d) / xi**2 * (1 - edt) / (1 - g * edt)
    C = kappa * theta / xi**2 * ((b - d) * tau - 2 * np.log((1 - g * edt) / (1 - g)))
    return C, D


def _nodes(tau, v_floor=0.004, piece=24.0):
    # integrand decays like exp(-v tau u^2 / 2): pick the cut-off from the smallest variance
    U = min(4000.0, np.sqrt(2 * 40 / (v_floor * tau)))
    U = max(U, 200.0)
    # Gauss-Legendre on [0, U] in pieces for oscillation safety
    x, w = np.polynomial.legendre.leggauss(64)
    # the phase of phi oscillates too, so pieces must stay short (64 nodes per `piece` units of u)
    edges = np.linspace(0, U, int(np.ceil(U / piece)) + 1)
    a, b = edges[:-1, None], edges[1:, None]
    u = (0.5 * (b - a) * x + 0.5 * (b + a)).ravel()
    ww = (0.5 * (b - a) * w).ravel()
    return u, ww


def lewis(S, K, v, tau, kappa, theta, xi, rho, greeks=False, v_floor=None):
    """Heston call price (and optionally dC/dS, dC/dv). S, K, v broadcast; tau scalar."""
    S, K, v = np.broadcast_arrays(*(np.asarray(a, float) for a in (S, K, v)))
    if tau <= 0:
        p = np.maximum(S - K, 0.0)
        return (p, (S > K).astype(float), np.zeros_like(p)) if greeks else p
    # the integrand's tail decays only exponentially in u (not like a Gaussian), so the
    # cut-off is chosen conservatively from a small variance, not from the actual v
    u, w = _nodes(tau, v_floor if v_floor is not None else min(float(np.min(v)), 1e-3))
    C, D = char_coeffs(u - 0.5j, tau, kappa, theta, xi, rho)
    X = np.log(S / K)[..., None]
    vv = v[..., None]
    base = np.exp(1j * u * X + C + D * vv) / (u * u + 0.25)
    sk = np.sqrt(S * K)
    integral = (base.real * w).sum(-1)
    price = S - sk / np.pi * integral
    if not greeks:
        return price
    # d/dS [sqrt(SK) e^{iuX}] = sqrt(K/S) (1/2 + i u) e^{iuX}
    dint = ((base * (0.5 + 1j * u)).real * w).sum(-1)
    delta = 1 - np.sqrt(K / S) / np.pi * dint
    dv = -sk / np.pi * ((base * D).real * w).sum(-1)
    return price, delta, dv


class HestonGreekGrid:
    """Price / delta / dC/dv on a grid, one table per hedging date, for fast path evaluation."""

    def __init__(self, mkt, K, x_lim=0.5, nx=121, v_max=0.30, nv=60, v_min=0.002):
        self.mkt, self.K = mkt, K
        self.x = np.linspace(-x_lim, x_lim, nx)
        self.v = np.linspace(v_min, v_max, nv)
        X, V = np.meshgrid(self.x, self.v, indexing="ij")
        self.tables = []
        for t in mkt.times():
            tau = mkt.T - t
            p, d, dv = lewis(K * np.exp(X), K, V, tau, mkt.kappa, mkt.theta, mkt.xi, mkt.rho,
                             greeks=True, v_floor=v_min)
            self.tables.append(tuple(
                RegularGridInterpolator((self.x, self.v), a, bounds_error=False, fill_value=None)
                for a in (p, d, dv)))

    def __call__(self, k, S, v, which=1):
        """which: 0 price, 1 delta, 2 dC/dv. Inputs clipped to the grid."""
        x = np.clip(np.log(np.asarray(S) / self.K), self.x[0], self.x[-1])
        vv = np.clip(np.asarray(v), self.v[0], self.v[-1])
        if k == len(self.tables) - 1:
            S = np.asarray(S)
            return [np.maximum(S - self.K, 0), (S > self.K).astype(float), np.zeros_like(S)][which]
        return self.tables[k][which](np.stack([x, vv], -1))
