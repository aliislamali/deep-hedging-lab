"""Simulated markets with known dynamics.

Conventions used everywhere in the repo
---------------------------------------
* zero interest rate, no dividends, physical drift zero: the stock is a martingale
  under the real-world measure, so P is also a pricing measure. This makes the
  "right answer" for prices exactly computable and is discussed in the README.
* a path array has shape (n_paths, n_steps + 1); column k is the price at t_k = k dt.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BSMarket:
    S0: float = 100.0
    sigma: float = 0.2
    T: float = 30 / 252
    n_steps: int = 30

    @property
    def dt(self):
        return self.T / self.n_steps

    def times(self):
        return np.arange(self.n_steps + 1) * self.dt

    def simulate(self, n_paths, rng, antithetic=False):
        m = (n_paths + 1) // 2 if antithetic else n_paths
        z = rng.standard_normal((m, self.n_steps))
        if antithetic:
            z = np.concatenate([z, -z])[:n_paths]
        inc = self.sigma * np.sqrt(self.dt) * z - 0.5 * self.sigma**2 * self.dt
        logS = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(inc, 1)], 1)
        return self.S0 * np.exp(logS)


@dataclass(frozen=True)
class HestonMarket:
    """dS = sqrt(v) S dW1,  dv = kappa (theta - v) dt + xi sqrt(v) dW2,  d<W1,W2> = rho dt.

    Simulated with Andersen's (2008) QE scheme for v and the matching
    martingale-corrected log-price step. `substeps` QE steps per hedging date.
    A second tradable is a variance swap on integrated variance (see var_swap).
    """

    S0: float = 100.0
    v0: float = 0.04
    kappa: float = 2.0
    theta: float = 0.04
    xi: float = 0.5
    rho: float = -0.7
    T: float = 30 / 252
    n_steps: int = 30
    substeps: int = 8
    swap_notional: float = 100.0

    @property
    def dt(self):
        return self.T / self.n_steps

    def times(self):
        return np.arange(self.n_steps + 1) * self.dt

    def simulate(self, n_paths, rng):
        """Returns S, v, I (integrated variance) at hedging dates, each (n_paths, n_steps+1)."""
        k, th, xi, rho = self.kappa, self.theta, self.xi, self.rho
        h = self.dt / self.substeps
        e = np.exp(-k * h)
        g1 = g2 = 0.5  # trapezoid weights for integrated variance
        K0 = -rho * k * th / xi * h
        K1 = g1 * h * (k * rho / xi - 0.5) - rho / xi
        K2 = g2 * h * (k * rho / xi - 0.5) + rho / xi
        K3 = g1 * h * (1 - rho**2)
        K4 = g2 * h * (1 - rho**2)
        psi_c = 1.5

        x = np.zeros(n_paths)
        v = np.full(n_paths, self.v0)
        I = np.zeros(n_paths)
        S_out = np.empty((n_paths, self.n_steps + 1))
        v_out = np.empty_like(S_out)
        I_out = np.empty_like(S_out)
        S_out[:, 0], v_out[:, 0], I_out[:, 0] = self.S0, v, 0.0
        for n in range(self.n_steps):
            for _ in range(self.substeps):
                m = th + (v - th) * e
                s2 = v * xi**2 * e / k * (1 - e) + th * xi**2 / (2 * k) * (1 - e) ** 2
                psi = s2 / m**2
                u = rng.random(n_paths)
                vn = np.empty_like(v)
                quad = psi <= psi_c
                # quadratic branch: v' = a (b + Z)^2
                pq = psi[quad]
                b2 = 2 / pq - 1 + np.sqrt(2 / pq) * np.sqrt(2 / pq - 1)
                a = m[quad] / (1 + b2)
                zv = _ndtri(u[quad])
                vn[quad] = a * (np.sqrt(b2) + zv) ** 2
                # exponential branch: point mass at 0 + exponential tail
                pe = psi[~quad]
                p = (pe - 1) / (pe + 1)
                beta = (1 - p) / m[~quad]
                ue = u[~quad]
                vn[~quad] = np.where(ue <= p, 0.0, np.log((1 - p) / np.maximum(1 - ue, 1e-300)) / beta)
                # martingale correction for the log-price step (Andersen 2008, sec. 4.3)
                A = K2 + 0.5 * K4
                Kstar = _k0_star(A, m, psi, psi_c, K1, K3, v)
                z = rng.standard_normal(n_paths)
                x = x + Kstar + K1 * v + K2 * vn + np.sqrt(np.maximum(K3 * v + K4 * vn, 0)) * z
                I = I + h * (g1 * v + g2 * vn)
                v = vn
            S_out[:, n + 1] = self.S0 * np.exp(x)
            v_out[:, n + 1] = v
            I_out[:, n + 1] = I
        return S_out, v_out, I_out

    def var_swap_value(self, v, I, tau):
        """Value of the floating leg of a variance swap paying swap_notional * int_0^T v dt.

        V_t = N * ( I_t + theta tau + (v_t - theta)(1 - e^{-kappa tau}) / kappa )
        It is a martingale (P = Q here), so it is a valid hedging instrument.
        """
        k = self.kappa
        return self.swap_notional * (I + self.theta * tau + (v - self.theta) * (1 - np.exp(-k * tau)) / k)

    def var_swap_dv(self, tau):
        """dV/dv for the variance swap."""
        return self.swap_notional * (1 - np.exp(-self.kappa * tau)) / self.kappa


def _ndtri(u):
    from scipy.special import ndtri

    return ndtri(u)


def _k0_star(A, m, psi, psi_c, K1, K3, v):
    """K0* of Andersen's QE-M scheme, so that E[exp(x_{t+h}) | x_t, v_t] = exp(x_t) exactly."""
    out = np.empty_like(v)
    quad = psi <= psi_c
    pq = psi[quad]
    b2 = 2 / pq - 1 + np.sqrt(2 / pq) * np.sqrt(2 / pq - 1)
    a = m[quad] / (1 + b2)
    # E[exp(A v')] for v' = a (b + Z)^2, valid when A a < 1/2
    out[quad] = -(A * b2 * a) / (1 - 2 * A * a) + 0.5 * np.log(1 - 2 * A * a)
    pe = psi[~quad]
    p = (pe - 1) / (pe + 1)
    beta = (1 - p) / m[~quad]
    out[~quad] = -np.log(p + beta * (1 - p) / (beta - A))
    return out - (K1 + 0.5 * K3) * v
