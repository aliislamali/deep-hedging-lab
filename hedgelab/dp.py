"""Exact (up to grid) optimal hedge of a short call under entropic risk with
proportional transaction costs in a discretely-rebalanced Black-Scholes market.

Problem
-------
Loss of the hedged short position with positions delta_0..delta_{n-1} (delta_{-1} = 0):

    L = Z(S_n) - sum_k delta_k (S_{k+1} - S_k) + sum_k c S_k |delta_k - delta_{k-1}|

minimise rho(L) = (1/lam) log E exp(lam L) over adapted positions.

Why dynamic programming works
-----------------------------
exp(lam L) is a product of per-step factors and the entropic risk is time-consistent,
so the value function u_k(S, delta_prev) = minimal conditional entropic risk of the
remaining loss satisfies

    G_k(S, d)       = (1/lam) log E[ exp(lam(-d (S' - S) + u_{k+1}(S', d))) | S ]
    u_k(S, d_prev)  = min_d { c S |d - d_prev| + G_k(S, d) },      u_n(S, d) = Z(S).

G_k is convex in d (log-sum-exp of convex functions), so the minimiser has the
**no-trade-band** form d* = clip(d_prev, b_lo(S), b_hi(S)) with
b_lo = argmin_d G + c S d (where buying stops) and b_hi = argmin_d G - c S d.
This is a theorem here, not an assumption, which is what lets us check whether a
neural network discovers it.

The answer u_0(S_0, 0) is the **indifference price**: because the stock is a
martingale and trading is costly, holding no claim has optimal risk exactly 0.

Numerics: uniform log-price grid (linear interpolation, linear extrapolation in the
tails), Gauss-Hermite quadrature for S', a uniform position grid with parabolic
refinement of the band edges.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp


@dataclass
class DPSolution:
    x: np.ndarray            # log-price grid
    d: np.ndarray            # position grid
    b_lo: np.ndarray         # (n_steps, nx) lower band edge per date
    b_hi: np.ndarray         # (n_steps, nx) upper band edge per date
    u0: np.ndarray           # (nx, nd) value at t=0 as a function of (S, d_prev)
    price: float             # u_0(S0, 0): the indifference price
    S0: float

    def policy(self, k, S, d_prev):
        """Optimal position at date k given spot S and previous position (vectorised)."""
        x = np.log(S)
        lo = np.interp(x, self.x, self.b_lo[k])
        hi = np.interp(x, self.x, self.b_hi[k])
        return np.clip(d_prev, lo, hi)

    def run(self, paths):
        """Positions (n_paths, n_steps) of the optimal policy along simulated paths."""
        n = self.b_lo.shape[0]
        pos = np.empty((paths.shape[0], n))
        prev = np.zeros(paths.shape[0])
        for k in range(n):
            prev = pos[:, k] = self.policy(k, paths[:, k], prev)
        return pos


def _shift_rows(U, frac):
    """Evaluate U(x + frac*dx) for every grid x, linear interp + linear extrapolation."""
    nx = U.shape[0]
    pos = np.arange(nx) + frac
    i0 = np.clip(np.floor(pos).astype(int), 0, nx - 2)
    w = (pos - i0)[:, None]
    return (1 - w) * U[i0] + w * U[i0 + 1]


def solve(mkt, K, cost, lam, nx=1601, richardson=True, **kw):
    """Solve on the given grid; with `richardson`, also solve on a grid with half the
    log-price nodes and extrapolate the price assuming O(dx^2) interpolation error
    (checked in the tests against Monte Carlo evaluation of the policy)."""
    fine = _solve(mkt, K, cost, lam, nx=nx, **kw)
    if richardson:
        coarse = _solve(mkt, K, cost, lam, nx=(nx + 1) // 2, **kw)
        fine.price_raw = fine.price
        fine.price = (4 * fine.price - coarse.price) / 3
    return fine


def _solve(mkt, K, cost, lam, nx=1601, x_width=7.0, d_min=-0.05, d_max=1.05, nd=221, n_gh=40):
    S0, sig, dt, n = mkt.S0, mkt.sigma, mkt.dt, mkt.n_steps
    half = x_width * sig * np.sqrt(mkt.T)
    x = np.linspace(np.log(S0) - half, np.log(S0) + half, nx)
    dx = x[1] - x[0]
    S = np.exp(x)
    d = np.linspace(d_min, d_max, nd)
    z, wz = np.polynomial.hermite_e.hermegauss(n_gh)   # weight exp(-z^2/2)
    logw = np.log(wz / wz.sum())
    jump = sig * np.sqrt(dt) * z - 0.5 * sig**2 * dt   # log-return at each node
    dS_rel = np.expm1(jump)                             # (S' - S) / S

    U = np.repeat(np.maximum(S - K, 0.0)[:, None], nd, 1)   # u_n(x, d)
    b_lo = np.empty((n, nx))
    b_hi = np.empty((n, nx))
    for k in range(n - 1, -1, -1):
        # A_j(x, d) = -d S dS_rel_j + u_{k+1}(x + jump_j, d)
        A = np.stack([_shift_rows(U, jump[j] / dx) for j in range(n_gh)])          # (J, nx, nd)
        A = A - dS_rel[:, None, None] * S[None, :, None] * d[None, None, :]
        G = logsumexp(lam * A + logw[:, None, None], axis=0) / lam                  # (nx, nd)
        cs = (cost * S)[:, None]
        b_lo[k] = _refined_argmin(G + cs * d[None, :], d)
        b_hi[k] = _refined_argmin(G - cs * d[None, :], d)
        # u_k(x, d_prev) = G(x, clip(d_prev)) + c S |clip - d_prev|
        target = np.clip(d[None, :], b_lo[k][:, None], b_hi[k][:, None])
        G_at = _interp_rows(G, d, target)
        U = G_at + cs * np.abs(target - d[None, :])
    i0 = np.argmin(np.abs(x - np.log(S0)))
    price = float(np.interp(0.0, d, U[i0]))
    return DPSolution(x=x, d=d, b_lo=b_lo, b_hi=b_hi, u0=U, price=price, S0=S0)


def _refined_argmin(F, d):
    """Row-wise argmin of F(x, d) on the d grid with parabolic refinement."""
    i = np.argmin(F, 1)
    i = np.clip(i, 1, len(d) - 2)
    r = np.arange(F.shape[0])
    f0, f1, f2 = F[r, i - 1], F[r, i], F[r, i + 1]
    den = f0 - 2 * f1 + f2
    step = np.where(den > 1e-14, 0.5 * (f0 - f2) / np.where(den > 1e-14, den, 1.0), 0.0)
    return d[i] + np.clip(step, -1, 1) * (d[1] - d[0])


def _interp_rows(G, d, target):
    """Linear interpolation of each row of G (on grid d) at per-row targets."""
    h = d[1] - d[0]
    pos = (target - d[0]) / h
    i0 = np.clip(np.floor(pos).astype(int), 0, len(d) - 2)
    w = pos - i0
    r = np.arange(G.shape[0])[:, None]
    return (1 - w) * G[r, i0] + w * G[r, i0 + 1]
