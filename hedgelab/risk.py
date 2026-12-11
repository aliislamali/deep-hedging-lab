"""Risk measures on a loss L (positive = money lost), numpy and torch versions.

* entropic risk  rho(L) = (1/lam) log E[exp(lam L)]
  - convex, monotone, *cash-invariant*: rho(L + c) = rho(L) + c, so the amount of
    cash that makes a short position acceptable is exactly rho(L): that is the
    **indifference price** of the claim.
  - for Gaussian L it equals mean + lam/2 * variance.
  - it is time-consistent, which is what makes dynamic programming possible.
* expected shortfall / CVaR_alpha: mean of the worst (1 - alpha) fraction of losses,
  written in Rockafellar-Uryasev form min_w { w + E[(L - w)^+] / (1 - alpha) } so a
  network can minimise it jointly with w.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def entropic(loss, lam):
    loss = np.asarray(loss, float)
    return (logsumexp(lam * loss) - np.log(loss.size)) / lam


def entropic_se(loss, lam):
    """Delta-method standard error of the sample entropic risk."""
    loss = np.asarray(loss, float)
    z = lam * (loss - loss.max())
    w = np.exp(z)
    m = w.mean()
    return w.std(ddof=1) / np.sqrt(loss.size) / (lam * m)


def cvar(loss, alpha=0.95):
    loss = np.sort(np.asarray(loss, float))
    n = loss.size
    k = int(np.floor(alpha * n))
    # exact for the empirical distribution: fractional weight on the boundary atom
    tail = loss[k:].sum() - (alpha * n - k) * loss[k] if k < n else 0.0
    return tail / ((1 - alpha) * n) if k < n else loss[-1]


def cvar_ru(loss, alpha=0.95):
    """Rockafellar-Uryasev: minimise over w; the minimiser is VaR_alpha."""
    loss = np.asarray(loss, float)
    w = np.quantile(loss, alpha, method="inverted_cdf")
    return w + np.mean(np.maximum(loss - w, 0.0)) / (1 - alpha)


def torch_entropic(loss, lam):
    import torch

    return (torch.logsumexp(lam * loss, 0) - np.log(loss.numel())) / lam


def torch_cvar(loss, w, alpha):
    import torch

    return w + torch.relu(loss - w).mean() / (1 - alpha)
