"""Deep hedging (Buehler, Gonon, Teichmann & Wood 2019) in a few hundred lines of torch.

A hedging strategy is a function that maps what is known at date k to the positions
held over [t_k, t_{k+1}). We parametrise it by one network shared across dates (time
to maturity is an input) and train it by stochastic gradient descent on a risk measure
of the terminal hedging loss, computed over simulated paths. Nothing about option
pricing theory is given to the plain networks; the point is to see what they recover.

Three architectures
-------------------
* ``markov``     : positions = f(log S/K, tau, [v])        -- no memory of the old position
* ``recurrent``  : positions = f(log S/K, tau, [v], d_prev)  -- the old position is an input
* ``band``       : the no-transaction-band network of Imaki et al. (2021): the net outputs
                   a band [Delta_BS - a, Delta_BS + b] (a, b >= 0) and the position is
                   clip(d_prev, band). The band *shape* is hard-coded, its width is learned.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, n_in, n_out, width=64, depth=3):
        super().__init__()
        layers, d = [], n_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU()]
            d = width
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


@dataclass
class HedgeData:
    """Everything a policy may look at, as tensors. n = number of hedging dates."""

    S: torch.Tensor                    # (N, n+1) stock prices
    feats: torch.Tensor                # (N, n, f) per-date features known at t_k
    payoff: torch.Tensor               # (N,)
    extra: list = field(default_factory=list)   # [(prices (N, n+1), feats-independent)] extra instruments
    bs_delta: torch.Tensor | None = None        # (N, n) reference delta, needed by `band`

    def subset(self, idx):
        return HedgeData(
            S=self.S[idx], feats=self.feats[idx], payoff=self.payoff[idx],
            extra=[P[idx] for P in self.extra],
            bs_delta=None if self.bs_delta is None else self.bs_delta[idx])

    @property
    def n_paths(self):
        return self.S.shape[0]


class Policy(nn.Module):
    def __init__(self, n_feat, kind="recurrent", n_instr=1, width=64, depth=3):
        super().__init__()
        self.kind, self.n_instr = kind, n_instr
        if kind == "markov":
            self.net = MLP(n_feat, n_instr, width, depth)
        elif kind == "recurrent":
            self.net = MLP(n_feat + n_instr, n_instr, width, depth)
        elif kind == "band":
            assert n_instr == 1
            self.net = MLP(n_feat, 2, width, depth)
            nn.init.constant_(self.net.net[-1].bias, -3.0)   # start with a narrow band
        else:
            raise ValueError(kind)

    def forward(self, data: HedgeData):
        N, n, _ = data.feats.shape
        prev = torch.zeros(N, self.n_instr, dtype=data.feats.dtype)
        out = []
        for k in range(n):
            x = data.feats[:, k]
            if self.kind == "markov":
                pos = self.net(x)
            elif self.kind == "recurrent":
                pos = prev + self.net(torch.cat([x, prev], 1))
            else:
                ab = nn.functional.softplus(self.net(x))
                centre = data.bs_delta[:, k:k + 1]
                lo, hi = centre - ab[:, :1], centre + ab[:, 1:]
                pos = torch.minimum(torch.maximum(prev, lo), hi)
            out.append(pos)
            prev = pos
        return torch.stack(out, 1)   # (N, n, n_instr)


def loss_from_positions(data: HedgeData, pos, cost):
    """Same accounting as hedging.hedge_loss, in torch."""
    S = data.S
    dS = S[:, 1:] - S[:, :-1]
    q = pos[..., 0]
    gains = (q * dS).sum(1)
    prev = torch.cat([torch.zeros_like(q[:, :1]), q[:, :-1]], 1)
    costs = cost * (S[:, :-1] * (q - prev).abs()).sum(1)
    for j, P in enumerate(data.extra, start=1):
        gains = gains + (pos[..., j] * (P[:, 1:] - P[:, :-1])).sum(1)
    return data.payoff - gains + costs


def entropic_t(L, lam):
    return (torch.logsumexp(lam * L, 0) - np.log(L.shape[0])) / lam


@dataclass
class TrainConfig:
    kind: str = "recurrent"
    objective: str = "entropic"     # "entropic" or "mse"
    lam: float = 1.0
    cost: float = 0.0
    steps: int = 2000
    batch: int = 4096
    lr: float = 2e-3
    width: int = 32
    depth: int = 3
    seed: int = 0


def train(data: HedgeData, cfg: TrainConfig, log_every=0):
    """Minibatch SGD on the training paths. Returns (policy, history, p0) where p0 is the
    initial capital (mean loss on the training paths) for the mse objective, None otherwise."""
    torch.manual_seed(cfg.seed)
    n_instr = 1 + len(data.extra)
    pol = Policy(data.feats.shape[-1], cfg.kind, n_instr, cfg.width, cfg.depth)
    params = list(pol.parameters())
    opt = torch.optim.Adam(params, lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.steps, eta_min=cfg.lr / 20)
    g = torch.Generator().manual_seed(cfg.seed)
    hist = []
    for step in range(cfg.steps):
        idx = torch.randint(0, data.n_paths, (min(cfg.batch, data.n_paths),), generator=g)
        batch = data.subset(idx)
        L = loss_from_positions(batch, pol(batch), cfg.cost)
        # for mse the optimal initial capital is the mean loss, so it is profiled out
        obj = entropic_t(L, cfg.lam) if cfg.objective == "entropic" else L.var(unbiased=False)
        opt.zero_grad()
        obj.backward()
        opt.step()
        sched.step()
        hist.append(obj.item())
        if log_every and step % log_every == 0:
            print(step, obj.item())
    p0 = None
    if cfg.objective == "mse":
        with torch.no_grad():
            p0 = loss_from_positions(data, positions_t(pol, data), cfg.cost).mean().item()
    return pol, np.array(hist), p0


@torch.no_grad()
def positions_t(pol, data: HedgeData, chunk=65536):
    return torch.cat([pol(data.subset(slice(i, i + chunk))) for i in range(0, data.n_paths, chunk)])


def positions(pol, data: HedgeData, chunk=65536):
    return positions_t(pol, data, chunk).numpy()


def to_t(a):
    return torch.as_tensor(np.asarray(a), dtype=torch.float32)


def bs_data(paths, K, sigma, times, T):
    """Features for the Black-Scholes experiments: log-moneyness / (sigma sqrt T), tau / T."""
    from . import bs

    tau = (T - times[:-1])[None, :] * np.ones((paths.shape[0], 1))
    lm = np.log(paths[:, :-1] / K) / (sigma * np.sqrt(T))
    feats = np.stack([lm, tau / T], -1)
    payoff = np.maximum(paths[:, -1] - K, 0.0)
    return HedgeData(S=to_t(paths), feats=to_t(feats), payoff=to_t(payoff),
                     bs_delta=to_t(bs.call_delta(paths[:, :-1], K, sigma, tau)))


def heston_data(mkt, S, v, I, K, two_instruments):
    """Features for the Heston experiments: log-moneyness, tau / T, and the current
    variance (observable from the variance swap quote). The variance swap is an extra
    instrument when `two_instruments`."""
    n = mkt.n_steps
    times = mkt.times()
    tau = (mkt.T - times[:-1])[None, :] * np.ones((S.shape[0], 1))
    lm = np.log(S[:, :-1] / K) / (np.sqrt(mkt.theta) * np.sqrt(mkt.T))
    vol = np.sqrt(np.maximum(v[:, :-1], 0)) / np.sqrt(mkt.theta) - 1
    feats = np.stack([lm, tau / mkt.T, vol], -1)
    payoff = np.maximum(S[:, -1] - K, 0.0)
    extra = []
    if two_instruments:
        V = mkt.var_swap_value(v, I, mkt.T - times[None, :])
        extra = [to_t(V)]
    assert feats.shape[1] == n
    return HedgeData(S=to_t(S), feats=to_t(feats), payoff=to_t(payoff), extra=extra)
