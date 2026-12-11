import numpy as np
import torch

from hedgelab import deep, hedging, risk
from hedgelab.markets import BSMarket

M = BSMarket(n_steps=8, T=8 / 252)
K = 100.0


def _data(n, seed):
    P = M.simulate(n, np.random.default_rng(seed))
    return P, deep.bs_data(P, K, M.sigma, M.times(), M.T)


def test_torch_loss_matches_numpy_accounting():
    P, d = _data(500, 0)
    pos = np.random.default_rng(1).uniform(0, 1, (500, M.n_steps))
    Lt = deep.loss_from_positions(d, deep.to_t(pos[..., None]), 0.003).numpy()
    Ln = hedging.hedge_loss(P, pos, np.maximum(P[:, -1] - K, 0), 0.003)
    assert np.allclose(Lt, Ln, atol=1e-3)


def test_band_network_respects_its_band():
    _, d = _data(300, 2)
    pol = deep.Policy(2, "band")
    with torch.no_grad():
        for p in pol.parameters():
            p.normal_(0, 0.5)
        pos = pol(d)[..., 0]
        ab = torch.nn.functional.softplus(torch.stack([pol.net(d.feats[:, k]) for k in range(M.n_steps)], 1))
    assert torch.all(pos >= d.bs_delta - ab[..., 0] - 1e-6)
    assert torch.all(pos <= d.bs_delta + ab[..., 1] + 1e-6)


def test_short_training_beats_no_hedge_and_approaches_delta():
    P, tr = _data(8192, 3)
    Pt, te = _data(20000, 4)
    torch.manual_seed(0)
    pol, hist, _ = deep.train(tr, deep.TrainConfig(kind="markov", steps=300, batch=2048, seed=0))
    assert hist[-20:].mean() < hist[:20].mean()
    Z = np.maximum(Pt[:, -1] - K, 0)
    L = hedging.hedge_loss(Pt, deep.positions(pol, te)[..., 0], Z)
    Ld = hedging.hedge_loss(Pt, hedging.bs_delta_positions(Pt, K, M.sigma, M.times(), M.T), Z)
    assert risk.entropic(L, 1.0) < risk.entropic(Z, 1.0) / 3
    assert risk.entropic(L, 1.0) < risk.entropic(Ld, 1.0) + 0.15


def test_mse_objective_returns_initial_capital():
    _, tr = _data(4096, 5)
    pol, _, p0 = deep.train(tr, deep.TrainConfig(kind="markov", objective="mse", steps=50, batch=1024))
    with torch.no_grad():
        L = deep.loss_from_positions(tr, deep.positions_t(pol, tr), 0.0)
    assert np.isclose(p0, L.mean().item(), atol=1e-4)
