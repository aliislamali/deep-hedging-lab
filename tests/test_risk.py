import numpy as np
import torch

from hedgelab import risk


def test_entropic_gaussian_closed_form_and_cash_invariance():
    rng = np.random.default_rng(0)
    L = 1.0 + 0.5 * rng.standard_normal(2_000_000)
    lam = 2.0
    assert abs(risk.entropic(L, lam) - (1.0 + lam / 2 * 0.25)) < 3e-3
    assert np.isclose(risk.entropic(L + 3.0, lam), risk.entropic(L, lam) + 3.0)
    # small lam -> mean
    assert abs(risk.entropic(L, 1e-6) - L.mean()) < 1e-6


def test_entropic_se_is_reasonable():
    rng = np.random.default_rng(1)
    vals = [risk.entropic(rng.standard_normal(5000), 1.0) for _ in range(300)]
    se = risk.entropic_se(rng.standard_normal(5000), 1.0)
    assert 0.7 < np.std(vals) / se < 1.3


def test_cvar_forms_agree():
    rng = np.random.default_rng(2)
    L = rng.standard_t(4, 100_000)
    assert abs(risk.cvar(L, 0.95) - risk.cvar_ru(L, 0.95)) < 1e-9
    assert np.isclose(risk.cvar(np.arange(100.0), 0.9), np.mean(np.arange(90.0, 100.0)))


def test_torch_matches_numpy():
    rng = np.random.default_rng(3)
    L = rng.standard_normal(1000)
    t = torch.tensor(L, dtype=torch.float64)
    assert np.isclose(risk.torch_entropic(t, 1.5).item(), risk.entropic(L, 1.5))
    w = torch.tensor(np.quantile(L, 0.95, method="inverted_cdf"), dtype=torch.float64)
    assert np.isclose(risk.torch_cvar(t, w, 0.95).item(), risk.cvar_ru(L, 0.95))
