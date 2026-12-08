"""Rodada 7: os pesos por moeda e a régua (com pesos iguais, o laço novo é o do ab_filtros)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "cripto"))
from ab_concentracao import LIVE, Peso, reweight, simulate_weights  # noqa: E402
from ab_filtros import simulate  # noqa: E402

from neural_finance.features.cross_section import compute_features, range_24h  # noqa: E402
from neural_finance.live.carteira import load_signals_config  # noqa: E402
from tests.test_portfolio import make_panel  # noqa: E402


def book(n: int = 8) -> np.ndarray:
    """2 comprados (colunas 0 e 1), 2 vendidos (2 e 3), pesos iguais de 0,25."""
    base = np.zeros(n)
    base[:2], base[2:4] = 0.25, -0.25
    return base


def test_inverse_vol_keeps_half_per_side_and_shrinks_the_wild_coin():
    vol = np.array([0.01, 0.04, 0.02, 0.02, 0.01, 0.01, 0.01, 0.01])
    w = reweight(book(), vol, 0.01, Peso("x", inv_vol=True))
    assert abs(w[:2].sum() - 0.5) < 1e-12
    assert abs(w[2:4].sum() + 0.5) < 1e-12
    assert w[1] < w[0]  # a de 4% de vol pesa menos que a de 1%
    assert abs(w[0] - 0.4) < 1e-12 and abs(w[1] - 0.1) < 1e-12
    assert w[2] == w[3] == -0.25  # vols iguais: continua igual
    assert (w[4:] == 0).all()


def test_risk_cap_only_shrinks_coins_above_the_cap_and_leaves_the_rest_in_cash():
    vol = np.array([0.01, 0.03, 0.005, 0.01, 0.01, 0.01, 0.01, 0.01])
    w = reweight(book(), vol, 0.01, Peso("x", risk_cap=1.0))
    assert w[0] == 0.25  # na mediana: peso igual
    assert abs(w[1] - 0.25 / 3) < 1e-12  # 3x a mediana: um terço do peso
    assert w[2] == -0.25  # mais calma que a mediana: não ganha peso extra
    assert w[:2].sum() < 0.5  # o que sobrou fica em caixa
    assert abs(reweight(book(), vol, 0.01, Peso("y", risk_cap=3.0))[1] - 0.25) < 1e-12


def test_missing_or_zero_vol_leaves_the_side_untouched():
    base = book()
    vol = np.array([np.nan, 0.01, 0.02, 0.02, 0.01, 0.01, 0.01, 0.01])
    w = reweight(base, vol, 0.01, Peso("x", inv_vol=True))
    np.testing.assert_array_equal(w[:2], base[:2])  # lado comprado sem vol: igual
    assert w[2] == w[3] == -0.25
    zero = np.array([0.0, 0.01, 0.02, 0.02, 0.01, 0.01, 0.01, 0.01])
    np.testing.assert_array_equal(reweight(base, zero, 0.01, Peso("x", risk_cap=1.0))[:2], base[:2])


def test_equal_weights_reproduce_ab_filtros_exactly():
    """A régua da rodada: o laço novo, sem trocar pesos, é o iter_portfolio do ab_filtros."""
    cfg = load_signals_config().model_copy(update={"universe_top": 12, "min_history_days": 5})
    panel = make_panel(n_t=2400, n_s=20, seed=3)
    feats = {**compute_features(panel), "range_24h": range_24h(panel)}
    for name in cfg.strategies:
        ts, net, _ = simulate(panel, feats, cfg, name, LIVE)
        ts2, net2, worst = simulate_weights(panel, feats, cfg, name, Peso("atual"))
        assert len(net) == len(net2) > 30
        np.testing.assert_array_equal(ts, ts2)
        np.testing.assert_allclose(net2, net, rtol=0, atol=1e-12)
        assert np.isfinite(worst).all() and (worst <= 0).any()


def test_variants_change_the_result_and_keep_the_shape():
    cfg = load_signals_config().model_copy(update={"universe_top": 12, "min_history_days": 5})
    panel = make_panel(n_t=2400, n_s=20, seed=3)
    feats = {**compute_features(panel), "range_24h": range_24h(panel)}
    name = next(iter(cfg.strategies))
    _, base, _ = simulate_weights(panel, feats, cfg, name, Peso("atual"))
    for p in (Peso("k8", k=8), Peso("1/vol", inv_vol=True), Peso("teto", risk_cap=1.0)):
        _, net, _ = simulate_weights(panel, feats, cfg, name, p)
        assert len(net) == len(base) and np.isfinite(net).all()
        assert not np.allclose(net, base)
