"""Rede da fase 2: janelas sem olhar o futuro, formato e reprodutibilidade."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from neural_finance.models.rede import Rede, RedeParams, build_sequences  # noqa: E402


def make_ranks(n_r: int = 60, n_s: int = 5, n_f: int = 4, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ranks = rng.uniform(0, 1, (n_r, n_s, n_f))
    ranks[rng.uniform(size=ranks.shape) < 0.1] = np.nan
    return ranks


@pytest.mark.parametrize("r", [10, 30, 59])
def test_sequences_do_not_look_ahead(r):
    ranks = make_ranks()
    r_idx, s_idx = np.array([r, r]), np.array([0, 3])
    before = build_sequences(ranks, r_idx, s_idx, seq_len=6)
    ranks[r + 1 :] = 0.123  # muda tudo depois da decisão
    after = build_sequences(ranks, r_idx, s_idx, seq_len=6)
    np.testing.assert_array_equal(before, after)


def test_sequences_shape_and_missing_handling():
    ranks = make_ranks()
    ranks[:, 2, :] = np.nan
    seq = build_sequences(ranks, np.array([1, 20]), np.array([2, 1]), seq_len=5)
    assert seq.shape == (2, 5, 5)  # features + canal de validade
    assert np.isfinite(seq).all()
    assert (seq[0, :, :-1] == 0).all() and (seq[0, :, -1] == 0).all()  # ativo sem dados
    assert seq[1, -1, -1] in (0.0, 1.0)
    early = build_sequences(make_ranks(), np.array([0]), np.array([0]), seq_len=4)
    assert (early[0, :3] == 0).all()  # antes do começo: neutro e inválido


@pytest.mark.parametrize("kind", ["mlp", "cnn"])
def test_rede_learns_a_signal_and_is_reproducible(kind):
    rng = np.random.default_rng(1)
    n, seq_len, ch = 3000, 4, 5
    x = rng.normal(0, 0.3, (n, seq_len, ch)).astype(np.float32)
    y = (0.8 * x[:, -1, 0] + rng.normal(0, 0.05, n)).astype(np.float32)
    ts = np.arange(n).astype("timedelta64[h]") + np.datetime64("2024-01-01T00", "h")
    ts = ts.astype("datetime64[ms]")
    exit_ts = ts + np.timedelta64(8, "h")
    params = RedeParams(kind=kind, max_epochs=15, seeds=2)
    a = Rede(params).fit(x, y, ts, exit_ts)
    b = Rede(params).fit(x, y, ts, exit_ts)
    pa = a.predict(x[:500])
    assert pa.shape == (500,)
    assert np.corrcoef(pa, y[:500])[0, 1] > 0.8
    np.testing.assert_allclose(pa, b.predict(x[:500]), atol=1e-6)


def test_rede_rejects_unknown_kind_and_tiny_data():
    with pytest.raises(ValueError):
        Rede(RedeParams(kind="transformer"))
    x = np.zeros((20, 2, 3), np.float32)
    ts = np.arange(20).astype("datetime64[h]").astype("datetime64[ms]")
    with pytest.raises(ValueError):
        Rede().fit(x, np.zeros(20, np.float32), ts, ts)
