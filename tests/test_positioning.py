"""Features de posicionamento: leitura só do passado, atraso de 5 min e idade máxima."""

import numpy as np
import polars as pl
import pytest

from neural_finance.features.positioning import (
    POSITIONING,
    asof_values,
    positioning_features,
    rolling_mean,
)
from tests.test_portfolio import make_panel

MIN = 60_000


def make_metrics(panel, seed: int = 0) -> dict[str, pl.DataFrame]:
    """Leituras a cada 5 min cobrindo todo o painel, com valores positivos aleatórios."""
    rng = np.random.default_rng(seed)
    t0 = panel.hours[0].astype("int64")
    ts = np.arange(t0 - 2 * 24 * 60 * MIN, panel.hours[-1].astype("int64") + 60 * MIN, 5 * MIN)
    out = {}
    for s in panel.symbols:
        n = len(ts)
        out[s] = pl.DataFrame(
            {
                "ts": pl.Series(ts).cast(pl.Datetime("ms")).dt.replace_time_zone("UTC"),
                "oi": 1e6 * np.exp(np.cumsum(rng.normal(0, 0.002, n))),
                "oi_value": 1e8 * np.exp(np.cumsum(rng.normal(0, 0.002, n))),
                "top_ls_accounts": rng.uniform(0.5, 2.0, n),
                "top_ls_positions": rng.uniform(0.5, 2.0, n),
                "global_ls": rng.uniform(0.5, 2.0, n),
                "taker_ls": rng.uniform(0.5, 2.0, n),
            }
        )
    return out


def test_asof_takes_last_reading_not_after_the_query_and_not_stale():
    ts = np.array([0, 5, 10, 60]) * MIN
    values = np.array([1.0, 2.0, 3.0, 4.0])
    query = np.array([-1, 0, 7, 10, 20, 39, 41, 59, 60]) * MIN
    out = asof_values(query, ts, values)
    # antes da primeira leitura: NaN. Leitura de 10 min tem 10 min; 30 min é o limite
    assert np.isnan(out[0])
    assert out[1] == 1.0 and out[2] == 2.0 and out[3] == 3.0
    assert out[4] == 3.0  # 10 min de idade
    assert out[5] == 3.0  # 29 min de idade
    assert np.isnan(out[6])  # 31 min de idade: velha demais
    assert np.isnan(out[7])  # 49 min de idade
    assert out[8] == 4.0  # leitura exata na hora da consulta


def test_asof_skips_invalid_values_and_handles_all_missing():
    ts = np.array([0, 5, 10]) * MIN
    out = asof_values(np.array([10]) * MIN, ts, np.array([1.0, 2.0, np.nan]))
    assert out[0] == 2.0  # a de 10 min é nula: vale a de 5 min
    assert np.isnan(asof_values(np.array([10]) * MIN, ts, np.full(3, np.nan))).all()


def test_rolling_mean_ignores_nan_and_needs_enough_values():
    x = np.arange(10, dtype=float)[:, None]
    x[4] = np.nan
    out = rolling_mean(x, 4, min_frac=0.75)
    assert out[3, 0] == pytest.approx(1.5)
    assert out[5, 0] == pytest.approx((2 + 3 + 5) / 3)  # 3 de 4 valores bastam
    assert out[9, 0] == pytest.approx(7.5)
    assert np.isnan(out[1, 0])  # janela incompleta
    assert np.isnan(rolling_mean(x, 4, min_frac=1.0)[5, 0])  # exigindo todos os 4


def bump(metrics: dict[str, pl.DataFrame], column: str, cond) -> dict[str, pl.DataFrame]:
    """Multiplica por 3 a coluna nas leituras em que `cond(ts_ms)` vale."""
    return {
        s: m.with_columns(
            pl.when(cond(m["ts"].dt.epoch("ms")))
            .then(pl.col(column) * 3)
            .otherwise(pl.col(column))
            .alias(column)
        )
        for s, m in metrics.items()
    }


def test_reading_five_minutes_old_is_used_but_a_newer_one_is_not():
    panel = make_panel(n_t=400, n_s=2)
    metrics = make_metrics(panel)
    hour = 300
    base = positioning_features(panel, metrics)
    q = panel.hours[hour].astype("int64") - 5 * MIN
    # leituras depois de t-5min: a linha t não pode vê-las, a seguinte já vê
    newer = positioning_features(panel, bump(metrics, "global_ls", lambda ts: ts > q))
    for f in POSITIONING:
        np.testing.assert_array_equal(base[f][hour], newer[f][hour], err_msg=f)
    assert not np.array_equal(base["global_ls"][hour + 1], newer["global_ls"][hour + 1])
    # a leitura de exatamente t-5min já vale na linha t
    exact = positioning_features(panel, bump(metrics, "global_ls", lambda ts: ts >= q))
    assert not np.array_equal(base["global_ls"][hour], exact["global_ls"][hour])


@pytest.mark.parametrize("t", [250, 600, 799])
def test_positioning_features_do_not_look_ahead(t):
    panel = make_panel(n_t=800, n_s=4)
    metrics = make_metrics(panel)
    before = positioning_features(panel, metrics)
    q = panel.hours[t].astype("int64") - 5 * MIN
    for name in ("open", "close", "quote_volume", "taker_buy_quote", "funding"):
        getattr(panel, name)[t:] *= 1.7  # muda tudo a partir da hora t
    changed = {}
    for s, m in metrics.items():
        later = m["ts"].dt.epoch("ms") > q  # leituras que a linha t ainda não pode ver
        changed[s] = m.with_columns(
            pl.when(later).then(pl.col(c) * 2.3).otherwise(pl.col(c)).alias(c)
            for c in m.columns
            if c != "ts"
        )
    after = positioning_features(panel, changed)
    for f in POSITIONING:
        np.testing.assert_array_equal(before[f][t], after[f][t], err_msg=f)
    assert all(np.isfinite(before[f][799]).all() for f in POSITIONING)


def test_missing_metrics_give_nan_not_zero():
    panel = make_panel(n_t=300, n_s=3)
    metrics = make_metrics(panel)
    del metrics["S1"]
    feats = positioning_features(panel, metrics)
    for f in POSITIONING:
        assert np.isnan(feats[f][:, 1]).all(), f
        assert np.isfinite(feats[f][299, [0, 2]]).all(), f
