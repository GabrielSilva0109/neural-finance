"""Barras, features, rótulos, walk-forward e backtest: partes comuns a todos os mercados."""

from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from neural_finance.backtest.engine import Costs, run_backtest, signals
from neural_finance.bars.core import BAR_COLUMNS, BAR_SCHEMA, fill_missing_minutes
from neural_finance.features.core import FEATURES, make_features
from neural_finance.labels.triple_barrier import triple_barrier
from neural_finance.training.walkforward import walk_forward

T0 = datetime(2026, 1, 1, tzinfo=UTC)


def make_bars(close, high=None, low=None, open_=None, start=T0) -> pl.DataFrame:
    close = np.asarray(close, dtype=float)
    n = len(close)
    open_ = close if open_ is None else np.asarray(open_, dtype=float)
    return pl.DataFrame(
        {
            "ts": [start + timedelta(minutes=i) for i in range(n)],
            "open": open_,
            "high": close if high is None else np.asarray(high, dtype=float),
            "low": close if low is None else np.asarray(low, dtype=float),
            "close": close,
            "volume": np.full(n, 10.0),
            "quote_volume": close * 10,
            "trades": np.full(n, 5),
            "taker_buy_volume": np.full(n, 6.0),
            "filled": np.zeros(n, dtype=bool),
        }
    ).cast(BAR_SCHEMA)


def random_bars(n: int, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, n)))
    spread = np.abs(rng.normal(0, 0.0005, n)) * close
    bars = make_bars(close, close + spread, close - spread, np.r_[close[0], close[:-1]])
    vol = rng.uniform(1, 20, n)
    return bars.with_columns(
        pl.Series("volume", vol),
        pl.Series("taker_buy_volume", vol * rng.uniform(0, 1, n)),
        pl.Series("quote_volume", vol * close),
    )


# --- barras -------------------------------------------------------------------------


def test_fill_missing_minutes_marks_and_carries_close():
    bars = make_bars([10, 11, 12]).filter(pl.col("close") != 11)
    out = fill_missing_minutes(bars)
    assert out.columns == BAR_COLUMNS
    assert out["filled"].to_list() == [False, True, False]
    assert out.row(1, named=True) | {"ts": None} == {
        "ts": None, "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "volume": 0.0,
        "quote_volume": 0.0, "trades": 0, "taker_buy_volume": 0.0, "filled": True,
    }  # fmt: skip


# --- features: regra 1 --------------------------------------------------------------


@pytest.mark.parametrize("cut", [300, 1500, 2999])
def test_features_do_not_look_ahead(cut):
    bars = random_bars(3000)
    funding = pl.DataFrame(
        {"ts": [T0 + timedelta(hours=h) for h in (8, 16, 24, 32, 40, 48)],
         "rate": [1e-4, 2e-4, -1e-4, 3e-4, 0.0, 5e-5]}
    ).cast({"ts": pl.Datetime("ms", "UTC")})  # fmt: skip
    before = make_features(bars, funding)

    # muda tudo depois de `cut`: preços, volume e funding futuro
    changed = bars.with_columns(
        [pl.when(pl.int_range(pl.len()) > cut).then(pl.col(c) * 1.37).otherwise(pl.col(c))
         for c in ("open", "high", "low", "close", "volume", "quote_volume", "taker_buy_volume")]
    )  # fmt: skip
    cut_ts = bars["ts"][cut] + timedelta(minutes=1)
    funding2 = funding.with_columns(
        pl.when(pl.col("ts") > cut_ts).then(pl.col("rate") * -7).otherwise(pl.col("rate"))
    )
    after = make_features(changed, funding2)

    a, b = before.head(cut + 1), after.head(cut + 1)
    for f in FEATURES:
        assert a[f].equals(b[f], null_equal=True), f
    assert before.columns == ["ts", *FEATURES]


def test_features_eventually_defined():
    feats = make_features(random_bars(2000))
    last = feats.tail(1).row(0, named=True)
    assert all(last[f] is not None for f in FEATURES if f != "funding_rate")


# --- triple barrier -----------------------------------------------------------------


def test_upper_barrier_first():
    # entra a 100 (abertura da barra 1); a barra 2 toca 101.5 (largura 1%)
    bars = make_bars(
        close=[100, 100, 101, 101, 101], high=[100, 100.5, 101.5, 101, 101],
        low=[100, 99.5, 100.5, 101, 101], open_=[100, 100, 100.5, 101, 101],
    )  # fmt: skip
    lab = triple_barrier(bars, np.full(5, 0.01), horizon=3).row(0, named=True)
    assert lab["label"] == 1 and lab["exit_offset"] == 2
    assert lab["long_ret"] == pytest.approx(0.01) and lab["short_ret"] == pytest.approx(-0.01)


def test_stop_fills_at_worse_open_on_gap():
    # a barra 2 abre a 97, abaixo do stop de 99: a compra perde 3%, não 1%
    bars = make_bars(
        close=[100, 100, 97, 97, 97], high=[100, 100, 97, 97, 97],
        low=[100, 100, 96.5, 97, 97], open_=[100, 100, 97, 97, 97],
    )  # fmt: skip
    lab = triple_barrier(bars, np.full(5, 0.01), horizon=3).row(0, named=True)
    assert lab["label"] == -1
    assert lab["long_ret"] == pytest.approx(-0.03) and lab["short_ret"] == pytest.approx(0.01)


def test_both_barriers_same_bar_counts_as_stop_for_both():
    bars = make_bars(
        close=[100, 100, 100, 100], high=[100, 102, 100, 100],
        low=[100, 98, 100, 100], open_=[100, 100, 100, 100],
    )  # fmt: skip
    lab = triple_barrier(bars, np.full(4, 0.01), horizon=2).row(0, named=True)
    assert lab["label"] == 0 and lab["ambiguous"]
    assert lab["long_ret"] == pytest.approx(-0.01) and lab["short_ret"] == pytest.approx(-0.01)


def test_timeout_exits_at_close_and_tail_is_invalid():
    bars = make_bars(close=[100, 100, 100.4, 100.3, 100, 100])
    lab = triple_barrier(bars, np.full(6, 0.01), horizon=3)
    first = lab.row(0, named=True)
    assert first["label"] == 0 and first["exit_offset"] == 3
    assert first["long_ret"] == pytest.approx(0.003)
    assert lab["valid"].to_list() == [True, True, True, False, False, False]
    assert lab["long_ret"].tail(3).null_count() == 3


# --- walk-forward -------------------------------------------------------------------


def test_walk_forward_purges_labels_that_reach_the_test_month():
    ts = np.arange("2025-01-01", "2025-04-01", dtype="datetime64[h]").astype("datetime64[ms]")
    exit_ts = ts + np.timedelta64(5, "h")
    folds = walk_forward(ts, exit_ts, date(2025, 2, 1), date(2025, 4, 1), train_months=1)
    assert [f.test_start for f in folds] == [date(2025, 2, 1), date(2025, 3, 1)]
    feb = folds[0]
    assert exit_ts[feb.train_idx].max() < np.datetime64("2025-02-01")
    assert ts[feb.train_idx].max() == np.datetime64("2025-01-31T18:00")
    assert ts[feb.test_idx].min() == np.datetime64("2025-02-01")
    assert ts[feb.test_idx].max() < np.datetime64("2025-03-01")


def test_walk_forward_never_touches_holdout():
    ts = np.arange("2025-01-01", "2025-04-01", dtype="datetime64[h]").astype("datetime64[ms]")
    exit_ts = ts + np.timedelta64(5, "h")
    folds = walk_forward(ts, exit_ts, date(2025, 2, 1), date(2025, 3, 15), train_months=1)
    holdout = np.datetime64("2025-03-15")
    for f in folds:
        assert exit_ts[f.test_idx].max() < holdout and exit_ts[f.train_idx].max() < holdout


# --- backtest -----------------------------------------------------------------------


def test_signals_need_threshold_and_majority():
    s = signals(np.array([0.6, 0.2, 0.45, 0.3]), np.array([0.2, 0.6, 0.45, 0.3]), 0.4)
    assert s.tolist() == [-1, 1, 0, 0]


def test_backtest_no_overlap_costs_and_funding():
    ts = np.arange("2026-01-01T07:50", "2026-01-01T08:10", dtype="datetime64[m]").astype(
        "datetime64[ms]"
    )
    n = len(ts)
    sig = np.zeros(n, dtype=np.int8)
    sig[[0, 2, 5]] = [1, -1, -1]  # o sinal 2 cai com a posição aberta e é ignorado
    long_ret, short_ret = np.full(n, 0.01), np.full(n, -0.01)
    offset = np.full(n, 4)
    funding_ts = np.array(["2026-01-01T08:00"], dtype="datetime64[ms]")
    trades = run_backtest(
        ts, sig, long_ret, short_ret, offset, Costs(0.0005, 0.0001), funding_ts, np.array([1e-4])
    )
    assert trades["side"].to_list() == [1, -1]
    # trade 1: 07:51 -> 07:55, sem funding. trade 2: 07:56 -> 08:00, paga a cobrança das 08:00?
    # vendido recebe taxa positiva: funding = -1e-4 (entra somando no líquido)
    assert trades["funding"].to_list() == pytest.approx([0.0, -1e-4])
    assert trades["net"].to_list() == pytest.approx([0.01 - 0.0012, -0.01 - 0.0012 + 1e-4])


# --- features de contexto: regra 1 --------------------------------------------------


def _context_inputs(n: int):
    bars = random_bars(n, seed=1)
    other = random_bars(n, seed=2)
    rng = np.random.default_rng(3)
    m_ts = [T0 + timedelta(minutes=5 * i) for i in range(n // 5)]
    metrics = pl.DataFrame(
        {
            "ts": m_ts,
            **{c: rng.uniform(0.5, 3, len(m_ts)) for c in
               ("oi", "oi_value", "top_ls_accounts", "top_ls_positions", "global_ls", "taker_ls")},
        }
    ).cast({"ts": pl.Datetime("ms", "UTC")})  # fmt: skip
    funding = pl.DataFrame(
        {"ts": [T0 + timedelta(hours=8 * i) for i in range(1, n // 480 + 1)],
         "rate": rng.normal(1e-4, 1e-4, n // 480)}
    ).cast({"ts": pl.Datetime("ms", "UTC")})  # fmt: skip
    return bars, other, metrics, funding


@pytest.mark.parametrize("cut", [2000, 6000, 10199])
def test_context_features_do_not_look_ahead(cut):
    from neural_finance.features.context import FEATURE_SETS, build_features, feature_names

    sets = list(FEATURE_SETS)
    bars, other, metrics, funding = _context_inputs(10200)  # 7 dias + folga
    before = build_features(bars, sets, funding, metrics, other)

    cut_ts = bars["ts"][cut] + timedelta(minutes=1)  # fechamento da barra `cut`

    def bump(df: pl.DataFrame, cols, after) -> pl.DataFrame:
        return df.with_columns(
            pl.when(pl.col("ts") > after).then(pl.col(c) * 1.37).otherwise(pl.col(c)) for c in cols
        )

    price_cols = ("open", "high", "low", "close", "volume", "quote_volume", "taker_buy_volume")
    # barra muda a partir de cut+1 (ts de abertura > ts[cut]); metrics/funding depois do
    # fechamento de `cut`, já descontado o atraso de 5 min dos metrics
    after = build_features(
        bump(bars, price_cols, bars["ts"][cut]),
        sets,
        bump(funding, ["rate"], cut_ts),
        bump(metrics, [c for c in metrics.columns if c != "ts"], cut_ts - timedelta(minutes=5)),
        bump(other, price_cols, bars["ts"][cut]),
    )
    names = feature_names(sets)
    a, b = before.head(cut + 1), after.head(cut + 1)
    for f in names:
        assert a[f].equals(b[f], null_equal=True), f
    assert before.columns == ["ts", *names]
    assert before.tail(1).select(names).null_count().sum_horizontal().item() == 0


def test_metrics_are_used_only_after_the_lag():
    from neural_finance.features.context import metric_features

    bars, _, metrics, _ = _context_inputs(100)
    feats = metric_features(bars, metrics)
    # leitura das 00:00 só vale a partir das 00:05, ou seja, no fechamento da barra 00:04
    first_valid = feats.filter(pl.col("taker_ls").is_not_null())["ts"][0]
    assert first_valid == T0 + timedelta(minutes=4)
