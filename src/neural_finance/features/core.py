"""Features de uma barra, calculadas no fechamento dela, só com o passado.

A decisão é tomada no fechamento da barra t e a entrada acontece na abertura de t+1.
Toda janela aqui termina em t (rolling para trás). O teste anti-vazamento altera as
barras depois de t e confere que nada em t muda (regra 1).
"""

from __future__ import annotations

import math
from datetime import timedelta

import polars as pl

RETURN_WINDOWS = (1, 5, 15, 60, 240)
VOL_WINDOWS = (15, 60, 240)
FUNDING_INTERVAL_MIN = 8 * 60  # BTC e ETH: cobrança às 00h, 08h e 16h UTC

FEATURES = [
    *(f"ret_{n}" for n in RETURN_WINDOWS),
    *(f"vol_{n}" for n in VOL_WINDOWS),
    "vol_ratio",
    "range_15",
    "range_60",
    "pos_60",
    "volume_rel_60",
    "volume_rel_1440",
    "imb_1",
    "imb_15",
    "imb_60",
    "vwap_dist_240",
    "hour_sin",
    "hour_cos",
    "weekday",
    "funding_rate",
    "min_to_funding",
]


def make_features(bars: pl.DataFrame, funding: pl.DataFrame | None = None) -> pl.DataFrame:
    """Recebe barras padrão (bars.core) e devolve ts + FEATURES, uma linha por barra."""
    logc = pl.col("close").log()
    r1 = logc.diff()
    hi, lo, c, v = pl.col("high"), pl.col("low"), pl.col("close"), pl.col("volume")
    taker, quote = pl.col("taker_buy_volume"), pl.col("quote_volume")

    def imb(n: int) -> pl.Expr:
        return (2 * taker.rolling_sum(n) - v.rolling_sum(n)) / v.rolling_sum(n)

    decision = pl.col("ts") + timedelta(minutes=1)  # fechamento da barra
    minute_of_day = decision.dt.hour().cast(pl.Int32) * 60 + decision.dt.minute()
    angle = minute_of_day.cast(pl.Float64) * (2 * math.pi / 1440)

    out = bars.select(
        "ts",
        *((logc - logc.shift(n)).alias(f"ret_{n}") for n in RETURN_WINDOWS),
        *(r1.rolling_std(n).alias(f"vol_{n}") for n in VOL_WINDOWS),
        (r1.rolling_std(15) / r1.rolling_std(240)).alias("vol_ratio"),
        ((hi.rolling_max(15) - lo.rolling_min(15)) / c).alias("range_15"),
        ((hi.rolling_max(60) - lo.rolling_min(60)) / c).alias("range_60"),
        ((c - lo.rolling_min(60)) / (hi.rolling_max(60) - lo.rolling_min(60))).alias("pos_60"),
        (v / v.rolling_mean(60)).alias("volume_rel_60"),
        (v.rolling_mean(15) / v.rolling_mean(1440)).alias("volume_rel_1440"),
        imb(1).alias("imb_1"),
        imb(15).alias("imb_15"),
        imb(60).alias("imb_60"),
        (c / (quote.rolling_sum(240) / v.rolling_sum(240)) - 1).alias("vwap_dist_240"),
        angle.sin().alias("hour_sin"),
        angle.cos().alias("hour_cos"),
        decision.dt.weekday().cast(pl.Float64).alias("weekday"),
        (FUNDING_INTERVAL_MIN - minute_of_day % FUNDING_INTERVAL_MIN)
        .cast(pl.Float64)
        .alias("min_to_funding"),
        decision.alias("_decision"),
    )
    out = _join_funding(out, funding)
    feature_exprs = [
        pl.when(pl.col(f).is_finite()).then(pl.col(f)).otherwise(None).alias(f) for f in FEATURES
    ]
    return out.select("ts", *feature_exprs)


def _join_funding(out: pl.DataFrame, funding: pl.DataFrame | None) -> pl.DataFrame:
    """Última taxa de funding já cobrada até o fechamento da barra (join as-of para trás)."""
    if funding is None or funding.is_empty():
        return out.with_columns(pl.lit(None, pl.Float64).alias("funding_rate"))
    f = funding.select(pl.col("ts").alias("_decision"), pl.col("rate").alias("funding_rate"))
    f = f.with_columns(pl.col("_decision").cast(out.schema["_decision"]))
    return out.sort("_decision").join_asof(f.sort("_decision"), on="_decision", strategy="backward")
