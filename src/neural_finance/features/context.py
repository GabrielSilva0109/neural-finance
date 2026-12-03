"""Features de contexto: escalas longas, posicionamento, outro ativo e funding médio.

Mesma regra do features.core: tudo calculado no fechamento da barra, só com o passado.
Os dados de posicionamento (metrics, a cada 5 min) só são usados 5 minutos depois do
horário deles, porque não se sabe se o horário marca o começo ou o fim do intervalo.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import timedelta

import polars as pl

from neural_finance.features.core import FEATURES as BASE_FEATURES
from neural_finance.features.core import make_features

LONG_FEATURES = [
    "ret_720", "ret_1440", "ret_4320", "vol_1440", "range_1440", "pos_1440",
    "vwap_dist_1440", "volume_rel_7d", "imb_240", "imb_1440",
]  # fmt: skip
METRIC_FEATURES = [
    "oi_chg_60", "oi_chg_240", "oi_chg_1440", "top_ls_positions", "top_ls_accounts",
    "global_ls", "top_ls_chg_240", "global_ls_chg_240", "taker_ls", "taker_ls_60",
]  # fmt: skip
CROSS_FEATURES = ["x_ret_60", "x_ret_240", "x_ret_1440", "rel_ret_240", "rel_ret_1440"]
FUNDING_FEATURES = ["funding_mean_3d"]

FEATURE_SETS: dict[str, list[str]] = {
    "base": BASE_FEATURES,
    "long": LONG_FEATURES,
    "metrics": METRIC_FEATURES,
    "cross": CROSS_FEATURES,
    "funding": FUNDING_FEATURES,
}
METRICS_LAG = timedelta(minutes=5)
METRICS_MAX_AGE = timedelta(minutes=30)  # leitura mais velha que isso vira nulo
_DECISION = pl.col("ts") + timedelta(minutes=1)


def _finite(cols: Sequence[str]) -> list[pl.Expr]:
    return [pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None).alias(c) for c in cols]


def long_features(bars: pl.DataFrame) -> pl.DataFrame:
    logc = pl.col("close").log()
    r1 = logc.diff()
    hi, lo, c, v = pl.col("high"), pl.col("low"), pl.col("close"), pl.col("volume")
    taker, quote = pl.col("taker_buy_volume"), pl.col("quote_volume")

    def imb(n: int) -> pl.Expr:
        return (2 * taker.rolling_sum(n) - v.rolling_sum(n)) / v.rolling_sum(n)

    hi_d, lo_d = hi.rolling_max(1440), lo.rolling_min(1440)
    return bars.select(
        "ts",
        *((logc - logc.shift(n)).alias(f"ret_{n}") for n in (720, 1440, 4320)),
        r1.rolling_std(1440).alias("vol_1440"),
        ((hi_d - lo_d) / c).alias("range_1440"),
        ((c - lo_d) / (hi_d - lo_d)).alias("pos_1440"),
        (c / (quote.rolling_sum(1440) / v.rolling_sum(1440)) - 1).alias("vwap_dist_1440"),
        (v.rolling_mean(60) / v.rolling_mean(7 * 1440)).alias("volume_rel_7d"),
        imb(240).alias("imb_240"),
        imb(1440).alias("imb_1440"),
    ).with_columns(_finite(LONG_FEATURES))


def metric_features(bars: pl.DataFrame, metrics: pl.DataFrame | None) -> pl.DataFrame:
    base = bars.select("ts", _DECISION.alias("_decision"))
    if metrics is None or metrics.is_empty():
        return base.select("ts", *(pl.lit(None, pl.Float64).alias(f) for f in METRIC_FEATURES))
    m = metrics.with_columns(
        (pl.col("ts") + METRICS_LAG).cast(base.schema["_decision"]).alias("_decision")
    ).drop("ts")
    joined = base.sort("_decision").join_asof(
        m.sort("_decision"), on="_decision", strategy="backward", tolerance=METRICS_MAX_AGE
    )
    log_oi = pl.col("oi").log()
    top, glob, taker = (
        pl.col("top_ls_positions").log(),
        pl.col("global_ls").log(),
        pl.col("taker_ls").log(),
    )
    return joined.select(
        "ts",
        *((log_oi - log_oi.shift(n)).alias(f"oi_chg_{n}") for n in (60, 240, 1440)),
        top.alias("top_ls_positions"),
        pl.col("top_ls_accounts").log().alias("top_ls_accounts"),
        glob.alias("global_ls"),
        (top - top.shift(240)).alias("top_ls_chg_240"),
        (glob - glob.shift(240)).alias("global_ls_chg_240"),
        taker.alias("taker_ls"),
        taker.rolling_mean(60, min_samples=30).alias("taker_ls_60"),
    ).with_columns(_finite(METRIC_FEATURES))


def cross_features(bars: pl.DataFrame, other: pl.DataFrame | None) -> pl.DataFrame:
    """Retornos de outro ativo (ex.: ETH para o BTC) e a diferença entre os dois."""
    if other is None or other.is_empty():
        return bars.select("ts", *(pl.lit(None, pl.Float64).alias(f) for f in CROSS_FEATURES))
    joined = bars.select("ts", pl.col("close").log().alias("own")).join(
        other.select("ts", pl.col("close").log().alias("x")), on="ts", how="left"
    )
    own, x = pl.col("own"), pl.col("x")
    return joined.select(
        "ts",
        *((x - x.shift(n)).alias(f"x_ret_{n}") for n in (60, 240, 1440)),
        ((own - own.shift(240)) - (x - x.shift(240))).alias("rel_ret_240"),
        ((own - own.shift(1440)) - (x - x.shift(1440))).alias("rel_ret_1440"),
    ).with_columns(_finite(CROSS_FEATURES))


def funding_features(bars: pl.DataFrame, funding: pl.DataFrame | None) -> pl.DataFrame:
    """Média das últimas 9 cobranças (3 dias), conhecida no fechamento da barra."""
    base = bars.select("ts", _DECISION.alias("_decision"))
    if funding is None or funding.is_empty():
        return base.select("ts", pl.lit(None, pl.Float64).alias("funding_mean_3d"))
    f = funding.sort("ts").select(
        pl.col("ts").cast(base.schema["_decision"]).alias("_decision"),
        pl.col("rate").rolling_mean(9).alias("funding_mean_3d"),
    )
    return (
        base.sort("_decision")
        .join_asof(f, on="_decision", strategy="backward")
        .select("ts", "funding_mean_3d")
    )


def build_features(
    bars: pl.DataFrame,
    sets: Sequence[str],
    funding: pl.DataFrame | None = None,
    metrics: pl.DataFrame | None = None,
    other: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """ts + as colunas dos conjuntos pedidos, na ordem de FEATURE_SETS."""
    unknown = set(sets) - set(FEATURE_SETS)
    if unknown:
        raise ValueError(f"conjuntos desconhecidos: {sorted(unknown)}")
    builders = {
        "base": lambda: make_features(bars, funding),
        "long": lambda: long_features(bars),
        "metrics": lambda: metric_features(bars, metrics),
        "cross": lambda: cross_features(bars, other),
        "funding": lambda: funding_features(bars, funding),
    }
    out = bars.select("ts")
    for name in FEATURE_SETS:
        if name in sets:
            out = out.join(builders[name](), on="ts", how="left", maintain_order="left")
    return out


def feature_names(sets: Sequence[str]) -> list[str]:
    return [f for name in FEATURE_SETS if name in sets for f in FEATURE_SETS[name]]
