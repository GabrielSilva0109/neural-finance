"""Formato padrão de barra de 1 minuto, comum a todos os mercados.

Cada mercado converte o que tem (klines da Binance, leituras do RTD) para estas colunas.
Daí em diante, features, rótulos e backtest não sabem de onde a barra veio.
"""

from __future__ import annotations

from datetime import timedelta

import polars as pl

BAR_SCHEMA: dict[str, pl.DataType] = {
    "ts": pl.Datetime("ms", "UTC"),  # abertura da barra
    "open": pl.Float64(),
    "high": pl.Float64(),
    "low": pl.Float64(),
    "close": pl.Float64(),
    "volume": pl.Float64(),  # quantidade do ativo
    "quote_volume": pl.Float64(),  # volume financeiro (USDT, R$)
    "trades": pl.Int64(),
    "taker_buy_volume": pl.Float64(),  # parte do volume em que o agressor comprou
    "filled": pl.Boolean(),  # True: minuto sem dado, preenchido com o fechamento anterior
}
BAR_COLUMNS = list(BAR_SCHEMA)


def fill_missing_minutes(bars: pl.DataFrame) -> pl.DataFrame:
    """Completa a grade de 1 minuto. Minuto faltante: OHLC = fechamento anterior, volume 0.

    As janelas das features contam barras, então um minuto faltando distorceria tudo
    que vem depois. A coluna `filled` deixa o preenchimento visível.
    """
    if bars.is_empty():
        return bars
    bars = bars.sort("ts").unique("ts", keep="last", maintain_order=True)
    grid = pl.DataFrame(
        {
            "ts": pl.datetime_range(
                bars["ts"].min(), bars["ts"].max(), timedelta(minutes=1), eager=True
            ).cast(BAR_SCHEMA["ts"])
        }
    )
    out = grid.join(bars.drop("filled", strict=False), on="ts", how="left")
    out = out.with_columns(pl.col("close").is_null().alias("filled"))
    out = out.with_columns(pl.col("close").forward_fill())
    out = out.with_columns(
        [pl.col(c).fill_null(pl.col("close")) for c in ("open", "high", "low")]
        + [pl.col(c).fill_null(0) for c in ("volume", "quote_volume", "trades")]
        + [pl.col("taker_buy_volume").fill_null(0)]
    )
    return out.select(BAR_COLUMNS).cast(BAR_SCHEMA)


def missing_minutes(bars: pl.DataFrame) -> int:
    return int(bars["filled"].sum())
