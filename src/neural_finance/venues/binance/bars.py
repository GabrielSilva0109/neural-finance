"""Barras de 1 minuto e funding a partir do histórico baixado da data.binance.vision."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl

from neural_finance.bars.core import BAR_SCHEMA, fill_missing_minutes


def _periods(folder: Path, start: date | None, end: date | None) -> list[Path]:
    files = sorted(folder.glob("date=*.parquet"))

    def period(p: Path) -> str:
        return p.stem.removeprefix("date=")

    if start is not None:
        files = [p for p in files if period(p) >= start.isoformat()[: len(period(p))]]
    if end is not None:
        files = [p for p in files if period(p) <= end.isoformat()[: len(period(p))]]
    return files


def load_klines(
    root: Path, symbol: str, start: date | None = None, end: date | None = None
) -> pl.DataFrame:
    """Barras padrão (bars.core) de `symbol`, com a grade de minutos completa."""
    files = _periods(root / symbol / "hist_klines_1m", start, end)
    if not files:
        raise FileNotFoundError(f"sem barras de {symbol} em {root}; rode cripto historico")
    raw = pl.concat([pl.read_parquet(p) for p in files], how="vertical_relaxed")
    bars = raw.select(
        pl.from_epoch(pl.col("open_time").cast(pl.Int64), time_unit="ms")
        .dt.replace_time_zone("UTC")
        .alias("ts"),
        *(pl.col(c).cast(pl.Float64) for c in ("open", "high", "low", "close", "volume")),
        pl.col("quote_volume").cast(pl.Float64),
        pl.col("count").cast(pl.Int64).alias("trades"),
        pl.col("taker_buy_volume").cast(pl.Float64),
        pl.lit(False).alias("filled"),
    ).cast(BAR_SCHEMA)
    return fill_missing_minutes(bars)


def load_funding(root: Path, symbol: str) -> pl.DataFrame:
    """Taxas de funding cobradas: ts (UTC, momento da cobrança) e rate (fração)."""
    files = sorted((root / symbol / "hist_fundingRate").glob("date=*.parquet"))
    if not files:
        return pl.DataFrame(schema={"ts": pl.Datetime("ms", "UTC"), "rate": pl.Float64})
    raw = pl.concat([pl.read_parquet(p) for p in files], how="vertical_relaxed")
    return (
        raw.select(
            pl.from_epoch(pl.col("calc_time").cast(pl.Int64), time_unit="ms")
            .dt.replace_time_zone("UTC")
            .alias("ts"),
            pl.col("last_funding_rate").cast(pl.Float64).alias("rate"),
        )
        .sort("ts")
        .unique("ts", keep="last", maintain_order=True)
    )


METRIC_COLUMNS = {
    "sum_open_interest": "oi",
    "sum_open_interest_value": "oi_value",
    "count_toptrader_long_short_ratio": "top_ls_accounts",
    "sum_toptrader_long_short_ratio": "top_ls_positions",
    "count_long_short_ratio": "global_ls",
    "sum_taker_long_short_vol_ratio": "taker_ls",
}


def load_metrics(root: Path, symbol: str) -> pl.DataFrame:
    """Posicionamento a cada 5 min: ts (UTC, create_time) e as colunas de METRIC_COLUMNS.

    Campos vazios viram nulos; valores não positivos também (razões e open interest
    zerados são falha de coleta, não mercado).
    """
    files = sorted((root / symbol / "hist_metrics").glob("date=*.parquet"))
    schema = {"ts": pl.Datetime("ms", "UTC"), **dict.fromkeys(METRIC_COLUMNS.values(), pl.Float64)}
    if not files:
        return pl.DataFrame(schema=schema)
    raw = pl.concat([pl.read_parquet(p) for p in files], how="vertical_relaxed")
    return (
        raw.select(
            pl.col("create_time")
            .str.to_datetime("%Y-%m-%d %H:%M:%S", time_zone="UTC")
            .cast(pl.Datetime("ms", "UTC"))
            .alias("ts"),
            *(
                pl.col(src).cast(pl.Float64, strict=False).alias(dst)
                for src, dst in METRIC_COLUMNS.items()
            ),
        )
        .with_columns(
            pl.when(pl.col(c) > 0).then(pl.col(c)).otherwise(None).alias(c)
            for c in METRIC_COLUMNS.values()
        )
        .drop_nulls("ts")
        .sort("ts")
        .unique("ts", keep="last", maintain_order=True)
    )
