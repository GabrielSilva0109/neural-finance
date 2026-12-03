"""Painel hora × ativo a partir das barras de 1 h e do funding baixados.

Cada matriz tem uma linha por hora (abertura da barra, UTC) e uma coluna por ativo.
Hora sem barra (antes do lançamento, depois da retirada ou falha) fica NaN.
O funding é somado por hora: funding[t, s] é o total cobrado de quem estava comprado
em `s` durante a hora que começa em t.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np
import polars as pl


@dataclass
class Panel:
    hours: np.ndarray  # datetime64[ms], abertura de cada hora
    symbols: list[str]
    open: np.ndarray
    close: np.ndarray
    quote_volume: np.ndarray
    taker_buy_quote: np.ndarray
    funding: np.ndarray  # 0 onde não houve cobrança

    @property
    def shape(self) -> tuple[int, int]:
        return self.open.shape


def _read(folder: Path, columns: list[str], start: str, end: str) -> pl.DataFrame | None:
    files = [
        p for p in sorted(folder.glob("date=*.parquet"))
        if start <= p.stem.removeprefix("date=")[:7] <= end
    ]  # fmt: skip
    if not files:
        return None
    return pl.concat([pl.read_parquet(p, columns=columns) for p in files], how="vertical_relaxed")


KLINE_COLS = ["open_time", "open", "close", "quote_volume", "taker_buy_quote_volume"]


def panel_from_frames(
    hours: np.ndarray,
    symbols: Sequence[str],
    klines: dict[str, pl.DataFrame],
    funding: dict[str, pl.DataFrame],
) -> Panel:
    """Monta o painel a partir de tabelas por ativo. Usado pelo histórico e pelo ao vivo.

    klines: colunas KLINE_COLS (open_time em ms). funding: colunas `time` (ms) e `rate`.
    Barras e cobranças fora da grade `hours` são ignoradas.
    """
    t0 = hours[0].astype("int64")
    n_t, n_s = len(hours), len(symbols)
    mats = {k: np.full((n_t, n_s), np.nan) for k in ("open", "close", "qv", "tbq")}
    fund = np.zeros((n_t, n_s))
    for j, s in enumerate(symbols):
        k = klines.get(s)
        if k is not None and k.height:
            k = k.with_columns(pl.col(c).cast(pl.Float64) for c in KLINE_COLS[1:])
            idx = (k["open_time"].cast(pl.Int64).to_numpy() - t0) // 3_600_000
            ok = (idx >= 0) & (idx < n_t)
            for key, col in zip(("open", "close", "qv", "tbq"), KLINE_COLS[1:], strict=True):
                mats[key][idx[ok], j] = k[col].to_numpy()[ok]
        f = funding.get(s)
        if f is not None and f.height:
            idx = (f["time"].cast(pl.Int64).to_numpy() - t0) // 3_600_000
            rate = f["rate"].cast(pl.Float64).to_numpy()
            ok = (idx >= 0) & (idx < n_t) & np.isfinite(rate)
            np.add.at(fund[:, j], idx[ok], rate[ok])
    return Panel(
        hours, list(symbols), mats["open"], mats["close"], mats["qv"], mats["tbq"], fund
    )


def hour_grid(start: np.datetime64, end: np.datetime64) -> np.ndarray:
    """Horas de `start` (inclusive) até `end` (exclusivo), em datetime64[ms]."""
    return np.arange(start.astype("datetime64[h]"), end.astype("datetime64[h]")).astype(
        "datetime64[ms]"
    )


def load_panel(root: Path, symbols: Sequence[str], start: date, end: date) -> Panel:
    """Horas de `start` (inclusive) até `end` (exclusivo). Nada de `end` em diante é lido."""
    hours = hour_grid(np.datetime64(start.isoformat()), np.datetime64(end.isoformat()))
    m0, m1 = start.isoformat()[:7], end.isoformat()[:7]
    klines, funding = {}, {}
    for s in symbols:
        k = _read(root / s / "hist_klines_1h", KLINE_COLS, m0, m1)
        if k is not None:
            klines[s] = k
        f = _read(root / s / "hist_fundingRate", ["calc_time", "last_funding_rate"], m0, m1)
        if f is not None:
            funding[s] = f.select(
                pl.col("calc_time").alias("time"), pl.col("last_funding_rate").alias("rate")
            )
    return panel_from_frames(hours, symbols, klines, funding)


def hour_index(panel: Panel, when: datetime | date) -> int:
    return int(np.searchsorted(panel.hours, np.datetime64(when.isoformat()[:19], "ms")))
