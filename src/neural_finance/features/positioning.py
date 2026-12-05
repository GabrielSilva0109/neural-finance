"""Features de posicionamento por ativo, em matrizes hora × ativo (rodada 6).

Fonte: os metrics da Binance, a cada 5 min: open interest e a razão long/short de todas as
contas (global) e dos grandes traders (por contas e por posições). Mesma regra de
`cross_section`: o valor na linha t é o que se sabe no início da hora t (regra 1).

Os metrics só são usados 5 minutos depois do horário deles, porque não se sabe se o horário
marca o começo ou o fim do intervalo (a mesma regra de `context.METRICS_LAG`). A linha t usa
a última leitura com horário <= t − 5 min, e só se ela tiver no máximo 30 min de idade
(`METRICS_MAX_AGE`); mais velha que isso vira NaN. Como o atraso já está na leitura, estas
features não passam pelo `_shift` de uma hora que as de preço usam.

Dias antigos têm vazios: os long/short dos grandes traders só aparecem em 2022. NaN é
tratado por quem usa (o LightGBM aceita; a rede recebe 0 neutro).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from neural_finance.features.context import METRICS_LAG, METRICS_MAX_AGE
from neural_finance.features.cross_section import _shift, rolling_sum
from neural_finance.venues.binance.bars import load_metrics
from neural_finance.venues.binance.panel import Panel

POSITIONING = [
    "oi_chg_24h", "oi_chg_168h", "oi_to_volume",
    "global_ls", "top_ls_positions", "top_ls_accounts", "top_vs_global",
]  # fmt: skip

_LAG_MS = int(METRICS_LAG.total_seconds() * 1000)
_MAX_AGE_MS = int(METRICS_MAX_AGE.total_seconds() * 1000)
# coluna de load_metrics de onde sai cada leitura
_SOURCES = {
    "oi": "oi", "oi_value": "oi_value", "glob": "global_ls",
    "top_pos": "top_ls_positions", "top_acc": "top_ls_accounts",
}  # fmt: skip


def asof_values(query_ms: np.ndarray, ts_ms: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Para cada consulta, o valor da última leitura válida com horário <= consulta, desde
    que tenha no máximo `METRICS_MAX_AGE` de idade; senão NaN. `ts_ms` em ordem crescente."""
    ok = np.isfinite(values)
    if not ok.any():
        return np.full(len(query_ms), np.nan)
    ts, vals = ts_ms[ok], values[ok]
    idx = np.searchsorted(ts, query_ms, side="right") - 1
    safe = np.maximum(idx, 0)
    fresh = (idx >= 0) & (query_ms - ts[safe] <= _MAX_AGE_MS)
    return np.where(fresh, vals[safe], np.nan)


def rolling_mean(x: np.ndarray, n: int, min_frac: float = 0.5) -> np.ndarray:
    """Média das linhas t-n+1 .. t, ignorando NaN; NaN se houver poucos valores."""
    count = rolling_sum(np.isfinite(x).astype(float), n, min_frac=0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return rolling_sum(x, n, min_frac) / count


def positioning_features(panel: Panel, metrics: dict[str, pl.DataFrame]) -> dict[str, np.ndarray]:
    """As features de POSITIONING, cada uma uma matriz hora × ativo (NaN onde não se sabe).

    `metrics`: saída de `load_metrics` por ativo (ts em UTC, oi, oi_value, global_ls...).
    """
    n_t, n_s = panel.shape
    query = panel.hours.astype("datetime64[ms]").astype("int64") - _LAG_MS
    asof = {k: np.full((n_t, n_s), np.nan) for k in _SOURCES}
    for j, symbol in enumerate(panel.symbols):
        m = metrics.get(symbol)
        if m is None or m.is_empty():
            continue
        ts = m["ts"].dt.epoch("ms").to_numpy()
        for key, col in _SOURCES.items():
            asof[key][:, j] = asof_values(query, ts, m[col].fill_null(np.nan).to_numpy())
    with np.errstate(invalid="ignore", divide="ignore"):
        log_oi = np.log(asof["oi"])
        daily_volume = _shift(rolling_sum(panel.quote_volume, 168)) / 7  # só barras até t-1
        glob, top_pos, top_acc = (
            rolling_mean(np.log(asof[k]), 24) for k in ("glob", "top_pos", "top_acc")
        )
        feats = {
            "oi_chg_24h": log_oi - _shift(log_oi, 24),
            "oi_chg_168h": log_oi - _shift(log_oi, 168),
            "oi_to_volume": np.log(asof["oi_value"] / daily_volume),
            "global_ls": glob,
            "top_ls_positions": top_pos,
            "top_ls_accounts": top_acc,
            "top_vs_global": top_pos - glob,
        }
    return {k: np.where(np.isfinite(feats[k]), feats[k], np.nan) for k in POSITIONING}


def load_positioning(
    root: Path, symbols: Sequence[str], start: date, end: date
) -> dict[str, pl.DataFrame]:
    """Metrics de cada ativo de `start` (menos 10 dias, para as janelas) até `end` (exclusivo).

    Nada de `end` em diante é lido para o resultado (o período reservado fica de fora).
    """
    lo = datetime(start.year, start.month, start.day, tzinfo=UTC) - timedelta(days=10)
    hi = datetime(end.year, end.month, end.day, tzinfo=UTC)
    out: dict[str, pl.DataFrame] = {}
    for symbol in symbols:
        m = load_metrics(root, symbol)
        if m.height:
            m = m.filter((pl.col("ts") >= lo) & (pl.col("ts") < hi))
        if m.height:
            out[symbol] = m
    return out
