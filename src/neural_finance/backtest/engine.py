"""Backtest com custos (regra 5): uma posição por vez, entrada na abertura seguinte.

O resultado bruto de cada trade vem do triple barrier (mesma regra de alvo, stop e tempo).
Do bruto saem: taxa da Binance na entrada e na saída, slippage nos dois lados e o funding
das cobranças que acontecem com a posição aberta (comprado paga taxa positiva, vendido
recebe). Resultados em fração do valor da posição, sem alavancagem e sem juros compostos.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import polars as pl


@dataclass(frozen=True)
class Costs:
    fee: float = 0.0005  # taker por lado (0,05%)
    slippage: float = 0.0001  # por lado (1 bp)

    @property
    def round_trip(self) -> float:
        return 2 * (self.fee + self.slippage)


def signals(p_down: np.ndarray, p_up: np.ndarray, threshold: float) -> np.ndarray:
    """+1 compra, -1 venda, 0 nada. Precisa passar do limiar e ser a direção mais provável."""
    long = (p_up >= threshold) & (p_up > p_down)
    short = (p_down >= threshold) & (p_down > p_up)
    return np.where(long, 1, np.where(short, -1, 0)).astype(np.int8)


def run_backtest(
    ts: np.ndarray,
    signal: np.ndarray,
    long_ret: np.ndarray,
    short_ret: np.ndarray,
    exit_offset: np.ndarray,
    costs: Costs,
    funding_ts: np.ndarray | None = None,
    funding_rate: np.ndarray | None = None,
) -> pl.DataFrame:
    """Trades, sem sobreposição. `ts`: datetime64[ms] da abertura de cada barra (ordenado).

    Um sinal no fechamento da barra i entra na abertura de i+1 e sai na barra
    i + exit_offset[i]. O próximo sinal só vale a partir do fechamento da barra de saída.
    """
    minute = np.timedelta64(1, "m")
    if funding_ts is None or funding_rate is None or len(funding_ts) == 0:
        funding_ts, cum = np.array([], dtype="datetime64[ms]"), np.zeros(1)
    else:
        cum = np.concatenate([[0.0], np.cumsum(funding_rate)])

    rows = []
    free_from = 0
    for i in np.flatnonzero(signal != 0):
        if i < free_from or not np.isfinite(long_ret[i]):
            continue
        side = int(signal[i])
        exit_i = i + int(exit_offset[i])
        entry_t, exit_t = ts[i] + minute, ts[exit_i] + minute
        # cobranças em (entrada, saída]
        a = np.searchsorted(funding_ts, entry_t, side="right")
        b = np.searchsorted(funding_ts, exit_t, side="right")
        funding = side * (cum[b] - cum[a])
        gross = long_ret[i] if side == 1 else short_ret[i]
        rows.append((ts[i], entry_t, exit_t, side, gross, costs.round_trip, funding))
        free_from = exit_i

    df = pl.DataFrame(
        rows,
        schema={
            "signal_ts": pl.Datetime("ms"),
            "entry_ts": pl.Datetime("ms"),
            "exit_ts": pl.Datetime("ms"),
            "side": pl.Int8,
            "gross": pl.Float64,
            "costs": pl.Float64,
            "funding": pl.Float64,
        },
        orient="row",
    )
    return df.with_columns((pl.col("gross") - pl.col("costs") - pl.col("funding")).alias("net"))


def summarize(trades: pl.DataFrame, period_days: float) -> dict[str, float]:
    """Números de um conjunto de trades."""
    if trades.is_empty():
        return {"trades": 0, "per_day": 0.0, "win_rate": 0.0, "gross_bps": 0.0,
                "net_bps": 0.0, "total_net": 0.0, "max_drawdown": 0.0}  # fmt: skip
    net = trades["net"].to_numpy()
    equity = np.cumsum(net)
    drawdown = np.maximum.accumulate(np.maximum(equity, 0)) - equity
    return {
        "trades": len(net),
        "per_day": len(net) / max(period_days, 1e-9),
        "win_rate": float((net > 0).mean()),
        "gross_bps": float(trades["gross"].mean() * 1e4),
        "net_bps": float(net.mean() * 1e4),
        "total_net": float(net.sum()),
        "max_drawdown": float(drawdown.max()),
    }


def top_days_share(trades: pl.DataFrame, k: int = 5) -> float:
    """Fração do lucro total que vem dos k melhores dias (concentração)."""
    if trades.is_empty():
        return 0.0
    daily = trades.group_by(pl.col("signal_ts").dt.date()).agg(pl.col("net").sum())["net"]
    total = float(daily.sum())
    if total <= 0:
        return float("nan")
    return float(daily.sort(descending=True).head(k).sum()) / total


def days_between(start, end) -> float:
    return (end - start) / timedelta(days=1)
