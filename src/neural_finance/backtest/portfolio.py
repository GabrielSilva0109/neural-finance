"""Backtest de carteira comprada e vendida (regra 5: sempre com custo).

Em cada rebalanceamento, os `k` ativos de maior nota entre os elegíveis ficam comprados
e os `k` de menor nota ficam vendidos, com pesos iguais: metade do capital de cada lado
(exposição bruta 1, líquida 0). Custo = giro × custo por lado, em que giro é a soma das
mudanças de peso (abrir, fechar e ajustar posições). O funding é pago por quem está
comprado quando a taxa é positiva e recebido por quem está vendido.
"""

from __future__ import annotations

import numpy as np
import polars as pl


def target_weights(score: np.ndarray, mask: np.ndarray, k: int) -> np.ndarray:
    """Pesos de uma linha. Sem 2k elegíveis com nota, fica sem posição."""
    w = np.zeros(len(score))
    ok = np.flatnonzero(mask & np.isfinite(score))
    if len(ok) < 2 * k:
        return w
    order = ok[np.argsort(score[ok], kind="stable")]
    w[order[-k:]] = 0.5 / k
    w[order[:k]] = -0.5 / k
    return w


def run_portfolio(
    times: np.ndarray,
    score: np.ndarray,
    mask: np.ndarray,
    fwd_ret: np.ndarray,
    fwd_funding: np.ndarray,
    k: int,
    cost_per_side: float,
) -> pl.DataFrame:
    """Uma linha por rebalanceamento. Todas as matrizes: linhas = `times`."""
    prev = np.zeros(score.shape[1])
    rows = []
    for i, t in enumerate(times):
        w = target_weights(score[i], mask[i], k)
        held = w != 0
        if held.any() and not np.isfinite(fwd_ret[i, held]).all():
            w = np.zeros_like(w)  # sem preço de saída para algum ativo: não opera
            held = w != 0
        turnover = float(np.abs(w - prev).sum())
        gross = float((w[held] * fwd_ret[i, held]).sum())
        funding = float((w[held] * np.nan_to_num(fwd_funding[i, held])).sum())
        cost = turnover * cost_per_side
        rows.append((t, gross, funding, turnover, cost, gross - funding - cost, int(held.sum())))
        prev = w
    return pl.DataFrame(
        rows,
        schema={
            "ts": pl.Datetime("ms"),
            "gross": pl.Float64,
            "funding": pl.Float64,
            "turnover": pl.Float64,
            "cost": pl.Float64,
            "net": pl.Float64,
            "positions": pl.Int32,
        },  # fmt: skip
        orient="row",
    )


def summarize(periods: pl.DataFrame, periods_per_year: float) -> dict[str, float]:
    net = periods["net"].to_numpy()
    if len(net) == 0 or net.std() == 0:
        return {"ann_return": 0.0, "ann_vol": 0.0, "sharpe": 0.0, "max_drawdown": 0.0,
                "months_positive": 0.0, "top5_share": float("nan"), "turnover": 0.0,
                "gross_ann": 0.0, "funding_ann": 0.0, "cost_ann": 0.0}  # fmt: skip
    equity = np.cumsum(net)
    drawdown = np.maximum.accumulate(np.maximum(equity, 0)) - equity
    monthly = periods.group_by(pl.col("ts").dt.truncate("1mo")).agg(pl.col("net").sum())
    daily = periods.group_by(pl.col("ts").dt.date()).agg(pl.col("net").sum())["net"]
    total = float(daily.sum())
    top5 = float(daily.sort(descending=True).head(5).sum()) / total if total > 0 else float("nan")
    return {
        "ann_return": float(net.mean() * periods_per_year),
        "ann_vol": float(net.std(ddof=1) * np.sqrt(periods_per_year)),
        "sharpe": float(net.mean() / net.std(ddof=1) * np.sqrt(periods_per_year)),
        "max_drawdown": float(drawdown.max()),
        "months_positive": float((monthly["net"] > 0).mean()),
        "top5_share": top5,
        "turnover": float(periods["turnover"].mean()),
        "gross_ann": float(periods["gross"].mean() * periods_per_year),
        "funding_ann": float(periods["funding"].mean() * periods_per_year),
        "cost_ann": float(periods["cost"].mean() * periods_per_year),
    }
