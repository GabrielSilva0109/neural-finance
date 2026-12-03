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


def buffered_weights(
    score: np.ndarray, mask: np.ndarray, prev: np.ndarray, k: int, k_exit: int
) -> np.ndarray:
    """Como target_weights, mas com faixa de tolerância para reduzir o giro.

    Uma posição aberta só sai quando o ativo deixa os `k_exit` melhores (ou piores, do
    lado vendido). As vagas que sobram vão para os mais bem colocados que ainda não estão
    na carteira. Com k_exit == k, é igual a target_weights.
    """
    w = np.zeros(len(score))
    ok = np.flatnonzero(mask & np.isfinite(score))
    if len(ok) < 2 * k:
        return w
    order = ok[np.argsort(score[ok], kind="stable")]
    for side, ranked in ((1, order[::-1]), (-1, order)):
        zone = set(ranked[:k_exit].tolist())
        keep = [j for j in np.flatnonzero(np.sign(prev) == side) if j in zone]
        taken = set(np.flatnonzero(w != 0).tolist())
        chosen = keep[:k]
        for j in ranked:
            if len(chosen) >= k:
                break
            if j not in chosen and j not in taken:
                chosen.append(int(j))
        w[chosen] = side * 0.5 / k
    return w


def run_portfolio(
    times: np.ndarray,
    score: np.ndarray,
    mask: np.ndarray,
    fwd_ret: np.ndarray,
    fwd_funding: np.ndarray,
    k: int,
    cost_per_side: float,
    k_exit: int | None = None,
    target_vol: float | None = None,
    periods_per_year: float = 365 * 3,
    vol_window: int = 90,
    prior_vol: float = 0.6,
) -> pl.DataFrame:
    """Uma linha por rebalanceamento. Todas as matrizes: linhas = `times`.

    k_exit: faixa de tolerância (ver buffered_weights); None = sem faixa.
    target_vol: volatilidade anual desejada. A exposição de cada período é
    target_vol / volatilidade dos últimos `vol_window` períodos da carteira sem escala
    (só passado), limitada a 1. Sem histórico suficiente, usa `prior_vol`.
    """
    base_prev = np.zeros(score.shape[1])
    prev = np.zeros(score.shape[1])
    history: list[float] = []  # retornos da carteira sem escala, só períodos já encerrados
    rows = []
    for i, t in enumerate(times):
        if k_exit is None:
            base = target_weights(score[i], mask[i], k)
        else:
            base = buffered_weights(score[i], mask[i], base_prev, k, k_exit)
        held = base != 0
        if held.any() and not np.isfinite(fwd_ret[i, held]).all():
            base = np.zeros_like(base)  # sem preço de saída para algum ativo: não opera
            held = base != 0
        scale = 1.0
        if target_vol is not None:
            recent = history[-vol_window:]
            vol = np.std(recent, ddof=1) * np.sqrt(periods_per_year) if len(recent) >= 30 else 0
            scale = min(1.0, target_vol / (vol if vol > 0 else prior_vol))
        w = base * scale
        turnover = float(np.abs(w - prev).sum())
        base_gross = float((base[held] * fwd_ret[i, held]).sum())
        base_funding = float((base[held] * np.nan_to_num(fwd_funding[i, held])).sum())
        gross, funding = base_gross * scale, base_funding * scale
        cost = turnover * cost_per_side
        rows.append(
            (t, gross, funding, turnover, cost, gross - funding - cost, int(held.sum()), scale)
        )
        if held.any():
            history.append(base_gross - base_funding)
        base_prev, prev = base, w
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
            "exposure": pl.Float64,
        },  # fmt: skip
        orient="row",
    )


def summarize(periods: pl.DataFrame, periods_per_year: float) -> dict[str, float]:
    net = periods["net"].to_numpy()
    if len(net) == 0 or net.std() == 0:
        return {"ann_return": 0.0, "ann_vol": 0.0, "sharpe": 0.0, "max_drawdown": 0.0,
                "months_positive": 0.0, "top5_share": float("nan"), "turnover": 0.0,
                "gross_ann": 0.0, "funding_ann": 0.0, "cost_ann": 0.0, "exposure": 0.0}  # fmt: skip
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
        "exposure": float(periods["exposure"].mean()) if "exposure" in periods.columns else 1.0,
    }
