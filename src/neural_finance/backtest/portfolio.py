"""Backtest de carteira comprada e vendida (regra 5: sempre com custo).

Em cada rebalanceamento, os `k` ativos de maior nota entre os elegíveis ficam comprados
e os `k` de menor nota ficam vendidos, com pesos iguais: metade do capital de cada lado
(exposição bruta 1, líquida 0). Custo = giro × custo por lado, em que giro é a soma das
mudanças de peso (abrir, fechar e ajustar posições). O funding é pago por quem está
comprado quando a taxa é positiva e recebido por quem está vendido.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

from neural_finance.features.cross_section import Stops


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


@dataclass
class Step:
    """Um rebalanceamento: a decisão em `ts` e o resultado até o próximo."""

    ts: np.datetime64
    base: np.ndarray  # pesos sem a escala de risco
    weights: np.ndarray  # pesos efetivos (base × exposure)
    exposure: float
    vol: float  # volatilidade anual usada na escala (NaN sem alvo)
    turnover: float
    cost: float
    gross: float
    funding: float
    unscaled: float  # retorno da carteira sem escala, líquido de funding (entra no histórico)
    positions: int
    stopped: int = 0  # posições encerradas no stop (o custo da saída já está em `cost`)
    hit: np.ndarray | None = None  # por ativo: parado neste período (sai da carteira)

    @property
    def net(self) -> float:
        return self.gross - self.funding - self.cost


@dataclass
class State:
    """O que passa de um rebalanceamento para o seguinte."""

    base: np.ndarray  # pesos sem escala em carteira (a faixa de tolerância olha para eles)
    weights: np.ndarray  # pesos efetivos em carteira (o giro é medido contra eles)
    history: list[float]  # retornos sem escala dos períodos encerrados com posição

    @classmethod
    def empty(cls, n: int) -> State:
        return cls(np.zeros(n), np.zeros(n), [])

    def after(self, step: Step) -> State:
        history = [*self.history, step.unscaled] if step.positions else self.history
        if step.hit is None or not step.hit.any():
            return State(step.base, step.weights, history)
        # posição parada já saiu: o próximo rebalanceamento não a "mantém" nem a tem de saída
        return State(np.where(step.hit, 0.0, step.base), np.where(step.hit, 0.0, step.weights),
                     history)  # fmt: skip


def period_result(
    base: np.ndarray, scale: float, ret: np.ndarray, funding: np.ndarray
) -> tuple[float, float, float]:
    """(bruto, funding, retorno sem escala líquido de funding) de um período encerrado."""
    held = base != 0
    base_gross = float((base[held] * ret[held]).sum())
    base_funding = float((base[held] * np.nan_to_num(funding[held])).sum())
    return base_gross * scale, base_funding * scale, base_gross - base_funding


def exposure_for(
    history: Sequence[float],
    target_vol: float | None,
    periods_per_year: float,
    vol_window: int,
    prior_vol: float,
) -> tuple[float, float]:
    """(exposição, volatilidade anual usada). Só olha períodos já encerrados."""
    if target_vol is None:
        return 1.0, float("nan")
    recent = list(history)[-vol_window:]
    vol = float(np.std(recent, ddof=1) * np.sqrt(periods_per_year)) if len(recent) >= 30 else 0.0
    used = vol if vol > 0 else prior_vol
    return min(1.0, target_vol / used), used


def decide(
    score: np.ndarray,
    mask: np.ndarray,
    base_prev: np.ndarray,
    k: int,
    k_exit: int | None = None,
) -> np.ndarray:
    """Pesos sem escala de uma decisão. É a mesma função no backtest e ao vivo (regra 2)."""
    if k_exit is None:
        return target_weights(score, mask, k)
    return buffered_weights(score, mask, base_prev, k, k_exit)


def iter_portfolio(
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
    state: State | None = None,
    stops: Stops | None = None,
) -> Iterator[Step]:
    """Os rebalanceamentos em ordem. Todas as matrizes: linhas = `times`.

    k_exit: faixa de tolerância (ver buffered_weights); None = sem faixa.
    target_vol: volatilidade anual desejada. A exposição de cada período é
    target_vol / volatilidade dos últimos `vol_window` períodos da carteira sem escala
    (só passado), limitada a 1. Sem histórico suficiente, usa `prior_vol`.
    state: de onde continuar (o ao vivo passa o que está no diário); None = do zero.
    stops: resultado de cada ativo com stop (ver forward_stops); None = sem stop. Posição
    parada sai antes do fim do período e paga um custo de saída a mais (`cost_per_side`).
    """
    state = state or State.empty(score.shape[1])
    base_prev, prev = state.base, state.weights
    history = list(state.history)  # retornos sem escala, só de períodos já encerrados
    for i, t in enumerate(times):
        base = decide(score[i], mask[i], base_prev, k, k_exit)
        held = base != 0
        if held.any() and not np.isfinite(fwd_ret[i, held]).all():
            base = np.zeros_like(base)  # sem preço de saída para algum ativo: não opera
            held = base != 0
        scale, vol = exposure_for(history, target_vol, periods_per_year, vol_window, prior_vol)
        w = base * scale
        turnover = float(np.abs(w - prev).sum())
        ret_i, fund_i, hit = fwd_ret[i], fwd_funding[i], np.zeros(len(base), bool)
        if stops is not None:
            ret_i, fund_i, hit = stops.pick(i, base, ret_i, fund_i)
            hit &= held
        gross, funding, unscaled = period_result(base, scale, ret_i, fund_i)
        cost = (turnover + float(np.abs(w[hit]).sum())) * cost_per_side
        yield Step(
            t, base, w, scale, vol, turnover, cost,
            gross, funding, unscaled, int(held.sum()), int(hit.sum()), hit,
        )  # fmt: skip
        if held.any():
            history.append(unscaled)
        base_prev, prev = np.where(hit, 0.0, base), np.where(hit, 0.0, w)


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
    stops: Stops | None = None,
) -> pl.DataFrame:
    """Uma linha por rebalanceamento (ver iter_portfolio)."""
    steps = iter_portfolio(
        times, score, mask, fwd_ret, fwd_funding, k, cost_per_side, k_exit, target_vol,
        periods_per_year, vol_window, prior_vol, stops=stops,
    )  # fmt: skip
    rows = [
        (s.ts, s.gross, s.funding, s.turnover, s.cost, s.net, s.positions, s.exposure)
        for s in steps
    ]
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
