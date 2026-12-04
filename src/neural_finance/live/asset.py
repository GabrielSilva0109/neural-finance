"""Por que uma moeda está (ou não) na carteira: o que cada estratégia viu na decisão.

Cada estratégia ordena as moedas do universo por uma feature (funding somado em 72 h,
retorno de 30 dias), compra as k primeiras e vende as k últimas. Uma posição aberta só
sai quando a moeda deixa as k_exit primeiras do seu lado. Não há preço-alvo nem stop: a
entrada é a abertura da hora da decisão e a saída, a abertura do rebalanceamento em que
ela deixa a faixa.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from neural_finance.journal.store import Holding
from neural_finance.live.carteira import Run, SignalsConfig

# (decisão, modo, peso, preço de referência), da mais recente para trás
HistoryRow = tuple[datetime, str, float | None, float | None]


@dataclass(frozen=True)
class Reason:
    strategy: str
    feature: str
    horizon_h: int
    decided_at: datetime
    exposure: float  # escala de risco da decisão
    side: int  # 1 comprado, -1 vendido, 0 fora da carteira
    weight: float  # fração do capital da estratégia, já com a escala de risco
    share: float  # fração do capital total (alocação × peso)
    value: float | None  # a feature que gerou a nota
    rank: int | None  # posição no ranking do lado (1 = o primeiro); None: fora do universo
    rank_side: int  # lado a que `rank` se refere
    n_ranked: int  # moedas no ranking
    ref_price: float | None  # abertura da hora da decisão
    since: datetime | None  # primeira decisão seguida com a posição deste lado
    since_price: float | None  # abertura da hora em que entrou
    since_mode: str | None  # paper | replay (antes do papel começar, é a reconstrução)
    paper_since: datetime | None = None  # 1ª decisão em papel da sequência: o sinal chegou
    paper_price: float | None = None  # abertura daquela hora


def side_rank(holdings: list[Holding], symbol: str) -> tuple[int | None, int, int]:
    """(posição, lado, moedas no ranking). Fora da carteira, conta pelo lado mais perto."""
    scored = [h for h in holdings if h.score is not None and math.isfinite(h.score)]
    me = next((h for h in scored if h.symbol == symbol), None)
    if me is None:
        return None, 0, len(scored)
    above = sum(h.score > me.score for h in scored)  # type: ignore[operator]
    below = sum(h.score < me.score for h in scored)  # type: ignore[operator]
    if me.weight > 0 or (me.weight == 0 and above <= below):
        return above + 1, 1, len(scored)
    return below + 1, -1, len(scored)


def held_since(rows: list[HistoryRow], side: int) -> tuple[datetime, float | None, str] | None:
    """A primeira decisão da sequência atual com posição do lado `side`."""
    first = None
    for ts, mode, weight, price in rows:
        if side == 0 or weight is None or weight == 0 or (weight > 0) != (side > 0):
            break
        first = (ts, price, mode)
    return first


def paper_since(rows: list[HistoryRow], side: int) -> tuple[datetime, float | None] | None:
    """A primeira decisão em papel da sequência atual: quando o sinal chegou até você
    (se o modelo já tinha a posição na reconstrução, é depois da entrada dele)."""
    found = None
    for ts, mode, weight, price in rows:
        if side == 0 or weight is None or weight == 0 or (weight > 0) != (side > 0):
            break
        if mode == "paper":
            found = (ts, price)
    return found


def explain(
    symbol: str,
    runs: list[Run],
    cfg: SignalsConfig,
    history: Callable[[str, datetime], list[HistoryRow]],
) -> list[Reason]:
    """Uma razão por estratégia que já decidiu. `history(estratégia, até)` lê o diário."""
    out = []
    for run in runs:
        s = cfg.strategies[run.strategy]
        mine = next((h for h in run.holdings if h.symbol == symbol), None)
        weight = mine.weight if mine else 0.0
        side = (weight > 0) - (weight < 0)
        rank, rank_side, n = side_rank(run.holdings, symbol)
        rows = history(run.strategy, run.ts) if side else []
        since = held_since(rows, side) if side else None
        paper = paper_since(rows, side) if side else None
        out.append(
            Reason(
                strategy=run.strategy,
                feature=s.feature,
                horizon_h=s.horizon_h,
                decided_at=run.ts,
                exposure=run.decision.exposure,
                side=side,
                weight=weight,
                share=cfg.allocation.get(run.strategy, 0.0) * weight,
                value=mine.value if mine else None,
                rank=rank,
                rank_side=rank_side,
                n_ranked=n,
                ref_price=mine.ref_price if mine else None,
                since=since[0] if since else None,
                since_price=since[1] if since else None,
                since_mode=since[2] if since else None,
                paper_since=paper[0] if paper else None,
                paper_price=paper[1] if paper else None,
            )
        )
    return out
