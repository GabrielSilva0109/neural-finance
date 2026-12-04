"""Acompanhamento dos sinais: o resultado em papel cabe no backtest? Quanto andou a favor?

Só lê o diário (e o cache de barras, para o preço de saída de quem saiu do universo):

- faixa do backtest: por estratégia, o líquido somado dos períodos em papel contra o que
  a rodada 4 previu (esperado = n × média por período, faixa = ± 2 desvios × √n);
- posições: cada sequência de decisões seguidas com o ativo do mesmo lado é uma posição,
  da abertura da hora em que entrou à abertura da hora em que saiu. Acertou se o preço
  andou a favor. É o acerto da direção, sem custo e sem funding: nas estratégias de
  funding, parte do ganho vem da taxa recebida, que esta conta não pega. Uma posição
  que o modelo já tinha na reconstrução conta, em papel, da primeira decisão em papel
  (quando o sinal chegou até você), não da entrada reconstruída;
- giro: quanto cada decisão mexeu na carteira, contra o típico da reconstrução.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol

import numpy as np
import polars as pl

from neural_finance.journal.store import Fetch, Journal
from neural_finance.venues.binance.collect import PanelCache

PriceAt = Callable[[str, datetime], float | None]  # abertura de um ativo numa hora (UTC)


class Reference(Protocol):  # o que o backtest previu por período (configs/cripto/sinais.yaml)
    mean: float
    sd: float


@dataclass
class Band:
    strategy: str
    periods: int
    net: float  # líquido somado, em fração do capital da estratégia
    expected: float
    low: float
    high: float
    status: str  # sem dados | abaixo | dentro | acima
    drawdown: float  # maior queda do acumulado
    positive: int  # períodos com líquido positivo
    delay_min: float | None  # atraso médio da decisão em papel
    path: list[tuple[datetime, float]]  # acumulado ao fim de cada período


def bands(
    outcomes: pl.DataFrame, decisions: pl.DataFrame, reference: Mapping[str, Reference]
) -> list[Band]:
    out = []
    for name, ref in reference.items():
        o = outcomes.filter((pl.col("strategy") == name) & pl.col("net").is_not_null()).sort("ts")
        d = decisions.filter(pl.col("strategy") == name)
        delay = (d["created_at"] - d["ts"]).dt.total_seconds().mean() if d.height else None
        n = o.height
        net = o["net"].to_numpy() if n else np.zeros(0)
        total = float(net.sum())
        expected, half = n * ref.mean, 2 * ref.sd * math.sqrt(n)
        if n == 0:
            status = "sem dados"
        elif total < expected - half:
            status = "abaixo"
        elif total > expected + half:
            status = "acima"
        else:
            status = "dentro"
        equity = np.cumsum(net)
        dd = float((np.maximum.accumulate(np.maximum(equity, 0)) - equity).max()) if n else 0.0
        out.append(Band(
            name, n, total, expected, expected - half, expected + half, status, dd,
            int((net > 0).sum()), None if delay is None else float(delay) / 60,  # type: ignore[arg-type]
            list(zip(o["end_ts"].to_list(), equity.tolist(), strict=True)),
        ))  # fmt: skip
    return out


@dataclass
class Spell:
    """Uma posição: decisões seguidas da mesma estratégia com o ativo do mesmo lado."""

    strategy: str
    symbol: str
    side: int  # 1 comprado, -1 vendido
    entry_ts: datetime
    entry_price: float | None  # abertura da hora em que entrou
    mode: str  # da decisão de entrada: paper (dava para seguir) ou replay (reconstrução)
    weight: float  # peso na decisão mais recente da posição
    exit_ts: datetime | None = None  # None: ainda aberta
    exit_price: float | None = None
    paper_ts: datetime | None = None  # primeira decisão em papel: o sinal chegou a você
    paper_price: float | None = None

    def move(self, price: float | None = None, paper: bool = False) -> float | None:
        """Quanto o preço andou a favor desde a entrada do modelo (ou, com `paper`, desde
        a primeira recomendação em papel): até a saída, ou até `price`."""
        start = self.paper_price if paper else self.entry_price
        end = self.exit_price if self.exit_ts is not None else price
        if not start or end is None or not math.isfinite(end) or end <= 0:
            return None
        return self.side * (end / start - 1)


def spells(
    positions: pl.DataFrame, decisions: pl.DataFrame, price_at: PriceAt | None = None
) -> list[Spell]:
    """As posições de cada estratégia, na ordem das decisões (em papel e reconstruídas).

    `positions` tem uma linha por ativo do universo ou da carteira em cada decisão. Se um
    ativo some (saiu do universo e da carteira), a posição acabou na primeira decisão sem
    ele, e o preço daquela hora vem de `price_at`.
    """
    order: dict[str, tuple[list[datetime], list[str], dict[datetime, int]]] = {}
    for (name,), g in decisions.sort("ts").group_by(["strategy"], maintain_order=True):
        times = g["ts"].to_list()
        order[str(name)] = (times, g["mode"].to_list(), {t: i for i, t in enumerate(times)})

    def price(symbol: str, ts: datetime, known: float | None) -> float | None:
        if known is not None and math.isfinite(known):
            return known
        return price_at(symbol, ts) if price_at is not None else None

    out: list[Spell] = []
    rows = positions.sort("ts").group_by(["strategy", "symbol"], maintain_order=True)
    for (name, symbol), g in rows:
        if name not in order:
            continue
        times, modes, index = order[str(name)]
        cur: Spell | None = None
        last = -1
        for ts, w, px in zip(g["ts"].to_list(), g["weight"].to_list(), g["ref_price"].to_list(),
                             strict=True):  # fmt: skip
            i = index.get(ts)
            if i is None:
                continue
            side = 0 if not w else (1 if w > 0 else -1)
            if cur is not None and (i > last + 1 or side != cur.side):
                end = times[last + 1]  # sumiu numa decisão do meio, ou mudou de lado agora
                cur.exit_ts = end
                cur.exit_price = price(str(symbol), end, px if end == ts else None)
                out.append(cur)
                cur = None
            if cur is not None:
                cur.weight = float(w)
            elif side:
                cur = Spell(str(name), str(symbol), side, ts, price(str(symbol), ts, px),
                            modes[i], float(w))  # fmt: skip
            if cur is not None and cur.paper_ts is None and modes[i] == "paper":
                cur.paper_ts, cur.paper_price = ts, price(str(symbol), ts, px)
            last = i
        if cur is not None and last < len(times) - 1:  # sumiu depois da última linha
            cur.exit_ts = times[last + 1]
            cur.exit_price = price(str(symbol), times[last + 1], None)
        if cur is not None:
            out.append(cur)
    return out


def _mean(xs: list[float]) -> float | None:
    return float(np.mean(xs)) if xs else None


@dataclass
class HitRate:
    strategy: str
    mode: str  # paper: da 1ª decisão em papel à saída | replay: inteira na reconstrução
    closed: int  # encerradas com preço de entrada e de saída
    wins: int  # andaram a favor
    mean_win: float | None
    mean_loss: float | None
    mean: float | None
    unpriced: int  # encerradas sem preço (ficam fora da conta)


def hit_rates(all_spells: list[Spell], strategies: Iterable[str]) -> list[HitRate]:
    out = []
    for name in strategies:
        for mode in ("paper", "replay"):
            paper = mode == "paper"
            mine = (s for s in all_spells
                    if s.strategy == name and (s.paper_ts is not None) == paper)  # fmt: skip
            closed = [s for s in mine if s.exit_ts is not None]
            moves = [m for s in closed if (m := s.move(paper=paper)) is not None]
            wins = [m for m in moves if m > 0]
            losses = [m for m in moves if m <= 0]
            out.append(HitRate(name, mode, len(moves), len(wins), _mean(wins), _mean(losses),
                               _mean(moves), len(closed) - len(moves)))  # fmt: skip
    return out


@dataclass
class Entry:
    """De onde vem a recomendação atual de um ativo, somando as estratégias."""

    parts: list[tuple[Spell, float]]  # posição aberta de cada estratégia, fatia do capital total

    def _paper(self, s: Spell, paper: bool) -> bool:
        return paper and s.paper_ts is not None

    def move(self, price: float | None, paper: bool = True) -> float | None:
        """Movimento a favor por unidade de exposição (média pesada pelas fatias), desde a
        primeira recomendação em papel ou, com paper=False, desde a entrada do modelo."""
        num = den = 0.0
        for s, share in self.parts:
            m = s.move(price, self._paper(s, paper))
            if m is None:
                return None
            num += abs(share) * m
            den += abs(share)
        return num / den if den else None

    @property
    def side(self) -> int:
        net = sum(share for _, share in self.parts)
        return 0 if net == 0 else (1 if net > 0 else -1)

    def price(self, paper: bool = True) -> float | None:
        """Preço médio de entrada (só quando todas as partes estão do mesmo lado)."""
        if len({s.side for s, _ in self.parts}) != 1:
            return None
        starts = [(abs(share), s.paper_price if self._paper(s, paper) else s.entry_price)
                  for s, share in self.parts]  # fmt: skip
        if any(not px for _, px in starts):
            return None
        inverse = sum(w / px for w, px in starts)  # type: ignore[operator]
        return sum(w for w, _ in starts) / inverse if inverse else None

    def since(self, paper: bool = True) -> datetime:
        return min((s.paper_ts if self._paper(s, paper) else s.entry_ts)  # type: ignore[misc]
                   for s, _ in self.parts)  # fmt: skip

    @property
    def mode(self) -> str:
        modes = {s.mode for s, _ in self.parts}
        return modes.pop() if len(modes) == 1 else "misto"


def entries(all_spells: list[Spell], allocation: Mapping[str, float]) -> dict[str, Entry]:
    """Ativo → posições abertas que formam a recomendação de agora."""
    out: dict[str, Entry] = {}
    for s in all_spells:
        if s.exit_ts is None and s.weight:
            share = allocation.get(s.strategy, 0.0) * s.weight
            out.setdefault(s.symbol, Entry([])).parts.append((s, share))
    return out


@dataclass
class Turnover:
    strategy: str
    last: float | None  # giro da decisão em papel mais recente (soma de |peso novo − antigo|)
    last_cost: float | None  # em fração do capital da estratégia
    typical: float | None  # giro médio das decisões reconstruídas: o ritmo do backtest
    decided_at: datetime | None


def turnovers(decisions: pl.DataFrame, strategies: Iterable[str]) -> list[Turnover]:
    out = []
    for name in strategies:
        d = decisions.filter(pl.col("strategy") == name)
        paper = d.filter(pl.col("mode") == "paper").sort("ts")
        replay = d.filter((pl.col("mode") == "replay") & pl.col("turnover").is_not_null())
        last = paper.row(-1, named=True) if paper.height else None
        out.append(Turnover(
            name,
            last["turnover"] if last else None,
            last["cost"] if last else None,
            float(replay["turnover"].mean()) if replay.height else None,  # type: ignore[arg-type]
            last["ts"] if last else None,
        ))  # fmt: skip
    return out


@dataclass
class Tracking:
    bands: list[Band]
    spells: list[Spell]
    hits: list[HitRate]
    turnover: list[Turnover]
    fetch: Fetch | None  # a coleta mais recente


def read_tracking(
    journal: Journal, reference: Mapping[str, Reference], price_at: PriceAt | None = None
) -> Tracking:
    every = journal.decisions(None)
    found = spells(journal.all_positions(), every, price_at)
    return Tracking(
        bands(journal.outcomes("paper"), journal.decisions("paper"), reference),
        found,
        hit_rates(found, reference),
        turnovers(every, reference),
        journal.last_fetch(),
    )


def cached_opens(cache: PanelCache) -> PriceAt:
    """Abertura de um ativo numa hora, lida do cache de barras (sem rede)."""
    memo: dict[str, dict[int, float]] = {}

    def price_at(symbol: str, ts: datetime) -> float | None:
        if symbol not in memo:
            stored = cache.load(symbol, "klines")
            memo[symbol] = (
                dict(zip(stored.data["open_time"].to_list(), stored.data["open"].to_list(),
                         strict=True))  # fmt: skip
                if stored is not None else {}
            )
        return memo[symbol].get(int(ts.replace(tzinfo=UTC).timestamp() * 1000))

    return price_at
