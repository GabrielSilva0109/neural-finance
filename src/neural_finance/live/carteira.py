"""Sinais ao vivo da carteira: o backtest continuado a partir do diário (regra 2).

Em cada rebalanceamento, para cada estratégia:
1. lê do diário o estado (pesos em carteira e retornos passados);
2. fecha o resultado do período anterior com os preços que já saíram;
3. se faltam rebalanceamentos (primeira vez, ou o computador ficou desligado), refaz os
   que faltam com os dados passados, marcados como 'replay';
4. decide os pesos da hora com as mesmas funções do backtest e grava como 'paper'.

A primeira decisão em papel de cada estratégia só sai na hora (até `late_warning_minutes`
depois do rebalanceamento): começar com uma decisão velha poria no registro horas em que
não dava para ter seguido o sinal.

A única regra que o backtest não tem: ativo com retirada marcada pela Binance, ou fora
de negociação, não pode entrar (o backtest não tinha como saber disso antes).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from neural_finance.backtest.portfolio import (
    State,
    Step,
    decide,
    exposure_for,
    iter_portfolio,
    period_result,
)
from neural_finance.config import load_yaml
from neural_finance.features.cross_section import (
    compute_features,
    cross_rank,
    eligible,
    forward_returns,
)
from neural_finance.journal.store import Decision, Holding, Journal
from neural_finance.venues.binance.panel import Panel


class Strategy(BaseModel):
    feature: str
    sign: int
    horizon_h: int


class Reference(BaseModel):
    mean: float  # retorno líquido médio por período no backtest
    sd: float  # desvio padrão por período


class SignalsConfig(BaseModel):
    universe_top: int
    min_history_days: int
    k: int
    k_exit: int | None
    rebalance_hour: int
    target_vol: float | None
    vol_window_days: int
    prior_vol: float
    cost_per_side: float
    strategies: dict[str, Strategy]
    allocation: dict[str, float]
    capital_usdt: float
    prefilter_top: int
    panel_days: int
    run_delay_minutes: int
    late_warning_minutes: int
    net_min_share: float = 0.25  # ordens consolidadas: abaixo disso as estratégias se anulam
    journal: Path
    reference: dict[str, Reference]

    def periods_per_year(self, name: str) -> float:
        return 365 * 24 / self.strategies[name].horizon_h

    def vol_window(self, name: str) -> int:
        return int(self.vol_window_days * 24 / self.strategies[name].horizon_h)


def load_signals_config(name: str = "sinais") -> SignalsConfig:
    return SignalsConfig.model_validate(load_yaml("cripto", name))


def _epoch_hours(times: np.ndarray) -> np.ndarray:
    return times.astype("datetime64[h]").astype("int64")


def slot_at(now: datetime, horizon_h: int, rebalance_hour: int) -> datetime:
    """Último rebalanceamento da estratégia em ou antes de `now` (UTC, sem fuso)."""
    hour = now.replace(minute=0, second=0, microsecond=0)
    h = int(np.datetime64(hour, "h").astype("int64"))
    return hour - timedelta(hours=(h - rebalance_hour) % horizon_h)


def next_run(now: datetime, cfg: SignalsConfig) -> datetime:
    """Próximo rebalanceamento de qualquer estratégia, mais a folga para os dados chegarem."""
    delay = timedelta(minutes=cfg.run_delay_minutes)
    nxt = [
        slot_at(now - delay, s.horizon_h, cfg.rebalance_hour) + timedelta(hours=s.horizon_h)
        for s in cfg.strategies.values()
    ]
    return min(nxt) + delay


def net_weights(
    books: list[tuple[float, list[Holding]]], min_share: float
) -> tuple[dict[str, float], set[str]]:
    """Soma as estratégias (fração do capital, pesos) num peso por ativo.

    Quando uma estratégia compra o que outra vende, o líquido pode sobrar pequeno perto
    do que cada uma pede. Se o líquido for menor que `min_share` da soma dos módulos, as
    estratégias se anulam: o ativo fica zerado (não vale o custo de operar) e volta no
    segundo item. O registro em papel não muda: cada estratégia é medida separada.
    """
    net: dict[str, float] = {}
    gross: dict[str, float] = {}
    for share, holdings in books:
        for x in holdings:
            net[x.symbol] = net.get(x.symbol, 0.0) + share * x.weight
            gross[x.symbol] = gross.get(x.symbol, 0.0) + share * abs(x.weight)
    cancelled = {s for s, g in gross.items() if g > 0 and abs(net[s]) < min_share * g}
    return {s: 0.0 if s in cancelled else w for s, w in net.items()}, cancelled


@dataclass
class Prepared:
    """O que o painel dá, calculado uma vez para todas as estratégias."""

    panel: Panel
    feats: dict[str, np.ndarray]
    tradable: np.ndarray  # por coluna: pode entrar agora

    @classmethod
    def build(cls, panel: Panel, tradable: set[str] | frozenset[str]) -> Prepared:
        ok = np.array([s in tradable for s in panel.symbols], dtype=bool)
        return cls(panel, compute_features(panel), ok)


@dataclass
class Closed:
    ts: datetime
    end_ts: datetime
    gross: float
    funding: float
    cost: float

    @property
    def net(self) -> float:
        return self.gross - self.funding - self.cost


@dataclass
class Run:
    """O que aconteceu com uma estratégia numa execução."""

    strategy: str
    ts: datetime
    new: bool  # False: a decisão desta hora já estava no diário
    decision: Decision
    holdings: list[Holding]
    previous: list[Holding]  # pesos da decisão 'paper' anterior (para as mudanças)
    vol: float = math.nan
    n_eligible: int = 0
    replayed: int = 0
    closed: Closed | None = None
    warnings: list[str] = field(default_factory=list)


def _nan_to_none(x: float) -> float | None:
    return None if x is None or not math.isfinite(x) else float(x)


def _to_dt(t: np.datetime64) -> datetime:
    return t.astype("datetime64[ms]").astype(datetime)


def _holdings(
    symbols: list[str], score: np.ndarray, value: np.ndarray, base: np.ndarray, w: np.ndarray,
    price: np.ndarray, mask: np.ndarray,
) -> list[Holding]:  # fmt: skip
    keep = np.flatnonzero(mask | (w != 0))
    return [
        Holding(symbols[j], _nan_to_none(score[j]), _nan_to_none(value[j]), float(base[j]),
                float(w[j]), _nan_to_none(price[j]))
        for j in keep
    ]  # fmt: skip


def _vector(holdings: list[Holding], col: dict[str, int], n: int, attr: str) -> np.ndarray:
    v = np.zeros(n)
    for h in holdings:
        if h.symbol in col:
            v[col[h.symbol]] = getattr(h, attr)
    return v


def run_strategy(
    journal: Journal,
    cfg: SignalsConfig,
    name: str,
    prep: Prepared,
    now: datetime,
    git: str,
) -> Run | None:
    """None: a estratégia ainda não começou e o rebalanceamento da hora já passou."""
    s = cfg.strategies[name]
    h = s.horizon_h
    tau = slot_at(now, h, cfg.rebalance_hour)
    last_paper = journal.last_decision(name, tau, mode="paper")
    previous = journal.holdings(name, last_paper.ts) if last_paper else []

    existing = journal.decision(name, tau)
    if existing is not None:
        return Run(name, tau, False, existing, journal.holdings(name, tau), previous)
    if last_paper is None and now - tau > timedelta(minutes=cfg.late_warning_minutes):
        return None  # o registro em papel começa num rebalanceamento em que dava para agir

    p = prep.panel
    n = len(p.symbols)
    col = {sym: j for j, sym in enumerate(p.symbols)}
    tau64 = np.datetime64(tau, "ms")
    min_h = cfg.min_history_days * 24
    slots = np.flatnonzero(
        ((_epoch_hours(p.hours) - cfg.rebalance_hour) % h == 0) & (p.hours <= tau64)
    )
    slots = slots[slots >= min_h]  # antes disso o painel não mede o histórico mínimo
    if len(slots) == 0 or p.hours[slots[-1]] != tau64:
        raise RuntimeError(f"o painel não cobre o rebalanceamento de {tau:%Y-%m-%d %H:%M} UTC")
    times = p.hours[slots]
    mask = eligible(p, slots, cfg.universe_top, min_h)
    value = prep.feats[s.feature][slots]
    score = s.sign * cross_rank(value, mask)
    ret, fund = forward_returns(p, slots, h)
    run = Run(name, tau, True, None, [], previous)  # type: ignore[arg-type]

    # 1-2. estado do diário e fechamento do período anterior
    last = journal.last_decision(name, tau)
    pos = int(np.searchsorted(times, np.datetime64(last.ts, "ms"))) if last else len(times)
    in_panel = last is not None and pos < len(times) and times[pos] == np.datetime64(last.ts, "ms")
    if in_panel:
        held = journal.holdings(name, last.ts)
        missing = [x.symbol for x in held if x.weight != 0 and x.symbol not in col]
        base_prev = _vector(held, col, n, "base_weight")
        if not journal.has_outcome(name, last.ts):
            gross, funding, unscaled = period_result(base_prev, last.exposure, ret[pos], fund[pos])
            if missing:
                gross = funding = unscaled = math.nan
                run.warnings.append(f"sem preço para {', '.join(missing)}: resultado não medido")
            end = last.ts + timedelta(hours=h)
            journal.write_outcome(
                name, last.ts, end, _nan_to_none(gross), _nan_to_none(funding), last.cost,
                _nan_to_none(unscaled), last.positions,
            )  # fmt: skip
            if last.mode == "paper":
                run.closed = Closed(last.ts, end, gross, funding, last.cost)
        state = State(base_prev, _vector(held, col, n, "weight"), journal.history(name, tau))
        replay = np.arange(pos + 1, len(times) - 1)
    else:
        if last is not None:
            run.warnings.append(
                f"a última decisão ({last.ts:%d/%m %H:%M} UTC) é antiga demais para o painel: "
                "estado reconstruído do zero"
            )
        state = State.empty(n)
        replay = np.arange(0, len(times) - 1)

    # 3. rebalanceamentos que faltam, com dados passados
    steps = iter_portfolio(
        times[replay], score[replay], mask[replay], ret[replay], fund[replay], cfg.k,
        cfg.cost_per_side, cfg.k_exit, cfg.target_vol, cfg.periods_per_year(name),
        cfg.vol_window(name), cfg.prior_vol, state=state,
    )  # fmt: skip
    for i, step in zip(replay, steps, strict=True):
        _write_replay(
            journal, name, h, step, p, slots[i], score[i], value[i], mask[i], git, now
        )
        state = state.after(step)
        run.replayed += 1

    # 4. a decisão da hora
    i = len(times) - 1
    m = mask[i] & prep.tradable
    base = decide(score[i], m, state.base, cfg.k, cfg.k_exit)
    scale, vol = exposure_for(
        state.history, cfg.target_vol, cfg.periods_per_year(name), cfg.vol_window(name),
        cfg.prior_vol,
    )  # fmt: skip
    w = base * scale
    prev_w = _vector(previous, col, n, "weight")
    turnover = float(np.abs(w - prev_w).sum())
    gone = [x.symbol for x in previous if x.weight != 0 and x.symbol not in col]
    turnover += sum(abs(x.weight) for x in previous if x.symbol in gone)
    if gone:
        run.warnings.append(f"fora do painel, zerar: {', '.join(gone)}")
    dropped = np.flatnonzero(mask[i] & ~prep.tradable)
    if len(dropped):
        names = ", ".join(p.symbols[j] for j in dropped)
        run.warnings.append(f"no universo mas sem negociação livre (retirada marcada?): {names}")

    run.decision = Decision(
        name, tau, "paper", h, scale, turnover * cfg.cost_per_side, int((base != 0).sum())
    )
    run.holdings = _holdings(p.symbols, score[i], value[i], base, w, p.open[slots[i]], m)
    run.vol, run.n_eligible = vol, int(m.sum())
    journal.write_decision(
        run.decision, _nan_to_none(vol), turnover, run.n_eligible, git, now, run.holdings
    )
    if run.n_eligible < 2 * cfg.k:
        run.warnings.append(f"só {run.n_eligible} ativos elegíveis: sem posição")
    return run


def _write_replay(
    journal: Journal, name: str, h: int, step: Step, p: Panel, row: int,
    score: np.ndarray, value: np.ndarray, mask: np.ndarray, git: str, now: datetime,
) -> None:  # fmt: skip
    ts = _to_dt(step.ts)
    decision = Decision(name, ts, "replay", h, step.exposure, step.cost, step.positions)
    holdings = _holdings(p.symbols, score, value, step.base, step.weights, p.open[row], mask)
    journal.write_decision(
        decision, _nan_to_none(step.vol), step.turnover, int(mask.sum()), git, now, holdings
    )
    journal.write_outcome(
        name, ts, ts + timedelta(hours=h), step.gross, step.funding, step.cost, step.unscaled,
        step.positions,
    )  # fmt: skip
