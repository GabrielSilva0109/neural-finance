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
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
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
    Stops,
    cap_extremes,
    compute_features,
    cross_rank,
    eligible,
    forward_returns,
    forward_stops,
    range_24h,
)
from neural_finance.journal.store import Decision, Fetch, Holding, Journal
from neural_finance.venues.binance.collect import (
    FetchStats,
    PanelCache,
    Quality,
    live_panel,
    panel_quality,
)
from neural_finance.venues.binance.live import Getter, Market, top_by_volume
from neural_finance.venues.binance.panel import Panel


class Strategy(BaseModel):
    feature: str
    sign: int
    horizon_h: int
    # Opcionais (None = como no backtest da rodada 4). Mudar qualquer um muda a estratégia:
    # só vale depois do teste antes/depois (scripts/cripto/ab_filtros.py).
    value_cap: float | None = None  # tira do universo quem tem |feature| acima disso
    stop_loss: float | None = None  # fecha a posição se o preço andar isso contra ela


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
    cache_dir: Path | None = None  # barras e funding já baixados; None: baixa tudo toda vez
    run_delay_minutes: int
    late_warning_minutes: int
    min_liquidity_usd: float | None = None  # piso do volume de 30 dias para entrar no universo
    max_range_24h: float | None = None  # fora do universo: moeda que andou mais que isso em 24 h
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
        feats = {**compute_features(panel), "range_24h": range_24h(panel)}
        return cls(panel, feats, ok)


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


def existing_run(journal: Journal, cfg: SignalsConfig, name: str, now: datetime) -> Run | None:
    """A decisão oficial da hora para a estratégia, se já estiver no diário."""
    tau = slot_at(now, cfg.strategies[name].horizon_h, cfg.rebalance_hour)
    decision = journal.decision(name, tau)
    if decision is None:
        return None
    last_paper = journal.last_decision(name, tau, mode="paper")
    previous = journal.holdings(name, last_paper.ts) if last_paper else []
    return Run(name, tau, False, decision, journal.holdings(name, tau), previous)


def needs_decision(journal: Journal, cfg: SignalsConfig, name: str, now: datetime) -> bool:
    """Falta a decisão da hora e ela pode ser tomada agora.

    A primeira decisão em papel de uma estratégia só sai na hora (até
    `late_warning_minutes` depois do rebalanceamento); as seguintes saem mesmo atrasadas.
    """
    tau = slot_at(now, cfg.strategies[name].horizon_h, cfg.rebalance_hour)
    if journal.decision(name, tau) is not None:
        return False
    started = journal.last_decision(name, tau, mode="paper") is not None
    return started or now - tau <= timedelta(minutes=cfg.late_warning_minutes)


def starts_at(cfg: SignalsConfig, name: str, now: datetime) -> datetime:
    """Próximo rebalanceamento da estratégia (quando uma que ainda não começou começa)."""
    h = cfg.strategies[name].horizon_h
    return slot_at(now, h, cfg.rebalance_hour) + timedelta(hours=h)


def consolidate(
    runs: list[Run], allocation: dict[str, float], min_share: float
) -> tuple[dict[str, float], dict[str, float], set[str]]:
    """(alvo, antes, anulados): peso por ativo somando as estratégias.

    `antes` é a carteira consolidada antes do rebalanceamento desta execução: a
    estratégia que não rebalanceia agora (ex.: a de 24 h às 09 UTC) só mantém.
    """
    current = max(r.ts for r in runs)
    now_books = [(allocation.get(r.strategy, 0.0), r.holdings) for r in runs]
    before_books = [
        (allocation.get(r.strategy, 0.0), r.previous if r.ts == current else r.holdings)
        for r in runs
    ]
    target, cancelled = net_weights(now_books, min_share)
    before, _ = net_weights(before_books, min_share)  # o que se anulava antes não foi operado
    return target, before, cancelled


@dataclass(frozen=True)
class Breach:
    """Posição que passou do stop no período em aberto: o certo é fechá-la agora."""

    strategy: str
    symbol: str
    side: int
    entry: float  # preço de abertura do período (a base do stop, como no backtest)
    stop_price: float
    move: float  # quanto o preço andou contra a posição (fração, negativa)


def breached_stops(
    runs: list[Run], strategies: dict[str, Strategy], prices: dict[str, float]
) -> list[Breach]:
    """Posições dos `runs` cujo preço de agora já passou do stop da estratégia."""
    out = []
    for r in runs:
        stop = strategies[r.strategy].stop_loss
        if not stop:
            continue
        for x in r.holdings:
            px = prices.get(x.symbol)
            if x.weight == 0 or not x.ref_price or px is None or not math.isfinite(px):
                continue
            side = 1 if x.weight > 0 else -1
            move = side * (px / x.ref_price - 1)
            if move <= -stop:
                out.append(Breach(r.strategy, x.symbol, side, x.ref_price,
                                  x.ref_price * (1 - side * stop), move))  # fmt: skip
    return out


def without_held(runs: list[Run], pairs: set[tuple[str, str]]) -> list[Run]:
    """Cópia dos `runs` com as posições (estratégia, ativo) de `pairs` zeradas: é o que vai
    para as ordens consolidadas quando a posição foi parada ou retirada à mão."""
    if not pairs:
        return runs
    return [
        replace(r, holdings=[replace(x, weight=0.0, base_weight=0.0)
                             if (r.strategy, x.symbol) in pairs else x
                             for x in r.holdings])  # fmt: skip
        for r in runs
    ]


def without_breached(runs: list[Run], breaches: list[Breach]) -> list[Run]:
    """Cópia dos `runs` com as posições paradas zeradas (para as ordens consolidadas)."""
    return without_held(runs, {(b.strategy, b.symbol) for b in breaches})


@dataclass
class Decided:
    runs: list[Run]
    waiting: dict[str, datetime]  # estratégia que ainda não começou → quando começa
    panel: Panel
    n_top: int  # ativos entre os mais negociados
    n_extra: int  # ativos que só entraram por estarem em carteira
    fetch: FetchStats
    quality: Quality
    rebuilt: dict[str, tuple[int, int]] = field(default_factory=dict)  # (apagadas, refeitas)


def decide_now(
    cfg: SignalsConfig,
    journal: Journal,
    rest: Getter,
    market: Market,
    now_ms: int,
    git: str,
    redo: bool = False,
    cache: PanelCache | None = None,
    rebuild: bool = False,
) -> Decided:
    """Baixa o painel (só o que falta, com cache) e toma (ou lê) a decisão oficial da hora
    de cada estratégia. A coleta e a qualidade dos dados ficam no diário."""
    now = datetime.fromtimestamp(now_ms / 1000, UTC).replace(tzinfo=None)
    top = top_by_volume(rest.get("/fapi/v1/ticker/24hr"), market.tradable, cfg.prefilter_top)
    extra = sorted(journal.held_symbols() - set(top))
    panel, fetch = live_panel(rest, top + extra, cfg.panel_days * 24, now_ms, cache)
    quality = panel_quality(panel)
    journal.write_fetch(fetch_record(panel, fetch, quality, now, git))
    prep = Prepared.build(panel, market.tradable)
    runs, waiting, rebuilt = [], {}, {}  # rebuilt: estratégia → (apagadas, refeitas)
    for name, s in cfg.strategies.items():
        with journal.transaction():
            if rebuild:
                rebuilt[name] = rebuild_replay(journal, cfg, name, prep, now, git)
            if redo:
                journal.delete_from(name, slot_at(now, s.horizon_h, cfg.rebalance_hour))
            run = run_strategy(journal, cfg, name, prep, now, git)
        if run is None:
            waiting[name] = starts_at(cfg, name, now)
        else:
            runs.append(run)
    return Decided(runs, waiting, panel, len(top), len(extra), fetch, quality, rebuilt)


def fetch_record(panel: Panel, f: FetchStats, q: Quality, now: datetime, git: str) -> Fetch:
    def names(symbols: list[str]) -> str:
        more = f" e mais {len(symbols) - 12}" if len(symbols) > 12 else ""
        return ", ".join(symbols[:12]) + more

    return Fetch(
        ts=_to_dt(panel.hours[-1]), created_at=now, symbols=f.symbols, from_cache=f.from_cache,
        full_downloads=f.full, requests=f.requests, weight=f.weight, seconds=f.seconds,
        with_open=q.with_open, gap_hours=q.gap_hours, gap_symbols=names(q.gap_symbols),
        revised=f.revised, revised_symbols=names(f.revised_symbols),
        no_funding=names(q.no_funding), missing=names(f.missing), git=git,
    )  # fmt: skip


def official_runs(
    journal: Journal, cfg: SignalsConfig, now: datetime
) -> tuple[list[Run], list[str], dict[str, datetime]]:
    """Só lê o diário: (decisão em papel mais recente de cada estratégia, estratégias com a
    decisão da hora pendente, estratégias que ainda não começaram → quando começam).

    Enquanto a decisão da hora está pendente, vale a anterior: é a carteira que está de pé.
    """
    runs, pending, waiting = [], [], {}
    for name in cfg.strategies:
        if needs_decision(journal, cfg, name, now):
            pending.append(name)
        last = journal.last_decision(name, now + timedelta(seconds=1), mode="paper")
        if last is None:
            if name not in pending:
                waiting[name] = starts_at(cfg, name, now)
            continue
        before = journal.last_decision(name, last.ts, mode="paper")
        previous = journal.holdings(name, before.ts) if before else []
        runs.append(Run(name, last.ts, False, last, journal.holdings(name, last.ts), previous))
    return runs, pending, waiting


def _series(
    cfg: SignalsConfig, s: Strategy, prep: Prepared, tau: datetime
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
           Stops | None]:  # fmt: skip
    """O que a estratégia vê em cada rebalanceamento do painel até `tau`: (linhas, horas,
    universo, feature, nota, retorno futuro, funding futuro, resultado com stop). É o mesmo
    cálculo do backtest, usado tanto na decisão da hora quanto na reconstrução."""
    p, h = prep.panel, s.horizon_h
    tau64 = np.datetime64(tau, "ms")
    min_h = cfg.min_history_days * 24
    slots = np.flatnonzero(
        ((_epoch_hours(p.hours) - cfg.rebalance_hour) % h == 0) & (p.hours <= tau64)
    )
    slots = slots[slots >= min_h]  # antes disso o painel não mede o histórico mínimo
    if len(slots) == 0 or p.hours[slots[-1]] != tau64:
        raise RuntimeError(f"o painel não cobre o rebalanceamento de {tau:%Y-%m-%d %H:%M} UTC")
    mask = eligible(p, slots, cfg.universe_top, min_h, cfg.min_liquidity_usd)
    value = prep.feats[s.feature][slots]
    mask = cap_extremes(value, mask, s.value_cap)
    mask = cap_extremes(prep.feats["range_24h"][slots], mask, cfg.max_range_24h)
    score = s.sign * cross_rank(value, mask)
    ret, fund = forward_returns(p, slots, h)
    stops = forward_stops(p, slots, h, s.stop_loss) if s.stop_loss else None
    return slots, p.hours[slots], mask, value, score, ret, fund, stops


def rebuild_replay(
    journal: Journal, cfg: SignalsConfig, name: str, prep: Prepared, now: datetime, git: str
) -> tuple[int, int]:
    """Refaz a reconstrução anterior à primeira decisão em papel com o painel de agora.

    Corrige o viés de painéis antigos (poucas moedas, escolhidas pelo volume do dia em que a
    reconstrução foi feita). Só mexe em linhas 'replay' anteriores à primeira decisão em
    papel, que ficam como estão. Devolve (apagadas, refeitas): a reconstrução nova só chega
    até onde o painel de agora alcança, então pode refazer menos do que apagou."""
    first = journal.first_decision(name, "paper")
    if first is None:
        return 0, 0  # sem papel ainda: a primeira execução já monta a reconstrução com este painel
    s = cfg.strategies[name]
    p = prep.panel
    slots, times, mask, value, score, ret, fund, stops = _series(cfg, s, prep, first.ts)
    idx = np.arange(0, len(times) - 1)  # a última linha é a primeira decisão em papel
    removed = journal.delete_replay_before(name, first.ts)
    steps = iter_portfolio(
        times[idx], score[idx], mask[idx], ret[idx], fund[idx], cfg.k, cfg.cost_per_side,
        cfg.k_exit, cfg.target_vol, cfg.periods_per_year(name), cfg.vol_window(name),
        cfg.prior_vol, state=State.empty(len(p.symbols)),
        stops=stops.rows(idx) if stops is not None else None,
    )  # fmt: skip
    for i, step in zip(idx, steps, strict=True):
        _write_replay(
            journal, name, s.horizon_h, step, p, slots[i], score[i], value[i], mask[i], git, now
        )
    return removed, len(idx)


def run_strategy(
    journal: Journal,
    cfg: SignalsConfig,
    name: str,
    prep: Prepared,
    now: datetime,
    git: str,
) -> Run | None:
    """None: a estratégia ainda não começou e o rebalanceamento da hora já passou."""
    existing = existing_run(journal, cfg, name, now)
    if existing is not None:
        return existing
    if not needs_decision(journal, cfg, name, now):
        return None  # o registro em papel começa num rebalanceamento em que dava para agir
    s = cfg.strategies[name]
    h = s.horizon_h
    tau = slot_at(now, h, cfg.rebalance_hour)
    last_paper = journal.last_decision(name, tau, mode="paper")
    previous = journal.holdings(name, last_paper.ts) if last_paper else []

    p = prep.panel
    n = len(p.symbols)
    col = {sym: j for j, sym in enumerate(p.symbols)}
    slots, times, mask, value, score, ret, fund, stops = _series(cfg, s, prep, tau)
    run = Run(name, tau, True, None, [], previous)  # type: ignore[arg-type]

    # 1-2. estado do diário e fechamento do período anterior
    last = journal.last_decision(name, tau)
    pos = int(np.searchsorted(times, np.datetime64(last.ts, "ms"))) if last else len(times)
    in_panel = last is not None and pos < len(times) and times[pos] == np.datetime64(last.ts, "ms")
    hit = np.zeros(n, dtype=bool)  # parado no período anterior (sai da carteira)
    if in_panel:
        held = journal.holdings(name, last.ts)
        missing = [x.symbol for x in held if x.weight != 0 and x.symbol not in col]
        base_prev = _vector(held, col, n, "base_weight")
        r_pos, f_pos, hit = ret[pos], fund[pos], np.zeros(n, dtype=bool)
        if stops is not None:
            r_pos, f_pos, hit = stops.pick(pos, base_prev, r_pos, f_pos)
            hit &= base_prev != 0
        if not journal.has_outcome(name, last.ts):
            stop_cost = float(np.abs(base_prev * last.exposure)[hit].sum()) * cfg.cost_per_side
            gross, funding, unscaled = period_result(base_prev, last.exposure, r_pos, f_pos)
            if missing:
                gross = funding = unscaled = math.nan
                run.warnings.append(f"sem preço para {', '.join(missing)}: resultado não medido")
            end = last.ts + timedelta(hours=h)
            journal.write_outcome(
                name, last.ts, end, _nan_to_none(gross), _nan_to_none(funding),
                last.cost + stop_cost, _nan_to_none(unscaled), last.positions,
            )  # fmt: skip
            if last.mode == "paper":
                run.closed = Closed(last.ts, end, gross, funding, last.cost + stop_cost)
        # posição parada no período já saiu: não é "mantida" no rebalanceamento seguinte
        state = State(np.where(hit, 0.0, base_prev),
                      np.where(hit, 0.0, _vector(held, col, n, "weight")),
                      journal.history(name, tau))  # fmt: skip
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
        stops=stops.rows(replay) if stops is not None else None,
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
    immediate = last_paper is not None and last is not None and last.ts == last_paper.ts
    if immediate and not run.replayed:
        prev_w = np.where(hit, 0.0, prev_w)  # o stop já fechou o que parou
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
