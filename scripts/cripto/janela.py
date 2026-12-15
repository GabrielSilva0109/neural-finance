"""Janela da carteira cripto, para deixar ao lado do app da Binance.

Abre o Edge em modo aplicativo (uma janela sem barra de endereço) numa página servida por
este script em 127.0.0.1. Iniciar: lê a decisão oficial no diário (e toma a da hora, se a
tarefa agendada não tiver tomado), busca os preços de agora e as suas posições na conta
demo, e mostra o que falta executar. Atualiza a cada 5 s até Parar. Clicar numa moeda
mostra o porquê da decisão, os preços de entrada, o funding e a regra de saída. Fechar a
janela encerra o script.

A estratégia só muda às 22h, 06h e 14h (Brasília). Entre esses horários a janela mostra a
última decisão oficial, com as quantidades no preço do momento.

    uv run python scripts/iniciar.py cripto janela
    uv run python scripts/iniciar.py cripto janela --capital 5000   # em vez do saldo do demo
    uv run python scripts/iniciar.py cripto janela --iniciar        # já abre analisando

Conta demo: BINANCE_DEMO_API_KEY e BINANCE_DEMO_API_SECRET no .env (chave só de leitura,
criada em demo.binance.com). Sem chave, a janela mostra as ordens sem conferir posições.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import duckdb
import polars as pl

from neural_finance.config import git_version, read_env, resolve
from neural_finance.journal.store import MEMORY_MODES, Journal
from neural_finance.live.asset import Reason, explain
from neural_finance.live.carteira import (
    Breach,
    Run,
    SignalsConfig,
    breached_stops,
    consolidate,
    decide_now,
    load_signals_config,
    official_runs,
    slot_at,
    without_held,
)
from neural_finance.live.orders import OrderLine, plan_orders
from neural_finance.live.relatorio import (
    MIN_CASES,
    MIN_DAYS,
    Cycle,
    Scan,
    Watch,
    band,
    bar_t,
    build_cycle,
    chance_level,
    coin_totals,
    headline,
    memory_history,
    mine_lessons,
    observations,
    verdict_key,
)
from neural_finance.live.relatorio import (
    Snapshot as MemorySnapshot,
)
from neural_finance.live.tracking import (
    Entry,
    HitRate,
    Tracking,
    cached_opens,
    entries,
    read_tracking,
)
from neural_finance.venues.binance.collect import PanelCache, series
from neural_finance.venues.binance.config import CryptoConfig, load_crypto_config
from neural_finance.venues.binance.live import (
    HOUR_MS,
    AccountError,
    Market,
    Rest,
    SignedRest,
    fetch_equity,
    fetch_funding_intervals,
    fetch_funding_now,
    fetch_market,
    fetch_position_details,
    fetch_positions,
    fetch_prices,
    server_time_ms,
)

PAGE = Path(__file__).with_name("janela.html")
TITLE = "Carteira cripto | neural-finance"  # começo do <title> da página: acha a janela
PORT = 8765  # fixa: o Edge guarda tamanho, posição e tema da janela por endereço
MARKET_TTL_S = 600  # regras de ordem e lista de pares: recarrega a cada 10 min
REPORT_TTL_S = 60  # o relatório baixa o painel de preços: no máximo uma vez por minuto
HISTORY_CYCLES = 24  # ciclos fechados no gráfico de cada estratégia
PARKED_DAYS = 3  # grupo sem ciclo novo há 3 dias está parado (a moeda saiu da carteira)
DECISION_TTL_S = 60  # o diário é relido a cada minuto; preços e conta, a cada atualização
CLOCK_TTL_S = 600  # a diferença para o relógio da Binance é medida de novo a cada 10 min
IDLE_EXIT_S = 45  # sem sinal da janela por esse tempo: ela foi fechada (ou travou)
CLOSE_GRACE_S = 12  # depois do aviso de fechar; maior que o ping (10 s), para um F5 não derrubar
TASK_GRACE = timedelta(minutes=10)  # a janela só decide se a tarefa agendada não decidiu antes
CHART_DAYS = 30
FUNDING_DAYS = 7
BRT = timedelta(hours=-3)
NAMES = {"funding_8h": "Funding 8h", "funding_24h": "Funding 24h",
         "momentum_30d_8h": "Momentum 30d"}  # fmt: skip
SYMBOL = re.compile(r"^[A-Z0-9]{2,30}$")
REMOVALS_FILE = Path("data/janela/retiradas.json")  # posições que você tirou da carteira
WINDOW_PROFILE = Path("data/janela/edge")  # perfil só da janela: não mexe no seu Edge
APP_URL = re.compile(r"--app=http://127\.0\.0\.1:(\d+)/")  # a janela no Edge, pela linha de comando


def brt(ts: datetime) -> str:
    return (ts + BRT).strftime("%H:%M")


def to_dt(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000, UTC).replace(tzinfo=None)


def epoch_ms(ts: datetime) -> int:
    return int(ts.replace(tzinfo=UTC).timestamp() * 1000)


def finite(x: float | None) -> float | None:
    return float(x) if x is not None and math.isfinite(x) else None


def base_asset(symbol: str) -> str:
    return symbol.removesuffix("USDT")


def name(strategy: str) -> str:
    return NAMES.get(strategy, strategy)


@dataclass
class Snapshot:
    now: datetime
    runs: list[Run]
    waiting: dict[str, datetime]
    lines: list[OrderLine]
    cancelled: set[str]
    capital: float
    capital_source: str
    account: str  # situação da conta demo
    connected: bool
    prices_from: str
    specs: dict[str, tuple[float, float]]  # ativo → (passo do lote, ordem mínima em USDT)
    notes: list[str] = field(default_factory=list)
    tracking: Tracking | None = None  # acompanhamento: faixa, posições, giro e coleta
    breaches: list[Breach] = field(default_factory=list)  # posições que passaram do stop
    removed: set[tuple[str, str]] = field(default_factory=set)  # (estratégia, ativo) retirados


class Removals:
    """Posições que você retirou à mão da carteira recomendada ("estão contra").

    Vale só até a próxima decisão da estratégia: a retirada guarda a hora da decisão em que
    foi feita e some sozinha quando sai uma nova. Só muda a janela (as ordens consolidadas);
    o registro em papel e o diário não são tocados, para o desempenho continuar honesto.
    Arquivo: {ativo: {estratégia: hora da decisão em ms}}.
    """

    def __init__(self, path: Path):
        self.path = path

    def _read(self) -> dict[str, dict[str, int]]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return {s: {k: int(v) for k, v in d.items()} for s, d in raw.items()
                if isinstance(d, dict)}  # fmt: skip

    def active(self, runs: list[Run]) -> set[tuple[str, str]]:
        """(estratégia, ativo) retirados que ainda valem na decisão em vigor de cada uma."""
        stored = self._read()
        return {(r.strategy, sym) for r in runs for sym, d in stored.items()
                if d.get(r.strategy) == epoch_ms(r.ts)}  # fmt: skip

    def set(self, symbol: str, on: bool, runs: list[Run]) -> list[str]:
        """Retira (on) ou devolve o ativo. Devolve as estratégias afetadas."""
        stored = self._read()
        current = {r.strategy: epoch_ms(r.ts) for r in runs}
        held = {r.strategy for r in runs
                if any(x.symbol == symbol and x.weight for x in r.holdings)}  # fmt: skip
        if on and not held:
            raise LookupError(f"{symbol} não está na carteira recomendada agora")
        stored.pop(symbol, None)
        if on:
            stored[symbol] = {k: current[k] for k in held}
        stored = {  # limpa o que já venceu
            s: {k: v for k, v in d.items() if current.get(k) == v} for s, d in stored.items()
        }
        stored = {s: d for s, d in stored.items() if d}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(stored, indent=1), encoding="utf-8")
        tmp.replace(self.path)
        return sorted(held) if on else []


class Worker:
    """Tudo o que usa rede ou diário. Uma chamada por vez: o servidor segura a trava."""

    def __init__(self, cfg: SignalsConfig, data: CryptoConfig, capital: float | None):
        self.cfg, self.data, self.capital = cfg, data, capital
        self.rest = Rest(data.rest_url)
        self.exec_rest = Rest(data.demo_rest_url)
        key, secret = read_env("BINANCE_DEMO_API_KEY"), read_env("BINANCE_DEMO_API_SECRET")
        self.account = SignedRest(data.demo_rest_url, key, secret) if key and secret else None
        self.last: Snapshot | None = None
        self.removals = Removals(resolve(REMOVALS_FILE))
        folder = resolve(cfg.cache_dir) if cfg.cache_dir else None
        self.cache = PanelCache(folder) if folder else None  # só a decisão grava nele
        self.cache_view = PanelCache(folder, writable=False) if folder else None
        self._markets: dict[str, tuple[float, Market]] = {}
        self._decided: (
            tuple[float, list[Run], dict[str, datetime], list[str], Tracking | None] | None
        ) = None
        self._intervals: tuple[float, dict[str, int]] | None = None
        self._clock: tuple[float, float] | None = None
        self._report: tuple[float, dict[str, Any]] | None = None
        self._memory: tuple[float, dict[str, Any]] | None = None
        self._synced = False
        self._demo_ok = False  # a chave do demo já funcionou nesta execução

    def now_ms(self) -> int:
        """Relógio da Binance sem um pedido a cada atualização: a diferença para o
        relógio local é medida de novo a cada 10 min."""
        if self._clock is None or time.monotonic() - self._clock[0] > CLOCK_TTL_S:
            before = time.time() * 1000
            server = server_time_ms(self.rest)
            offset = server - (before + time.time() * 1000) / 2
            self._clock = (time.monotonic(), offset)
        return int(time.time() * 1000 + self._clock[1])

    def market(self, rest: Rest) -> Market:
        cached = self._markets.get(rest.base_url)
        if cached is None or time.monotonic() - cached[0] > MARKET_TTL_S:
            cached = (time.monotonic(), fetch_market(rest))
            self._markets[rest.base_url] = cached
        return cached[1]

    def funding_interval(self, symbol: str) -> int:
        if self._intervals is None or time.monotonic() - self._intervals[0] > 3600:
            self._intervals = (time.monotonic(), fetch_funding_intervals(self.rest))
        return self._intervals[1].get(symbol, 8)

    # decisões

    def decisions(
        self, now_ms: int, notes: list[str]
    ) -> tuple[list[Run], dict[str, datetime], Tracking | None]:
        cached = self._decided
        if cached is not None and time.monotonic() - cached[0] < DECISION_TTL_S:
            notes.extend(cached[3])
            return cached[1], cached[2], cached[4]
        fresh: list[str] = []
        try:
            runs, waiting, tracking = self._read_journal(now_ms, fresh)
        except duckdb.IOException:
            notes.append("o diário está em uso pela tarefa agendada; mostro a última leitura")
            return (cached[1], cached[2], cached[4]) if cached else ([], {}, None)
        self._decided = (time.monotonic(), runs, waiting, fresh, tracking)
        notes.extend(fresh)
        return runs, waiting, tracking

    def _read_journal(
        self, now_ms: int, notes: list[str]
    ) -> tuple[list[Run], dict[str, datetime], Tracking]:
        cfg = self.cfg
        now = to_dt(now_ms)
        with Journal.open(resolve(cfg.journal), wait_s=5) as journal:
            runs, pending, waiting = official_runs(journal, cfg, now)
            delay = timedelta(minutes=cfg.run_delay_minutes)
            after = delay + TASK_GRACE  # a tarefa agendada tem a preferência
            due = [n for n in pending if now >= slot_at(
                now, cfg.strategies[n].horizon_h, cfg.rebalance_hour) + after]  # fmt: skip
            if due:  # a tarefa agendada não rodou (computador dormindo?): decide aqui
                names = ", ".join(map(name, due))
                notes.append(f"a decisão da hora foi tomada pela janela ({names}): "
                             "a tarefa agendada não rodou")  # fmt: skip
                decide_now(cfg, journal, self.rest, self.market(self.rest), now_ms,
                           git_version(), cache=self.cache)  # fmt: skip
                runs, pending, waiting = official_runs(journal, cfg, now)
            for n in pending:
                tau = slot_at(now, cfg.strategies[n].horizon_h, cfg.rebalance_hour)
                notes.append(f"{name(n)}: a decisão das {brt(tau)} sai às {brt(tau + delay)}, "
                             "pela tarefa agendada")  # fmt: skip
            price_at = cached_opens(self.cache_view) if self.cache_view else None
            tracking = read_tracking(journal, cfg.reference, price_at)
        return runs, waiting, tracking

    # o retrato da tabela

    def snapshot(self) -> Snapshot:
        notes: list[str] = []
        now_ms = self.now_ms()
        runs, waiting, tracking = self.decisions(now_ms, notes)

        positions, equity, connected = None, None, False
        account, rest, prices_from = "sem chave do demo no .env", self.rest, "Binance Futures"
        if self.account is not None:
            try:
                if not self._synced:
                    self.account.sync_clock()
                    self._synced = True
                positions, equity = fetch_positions(self.account), fetch_equity(self.account)
                connected = self._demo_ok = True
                account = f"demo conectado · {len(positions)} posições abertas"
            except AccountError as exc:
                account = f"demo: {exc}"
            if self._demo_ok:  # preços e moedas de onde você executa (falha passageira não troca)
                rest, prices_from = self.exec_rest, "Binance Demo"
            else:  # chave que o demo nunca aceitou (de outra conta, sem permissão): como sem chave
                account += " · usando os preços e as moedas do mercado real"
        market = self.market(rest)
        prices = fetch_prices(rest)
        # posição que já passou do stop sai da carteira recomendada: a ordem vira "fechar"
        breaches = breached_stops(runs, self.cfg.strategies, prices)
        for b in breaches:
            notes.append(f"STOP atingido em {b.symbol} ({name(b.strategy)}): "
                         f"{b.move * 100:+.1f}% desde {b.entry:g}. Feche a posição")  # fmt: skip
        removed = self.removals.active(runs)
        eff = without_held(runs, {(b.strategy, b.symbol) for b in breaches} | removed)
        target, _, cancelled = (
            consolidate(eff, self.cfg.allocation, self.cfg.net_min_share) if eff
            else ({}, {}, set())
        )  # fmt: skip
        if self.capital:
            capital, source = self.capital, "definido por você"
        elif equity:
            capital, source = equity, "patrimônio do demo"
        else:
            capital, source = self.cfg.capital_usdt, "do config"
        lines = plan_orders(target, capital, prices, market.specs, positions)
        specs = {x.symbol: (float(s.step_size), float(s.min_notional))
                 for x in lines if (s := market.specs.get(x.symbol))}  # fmt: skip
        self.last = Snapshot(now=to_dt(now_ms), runs=runs, waiting=waiting, lines=lines,
                             cancelled=cancelled, capital=capital, capital_source=source,
                             account=account, connected=connected, prices_from=prices_from,
                             specs=specs, notes=notes, tracking=tracking,
                             breaches=breaches, removed=removed)  # fmt: skip
        return self.last

    # o relatório do ciclo (só leitura: quem grava na memória é a tarefa agendada)

    def report(self, force: bool = False) -> dict[str, Any]:
        cached = self._report
        if cached and not force and time.monotonic() - cached[0] < REPORT_TTL_S:
            return cached[1]
        capital = self.capital or (self.last.capital if self.last else None)
        try:
            with Journal.open(resolve(self.cfg.journal), wait_s=5) as journal:
                now_ms = server_time_ms(self.rest)
                cycle = build_cycle(
                    journal, self.cfg, self.rest, now_ms, write=False, cache=self.cache_view
                )
                body = report_view(journal, self.cfg, cycle, capital or self.cfg.capital_usdt)
        except duckdb.IOException as exc:
            if cached:  # mostra a última leitura em vez de uma tela de erro
                notes = [*cached[1]["avisos"], "diário em uso pela tarefa agendada: última leitura"]
                return {**cached[1], "avisos": notes}
            raise LookupError("o diário está em uso pela tarefa agendada; tente de novo") from exc
        self._report = (time.monotonic(), body)
        return body

    def memory(self) -> dict[str, Any]:
        cached = self._memory
        if cached and time.monotonic() - cached[0] < REPORT_TTL_S:
            return cached[1]
        try:
            with Journal.open(resolve(self.cfg.journal), wait_s=5) as journal:
                body = memory_view(journal, self.cfg)
        except duckdb.IOException as exc:
            if cached:
                return cached[1]
            raise LookupError("o diário está em uso pela tarefa agendada; tente de novo") from exc
        self._memory = (time.monotonic(), body)
        return body

    def set_removed(self, symbol: str, on: bool) -> dict[str, Any]:
        if self.last is None:
            raise LookupError("clique em Iniciar primeiro")
        done = self.removals.set(symbol, on, self.last.runs)
        return {"ok": True, "ativo": symbol, "retirada": on, "estrategias": [name(n) for n in done]}

    # o detalhe de uma moeda

    def detail(self, symbol: str) -> dict[str, Any]:
        snap, cfg = self.last, self.cfg
        if snap is None:
            raise LookupError("clique em Iniciar primeiro")
        try:
            with Journal.open(resolve(cfg.journal), wait_s=5) as journal:

                def history(strategy: str, until: datetime) -> list:
                    return journal.symbol_history(strategy, symbol, until)

                reasons = explain(symbol, snap.runs, cfg, history)
        except duckdb.IOException as exc:
            raise LookupError("o diário está em uso pela tarefa agendada; tente de novo") from exc

        end = epoch_ms(snap.now)
        notes: list[str] = []
        prices: list[list[float]] = []
        funding: dict[str, Any] | None = None
        try:  # gráfico e funding sempre do mercado real (o demo não tem todos os pares)
            cache = self.cache_view  # o que a última coleta guardou: da API, só o que falta
            start = end - CHART_DAYS * 24 * HOUR_MS
            k = series(self.rest, cache, symbol, "klines", start, end, end).data
            prices = [[t, c] for t, c in zip(k["open_time"], k["close"], strict=True)
                      if c is not None]  # fmt: skip
            start = end - FUNDING_DAYS * 24 * HOUR_MS
            f = series(self.rest, cache, symbol, "funding", start, end, end).data
            now_f = fetch_funding_now(self.rest, symbol)
            funding = {
                "historico": [[t, r] for t, r in zip(f["time"], f["rate"], strict=True)],
                "taxa": now_f.rate, "proximo": now_f.next_ms, "marcacao": now_f.mark_price,
                "intervalo_h": self.funding_interval(symbol),
            }  # fmt: skip
        except OSError as exc:
            notes.append(f"sem dados de mercado para {symbol} ({exc})")

        account = None
        if self.account is not None and snap.connected:
            try:
                account = [asdict(p) for p in fetch_position_details(self.account, symbol)]
            except AccountError as exc:
                notes.append(f"demo: {exc}")

        line = next((x for x in snap.lines if x.symbol == symbol), None)
        return {
            "ativo": symbol,
            "moeda": base_asset(symbol),
            "agora": end,
            "linha": line_view(line, snap) if line else None,
            "anulado": symbol in snap.cancelled,
            "retirada": any(s == symbol for _, s in snap.removed),
            "capital": snap.capital,
            "k": cfg.k,
            "k_saida": cfg.k_exit or cfg.k,
            "vol_alvo": cfg.target_vol,
            "min_liquido": cfg.net_min_share,
            "estrategias": [reason_view(r, cfg, snap, symbol) for r in reasons],
            "aguardando": waiting_view(snap),
            "precos": prices,
            "funding": funding,
            "conta": account,
            "conectada": snap.connected,
            "avisos": notes,
        }


# o que vai para a página (nomes em português: é o que a tela mostra)


def line_view(x: OrderLine, snap: Snapshot) -> dict[str, Any]:
    step, minimum = snap.specs.get(x.symbol, (None, None))
    return {
        "ativo": x.symbol, "moeda": base_asset(x.symbol), "situacao": x.status,
        "peso": finite(x.weight), "alvo_usdt": finite(x.target_usdt),
        "alvo_qtd": finite(x.target_qty), "na_conta": finite(x.position_qty),
        "falta_qtd": finite(x.order_qty), "falta_usdt": finite(x.order_usdt),
        "preco": finite(x.price), "lote": step, "minimo": minimum,
    }  # fmt: skip


def removed_view(snap: Snapshot) -> list[dict[str, Any]]:
    """O que você retirou: aparece numa lista para poder desfazer (a linha some das ordens)."""
    by: dict[str, list[str]] = {}
    for strategy, symbol in sorted(snap.removed):
        by.setdefault(symbol, []).append(name(strategy))
    return [{"ativo": a, "moeda": base_asset(a), "estrategias": n} for a, n in by.items()]


def waiting_view(snap: Snapshot) -> list[dict[str, Any]]:
    return waiting_view_of(snap.waiting)


def waiting_view_of(waiting: dict[str, datetime]) -> list[dict[str, Any]]:
    return [{"nome": name(n), "comeca": epoch_ms(t)} for n, t in waiting.items()]


def reason_view(r: Reason, cfg: SignalsConfig, snap: Snapshot, symbol: str) -> dict[str, Any]:
    ref = cfg.reference.get(r.strategy)
    vol = cfg.target_vol / r.exposure if cfg.target_vol and 0 < r.exposure < 1 else None
    return {
        "chave": r.strategy, "nome": name(r.strategy), "feature": r.feature,
        "horizonte_h": r.horizon_h, "decisao": epoch_ms(r.decided_at),
        "proxima": epoch_ms(r.decided_at + timedelta(hours=r.horizon_h)),
        "exposicao": finite(r.exposure), "vol": finite(vol),
        "lado": r.side, "peso": finite(r.weight), "peso_total": finite(r.share),
        "valor": finite(r.value), "posicao": r.rank, "lado_ranking": r.rank_side,
        "n": r.n_ranked, "preco_ref": finite(r.ref_price),
        "desde": epoch_ms(r.since) if r.since else None,
        "preco_entrada": finite(r.since_price), "desde_modo": r.since_mode,
        "desde_papel": epoch_ms(r.paper_since) if r.paper_since else None,
        "preco_papel": finite(r.paper_price),
        "media": ref.mean if ref else None, "dp": ref.sd if ref else None,
        "capital_estrategia": cfg.allocation.get(r.strategy, 0.0) * snap.capital,
        "retirada": (r.strategy, symbol) in snap.removed,
        "stop": cfg.strategies[r.strategy].stop_loss,
        "stop_atingido": any(b.strategy == r.strategy and b.symbol == symbol
                             for b in snap.breaches),
    }  # fmt: skip


ACTIONS = {"comprar", "vender", "reduzir", "fechar"}  # situações que pedem uma ordem


def entry_view(e: Entry, price: float | None) -> dict[str, Any]:
    """Quanto andou a favor desde que a recomendação chegou a você (a 1ª decisão em papel),
    somando as estratégias, cada uma pesada pela sua fatia do capital. Se o modelo já
    tinha a posição na reconstrução, a entrada dele vem junto, à parte."""
    return {
        "pct": finite(e.move(price)), "preco": finite(e.price()), "desde": epoch_ms(e.since()),
        "modelo": None if e.mode == "paper" else {
            "pct": finite(e.move(price, paper=False)), "preco": finite(e.price(paper=False)),
            "desde": epoch_ms(e.since(paper=False)),
        },
        "partes": [{"nome": name(x.strategy), "lado": x.side,
                    "preco": finite(x.paper_price or x.entry_price),
                    "desde": epoch_ms(x.paper_ts or x.entry_ts),
                    "pct": finite(x.move(price, paper=x.paper_ts is not None))}
                   for x, _ in e.parts],
    }  # fmt: skip


def hit_view(h: HitRate | None) -> dict[str, Any] | None:
    if h is None or not (h.closed or h.unpriced):
        return None
    return {"n": h.closed, "acertos": h.wins, "ganho_medio": finite(h.mean_win),
            "perda_media": finite(h.mean_loss), "media": finite(h.mean),
            "sem_preco": h.unpriced}  # fmt: skip


def metrics_view(snap: Snapshot, cfg: SignalsConfig) -> dict[str, Any] | None:
    """Os números que dizem se dá para confiar: dados, papel × backtest, acerto e giro."""
    tr = snap.tracking
    if tr is None:
        return None
    f = tr.fetch
    coleta = None if f is None else {
        "quando": epoch_ms(f.created_at), "ativos": f.symbols, "do_cache": f.from_cache,
        "inteiros": f.full_downloads, "pedidos": f.requests, "peso": f.weight,
        "segundos": finite(f.seconds), "com_preco": f.with_open, "horas_faltando": f.gap_hours,
        "com_buraco": f.gap_symbols, "revisoes": f.revised, "revisados": f.revised_symbols,
        "sem_funding": f.no_funding, "fora": f.missing,
        "ok": f.with_open == f.symbols and not f.gap_hours and not f.no_funding,
    }  # fmt: skip
    papel = [{
        "nome": name(b.strategy), "periodos": b.periods, "liquido": finite(b.net),
        "esperado": finite(b.expected), "baixa": finite(b.low), "alta": finite(b.high),
        "situacao": b.status, "queda": finite(b.drawdown), "positivos": b.positive,
        "atraso_min": finite(b.delay_min),
        "caminho": [[epoch_ms(t), finite(v)] for t, v in b.path],
    } for b in tr.bands]  # fmt: skip
    price = {x.symbol: x.price for x in snap.lines}
    open_now: dict[str, list[int]] = {}
    for sp in tr.spells:
        if sp.exit_ts is None and (m := sp.move(price.get(sp.symbol))) is not None:
            counts = open_now.setdefault(sp.strategy, [0, 0])
            counts[0] += 1
            counts[1] += m > 0
    hits = {(h.strategy, h.mode): h for h in tr.hits}
    acerto = [{
        "nome": name(k), "papel": hit_view(hits.get((k, "paper"))),
        "reconstrucao": hit_view(hits.get((k, "replay"))),
        "abertas": open_now.get(k, [0, 0])[0], "abertas_a_favor": open_now.get(k, [0, 0])[1],
    } for k in cfg.strategies]  # fmt: skip
    giro = [{"nome": name(t.strategy), "ultimo": finite(t.last), "custo": finite(t.last_cost),
             "tipico": finite(t.typical),
             "decisao": epoch_ms(t.decided_at) if t.decided_at else None}
            for t in tr.turnover]  # fmt: skip
    to_trade = sum(abs(x.order_usdt) for x in snap.lines
                   if x.status in ACTIONS and x.order_usdt is not None
                   and math.isfinite(x.order_usdt))  # fmt: skip
    return {"coleta": coleta, "papel": papel, "acerto": acerto, "giro": giro,
            "executar_usdt": to_trade, "custo_lado": cfg.cost_per_side,
            "alocacao": {name(k): v for k, v in cfg.allocation.items()}}  # fmt: skip


def view(snap: Snapshot, cfg: SignalsConfig) -> dict[str, Any]:
    per_symbol: dict[str, list[dict[str, Any]]] = {}
    for r in snap.runs:
        share = cfg.allocation.get(r.strategy, 0.0)
        for h in r.holdings:
            if h.weight:
                per_symbol.setdefault(h.symbol, []).append(
                    {"nome": name(r.strategy), "peso": share * h.weight,
                     "valor": finite(h.value)}  # a medida que a pôs no ranking
                )
    fastest = min(s.horizon_h for s in cfg.strategies.values())
    start = slot_at(snap.now, fastest, cfg.rebalance_hour)
    nxt = min(slot_at(snap.now, s.horizon_h, cfg.rebalance_hour) + timedelta(hours=s.horizon_h)
              for s in cfg.strategies.values())  # fmt: skip
    found = entries(snap.tracking.spells, cfg.allocation) if snap.tracking else {}
    lines, favor, measured = [], 0, 0
    for x in snap.lines:
        line = line_view(x, snap)
        line["porque"] = per_symbol.get(x.symbol, [])
        e = found.get(x.symbol) if x.weight else None  # só o que está na carteira recomendada
        line["entrada"] = entry_view(e, x.price) if e else None
        # o placar conta só o que entra de verdade: "pequeno demais" e "sem par" ficam de fora
        operated = x.status not in ("abaixo do mínimo", "sem par")
        if operated and line["entrada"] and line["entrada"]["pct"] is not None:
            measured += 1
            favor += line["entrada"]["pct"] > 0
        lines.append(line)
    return {
        "agora": epoch_ms(snap.now),
        "decisao": epoch_ms(max(r.ts for r in snap.runs)) if snap.runs else None,
        "inicio_periodo": epoch_ms(start),
        "proximo": epoch_ms(nxt),
        "estrategias": [{"nome": name(r.strategy), "decisao": epoch_ms(r.ts),
                         "exposicao": finite(r.decision.exposure)} for r in snap.runs],
        "aguardando": waiting_view(snap),
        "capital": snap.capital,
        "capital_origem": snap.capital_source,
        "conta": snap.account,
        "conectada": snap.connected,
        "precos_de": snap.prices_from,
        "linhas": lines,
        "anulados": sorted(snap.cancelled),
        "retiradas": removed_view(snap),
        "avisos": snap.notes,
        "acerto_agora": {"a_favor": favor, "medidas": measured},
        "metricas": metrics_view(snap, cfg),
    }  # fmt: skip


def coin_view(x: Any) -> dict[str, Any]:
    return {"ativo": x.symbol, "moeda": base_asset(x.symbol), "lado": x.side,
            "liquido": finite(x.net)}  # fmt: skip


def strategy_report(rep: Any, cfg: SignalsConfig, capital: float, mine: Any) -> dict[str, Any]:
    """Uma estratégia na tela: o ciclo em aberto, o veredito e o acumulado em papel."""
    share, ref = cfg.allocation.get(rep.strategy, 0.0), cfg.reference[rep.strategy]
    closed = mine["net"].drop_nulls().to_list()
    total = sum(closed) + rep.net
    expected, half, status = band(total, len(closed) + 1, ref)
    key, z = verdict_key(rep.net, ref)
    ranked = sorted(rep.measured, key=lambda x: x.net)
    return {
        "chave": rep.strategy, "nome": name(rep.strategy), "decisao": epoch_ms(rep.ts),
        "fecha": epoch_ms(rep.end_ts), "liquido": finite(rep.net), "bruto": finite(rep.gross),
        "funding": finite(-rep.funding), "custo": finite(-rep.cost),
        "usdt": finite(rep.net * share * capital), "capital": share * capital,
        "acertos": rep.hits, "n": len(rep.measured), "compras": finite(rep.side_net(1)),
        "vendas": finite(rep.side_net(-1)), "exposicao": finite(rep.exposure),
        "entraram": rep.entered, "sairam": rep.exited, "media": ref.mean, "dp": ref.sd,
        "veredito": key, "z": finite(z),
        "acumulado": {"n": len(closed) + 1, "total": finite(total), "min": finite(expected - half),
                      "max": finite(expected + half), "situacao": status},
        "melhores": [coin_view(x) for x in ranked[::-1][:3] if x.net > 0],
        "piores": [coin_view(x) for x in ranked[:3] if x.net < 0],
        "avisos": rep.warnings,
    }  # fmt: skip


def report_view(
    journal: Journal, cfg: SignalsConfig, cycle: Cycle, capital: float
) -> dict[str, Any]:
    """O resumo da tela de relatório: tudo já em número, a página só desenha."""
    paper = journal.outcomes("paper")
    order = {n: i for i, n in enumerate(cfg.strategies)}
    strategies, history = [], {}
    hits = positions = 0
    buys = sells = net_total = 0.0
    for rep in sorted(cycle.reports, key=lambda r: order[r.strategy]):
        share = cfg.allocation.get(rep.strategy, 0.0)
        mine = paper.filter(paper["strategy"] == rep.strategy)
        strategies.append(strategy_report(rep, cfg, capital, mine))
        recent = mine.sort("ts").tail(HISTORY_CYCLES)
        history[rep.strategy] = [{"ts": epoch_ms(t), "liquido": finite(n)}
                                 for t, n in zip(recent["ts"], recent["net"], strict=True)
                                 if n is not None]  # fmt: skip
        hits, positions = hits + rep.hits, positions + len(rep.measured)
        buys += rep.side_net(1) * share
        sells += rep.side_net(-1) * share
        net_total += rep.net * share

    coins = coin_totals(cycle.reports, cfg.allocation)

    def coin_row(c: dict[str, Any]) -> dict[str, Any]:
        return {"ativo": c["symbol"], "moeda": base_asset(c["symbol"]),
                "usdt": finite(c["net"] * capital),
                "partes": [{"nome": name(k), "lado": side, "usdt": finite(v * capital)}
                           for k, (side, v) in c["parts"].items()]}  # fmt: skip

    assets = journal.asset_results()
    fastest = min(s.horizon_h for s in cfg.strategies.values())
    start = slot_at(cycle.now, fastest, cfg.rebalance_hour)
    nxt = min(slot_at(cycle.now, s.horizon_h, cfg.rebalance_hour) + timedelta(hours=s.horizon_h)
              for s in cfg.strategies.values())  # fmt: skip
    return {
        "agora": epoch_ms(cycle.now), "inicio_periodo": epoch_ms(start), "proximo": epoch_ms(nxt),
        "capital": capital,
        "frase": headline(cycle.reports, cfg.allocation, capital,
                          {n: name(n) for n in cfg.strategies}),
        "total": {"liquido": finite(net_total), "usdt": finite(net_total * capital),
                  "acertos": hits, "n": positions, "compras_usdt": finite(buys * capital),
                  "vendas_usdt": finite(sells * capital)},  # fmt: skip
        "estrategias": strategies,
        "ajudaram": [coin_row(c) for c in coins[::-1][:3] if c["net"] > 0],
        "atrapalharam": [coin_row(c) for c in coins[:3] if c["net"] < 0],
        "historico": history,
        "aguardando": waiting_view_of(cycle.waiting),
        "sem_periodo": [name(n) for n in cycle.stale],
        "memoria": {
            **memory_periods(assets),
            "minimo": MIN_CASES, "dias_min": MIN_DAYS,
            "licoes": [{"id": r["id"], "regra": r["rule"], "estado": r["status"], "n": r["n"],
                        "dias": r["days"], "valida": epoch_ms(r["valid_until"])}
                       for r in journal.lessons().iter_rows(named=True)
                       if r["status"] in ("candidata", "ativa")],
        },
        "avisos": cycle.warnings,
    }  # fmt: skip


def memory_periods(assets: pl.DataFrame) -> dict[str, int]:
    """Quantos períodos fechados a memória tem: no total, do papel e da reconstrução."""
    if not assets.height:
        return {"periodos": 0, "papel": 0, "reconstrucao": 0}
    per = assets.select("strategy", "ts", "mode").unique()
    return {"periodos": per.height, "papel": per.filter(pl.col("mode") == "paper").height,
            "reconstrucao": per.filter(pl.col("mode") == "replay").height}  # fmt: skip


def group_label(dim: str, key: str) -> tuple[str, str]:
    """(estratégia, rótulo curto) de um grupo da memória."""
    if dim == "moeda":
        return "", base_asset(key)
    strategy, rest = key.split("|")
    if dim == "estrategia_lado":
        return strategy, "compras" if rest == "compra" else "vendas"
    hour = int(rest[:2])  # "01h UTC"
    return strategy, f"{(hour - 3) % 24:02d}h"


def group_text(dim: str, key: str) -> str:
    """Um grupo da memória em português corrido: "ENA", "compras do Funding 8h"."""
    strategy, label = group_label(dim, key)
    if dim == "moeda":
        return label
    if dim == "estrategia_lado":
        return f"{label} do {name(strategy)}"
    return f"{name(strategy)} às {label}"


def tnum(x: float) -> str:
    return f"{x:.2f}".replace(".", ",")


def ready(w: Watch) -> bool:
    return w.n >= MIN_CASES and w.days >= MIN_DAYS


def latest(scan: Scan) -> datetime | None:
    """O ciclo mais recente que a memória tem, em qualquer grupo."""
    seen = [w.last for w in scan.watching if w.last is not None]
    return max(seen) if seen else None


def parked(w: Watch, last: datetime | None) -> bool:
    """Sem ciclo novo há `PARKED_DAYS` dias: a moeda saiu da carteira e o número congelou."""
    return w.last is not None and last is not None and w.last < last - timedelta(days=PARKED_DAYS)


def contenders(scan: Scan) -> list[Watch]:
    """Os grupos que disputam o "mais perto de virar lição": testáveis e ainda recebendo ciclos."""
    last = latest(scan)
    return [w for w in scan.watching if ready(w) and math.isfinite(w.t_stat) and w.t_stat != 0
            and not parked(w, last)]  # fmt: skip


def strongest(snap: MemorySnapshot) -> dict[str, Any] | None:
    """O grupo testável mais perto da régua: |t| contra o |t| que ele precisaria.

    Grupo parado fica de fora: o número dele não muda até a moeda voltar para a carteira.
    """
    best = None
    for w in contenders(snap.scan):
        bar = bar_t(w.n, w.comparisons, w.step)
        k = abs(w.t_stat) / bar
        if best is None or k > best["perto"]:
            best = {"id": f"{w.dimension}:{w.key}", "texto": group_text(w.dimension, w.key),
                    "t": abs(w.t_stat), "regua": bar, "perto": k,
                    "sinal": 1 if w.t_stat > 0 else -1}  # fmt: skip
    return best


def learning_entry(prev: MemorySnapshot | None, cur: MemorySnapshot,
                   closed: list[str]) -> dict[str, Any]:  # fmt: skip
    """O que mudou na memória com os ciclos que fecharam em `cur.at`, numa frase e em itens."""
    before = {(w.dimension, w.key): w for w in prev.scan.watching} if prev else {}
    now = {(w.dimension, w.key): w for w in cur.scan.watching}
    items: list[dict[str, str]] = []
    gained = cur.periods - (prev.periods if prev else 0)
    who = ", ".join(sorted({name(s) for s in closed}))
    word = "ciclo" if gained == 1 else "ciclos"
    who = f" ({who})" if who else ""
    text = f"Estudou {gained} {word}{who}: agora são {cur.periods}."
    items.append({"tipo": "ciclos", "texto": text})
    new = [k for k in now if k not in before]
    if new:
        names = [group_text(*k) for k in new]
        more = f" e mais {len(names) - 3}" if len(names) > 3 else ""
        items.append({"tipo": "novo", "texto": f"Viu pela 1ª vez: {', '.join(names[:3])}{more}."})
    crossed = [k for k, w in now.items() if ready(w) and not (k in before and ready(before[k]))]
    if crossed:
        names = [group_text(*k) for k in crossed]
        more = f" e mais {len(names) - 3}" if len(names) > 3 else ""
        listed = ", ".join(names[:3])
        items.append({"tipo": "teste", "texto": f"Passou a ser julgado: {listed}{more}."})
    moves = []
    for k, w in now.items():
        old = before.get(k)
        if old and ready(w) and ready(old) and math.isfinite(w.t_stat + old.t_stat):
            moves.append((abs(w.t_stat) - abs(old.t_stat), k, old, w))
    moves.sort(key=lambda m: m[0])

    def move(kind: str, verb: str, k: tuple[str, str], old: Watch, w: Watch, tail: str) -> None:
        change = f"t {tnum(abs(old.t_stat))} → {tnum(abs(w.t_stat))}"
        sign = "ganho" if w.t_stat > 0 else "perda"
        items.append({"tipo": kind, "texto": f"{group_text(*k)} ({sign}) {verb}: {change}{tail}."})

    if moves and moves[-1][0] >= 0.05:
        _, k, old, w = moves[-1]
        bar = bar_t(w.n, w.comparisons, w.step)
        move("forte", "ganhou força", k, old, w, f" (a régua é {tnum(bar)})")
    if moves and moves[0][0] <= -0.05:
        _, k, old, w = moves[0]
        move("fraco", "perdeu força", k, old, w, "")
    had = {e.id for e in prev.scan.found} if prev else set()
    for e in cur.scan.found:
        if e.id not in had:
            items.append({"tipo": "licao", "texto": f"Nova lição candidata: {e.rule}."})
    for e in prev.scan.found if prev else []:
        if e.id not in {x.id for x in cur.scan.found}:
            items.append({"tipo": "perdeu", "texto": f"Deixou de valer: {e.rule}."})
    return {"itens": items}


_GROWTH: dict[tuple, dict[str, Any]] = {}


def memory_growth(assets: pl.DataFrame, outcomes: pl.DataFrame, cfg: SignalsConfig,
                  diary: int = 12) -> dict[str, Any]:  # fmt: skip
    """A curva do que a memória já consegue julgar e o diário do que mudou em cada relatório.

    Refaz a memória ciclo a ciclo (memory_history). Só recalcula quando entra ciclo novo.
    """
    key = (assets.height, assets["ts"].max() if assets.height else None, outcomes.height)
    if key in _GROWTH:
        return _GROWTH[key]
    history = memory_history(assets, outcomes)
    fastest = min(s.horizon_h for s in cfg.strategies.values())
    report = timedelta(hours=fastest, minutes=-30)  # o relatório que grava um ciclo fechado
    closed_at = (assets.with_columns((pl.col("ts") + pl.duration(hours=pl.col("horizon_h")))
                                     .alias("c")).select("strategy", "ts", "c").unique()
                 if assets.height else pl.DataFrame())  # fmt: skip
    series, entries = [], []
    for i, snap in enumerate(history):
        best = strongest(snap)
        series.append({"em": epoch_ms(snap.at + report), "ciclos": snap.periods,
                       "papel": snap.paper, "observados": len(snap.scan.watching),
                       "testados": snap.scan.groups, "licoes": len(snap.scan.found),
                       "acaso": finite(chance_level([(w.n, w.comparisons)
                                                     for w in contenders(snap.scan)])),
                       "forte": best and {**best, "t": finite(best["t"]),
                                          "regua": finite(best["regua"]),
                                          "perto": finite(best["perto"])}})  # fmt: skip
        if i >= len(history) - diary:
            closed = closed_at.filter(pl.col("c") == snap.at)["strategy"].to_list()
            entry = learning_entry(history[i - 1] if i else None, snap, closed)
            entries.append({"em": epoch_ms(snap.at + report), "papel": snap.paper > (
                history[i - 1].paper if i else 0), **entry})  # fmt: skip
    body = {"serie": series, "diario": entries[::-1]}
    _GROWTH.clear()
    _GROWTH[key] = body
    return body


def memory_view(journal: Journal, cfg: SignalsConfig) -> dict[str, Any]:
    """A memória como grafo: estratégias no centro, os grupos que ela testa em volta.

    Cada grupo (um lado, um horário, uma moeda) é um ponto; o tamanho é o número de ciclos
    fechados, a cor é o resultado médio. Moedas ligam às estratégias que as tiveram, com a
    espessura pelo número de ciclos. Uma lição acende o ponto do grupo dela.
    """
    assets, outcomes = journal.asset_results(), journal.outcomes(MEMORY_MODES)
    scan = mine_lessons(observations(assets, outcomes))
    lessons = {(r["dimension"], r["key"]): r for r in journal.lessons().iter_rows(named=True)
               if r["status"] in ("candidata", "ativa")}  # fmt: skip
    nodes = [{"id": f"e:{k}", "tipo": "estrategia", "rotulo": name(k)} for k in cfg.strategies]
    links, last = [], latest(scan)
    for w in scan.watching:
        strategy, label = group_label(w.dimension, w.key)
        lesson = lessons.get((w.dimension, w.key))
        nodes.append({"id": f"{w.dimension}:{w.key}", "tipo": w.dimension, "rotulo": label,
                      "estrategia": name(strategy) if strategy else None, "n": w.n,
                      "dias": w.days, "media": finite(w.mean), "t": finite(w.t_stat),
                      "regua": finite(bar_t(w.n, w.comparisons, w.step)),
                      "parada": epoch_ms(w.last) if parked(w, last) and w.last else None,
                      "licao": lesson["status"] if lesson else None,
                      "regra": lesson["rule"] if lesson else None})  # fmt: skip
        if strategy:
            links.append({"de": f"e:{strategy}", "para": f"{w.dimension}:{w.key}", "n": w.n,
                          "media": finite(w.mean)})  # fmt: skip
    if assets.height:
        net = (pl.col("gross") - pl.col("funding_cost")).alias("net")
        pairs = (
            assets.with_columns(net)
            .group_by("strategy", "symbol")
            .agg(
                pl.len().alias("n"),
                pl.col("net").mean().alias("media"),
                pl.col("side").mean().alias("lado"),
            )
        )
        for r in pairs.sort("strategy", "symbol").iter_rows(named=True):
            links.append({"de": f"e:{r['strategy']}", "para": f"moeda:{r['symbol']}", "n": r["n"],
                          "media": finite(r["media"]), "lado": finite(r["lado"])})  # fmt: skip
    last = assets["ts"].max() if assets.height else None
    return {"nos": nodes, "ligacoes": links, **memory_periods(assets),
            "ultimo": epoch_ms(last) if last else None, "minimo": MIN_CASES, "dias_min": MIN_DAYS,
            "grupos_testados": scan.groups, "familias": scan.families, "licoes": len(lessons),
            "crescimento": memory_growth(assets, outcomes, cfg)}  # fmt: skip


# servidor local: só a janela fala com ele


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int, worker: Worker, token: str):
        super().__init__(("127.0.0.1", port), Handler)
        self.worker, self.token = worker, token
        self.lock = threading.Lock()
        self.seen = time.monotonic()
        self.closing = False  # a página avisou que fechou (pagehide)

    def call(self, fn: Any, *args: Any) -> dict[str, Any]:
        with self.lock:
            try:
                return fn(*args)
            except LookupError as exc:
                return {"erro": str(exc)}
            except Exception as exc:  # noqa: BLE001 - mostra na janela e tenta de novo
                traceback.print_exc()
                return {"erro": f"{type(exc).__name__}: {exc}"}

    def handle_error(self, request: Any, client_address: Any) -> None:
        if isinstance(sys.exc_info()[1], ConnectionError):
            return  # a janela fechou no meio de uma resposta: nada a mostrar
        super().handle_error(request, client_address)


class Handler(BaseHTTPRequestHandler):
    server: Server

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - assinatura da base
        pass

    def _local(self) -> bool:
        port = self.server.server_address[1]
        if self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return True
        self._reply(403)  # só a janela local, nada de fora
        return False

    def _token_ok(self, query: dict[str, list[str]]) -> bool:
        if query.get("t", [""])[0] == self.server.token:
            return True
        self._reply(403)
        return False

    def do_POST(self) -> None:  # só o aviso de que a janela fechou (sendBeacon é POST)
        self.rfile.read(min(int(self.headers.get("Content-Length") or 0), 4096))
        url = urlsplit(self.path)
        if not self._local() or not self._token_ok(parse_qs(url.query)):
            return
        if url.path == "/api/retirar":
            self._retirar(parse_qs(url.query))
            return
        if url.path != "/api/sair":
            self._reply(404)
            return
        # sai logo, a menos que a página volte (F5): qualquer chamada dela renova `seen`
        self.server.seen = min(self.server.seen, time.monotonic() - IDLE_EXIT_S + CLOSE_GRACE_S)
        self.server.closing = True
        self._reply(204)

    def _retirar(self, query: dict[str, list[str]]) -> None:
        symbol = query.get("s", [""])[0]
        if not SYMBOL.match(symbol):
            self._reply(400, json.dumps({"erro": "ativo inválido"}).encode(), "application/json")
            return
        self.server.seen, self.server.closing = time.monotonic(), False
        on = query.get("desfazer", ["0"])[0] != "1"
        body = self.server.call(self.server.worker.set_removed, symbol, on)
        self._reply(200, json.dumps(body, allow_nan=False).encode(), "application/json")

    def do_GET(self) -> None:
        if not self._local():
            return
        url = urlsplit(self.path)
        query = parse_qs(url.query)
        if url.path == "/":
            self._reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            return
        if not self._token_ok(query):
            return
        self.server.seen, self.server.closing = time.monotonic(), False
        worker = self.server.worker
        if url.path == "/api/estado":
            body = self.server.call(lambda: view(worker.snapshot(), worker.cfg))
        elif url.path == "/api/ativo":
            symbol = query.get("s", [""])[0]
            body = (self.server.call(worker.detail, symbol) if SYMBOL.match(symbol)
                    else {"erro": "ativo inválido"})  # fmt: skip
        elif url.path == "/api/memoria":
            body = self.server.call(worker.memory)
        elif url.path == "/api/relatorio":
            body = self.server.call(worker.report, query.get("f", ["0"])[0] == "1")
        elif url.path == "/api/topo":
            on = query.get("on", ["1"])[0] == "1"
            body = {"topo": on, "ok": keep_on_top(on)}
        elif url.path == "/api/ping":
            body = {"ok": True}
        else:
            self._reply(404)
            return
        self._reply(200, json.dumps(body, allow_nan=False).encode(), "application/json")

    def _reply(self, code: int, body: bytes = b"", ctype: str = "text/plain") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


# a janela: Edge em modo aplicativo, sempre na frente pela API do Windows


def find_window(title: str) -> int | None:
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32")
    proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.EnumWindows.argtypes = [proc, wintypes.LPARAM]
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    found: list[int] = []

    def visit(hwnd: int, _: int) -> bool:
        n = user32.GetWindowTextLengthW(hwnd)
        if n and user32.IsWindowVisible(hwnd):
            buf = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(hwnd, buf, n + 1)
            if buf.value.startswith(title):
                found.append(hwnd)
        return True

    user32.EnumWindows(proc(visit), 0)
    return found[0] if found else None


def keep_on_top(on: bool) -> bool:
    """Liga ou desliga o 'sempre na frente'. True se a janela ficou no estado pedido."""
    from ctypes import wintypes

    hwnd = find_window(TITLE)
    if hwnd is None:
        return False
    user32 = ctypes.WinDLL("user32")
    user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.GetWindowLongW.restype = ctypes.c_long
    user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                                    ctypes.c_int, ctypes.c_int, ctypes.c_uint]  # fmt: skip

    def on_top() -> bool:
        return bool(user32.GetWindowLongW(hwnd, -20) & 0x0008)  # GWL_EXSTYLE, WS_EX_TOPMOST

    if on_top() == on:
        return True  # já está: não mexe (nem passa à frente de outra janela fixada)
    after = -1 if on else -2  # HWND_TOPMOST / HWND_NOTOPMOST
    # sem mudar tamanho, posição nem foco. SWP_NOSENDCHANGING: o Edge desfaz o pedido de
    # fora ao tratar WM_WINDOWPOSCHANGING (só aceita no 1º uso do perfil, com um diálogo aberto)
    flags = 0x0001 | 0x0002 | 0x0010 | 0x0400
    user32.SetWindowPos(hwnd, after, 0, 0, 0, 0, flags)
    return on_top() == on


def find_edge() -> str | None:
    for var in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        base = os.environ.get(var)
        if base and (exe := Path(base, "Microsoft", "Edge", "Application", "msedge.exe")).exists():
            return str(exe)
    return shutil.which("msedge")


def stale_windows(
    processes: str, profile: Path, port: int, listening: Callable[[int], bool]
) -> list[int]:
    """Processos do Edge com janelas da carteira de uma execução anterior.

    processes: uma linha por processo, "pid<TAB>linha de comando". Conta só o processo
    principal do perfil da janela (o seu Edge e os processos filhos ficam de fora). É de antes
    se aponta para esta porta (o servidor acabou de abri-la) ou para uma em que ninguém
    responde; se aponta para outra porta viva, é outra janela aberta, e fica.
    """
    mine = f"--user-data-dir={profile}".lower()
    pids = []
    for line in processes.splitlines():
        pid, _, cmd = line.strip().partition("\t")
        app = APP_URL.search(cmd)
        if not pid.isdigit() or mine not in cmd.lower() or "--type=" in cmd or app is None:
            continue
        other = int(app.group(1))
        if other == port or not listening(other):
            pids.append(int(pid))
    return pids


def window_alive(processes: str, profile: Path, port: int) -> bool:
    """A janela desta execução ainda está aberta (o processo do Edge dela existe)?

    Minimizada ou atrás de outra, o Edge pode segurar os relógios da página e o sinal de vida
    atrasa: antes de sair por falta de sinal, o servidor confere se a janela ainda existe.
    """
    mine = f"--user-data-dir={profile}".lower()
    for line in processes.splitlines():
        _, _, cmd = line.strip().partition("\t")
        app = APP_URL.search(cmd)
        if mine in cmd.lower() and "--type=" not in cmd and app and int(app.group(1)) == port:
            return True
    return False


def edge_processes() -> str | None:
    """Uma linha por processo do Edge: "pid<TAB>linha de comando". None se não deu para ler."""
    if os.name != "nt":
        return None
    query = ("Get-CimInstance Win32_Process -Filter \"Name='msedge.exe'\" | "
             "ForEach-Object { [string]$_.ProcessId + [char]9 + $_.CommandLine }")  # fmt: skip
    try:
        return subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", query],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout  # fmt: skip
    except (OSError, subprocess.TimeoutExpired):
        return None


def port_listening(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(0.3)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def close_stale_windows(profile: Path, port: int) -> int:
    """Fecha a janela que o Windows reabre depois de reiniciar, sem o programa por trás.

    A página também se fecha sozinha quando o servidor recusa o código antigo, mas o Edge só
    recarrega uma página de erro de tempos em tempos (pode levar minutos).
    """
    out = edge_processes()
    if out is None:
        return 0
    hidden = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    pids = stale_windows(out, profile, port, port_listening)
    for pid in pids:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True,
                       creationflags=hidden)  # fmt: skip
    return len(pids)


def open_window(url: str) -> None:
    edge = find_edge()
    if edge is None:
        print("Edge não encontrado: abrindo no navegador padrão (sem 'sempre na frente').")
        webbrowser.open(url)
        return
    profile = resolve(WINDOW_PROFILE)
    if closed := close_stale_windows(profile, urlsplit(url).port or PORT):
        print(f"Fechei {closed} janela(s) de uma execução anterior.", flush=True)
        time.sleep(1)  # o Edge solta o perfil
    subprocess.Popen([edge, f"--app={url}", f"--user-data-dir={profile}",
                      "--window-size=1100,760", "--no-first-run", "--no-default-browser-check",
                      "--hide-crash-restore-bubble",
                      # minimizada ou atrás do app da Binance, a página continua no ritmo normal
                      "--disable-background-timer-throttling", "--disable-renderer-backgrounding",
                      "--disable-backgrounding-occluded-windows"])  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="sinais")
    parser.add_argument("--capital", type=float, help="USDT (em vez do patrimônio do demo)")
    parser.add_argument("--iniciar", action="store_true", help="já abre analisando")
    parser.add_argument("--porta", type=int, default=PORT)
    parser.add_argument("--sem-janela", action="store_true", help="só o servidor (testes)")
    args = parser.parse_args()

    worker = Worker(load_signals_config(args.config), load_crypto_config(), args.capital)
    token = secrets.token_urlsafe(16)
    try:
        server = Server(args.porta, worker, token)
    except OSError:  # porta ocupada (outra janela aberta?): qualquer uma livre
        server = Server(0, worker, token)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{port}/?t={token}" + ("&iniciar=1" if args.iniciar else "")
    if args.sem_janela:
        print(url, flush=True)
    else:
        open_window(url)
        print(f"Janela aberta (127.0.0.1:{port}). Feche a janela para sair.", flush=True)
    profile = resolve(WINDOW_PROFILE)
    try:
        while True:
            time.sleep(1)
            if time.monotonic() - server.seen < IDLE_EXIT_S:
                continue
            if args.sem_janela or server.closing:
                break  # a página avisou que fechou e não voltou
            # sem sinal, mas sem aviso de fechar: só sai se a janela não existe mais
            out = edge_processes()
            if out is None or not window_alive(out, profile, port):
                break
            server.seen = time.monotonic()  # está aberta, só quieta (minimizada): segue
    except KeyboardInterrupt:
        pass
    server.shutdown()
    print("Janela fechada.", flush=True)


if __name__ == "__main__":
    main()
