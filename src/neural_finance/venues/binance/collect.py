"""Coleta do painel ao vivo, com cache local por ativo.

Cada rebalanceamento precisa dos últimos `panel_days` dias de barras de 1 h e de funding
de 80 a 90 ativos. Sem cache, isso era baixado inteiro toda vez (~30 s). Com ele, quem já
está guardado baixa só as horas novas. O histórico inteiro só vem para ativo novo, para
cache vazio e, uma vez por semana por ativo, para conferir a cópia inteira.

Para o painel sair igual ao de baixar tudo:
- só barras fechadas são guardadas; a da hora corrente vem sempre da API;
- as últimas 24 h guardadas são baixadas de novo e comparadas: se a Binance mudou alguma
  barra ou cobrança, vale a nova e a coleta conta a revisão;
- cada arquivo guarda desde quando o ativo já foi buscado, para não procurar de novo o
  período antes do lançamento de um ativo novo.

Um parquet por ativo e tipo (barras, funding), trocado inteiro a cada gravação, com a
cobertura dentro do próprio arquivo. Só quem decide (`decide_now`, que segura o diário)
grava; a janela e a simulação só leem.
"""

from __future__ import annotations

import os
import threading
import time
import urllib.error
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from neural_finance.venues.binance.live import (
    FUNDING_SCHEMA,
    HOUR_MS,
    KLINE_SCHEMA,
    Getter,
    close_open_bar,
    fetch_funding,
    fetch_klines,
)
from neural_finance.venues.binance.panel import KLINE_COLS, Panel, hour_grid, panel_from_frames

DAY_MS = 24 * HOUR_MS
RECHECK_H = 24  # horas guardadas que são baixadas de novo e comparadas
FULL_REFRESH_DAYS = 7  # depois disso, o ativo é baixado inteiro de novo e conferido
KEEP_DAYS = 150  # o que passou disso sai do cache (nunca o que está dentro da janela pedida)
META = ("_from", "_full_at")  # colunas constantes: desde quando foi buscado, última vez inteiro
KINDS = {  # chave, colunas comparadas, função da API
    "klines": ("open_time", KLINE_COLS[1:], fetch_klines),
    "funding": ("time", ["rate"], fetch_funding),
}


@dataclass
class Stored:
    data: pl.DataFrame
    covered_from: int  # ms: o ativo já foi buscado desde aqui (antes disso, não existia)
    full_at: int  # ms: a última vez que veio inteiro da API


class PanelCache:
    """Barras fechadas e cobranças de funding já baixadas, um arquivo por ativo e tipo."""

    def __init__(self, root: Path, writable: bool = True):
        self.root, self.writable = root, writable

    def _path(self, symbol: str, kind: str) -> Path:
        return self.root / f"{symbol}.{kind}.parquet"

    def load(self, symbol: str, kind: str) -> Stored | None:
        path = self._path(symbol, kind)
        if not path.exists():
            return None
        try:
            df = pl.read_parquet(path)
        except (OSError, pl.exceptions.PolarsError):
            return None  # arquivo estragado: baixa de novo
        if df.is_empty() or any(c not in df.columns for c in META):
            return None
        return Stored(df.drop(META), int(df["_from"][0]), int(df["_full_at"][0]))

    def save(self, symbol: str, kind: str, stored: Stored) -> bool:
        if not self.writable or stored.data.is_empty():
            return False
        self.root.mkdir(parents=True, exist_ok=True)
        path = self._path(symbol, kind)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        stored.data.with_columns(
            pl.lit(stored.covered_from, pl.Int64).alias("_from"),
            pl.lit(stored.full_at, pl.Int64).alias("_full_at"),
        ).write_parquet(tmp)
        for _ in range(3):  # quem estiver lendo no Windows pode segurar o arquivo por um instante
            try:
                os.replace(tmp, path)
                return True
            except PermissionError:
                time.sleep(0.2)
        tmp.unlink(missing_ok=True)
        return False  # fica a cópia anterior; a próxima coleta baixa um pouco mais


def merge(
    old: pl.DataFrame | None, fresh: pl.DataFrame, key: str, cols: Sequence[str]
) -> tuple[pl.DataFrame, int]:
    """A cópia guardada mais o que veio agora (vale o que veio) e quantas linhas em comum
    a Binance mudou."""
    if old is None or old.is_empty():
        return fresh, 0
    both = old.join(fresh, on=key, how="inner", suffix="_novo")
    changed = both.filter(
        pl.any_horizontal(~pl.col(c).eq_missing(pl.col(f"{c}_novo")) for c in cols)
    ).height
    kept = old.filter(~pl.col(key).is_in(fresh[key].implode()))
    return pl.concat([kept, fresh], how="vertical_relaxed").sort(key), changed


@dataclass
class Series:
    data: pl.DataFrame  # de start a end
    full: bool  # veio inteiro da API (não estava guardado, ou era hora de conferir)
    revised: int  # linhas guardadas que a Binance mudou


def series(
    rest: Getter, cache: PanelCache | None, symbol: str, kind: str, start_ms: int, end_ms: int,
    now_ms: int,
) -> Series:  # fmt: skip
    """Barras (abertura em [start_ms, end_ms]) ou cobranças, usando o que estiver guardado."""
    key, cols, fetch = KINDS[kind]
    stored = cache.load(symbol, kind) if cache is not None else None
    last = int(stored.data[key].max()) if stored is not None else None  # type: ignore[arg-type]
    full = (
        stored is None
        or last is None
        or stored.covered_from > start_ms
        or last < start_ms
        or now_ms - stored.full_at > FULL_REFRESH_DAYS * DAY_MS
    )
    if full:
        since = start_ms
    else:  # refaz as últimas RECHECK_H horas guardadas para pegar o que a Binance revisou
        back = (RECHECK_H - 1) * HOUR_MS if kind == "klines" else RECHECK_H * HOUR_MS
        since = max(start_ms, last - back)  # type: ignore[operator]
    fresh = fetch(rest, symbol, since, end_ms)
    merged, revised = merge(stored.data if stored is not None else None, fresh, key, cols)
    if cache is not None and cache.writable:
        cut = min(start_ms, now_ms - KEEP_DAYS * DAY_MS)
        keep = merged.filter(pl.col(key) >= cut)
        if kind == "klines":
            keep = keep.filter(pl.col("close_time") < now_ms)  # só barras fechadas
        if stored is None:
            covered, full_at = start_ms, now_ms
        elif full:
            covered, full_at = min(start_ms, stored.covered_from), now_ms
        else:
            covered, full_at = stored.covered_from, stored.full_at
        cache.save(symbol, kind, Stored(keep, max(covered, cut), full_at))
    window = merged.filter((pl.col(key) >= start_ms) & (pl.col(key) <= end_ms))
    return Series(window, full, revised)


class _Counting:
    """Conta os pedidos à API e guarda o maior peso que a Binance informou no caminho
    (a coleta roda em várias linhas de execução)."""

    def __init__(self, rest: Getter):
        self.rest, self.n, self.peak, self._lock = rest, 0, 0, threading.Lock()

    def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        with self._lock:
            self.n += 1
        out = self.rest.get(path, params)
        weight = int(getattr(self.rest, "used_weight", 0) or 0)
        with self._lock:
            self.peak = max(self.peak, weight)
        return out


@dataclass
class FetchStats:
    symbols: int = 0
    from_cache: int = 0  # só as horas novas
    full: int = 0  # histórico inteiro: ativo novo, cache vazio ou conferência semanal
    missing: list[str] = field(default_factory=list)  # a Binance não tem mais (HTTP 400)
    revised: int = 0  # barras e cobranças guardadas que a Binance mudou
    revised_symbols: list[str] = field(default_factory=list)
    requests: int = 0
    weight: int = 0  # maior peso por minuto que a Binance informou durante a coleta (limite 2400)
    seconds: float = 0.0


def live_panel(
    rest: Getter, symbols: Sequence[str], hours: int, now_ms: int,
    cache: PanelCache | None = None, workers: int = 16,
) -> tuple[Panel, FetchStats]:  # fmt: skip
    """Painel das últimas `hours` horas até a hora corrente (inclusive, só com a abertura)."""
    t0 = time.monotonic()
    now_hour = np.datetime64(now_ms, "ms").astype("datetime64[h]")
    grid = hour_grid(now_hour - np.timedelta64(hours - 1, "h"), now_hour + np.timedelta64(1, "h"))
    start_ms, end_ms = int(grid[0].astype("int64")), int(grid[-1].astype("int64"))
    counting = _Counting(rest)

    def one(symbol: str) -> tuple[str, pl.DataFrame, pl.DataFrame, str, int]:
        try:
            k = series(counting, cache, symbol, "klines", start_ms, end_ms, now_ms)
            f = series(counting, cache, symbol, "funding", start_ms, now_ms, now_ms)
        except urllib.error.HTTPError as exc:
            if exc.code != 400:  # 400: ativo que não existe mais na corretora
                raise
            empty = pl.DataFrame(schema=KLINE_SCHEMA), pl.DataFrame(schema=FUNDING_SCHEMA)
            return symbol, *empty, "fora", 0
        mode = "completo" if k.full or f.full else "cache"
        return symbol, close_open_bar(k.data, now_ms), f.data, mode, k.revised + f.revised

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, symbols))
    panel = panel_from_frames(
        grid, symbols, {s: k for s, k, *_ in results}, {s: f for s, _, f, *_ in results}
    )
    stats = FetchStats(
        symbols=len(symbols),
        from_cache=sum(r[3] == "cache" for r in results),
        full=sum(r[3] == "completo" for r in results),
        missing=[r[0] for r in results if r[3] == "fora"],
        revised=sum(r[4] for r in results),
        revised_symbols=[r[0] for r in results if r[4]],
        requests=counting.n,
        weight=counting.peak,
        seconds=time.monotonic() - t0,
    )
    return panel, stats


@dataclass
class Quality:
    """O painel tem o que a decisão precisa?"""

    symbols: int
    with_open: int  # com a abertura da hora corrente (o preço de entrada da decisão)
    gap_hours: int  # horas faltando no meio do histórico, somando os ativos
    gap_symbols: list[str]
    no_funding: list[str]  # com preço nas últimas 72 h, mas nenhuma cobrança de funding

    @property
    def ok(self) -> bool:
        return self.with_open == self.symbols and not self.gap_hours and not self.no_funding


def panel_quality(p: Panel, recent_h: int = 72) -> Quality:
    has = np.isfinite(p.open)
    gaps, gap_symbols = 0, []
    for j, s in enumerate(p.symbols):
        idx = np.flatnonzero(has[:, j])
        holes = int(idx[-1] - idx[0] + 1 - len(idx)) if len(idx) else 0
        if holes:
            gaps += holes
            gap_symbols.append(s)
    recent = has[-recent_h:].all(axis=0)
    charged = (p.funding[-recent_h:] != 0).any(axis=0)
    no_funding = [s for j, s in enumerate(p.symbols) if recent[j] and not charged[j]]
    return Quality(len(p.symbols), int(has[-1].sum()), gaps, gap_symbols, no_funding)
