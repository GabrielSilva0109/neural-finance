"""Cache da coleta: o painel sai igual ao de baixar tudo, com bem menos pedidos à API."""

from __future__ import annotations

import os

import numpy as np
import polars as pl

from neural_finance.venues.binance.collect import (
    DAY_MS,
    FULL_REFRESH_DAYS,
    RECHECK_H,
    PanelCache,
    live_panel,
    panel_quality,
)
from neural_finance.venues.binance.live import HOUR_MS
from neural_finance.venues.binance.panel import Panel, hour_grid
from tests.venues.binance.test_live_rest import T0, FakeBinance

SYMBOLS = ["AUSDT", "BUSDT"]
HOURS = 30 * 24
NOW = T0 + 60 * 24 * HOUR_MS + 2 * 60_000  # 2 min depois da hora cheia, como a tarefa


def assert_same(a: Panel, b: Panel) -> None:
    assert np.array_equal(a.hours, b.hours) and a.symbols == b.symbols
    for name in ("open", "close", "quote_volume", "taker_buy_quote", "funding"):
        assert np.array_equal(getattr(a, name), getattr(b, name), equal_nan=True), name


def without_cache(now: int, fake: FakeBinance, symbols: list[str] = SYMBOLS) -> Panel:
    twin = FakeBinance(now, listed=fake.listed)
    twin.edits = dict(fake.edits)
    return live_panel(twin, symbols, HOURS, now)[0]


def test_second_run_downloads_only_the_new_hours(tmp_path):
    fake, cache = FakeBinance(NOW), PanelCache(tmp_path)
    first, s1 = live_panel(fake, SYMBOLS, HOURS, NOW, cache)
    assert (s1.full, s1.from_cache, s1.revised) == (2, 0, 0)
    assert_same(first, without_cache(NOW, fake))

    later = NOW + 8 * HOUR_MS
    fake.now_ms, fake.calls = later, []
    second, s2 = live_panel(fake, SYMBOLS, HOURS, later, cache)
    assert (s2.full, s2.from_cache, s2.revised) == (0, 2, 0)
    assert_same(second, without_cache(later, fake))
    assert s2.requests == len(fake.calls) == 4  # barras e funding, um pedido de cada por ativo
    # as 8 horas novas, mais as últimas RECHECK_H guardadas, conferidas de novo
    limits = [c[1]["limit"] for c in fake.calls if c[0] == "/fapi/v1/klines"]
    assert limits == [8 + RECHECK_H + 1] * 2


def test_the_open_bar_is_never_stored(tmp_path):
    cache = PanelCache(tmp_path)
    panel, _ = live_panel(FakeBinance(NOW), SYMBOLS, HOURS, NOW, cache)
    stored = cache.load("AUSDT", "klines")
    assert stored is not None and int(stored.data["close_time"].max()) < NOW
    assert np.isfinite(panel.open[-1, 0]) and np.isnan(panel.close[-1, 0])


def test_revision_in_the_recent_hours_is_replaced_and_counted(tmp_path):
    fake, cache = FakeBinance(NOW), PanelCache(tmp_path)
    live_panel(fake, SYMBOLS, HOURS, NOW, cache)
    hour = NOW - NOW % HOUR_MS
    fake.edits[hour - 5 * HOUR_MS] = 1.0  # a Binance corrigiu uma barra de 5 h atrás

    later = NOW + HOUR_MS
    fake.now_ms = later
    panel, stats = live_panel(fake, SYMBOLS, HOURS, later, cache)
    assert stats.revised == 2 and stats.revised_symbols == SYMBOLS  # a mesma barra nos dois
    assert_same(panel, without_cache(later, fake))


def test_older_revision_waits_for_the_weekly_full_download(tmp_path):
    fake, cache = FakeBinance(NOW), PanelCache(tmp_path)
    live_panel(fake, SYMBOLS, HOURS, NOW, cache)
    hour = NOW - NOW % HOUR_MS
    fake.edits[hour - 3 * 24 * HOUR_MS] = 1.0  # fora das horas conferidas a cada coleta

    later = NOW + HOUR_MS
    fake.now_ms = later
    stale, stats = live_panel(fake, SYMBOLS, HOURS, later, cache)
    assert stats.revised == 0  # o limite conhecido: só a conferência semanal pega
    assert not np.array_equal(stale.close, without_cache(later, fake).close, equal_nan=True)
    week = NOW + FULL_REFRESH_DAYS * DAY_MS + HOUR_MS
    fake.now_ms = week
    fresh, stats = live_panel(fake, SYMBOLS, HOURS, week, cache)
    assert stats.full == 2 and stats.revised == 2
    assert_same(fresh, without_cache(week, fake))


def test_new_listing_is_not_searched_again_before_its_launch(tmp_path):
    launch = NOW - NOW % HOUR_MS - 100 * HOUR_MS
    fake = FakeBinance(NOW, listed={"NEWUSDT": launch})
    cache, symbols = PanelCache(tmp_path), ["AUSDT", "NEWUSDT"]
    live_panel(fake, symbols, HOURS, NOW, cache)

    later = NOW + 8 * HOUR_MS
    fake.now_ms, fake.calls = later, []
    panel, stats = live_panel(fake, symbols, HOURS, later, cache)
    assert stats.from_cache == 2 and stats.full == 0
    assert all(c[1]["startTime"] > launch for c in fake.calls)
    assert_same(panel, without_cache(later, fake, symbols))


def test_read_only_cache_uses_but_never_writes(tmp_path):
    live_panel(FakeBinance(NOW), SYMBOLS, HOURS, NOW, PanelCache(tmp_path / "vazio", False))
    assert not (tmp_path / "vazio").exists()

    live_panel(FakeBinance(NOW), SYMBOLS, HOURS, NOW, PanelCache(tmp_path))
    before = {p.name: p.stat().st_mtime_ns for p in tmp_path.glob("*.parquet")}
    later = NOW + 8 * HOUR_MS
    _, stats = live_panel(FakeBinance(later), SYMBOLS, HOURS, later, PanelCache(tmp_path, False))
    assert stats.from_cache == 2
    assert {p.name: p.stat().st_mtime_ns for p in tmp_path.glob("*.parquet")} == before
    assert not list(tmp_path.glob("*.tmp"))


def test_damaged_file_is_downloaded_again(tmp_path):
    cache = PanelCache(tmp_path)
    live_panel(FakeBinance(NOW), SYMBOLS, HOURS, NOW, cache)
    (tmp_path / "AUSDT.klines.parquet").write_bytes(b"isto nao e um parquet")
    later = NOW + HOUR_MS
    fake = FakeBinance(later)
    panel, stats = live_panel(fake, SYMBOLS, HOURS, later, cache)
    assert stats.full == 1 and stats.from_cache == 1
    assert_same(panel, without_cache(later, fake))
    assert cache.load("AUSDT", "klines") is not None  # e o arquivo voltou a valer


def test_window_longer_than_the_cache_keeps_everything(tmp_path):
    """O que está dentro da janela pedida nunca é cortado do cache."""
    now, hours = T0 + 200 * 24 * HOUR_MS + 2 * 60_000, 170 * 24
    cache = PanelCache(tmp_path)
    live_panel(FakeBinance(now), ["AUSDT"], hours, now, cache)
    later = now + 8 * HOUR_MS
    _, stats = live_panel(FakeBinance(later), ["AUSDT"], hours, later, cache)
    assert stats.from_cache == 1


def test_panel_quality_finds_holes_and_missing_funding():
    hours = hour_grid(np.datetime64(T0, "ms"), np.datetime64(T0 + 100 * HOUR_MS, "ms"))
    n = len(hours)
    open_ = np.full((n, 3), 100.0)
    open_[:40, 2] = np.nan  # listado depois: não é buraco
    open_[50:53, 0] = np.nan  # 3 horas faltando no meio
    open_[-1, 1] = np.nan  # sem a abertura da hora
    funding = np.zeros((n, 3))
    funding[::8, 0] = funding[::8, 2] = 0.0001  # o ativo 1 ficou sem cobrança
    p = Panel(hours, ["AUSDT", "BUSDT", "CUSDT"], open_, open_, open_, open_, funding)
    q = panel_quality(p)
    assert (q.symbols, q.with_open, q.gap_hours, q.gap_symbols) == (3, 2, 3, ["AUSDT"])
    assert q.no_funding == [] and not q.ok  # BUSDT sem a hora corrente não conta 72 h cheias
    open_[-1, 1] = 100.0
    q = panel_quality(Panel(hours, p.symbols, open_, open_, open_, open_, funding))
    assert q.no_funding == ["BUSDT"] and q.with_open == 3


def test_stored_files_hold_their_own_coverage(tmp_path):
    cache = PanelCache(tmp_path)
    live_panel(FakeBinance(NOW), ["AUSDT"], HOURS, NOW, cache)
    raw = pl.read_parquet(tmp_path / "AUSDT.funding.parquet")
    assert {"_from", "_full_at"} <= set(raw.columns)
    assert raw["_from"].n_unique() == 1 and raw["_full_at"].item(0) == NOW
    assert sorted(os.listdir(tmp_path)) == ["AUSDT.funding.parquet", "AUSDT.klines.parquet"]
