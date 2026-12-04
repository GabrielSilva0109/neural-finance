"""Coleta ao vivo pela REST, com uma Binance de mentira (sem rede)."""

from __future__ import annotations

import io
import urllib.error
from typing import Any

import numpy as np

from neural_finance.venues.binance.collect import live_panel
from neural_finance.venues.binance.live import (
    HOUR_MS,
    NO_DELIVERY_MS,
    fetch_funding,
    fetch_klines,
    parse_market,
    top_by_volume,
)

T0 = 1_764_547_200_000  # 2025-12-01 00:00 UTC


class FakeBinance:
    """Barras de 1 h desde T0 (ou desde o lançamento, em `listed`) e funding a cada 8 h,
    respeitando startTime, endTime e limit. `edits`: fechamento revisado, por abertura."""

    def __init__(
        self, now_ms: int, gone: set[str] = frozenset(), listed: dict[str, int] | None = None
    ):
        self.now_ms = now_ms
        self.gone = gone
        self.listed = listed or {}
        self.edits: dict[int, float] = {}
        self.calls: list[tuple[str, dict]] = []

    def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        params = params or {}
        self.calls.append((path, params))
        if params.get("symbol") in self.gone:
            raise urllib.error.HTTPError(path, 400, "Invalid symbol", {}, io.BytesIO())  # type: ignore[arg-type]
        start, end, limit = params["startTime"], params["endTime"], params["limit"]
        born = max(T0, self.listed.get(params["symbol"], T0))
        if path == "/fapi/v1/klines":
            first = max(start, born)
            first += -first % HOUR_MS
            opens = range(first, min(end, self.now_ms) + 1, HOUR_MS)
            out = []
            for t in list(opens)[:limit]:
                px = 100 + (t - T0) / HOUR_MS
                close = self.edits.get(t, px + 0.5)
                out.append([t, str(px), "0", "0", str(close), "1", t + HOUR_MS - 1,
                            "1000", 10, "0.5", "600", "0"])  # fmt: skip
            return out
        if path == "/fapi/v1/fundingRate":
            born += -(born - T0) % (8 * HOUR_MS)  # cobranças às 00, 08 e 16 UTC
            times = [t for t in range(born, self.now_ms + 1, 8 * HOUR_MS)
                     if start <= t + 3 <= end]  # a Binance filtra pelo fundingTime  # fmt: skip
            return [{"symbol": params["symbol"], "fundingTime": t + 3, "fundingRate": "0.0001",
                     "markPrice": "1"} for t in times[:limit]]  # fmt: skip
        raise AssertionError(path)


def test_klines_paginate_without_duplicates():
    now = T0 + 2000 * HOUR_MS + 5 * 60_000
    fake = FakeBinance(now)
    k = fetch_klines(fake, "AUSDT", T0, T0 + 1999 * HOUR_MS)
    assert k.height == 2000 and k["open_time"].is_sorted() and k["open_time"].n_unique() == 2000
    assert [c[1]["limit"] for c in fake.calls] == [1500, 500]


def test_klines_ask_only_for_the_hours_needed():
    """O peso na Binance cresce com o limit: 10 horas pedem limit 10, não 1500."""
    fake = FakeBinance(T0 + 50 * HOUR_MS)
    k = fetch_klines(fake, "AUSDT", T0 + 20 * HOUR_MS, T0 + 29 * HOUR_MS)
    assert k.height == 10 and [c[1]["limit"] for c in fake.calls] == [10]


def test_funding_paginates():
    now = T0 + 9000 * HOUR_MS + 2 * 60_000  # como a tarefa: 2 min depois da hora cheia
    fake = FakeBinance(now)
    f = fetch_funding(fake, "AUSDT", T0, now)
    assert f.height == 9000 // 8 + 1 and len(fake.calls) == 2
    assert f["time"].n_unique() == f.height


def test_live_panel_hides_the_open_bar_and_buckets_funding():
    now = T0 + 100 * HOUR_MS + 2 * 60_000  # 2 min depois da hora cheia
    fake = FakeBinance(now, gone={"GONEUSDT"})
    p, stats = live_panel(fake, ["AUSDT", "GONEUSDT"], hours=48, now_ms=now)
    assert stats.missing == ["GONEUSDT"] and stats.full == 1 and stats.requests == len(fake.calls)
    assert p.shape == (48, 2)
    assert p.hours[-1] == np.datetime64(T0 + 100 * HOUR_MS, "ms")
    assert np.isfinite(p.open[-1, 0]) and np.isnan(p.close[-1, 0])
    assert np.isnan(p.quote_volume[-1, 0]) and np.isfinite(p.close[-2, 0])
    funded = np.flatnonzero(p.funding[:, 0])
    assert all(p.hours[funded].astype("datetime64[h]").astype("int64") % 8 == 0)
    assert np.isnan(p.open[:, 1]).all()  # ativo que não existe mais: coluna vazia


def test_market_keeps_only_free_usdt_perpetuals():
    def sym(name, **kw):
        base = {"symbol": name, "contractType": "PERPETUAL", "status": "TRADING",
                "quoteAsset": "USDT", "deliveryDate": NO_DELIVERY_MS,
                "filters": [{"filterType": "PRICE_FILTER", "tickSize": "0.01"},
                            {"filterType": "LOT_SIZE", "stepSize": "0.001", "minQty": "0.001"},
                            {"filterType": "MIN_NOTIONAL", "notional": "5"}]}  # fmt: skip
        return base | kw

    info = {"serverTime": 123, "symbols": [
        sym("AUSDT"),
        sym("DELISTUSDT", deliveryDate=T0),  # retirada marcada
        sym("HALTUSDT", status="SETTLING"),
        sym("AUSDC", quoteAsset="USDC"),
        sym("USDCUSDT"),  # stablecoin
        sym("BTCUSDT_261225", contractType="CURRENT_QUARTER"),
    ]}  # fmt: skip
    m = parse_market(info)
    assert m.tradable == {"AUSDT"}
    assert "DELISTUSDT" in m.specs  # ainda negocia: as regras de ordem continuam valendo
    tickers = [{"symbol": "AUSDT", "quoteVolume": "10"}, {"symbol": "DELISTUSDT",
               "quoteVolume": "99"}]  # fmt: skip
    assert top_by_volume(tickers, m.tradable, 5) == ["AUSDT"]
