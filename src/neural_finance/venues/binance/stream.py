"""WebSocket público dos futuros USDT-M: negócios, melhor oferta e mark price/funding.

Ao contrário do RTD, a Binance manda cada negócio (agregado por preço e agressor), com o
horário da própria bolsa. Nada é reconstruído: grava-se o que chega.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

# A Binance separa os streams por endereço (conferido em 03/12/2026): negócios e mark price
# em /market, melhor oferta em /public. No endereço errado a conexão abre e nada chega.
ENDPOINTS: dict[str, tuple[str, ...]] = {
    "market": ("aggTrade", "markPrice@1s"),
    "public": ("bookTicker",),
}


def stream_kind(stream: str) -> str:
    """'btcusdt@markPrice@1s' -> 'markPrice'."""
    return stream.split("@")[1]


def combined_url(ws_url: str, symbols: Sequence[str], streams: Sequence[str]) -> str:
    names = "/".join(f"{s.lower()}@{k}" for s in symbols for k in streams)
    return f"{ws_url}/stream?streams={names}"


def connection_urls(ws_url: str, symbols: Sequence[str]) -> dict[str, str]:
    """Uma URL por endereço: {'market': 'wss://.../market/stream?...', 'public': ...}."""
    return {
        name: combined_url(f"{ws_url}/{name}", symbols, streams)
        for name, streams in ENDPOINTS.items()
    }


def parse_message(raw: str | bytes) -> tuple[str, dict[str, Any]]:
    """Mensagem do stream combinado -> (tipo, linha). Preços ficam como texto, como vieram."""
    msg = json.loads(raw)
    kind, d = stream_kind(msg["stream"]), msg["data"]
    if kind == "aggTrade":
        row = {
            "event_ms": d["E"],
            "trade_ms": d["T"],
            "agg_id": d["a"],
            "price": d["p"],
            "qty": d["q"],
            "first_id": d["f"],
            "last_id": d["l"],
            "buyer_maker": d["m"],  # True: o agressor vendeu
        }
    elif kind == "bookTicker":
        row = {
            "event_ms": d["E"],
            "trade_ms": d["T"],
            "update_id": d["u"],
            "bid": d["b"],
            "bid_qty": d["B"],
            "ask": d["a"],
            "ask_qty": d["A"],
        }
    elif kind == "markPrice":
        row = {
            "event_ms": d["E"],
            "mark": d["p"],
            "index": d["i"],
            "funding_rate": d["r"],
            "next_funding_ms": d["T"],
        }
    else:
        raise ValueError(f"stream desconhecido: {msg['stream']}")
    return kind, {"symbol": d["s"], **row}


async def messages(url: str) -> AsyncIterator[str | bytes]:
    """Mensagens cruas até a conexão cair (quem chama trata a reconexão).

    A Binance encerra toda conexão em 24 h; o ping/pong é tratado pela biblioteca.
    """
    import websockets

    async with websockets.connect(url, ping_interval=60, max_queue=10_000) as ws:
        async for raw in ws:
            yield raw
