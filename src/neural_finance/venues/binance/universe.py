"""Universo de perpétuos USDT-M, incluindo os que já saíram de negociação.

A lista vem da listagem pública do repositório da data.binance.vision (o mesmo índice
que o site usa). Ela inclui ativos retirados (LUNA, FTT...): sem eles, o backtest só
veria quem sobreviveu e pareceria melhor do que foi (viés de sobrevivência).
"""

from __future__ import annotations

import re
import time
import urllib.error
import urllib.parse
import urllib.request

LISTING_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
PREFIX = "data/futures/um"

# Não são ativos negociáveis comuns: índices, stablecoins, contratos com vencimento.
EXCLUDED = {"USDCUSDT", "FDUSDUSDT", "TUSDUSDT", "BUSDUSDT", "USDPUSDT", "BTCDOMUSDT",
            "DEFIUSDT", "FOOTBALLUSDT", "BLUEBIRDUSDT"}  # fmt: skip


def _fetch_text(url: str, timeout: float, attempts: int = 5) -> str:
    """GET com novas tentativas (1, 2, 4, 8 s) para falhas de rede passageiras."""
    for i in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                return resp.read().decode()
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if i == attempts - 1:
                raise
            time.sleep(2**i)
    raise AssertionError("inalcançável")


def _list(prefix: str, timeout: float = 30) -> tuple[list[str], list[str]]:
    """(subpastas, arquivos) de um prefixo, seguindo a paginação."""
    folders, keys, marker = [], [], ""
    while True:
        query = urllib.parse.urlencode({"delimiter": "/", "prefix": prefix, "marker": marker})
        text = _fetch_text(f"{LISTING_URL}?{query}", timeout)
        page_folders = re.findall(r"<Prefix>([^<]+)</Prefix>", text)
        page_keys = re.findall(r"<Key>([^<]+)</Key>", text)
        folders += [f for f in page_folders if f != prefix]
        keys += page_keys
        if "<IsTruncated>true</IsTruncated>" not in text:
            return folders, keys
        marker = (page_keys or [f for f in page_folders if f != prefix])[-1]


def is_tradable_usdt_perp(symbol: str) -> bool:
    return symbol.endswith("USDT") and "_" not in symbol and symbol not in EXCLUDED


def all_usdt_perps() -> list[str]:
    """Todos os perpétuos USDT-M que já tiveram barras mensais publicadas."""
    folders, _ = _list(f"{PREFIX}/monthly/klines/")
    symbols = [f.rstrip("/").rsplit("/", 1)[-1] for f in folders]
    return sorted(s for s in symbols if is_tradable_usdt_perp(s))


def available_months(symbol: str, interval: str = "1d") -> list[str]:
    """Meses ('AAAA-MM') com arquivo de barras mensais publicado para `symbol`."""
    _, keys = _list(f"{PREFIX}/monthly/klines/{symbol}/{interval}/")
    pattern = re.compile(rf"{re.escape(symbol)}-{interval}-(\d{{4}}-\d{{2}})\.zip$")
    return sorted({m.group(1) for k in keys if (m := pattern.search(k))})
