"""Histórico oficial da Binance (data.binance.vision): download, checksum e conversão.

Os arquivos são publicados pela própria Binance para download: um por dia (ou por mês, no
funding). Cada .zip tem um .CHECKSUM (SHA-256), conferido antes de aceitar o arquivo.
Destino: data/raw/binance/um/<PAR>/hist_<tipo>/date=<período>.parquet.
"""

from __future__ import annotations

import hashlib
import http.client
import io
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import polars as pl

KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume",
    "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore",
]  # fmt: skip

COLUMNS = {
    "aggTrades": [
        "agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id",
        "transact_time", "is_buyer_maker",
    ],
    "klines_1m": KLINE_COLUMNS,
    "klines_1h": KLINE_COLUMNS,
    "klines_1d": KLINE_COLUMNS,
    "fundingRate": ["calc_time", "funding_interval_hours", "last_funding_rate"],
    # Posicionamento a cada 5 min: open interest, long/short dos grandes traders e de
    # todas as contas, e razão compra/venda do volume agressor. Dias antigos têm vazios.
    "metrics": [
        "create_time", "symbol", "sum_open_interest", "sum_open_interest_value",
        "count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio",
        "count_long_short_ratio", "sum_taker_long_short_vol_ratio",
    ],
}  # fmt: skip
MONTHLY_ONLY = {"fundingRate", "klines_1h", "klines_1d"}  # um arquivo por mês
TEXT_ONLY = {"metrics"}  # lido como texto; a conversão fica para quem carrega


@dataclass(frozen=True)
class HistoryFile:
    kind: str
    symbol: str
    period: str  # 'AAAA-MM-DD', ou 'AAAA-MM' nos mensais

    def url(self, base: str) -> str:
        freq = "monthly" if self.kind in MONTHLY_ONLY else "daily"
        sym = self.symbol
        if self.kind.startswith("klines_"):
            iv = self.kind.removeprefix("klines_")
            return f"{base}/{freq}/klines/{sym}/{iv}/{sym}-{iv}-{self.period}.zip"
        return f"{base}/{freq}/{self.kind}/{sym}/{sym}-{self.kind}-{self.period}.zip"

    def target(self, root: Path) -> Path:
        return root / self.symbol / f"hist_{self.kind}" / f"date={self.period}.parquet"


def files_for(kind: str, symbol: str, start: date, end: date) -> list[HistoryFile]:
    """Um arquivo por dia (ou por mês, no funding), de start a end inclusive."""
    if kind not in COLUMNS:
        raise ValueError(f"tipo desconhecido: {kind}")
    days = [date.fromordinal(o) for o in range(start.toordinal(), end.toordinal() + 1)]
    if kind in MONTHLY_ONLY:
        months = sorted({(d.year, d.month) for d in days})
        return [HistoryFile(kind, symbol, f"{y}-{m:02d}") for y, m in months]
    return [HistoryFile(kind, symbol, d.isoformat()) for d in days]


def csv_to_frame(kind: str, data: bytes) -> pl.DataFrame:
    """Lê o CSV com ou sem cabeçalho (os arquivos antigos não têm)."""
    return pl.read_csv(
        io.BytesIO(data),
        has_header=not data[:1].isdigit(),
        new_columns=COLUMNS[kind],
        infer_schema_length=0 if kind in TEXT_ONLY else 10_000,
    )


def verify_checksum(zip_bytes: bytes, checksum_text: str) -> bool:
    expected = checksum_text.split()[0].strip().lower()
    return hashlib.sha256(zip_bytes).hexdigest() == expected


def _get(url: str, timeout: float, attempts: int = 4) -> bytes:
    """GET com novas tentativas para falhas de rede passageiras. 404 não se repete."""
    for i in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError:
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if i == attempts - 1:
                raise
            time.sleep(2**i)
    raise AssertionError("inalcançável")


class KeepAliveGet:
    """GET que reaproveita a conexão de cada thread, no lugar de abrir uma por requisição.

    Para dezenas de milhares de arquivos pequenos (os metrics são um .zip de uns 15 kB por dia e
    por ativo, mais o .CHECKSUM), o tempo vai quase todo na conexão TLS: reaproveitá-la fez o
    download rodar de 2,5 a 9 vezes mais rápido. Mesma interface de `_get` (e o mesmo
    `urllib.error.HTTPError` para status diferente de 200, que `download` já trata). Não segue
    redirecionamentos: a data.binance.vision serve os arquivos direto.
    """

    def __init__(self) -> None:
        self._local = threading.local()
        self._context = ssl.create_default_context()

    def _connect(self, scheme: str, netloc: str, timeout: float) -> http.client.HTTPConnection:
        if scheme == "https":
            return http.client.HTTPSConnection(netloc, timeout=timeout, context=self._context)
        return http.client.HTTPConnection(netloc, timeout=timeout)

    def __call__(self, url: str, timeout: float, attempts: int = 4) -> bytes:
        parts = urllib.parse.urlsplit(url)
        target = parts.path + (f"?{parts.query}" if parts.query else "")
        for i in range(attempts):
            conn = getattr(self._local, "conn", None)
            if conn is None:
                conn = self._local.conn = self._connect(parts.scheme, parts.netloc, timeout)
            try:
                conn.request("GET", target)
                resp = conn.getresponse()
                body = resp.read()
            except (http.client.HTTPException, OSError):
                conn.close()  # o servidor pode ter fechado a conexão parada: abre outra
                self._local.conn = None
                if i == attempts - 1:
                    raise
                if i:
                    time.sleep(2**i)
                continue
            if resp.status != 200:
                raise urllib.error.HTTPError(url, resp.status, resp.reason, resp.headers, None)
            return body
        raise AssertionError("inalcançável")


def download(
    f: HistoryFile, base: str, root: Path, timeout: float = 120,
    get: Callable[[str, float], bytes] = _get,
) -> str:  # fmt: skip
    """Baixa, confere e grava. Devolve 'ok', 'existe' ou 'ausente' (ainda não publicado).

    `get`: como buscar uma URL. O padrão abre uma conexão por requisição; para muitos arquivos
    passe uma `KeepAliveGet()` compartilhada entre as threads.
    """
    target = f.target(root)
    if target.exists():
        return "existe"
    url = f.url(base)
    try:
        payload = get(url, timeout)
        checksum = get(url + ".CHECKSUM", timeout).decode()
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return "ausente"
        raise
    if not verify_checksum(payload, checksum):
        raise ValueError(f"checksum não confere: {url}")
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        df = csv_to_frame(f.kind, z.read(z.namelist()[0]))
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    df.write_parquet(tmp)
    tmp.replace(target)  # o arquivo só aparece completo
    return "ok"
