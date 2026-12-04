"""Dados ao vivo pela API REST dos futuros da Binance.

O mercado (barras, funding, preços) é público, sem chave. As posições de uma conta (o
demo, por enquanto) usam chamadas assinadas com a chave do .env, só de leitura.

A barra da hora corrente ainda não fechou: dela só a abertura é usada (fechamento e
volumes ficam NaN), que é o que o backtest sabe no início da hora. O painel ao vivo,
com o cache local, fica em `collect.py`.
"""

from __future__ import annotations

import hashlib
import hmac
import http.client
import io
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import polars as pl

from neural_finance.venues.binance.panel import KLINE_COLS
from neural_finance.venues.binance.symbols import SymbolSpec, parse_exchange_info
from neural_finance.venues.binance.universe import is_tradable_usdt_perp

HOUR_MS = 3_600_000
NO_DELIVERY_MS = 4_133_404_800_000  # deliveryDate de perpétuo sem retirada marcada (2100)
KLINES_PER_CALL = 1500
FUNDING_PER_CALL = 1000
KLINE_SCHEMA = {"open_time": pl.Int64} | {c: pl.Float64 for c in KLINE_COLS[1:]} | {
    "close_time": pl.Int64
}
FUNDING_SCHEMA = {"time": pl.Int64, "rate": pl.Float64}


class Getter(Protocol):
    def get(self, path: str, params: dict[str, Any] | None = None) -> Any: ...


class Rest:
    """GET na API pública com novas tentativas e respeito ao limite de peso por minuto.

    As conexões ficam abertas e são reaproveitadas: um pedido custa uma ida e volta até a
    Binance (~280 ms daqui), sem refazer TCP e TLS (~410 ms). Com proxy configurado no
    sistema, vai pelo urllib, sem reaproveitar, como antes.
    """

    POOL = 16  # conexões guardadas para reúso (a coleta faz até 16 pedidos de uma vez)

    def __init__(self, base_url: str, timeout: float = 15, max_weight: int = 1800):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_weight = max_weight  # a Binance corta em 2400 por minuto por IP
        self.used_weight = 0
        self._pool: list[http.client.HTTPConnection] = []
        self._lock = threading.Lock()
        self._direct = not urllib.request.getproxies().get("https")

    def get(self, path: str, params: dict[str, Any] | None = None, attempts: int = 5) -> Any:
        url = f"{self.base_url}{path}"
        if params:
            url += "?" + urllib.parse.urlencode(params)
        return self._fetch(lambda: urllib.request.Request(url), attempts)

    def _take(self, scheme: str, host: str, fresh: bool) -> tuple[http.client.HTTPConnection, bool]:
        if not fresh:
            with self._lock:
                if self._pool:
                    return self._pool.pop(), True
        kind = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
        return kind(host, timeout=self.timeout), False

    def _give(self, conn: http.client.HTTPConnection) -> None:
        with self._lock:
            if len(self._pool) < self.POOL:
                self._pool.append(conn)
                return
        conn.close()

    def _send(self, req: urllib.request.Request) -> tuple[int, str, Any, bytes]:
        """(status, motivo, cabeçalhos, corpo). Falha de rede vira URLError, como no urllib."""
        if not self._direct:
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return resp.status, resp.reason, resp.headers, resp.read()
            except urllib.error.HTTPError as exc:
                return exc.code, str(exc.reason), exc.headers, exc.read()
        parts = urllib.parse.urlsplit(req.full_url)
        target = parts.path + (f"?{parts.query}" if parts.query else "")
        for fresh in (False, True):
            conn, reused = self._take(parts.scheme, parts.netloc, fresh)
            try:
                conn.request(req.get_method(), target, headers=dict(req.header_items()))
                resp = conn.getresponse()
                body = resp.read()
            except (http.client.HTTPException, OSError) as exc:
                conn.close()
                if reused:
                    continue  # a conexão parada tinha caído do lado de lá: de novo, numa nova
                raise urllib.error.URLError(exc) from exc
            if resp.will_close:
                conn.close()
            else:
                self._give(conn)
            return resp.status, resp.reason, resp.headers, body
        raise AssertionError("inalcançável")

    def _fetch(self, make: Callable[[], urllib.request.Request], attempts: int) -> Any:
        """`make` monta a requisição a cada tentativa (a assinatura leva a hora)."""
        for i in range(attempts):
            req = make()
            try:
                status, reason, headers, body = self._send(req)
                if status >= 400:
                    raise urllib.error.HTTPError(
                        req.full_url, status, reason, headers, io.BytesIO(body)
                    )
                self.used_weight = int(headers.get("X-MBX-USED-WEIGHT-1M") or 0)
                payload = json.loads(body)
                if self.used_weight > self.max_weight:
                    time.sleep(61 - time.time() % 60)  # espera o minuto virar
                return payload
            except urllib.error.HTTPError as exc:
                if exc.code not in (429, 418, 500, 502, 503, 504) or i == attempts - 1:
                    raise
                time.sleep(float(exc.headers.get("Retry-After") or 2**i))
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if i == attempts - 1:
                    raise
                time.sleep(2**i)
        raise AssertionError("inalcançável")


class AccountError(RuntimeError):
    """A Binance recusou a chamada da conta (chave errada, sem permissão, relógio...)."""


def sign(secret: str, query: str) -> str:
    """Assinatura HMAC SHA256 que a Binance pede nas chamadas de conta."""
    return hmac.new(secret.encode(), query.encode(), hashlib.sha256).hexdigest()


class SignedRest(Rest):
    """Chamadas de uma conta (só leitura aqui). A chave vai no cabeçalho e o segredo só
    assina: nenhum dos dois aparece em endereço, log ou mensagem de erro."""

    def __init__(self, base_url: str, api_key: str, api_secret: str, timeout: float = 15):
        super().__init__(base_url, timeout)
        self._key = api_key
        self._secret = api_secret
        self._offset_ms = 0

    def sync_clock(self) -> None:
        self._offset_ms = server_time_ms(self) - int(time.time() * 1000)

    def signed_get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        def make() -> urllib.request.Request:
            ts = int(time.time() * 1000) + self._offset_ms
            fields = {**(params or {}), "recvWindow": 10_000, "timestamp": ts}
            query = urllib.parse.urlencode(fields)
            url = f"{self.base_url}{path}?{query}&signature={sign(self._secret, query)}"
            return urllib.request.Request(url, headers={"X-MBX-APIKEY": self._key})

        try:
            return self._fetch(make, attempts=3)
        except urllib.error.HTTPError as exc:
            try:
                msg = json.load(exc).get("msg", "")
            except (ValueError, AttributeError):
                msg = ""
            raise AccountError(f"a Binance recusou ({exc.code}): {msg or exc.reason}") from None


def parse_positions(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Quantidade com sinal por ativo (vendido < 0). No modo hedge, soma os dois lados."""
    out: dict[str, float] = {}
    for r in rows:
        amt = float(r["positionAmt"])
        if amt:
            out[r["symbol"]] = out.get(r["symbol"], 0.0) + amt
    return {s: q for s, q in out.items() if q}


def fetch_positions(account: SignedRest) -> dict[str, float]:
    return parse_positions(account.signed_get("/fapi/v3/positionRisk"))


@dataclass(frozen=True)
class PositionDetail:
    """Uma posição aberta na conta, como a Binance mostra no app."""

    side: str  # BOTH (modo de uma posição) ou LONG/SHORT (modo hedge)
    qty: float  # com sinal (vendido < 0)
    entry_price: float
    break_even_price: float
    mark_price: float
    unrealized_pnl: float
    liquidation_price: float
    notional: float


def parse_position_details(rows: list[dict[str, Any]]) -> list[PositionDetail]:
    def f(r: dict[str, Any], key: str) -> float:
        return float(r.get(key) or 0.0)

    return [
        PositionDetail(r.get("positionSide", "BOTH"), f(r, "positionAmt"), f(r, "entryPrice"),
                       f(r, "breakEvenPrice"), f(r, "markPrice"), f(r, "unRealizedProfit"),
                       f(r, "liquidationPrice"), f(r, "notional"))
        for r in rows
        if f(r, "positionAmt")
    ]  # fmt: skip


def fetch_position_details(account: SignedRest, symbol: str) -> list[PositionDetail]:
    return parse_position_details(account.signed_get("/fapi/v3/positionRisk", {"symbol": symbol}))


@dataclass(frozen=True)
class FundingNow:
    rate: float  # taxa da próxima cobrança, por intervalo (positiva: comprado paga vendido)
    next_ms: int
    mark_price: float


def fetch_funding_now(rest: Getter, symbol: str) -> FundingNow:
    r = rest.get("/fapi/v1/premiumIndex", {"symbol": symbol})
    return FundingNow(float(r["lastFundingRate"]), int(r["nextFundingTime"]), float(r["markPrice"]))


def fetch_funding_intervals(rest: Getter) -> dict[str, int]:
    """Horas entre cobranças, só dos pares fora do padrão de 8 h."""
    return {r["symbol"]: int(r["fundingIntervalHours"]) for r in rest.get("/fapi/v1/fundingInfo")
            if r.get("fundingIntervalHours")}  # fmt: skip


def fetch_equity(account: SignedRest) -> float:
    """Patrimônio da conta de futuros em USDT (saldo + resultado aberto)."""
    return float(account.signed_get("/fapi/v3/account")["totalMarginBalance"])


def fetch_prices(rest: Getter) -> dict[str, float]:
    return {t["symbol"]: float(t["price"]) for t in rest.get("/fapi/v2/ticker/price")}


@dataclass(frozen=True)
class Market:
    """O que a corretora diz agora: o que pode ser negociado e as regras de ordem."""

    specs: dict[str, SymbolSpec]  # perpétuos em negociação
    tradable: frozenset[str]  # USDT, em negociação e sem retirada marcada


def parse_market(info: dict[str, Any]) -> Market:
    tradable = frozenset(
        s["symbol"]
        for s in info["symbols"]
        if s.get("contractType") == "PERPETUAL"
        and s.get("status") == "TRADING"
        and s.get("quoteAsset") == "USDT"
        and int(s.get("deliveryDate", NO_DELIVERY_MS)) >= NO_DELIVERY_MS
        and is_tradable_usdt_perp(s["symbol"])
    )
    return Market(parse_exchange_info(info), tradable)


def fetch_market(rest: Getter) -> Market:
    return parse_market(rest.get("/fapi/v1/exchangeInfo"))


def server_time_ms(rest: Getter) -> int:
    """Relógio da Binance. O serverTime do exchangeInfo vem de cache e pode estar horas atrás."""
    return int(rest.get("/fapi/v1/time")["serverTime"])


def top_by_volume(tickers: list[dict[str, Any]], allowed: frozenset[str], n: int) -> list[str]:
    """Os `n` de maior volume financeiro em 24 h entre os permitidos."""
    vols = [(float(t["quoteVolume"]), t["symbol"]) for t in tickers if t["symbol"] in allowed]
    return [s for _, s in sorted(vols, reverse=True)[:n]]


def fetch_klines(rest: Getter, symbol: str, start_ms: int, end_ms: int) -> pl.DataFrame:
    """Barras de 1 h com abertura em [start_ms, end_ms].

    Pede só as horas que faltam: o peso na Binance cresce com o `limit` (1 até 99 barras,
    10 acima de 1.000), e a coleta com cache pede poucas horas por ativo.
    """
    rows: list[list[Any]] = []
    cursor = start_ms
    while cursor <= end_ms:
        limit = min(KLINES_PER_CALL, (end_ms - cursor) // HOUR_MS + 1)
        page = rest.get(
            "/fapi/v1/klines",
            {"symbol": symbol, "interval": "1h", "startTime": cursor, "endTime": end_ms,
             "limit": limit},
        )  # fmt: skip
        rows += page
        if len(page) < limit:
            break
        cursor = int(page[-1][0]) + HOUR_MS
    frame = pl.DataFrame(
        {
            "open_time": [int(r[0]) for r in rows],
            "open": [float(r[1]) for r in rows],
            "close": [float(r[4]) for r in rows],
            "quote_volume": [float(r[7]) for r in rows],
            "taker_buy_quote_volume": [float(r[10]) for r in rows],
            "close_time": [int(r[6]) for r in rows],
        },
        schema=KLINE_SCHEMA,
    )
    return frame.unique("open_time", keep="last").sort("open_time")


def fetch_funding(rest: Getter, symbol: str, start_ms: int, end_ms: int) -> pl.DataFrame:
    """Cobranças de funding em [start_ms, end_ms]: colunas `time` (ms) e `rate`."""
    rows: list[dict[str, Any]] = []
    cursor = start_ms
    while cursor <= end_ms:
        page = rest.get(
            "/fapi/v1/fundingRate",
            {"symbol": symbol, "startTime": cursor, "endTime": end_ms, "limit": FUNDING_PER_CALL},
        )
        rows += page
        if len(page) < FUNDING_PER_CALL:
            break
        cursor = int(page[-1]["fundingTime"]) + 1
    frame = pl.DataFrame(
        {"time": [int(r["fundingTime"]) for r in rows],
         "rate": [float(r["fundingRate"]) for r in rows]},
        schema=FUNDING_SCHEMA,
    )  # fmt: skip
    return frame.unique("time", keep="last").sort("time")


def close_open_bar(klines: pl.DataFrame, now_ms: int) -> pl.DataFrame:
    """Na barra que ainda não fechou, só a abertura é conhecida."""
    still_open = pl.col("close_time") >= now_ms
    return klines.with_columns(
        pl.when(still_open).then(None).otherwise(pl.col(c)).alias(c)
        for c in ("close", "quote_volume", "taker_buy_quote_volume")
    )
