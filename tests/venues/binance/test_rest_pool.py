"""Cliente REST com conexões reaproveitadas, contra um servidor HTTP local (sem rede)."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from neural_finance.venues.binance.live import AccountError, Rest, SignedRest


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # mantém a conexão aberta entre pedidos

    def do_GET(self) -> None:  # noqa: N802 - nome da base
        srv: Local = self.server  # type: ignore[assignment]
        srv.seen.append((self.client_address[1], self.path, dict(self.headers)))
        code, body, extra, drop = srv.script.pop(0) if srv.script else (200, {"ok": 1}, {}, False)
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-MBX-USED-WEIGHT-1M", "7")
        for k, v in extra.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)
        self.close_connection = drop  # fecha sem avisar: o cliente acha que ainda vale

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass


class Local(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.seen: list[tuple[int, str, dict[str, str]]] = []
        self.script: list[tuple[int, dict, dict[str, str], bool]] = []

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"


@pytest.fixture
def server() -> Iterator[Local]:
    srv = Local()
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


def test_connection_is_reused(server):
    rest = Rest(server.url)
    assert [rest.get("/a"), rest.get("/b"), rest.get("/c")] == [{"ok": 1}] * 3
    assert len({port for port, *_ in server.seen}) == 1  # uma conexão só
    assert rest.used_weight == 7


def test_dropped_idle_connection_is_replaced_without_error(server):
    rest = Rest(server.url)
    server.script = [(200, {"ok": 1}, {}, True)]  # responde e fecha a conexão
    rest.get("/a")
    assert rest.get("/b") == {"ok": 1}
    assert len({port for port, *_ in server.seen}) == 2


def test_client_errors_keep_their_code_and_body(server):
    rest = Rest(server.url)
    server.script = [(400, {"code": -1121, "msg": "Invalid symbol."}, {}, False)]
    with pytest.raises(urllib.error.HTTPError) as err:
        rest.get("/fapi/v1/klines", {"symbol": "XUSDT"})
    assert err.value.code == 400 and json.load(err.value)["msg"] == "Invalid symbol."
    assert rest.get("/depois") == {"ok": 1}  # a conexão segue boa


def test_rate_limit_waits_and_tries_again(server):
    rest = Rest(server.url)
    server.script = [(429, {}, {"Retry-After": "0"}, False), (200, {"ok": 2}, {}, False)]
    assert rest.get("/x") == {"ok": 2} and len(server.seen) == 2


def test_signed_call_sends_the_key_only_in_the_header(server):
    account = SignedRest(server.url, "minha-chave", "meu-segredo")
    account.signed_get("/fapi/v2/account", {"a": 1})
    _, path, headers = server.seen[-1]
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(path).query)
    assert {k.lower(): v for k, v in headers.items()}["x-mbx-apikey"] == "minha-chave"
    assert "signature" in query and "minha-chave" not in path and "meu-segredo" not in path

    server.script = [(401, {"code": -2015, "msg": "Invalid API-key."}, {}, False)]
    with pytest.raises(AccountError, match="401"):
        account.signed_get("/fapi/v2/account")


def test_network_failure_is_a_url_error():
    rest = Rest("http://127.0.0.1:9", timeout=2)  # porta sem ninguém
    with pytest.raises(urllib.error.URLError):
        rest._fetch(lambda: urllib.request.Request(rest.base_url + "/x"), attempts=1)
