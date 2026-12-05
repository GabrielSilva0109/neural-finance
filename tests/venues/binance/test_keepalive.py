"""Download com conexão reaproveitada: KeepAliveGet e o `get` do download()."""

import hashlib
import http.server
import io
import threading
import urllib.error
import zipfile

import pytest

from neural_finance.venues.binance.history import HistoryFile, KeepAliveGet, download

METRICS_CSV = (
    "create_time,symbol,sum_open_interest,sum_open_interest_value,"
    "count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,"
    "count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
    "2023-03-20 00:05:00,SOLUSDT,100.5,2500.0,1.2,1.1,1.5,0.9\n"
)


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self):
        super().setup()
        self.server.connections += 1

    def do_GET(self):  # noqa: N802
        status, body = 200, b"ola " + self.path.encode()
        if self.path.startswith("/ausente"):
            status, body = 404, b"nao existe"
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        if self.path.startswith("/fecha-avisando"):
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        if self.path.startswith(("/fecha-calado", "/fecha-avisando")):
            self.close_connection = True  # no calado, sem avisar o cliente

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.connections = 0
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv, f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()
    srv.server_close()


def test_reuses_one_connection_for_many_requests(server):
    srv, base = server
    get = KeepAliveGet()
    assert [get(f"{base}/a{i}", 5) for i in range(5)] == [f"ola /a{i}".encode() for i in range(5)]
    assert srv.connections == 1


def test_404_raises_http_error_and_keeps_the_connection(server):
    srv, base = server
    get = KeepAliveGet()
    get(f"{base}/ok", 5)
    with pytest.raises(urllib.error.HTTPError) as err:
        get(f"{base}/ausente", 5)
    assert err.value.code == 404
    assert get(f"{base}/depois", 5) == b"ola /depois"
    assert srv.connections == 1


@pytest.mark.parametrize("path", ["/fecha-avisando", "/fecha-calado"])
def test_reconnects_when_the_server_closes_the_connection(server, path):
    srv, base = server
    get = KeepAliveGet()
    assert get(base + path, 5) == b"ola " + path.encode()
    assert get(f"{base}/seguinte", 5) == b"ola /seguinte"  # abre outra, sem erro
    assert srv.connections == 2


def test_each_thread_has_its_own_connection(server):
    srv, base = server
    get = KeepAliveGet()
    start = threading.Barrier(3)
    out: list[bytes] = []

    def work(i: int) -> None:
        start.wait()  # as 3 threads vivem ao mesmo tempo
        out.extend(get(f"{base}/t{i}-{k}", 5) for k in range(2))

    threads = [threading.Thread(target=work, args=(i,)) for i in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(out) == 6
    assert srv.connections == 3


def test_unreachable_server_fails_after_the_attempts(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    with pytest.raises(OSError):
        KeepAliveGet()("http://127.0.0.1:9/x", 1, attempts=2)


def test_download_accepts_a_custom_get(tmp_path):
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as z:
        z.writestr("SOLUSDT-metrics-2023-03-20.csv", METRICS_CSV)
    payload = zbuf.getvalue()
    checksum = hashlib.sha256(payload).hexdigest() + "  SOLUSDT-metrics-2023-03-20.zip"
    calls = []

    def fake_get(url: str, timeout: float) -> bytes:
        calls.append(url)
        if url.endswith(".CHECKSUM"):
            return checksum.encode()
        return payload

    f = HistoryFile("metrics", "SOLUSDT", "2023-03-20")
    assert download(f, "https://exemplo/um", tmp_path, get=fake_get) == "ok"
    assert calls[0].endswith("SOLUSDT-metrics-2023-03-20.zip")
    assert calls[1].endswith(".zip.CHECKSUM")
    assert f.target(tmp_path).exists()
    assert download(f, "https://exemplo/um", tmp_path, get=fake_get) == "existe"
    assert len(calls) == 2  # o segundo não baixou nada


def test_download_with_custom_get_reports_missing_file(tmp_path):
    def missing(url: str, timeout: float) -> bytes:
        raise urllib.error.HTTPError(url, 404, "Not Found", None, None)  # type: ignore[arg-type]

    f = HistoryFile("metrics", "SOLUSDT", "2020-01-01")
    assert download(f, "https://exemplo/um", tmp_path, get=missing) == "ausente"
    assert not f.target(tmp_path).exists()
