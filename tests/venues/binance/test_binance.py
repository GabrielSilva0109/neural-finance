import hashlib
import json
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import polars as pl
import pytest

from neural_finance.venues.binance.config import load_crypto_config
from neural_finance.venues.binance.history import (
    HistoryFile,
    csv_to_frame,
    files_for,
    verify_checksum,
)
from neural_finance.venues.binance.recorder import StreamRecorder, find_gaps
from neural_finance.venues.binance.stream import combined_url, connection_urls, parse_message
from neural_finance.venues.binance.symbols import parse_exchange_info

# Recorte real do exchangeInfo (BTCUSDT, 03/12/2026).
INFO = {
    "symbols": [
        {
            "symbol": "BTCUSDT",
            "contractType": "PERPETUAL",
            "status": "TRADING",
            "filters": [
                {"filterType": "PRICE_FILTER", "tickSize": "0.10"},
                {"filterType": "LOT_SIZE", "stepSize": "0.001", "minQty": "0.001"},
                {"filterType": "MIN_NOTIONAL", "notional": "50"},
            ],
        },
        {"symbol": "BTCUSDT_261225", "contractType": "CURRENT_QUARTER", "status": "TRADING"},
    ]
}

AGG = {
    "stream": "btcusdt@aggTrade",
    "data": {"e": "aggTrade", "E": 1793491200100, "s": "BTCUSDT", "a": 5, "p": "77522.60",
             "q": "0.010", "f": 10, "l": 11, "T": 1793491200099, "m": True},
}  # fmt: skip
MARK = {
    "stream": "btcusdt@markPrice@1s",
    "data": {"e": "markPriceUpdate", "E": 1793491201000, "s": "BTCUSDT", "p": "77520.1",
             "i": "77518.9", "P": "77519", "r": "0.00010000", "T": 1793520000000},
}  # fmt: skip


def test_specs_only_perpetuals_and_rounding():
    specs = parse_exchange_info(INFO)
    assert list(specs) == ["BTCUSDT"]
    btc = specs["BTCUSDT"]
    assert btc.round_price(77522.649) == Decimal("77522.60")
    assert btc.floor_qty(0.0019) == Decimal("0.001")
    assert not btc.is_valid_order(77500, Decimal("0.0007"))  # abaixo do lote mínimo


def test_min_notional():
    btc = parse_exchange_info(INFO)["BTCUSDT"]
    assert btc.is_valid_order(60000, "0.001")  # 60 USDT
    assert not btc.is_valid_order(40000, "0.001")  # 40 USDT < 50


def test_combined_url():
    url = combined_url("wss://x", ["BTCUSDT"], ["aggTrade", "markPrice@1s"])
    assert url == "wss://x/stream?streams=btcusdt@aggTrade/btcusdt@markPrice@1s"


def test_trades_and_book_use_separate_endpoints():
    urls = connection_urls("wss://x", ["BTCUSDT"])
    assert urls["market"] == "wss://x/market/stream?streams=btcusdt@aggTrade/btcusdt@markPrice@1s"
    assert urls["public"] == "wss://x/public/stream?streams=btcusdt@bookTicker"


def test_parse_messages_keep_prices_as_text():
    kind, row = parse_message(json.dumps(AGG))
    assert kind == "aggTrade" and row["price"] == "77522.60" and row["buyer_maker"] is True
    kind, row = parse_message(json.dumps(MARK))
    assert kind == "markPrice" and row["funding_rate"] == "0.00010000"


def test_recorder_writes_by_symbol_kind_and_utc_day(tmp_path):
    rec = StreamRecorder(tmp_path)
    for msg in (AGG, MARK):
        rec.add(*parse_message(json.dumps(msg)), recv_ms=1793491201500)
    paths = rec.flush()
    assert {p.parent.parent.name for p in paths} == {"aggTrade", "markPrice"}
    assert all(p.parent.name == "date=2026-11-01" for p in paths)
    df = pl.read_parquet(next(p for p in paths if "aggTrade" in str(p)))
    assert df["agg_id"].to_list() == [5] and df["recv_ms"].to_list() == [1793491201500]


def test_find_gaps_full_utc_day():
    day = date(2026, 11, 1)
    start = datetime(2026, 11, 1, tzinfo=UTC)
    ms = [int((start + timedelta(seconds=s)).timestamp() * 1000) for s in (5, 10, 100)]
    gaps = find_gaps(ms, day, timedelta(seconds=10), now=start + timedelta(seconds=105))
    # 0→5 e 5→10 cabem no limite; 10→100 é buraco; 100→105 (agora) também cabe.
    assert len(gaps) == 1
    assert gaps[0] == (start + timedelta(seconds=10), start + timedelta(seconds=100))


def test_history_urls_match_binance_layout():
    base = "https://data.binance.vision/data/futures/um"
    k = HistoryFile("klines_1m", "BTCUSDT", "2026-11-01")
    assert k.url(base) == f"{base}/daily/klines/BTCUSDT/1m/BTCUSDT-1m-2026-11-01.zip"
    f = files_for("fundingRate", "BTCUSDT", date(2026, 10, 30), date(2026, 11, 2))
    assert [x.period for x in f] == ["2026-10", "2026-11"]
    assert f[0].url(base) == f"{base}/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-2026-10.zip"
    assert len(files_for("aggTrades", "ETHUSDT", date(2026, 11, 1), date(2026, 11, 3))) == 3


@pytest.mark.parametrize("header", [True, False])
def test_csv_with_or_without_header(header):
    body = "3136424117,2254.54,0.98,8921717928,8921717928,1793491200015,false\n"
    head = "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker\n"
    df = csv_to_frame("aggTrades", ((head if header else "") + body).encode())
    assert df.height == 1 and df["transact_time"][0] == 1793491200015


def test_checksum():
    data = b"abc"
    digest = hashlib.sha256(data).hexdigest()
    assert verify_checksum(data, f"{digest}  arquivo.zip\n")
    assert not verify_checksum(b"abd", f"{digest}  arquivo.zip")


def test_crypto_config_loads():
    cfg = load_crypto_config()
    assert "BTCUSDT" in cfg.symbols and cfg.root.parts[-2:] == ("binance", "um")
