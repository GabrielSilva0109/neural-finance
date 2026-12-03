"""Ordens: do alvo à posição da conta, e as chamadas assinadas da conta."""

from __future__ import annotations

import urllib.request
from decimal import Decimal

import pytest

from neural_finance.config import read_env
from neural_finance.live.orders import min_capital, plan_orders
from neural_finance.venues.binance.live import SignedRest, parse_positions, sign
from neural_finance.venues.binance.symbols import SymbolSpec


def spec(symbol: str, step: str = "1", min_notional: str = "5") -> SymbolSpec:
    lot = Decimal(step)
    return SymbolSpec(symbol, Decimal("0.0001"), lot, lot, Decimal(min_notional))


SPECS = {s: spec(s) for s in ("AUSDT", "BUSDT", "CUSDT", "DUSDT", "EUSDT")}
PRICES = {s: 1.0 for s in SPECS}


def by_symbol(lines):
    return {x.symbol: x for x in lines}


def test_without_account_the_order_is_the_whole_target():
    lines = by_symbol(plan_orders({"AUSDT": 0.02, "BUSDT": -0.02, "CUSDT": 0.001}, 1000,
                                  PRICES, SPECS))  # fmt: skip
    assert (lines["AUSDT"].status, lines["AUSDT"].order_qty) == ("comprar", 20)
    assert (lines["BUSDT"].status, lines["BUSDT"].order_qty) == ("vender", -20)
    assert lines["CUSDT"].status == "abaixo do mínimo"  # 1 USDT < 5
    assert lines["AUSDT"].position_qty is None


def test_with_account_only_the_difference_is_left():
    target = {"AUSDT": 0.02, "BUSDT": -0.02, "CUSDT": 0.02, "DUSDT": 0.02}
    positions = {"AUSDT": 20.0, "BUSDT": -8.0, "CUSDT": 40.0, "DUSDT": -10.0, "EUSDT": 7.0}
    lines = by_symbol(plan_orders(target, 1000, PRICES, SPECS, positions))
    assert lines["AUSDT"].status == "ok" and lines["AUSDT"].order_qty == 0
    assert (lines["BUSDT"].status, lines["BUSDT"].order_qty) == ("vender", -12)
    assert (lines["CUSDT"].status, lines["CUSDT"].order_qty) == ("reduzir", -20)
    assert (lines["DUSDT"].status, lines["DUSDT"].order_qty) == ("comprar", 30)  # vira de lado
    assert (lines["EUSDT"].status, lines["EUSDT"].order_qty) == ("fechar", -7)  # fora do alvo


def test_small_difference_counts_as_done():
    lines = by_symbol(plan_orders({"AUSDT": 0.02}, 1000, PRICES, SPECS, {"AUSDT": 17.0}))
    assert lines["AUSDT"].status == "ok"  # faltam 3 USDT, abaixo da ordem mínima


def test_symbol_missing_where_you_execute():
    lines = by_symbol(plan_orders({"ZUSDT": 0.02, "AUSDT": 0.02}, 1000, PRICES, SPECS, {}))
    assert lines["ZUSDT"].status == "sem par"
    assert [x.symbol for x in plan_orders({"ZUSDT": 0.02, "AUSDT": 0.02}, 1000, PRICES,
                                          SPECS, {})] == ["AUSDT", "ZUSDT"]  # fmt: skip


def test_quantity_respects_lot_step():
    specs = {"AUSDT": spec("AUSDT", step="0.1")}
    line = plan_orders({"AUSDT": -0.0123}, 1000, {"AUSDT": 3.0}, specs)[0]
    assert line.target_qty == pytest.approx(-4.1)  # 12.3 / 3 = 4.1, para baixo no passo 0.1


def test_min_capital():
    specs = {"AUSDT": spec("AUSDT", min_notional="5"), "BUSDT": spec("BUSDT", min_notional="100")}
    assert min_capital({"AUSDT": 0.01, "BUSDT": -0.05}, specs) == pytest.approx(2100)


def test_signature_matches_binance_documentation():
    secret = "NhqPtmdSJYdKjVHjA7PZj4Mge3R5YNiP1e3UZjInClVN65XAbvqqM6A7H5fATj0j"
    query = ("symbol=LTCBTC&side=BUY&type=LIMIT&timeInForce=GTC&quantity=1&price=0.1"
             "&recvWindow=5000&timestamp=1499827319559")  # fmt: skip
    assert sign(secret, query) == "c8db56825ae71d6d79447849e617115f4a920fa2acdcab2b053c4b2838bd6b71"


def test_signed_request_keeps_secrets_out_of_the_url(monkeypatch):
    seen: list[urllib.request.Request] = []

    class Resp:
        headers: dict = {}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, *a):
            return b"[]"

    def fake_urlopen(req, timeout):
        seen.append(req)
        return Resp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    acct = SignedRest("https://demo", "MINHA-CHAVE", "MEU-SEGREDO")
    assert acct.signed_get("/fapi/v3/positionRisk") == []
    url = seen[0].full_url
    assert "MEU-SEGREDO" not in url and "MINHA-CHAVE" not in url
    assert "timestamp=" in url and "&signature=" in url
    assert seen[0].get_header("X-mbx-apikey") == "MINHA-CHAVE"


def test_positions_sum_both_sides_in_hedge_mode():
    rows = [{"symbol": "AUSDT", "positionAmt": "3", "positionSide": "LONG"},
            {"symbol": "AUSDT", "positionAmt": "-1", "positionSide": "SHORT"},
            {"symbol": "BUSDT", "positionAmt": "-2.5", "positionSide": "BOTH"},
            {"symbol": "CUSDT", "positionAmt": "0", "positionSide": "BOTH"}]  # fmt: skip
    assert parse_positions(rows) == {"AUSDT": 2.0, "BUSDT": -2.5}


def test_read_env(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("# comentário\nexport CHAVE_A = 'abc'\nCHAVE_B=\nOUTRA=x=y\n", encoding="utf-8")
    monkeypatch.delenv("CHAVE_A", raising=False)
    assert read_env("CHAVE_A", env) == "abc"
    assert read_env("CHAVE_B", env) is None
    assert read_env("OUTRA", env) == "x=y"
    assert read_env("NAO_EXISTE", env) is None
    monkeypatch.setenv("CHAVE_A", "do-ambiente")
    assert read_env("CHAVE_A", env) == "do-ambiente"
