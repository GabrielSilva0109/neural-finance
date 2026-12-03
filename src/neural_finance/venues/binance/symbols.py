"""Regras de cada par (tick, lote, valor mínimo), lidas do exchangeInfo da Binance."""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from decimal import ROUND_DOWN, Decimal
from typing import Any


@dataclass(frozen=True)
class SymbolSpec:
    symbol: str
    tick_size: Decimal  # menor variação de preço
    step_size: Decimal  # menor variação de quantidade
    min_qty: Decimal
    min_notional: Decimal  # valor mínimo da ordem, em USDT

    def round_price(self, price: float | Decimal) -> Decimal:
        """Arredonda para o tick mais próximo."""
        ticks = (Decimal(str(price)) / self.tick_size).quantize(Decimal(1))
        return ticks * self.tick_size

    def floor_qty(self, qty: float | Decimal) -> Decimal:
        """Arredonda a quantidade para baixo no passo do lote (nunca passa do pedido)."""
        steps = (Decimal(str(qty)) / self.step_size).to_integral_value(ROUND_DOWN)
        return steps * self.step_size

    def is_valid_order(self, price: float | Decimal, qty: float | Decimal) -> bool:
        q = Decimal(str(qty))
        return q >= self.min_qty and Decimal(str(price)) * q >= self.min_notional


def parse_exchange_info(info: dict[str, Any]) -> dict[str, SymbolSpec]:
    """Só perpétuos em negociação."""
    specs = {}
    for s in info["symbols"]:
        if s.get("contractType") != "PERPETUAL" or s.get("status") != "TRADING":
            continue
        f = {flt["filterType"]: flt for flt in s["filters"]}
        specs[s["symbol"]] = SymbolSpec(
            symbol=s["symbol"],
            tick_size=Decimal(f["PRICE_FILTER"]["tickSize"]),
            step_size=Decimal(f["LOT_SIZE"]["stepSize"]),
            min_qty=Decimal(f["LOT_SIZE"]["minQty"]),
            min_notional=Decimal(f["MIN_NOTIONAL"]["notional"]),
        )
    return specs


def fetch_specs(rest_url: str, timeout: float = 15) -> dict[str, SymbolSpec]:
    with urllib.request.urlopen(f"{rest_url}/fapi/v1/exchangeInfo", timeout=timeout) as resp:
        return parse_exchange_info(json.load(resp))
