"""Do peso-alvo da carteira às ordens: quanto falta executar em cada ativo.

O alvo vem das decisões oficiais (soma das estratégias, ver net_weights). A posição vem da
conta onde você executa (o demo, por enquanto); sem conta, supõe carteira vazia. Só
calcula: quem manda a ordem é você.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from neural_finance.venues.binance.symbols import SymbolSpec

# situações, na ordem em que aparecem
ACTIONS = ("comprar", "vender", "reduzir", "fechar")
STATUS_ORDER = {s: i for i, s in enumerate(
    (*ACTIONS, "abaixo do mínimo", "ok", "sem par")
)}  # fmt: skip


@dataclass(frozen=True)
class OrderLine:
    symbol: str
    weight: float  # peso-alvo, fração do capital (vendido < 0)
    target_usdt: float
    target_qty: float  # com sinal, arredondada ao lote
    position_qty: float | None  # com sinal; None = sem conta conectada
    order_qty: float  # o que falta executar, com sinal (comprar > 0)
    price: float
    status: str

    @property
    def order_usdt(self) -> float:
        return self.order_qty * self.price


def _floor(spec: SymbolSpec, qty: float) -> float:
    return math.copysign(float(spec.floor_qty(abs(qty))), qty) if qty else 0.0


def plan_line(
    symbol: str, weight: float, capital: float, price: float | None,
    spec: SymbolSpec | None, position: float | None,
) -> OrderLine:  # fmt: skip
    held = position or 0.0
    if spec is None or price is None or not math.isfinite(price) or price <= 0:
        return OrderLine(symbol, weight, weight * capital, math.nan, position, math.nan,
                         math.nan, "sem par")  # fmt: skip
    target = _floor(spec, weight * capital / price)
    order = _floor(spec, target - held)
    minimum = float(spec.min_notional)
    if weight == 0:
        # sair de tudo: ordem só de redução, que a Binance aceita abaixo do mínimo
        status, order = ("fechar", -held) if held else ("ok", 0.0)
    elif abs(order * price) < minimum or order == 0:
        status = "ok" if held else "abaixo do mínimo"
        if not held:
            order = target  # mostra o que seria, mesmo sem dar para executar
    elif held and math.copysign(1, order) != math.copysign(1, held) and abs(order) <= abs(held):
        status = "reduzir"  # diminui a posição sem virar de lado
    else:
        status = "comprar" if order > 0 else "vender"
    return OrderLine(symbol, weight, weight * capital, target, position, order, price, status)


def plan_orders(
    target: dict[str, float],
    capital: float,
    prices: dict[str, float],
    specs: dict[str, SymbolSpec],
    positions: dict[str, float] | None = None,
) -> list[OrderLine]:
    """Uma linha por ativo com alvo ou com posição aberta. As ações vêm primeiro."""
    symbols = {s for s, w in target.items() if w} | set(positions or {})
    lines = [
        plan_line(s, target.get(s, 0.0), capital, prices.get(s), specs.get(s),
                  None if positions is None else positions.get(s, 0.0))
        for s in symbols
    ]  # fmt: skip
    return sorted(lines, key=lambda x: (STATUS_ORDER[x.status], -abs(x.target_usdt), x.symbol))


def min_capital(target: dict[str, float], specs: dict[str, SymbolSpec], margin: float = 1.05):
    """Capital para todas as posições-alvo passarem do valor mínimo de ordem."""
    needs = [float(specs[s].min_notional) / abs(w) for s, w in target.items() if w and s in specs]
    return max(needs, default=0.0) * margin
