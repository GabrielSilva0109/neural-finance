"""Especificação do mini-índice (WIN), códigos de contrato e regra de vencimento."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta

from neural_finance.market.calendar import NO_CLOSURES, add_trading_days, is_trading_day

MONTH_CODES: dict[int, str] = {2: "G", 4: "J", 6: "M", 8: "Q", 10: "V", 12: "Z"}
_CODE_MONTHS = {letter: month for month, letter in MONTH_CODES.items()}
_CODE_RE = re.compile(r"^([A-Z]{3})([GJMQVZ])(\d{2})$")
_WEDNESDAY = 2


@dataclass(frozen=True)
class ContractSpec:
    root: str
    tick_size: float  # pontos
    point_value: float  # R$ por ponto, por contrato

    @property
    def tick_value(self) -> float:
        """R$ por tick, por contrato."""
        return self.tick_size * self.point_value


WIN = ContractSpec(root="WIN", tick_size=5.0, point_value=0.20)


def contract_code(year: int, month: int, root: str = WIN.root) -> str:
    """Ex.: (2026, 12) -> 'WINZ26'."""
    if month not in MONTH_CODES:
        raise ValueError(f"{root} só vence em meses pares (pedido: {month})")
    return f"{root}{MONTH_CODES[month]}{year % 100:02d}"


def parse_contract_code(code: str) -> tuple[str, int, int]:
    """Ex.: 'WINZ26' -> ('WIN', 2026, 12)."""
    match = _CODE_RE.match(code)
    if match is None:
        raise ValueError(f"código de contrato inválido: {code!r}")
    root, letter, yy = match.groups()
    return root, 2000 + int(yy), _CODE_MONTHS[letter]


def expiration_date(
    year: int, month: int, extra_closures: frozenset[date] = NO_CLOSURES
) -> date:
    """Quarta-feira mais próxima do dia 15; se não houver pregão nela, o pregão seguinte."""
    if month not in MONTH_CODES:
        raise ValueError(f"vencimento só em meses pares (pedido: {month})")
    fifteenth = date(year, month, 15)
    offset = (_WEDNESDAY - fifteenth.weekday()) % 7  # 0..6 dias até a próxima quarta
    if offset > 3:  # a quarta anterior está mais perto (não há empate: semana tem 7 dias)
        offset -= 7
    expiry = fifteenth + timedelta(days=offset)
    while not is_trading_day(expiry, extra_closures):
        expiry += timedelta(days=1)
    return expiry


def _next_series(year: int, month: int) -> tuple[int, int]:
    return (year + 1, 2) if month == 12 else (year, month + 2)


def front_contract(d: date, extra_closures: frozenset[date] = NO_CLOSURES) -> tuple[int, int]:
    """(ano, mês) do contrato mais curto que ainda negocia em `d`."""
    year, month = d.year, d.month + d.month % 2
    if d > expiration_date(year, month, extra_closures):
        year, month = _next_series(year, month)
    return year, month


def active_contract(
    d: date, roll_days_before: int = 0, extra_closures: frozenset[date] = NO_CLOSURES
) -> str:
    """Contrato que a série contínua usa em `d`.

    Troca para a série seguinte `roll_days_before` pregões antes do vencimento
    (0 = só depois do vencimento). O valor certo sai do volume real, na fase 0.
    """
    year, month = front_contract(d, extra_closures)
    if roll_days_before > 0:
        roll_day = add_trading_days(
            expiration_date(year, month, extra_closures), -roll_days_before, extra_closures
        )
        if d >= roll_day:
            year, month = _next_series(year, month)
    return contract_code(year, month)
