"""Calendário de pregões da B3.

A regra vale a partir de 2022, quando a B3 passou a abrir nos feriados de São Paulo
(25/jan e 9/jul). O 20/nov virou feriado nacional em 2024 e fecha a bolsa desde então.
Fechamentos extraordinários entram por `extra_closures`. Confira o calendário oficial
da B3 todo ano: o dado de ticks é a fonte final de quais dias tiveram pregão.
"""

from __future__ import annotations

from datetime import date, timedelta
from functools import cache

FIRST_SUPPORTED_YEAR = 2022
NO_CLOSURES: frozenset[date] = frozenset()


def easter_sunday(year: int) -> date:
    """Domingo de Páscoa (algoritmo gregoriano de Meeus/Jones/Butcher)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    month, day = divmod(h + l_ - 7 * m + 114, 31)
    return date(year, month, day + 1)


@cache
def b3_holidays(year: int) -> frozenset[date]:
    """Dias úteis (seg-sex) sem pregão na B3. Quarta de Cinzas tem pregão (abre mais tarde)."""
    if year < FIRST_SUPPORTED_YEAR:
        raise ValueError(f"calendário só cobre {FIRST_SUPPORTED_YEAR} em diante (pedido: {year})")
    easter = easter_sunday(year)
    days = {
        date(year, 1, 1),
        easter - timedelta(days=48),  # segunda de Carnaval
        easter - timedelta(days=47),  # terça de Carnaval
        easter - timedelta(days=2),  # Sexta-feira Santa
        date(year, 4, 21),
        date(year, 5, 1),
        easter + timedelta(days=60),  # Corpus Christi
        date(year, 9, 7),
        date(year, 10, 12),
        date(year, 11, 2),
        date(year, 11, 15),
        date(year, 12, 24),
        date(year, 12, 25),
        date(year, 12, 31),
    }
    if year >= 2024:
        days.add(date(year, 11, 20))
    return frozenset(days)


def is_trading_day(d: date, extra_closures: frozenset[date] = NO_CLOSURES) -> bool:
    if d.weekday() >= 5:
        return False
    return d not in b3_holidays(d.year) and d not in extra_closures


def add_trading_days(d: date, n: int, extra_closures: frozenset[date] = NO_CLOSURES) -> date:
    """Anda `n` pregões a partir de `d` (negativo volta). `d` não precisa ser pregão."""
    step = timedelta(days=1 if n >= 0 else -1)
    remaining = abs(n)
    current = d
    while remaining:
        current += step
        if is_trading_day(current, extra_closures):
            remaining -= 1
    return current
