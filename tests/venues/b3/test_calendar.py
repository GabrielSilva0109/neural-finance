from datetime import date

import pytest

from neural_finance.venues.b3.calendar import add_trading_days, easter_sunday, is_trading_day


@pytest.mark.parametrize(
    ("year", "expected"),
    [(2024, date(2024, 3, 31)), (2025, date(2025, 4, 20)), (2026, date(2026, 4, 5))],
)
def test_easter(year, expected):
    assert easter_sunday(year) == expected


@pytest.mark.parametrize(
    "closed",
    [
        date(2025, 3, 3),  # segunda de Carnaval
        date(2025, 3, 4),  # terça de Carnaval
        date(2025, 4, 18),  # Sexta-feira Santa
        date(2025, 6, 19),  # Corpus Christi
        date(2024, 11, 20),  # Consciência Negra, nacional desde 2024
        date(2025, 12, 24),
        date(2025, 12, 31),
        date(2025, 11, 29),  # sábado
    ],
)
def test_closed_days(closed):
    assert not is_trading_day(closed)


@pytest.mark.parametrize(
    "open_day",
    [
        date(2025, 3, 5),  # Quarta de Cinzas: abre mais tarde, mas abre
        date(2024, 1, 25),  # aniversário de SP: B3 abre desde 2022
        date(2023, 11, 20),  # antes de virar feriado nacional
    ],
)
def test_open_days(open_day):
    assert is_trading_day(open_day)


def test_extra_closure():
    day = date(2025, 4, 16)
    assert is_trading_day(day)
    assert not is_trading_day(day, frozenset({day}))


def test_add_trading_days_skips_carnival():
    friday, ash_wednesday = date(2025, 2, 28), date(2025, 3, 5)
    assert add_trading_days(friday, 1) == ash_wednesday
    assert add_trading_days(ash_wednesday, -1) == friday


def test_years_before_2022_are_rejected():
    with pytest.raises(ValueError):
        is_trading_day(date(2021, 6, 1))
