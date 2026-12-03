from datetime import date

import pytest

from neural_finance.venues.b3.contract import (
    WIN,
    active_contract,
    contract_code,
    expiration_date,
    front_contract,
    parse_contract_code,
)


def test_win_tick_is_one_real():
    assert WIN.tick_value == pytest.approx(1.0)


def test_contract_code_round_trip():
    assert contract_code(2024, 12) == "WINZ24"
    assert parse_contract_code("WINZ24") == ("WIN", 2024, 12)


@pytest.mark.parametrize("bad", ["WINX24", "WINZ2024", "winz24", ""])
def test_parse_rejects_bad_codes(bad):
    with pytest.raises(ValueError):
        parse_contract_code(bad)


def test_odd_month_rejected():
    with pytest.raises(ValueError):
        contract_code(2025, 3)
    with pytest.raises(ValueError):
        expiration_date(2025, 3)


@pytest.mark.parametrize(
    ("year", "month", "expected"),
    [
        (2024, 8, date(2024, 8, 14)),  # 15 numa quinta -> quarta anterior
        (2024, 12, date(2024, 12, 18)),  # 15 num domingo -> quarta seguinte
        (2025, 2, date(2025, 2, 12)),  # 15 num sábado -> quarta anterior
        (2025, 4, date(2025, 4, 16)),  # 15 numa terça -> dia seguinte
        (2022, 10, date(2022, 10, 13)),  # quarta seria 12/out (feriado) -> quinta
    ],
)
def test_expiration_date(year, month, expected):
    assert expiration_date(year, month) == expected


def test_expiration_moves_past_extra_closure():
    assert expiration_date(2025, 4, frozenset({date(2025, 4, 16)})) == date(2025, 4, 17)


@pytest.mark.parametrize(
    ("day", "expected"),
    [
        (date(2025, 1, 10), (2025, 2)),
        (date(2024, 12, 18), (2024, 12)),  # dia do vencimento ainda é a série que vence
        (date(2024, 12, 19), (2025, 2)),
    ],
)
def test_front_contract(day, expected):
    assert front_contract(day) == expected


def test_active_contract_without_early_roll():
    assert active_contract(date(2024, 12, 18)) == "WINZ24"
    assert active_contract(date(2024, 12, 19)) == "WING25"


def test_active_contract_rolls_two_sessions_before_expiry():
    # WINZ24 vence quarta 18/12/2024; dois pregões antes = segunda 16/12
    assert active_contract(date(2024, 12, 13), roll_days_before=2) == "WINZ24"
    assert active_contract(date(2024, 12, 16), roll_days_before=2) == "WING25"
