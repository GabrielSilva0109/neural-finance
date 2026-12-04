"""Por que uma moeda está na carteira: ranking de cada lado e desde quando."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from neural_finance.journal.store import Decision, Holding
from neural_finance.live.asset import explain, held_since, paper_since, side_rank
from neural_finance.live.carteira import Run, load_signals_config
from neural_finance.venues.binance.live import parse_position_details

T0 = datetime(2026, 12, 1, 1)


def hold(symbol: str, score: float | None, weight: float = 0.0) -> Holding:
    base = 0.1 if weight > 0 else -0.1 if weight < 0 else 0.0
    return Holding(symbol, score, None if score is None else score * 2, base, weight, 1.0)


# nota maior = comprar; F está na carteira mas saiu do universo (sem nota)
BOOK = [hold("A", 0.9, 0.017), hold("B", 0.7), hold("C", 0.5), hold("D", 0.3),
        hold("E", 0.1, -0.017), hold("F", None, -0.017)]  # fmt: skip


def rows(*weights: float | None) -> list:
    """Histórico de um ativo, da decisão mais recente para trás, de 8 em 8 h."""
    return [(T0 - timedelta(hours=8 * i), "paper" if i == 0 else "replay", w, 10.0 + i)
            for i, w in enumerate(weights)]  # fmt: skip


def test_rank_counts_from_each_end():
    assert side_rank(BOOK, "A") == (1, 1, 5)  # comprado: 1º de cima
    assert side_rank(BOOK, "E") == (1, -1, 5)  # vendido: 1º de baixo
    assert side_rank(BOOK, "B") == (2, 1, 5)  # fora da carteira: lado mais perto
    assert side_rank(BOOK, "D") == (2, -1, 5)
    assert side_rank(BOOK, "F") == (None, 0, 5)  # sem nota: fora do ranking
    assert side_rank(BOOK, "Z") == (None, 0, 5)


def test_held_since_walks_back_while_on_the_same_side():
    three_back = T0 - timedelta(hours=16)
    assert held_since(rows(0.02, 0.02, 0.03, -0.01), 1) == (three_back, 12.0, "replay")
    assert held_since(rows(0.02, None, 0.02), 1) == (T0, 10.0, "paper")  # fora do universo
    assert held_since(rows(0.02, 0.0), 1) == (T0, 10.0, "paper")
    assert held_since(rows(-0.02, -0.02), -1) == (T0 - timedelta(hours=8), 11.0, "replay")
    assert held_since(rows(0.02), 0) is None


def test_paper_since_is_the_first_paper_decision_of_the_streak():
    mixed = [(T0, "paper", 0.02, 10.0), (T0 - timedelta(hours=8), "paper", 0.02, 11.0),
             (T0 - timedelta(hours=16), "replay", 0.02, 12.0),
             (T0 - timedelta(hours=24), "replay", -0.01, 13.0)]  # fmt: skip
    assert paper_since(mixed, 1) == (T0 - timedelta(hours=8), 11.0)  # o sinal chegou aqui
    assert held_since(mixed, 1) == (T0 - timedelta(hours=16), 12.0, "replay")  # o modelo, antes
    assert paper_since(rows(0.02, 0.02), 1) == (T0, 10.0)
    assert paper_since(rows(-0.02, 0.02), 1) is None  # vendida agora: a comprada acabou
    assert paper_since(mixed[2:], 1) is None  # só reconstrução
    assert paper_since(rows(0.02), 0) is None


def test_explain_gives_one_reason_per_strategy():
    cfg = load_signals_config()
    run = Run("funding_8h", T0, False, Decision("funding_8h", T0, "paper", 8, 0.17, 0.0, 10),
              BOOK, [])  # fmt: skip
    history = {"funding_8h": rows(0.017, 0.017)}

    (held,) = explain("A", [run], cfg, lambda s, until: history[s])
    assert (held.side, held.rank, held.rank_side, held.n_ranked) == (1, 1, 1, 5)
    assert held.share == pytest.approx(cfg.allocation["funding_8h"] * 0.017)
    one_back = T0 - timedelta(hours=8)
    assert (held.since, held.since_price, held.since_mode) == (one_back, 11.0, "replay")
    assert (held.paper_since, held.paper_price) == (T0, 10.0)  # a 1ª em papel da sequência
    assert (held.feature, held.value, held.ref_price) == ("funding_72h", 1.8, 1.0)

    (out,) = explain("B", [run], cfg, lambda s, until: history[s])
    assert (out.side, out.rank, out.since, out.share) == (0, 2, None, 0.0)

    (gone,) = explain("ZZZ", [run], cfg, lambda s, until: history[s])
    assert (gone.side, gone.rank, gone.value) == (0, None, None)


def test_position_details_skip_closed_rows():
    rows_ = [{"symbol": "AUSDT", "positionSide": "BOTH", "positionAmt": "-3", "entryPrice": "2.5",
              "breakEvenPrice": "2.49", "markPrice": "2.4", "unRealizedProfit": "0.3",
              "liquidationPrice": "0", "notional": "-7.2"},
             {"symbol": "AUSDT", "positionSide": "BOTH", "positionAmt": "0"}]  # fmt: skip
    (p,) = parse_position_details(rows_)
    assert (p.qty, p.entry_price, p.unrealized_pnl, p.liquidation_price) == (-3.0, 2.5, 0.3, 0.0)
