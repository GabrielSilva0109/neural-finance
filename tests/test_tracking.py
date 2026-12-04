"""Acompanhamento: posições (com a recomendação em papel à parte), acerto, entrada e giro."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import polars as pl
import pytest

from neural_finance.journal.store import Decision, Holding, Journal
from neural_finance.live.tracking import (
    Spell,
    bands,
    cached_opens,
    entries,
    hit_rates,
    read_tracking,
    spells,
    turnovers,
)
from neural_finance.venues.binance.collect import PanelCache, Stored

T0 = datetime(2026, 12, 1, 1)
H8 = timedelta(hours=8)


def at(i: int) -> datetime:
    return T0 + i * H8


def decisions(*modes: str, name: str = "s") -> pl.DataFrame:
    return pl.DataFrame({"strategy": [name] * len(modes), "ts": [at(i) for i in range(len(modes))],
                         "mode": list(modes)})  # fmt: skip


def positions(*rows: tuple[int, str, float, float], name: str = "s") -> pl.DataFrame:
    """(decisão, ativo, peso, preço de referência)."""
    return pl.DataFrame(
        {"strategy": [name] * len(rows), "ts": [at(i) for i, *_ in rows],
         "symbol": [r[1] for r in rows], "weight": [r[2] for r in rows],
         "ref_price": [r[3] for r in rows]},
    )  # fmt: skip


def by_mode(hits, mode):
    return next(h for h in hits if h.mode == mode)


def test_spells_end_on_side_change_and_when_the_asset_disappears():
    d = decisions("replay", "replay", "paper", "paper", "paper")
    p = positions(
        (0, "AUSDT", 0.1, 10.0), (1, "AUSDT", 0.1, 11.0), (2, "AUSDT", -0.1, 12.0),
        (3, "AUSDT", -0.1, 13.0),  # A some na decisão 4: a vendida acaba ali, ao preço do cache
        (0, "BUSDT", 0.0, 4.0), (1, "BUSDT", 0.2, 5.0),  # B falta na decisão 2
        (3, "BUSDT", 0.2, 6.0), (4, "BUSDT", 0.2, 7.0),
    )  # fmt: skip
    cache = {("AUSDT", at(4)): 9.6, ("BUSDT", at(2)): 5.5}
    got = sorted(
        spells(p, d, lambda s, ts: cache.get((s, ts))), key=lambda s: (s.symbol, s.entry_ts)
    )
    a1, a2, b1, b2 = got

    assert (a1.side, a1.entry_ts, a1.entry_price, a1.mode) == (1, at(0), 10.0, "replay")
    assert (a1.exit_ts, a1.exit_price, a1.paper_ts) == (at(2), 12.0, None)  # virou na hora
    assert (a2.side, a2.entry_ts, a2.mode, a2.paper_ts, a2.paper_price) == (
        -1,
        at(2),
        "paper",
        at(2),
        12.0,
    )
    assert (a2.exit_ts, a2.exit_price) == (at(4), 9.6)
    assert a2.move(paper=True) == pytest.approx(0.2)  # vendida de 12 a 9,6: a favor

    assert (b1.entry_ts, b1.exit_ts, b1.exit_price, b1.paper_ts) == (at(1), at(2), 5.5, None)
    assert (b2.entry_ts, b2.exit_ts, b2.paper_ts, b2.weight) == (at(3), None, at(3), 0.2)
    assert b2.move(7.7, paper=True) == pytest.approx(7.7 / 6 - 1)

    paper, replay = (
        by_mode(hit_rates(got, ["s"]), "paper"),
        by_mode(hit_rates(got, ["s"]), "replay"),
    )
    assert (paper.closed, paper.wins, paper.unpriced) == (1, 1, 0)  # a aberta não conta
    assert paper.mean == pytest.approx(0.2) and paper.mean_loss is None
    assert (replay.closed, replay.wins) == (2, 2)
    assert replay.mean == pytest.approx((0.2 + 0.1) / 2)


def test_position_from_the_replay_counts_in_paper_from_the_first_paper_decision():
    d = decisions("replay", "replay", "paper", "paper")
    p = positions((0, "AUSDT", 0.1, 10.0), (1, "AUSDT", 0.1, 11.0), (2, "AUSDT", 0.1, 12.0),
                  (3, "AUSDT", 0.0, 9.0))  # fmt: skip
    (s,) = spells(p, d)
    assert (s.entry_ts, s.mode, s.paper_ts, s.paper_price) == (at(0), "replay", at(2), 12.0)
    assert (s.exit_ts, s.exit_price) == (at(3), 9.0)
    assert s.move() == pytest.approx(-0.1)  # da entrada reconstruída
    assert s.move(paper=True) == pytest.approx(-0.25)  # de quando o sinal chegou a você

    hits = hit_rates([s], ["s"])
    paper, replay = by_mode(hits, "paper"), by_mode(hits, "replay")
    assert (paper.closed, paper.wins, paper.mean_loss) == (1, 0, pytest.approx(-0.25))
    assert replay.closed == 0 and replay.mean is None


def test_exit_without_price_is_counted_apart():
    (s,) = spells(
        positions((0, "AUSDT", 0.1, 10.0)), decisions("replay", "replay"), lambda *_: None
    )
    assert (s.exit_ts, s.exit_price, s.move()) == (at(1), None, None)
    replay = by_mode(hit_rates([s], ["s"]), "replay")
    assert (replay.closed, replay.unpriced, replay.mean) == (0, 1, None)


def test_entry_measures_from_the_paper_recommendation_and_keeps_the_model_apart():
    model = Spell("f", "AUSDT", 1, at(0), 10.0, "replay", 0.1, paper_ts=at(2), paper_price=12.0)
    fresh = Spell("m", "AUSDT", 1, at(2), 12.0, "paper", 0.05, paper_ts=at(2), paper_price=12.0)
    closed = Spell("f", "BUSDT", 1, at(0), 1.0, "replay", 0.1, exit_ts=at(2), exit_price=1.1)
    got = entries([model, fresh, closed], {"f": 1 / 3, "m": 1 / 3})
    assert set(got) == {"AUSDT"}  # só posições abertas

    e = got["AUSDT"]
    assert e.move(13.2) == pytest.approx(0.1)  # as duas desde 12
    assert e.move(13.2, paper=False) == pytest.approx((0.1 * 0.32 + 0.05 * 0.1) / 0.15)
    assert e.price() == pytest.approx(12.0)
    assert e.price(paper=False) == pytest.approx(0.15 / (0.1 / 10 + 0.05 / 12))  # média harmônica
    assert (e.since(), e.since(paper=False), e.mode, e.side) == (at(2), at(0), "misto", 1)

    short = Spell("m", "AUSDT", -1, at(2), 12.0, "paper", -0.05, paper_ts=at(2), paper_price=12.0)
    mixed = entries([model, short], {"f": 1 / 3, "m": 1 / 3})["AUSDT"]
    assert mixed.price() is None and mixed.side == 1  # lados opostos: sem preço médio
    assert e.move(None) is None


def test_turnover_compares_the_last_paper_decision_with_the_replay():
    d = pl.DataFrame({"strategy": ["s"] * 3, "ts": [at(0), at(1), at(2)],
                      "mode": ["replay", "replay", "paper"], "turnover": [0.02, 0.04, 0.17],
                      "cost": [0.0, 0.0, 0.00012]})  # fmt: skip
    (t,) = turnovers(d, ["s"])
    assert (t.last, t.last_cost, t.decided_at) == (0.17, 0.00012, at(2))
    assert t.typical == pytest.approx(0.03)
    (empty,) = turnovers(d, ["outra"])
    assert (empty.last, empty.typical, empty.decided_at) == (None, None, None)


def test_band_compares_the_paper_sum_with_the_backtest():
    nets = [0.01, -0.005, 0.002, 0.003]
    o = pl.DataFrame({"strategy": ["s"] * 4, "ts": [at(i) for i in range(4)],
                      "end_ts": [at(i + 1) for i in range(4)], "net": nets})  # fmt: skip
    d = pl.DataFrame({"strategy": ["s"] * 4, "ts": [at(i) for i in range(4)],
                      "created_at": [at(i) + timedelta(minutes=3) for i in range(4)]})  # fmt: skip
    ref = {"s": SimpleNamespace(mean=0.001, sd=0.01), "nova": SimpleNamespace(mean=0.001, sd=0.01)}
    b, empty = bands(o, d, ref)
    assert (b.periods, b.status, b.positive) == (4, "dentro", 3)
    assert b.net == pytest.approx(0.01) and b.expected == pytest.approx(0.004)
    assert (b.low, b.high) == (pytest.approx(0.004 - 0.04), pytest.approx(0.004 + 0.04))
    assert b.drawdown == pytest.approx(0.005) and b.delay_min == pytest.approx(3)
    assert b.path[-1] == (at(4), pytest.approx(0.01))
    assert (empty.periods, empty.status, empty.delay_min) == (0, "sem dados", None)

    worse = o.with_columns(pl.lit(-0.03).alias("net"))
    (low, _) = bands(worse, d, ref)
    assert low.status == "abaixo"


def test_cached_opens_reads_the_bar_cache(tmp_path):
    ms = int(T0.replace(tzinfo=UTC).timestamp() * 1000)
    data = pl.DataFrame({"open_time": [ms, ms + 3_600_000], "open": [1.5, 1.6]})
    assert PanelCache(tmp_path).save("AUSDT", "klines", Stored(data, ms, ms))
    price_at = cached_opens(PanelCache(tmp_path, writable=False))
    assert price_at("AUSDT", T0 + timedelta(hours=1)) == 1.6
    assert price_at("AUSDT", T0 + timedelta(hours=2)) is None
    assert price_at("ZZZUSDT", T0) is None


def test_read_tracking_from_the_journal(tmp_path):
    steps = [("replay", 0.1, 10.0), ("paper", 0.1, 11.0), ("paper", 0.0, 12.1)]
    with Journal.open(tmp_path / "j.duckdb") as j:
        for i, (mode, w, px) in enumerate(steps):
            d = Decision("s", at(i), mode, 8, 0.5, 0.001, 1)
            held = [Holding("AUSDT", 1.0, -0.002, w, w, px)]
            j.write_decision(d, 0.4, 0.1, 10, "g", at(i) + timedelta(minutes=2), held)
        j.write_outcome("s", at(1), at(2), 0.012, 0.001, 0.001, 0.02, 1)
        got = read_tracking(j, {"s": SimpleNamespace(mean=0.001, sd=0.01)})

    (s,) = got.spells
    assert (s.entry_price, s.paper_price, s.exit_price) == (10.0, 11.0, 12.1)
    paper = by_mode(got.hits, "paper")
    assert (paper.closed, paper.wins) == (1, 1) and paper.mean == pytest.approx(0.1)
    (band,) = got.bands
    assert (band.periods, band.net) == (1, pytest.approx(0.01))
    assert band.delay_min == pytest.approx(2)  # só as decisões em papel
    assert got.fetch is None
