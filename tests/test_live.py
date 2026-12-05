"""Sinais ao vivo: o diário + as decisões hora a hora reproduzem o backtest (regra 2)."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from neural_finance.backtest.portfolio import State, iter_portfolio
from neural_finance.features.cross_section import (
    cap_extremes,
    compute_features,
    cross_rank,
    eligible,
    forward_returns,
    forward_stops,
    range_24h,
)
from neural_finance.journal.store import Decision, Fetch, Holding, Journal
from neural_finance.live.carteira import (
    Prepared,
    SignalsConfig,
    net_weights,
    next_run,
    official_runs,
    run_strategy,
    slot_at,
)
from neural_finance.venues.binance.panel import Panel, hour_grid

START = datetime(2026, 1, 1)
N_HOURS = 1600
ROW_01 = 1201  # uma hora 01 UTC no meio da simulação


def make_panel(seed: int = 7) -> Panel:
    rng = np.random.default_rng(seed)
    n_s = 12
    hours = hour_grid(np.datetime64(START), np.datetime64(START + timedelta(hours=N_HOURS)))
    drift = rng.normal(0, 0.0005, n_s)
    r = rng.normal(drift, 0.01, (N_HOURS, n_s))
    close = 100 * np.exp(np.cumsum(r, axis=0))
    open_ = np.vstack([close[:1] / np.exp(r[:1]), close[:-1]])
    qv = np.exp(rng.normal(14, 0.5, (N_HOURS, n_s))) * np.linspace(1, 3, n_s)
    tbq = qv * rng.uniform(0.4, 0.6, (N_HOURS, n_s))
    funding = np.zeros((N_HOURS, n_s))
    funding[::8] = rng.normal(0.0001, 0.0004, (len(funding[::8]), n_s))
    for m in (open_, close, qv, tbq):
        m[:900, 10] = np.nan  # listado depois
        m[1250:, 11] = np.nan  # retirado durante os sinais ao vivo
    funding[:900, 10] = 0
    funding[1250:, 11] = 0
    return Panel(hours, [f"S{i:02d}USDT" for i in range(n_s)], open_, close, qv, tbq, funding)


def live_view(p: Panel, now_row: int) -> Panel:
    """O que a coleta ao vivo vê na hora `now_row`: nada depois, e a barra ainda aberta."""
    s = slice(0, now_row + 1)
    close, qv, tbq = p.close[s].copy(), p.quote_volume[s].copy(), p.taker_buy_quote[s].copy()
    close[-1] = qv[-1] = tbq[-1] = np.nan
    return Panel(p.hours[s], p.symbols, p.open[s], close, qv, tbq, p.funding[s])


def make_cfg(tmp_path: Path, extra: dict | None = None, **top) -> SignalsConfig:
    extra = extra or {}
    return SignalsConfig(
        universe_top=8, min_history_days=3, k=2, k_exit=4, rebalance_hour=1, target_vol=0.2,
        vol_window_days=12, prior_vol=0.6, cost_per_side=0.0007,
        strategies={
            "fund8": {"feature": "funding_24h", "sign": -1, "horizon_h": 8, **extra},
            "mom24": {"feature": "mom_24h", "sign": 1, "horizon_h": 24,
                      **{k: v for k, v in extra.items() if k != "value_cap"}},  # fmt: skip
        },
        allocation={"fund8": 0.5, "mom24": 0.5}, capital_usdt=1000, prefilter_top=80,
        panel_days=40, run_delay_minutes=2, late_warning_minutes=60,
        journal=tmp_path / "j.duckdb",
        reference={"fund8": {"mean": 0, "sd": 0.01}, "mom24": {"mean": 0, "sd": 0.01}},
        **top,
    )  # fmt: skip


def reference_steps(p: Panel, cfg: SignalsConfig, name: str) -> dict:
    """O backtest contínuo sobre o painel inteiro."""
    s = cfg.strategies[name]
    min_h = cfg.min_history_days * 24
    ep = p.hours.astype("datetime64[h]").astype("int64")
    slots = np.flatnonzero((ep - cfg.rebalance_hour) % s.horizon_h == 0)
    slots = slots[(slots >= min_h) & (slots + s.horizon_h < len(p.hours))]
    mask = eligible(p, slots, cfg.universe_top, min_h, cfg.min_liquidity_usd)
    value = compute_features(p)[s.feature][slots]
    mask = cap_extremes(value, mask, s.value_cap)
    mask = cap_extremes(range_24h(p)[slots], mask, cfg.max_range_24h)
    score = s.sign * cross_rank(value, mask)
    ret, fund = forward_returns(p, slots, s.horizon_h)
    stops = forward_stops(p, slots, s.horizon_h, s.stop_loss) if s.stop_loss else None
    steps = iter_portfolio(
        p.hours[slots], score, mask, ret, fund, cfg.k, cfg.cost_per_side, cfg.k_exit,
        cfg.target_vol, cfg.periods_per_year(name), cfg.vol_window(name), cfg.prior_vol,
        stops=stops,
    )  # fmt: skip
    return {st.ts.astype("datetime64[ms]").astype(datetime): st for st in steps}


def simulate(p: Panel, cfg: SignalsConfig, journal: Journal, skip: range = range(0)) -> list:
    runs = []
    for row in range(1100, 1500):
        hour = START + timedelta(hours=row)
        if (hour.hour - 1) % 8 or row in skip:
            continue
        now = hour + timedelta(minutes=2)
        prep = Prepared.build(live_view(p, row), set(p.symbols))
        for name in cfg.strategies:
            runs.append(run_strategy(journal, cfg, name, prep, now, "teste"))
    return runs


def weights(journal: Journal, name: str, ts: datetime, p: Panel, attr: str) -> np.ndarray:
    col = {s: j for j, s in enumerate(p.symbols)}
    v = np.zeros(len(p.symbols))
    for h in journal.holdings(name, ts):
        v[col[h.symbol]] = getattr(h, attr)
    return v


ADJUSTED = {"stop_loss": 0.02, "value_cap": 0.0006}  # ajustes ligados, bem apertados


@pytest.mark.parametrize("skip", [range(0), range(1200, 1260)], ids=["sem-buraco", "com-buraco"])
@pytest.mark.parametrize("adjust", [False, True], ids=["como-antes", "stop-e-teto"])
def test_live_decisions_match_backtest(tmp_path, skip, adjust):
    p = make_panel()
    cfg = make_cfg(tmp_path)
    if adjust:
        cfg = make_cfg(tmp_path, ADJUSTED, min_liquidity_usd=1.0, max_range_24h=0.12)
    with Journal.open(cfg.journal) as journal:
        simulate(p, cfg, journal, skip)
        for name in cfg.strategies:
            ref = reference_steps(p, cfg, name)
            decided = journal.con.execute(
                "SELECT ts, mode, exposure FROM decisions WHERE strategy = ? ORDER BY ts", [name]
            ).fetchall()
            assert {m for _, m, _ in decided} == {"paper", "replay"}
            if name == "fund8":  # no buraco, tudo é refeito como replay
                hour = [(ts - START) / timedelta(hours=1) for ts, _, _ in decided]
                gap = [m for h, (_, m, _) in zip(hour, decided, strict=True) if 1200 <= h < 1260]
                assert gap and all(m == ("replay" if skip else "paper") for m in gap)
            if name == "fund8":  # o teste só vale se a escala de risco saiu do valor inicial
                assert len({round(e, 12) for _, _, e in decided}) > 10
            for ts, _, exposure in decided:
                st = ref[ts]
                assert exposure == pytest.approx(st.exposure, abs=1e-15)
                np.testing.assert_array_equal(weights(journal, name, ts, p, "base_weight"), st.base)
                np.testing.assert_allclose(
                    weights(journal, name, ts, p, "weight"), st.weights, atol=1e-15
                )
            closed = journal.con.execute(
                "SELECT ts, gross, funding, unscaled, cost FROM outcomes WHERE strategy = ?",
                [name],
            ).fetchall()
            assert len(closed) == len(decided) - 1  # a última ainda está em aberto
            booked = {
                ts: (mode, c) for ts, mode, c in journal.con.execute(
                    "SELECT ts, mode, cost FROM decisions WHERE strategy = ?", [name]
                ).fetchall()
            }  # fmt: skip
            for ts, gross, funding, unscaled, cost in closed:
                st = ref[ts]
                mode, decision_cost = booked[ts]
                # o stop só se sabe no fechamento: em papel entra no resultado, não na decisão
                stop_cost = st.cost - st.turnover * cfg.cost_per_side
                expected = decision_cost + (stop_cost if mode == "paper" else 0.0)
                assert (gross, funding, unscaled, cost) == pytest.approx(
                    (st.gross, st.funding, st.unscaled, expected), abs=1e-15
                )
            if adjust:  # o teste só vale se o stop parou posições (e cobrou a saída)
                assert sum(r.stopped for r in ref.values()) > 0, name


def test_existing_decision_is_not_redone(tmp_path):
    p, cfg = make_panel(), make_cfg(tmp_path)
    row = ROW_01
    prep = Prepared.build(live_view(p, row), set(p.symbols))
    now = START + timedelta(hours=row, minutes=2)
    with Journal.open(cfg.journal) as journal:
        first = run_strategy(journal, cfg, "mom24", prep, now, "teste")
        later = Prepared.build(live_view(p, row + 8), set(p.symbols))  # 09 UTC
        again = run_strategy(journal, cfg, "mom24", later, now + timedelta(hours=8), "teste")
        n = journal.con.execute("SELECT count(*) FROM decisions WHERE mode = 'paper'").fetchone()
    assert first.new and first.replayed > 0
    assert not again.new and again.ts == first.ts and n == (1,)


def test_first_decision_waits_for_an_on_time_slot(tmp_path):
    p, cfg = make_panel(), make_cfg(tmp_path)
    row = ROW_01 + 3  # 3 h depois do rebalanceamento
    prep = Prepared.build(live_view(p, row), set(p.symbols))
    now = START + timedelta(hours=row, minutes=2)
    with Journal.open(cfg.journal) as journal:
        assert run_strategy(journal, cfg, "fund8", prep, now, "t") is None
        assert journal.con.execute("SELECT count(*) FROM decisions").fetchone() == (0,)


def test_blocked_symbol_does_not_enter(tmp_path):
    p, cfg = make_panel(), make_cfg(tmp_path)
    row = ROW_01
    now = START + timedelta(hours=row, minutes=2)
    with Journal.open(cfg.journal) as journal:
        free = run_strategy(
            journal, cfg, "fund8", Prepared.build(live_view(p, row), set(p.symbols)), now, "t"
        )
    chosen = next(h.symbol for h in free.holdings if h.weight != 0)
    cfg2 = cfg.model_copy(update={"journal": tmp_path / "k.duckdb"})
    with Journal.open(cfg2.journal) as journal:
        prep = Prepared.build(live_view(p, row), set(p.symbols) - {chosen})
        blocked = run_strategy(journal, cfg2, "fund8", prep, now, "t")
    assert all(h.symbol != chosen or h.weight == 0 for h in blocked.holdings)
    assert any(chosen in w for w in blocked.warnings)


def test_first_paper_turnover_starts_flat(tmp_path):
    p, cfg = make_panel(), make_cfg(tmp_path)
    row = ROW_01
    now = START + timedelta(hours=row, minutes=2)
    with Journal.open(cfg.journal) as journal:
        run = run_strategy(
            journal, cfg, "fund8", Prepared.build(live_view(p, row), set(p.symbols)), now, "t"
        )
        turnover = journal.con.execute(
            "SELECT turnover FROM decisions WHERE mode = 'paper'"
        ).fetchone()[0]
    assert turnover == pytest.approx(sum(abs(h.weight) for h in run.holdings))
    assert run.previous == []


def test_official_runs_keep_the_last_decision_while_the_next_is_pending(tmp_path):
    p, cfg = make_panel(), make_cfg(tmp_path)
    now = START + timedelta(hours=ROW_01, minutes=2)
    with Journal.open(cfg.journal) as journal:
        first = run_strategy(journal, cfg, "fund8", Prepared.build(live_view(p, ROW_01),
                             set(p.symbols)), now, "t")  # fmt: skip
        later = now + timedelta(hours=8)  # 09 UTC: a nova decisão ainda não foi tomada
        runs, pending, waiting = official_runs(journal, cfg, later)
    assert pending == ["fund8"]
    assert [r.ts for r in runs] == [first.ts]  # vale a de 01 UTC
    assert "mom24" in waiting  # nunca decidiu e a hora dela já passou


def test_net_weights_drop_cancelling_symbols():
    def h(symbol, weight):
        return Holding(symbol, None, None, weight, weight, 1.0)

    funding = [h("AUSDT", -0.1), h("BUSDT", 0.1), h("CUSDT", -0.1), h("DUSDT", -0.1)]
    momentum = [h("AUSDT", 0.1), h("BUSDT", 0.1), h("CUSDT", 0.07), h("DUSDT", 0.03)]
    net, cancelled = net_weights([(0.5, funding), (0.5, momentum)], 0.25)
    assert cancelled == {"AUSDT", "CUSDT"}  # líquido 0% e 18% do bruto
    assert net["AUSDT"] == 0
    assert net["CUSDT"] == 0
    assert net["BUSDT"] == pytest.approx(0.1)  # as duas compram: soma
    assert net["DUSDT"] == pytest.approx(-0.035)  # 54% do bruto: fica


def test_slot_times():
    assert slot_at(datetime(2026, 12, 3, 1, 2), 8, 1) == datetime(2026, 12, 3, 1)
    assert slot_at(datetime(2026, 12, 3, 0, 59), 8, 1) == datetime(2026, 12, 2, 17)
    assert slot_at(datetime(2026, 12, 3, 16, 0), 24, 1) == datetime(2026, 12, 3, 1)
    cfg = make_cfg(Path("."))
    assert next_run(datetime(2026, 12, 3, 1, 1), cfg) == datetime(2026, 12, 3, 1, 2)
    assert next_run(datetime(2026, 12, 3, 1, 3), cfg) == datetime(2026, 12, 3, 9, 2)


def test_iter_portfolio_resumes_from_state():
    rng = np.random.default_rng(3)
    n_t, n_s = 120, 15
    times = np.arange(n_t).astype("datetime64[h]").astype("datetime64[ms]")
    score, mask = rng.normal(size=(n_t, n_s)), rng.random((n_t, n_s)) > 0.2
    ret, fund = rng.normal(0, 0.02, (n_t, n_s)), rng.normal(0, 1e-4, (n_t, n_s))
    args = dict(k=3, cost_per_side=0.001, k_exit=6, target_vol=0.2, vol_window=40)
    whole = list(iter_portfolio(times, score, mask, ret, fund, **args))
    state = State.empty(n_s)
    first = list(iter_portfolio(times[:70], score[:70], mask[:70], ret[:70], fund[:70], **args))
    for st in first:
        state = state.after(st)
    rest = list(
        iter_portfolio(times[70:], score[70:], mask[70:], ret[70:], fund[70:], **args, state=state)
    )
    for a, b in zip(whole, first + rest, strict=True):
        np.testing.assert_array_equal(a.weights, b.weights)
        assert (a.net, a.exposure) == (b.net, b.exposure)


def test_journal_scratch_and_rollback(tmp_path):
    path = tmp_path / "j.duckdb"
    ts = datetime(2026, 12, 3, 1)
    d = Decision("x", ts, "paper", 8, 0.5, 0.001, 1)
    with Journal.open(path) as j:
        j.write_decision(d, 0.4, 0.1, 10, "g", ts, [Holding("AUSDT", 1.0, -0.002, 0.1, 0.05, 2.0)])
        j.write_outcome("x", ts, ts + timedelta(hours=8), 0.01, 0.001, 0.001, 0.02, 1)
        with pytest.raises(RuntimeError), j.transaction():
            j.write_outcome("y", ts, ts, 0, 0, 0, 0, 1)
            raise RuntimeError
        assert not j.has_outcome("y", ts)
    with Journal.open(path, scratch=True) as j:
        j.delete_from("x", ts)
        assert j.decision("x", ts) is None
    with Journal.open(path) as j:
        assert j.decision("x", ts) == d
        assert j.held_symbols() == {"AUSDT"}
        assert j.history("x", ts + timedelta(hours=8)) == [0.02]
        assert j.history("x", ts) == []


def test_journal_keeps_each_fetch_and_reads_old_journals(tmp_path):
    path = tmp_path / "j.duckdb"
    f = Fetch(
        ts=datetime(2026, 12, 3, 1), created_at=datetime(2026, 12, 3, 1, 2, 5), symbols=82,
        from_cache=80, full_downloads=2, requests=170, weight=60, seconds=2.5, with_open=82,
        gap_hours=0, gap_symbols="", revised=1, revised_symbols="AUSDT", no_funding="",
        missing="", git="g",
    )  # fmt: skip
    with Journal.open(path) as j:
        assert j.last_fetch() is None
        j.write_fetch(f)
        j.write_fetch(f)  # a mesma coleta duas vezes não quebra
        assert j.last_fetch() == f
        j.con.execute("DROP TABLE fetches")  # como um diário de antes desta versão
    with Journal.open(path, scratch=True) as j:
        assert j.last_fetch() is None
    with Journal.open(path) as j:  # a tabela nova é criada no diário antigo
        j.write_fetch(f)
        assert j.last_fetch() == f


def test_journal_waits_while_another_process_holds_the_file():
    import duckdb

    from neural_finance.journal.store import _when_free

    calls = []

    def attempt():
        calls.append(1)
        if len(calls) < 3:
            raise duckdb.IOException("arquivo em uso por outro processo")
        return "aberto"

    assert _when_free(attempt, wait_s=5, pause_s=0.01) == "aberto" and len(calls) == 3

    def always_busy():
        raise duckdb.IOException("arquivo em uso por outro processo")

    with pytest.raises(duckdb.IOException):  # passou do prazo: desiste
        _when_free(always_busy, wait_s=0.05, pause_s=0.01)


def test_stopped_position_leaves_the_book_and_stop_levels_are_reported():
    from neural_finance.live.carteira import Run, Strategy, breached_stops, without_breached

    hold = [Holding("AAAUSDT", None, None, 0.05, 0.05, 100.0),
            Holding("BBBUSDT", None, None, -0.05, -0.05, 100.0),
            Holding("CCCUSDT", None, None, 0.05, 0.05, 100.0)]  # fmt: skip
    run = Run("fund8", START, False, None, hold, [])  # type: ignore[arg-type]
    strategies = {"fund8": Strategy(feature="funding_24h", sign=-1, horizon_h=8, stop_loss=0.06)}
    prices = {"AAAUSDT": 93.0, "BBBUSDT": 107.0, "CCCUSDT": 95.0}  # A cai 7%, B (vendida) sobe 7%
    found = breached_stops([run], strategies, prices)
    assert {(b.symbol, b.side) for b in found} == {("AAAUSDT", 1), ("BBBUSDT", -1)}
    a = next(b for b in found if b.symbol == "AAAUSDT")
    assert a.stop_price == pytest.approx(94.0) and a.move == pytest.approx(-0.07)
    kept = without_breached([run], found)[0].holdings
    assert [x.weight for x in kept] == [0.0, 0.0, 0.05]
    off = {"fund8": strategies["fund8"].model_copy(update={"stop_loss": None})}
    assert breached_stops([run], off, prices) == []


def test_delete_replay_before_only_touches_old_replay_rows(tmp_path):
    t0 = datetime(2026, 12, 1, 1)
    hold = [Holding("AUSDT", 1.0, -0.002, 0.1, 0.05, 2.0)]
    with Journal.open(tmp_path / "j.duckdb") as j:
        for k, mode in enumerate(["replay", "replay", "replay", "paper"]):
            ts = t0 + timedelta(hours=8 * k)
            j.write_decision(Decision("x", ts, mode, 8, 0.5, 0.001, 1), 0.4, 0.1, 10, "g", ts, hold)
            j.write_outcome("x", ts, ts + timedelta(hours=8), 0.01, 0.001, 0.001, 0.02, 1)
            j.write_asset_results([("x", ts, "AUSDT", 1, 0.05, 2.0, 2.1, 0.05, 0.0, 0.002, 0.0)])
            j.write_cycle_report("x", ts, ts, 0, 0.01, 0.001, 0.001, 0.008, 1)
        j.write_decision(  # a mesma hora em outra estratégia não pode ser tocada
            Decision("y", t0, "replay", 8, 0.5, 0.001, 1), 0.4, 0.1, 10, "g", t0, hold
        )
        cutoff = t0 + timedelta(hours=16)  # apaga os dois primeiros, o terceiro fica
        assert j.delete_replay_before("x", cutoff) == 2
        left = j.con.execute("SELECT ts, mode FROM decisions WHERE strategy = 'x' ORDER BY ts")
        assert [m for _, m in left.fetchall()] == ["replay", "paper"]
        for table in ("outcomes", "asset_results", "cycle_reports", "positions"):
            n = j.con.execute(f"SELECT count(*) FROM {table} WHERE strategy = 'x'").fetchone()[0]
            assert n == 2, table  # só o replay do corte e o papel
        other = j.con.execute("SELECT count(*) FROM decisions WHERE strategy = 'y'").fetchone()
        assert other == (1,)
        assert j.first_decision("x", "paper").ts == t0 + timedelta(hours=24)
        assert j.first_decision("x", "replay").ts == cutoff
        assert j.delete_replay_before("x", cutoff) == 0  # repetir não apaga mais nada


def test_rebuild_replay_with_the_full_panel_fixes_a_biased_replay(tmp_path):
    from neural_finance.live.carteira import rebuild_replay

    p, cfg = make_panel(), make_cfg(tmp_path)
    cols = [0, 1, 2, 3, 4, 5, 6, 7]  # o painel enviesado do dia: só 8 das 12 moedas
    biased = Panel(
        p.hours, [p.symbols[j] for j in cols], p.open[:, cols], p.close[:, cols],
        p.quote_volume[:, cols], p.taker_buy_quote[:, cols], p.funding[:, cols],
    )  # fmt: skip
    first_at = START + timedelta(hours=ROW_01, minutes=2)
    later_at = first_at + timedelta(hours=8)
    with Journal.open(cfg.journal) as journal:
        for now, row in ((first_at, ROW_01), (later_at, ROW_01 + 8)):  # duas decisões em papel
            prep = Prepared.build(live_view(biased, row), set(biased.symbols))
            for name in cfg.strategies:
                run_strategy(journal, cfg, name, prep, now, "teste")

        def book(mode: str, name: str) -> list:
            return journal.con.execute(
                "SELECT d.ts, d.exposure, d.cost, d.positions, o.gross, o.funding, o.cost "
                "FROM decisions d LEFT JOIN outcomes o USING (strategy, ts) "
                "WHERE d.strategy = ? AND d.mode = ? ORDER BY d.ts", [name, mode]
            ).fetchall()  # fmt: skip

        full = Prepared.build(live_view(p, ROW_01), set(p.symbols))
        for name in cfg.strategies:
            first = journal.first_decision(name, "paper").ts
            ref = reference_steps(p, cfg, name)
            old_replay = book("replay", name)
            paper = book("paper", name)
            wrong = [r for r in old_replay if ref[r[0]].exposure != pytest.approx(r[1], abs=1e-12)
                     or ref[r[0]].gross != pytest.approx(r[4], abs=1e-12)]  # fmt: skip
            assert wrong, "o painel enviesado tem de dar um replay diferente, senão não prova nada"

            removed, written = rebuild_replay(journal, cfg, name, full, later_at, "teste")
            assert removed == len(old_replay) and written == removed

            new_replay = book("replay", name)
            assert [r[0] for r in new_replay] == [r[0] for r in old_replay]
            for ts, exposure, cost, positions, gross, funding, out_cost in new_replay:
                st = ref[ts]
                assert (exposure, cost, positions) == pytest.approx(
                    (st.exposure, st.cost, st.positions), abs=1e-15
                )
                assert (gross, funding, out_cost) == pytest.approx(
                    (st.gross, st.funding, st.cost), abs=1e-15
                )
                np.testing.assert_array_equal(weights(journal, name, ts, p, "base_weight"), st.base)
            assert book("paper", name) == paper  # o que foi mostrado em papel não muda
            assert journal.first_decision(name, "paper").ts == first
            # refazer de novo dá o mesmo: a operação é repetível
            assert rebuild_replay(journal, cfg, name, full, later_at, "teste") == (written, written)
            assert book("replay", name) == new_replay


def test_rebuild_replay_without_paper_decisions_does_nothing(tmp_path):
    from neural_finance.live.carteira import rebuild_replay

    p, cfg = make_panel(), make_cfg(tmp_path)
    prep = Prepared.build(live_view(p, ROW_01), set(p.symbols))
    with Journal.open(cfg.journal) as journal:
        assert rebuild_replay(journal, cfg, "fund8", prep, START, "t") == (0, 0)
        assert journal.con.execute("SELECT count(*) FROM decisions").fetchone() == (0,)
