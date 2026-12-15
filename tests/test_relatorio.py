"""Relatório de fim de ciclo e memória de lições."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from neural_finance.journal.store import MEMORY_MODES, Journal
from neural_finance.live.carteira import Reference, official_runs
from neural_finance.live.relatorio import (
    Scan,
    backfill,
    band,
    current_report,
    mine_lessons,
    observations,
    update_lessons,
    verdict,
)
from tests.test_live import START, live_view, make_cfg, make_panel, simulate

ROW_START = 1201  # 01 UTC: primeira decisão em papel da simulação


def full_run(tmp_path):
    p, cfg = make_panel(), make_cfg(tmp_path)
    journal = Journal.open(cfg.journal)
    simulate(p, cfg, journal)
    return p, cfg, journal


def test_closed_results_per_asset_add_up_to_the_official_outcome(tmp_path):
    """Regra 2: o resultado por ativo usa as contas do backtest, então a soma é a oficial."""
    p, cfg, journal = full_run(tmp_path)
    with journal:
        periods = journal.unrecorded_periods()
        assert periods.height > 10
        done, warnings = backfill(journal, p)
        assert done == periods.height and warnings == []
        assert journal.unrecorded_periods().is_empty()  # não grava duas vezes
        a = journal.asset_results()
        o = journal.outcomes(MEMORY_MODES)
        paper_only = journal.asset_results(("paper",))
    assert set(a["mode"]) == {"paper", "replay"}  # a reconstrução também entra na memória
    assert 0 < paper_only.height < a.height
    per_period = a.group_by("strategy", "ts").agg(
        pl.col("gross").sum().alias("g"), pl.col("funding_cost").sum().alias("f")
    )
    both = per_period.join(o, on=["strategy", "ts"])
    assert both.height == periods.height
    np.testing.assert_allclose(both["g"].to_numpy(), both["gross"].to_numpy(), atol=1e-12)
    np.testing.assert_allclose(both["f"].to_numpy(), both["funding"].to_numpy(), atol=1e-12)


def test_partial_report_equals_the_final_result_when_the_price_is_the_exit_price(tmp_path):
    p, cfg, journal = full_run(tmp_path)
    with journal:
        ts = START + timedelta(hours=ROW_START)
        end_row = ROW_START + 8
        now = START + timedelta(hours=end_row)  # a hora do próximo rebalanceamento
        runs, _, _ = official_runs(journal, cfg, ts + timedelta(hours=7, minutes=30))
        run = next(r for r in runs if r.strategy == "fund8" and r.ts == ts)
        view = live_view(p, end_row)
        exit_prices = {s: float(p.open[end_row, j]) for j, s in enumerate(p.symbols)}
        report = current_report(run, now, view, exit_prices)
        final = journal.outcomes("paper").filter(
            (pl.col("strategy") == "fund8") & (pl.col("ts") == ts)
        )
    assert final.height == 1
    assert report.net == pytest.approx(final["net"][0], abs=1e-12)
    assert report.gross == pytest.approx(final["gross"][0], abs=1e-12)
    assert report.funding == pytest.approx(final["funding"][0], abs=1e-12)
    assert report.minutes_left == 0


def test_partial_report_marks_missing_prices(tmp_path):
    p, cfg, journal = full_run(tmp_path)
    with journal:
        ts = START + timedelta(hours=ROW_START)
        runs, _, _ = official_runs(journal, cfg, ts + timedelta(hours=7, minutes=30))
        run = next(r for r in runs if r.strategy == "fund8" and r.ts == ts)
        held = next(x.symbol for x in run.holdings if x.weight != 0)
        view = live_view(p, ROW_START + 7)
        prices = {s: float(view.open[-1, j]) for j, s in enumerate(p.symbols) if s != held}
        view.close[:, view.symbols.index(held)] = np.nan  # sem preço nem fechamento
        report = current_report(run, ts + timedelta(hours=7, minutes=30), view, prices)
    assert any(held in w for w in report.warnings)
    assert held not in {x.symbol for x in report.measured}
    assert np.isfinite(report.net)  # o que não deu para medir fica de fora


def test_band_and_verdict():
    ref = Reference(mean=0.001, sd=0.01)
    assert band(0.0, 0, ref)[2] == "sem dados"
    assert band(0.04, 4, ref)[2] == "dentro da faixa"  # esperado +0,4%, faixa ±4%
    assert band(-0.05, 4, ref)[2] == "ABAIXO da faixa"
    assert band(0.1, 4, ref)[2] == "acima da faixa"
    assert "muito abaixo" in verdict(-0.03, ref)
    assert "dentro" in verdict(0.0, ref)


def synthetic(days: int, effect: float, days_with_effect: int = 999, seed: int = 1) -> pl.DataFrame:
    """Um grupo observado a cada 8 h; `effect` é a média por período."""
    rng = np.random.default_rng(seed)
    n = days * 3
    ts = [datetime(2026, 12, 1, 1) + timedelta(hours=8 * i) for i in range(n)]
    day = np.array([(t - ts[0]).days for t in ts])
    mean = np.where(day < days_with_effect, effect, 0.0)
    return pl.DataFrame({"dimension": "estrategia_lado", "key": "s|venda", "ts": ts,
                         "value": rng.normal(mean, 0.002)})  # fmt: skip


def test_lesson_needs_sample_significance_and_several_days():
    assert mine_lessons(synthetic(3, -0.002)).found == []  # 9 períodos: pouco
    scan = mine_lessons(synthetic(5, -0.002))  # 15 períodos em 5 dias
    assert [e.key for e in scan.found] == ["s|venda"]
    assert scan.found[0].direction == -1 and scan.found[0].days >= 3
    assert "perde" in scan.found[0].rule
    assert mine_lessons(synthetic(5, 0.0)).found == []  # só ruído
    # um efeito que só existe no primeiro dia não repete em dias diferentes
    assert mine_lessons(synthetic(5, -0.01, days_with_effect=1)).found == []
    # o andamento de todos os grupos, mesmo os que ainda não têm amostra
    (w,) = mine_lessons(synthetic(2, -0.002)).watching
    assert (w.key, w.n, w.days) == ("s|venda", 6, 2) and w.t_stat < 0


def test_correction_counts_every_group_tested():
    noise = [synthetic(30, 0.0, seed=s).with_columns(pl.lit(f"g{s}").alias("key"))
             for s in range(40)]  # fmt: skip
    scan = mine_lessons(pl.concat(noise))
    assert scan.groups == 40
    assert scan.found == []  # 40 grupos de ruído: nenhum passa pela correção
    assert {w.step for w in scan.watching} == {1}  # ninguém forte: régua de Bonferroni


def test_benjamini_hochberg_lowers_the_bar_when_several_are_strong():
    from neural_finance.live.relatorio import _bh_reach, _bh_steps

    # 20 grupos, α/m = 0,0025: Bonferroni só aceitaria os dois primeiros
    p = np.array([0.001, 0.002, 0.003, 0.004] + [0.5] * 16)
    steps = _bh_steps(p, 20)
    assert list(steps[:4]) == [4, 4, 4, 4]  # os quatro sustentam o degrau 4 juntos
    assert all(p[:4] < steps[:4] * 0.05 / 20)  # e passam os quatro
    assert steps[4] == 5  # o ruído chegaria ao degrau 5, mas p = 0,5 não chega perto
    assert _bh_reach(p, 20) == 5
    alone = np.array([0.004] + [0.5] * 19)  # sozinho, 0,004 não passa: degrau 1
    assert _bh_steps(alone, 20)[0] == 1
    assert _bh_reach(np.array([]), 0) == 1


def test_lessons_found_together_that_bonferroni_would_miss():
    from neural_finance.live.relatorio import ALPHA

    def group(key, effect, seed):
        return synthetic(20, effect, seed=seed).with_columns(pl.lit(key).alias("key"))

    strong = [group(f"forte{s}", -0.001, s) for s in range(6)]
    noise = [group(f"ruido{s}", 0.0, 100 + s) for s in range(14)]
    scan = mine_lessons(pl.concat(strong + noise))
    assert scan.groups == 20
    assert {e.key for e in scan.found} == {f"forte{s}" for s in range(6)}  # e nenhum ruído
    step = {w.key: w.step for w in scan.watching}
    assert {step[e.key] for e in scan.found} == {6}  # os seis sustentam o degrau 6 juntos
    # p que valeu = p_adj·degrau/m; Bonferroni pediria p < α/m, isto é, p_adj·degrau < α
    missed = [e.key for e in scan.found if e.p_adj * step[e.key] >= ALPHA]
    assert len(missed) == 2  # dois deles o Bonferroni deixaria de fora


def test_coins_do_not_raise_the_bar_of_sides_and_hours():
    from neural_finance.live.relatorio import ALPHA

    def group(dim, key, effect, seed):
        return synthetic(20, effect, seed=seed).with_columns(pl.lit(dim).alias("dimension"),
                                                             pl.lit(key).alias("key"))  # fmt: skip

    parts = [group("estrategia_lado", "s|venda", -0.0007, 1),
             group("estrategia_lado", "s|compra", 0.0, 50),
             group("estrategia_hora", "s|01h UTC", 0.0, 51)]  # fmt: skip
    parts += [group("moeda", f"C{i}USDT", 0.0, 200 + i) for i in range(40)]
    scan = mine_lessons(pl.concat(parts))
    assert scan.groups == 43
    assert scan.families == {"estrutura": 3, "moeda": 40}
    by_key = {w.key: w for w in scan.watching}
    assert by_key["s|venda"].comparisons == 3
    assert by_key["C0USDT"].comparisons == 40
    (lesson,) = scan.found  # o lado que perde passa; nenhuma moeda de ruído
    assert lesson.key == "s|venda"
    w = by_key["s|venda"]
    p = lesson.p_adj * w.comparisons / w.step  # o p que valeu
    assert p * 43 >= ALPHA  # com as 40 moedas na conta, ele ficaria de fora


def test_chance_level_is_where_the_strongest_sits_without_any_effect():
    from neural_finance.live.relatorio import bar_t, chance_level

    ns = [30, 60, 120] * 15  # 45 grupos
    groups = [(n, len(ns)) for n in ns]
    level = chance_level(groups)
    rng = np.random.default_rng(0)
    df = np.array(ns) - 1
    bars = np.array([bar_t(n, len(ns)) for n in ns])
    sim = np.abs(rng.standard_t(df, size=(4000, len(ns)))) / bars
    assert abs(level - np.median(sim.max(axis=1))) < 0.02
    assert 0.6 < level < 0.85  # dezenas de grupos: o acaso sozinho chega a uns 70%
    assert chance_level(groups, q=0.95) == pytest.approx(1.0, abs=0.05)  # a régua é o 95%
    # duas famílias: cada grupo é medido com a régua da sua
    mixed = [(60, 3)] * 3 + [(60, 40)] * 40
    bars = np.array([bar_t(n, m) for n, m in mixed])
    sim = np.abs(rng.standard_t(59, size=(4000, len(mixed)))) / bars
    assert abs(chance_level(mixed) - np.median(sim.max(axis=1))) < 0.02
    assert chance_level([]) is None
    assert chance_level([(1, 1), (30, 0)]) is None


def test_lesson_lifecycle_needs_approval_and_expires(tmp_path):
    now = datetime(2026, 12, 20)
    scan = mine_lessons(synthetic(30, -0.002))
    with Journal.open(tmp_path / "j.duckdb") as j:
        assert update_lessons(j, scan, now)["nova"]
        lesson = j.lessons().row(0, named=True)
        assert lesson["status"] == "candidata"
        # repetir a varredura não duplica nem aprova sozinha
        assert update_lessons(j, scan, now + timedelta(days=1))["nova"] == []
        assert j.lessons("candidata").height == 1

        assert j.set_lesson_status(lesson["id"], "ativa", now)
        update_lessons(j, scan, now + timedelta(days=2))
        assert j.lessons("ativa").height == 1  # continua aprovada

        empty = Scan([], 3, 40, "x")  # deixou de se confirmar
        changes = update_lessons(j, empty, now + timedelta(days=3))
        assert len(changes["vencida"]) == 1 and j.lessons("vencida").height == 1

        update_lessons(j, scan, now + timedelta(days=4))  # voltou: reabre para revisão
        assert j.lessons("candidata").height == 1

        j.set_lesson_status(lesson["id"], "recusada", now)
        update_lessons(j, scan, now + timedelta(days=5))
        assert j.lessons("recusada").height == 1  # recusada não volta sozinha
        assert not j.set_lesson_status("não existe", "ativa", now)


def test_observations_group_by_side_coin_and_hour(tmp_path):
    p, cfg, journal = full_run(tmp_path)
    with journal:
        backfill(journal, p)
        obs = observations(journal.asset_results(), journal.outcomes(MEMORY_MODES))
    assert set(obs["dimension"]) == {"estrategia_lado", "moeda", "estrategia_hora"}
    sides = obs.filter(pl.col("dimension") == "estrategia_lado")["key"].unique().to_list()
    assert {"fund8|compra", "fund8|venda"} <= set(sides)
    assert observations(pl.DataFrame(), pl.DataFrame()).is_empty()


def test_old_journal_without_the_new_tables_opens_in_scratch(tmp_path):
    path = tmp_path / "old.duckdb"
    with Journal.open(path) as j:  # simula o diário de antes das tabelas novas
        j.con.execute("DROP TABLE asset_results; DROP TABLE cycle_reports; DROP TABLE lessons")
    with Journal.open(path, scratch=True) as j:
        assert j.lessons().is_empty()
        assert j.unrecorded_periods().is_empty()


def test_headline_says_when_strategies_cancel_each_other():
    from neural_finance.journal.store import Holding
    from neural_finance.live.relatorio import (
        CycleReport,
        asset_line,
        coin_totals,
        headline,
    )

    def report(strategy, side, exit_price):
        hold = Holding("XUSDT", None, None, side * 0.1, side * 0.1, 100.0)
        line = asset_line(hold, exit_price, 0.0)
        end = datetime(2026, 12, 3, 9)
        return CycleReport(strategy, end - timedelta(hours=8), end, 8, 1.0, 0.0, 30, [line])

    names = {"a": "Estratégia A", "b": "Estratégia B"}
    alloc = {"a": 0.5, "b": 0.5}
    up = [report("a", 1, 110.0), report("b", -1, 110.0)]  # uma compra o que a outra vende
    text = headline(up, alloc, 1000, names)
    assert "um ganho cancela o outro" in text and "Quase zerado" in text
    assert "Estratégia A compra e Estratégia B vende" in text
    totals = coin_totals(up, alloc)
    assert totals[0]["net"] == pytest.approx(0.0)
    assert totals[0]["parts"]["a"][0] == 1 and totals[0]["parts"]["b"][0] == -1

    one = headline([report("a", 1, 120.0)], {"a": 1.0}, 1000, names)
    assert one.startswith("No lucro") and "+20.00 USDT" in one
    assert headline([], alloc, 1000, names) == "Nenhum período em aberto para medir."


def test_build_cycle_reads_without_writing_and_writes_when_asked(tmp_path, monkeypatch):
    from neural_finance.live import relatorio as rel

    p, cfg, journal = full_run(tmp_path)
    mid = 1504  # 7 h depois da última decisão da simulação (1497): o período dela ainda está aberto
    now = START + timedelta(hours=mid, minutes=30)
    now_ms = int(now.replace(tzinfo=rel.UTC).timestamp() * 1000)
    monkeypatch.setattr(rel, "live_panel", lambda *a, **k: (live_view(p, mid), None))
    prices = {s: float(p.open[mid, j]) for j, s in enumerate(p.symbols)}
    monkeypatch.setattr(rel, "fetch_prices", lambda _rest: prices)
    with journal:
        before = journal.con.execute("SELECT count(*) FROM cycle_reports").fetchone()[0]
        read_only = rel.build_cycle(journal, cfg, object(), now_ms, write=False)
        assert read_only.reports and read_only.stored == 0
        assert journal.con.execute("SELECT count(*) FROM cycle_reports").fetchone()[0] == before
        assert journal.unrecorded_periods().height > 0  # nada foi gravado na memória

        written = rel.build_cycle(journal, cfg, object(), now_ms, write=True)
        assert written.stored > 0 and journal.unrecorded_periods().is_empty()
        saved = journal.con.execute("SELECT strategy, net FROM cycle_reports").fetchall()
    assert {s for s, _ in saved} == {r.strategy for r in written.reports}
    for rep in written.reports:
        assert dict(saved)[rep.strategy] == pytest.approx(rep.net)


def test_old_journal_gets_the_lessons_counted_in_days(tmp_path):
    import duckdb

    path = tmp_path / "antigo.duckdb"
    con = duckdb.connect(str(path))
    con.execute("""CREATE TABLE lessons (id VARCHAR PRIMARY KEY, rule VARCHAR NOT NULL,
        dimension VARCHAR NOT NULL, key VARCHAR NOT NULL, direction INTEGER NOT NULL, n INTEGER,
        mean DOUBLE, t_stat DOUBLE, p_adj DOUBLE, weeks INTEGER, status VARCHAR NOT NULL,
        created_at TIMESTAMP NOT NULL, updated_at TIMESTAMP NOT NULL,
        valid_until TIMESTAMP NOT NULL)""")  # fmt: skip
    con.close()
    with Journal.open(path) as j:
        assert "days" in j.lessons().columns and "weeks" not in j.lessons().columns
        update_lessons(j, mine_lessons(synthetic(5, -0.002)), datetime(2026, 12, 20))
        assert j.lessons()["days"].to_list() == [5]


def test_memory_history_replays_the_memory_cycle_by_cycle(tmp_path):
    from neural_finance.live.relatorio import bar_t, memory_history

    p, cfg, journal = full_run(tmp_path)
    with journal:
        backfill(journal, p)
        a, o = journal.asset_results(), journal.outcomes(MEMORY_MODES)
    history = memory_history(a, o)
    periods = [s.periods for s in history]
    assert periods == sorted(periods) and periods[-1] == a.select("strategy", "ts").unique().height
    assert [s.at for s in history] == sorted({s.at for s in history})
    assert history[-1].paper + history[-1].replay == history[-1].periods
    final = mine_lessons(observations(a, o))  # o último retrato é a memória de hoje
    assert history[-1].scan.groups == final.groups
    seen = {(w.key, w.n) for w in history[-1].scan.watching}
    assert seen == {(w.key, w.n) for w in final.watching}
    assert memory_history(a.clear(), o) == []
    assert bar_t(30, 1) < bar_t(30, 50)  # mais grupos, régua mais alta
    assert bar_t(30, 50, 5) < bar_t(30, 50)  # degrau mais alto do BH, régua mais baixa
    assert bar_t(1, 5) == float("inf")
    last = max(w.last for w in history[-1].scan.watching)
    assert last == a["ts"].max()  # cada grupo sabe o seu ciclo mais recente


def stopped_run(tmp_path):
    from tests.test_live import ADJUSTED

    p = make_panel()
    cfg = make_cfg(tmp_path, ADJUSTED, min_liquidity_usd=1.0, max_range_24h=0.12)
    journal = Journal.open(cfg.journal)
    simulate(p, cfg, journal)
    return p, cfg, journal


def test_stopped_positions_reach_the_per_asset_memory_with_the_official_numbers(tmp_path):
    """Com stop ligado, a soma por ativo continua igual ao resultado oficial do período."""
    p, cfg, journal = stopped_run(tmp_path)
    stops = {n: s.stop_loss for n, s in cfg.strategies.items()}
    with journal:
        n = journal.unrecorded_periods().height
        done, warnings = backfill(journal, p, stops)
        assert done == n and warnings == []
        a, o = journal.asset_results(), journal.outcomes(MEMORY_MODES)
        stopped_ret = a.filter(pl.col("ret") * pl.col("side") <= -0.02)
    assert stopped_ret.height > 0  # há perdas truncadas no stop de 2%
    per_period = a.group_by("strategy", "ts").agg(
        pl.col("gross").sum().alias("g"), pl.col("funding_cost").sum().alias("f")
    )
    both = per_period.join(o, on=["strategy", "ts"])
    np.testing.assert_allclose(both["g"].to_numpy(), both["gross"].to_numpy(), atol=1e-12)
    np.testing.assert_allclose(both["f"].to_numpy(), both["funding"].to_numpy(), atol=1e-12)


def test_without_the_stop_the_per_asset_sum_would_not_match(tmp_path):
    """Prova de que o teste acima pega o erro: sem passar o stop, o backfill avisa."""
    p, cfg, journal = stopped_run(tmp_path)
    with journal:
        _, warnings = backfill(journal, p)  # stop esquecido
    assert warnings and all("difere do oficial" in w for w in warnings)


def test_partial_report_with_stops_equals_the_final_result_including_exit_cost(tmp_path):
    p, cfg, journal = stopped_run(tmp_path)
    seen = {"periods": 0, "stopped": 0}
    with journal:
        for ts_row in range(ROW_START, ROW_START + 8 * 30, 8):
            ts = START + timedelta(hours=ts_row)
            end_row = ts_row + 8
            now = START + timedelta(hours=end_row)
            runs, _, _ = official_runs(journal, cfg, ts + timedelta(hours=7, minutes=30))
            run = next(r for r in runs if r.strategy == "fund8" and r.ts == ts)
            exit_prices = {s: float(p.open[end_row, j]) for j, s in enumerate(p.symbols)}
            stop = cfg.strategies["fund8"].stop_loss
            report = current_report(run, now, live_view(p, end_row), exit_prices, stop,
                                    cfg.cost_per_side)
            final = journal.outcomes("paper").filter(
                (pl.col("strategy") == "fund8") & (pl.col("ts") == ts)
            )
            if final.height == 0:
                continue
            seen["periods"] += 1
            seen["stopped"] += len(report.stopped)
            assert report.gross == pytest.approx(final["gross"][0], abs=1e-12)
            assert report.funding == pytest.approx(final["funding"][0], abs=1e-12)
            assert report.cost == pytest.approx(final["cost"][0], abs=1e-12)
            assert report.net == pytest.approx(final["net"][0], abs=1e-12)
            assert all(x.ret * x.side <= -0.02 for x in report.stopped)
    assert seen["periods"] > 5 and seen["stopped"] > 0  # o teste só vale se o stop disparou
