"""Janela: quais janelas do Edge são de uma execução anterior (e podem ser fechadas)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "cripto" / "janela.py"
spec = importlib.util.spec_from_file_location("janela_script", SCRIPT)
assert spec and spec.loader
janela = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = janela  # as dataclasses do script procuram o módulo aqui
spec.loader.exec_module(janela)

PROFILE = Path(r"C:\repo\data\janela\edge")
EDGE = r'"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"'


def line(pid: int, *args: str) -> str:
    return f"{pid}\t{EDGE} " + " ".join(args)


def app(port: int, token: str = "x") -> str:
    return f"--app=http://127.0.0.1:{port}/?t={token}&iniciar=1"


def test_stale_windows_are_the_ones_without_their_program():
    processes = "\n".join([
        line(10, app(8765, "antigo"), rf"--user-data-dir={PROFILE}", "--window-size=1100,760"),
        line(11, "--type=renderer", rf"--user-data-dir={PROFILE}", app(8765)),  # filho
        line(12, "--profile-directory=Default"),  # o seu Edge
        line(13, app(8765), r"--user-data-dir=C:\outro\perfil"),  # outro perfil
        line(14, app(51000), rf"--user-data-dir={PROFILE}"),  # outra janela, programa vivo
        line(15, app(52000), rf"--user-data-dir={PROFILE}"),  # programa morto
        line(16, rf"--user-data-dir={PROFILE}"),  # sem endereço de janela
        "",
        "lixo sem tab",
    ])  # fmt: skip
    alive = {51000}
    got = janela.stale_windows(processes, PROFILE, 8765, lambda p: p in alive)
    assert got == [10, 15]


def test_the_profile_path_is_compared_without_case():
    processes = line(20, app(8765), rf"--user-data-dir={str(PROFILE).upper()}")
    assert janela.stale_windows(processes, PROFILE, 8765, lambda _p: True) == [20]


def test_a_window_on_another_port_stays_while_its_program_answers():
    processes = line(30, app(8765), rf"--user-data-dir={PROFILE}")
    # esta execução caiu em outra porta porque a 8765 está ocupada pela janela que já existe
    assert janela.stale_windows(processes, PROFILE, 49152, lambda p: p == 8765) == []


def test_learning_entry_says_what_changed_in_the_memory():
    from datetime import datetime

    from neural_finance.live.relatorio import Scan, Snapshot, Watch

    def snap(periods, *watch):
        return Snapshot(
            datetime(2026, 12, 4, 9),
            periods,
            periods,
            0,
            Scan([], sum(w.n >= 10 for w in watch), 0, "-", list(watch)),
        )

    before = snap(
        20,
        Watch("moeda", "ENAUSDT", 12, 4, 0.001, 1.5),
        Watch("moeda", "FILUSDT", 9, 3, -0.001, -1.0),
    )
    after = snap(
        22,
        Watch("moeda", "ENAUSDT", 13, 5, 0.001, 2.0),
        Watch("moeda", "FILUSDT", 10, 4, -0.001, -1.1),
        Watch("estrategia_lado", "funding_8h|compra", 1, 1, 0.0, 0.0),
    )
    entry = janela.learning_entry(before, after, ["funding_8h", "funding_8h"])
    text = {x["tipo"]: x["texto"] for x in entry["itens"]}
    assert text["ciclos"].startswith("Estudou 2 ciclos (Funding 8h): agora são 22")
    assert "compras do Funding 8h" in text["novo"]
    assert text["teste"] == "Passou a ser julgado: FIL."
    assert text["forte"].startswith("ENA (ganho) ganhou força: t 1,50 → 2,00")
    first = janela.learning_entry(None, before, [])
    assert first["itens"][0]["texto"].startswith("Estudou 20 ciclos")


def test_strongest_skips_a_parked_coin():
    from datetime import datetime, timedelta

    from neural_finance.live.relatorio import Scan, Snapshot, Watch

    now = datetime(2026, 12, 15, 1)
    old = now - timedelta(days=janela.PARKED_DAYS + 1)  # saiu da carteira: número congelado
    idol = Watch("moeda", "IDOLUSDT", 57, 23, -0.0008, -2.9, last=old, comparisons=2)
    fight = Watch("moeda", "FIGHTUSDT", 37, 13, -0.0006, -1.9, last=now, comparisons=2)
    snap = Snapshot(now, 400, 50, 350, Scan([], 2, 57, "-", [idol, fight]))
    assert janela.parked(idol, now)
    assert not janela.parked(fight, now)
    assert [w.key for w in janela.contenders(snap.scan)] == ["FIGHTUSDT"]
    best = janela.strongest(snap)
    assert best["id"] == "moeda:FIGHTUSDT"
    assert 0 < best["perto"] < 1  # a régua da família dele (2 comparações), não infinita
    assert janela.latest(snap.scan) == now


def test_window_alive_only_for_this_runs_main_process():
    processes = "\n".join([
        line(10, app(8765), rf"--user-data-dir={PROFILE}", "--window-size=1100,760"),
        line(11, "--type=renderer", rf"--user-data-dir={PROFILE}", app(8766)),  # filho: não conta
        line(12, app(8767), r"--user-data-dir=C:\outro"),  # o seu Edge: não conta
    ])  # fmt: skip
    assert janela.window_alive(processes, PROFILE, 8765)
    assert not janela.window_alive(processes, PROFILE, 8766)
    assert not janela.window_alive(processes, PROFILE, 8767)
    assert not janela.window_alive("", PROFILE, 8765)


def _runs(ts):
    from neural_finance.journal.store import Holding
    from neural_finance.live.carteira import Run

    hold = [Holding("AAAUSDT", None, None, 0.05, 0.05, 100.0),
            Holding("BBBUSDT", None, None, -0.05, -0.05, 100.0)]  # fmt: skip
    return [Run("fund8", ts, False, None, hold, []),  # type: ignore[arg-type]
            Run("mom24", ts, False, None, hold[:1], [])]  # type: ignore[arg-type]


def test_removal_lasts_until_the_next_decision_and_can_be_undone(tmp_path):
    from datetime import datetime, timedelta

    store = janela.Removals(tmp_path / "x" / "retiradas.json")
    t0 = datetime(2026, 12, 5, 9)
    runs = _runs(t0)
    assert store.set("AAAUSDT", True, runs) == ["fund8", "mom24"]  # as duas estratégias têm AAA
    assert store.active(runs) == {("fund8", "AAAUSDT"), ("mom24", "AAAUSDT")}
    # outro objeto lendo o mesmo arquivo (a janela reabriu): continua valendo
    assert janela.Removals(store.path).active(runs) == store.active(runs)
    # saiu decisão nova de fund8: a retirada de fund8 vence, a de mom24 (24 h) segue
    later = [_runs(t0 + timedelta(hours=8))[0], runs[1]]
    assert store.active(later) == {("mom24", "AAAUSDT")}
    store.set("AAAUSDT", False, runs)  # desfazer
    assert store.active(runs) == set()


def test_removal_refuses_a_symbol_that_is_not_recommended(tmp_path):
    from datetime import datetime

    import pytest

    store = janela.Removals(tmp_path / "r.json")
    with pytest.raises(LookupError):
        store.set("ZZZUSDT", True, _runs(datetime(2026, 12, 5, 9)))
    assert not store.path.exists() or store.active(_runs(datetime(2026, 12, 5, 9))) == set()


def test_removed_position_goes_to_zero_in_the_consolidated_book(tmp_path):
    from datetime import datetime

    from neural_finance.live.carteira import consolidate, without_held

    runs = _runs(datetime(2026, 12, 5, 9))
    alloc = {"fund8": 0.5, "mom24": 0.5}
    before, _, _ = consolidate(runs, alloc, 0.25)
    after, _, _ = consolidate(without_held(runs, {("fund8", "AAAUSDT"), ("mom24", "AAAUSDT")}),
                              alloc, 0.25)  # fmt: skip
    assert before["AAAUSDT"] > 0 and after["AAAUSDT"] == 0
    assert after["BBBUSDT"] == before["BBBUSDT"]  # o resto não muda
