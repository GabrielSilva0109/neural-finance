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
