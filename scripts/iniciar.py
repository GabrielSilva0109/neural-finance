"""Ponto de entrada: escolha o mercado e a ação.

    uv run python scripts/iniciar.py                       # pergunta o mercado e a ação
    uv run python scripts/iniciar.py cripto gravar
    uv run python scripts/iniciar.py b3 buracos --dia 2026-12-01

Argumentos depois da ação vão direto para o script escolhido.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ACTIONS: dict[str, dict[str, str]] = {
    "b3": {
        "testar": "b3/rtd_probe.py",
        "gravar": "b3/rtd_record.py",
        "buracos": "b3/rtd_gaps.py",
    },
    "cripto": {
        "historico": "cripto/binance_history.py",
        "gravar": "cripto/binance_record.py",
        "buracos": "cripto/binance_gaps.py",
        "fase1": "cripto/fase1.py",
        "universo": "cripto/binance_universe.py",
        "metrics": "cripto/binance_metrics.py",
        "carteira": "cripto/carteira.py",
        "sinais": "cripto/sinais.py",
        "acompanhamento": "cripto/acompanhamento.py",
        "relatorio": "cripto/relatorio.py",
        "licoes": "cripto/licoes.py",
        "ab_filtros": "cripto/ab_filtros.py",
        "ab_risco": "cripto/ab_risco.py",
        "ab_universo": "cripto/ab_universo.py",
        "ab_concentracao": "cripto/ab_concentracao.py",
        "janela": "cripto/janela.py",
    },
}


def choose(prompt: str, options: list[str]) -> str:
    for i, opt in enumerate(options, 1):
        print(f"  {i}. {opt}")
    while True:
        answer = input(f"{prompt} ").strip().lower()
        if answer in options:
            return answer
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1]


def main() -> None:
    args = sys.argv[1:]
    market = args.pop(0) if args and args[0] in ACTIONS else choose("Mercado?", list(ACTIONS))
    actions = ACTIONS[market]
    action = args.pop(0) if args and args[0] in actions else choose("Ação?", list(actions))
    script = SCRIPTS / actions[action]
    sys.argv = [str(script), *args]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
