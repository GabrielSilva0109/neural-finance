"""Lições que a memória encontrou: lista, aprova ou recusa.

Lição candidata é um padrão que passou nos testes (amostra, estatística corrigida e
repetição em dias diferentes), mas ainda é só uma hipótese. Só vale depois que você
aprova, e mesmo aprovada não muda a decisão da carteira: aparece no relatório como
alerta. Vence em 30 dias se deixar de se confirmar ou se a validade passar.

    uv run python scripts/iniciar.py cripto licoes
    uv run python scripts/iniciar.py cripto licoes --aprovar <id>
    uv run python scripts/iniciar.py cripto licoes --recusar <id>
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime

from neural_finance.config import resolve
from neural_finance.journal.store import Journal
from neural_finance.live.carteira import load_signals_config
from neural_finance.live.relatorio import MIN_CASES, MIN_DAYS, brt, pct


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="sinais")
    parser.add_argument("--aprovar", metavar="ID")
    parser.add_argument("--recusar", metavar="ID")
    args = parser.parse_args()
    path = resolve(load_signals_config(args.config).journal)
    if not path.exists():
        print(f"Diário ainda não existe ({path}). Rode primeiro: cripto sinais")
        return
    now = datetime.now(UTC).replace(tzinfo=None)
    with Journal.open(path) as journal:
        for lesson_id, status in ((args.aprovar, "ativa"), (args.recusar, "recusada")):
            if lesson_id:
                ok = journal.set_lesson_status(lesson_id, status, now)
                print(f"Lição {lesson_id}: {status}." if ok else f"Não achei a lição {lesson_id}.")
        lessons = journal.lessons()
    if lessons.is_empty():
        print(f"Nenhuma lição ainda: a memória só propõe uma depois de {MIN_CASES}+ períodos "
              f"por grupo, em {MIN_DAYS}+ dias.")  # fmt: skip
        return
    for r in lessons.iter_rows(named=True):
        print(f"\n[{r['status']}] {r['id']}\n   {r['rule']}\n   {r['n']} períodos em "
              f"{r['days']} dias · média {pct(r['mean'], 3)} · t {r['t_stat']:+.1f} · "
              f"p corrigido {r['p_adj']:.3f} · válida até "
              f"{brt(r['valid_until'], '%d/%m/%Y')}")  # fmt: skip


if __name__ == "__main__":
    main()
