"""Acompanhamento dos sinais em papel: o resultado ao vivo cabe no que o backtest previu?

Para cada estratégia, soma o resultado líquido dos períodos 'paper' já encerrados e
compara com a faixa do backtest da rodada 4: esperado = n × média por período, faixa =
± 2 desvios × √n. Abaixo da faixa por muito tempo é sinal de que a vantagem não existe
(ou acabou); dentro dela, ainda não dá para concluir nada com poucos períodos.

    uv run python scripts/iniciar.py cripto acompanhamento
"""

from __future__ import annotations

import argparse
import math
from datetime import timedelta

import numpy as np
import polars as pl

from neural_finance.config import resolve
from neural_finance.journal.store import Journal
from neural_finance.live.carteira import load_signals_config

BRT = timedelta(hours=-3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="sinais")
    parser.add_argument("--ultimos", type=int, default=10, help="períodos recentes a listar")
    args = parser.parse_args()
    cfg = load_signals_config(args.config)
    path = resolve(cfg.journal)
    if not path.exists():
        print(f"Diário ainda não existe ({path}). Rode primeiro: cripto sinais")
        return

    with Journal.open(path, scratch=True) as journal:  # só leitura: não trava o arquivo
        outcomes = journal.outcomes("paper")
        decisions = journal.decisions("paper")

    if decisions.is_empty():
        print("Nenhuma decisão em papel ainda.")
        return
    first = decisions["ts"].min()
    print(f"Sinais em papel desde {first + BRT:%d/%m/%Y %H:%M} (Brasília). "
          f"{decisions.height} decisões, {outcomes.height} períodos encerrados.\n")  # fmt: skip
    print("   estratégia        períodos  líquido   esperado   faixa (±2 dp)      situação   "
          "queda máx  atraso médio")  # fmt: skip
    for name, ref in cfg.reference.items():
        o = outcomes.filter((pl.col("strategy") == name) & pl.col("net").is_not_null())
        d = decisions.filter(pl.col("strategy") == name)
        delay = (d["created_at"] - d["ts"]).dt.total_minutes().mean() if d.height else None
        n = o.height
        net = o["net"].to_numpy() if n else np.zeros(0)
        total = float(net.sum())
        expected, half = n * ref.mean, 2 * ref.sd * math.sqrt(n)
        if n == 0:
            status = "sem dados"
        elif total < expected - half:
            status = "ABAIXO"
        elif total > expected + half:
            status = "acima"
        else:
            status = "dentro"
        equity = np.cumsum(net)
        dd = float((np.maximum.accumulate(np.maximum(equity, 0)) - equity).max()) if n else 0.0
        delay_txt = f"{delay:.0f} min" if delay is not None else "-"
        print(f"   {name:<18} {n:>6}   {total * 100:>+6.2f}%   {expected * 100:>+6.2f}%   "
              f"{(expected - half) * 100:>+6.2f}% a {(expected + half) * 100:>+6.2f}%   "
              f"{status:<9}  {dd * 100:>6.2f}%    {delay_txt}")  # fmt: skip

    if outcomes.height:
        recent = outcomes.sort("end_ts").tail(args.ultimos)
        print(f"\nÚltimos {recent.height} períodos encerrados:")
        print("   estratégia         início (Brasília)  exposição   bruto   funding   custo  "
              "líquido")  # fmt: skip
        for r in recent.iter_rows(named=True):
            def p(x: float | None) -> str:
                return "   n/d" if x is None else f"{x * 100:+.2f}%"

            print(f"   {r['strategy']:<18} {r['ts'] + BRT:%d/%m %H:%M}        "
                  f"{r['exposure'] * 100:>5.0f}%   {p(r['gross'])}  {p(-r['funding'])}  "
                  f"{p(-r['cost'])}  {p(r['net'])}")  # fmt: skip
    print("\nLíquido e faixa em fração do capital de cada estratégia, somados período a período.")
    print("A faixa vem do backtest (configs/cripto/sinais.yaml, reference).")


if __name__ == "__main__":
    main()
