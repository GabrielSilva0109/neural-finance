"""Acompanhamento dos sinais em papel: o resultado ao vivo cabe no que o backtest previu?

Para cada estratégia, soma o resultado líquido dos períodos 'paper' já encerrados e
compara com a faixa do backtest da rodada 4: esperado = n × média por período, faixa =
± 2 desvios × √n. Abaixo da faixa por muito tempo é sinal de que a vantagem não existe
(ou acabou); dentro dela, ainda não dá para concluir nada com poucos períodos.

Mostra também o acerto das posições (o preço andou a favor da entrada até a saída?), em
papel e na reconstrução, e a qualidade da última coleta de dados.

    uv run python scripts/iniciar.py cripto acompanhamento
"""

from __future__ import annotations

import argparse
from datetime import timedelta

from neural_finance.config import resolve
from neural_finance.journal.store import Journal
from neural_finance.live.carteira import load_signals_config
from neural_finance.live.tracking import Tracking, cached_opens, read_tracking
from neural_finance.venues.binance.collect import PanelCache

BRT = timedelta(hours=-3)
MODES = {"paper": "em papel", "replay": "reconstrução"}


def p(x: float | None, digits: int = 2) -> str:
    return "   n/d" if x is None else f"{x * 100:+.{digits}f}%"


def show_bands(tr: Tracking) -> None:
    print("   estratégia        períodos  líquido   esperado   faixa (±2 dp)      situação   "
          "queda máx  atraso médio")  # fmt: skip
    for b in tr.bands:
        status = "ABAIXO" if b.status == "abaixo" else b.status
        delay = f"{b.delay_min:.0f} min" if b.delay_min is not None else "-"
        print(f"   {b.strategy:<18} {b.periods:>6}   {b.net * 100:>+6.2f}%   "
              f"{b.expected * 100:>+6.2f}%   {b.low * 100:>+6.2f}% a {b.high * 100:>+6.2f}%   "
              f"{status:<9}  {b.drawdown * 100:>6.2f}%    {delay}")  # fmt: skip


def show_hits(tr: Tracking) -> None:
    print("\nAcerto das posições: o preço andou a favor, da abertura da entrada à da saída?")
    print("   estratégia         modo           encerradas   a favor   ganho médio  perda média")
    for h in tr.hits:
        if not h.closed and not h.unpriced:
            continue
        rate = f"{h.wins / h.closed:>6.0%}" if h.closed else "     -"
        extra = f"  ({h.unpriced} sem preço de saída)" if h.unpriced else ""
        print(f"   {h.strategy:<18} {MODES[h.mode]:<14} {h.closed:>10}   {rate}   "
              f"{p(h.mean_win, 1):>11}  {p(h.mean_loss, 1):>11}{extra}")  # fmt: skip
    print("   Só o preço: sem custo e sem funding (nas de funding, parte do ganho é a taxa).")


def show_fetch(tr: Tracking) -> None:
    f = tr.fetch
    if f is None:
        print("\nColeta: nenhuma registrada ainda (o registro começa com o cache de dados).")
        return
    ok = f.with_open == f.symbols and not f.gap_hours and not f.no_funding
    print(f"\nÚltima coleta ({f.created_at + BRT:%d/%m %H:%M} Brasília): {f.symbols} ativos, "
          f"{f.from_cache} do cache e {f.full_downloads} inteiros; {f.requests} pedidos, "
          f"{f.seconds:.1f} s. {'Dados completos.' if ok else 'ATENÇÃO:'}")  # fmt: skip
    if not ok:
        print(f"   com o preço da hora: {f.with_open} de {f.symbols}; horas faltando: "
              f"{f.gap_hours} {f.gap_symbols}; sem funding: {f.no_funding or '-'}")  # fmt: skip
    if f.revised:
        print(f"   {f.revised} barras ou cobranças revisadas pela Binance: {f.revised_symbols}")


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

    cache = PanelCache(resolve(cfg.cache_dir), writable=False) if cfg.cache_dir else None
    with Journal.open(path, scratch=True) as journal:  # só leitura: não trava o arquivo
        tr = read_tracking(journal, cfg.reference, cached_opens(cache) if cache else None)
        outcomes = journal.outcomes("paper")
        decisions = journal.decisions("paper")

    if decisions.is_empty():
        print("Nenhuma decisão em papel ainda.")
        return
    first = decisions["ts"].min()
    print(f"Sinais em papel desde {first + BRT:%d/%m/%Y %H:%M} (Brasília). "  # type: ignore[operator]
          f"{decisions.height} decisões, {outcomes.height} períodos encerrados.\n")  # fmt: skip
    show_bands(tr)

    if outcomes.height:
        recent = outcomes.sort("end_ts").tail(args.ultimos)
        print(f"\nÚltimos {recent.height} períodos encerrados:")
        print("   estratégia         início (Brasília)  exposição   bruto   funding   custo  "
              "líquido")  # fmt: skip
        for r in recent.iter_rows(named=True):
            print(f"   {r['strategy']:<18} {r['ts'] + BRT:%d/%m %H:%M}        "
                  f"{r['exposure'] * 100:>5.0f}%   {p(r['gross'])}  {p(-r['funding'])}  "
                  f"{p(-r['cost'])}  {p(r['net'])}")  # fmt: skip
    show_hits(tr)
    show_fetch(tr)
    print("\nLíquido e faixa em fração do capital de cada estratégia, somados período a período.")
    print("A faixa vem do backtest (configs/cripto/sinais.yaml, reference).")


if __name__ == "__main__":
    main()
