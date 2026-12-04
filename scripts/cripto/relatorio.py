"""Relatório de fim de ciclo: como foram as decisões, o que deu certo e o que deu errado.

Roda 30 min antes de cada rebalanceamento (00:30, 08:30 e 16:30 UTC = 21:30, 05:30 e
13:30 em Brasília). Mede a decisão que está de pé com o preço de agora (por isso o
resultado é parcial), grava o resultado por ativo dos períodos que já fecharam na memória
(o diário) e procura padrões que se repetem. Lição nova só vale depois de você aprovar:
`cripto licoes`.

    uv run python scripts/iniciar.py cripto relatorio              # agora
    uv run python scripts/iniciar.py cripto relatorio --simular    # mostra sem gravar nada
    uv run python scripts/iniciar.py cripto relatorio --sem-licoes # só o relatório
"""

from __future__ import annotations

import argparse
import time
from datetime import UTC, datetime

from neural_finance.config import git_version, resolve
from neural_finance.journal.store import MEMORY_MODES, Journal
from neural_finance.live.carteira import load_signals_config
from neural_finance.live.relatorio import (
    brt,
    build_cycle,
    mine_lessons,
    observations,
    render_lessons,
    render_strategy,
    render_total,
    update_lessons,
)
from neural_finance.venues.binance.collect import PanelCache
from neural_finance.venues.binance.config import load_crypto_config
from neural_finance.venues.binance.live import Rest, server_time_ms


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="sinais")
    parser.add_argument("--simular", action="store_true", help="não grava nada")
    parser.add_argument("--sem-licoes", action="store_true", help="não procura padrões")
    parser.add_argument("--capital", type=float, help="USDT para mostrar o resultado em dinheiro")
    args = parser.parse_args()
    cfg = load_signals_config(args.config)
    if args.capital:
        cfg = cfg.model_copy(update={"capital_usdt": args.capital})
    path = resolve(cfg.journal)
    if not path.exists():
        print(f"Diário ainda não existe ({path}). Rode primeiro: cripto sinais")
        return

    t0 = time.monotonic()
    rest = Rest(load_crypto_config().rest_url)
    now_ms = server_time_ms(rest)  # vale o relógio da Binance
    now = datetime.fromtimestamp(now_ms / 1000, UTC).replace(tzinfo=None)

    with Journal.open(path, scratch=args.simular) as journal:
        # o cache só é lido: quem grava nele é a decisão (cripto sinais)
        cache = PanelCache(resolve(cfg.cache_dir), writable=False) if cfg.cache_dir else None
        cycle = build_cycle(journal, cfg, rest, now_ms, write=True, cache=cache)
        reports, waiting, stale = cycle.reports, cycle.waiting, cycle.stale
        pending, stored, warnings = cycle.pending, cycle.stored, cycle.warnings

        scan = changes = None
        if not args.sem_licoes:
            memory = journal.asset_results(), journal.outcomes(MEMORY_MODES)
            scan = mine_lessons(observations(*memory))
            changes = update_lessons(journal, scan, now)

        paper = journal.outcomes("paper")
        tag = " · SIMULAÇÃO, nada gravado" if args.simular else ""
        out = [f"Relatório de fim de ciclo · {brt(now, '%d/%m/%Y %H:%M')} Brasília "
               f"({now:%H:%M} UTC) · código {git_version()}{tag}"]  # fmt: skip
        for rep in sorted(reports, key=lambda x: x.strategy):
            mine = paper.filter(paper["strategy"] == rep.strategy)
            closed = mine["net"].drop_nulls().to_list()
            last = journal.reconciled_reports(rep.strategy, 1)
            out.append("")
            out += render_strategy(
                rep, cfg.reference[rep.strategy], cfg.capital_usdt,
                cfg.allocation.get(rep.strategy, 0.0), closed,
                last.row(0, named=True) if last.height else None,
            )  # fmt: skip
        if reports:
            out += ["", *render_total(reports, cfg)]
        for name, start in waiting.items():
            out += ["", f"== {name} ainda não começou (primeira decisão em {brt(start)})."]
        if stale:
            out += ["", f"! Sem período aberto para {', '.join(stale)}: a decisão da hora ainda "
                    "não saiu. Rode: cripto sinais"]  # fmt: skip
        if pending:
            out += [f"! Decisão da hora pendente para {', '.join(pending)}."]
        if stored:
            out += ["", f"Memória: resultado por ativo gravado para {stored} período(s)."]
        out += [f"   ! {w}" for w in warnings]
        if scan is not None and changes is not None:
            out += ["", *render_lessons(journal, scan, changes)]
        out += ["", "Resultado parcial: o preço de saída é o de agora; o do rebalanceamento só "
                "sai daqui a pouco."]  # fmt: skip

    text = "\n".join(out)
    print(text)
    if args.simular or not reports:
        return
    folder = path.parent / "relatorios"
    folder.mkdir(parents=True, exist_ok=True)
    end = min(r.end_ts for r in reports)
    file = folder / f"{end:%Y-%m-%d_%H%M}utc.md"
    file.write_text(f"# Relatório do ciclo que fecha em {brt(end)} Brasília ({end:%H:%M} UTC)\n\n"
                    f"```\n{text}\n```\n", encoding="utf-8")  # fmt: skip
    print(f"\nSalvo em {file} · {time.monotonic() - t0:.0f} s")


if __name__ == "__main__":
    main()
