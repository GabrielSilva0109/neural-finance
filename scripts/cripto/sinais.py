"""Sinais da carteira de perpétuos (fase 3): só sinais, sem ordem automática e sem chave.

Roda nos rebalanceamentos (01, 09 e 17 UTC = 22h, 06h e 14h em Brasília), grava cada
decisão no diário e mostra as posições e as ordens para você executar na Binance.

    uv run python scripts/iniciar.py cripto sinais              # uma vez, agora
    uv run python scripts/iniciar.py cripto sinais --loop       # fica rodando a cada 8 h
    uv run python scripts/iniciar.py cripto sinais --simular    # mostra sem gravar no diário
    uv run python scripts/iniciar.py cripto sinais --capital 5000
    uv run python scripts/iniciar.py cripto sinais --refazer-replay   # reconstrução sem viés
"""

from __future__ import annotations

import argparse
import math
import shutil
import time
import traceback
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from neural_finance.config import git_version, resolve
from neural_finance.journal.store import Journal
from neural_finance.live.carteira import (
    Run,
    SignalsConfig,
    consolidate,
    decide_now,
    load_signals_config,
    next_run,
)
from neural_finance.live.orders import min_capital, plan_orders
from neural_finance.venues.binance.collect import FetchStats, PanelCache, Quality
from neural_finance.venues.binance.config import load_crypto_config
from neural_finance.venues.binance.live import Market, Rest, fetch_market, server_time_ms

BRT = timedelta(hours=-3)  # Brasília, sem horário de verão
FEATURE_LABELS = {"funding_72h": "funding 72h", "mom_720h": "retorno 30d"}


def brt(ts: datetime, fmt: str = "%d/%m %H:%M") -> str:
    return (ts + BRT).strftime(fmt)


def pct(x: float | None, digits: int = 2) -> str:
    return "   n/d" if x is None or not np.isfinite(x) else f"{x * 100:+.{digits}f}%"


def feature_text(feature: str, value: float | None) -> str:
    if value is None:
        return "-"
    if feature.startswith("mom_"):  # log-retorno: mostra o retorno simples
        return pct(float(np.expm1(value)), 1)
    return pct(value, 3)


def change_status(was: float, now: float) -> str:
    if was == 0:
        return "entra"
    if np.sign(was) != np.sign(now):
        return "inverte"
    return "mantém" if np.isclose(was, now) else "ajusta"


def show_header(r: Run, cfg: SignalsConfig, now: datetime) -> None:
    tag = "NOVA" if r.new else "já estava no diário"
    print(f"\n== {r.strategy} · decisão de {brt(r.ts)} ({r.ts:%H:%M} UTC) · "
          f"a cada {r.decision.horizon_h} h · {tag}")  # fmt: skip
    if r.closed:
        c = r.closed
        print(f"   Período anterior {brt(c.ts)} → {brt(c.end_ts, '%H:%M')}: "
              f"bruto {pct(c.gross)} · funding {pct(-c.funding)} · custo {pct(-c.cost)} · "
              f"líquido {pct(c.net)}")  # fmt: skip
    if r.replayed:
        print(f"   Reconstruídos {r.replayed} rebalanceamentos passados para aquecer o estado.")
    late = (now - r.ts).total_seconds() / 60
    if r.new and late > cfg.late_warning_minutes:
        r.warnings.append(f"decisão {late / 60:.1f} h depois do rebalanceamento: "
                          "o preço de agora já é outro")  # fmt: skip
    d = r.decision
    vol = f"vol. estimada {r.vol * 100:.0f}% a.a.; " if np.isfinite(r.vol) else ""
    print(f"   Exposição {d.exposure * 100:.0f}% ({vol}alvo {(cfg.target_vol or 0) * 100:.0f}%)"
          f" · {d.positions} posições · custo {pct(-d.cost, 3)}")  # fmt: skip


def show_run(r: Run, cfg: SignalsConfig, now: datetime) -> None:
    show_header(r, cfg, now)
    before = {x.symbol: x.weight for x in r.previous if x.weight != 0}
    held = sorted((x for x in r.holdings if x.weight != 0), key=lambda x: -x.weight)
    feature = cfg.strategies[r.strategy].feature
    print(f"   lado    ativo              peso  {FEATURE_LABELS.get(feature, feature):>12}"
          "    preço ref.  situação")  # fmt: skip
    for x in held:
        side = "compra" if x.weight > 0 else "venda "
        status = change_status(before.get(x.symbol, 0.0), x.weight)
        print(f"   {side}  {x.symbol:<16} {pct(x.weight, 1):>7}  "
              f"{feature_text(feature, x.value):>12}  {x.ref_price:>12.6g}  {status}")  # fmt: skip
    now_held = {x.symbol for x in held}
    for sym, was in sorted(before.items()):
        if sym not in now_held:
            print(f"   sai     {sym:<16} (era {'compra' if was > 0 else 'venda'} {pct(was, 1)})")
    for w in r.warnings:
        print(f"   ! {w}")


def consolidated(
    runs: list[Run], cfg: SignalsConfig, capital: float, market: Market, price: dict[str, float]
) -> None:
    """Ordens para sair da recomendação anterior e chegar na atual (quem seguiu à risca)."""
    target, before, cancelled = consolidate(runs, cfg.allocation, cfg.net_min_share)
    held = {}
    for s, w in before.items():
        spec, px = market.specs.get(s), price.get(s)
        if w and spec is not None and px:
            held[s] = math.copysign(float(spec.floor_qty(abs(w) * capital / px)), w)
    lines = plan_orders(target, capital, price, market.specs, held)
    split = " · ".join(f"{k} {v * 100:.0f}%" for k, v in cfg.allocation.items())
    print(f"\n== Ordens consolidadas · capital {capital:,.0f} USDT · {split}")
    print("   ativo              alvo USDT   quantidade alvo         ordem   ordem USDT  situação")
    for x in lines:
        if x.status == "sem par":
            print(f"   {x.symbol:<16} {x.target_usdt:>+11.2f}   fora de negociação: zerar")
            continue
        status = "mantém" if x.status == "ok" else x.status
        print(f"   {x.symbol:<16} {x.target_usdt:>+11.2f}   {x.target_qty:>15g}   "
              f"{x.order_qty:>+11g}  {x.order_usdt:>+11.2f}  {status}")  # fmt: skip
    if cancelled:
        print(f"   Não operar, as estratégias se anulam: {', '.join(sorted(cancelled))}")
    small = sum(x.status == "abaixo do mínimo" for x in lines)
    if small:
        print(f"   ! {small} posição(ões) abaixo do valor mínimo de ordem da Binance. Capital "
              f"para todas passarem: ~{min_capital(target, market.specs):,.0f} USDT.")  # fmt: skip
    print("   Quantidades no preço de abertura da hora; confira o preço na hora de executar.")


def fetch_text(f: FetchStats) -> str:
    parts = [f"{f.from_cache} do cache (só as horas novas)", f"{f.full} baixados inteiros"]
    if f.missing:
        parts.append(f"{len(f.missing)} que a Binance não tem mais")
    return (f"Coleta: {', '.join(parts)}; {f.requests} pedidos à API, peso {f.weight} de 2400 "
            f"no minuto; {f.seconds:.1f} s.")  # fmt: skip


def quality_text(q: Quality, f: FetchStats) -> str:
    """Uma linha; começa com '!' se algo pede atenção (o log é lido de olho)."""
    items = [f"{q.with_open} de {q.symbols} com o preço da hora"]
    items.append(f"{q.gap_hours} horas faltando" + (f" ({', '.join(q.gap_symbols[:6])})"
                                                    if q.gap_hours else ""))  # fmt: skip
    items.append(f"{f.revised} revisões da Binance" + (f" ({', '.join(f.revised_symbols[:6])})"
                                                       if f.revised else ""))  # fmt: skip
    items.append("funding em dia" if not q.no_funding
                 else f"sem funding em 72 h: {', '.join(q.no_funding[:6])}")  # fmt: skip
    return ("Dados: " if q.ok else "! Dados: ") + "; ".join(items) + "."


def backup_journal(path: Path) -> Path:
    """Cópia do diário antes de uma reconstrução (a original só muda se a cópia der certo)."""
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    dest = path.with_name(f"{path.name}.antes-do-replay-{stamp}")
    shutil.copy2(path, dest)
    return dest


def run_once(
    cfg: SignalsConfig, simulate: bool, redo: bool, capital: float, rebuild: bool = False
) -> None:
    t0 = time.monotonic()
    data = load_crypto_config()
    rest = Rest(data.rest_url)
    market = fetch_market(rest)
    local_ms = int(time.time() * 1000)
    now_ms = server_time_ms(rest)  # vale o relógio da Binance
    skew = (local_ms - now_ms) / 1000
    now = datetime.fromtimestamp(now_ms / 1000, UTC).replace(tzinfo=None)
    git = git_version()

    path = resolve(cfg.journal)
    # a simulação usa o que estiver guardado, mas não grava nada (nem no cache)
    cache = PanelCache(resolve(cfg.cache_dir), writable=not simulate) if cfg.cache_dir else None
    if rebuild and not simulate and path.exists():
        print(f"Cópia do diário antes de refazer o replay: {backup_journal(path)}")
    with Journal.open(path, scratch=simulate) as journal:
        done = decide_now(cfg, journal, rest, market, now_ms, git, redo, cache, rebuild)
        panel = done.panel
        print(f"Sinais da carteira · {brt(now, '%d/%m/%Y %H:%M')} Brasília "
              f"({now:%H:%M} UTC) · código {git}" + (" · SIMULAÇÃO, nada gravado" if simulate
              else ""))  # fmt: skip
        print(f"Painel: {panel.shape[0]:,} h × {len(panel.symbols)} ativos ({done.n_top} mais "
              f"negociados + {done.n_extra} em carteira); "
              f"{int(np.isfinite(panel.open[-1]).sum())} com a barra da hora aberta; "
              f"relógio local {skew:+.1f} s; {time.monotonic() - t0:.0f} s.")  # fmt: skip
        for strategy, (removed, written) in done.rebuilt.items():
            if written:
                print(f"Replay refeito · {strategy}: {removed} apagados, {written} recalculados.")
            else:
                print(f"Replay · {strategy}: nada a refazer (sem decisão em papel).")
        print(fetch_text(done.fetch))
        print(quality_text(done.quality, done.fetch))
        if abs(skew) > 60:
            print(f"! O relógio do computador está {skew:+.0f} s diferente do da Binance "
                  "(os horários acima seguem a Binance).")  # fmt: skip
        for r in done.runs:
            show_run(r, cfg, now)
        for name, start in done.waiting.items():
            print(f"\n== {name} começa no rebalanceamento de {brt(start)} Brasília "
                  "(o registro em papel só começa numa decisão tomada na hora).")  # fmt: skip
        if done.runs:
            price = {sym: float(panel.open[-1, j]) for j, sym in enumerate(panel.symbols)}
            consolidated(done.runs, cfg, capital, market, price)
    if simulate:
        print("\nSimulação: o diário não foi alterado.")
    else:
        print(f"\nDiário: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="sinais")
    parser.add_argument("--loop", action="store_true", help="roda a cada rebalanceamento")
    parser.add_argument("--simular", action="store_true", help="não grava no diário")
    parser.add_argument("--refazer", action="store_true", help="refaz a decisão da hora")
    parser.add_argument("--refazer-replay", action="store_true",
                        help="recalcula a reconstrução anterior ao papel com o painel de agora "
                             "(faz cópia do diário antes)")
    parser.add_argument("--capital", type=float, help="USDT para calcular as quantidades")
    args = parser.parse_args()
    cfg = load_signals_config(args.config)
    capital = args.capital or cfg.capital_usdt

    if not args.loop:
        run_once(cfg, args.simular, args.refazer, capital, args.refazer_replay)
        return

    print("Rodando a cada rebalanceamento. Ctrl+C para parar.")
    while True:
        try:
            run_once(cfg, args.simular, False, capital)
        except Exception:  # noqa: BLE001 - o loop não pode morrer por uma falha de rede
            traceback.print_exc()
            print("Falhou; tento de novo em 2 min.")
            time.sleep(120)
            continue
        now = datetime.now(UTC).replace(tzinfo=None)
        wake = next_run(now, cfg)
        print(f"\nPróxima execução: {brt(wake)} Brasília ({wake:%H:%M} UTC).")
        while (left := (wake - datetime.now(UTC).replace(tzinfo=None)).total_seconds()) > 0:
            time.sleep(min(left, 60))


if __name__ == "__main__":
    main()
