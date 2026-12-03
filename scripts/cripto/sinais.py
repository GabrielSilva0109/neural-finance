"""Sinais da carteira de perpétuos (fase 3): só sinais, sem ordem automática e sem chave.

Roda nos rebalanceamentos (01, 09 e 17 UTC = 22h, 06h e 14h em Brasília), grava cada
decisão no diário e mostra as posições e as ordens para você executar na Binance.

    uv run python scripts/iniciar.py cripto sinais              # uma vez, agora
    uv run python scripts/iniciar.py cripto sinais --loop       # fica rodando a cada 8 h
    uv run python scripts/iniciar.py cripto sinais --simular    # mostra sem gravar no diário
    uv run python scripts/iniciar.py cripto sinais --capital 5000
"""

from __future__ import annotations

import argparse
import subprocess
import time
import traceback
from datetime import UTC, datetime, timedelta

import numpy as np

from neural_finance.config import PROJECT_ROOT, resolve
from neural_finance.journal.store import Holding, Journal
from neural_finance.live.carteira import (
    Prepared,
    Run,
    SignalsConfig,
    load_signals_config,
    net_weights,
    next_run,
    run_strategy,
    slot_at,
)
from neural_finance.venues.binance.config import load_crypto_config
from neural_finance.venues.binance.live import (
    Market,
    Rest,
    fetch_market,
    live_panel,
    server_time_ms,
    top_by_volume,
)

BRT = timedelta(hours=-3)  # Brasília, sem horário de verão
FEATURE_LABELS = {"funding_72h": "funding 72h", "mom_720h": "retorno 30d"}


def feature_text(feature: str, value: float | None) -> str:
    if value is None:
        return "-"
    if feature.startswith("mom_"):  # log-retorno: mostra o retorno simples
        return pct(float(np.expm1(value)), 1)
    return pct(value, 3)


def git_version() -> str:
    def git(*args: str) -> str:
        out = subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True)
        return out.stdout.strip()

    try:
        head = git("rev-parse", "--short", "HEAD") or "?"
        return head + ("+mod" if git("status", "--porcelain", "--untracked-files=no") else "")
    except OSError:
        return "?"


def brt(ts: datetime, fmt: str = "%d/%m %H:%M") -> str:
    return (ts + BRT).strftime(fmt)


def pct(x: float | None, digits: int = 2) -> str:
    return "   n/d" if x is None or not np.isfinite(x) else f"{x * 100:+.{digits}f}%"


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


def combined_weights(
    runs: list[Run], alloc: dict[str, float], min_share: float
) -> tuple[dict[str, float], dict[str, float], set[str]]:
    """(alvo, antes, anulados) por ativo, somando as estratégias com o peso de cada uma."""
    current = max(r.ts for r in runs)  # rebalanceamento desta execução
    books_now, books_before = [], []
    for r in runs:
        a = alloc.get(r.strategy, 0.0)
        # estratégia que não rebalanceia agora (ex.: a de 24 h às 09 UTC) só mantém
        prev: list[Holding] = r.previous if r.ts == current else r.holdings
        books_now.append((a, r.holdings))
        books_before.append((a, prev))
    target, cancelled = net_weights(books_now, min_share)
    before, _ = net_weights(books_before, min_share)  # o que se anulava antes não foi operado
    return target, before, cancelled


def consolidated(
    runs: list[Run], cfg: SignalsConfig, capital: float, market: Market, price: dict[str, float]
) -> None:
    target, before, cancelled = combined_weights(runs, cfg.allocation, cfg.net_min_share)
    symbols = sorted(set(target) | set(before), key=lambda s: -abs(target.get(s, 0.0)))
    split = " · ".join(f"{k} {v * 100:.0f}%" for k, v in cfg.allocation.items())
    print(f"\n== Ordens consolidadas · capital {capital:,.0f} USDT · {split}")
    print("   ativo              alvo USDT   quantidade alvo     mudança USDT   preço")
    small, need = 0, 0.0
    for s in symbols:
        w, w0 = target.get(s, 0.0), before.get(s, 0.0)
        if w == 0 and w0 == 0:
            continue
        spec, px = market.specs.get(s), price.get(s, float("nan"))
        notional, change = w * capital, (w - w0) * capital
        if spec is None or not np.isfinite(px):
            print(f"   {s:<16} {notional:>+11.2f}   fora de negociação: zerar pela Binance")
            continue
        qty = spec.floor_qty(abs(notional) / px)
        below = w != 0 and not spec.is_valid_order(px, qty)
        small += below
        if w != 0:
            need = max(need, float(spec.min_notional) / abs(w) * 1.05)
        signed = -qty if w < 0 and qty else qty
        move = "mantém" if np.isclose(change, 0, atol=1e-9) else f"{change:>+12.2f}"
        print(f"   {s:<16} {notional:>+11.2f}   {str(signed):>15}   {move:>14}  {px:>10.6g}"
              + ("  < mínimo" if below else ""))  # fmt: skip
    if cancelled:
        print(f"   Não operar, as estratégias se anulam: {', '.join(sorted(cancelled))}")
    if small:
        print(f"   ! {small} posição(ões) abaixo do valor mínimo de ordem da Binance. "
              f"Capital para todas passarem: ~{need:,.0f} USDT.")  # fmt: skip
    print("   Quantidades no preço de abertura da hora; confira o preço na hora de executar.")


def run_once(cfg: SignalsConfig, simulate: bool, redo: bool, capital: float) -> None:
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
    with Journal.open(path, scratch=simulate) as journal:
        held = journal.held_symbols()
        top = top_by_volume(rest.get("/fapi/v1/ticker/24hr"), market.tradable, cfg.prefilter_top)
        extra = sorted(held - set(top))
        symbols = top + extra
        panel = live_panel(rest, symbols, cfg.panel_days * 24, now_ms)
        prep = Prepared.build(panel, market.tradable)
        opened = int(np.isfinite(panel.open[-1]).sum())

        print(f"Sinais da carteira · {brt(now, '%d/%m/%Y %H:%M')} Brasília "
              f"({now:%H:%M} UTC) · código {git}" + (" · SIMULAÇÃO, nada gravado" if simulate
              else ""))  # fmt: skip
        print(f"Painel: {panel.shape[0]:,} h × {len(symbols)} ativos ({len(top)} mais negociados"
              f" + {len(extra)} em carteira); {opened} com a barra da hora aberta; "
              f"relógio local {skew:+.1f} s; {time.monotonic() - t0:.0f} s.")  # fmt: skip

        runs, waiting = [], []
        for name, s in cfg.strategies.items():
            with journal.transaction():
                if redo:
                    journal.delete_from(name, slot_at(now, s.horizon_h, cfg.rebalance_hour))
                run = run_strategy(journal, cfg, name, prep, now, git)
            if run is None:
                start = slot_at(now, s.horizon_h, cfg.rebalance_hour) + timedelta(hours=s.horizon_h)
                waiting.append(f"{name} começa no rebalanceamento de {brt(start)} Brasília")
            else:
                runs.append(run)
        if abs(skew) > 60:
            print(f"! O relógio do computador está {skew:+.0f} s diferente do da Binance "
                  "(os horários acima seguem a Binance).")  # fmt: skip
        for r in runs:
            show_run(r, cfg, now)
        for w in waiting:
            print(f"\n== {w} (o registro em papel só começa numa decisão tomada na hora).")
        if runs:
            price = {sym: float(panel.open[-1, j]) for j, sym in enumerate(panel.symbols)}
            consolidated(runs, cfg, capital, market, price)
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
    parser.add_argument("--capital", type=float, help="USDT para calcular as quantidades")
    args = parser.parse_args()
    cfg = load_signals_config(args.config)
    capital = args.capital or cfg.capital_usdt

    if not args.loop:
        run_once(cfg, args.simular, args.refazer, capital)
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
