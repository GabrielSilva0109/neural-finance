"""Antes e depois: filtros de qualidade do universo, teto de funding e stop por posição.

Refaz as 3 estratégias aprovadas (configs/cripto/sinais.yaml) sobre o histórico oficial da
Binance com as MESMAS funções do ao vivo (eligible, cross_rank, forward_*, iter_portfolio),
variando um ajuste de cada vez e a combinação. A grade abaixo foi fixada ANTES de rodar:
não acrescentar variantes depois de ver o resultado (seria ajustar no teste).

Janelas: pesquisa (2023-01 a 2026-05, a que aprovou a estratégia), reservado (2026-06 a
2026-11) e a do replay do diário (a partir de 15/10/2026). Um ajuste só é bem-vindo se
melhorar a pesquisa E o reservado; a janela do replay serve para conferir que ele resolve o
que apareceu nos relatórios (ela é a janela em que o problema foi visto, então sozinha não
prova nada).

    uv run python scripts/iniciar.py cripto ab_filtros
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, replace
from datetime import date

import numpy as np

from neural_finance.backtest.portfolio import iter_portfolio
from neural_finance.features.cross_section import (
    cap_extremes,
    compute_features,
    cross_rank,
    eligible,
    forward_returns,
    forward_stops,
    range_24h,
)
from neural_finance.live.carteira import SignalsConfig, load_signals_config
from neural_finance.venues.binance.config import load_crypto_config
from neural_finance.venues.binance.panel import Panel, load_panel

WINDOWS = {
    "pesquisa": ("2023-01-01", "2026-06-01"),
    "reservado": ("2026-06-01", "2026-12-01"),
    "replay": ("2026-10-15", "2026-12-01"),
}


@dataclass(frozen=True)
class Variant:
    name: str
    age_days: int = 60  # histórico mínimo (a config atual: 60)
    min_liquidity: float | None = None  # USDT em 30 dias
    funding_cap: float | None = None  # |funding 72h| máximo (só estratégias de funding)
    stop8: float | None = None  # stop das estratégias de 8 h
    stop24: float | None = None  # stop da estratégia de 24 h
    range_cap: float | None = None  # fora do universo se a faixa de preço de 24 h passar disso


BASE = Variant("base")
GRID = [
    BASE,
    replace(BASE, name="idade 120 d", age_days=120),
    replace(BASE, name="idade 180 d", age_days=180),
    replace(BASE, name="liquidez 0,5 bi", min_liquidity=0.5e9),
    replace(BASE, name="liquidez 2 bi", min_liquidity=2e9),
    replace(BASE, name="teto funding 0,5%", funding_cap=0.005),
    replace(BASE, name="teto funding 1%", funding_cap=0.01),
    replace(BASE, name="stop 4% / 8%", stop8=0.04, stop24=0.08),
    replace(BASE, name="stop 6% / 12%", stop8=0.06, stop24=0.12),
    # combinação fixada antes: um valor médio de cada ajuste
    # rodada 2 (05/12/2026), depois do caso EVAA (-68% em 8 h, 3 períodos seguidos). Fixada antes:
    replace(BASE, name="guarda 24h 50%", range_cap=0.5),
    replace(BASE, name="guarda 24h 100%", range_cap=1.0),
    Variant("GUARDA50+STOP", range_cap=0.5, stop8=0.06, stop24=0.12),
    Variant("COMBO", age_days=120, min_liquidity=0.5e9, funding_cap=0.01, stop8=0.06, stop24=0.12),
]


def simulate(
    panel: Panel, feats: dict, cfg: SignalsConfig, name: str, v: Variant
) -> tuple[np.ndarray, np.ndarray, int]:
    """(ts, líquido por período, posições paradas) da estratégia no painel inteiro."""
    s = cfg.strategies[name]
    h = s.horizon_h
    ep = panel.hours.astype("datetime64[h]").astype("int64")
    slots = np.flatnonzero((ep - cfg.rebalance_hour) % h == 0)
    slots = slots[(slots >= 60 * 24) & (slots + h < len(panel.hours))]
    mask = eligible(panel, slots, cfg.universe_top, v.age_days * 24, v.min_liquidity)
    value = feats[s.feature][slots]
    mask = cap_extremes(feats["range_24h"][slots], mask, v.range_cap)
    if s.feature.startswith("funding"):
        mask = cap_extremes(value, mask, v.funding_cap)
    score = s.sign * cross_rank(value, mask)
    ret, fund = forward_returns(panel, slots, h)
    stop = v.stop24 if h >= 24 else v.stop8
    stops = forward_stops(panel, slots, h, stop) if stop else None
    steps = list(iter_portfolio(
        panel.hours[slots], score, mask, ret, fund, cfg.k, cfg.cost_per_side, cfg.k_exit,
        cfg.target_vol, cfg.periods_per_year(name), cfg.vol_window(name), cfg.prior_vol,
        stops=stops,
    ))  # fmt: skip
    ts = np.array([x.ts for x in steps])
    net = np.array([x.net for x in steps])
    return ts, net, sum(x.stopped for x in steps)


def stats(net: np.ndarray, per_year: float) -> tuple[int, float, float, float, float, float]:
    """(períodos, média, t, Sharpe anual, queda máxima, pior período) de uma série por período."""
    n = len(net)
    if n < 2 or net.std(ddof=1) == 0:
        return n, 0.0, 0.0, 0.0, 0.0, 0.0
    sd = net.std(ddof=1)
    equity = np.cumsum(net)
    dd = float((np.maximum.accumulate(np.maximum(equity, 0)) - equity).max())
    return n, float(net.mean()), float(net.mean() / (sd / np.sqrt(n))), float(
        net.mean() / sd * np.sqrt(per_year)), dd, float(net.min())  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="sinais")
    parser.add_argument("--desde", type=date.fromisoformat, default=date(2022, 6, 1))
    parser.add_argument("--saida", default=None, help="grava o resultado em JSON")
    args = parser.parse_args()
    cfg = load_signals_config(args.config)
    data = load_crypto_config()
    t0 = time.monotonic()
    symbols = json.loads((data.root / "_universe" / "candidates.json").read_text())["candidates"]
    panel = load_panel(data.root, symbols, args.desde, date(2026, 12, 1))
    feats = {**compute_features(panel), "range_24h": range_24h(panel)}
    print(f"Painel: {panel.shape[0]:,} h × {panel.shape[1]} ativos, de {args.desde} a "
          f"{str(panel.hours[-1])[:10]} ({time.monotonic() - t0:.0f} s)\n")  # fmt: skip

    out: dict = {}
    for name in cfg.strategies:
        per_year = cfg.periods_per_year(name)
        print(f"== {name}  (líquido por período, em %; t contra zero; S = Sharpe anual)")
        head = f"{'variante':<20}" + "".join(
            f"| {w:<9} n    média     t     S   queda  pior " for w in WINDOWS
        ) + "| paradas"
        print(head)
        for v in GRID:
            ts, net, stopped = simulate(panel, feats, cfg, name, v)
            cells, rec = [], {}
            for w, (a, b) in WINDOWS.items():
                sel = (ts >= np.datetime64(a, "ms")) & (ts < np.datetime64(b, "ms"))
                n, mean, t, sharpe, dd, worst = stats(net[sel], per_year)
                cells.append(f"| {'':<9} {n:<4} {mean * 100:+7.3f} {t:+5.1f} {sharpe:+5.1f} "
                             f"{dd * 100:5.1f}% {worst * 100:+5.1f}% ")  # fmt: skip
                rec[w] = {"n": n, "mean": mean, "t": t, "sharpe": sharpe, "dd": dd, "worst": worst}
            print(f"{v.name:<20}" + "".join(cells) + f"| {stopped}")
            out.setdefault(name, {})[v.name] = rec
        print()
    if args.saida:
        with open(args.saida, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
    print(f"({time.monotonic() - t0:.0f} s)")


if __name__ == "__main__":
    main()
