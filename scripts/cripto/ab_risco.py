"""Antes e depois, parte 2: janela da volatilidade, alocação entre estratégias e beta.

Só configuração (nada de código novo): vol_window_days e allocation de sinais.yaml. Mesma
regra do ab_filtros: grade fixada antes de rodar; só vale se melhorar pesquisa E reservado.

    uv run python scripts/iniciar.py cripto ab_risco
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from ab_filtros import BASE, WINDOWS, simulate  # noqa: E402

from neural_finance.features.cross_section import compute_features, range_24h  # noqa: E402
from neural_finance.live.carteira import load_signals_config  # noqa: E402
from neural_finance.venues.binance.config import load_crypto_config  # noqa: E402
from neural_finance.venues.binance.panel import load_panel  # noqa: E402

VOL_WINDOWS = [30, 14, 60]  # dias; 30 é o atual
ALLOCATIONS = {
    "3 iguais (atual)": {"funding_8h": 1 / 3, "funding_24h": 1 / 3, "momentum_30d_8h": 1 / 3},
    "funding_8h + momentum": {"funding_8h": 0.5, "momentum_30d_8h": 0.5},
    "funding_24h + momentum": {"funding_24h": 0.5, "momentum_30d_8h": 0.5},
    "só funding_8h": {"funding_8h": 1.0},
    "só momentum": {"momentum_30d_8h": 1.0},
}


def daily(ts: np.ndarray, net: np.ndarray) -> dict[np.datetime64, float]:
    out: dict = {}
    for t, x in zip(ts.astype("datetime64[D]"), net, strict=True):
        out[t] = out.get(t, 0.0) + x
    return out


def describe(days: dict, a: str, b: str) -> str:
    keys = sorted(k for k in days if np.datetime64(a) <= k < np.datetime64(b))
    x = np.array([days[k] for k in keys])
    if len(x) < 3 or x.std(ddof=1) == 0:
        return "n/d"
    eq = np.cumsum(x)
    dd = (np.maximum.accumulate(np.maximum(eq, 0)) - eq).max()
    vol, sharpe = x.std(ddof=1) * np.sqrt(365), x.mean() / x.std(ddof=1) * np.sqrt(365)
    return (f"média/dia {x.mean() * 1e4:+5.1f} pb · vol {vol * 100:4.1f}% a.a. · "
            f"S {sharpe:+4.1f} · queda {dd * 100:4.1f}%")


def main() -> None:
    cfg = load_signals_config()
    data = load_crypto_config()
    symbols = json.loads((data.root / "_universe" / "candidates.json").read_text())["candidates"]
    panel = load_panel(data.root, symbols, date(2022, 6, 1), date(2026, 12, 1))
    feats = {**compute_features(panel), "range_24h": range_24h(panel)}
    btc = panel.close[:, panel.symbols.index("BTCUSDT")]
    btc_day = {}
    for t, r in zip(panel.hours.astype("datetime64[D]")[1:], np.diff(np.log(btc)), strict=True):
        btc_day[t] = btc_day.get(t, 0.0) + (0.0 if not np.isfinite(r) else r)

    print("== Janela da volatilidade (alvo 20% a.a.): vol realizada, Sharpe e queda por janela")
    for vw in VOL_WINDOWS:
        c = cfg.model_copy(update={"vol_window_days": vw})
        total: dict = {}
        for name in cfg.strategies:
            ts, net, _ = simulate(panel, feats, c, name, BASE)
            for k, v in daily(ts, net).items():
                total[k] = total.get(k, 0.0) + v / 3
        print(f" janela {vw:>2} d")
        for w, (a, b) in WINDOWS.items():
            print(f"    {w:<9} {describe(total, a, b)}")

    print("\n== Alocação entre as estratégias (janela de vol. atual)")
    nets = {n: daily(*simulate(panel, feats, cfg, n, BASE)[:2]) for n in cfg.strategies}
    for label, alloc in ALLOCATIONS.items():
        total = {}
        for n, share in alloc.items():
            for k, v in nets[n].items():
                total[k] = total.get(k, 0.0) + v * share
        print(f" {label}")
        for w, (a, b) in WINDOWS.items():
            print(f"    {w:<9} {describe(total, a, b)}")

    print("\n== Beta ao BTC (retorno diário líquido da estratégia contra o log-retorno do BTC)")
    for n in cfg.strategies:
        for w, (a, b) in (("pesquisa", WINDOWS["pesquisa"]), ("reservado", WINDOWS["reservado"])):
            lo, hi = np.datetime64(a), np.datetime64(b)
            ks = sorted(k for k in nets[n] if lo <= k < hi and k in btc_day)
            y = np.array([nets[n][k] for k in ks])
            x = np.array([btc_day[k] for k in ks])
            beta = np.cov(x, y)[0, 1] / x.var(ddof=1)
            print(f" {n:<16}{w:<10} beta {beta:+.3f} · correlação {np.corrcoef(x, y)[0, 1]:+.2f}")


if __name__ == "__main__":
    main()
