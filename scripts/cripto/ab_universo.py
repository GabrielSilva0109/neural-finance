"""Quão grande precisa ser o painel ao vivo para o replay não ficar enviesado?

O ao vivo monta o painel com as `prefilter_top` moedas de maior volume em 24 h DE AGORA e
reconstrói o passado nele. Moeda que estava entre as 30 maiores no passado e hoje não está
entre as K maiores fica de fora do replay, e moeda que só subiu agora entra. Aqui o painel
completo (as candidatas do histórico oficial) é a referência, e cada K é medido contra ela:

- cobertura: fração das 30 moedas elegíveis da referência que o painel de K também tem, em
  média nos rebalanceamentos da janela;
- retorno líquido médio por período de cada estratégia, que deve se aproximar da referência.

Grade fixada ANTES de rodar: K em {80, 120, 200, 300}; K escolhido = o menor com cobertura
média >= 95% na janela do replay.

    uv run python scripts/iniciar.py cripto ab_universo
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from ab_filtros import BASE, simulate  # noqa: E402

from neural_finance.features.cross_section import (  # noqa: E402
    compute_features,
    eligible,
    range_24h,
)
from neural_finance.live.carteira import load_signals_config  # noqa: E402
from neural_finance.venues.binance.config import load_crypto_config  # noqa: E402
from neural_finance.venues.binance.panel import Panel, load_panel  # noqa: E402

GRID = [80, 120, 200, 300]
WINDOWS = {"replay": ("2026-10-15", "2026-12-01"), "6 meses": ("2026-06-01", "2026-12-01")}


def subset(p: Panel, cols: np.ndarray) -> Panel:
    return Panel(
        p.hours, [p.symbols[j] for j in cols], p.open[:, cols], p.close[:, cols],
        p.quote_volume[:, cols], p.taker_buy_quote[:, cols], p.funding[:, cols],
    )  # fmt: skip


def main() -> None:
    cfg = load_signals_config()
    data = load_crypto_config()
    symbols = json.loads((data.root / "_universe" / "candidates.json").read_text())["candidates"]
    full = load_panel(data.root, symbols, date(2026, 3, 1), date(2026, 12, 1))
    # o que o ao vivo vê: volume das últimas 24 h no fim da janela
    last24 = np.nansum(full.quote_volume[-24:], axis=0)
    order = np.argsort(-last24)
    print(f"Painel de referência: {len(full.symbols)} moedas, {full.shape[0]:,} h\n")

    ep = full.hours.astype("datetime64[h]").astype("int64")
    slots = np.flatnonzero((ep - cfg.rebalance_hour) % 8 == 0)
    slots = slots[slots >= 60 * 24]
    ref_mask = eligible(full, slots, cfg.universe_top, 60 * 24)
    results = {}
    for k in [*GRID, len(full.symbols)]:
        cols = np.sort(order[:k])
        sub = subset(full, cols)
        mask = eligible(sub, slots, cfg.universe_top, 60 * 24)
        feats = {**compute_features(sub), "range_24h": range_24h(sub)}
        row = {}
        for w, (a, b) in WINDOWS.items():
            at = full.hours[slots]
            sel = (at >= np.datetime64(a, "ms")) & (at < np.datetime64(b, "ms"))
            inter = np.array([ref_mask[i, cols][mask[i]].sum() if mask[i].any() else 0
                              for i in np.flatnonzero(sel)])  # fmt: skip
            truth = ref_mask[sel].sum(1).clip(min=1)
            row[w] = {"cobertura": float((inter / truth).mean())}
        for name in cfg.strategies:
            ts, net, _ = simulate(sub, feats, cfg, name, BASE)
            for w, (a, b) in WINDOWS.items():
                s = (ts >= np.datetime64(a, "ms")) & (ts < np.datetime64(b, "ms"))
                row[w][name] = float(net[s].mean() * 100) if s.any() else float("nan")
        results[k] = row
        tag = "referência" if k == len(full.symbols) else f"K={k}"
        print(f"== {tag}")
        for w in WINDOWS:
            r = row[w]
            print(f"   {w:<8} cobertura {r['cobertura'] * 100:5.1f}% · líquido/período: "
                  + " · ".join(f"{n} {r[n]:+.3f}%" for n in cfg.strategies))  # fmt: skip
    ok = [k for k in GRID if results[k]["replay"]["cobertura"] >= 0.95]
    print(f"\nMenor K com cobertura >= 95% no replay: {ok[0] if ok else 'nenhum da grade'}")


if __name__ == "__main__":
    main()
