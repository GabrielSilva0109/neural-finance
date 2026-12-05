"""Baixa o posicionamento (metrics) só dos ativos que a carteira de fato usa.

Os metrics (open interest, long/short, razão do volume agressor, a cada 5 min) saem em um
arquivo por dia e por ativo. Para os 387 candidatos seriam mais de 300 mil arquivos; por isso
só entram os que ficam entre os `universe_top` maiores em algum rebalanceamento, e só nos dias
em que isso vale, mais uma folga para as janelas das features (7 dias).

Não baixa nada do período reservado: termina um dia antes de `holdout_start`.
Retoma de onde parou (o que já existe é pulado).

    uv run python scripts/iniciar.py cripto metrics --listar
    uv run python scripts/iniciar.py cripto metrics --config carteira_r6
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from binance_universe import fetch  # noqa: E402
from carteira import grid_rows  # noqa: E402

from neural_finance.config import CONFIGS, load_yaml  # noqa: E402
from neural_finance.features.cross_section import eligible  # noqa: E402
from neural_finance.venues.binance.config import load_crypto_config  # noqa: E402
from neural_finance.venues.binance.history import HistoryFile, KeepAliveGet  # noqa: E402
from neural_finance.venues.binance.panel import load_panel  # noqa: E402


def needed_days(cfg: dict, root: Path, margin_days: int) -> dict[str, list[date]]:
    """Dias de metrics de cada ativo: os dias em que ele está no universo, mais a folga."""
    panel_start = date.fromisoformat(str(cfg["panel_start"]))
    holdout = date.fromisoformat(str(cfg["holdout_start"]))
    symbols = json.loads((root / "_universe" / "candidates.json").read_text())["candidates"]
    panel = load_panel(root, symbols, panel_start, holdout)
    rows = grid_rows(panel, panel_start + timedelta(days=60), 8, cfg["rebalance_hour"])
    mask = eligible(panel, rows, cfg["universe_top"], cfg["min_history_days"] * 24)
    day_of_row = panel.hours[rows].astype("datetime64[D]")  # .tolist() devolve datetime.date
    last_day = holdout - timedelta(days=1)
    out: dict[str, list[date]] = {}
    for j, symbol in enumerate(panel.symbols):
        used = set(day_of_row[mask[:, j]].tolist())
        if not used:
            continue
        days: set[date] = set()
        for d in used:
            days.update(d - timedelta(days=k) for k in range(margin_days + 1))
        out[symbol] = sorted(d for d in days if panel_start <= d <= last_day)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    latest = max(p.stem for p in (CONFIGS / "cripto").glob("carteira_r*.yaml"))
    parser.add_argument("--config", default=latest)
    parser.add_argument("--folga", type=int, default=8, help="dias antes de cada dia no universo")
    parser.add_argument("--paralelo", type=int, default=64, help="conexões (uma por thread)")
    parser.add_argument("--listar", action="store_true", help="só conta, não baixa")
    args = parser.parse_args()
    data = load_crypto_config()
    cfg = load_yaml("cripto", args.config)

    days = needed_days(cfg, data.root, args.folga)
    jobs = [HistoryFile("metrics", s, d.isoformat()) for s, ds in days.items() for d in ds]
    todo = [f for f in jobs if not f.target(data.root).exists()]
    print(
        f"[{args.config}] {len(days)} ativos entram no universo em algum rebalanceamento "
        f"(de 387 candidatos). Metrics: {len(jobs):,} arquivos, {len(jobs) - len(todo):,} "
        f"já baixados, {len(todo):,} a baixar. Fim em {cfg['holdout_start']} (exclusivo)."
    )
    if args.listar:
        return
    # são dezenas de milhares de arquivos de 15 kB: reaproveitar a conexão é o que mais acelera
    fetch(todo, data.history_url, data.root, args.paralelo, "metrics", get=KeepAliveGet())


if __name__ == "__main__":
    main()
