"""Baixa o histórico oficial da Binance (data.binance.vision) para data/raw/binance/um/.

Retoma de onde parou: arquivos já baixados são pulados.
    uv run python scripts/cripto/binance_history.py                       # tudo da config
    uv run python scripts/cripto/binance_history.py --pares BTCUSDT --tipos klines_1m
    uv run python scripts/cripto/binance_history.py --desde 2026-11-01 --ate 2026-11-30
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

from neural_finance.venues.binance.config import load_crypto_config
from neural_finance.venues.binance.history import COLUMNS, download, files_for


def main() -> None:
    cfg = load_crypto_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pares", nargs="+", default=cfg.symbols)
    parser.add_argument("--tipos", nargs="+", default=cfg.history.kinds, choices=list(COLUMNS))
    parser.add_argument("--desde", type=date.fromisoformat, default=cfg.history.start)
    parser.add_argument("--ate", type=date.fromisoformat, default=date.today() - timedelta(1))
    parser.add_argument("--paralelo", type=int, default=4, help="downloads simultâneos")
    args = parser.parse_args()

    jobs = [
        f
        for sym in args.pares
        for kind in args.tipos
        for f in files_for(kind, sym.upper(), args.desde, args.ate)
    ]
    print(f"{len(jobs)} arquivos de {args.desde} a {args.ate}.")
    counts: dict[str, int] = {}
    with ThreadPoolExecutor(args.paralelo) as pool:
        futures = {pool.submit(download, f, cfg.history_url, cfg.root): f for f in jobs}
        for i, (fut, f) in enumerate(futures.items(), 1):
            try:
                status = fut.result()
            except Exception as exc:  # noqa: BLE001
                status = "erro"
                print(f"  erro em {f.symbol} {f.kind} {f.period}: {exc}")
            counts[status] = counts.get(status, 0) + 1
            if status == "ausente":
                print(f"  não publicado: {f.symbol} {f.kind} {f.period}")
            if i % 50 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)}  {counts}")


if __name__ == "__main__":
    main()
