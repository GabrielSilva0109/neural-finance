"""Mostra os buracos da gravação ao vivo de um dia UTC (padrão: hoje).

uv run python scripts/cripto/binance_gaps.py
uv run python scripts/cripto/binance_gaps.py --dia 2026-12-02 --pares BTCUSDT
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime, timedelta

import polars as pl

from neural_finance.venues.binance.config import load_crypto_config
from neural_finance.venues.binance.recorder import find_gaps


def main() -> None:
    cfg = load_crypto_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dia", type=datetime.fromisoformat, default=datetime.now(UTC))
    parser.add_argument("--pares", nargs="+", default=cfg.symbols)
    args = parser.parse_args()
    day = args.dia.date()
    silence = timedelta(seconds=cfg.gaps.max_silence_seconds)

    for sym in args.pares:
        folder = cfg.root / sym.upper() / "aggTrade" / f"date={day.isoformat()}"
        parts = sorted(folder.glob("part-*.parquet"))
        if not parts:
            print(f"{sym} {day}: SEM GRAVAÇÃO.")
            continue
        times = pl.concat([pl.read_parquet(p, columns=["event_ms"]) for p in parts])
        gaps = find_gaps(times["event_ms"].to_list(), day, silence)
        print(f"{sym} {day} (UTC): {times.height} negócios, {len(gaps)} buracos.")
        for a, b in gaps:
            print(f"  {a:%H:%M:%S} → {b:%H:%M:%S}  ({(b - a).total_seconds():.0f} s)")

    events = cfg.root / "_events" / f"date={day.isoformat()}" / "events.jsonl"
    if events.exists():
        print("Eventos:")
        for line in events.read_text(encoding="utf-8").splitlines():
            e = json.loads(line)
            print(f"  {e['ts'][11:19]}  {e['kind']:<12} {e['detail']}")


if __name__ == "__main__":
    main()
