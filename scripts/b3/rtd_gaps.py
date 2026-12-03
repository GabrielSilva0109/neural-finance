"""Mostra os buracos de gravação de um dia (padrão: hoje).

uv run python scripts/b3/rtd_gaps.py
uv run python scripts/b3/rtd_gaps.py --dia 2026-12-01
"""

from __future__ import annotations

import argparse
import json
from datetime import date, timedelta

import polars as pl

from neural_finance.venues.b3.calendar import is_trading_day
from neural_finance.venues.b3.config import load_data_config
from neural_finance.venues.b3.recorder import B3_TZ, day_folder, find_gaps


def main() -> None:
    cfg = load_data_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dia", type=date.fromisoformat, default=date.today())
    day = parser.parse_args().dia

    folder = day_folder(cfg.root, cfg.series, day)
    if not is_trading_day(day):
        print(f"{day}: não é dia de pregão.")
        return
    parts = sorted(folder.glob("part-*.parquet"))
    if not parts:
        print(f"{day}: DIA SEM GRAVAÇÃO ({folder}).")
        return
    df = pl.concat([pl.read_parquet(p) for p in parts]).sort("recv_ts")
    gaps = find_gaps(
        df["recv_ts"].to_list(),
        cfg.session.start,
        cfg.session.end,
        timedelta(seconds=cfg.gaps.max_silence_seconds),
    )
    invalid = df.filter(pl.col("invalid") != "").height if "invalid" in df.columns else 0
    print(f"{day}: {df.height} leituras, {invalid} com campo em erro, {len(gaps)} buracos.")
    for g in gaps:
        print(
            f"  {g.start.astimezone(B3_TZ):%H:%M:%S} → {g.end.astimezone(B3_TZ):%H:%M:%S}"
            f"  ({g.seconds:.0f} s)"
        )
    events = folder / "events.jsonl"
    if events.exists():
        print("Eventos:")
        for line in events.read_text(encoding="utf-8").splitlines():
            e = json.loads(line)
            print(f"  {e['ts'][11:19]}  {e['kind']:<12} {e['detail']}")


if __name__ == "__main__":
    main()
