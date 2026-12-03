"""Gravação do WebSocket em data/raw/binance/um/<PAR>/<tipo>/date=AAAA-MM-DD/part-*.parquet.

O dia é o dia UTC do horário da bolsa (event_ms), como nos arquivos da data.binance.vision.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl

SCHEMAS: dict[str, dict[str, Any]] = {
    "aggTrade": {
        "event_ms": pl.Int64, "trade_ms": pl.Int64, "agg_id": pl.Int64, "price": pl.Utf8,
        "qty": pl.Utf8, "first_id": pl.Int64, "last_id": pl.Int64, "buyer_maker": pl.Boolean,
    },
    "bookTicker": {
        "event_ms": pl.Int64, "trade_ms": pl.Int64, "update_id": pl.Int64, "bid": pl.Utf8,
        "bid_qty": pl.Utf8, "ask": pl.Utf8, "ask_qty": pl.Utf8,
    },
    "markPrice": {
        "event_ms": pl.Int64, "mark": pl.Utf8, "index": pl.Utf8, "funding_rate": pl.Utf8,
        "next_funding_ms": pl.Int64,
    },
}  # fmt: skip


def ms_to_utc(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000, UTC)


class StreamRecorder:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.rows_written = 0
        self.received: dict[str, int] = defaultdict(int)
        self._rows: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        self._seq = 0

    def add(self, kind: str, row: dict[str, Any], recv_ms: int) -> None:
        if kind not in SCHEMAS:
            raise ValueError(f"tipo desconhecido: {kind}")
        self._rows[(row["symbol"], kind)].append(
            {"recv_ms": recv_ms, **{k: row[k] for k in SCHEMAS[kind]}}
        )
        self.received[kind] += 1

    def flush(self) -> list[Path]:
        written = []
        for (symbol, kind), rows in self._rows.items():
            by_day: dict[date, list[dict[str, Any]]] = defaultdict(list)
            for r in rows:
                by_day[ms_to_utc(r["event_ms"]).date()].append(r)
            for day, day_rows in sorted(by_day.items()):
                folder = self.root / symbol / kind / f"date={day.isoformat()}"
                folder.mkdir(parents=True, exist_ok=True)
                self._seq += 1
                first = ms_to_utc(day_rows[0]["event_ms"])
                path = folder / f"part-{first:%H%M%S%f}-{self._seq:05d}.parquet"
                schema = {"recv_ms": pl.Int64, **SCHEMAS[kind]}
                pl.DataFrame(day_rows, schema=schema, orient="row").write_parquet(path)
                written.append(path)
                self.rows_written += len(day_rows)
        self._rows.clear()
        return written


def write_event(root: Path, kind: str, ts: datetime, detail: str = "") -> None:
    """Início, queda, reconexão e fim da gravação em <root>/_events/date=.../events.jsonl."""
    folder = root / "_events" / f"date={ts.astimezone(UTC).date().isoformat()}"
    folder.mkdir(parents=True, exist_ok=True)
    line = {"ts": ts.astimezone(UTC).isoformat(), "kind": kind, "detail": detail}
    with (folder / "events.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")


def find_gaps(
    times_ms: Sequence[int],
    day: date,
    max_silence: timedelta = timedelta(seconds=10),
    now: datetime | None = None,
) -> list[tuple[datetime, datetime]]:
    """Trechos de um dia UTC (24 h, ou até `now` se for hoje) sem mensagem por mais que
    `max_silence`."""
    start = datetime(day.year, day.month, day.day, tzinfo=UTC)
    end = min(start + timedelta(days=1), now or datetime.now(UTC))
    points = [start, *sorted(ms_to_utc(t) for t in times_ms), end]
    return [(a, b) for a, b in zip(points, points[1:], strict=False) if b - a > max_silence]
