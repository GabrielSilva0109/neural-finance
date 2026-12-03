"""Gravação do que chega ao vivo.

Cada leitura do RTD vira uma linha com o estado completo do ativo naquele instante.
Os valores ficam como texto, exatamente como o servidor mandou: a interpretação
(número, data, separador decimal) é feita depois e pode ser refeita, o dado cru não volta.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl

from neural_finance.venues.b3.rtd import is_rtd_error

B3_TZ = ZoneInfo("America/Sao_Paulo")


class SnapshotRecorder:
    """Acumula leituras e grava em data/raw/rtd/<série>/date=AAAA-MM-DD/part-*.parquet."""

    def __init__(
        self,
        root: Path,
        symbol: str,
        fields: Sequence[str],
        series: str | None = None,
        flush_rows: int = 5000,
    ) -> None:
        self.symbol = symbol
        self.fields = list(fields)
        self.base = root / "rtd" / (series or symbol[:3])
        self.flush_rows = flush_rows
        self.rows_written = 0
        self._state: dict[str, str | None] = dict.fromkeys(self.fields)
        self._rows: list[dict[str, Any]] = []
        self._seq = 0
        self._schema = {
            "recv_ts": pl.Datetime("us", "UTC"),
            "symbol": pl.Utf8,
            "changed": pl.Utf8,
            "invalid": pl.Utf8,
            **dict.fromkeys(self.fields, pl.Utf8),
        }

    @property
    def state(self) -> Mapping[str, str | None]:
        return self._state

    def update(self, changes: Mapping[str, Any], recv_ts: datetime) -> None:
        """Aplica as mudanças de uma leitura e registra o estado completo."""
        if recv_ts.tzinfo is None:
            raise ValueError("recv_ts precisa ter fuso horário")
        for field, value in changes.items():
            self._state[field] = None if value is None else str(value)
        self._rows.append(
            {
                "recv_ts": recv_ts,
                "symbol": self.symbol,
                "changed": ",".join(sorted(changes)),
                "invalid": ",".join(f for f, v in self._state.items() if is_rtd_error(v)),
                **self._state,
            }
        )
        if len(self._rows) >= self.flush_rows:
            self.flush()

    def flush(self) -> list[Path]:
        """Grava o que está em memória, um arquivo por dia de pregão."""
        by_day: dict[date, list[dict[str, Any]]] = defaultdict(list)
        for row in self._rows:
            by_day[row["recv_ts"].astimezone(B3_TZ).date()].append(row)
        written = []
        for day, rows in sorted(by_day.items()):
            folder = self.base / f"date={day.isoformat()}"
            folder.mkdir(parents=True, exist_ok=True)
            first = rows[0]["recv_ts"].astimezone(B3_TZ)
            self._seq += 1
            path = folder / f"part-{first:%H%M%S%f}-{self._seq:05d}.parquet"
            pl.DataFrame(rows, schema=self._schema, orient="row").write_parquet(path)
            written.append(path)
            self.rows_written += len(rows)
        self._rows.clear()
        return written


def day_folder(root: Path, series: str, day: date) -> Path:
    return root / "rtd" / series / f"date={day.isoformat()}"


class EventLog:
    """Eventos da gravação (início, queda, reconexão, fim) em date=.../events.jsonl."""

    def __init__(self, root: Path, series: str) -> None:
        self.root = root
        self.series = series

    def write(self, kind: str, ts: datetime, detail: str = "") -> None:
        if ts.tzinfo is None:
            raise ValueError("ts precisa ter fuso horário")
        folder = day_folder(self.root, self.series, ts.astimezone(B3_TZ).date())
        folder.mkdir(parents=True, exist_ok=True)
        line = {"ts": ts.astimezone(B3_TZ).isoformat(), "kind": kind, "detail": detail}
        with (folder / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")


@dataclass(frozen=True)
class Gap:
    start: datetime
    end: datetime

    @property
    def seconds(self) -> float:
        return (self.end - self.start).total_seconds()


def find_gaps(
    timestamps: Sequence[datetime],
    session_start: time,
    session_end: time,
    max_silence: timedelta = timedelta(seconds=30),
) -> list[Gap]:
    """Trechos do pregão sem nenhuma leitura por mais que `max_silence`.

    Considera também o começo (do início do pregão à primeira leitura) e o fim.
    Se não houver leitura nenhuma, não dá para saber o dia: devolve [].
    """
    if not timestamps:
        return []
    local = sorted(t.astimezone(B3_TZ) for t in timestamps)
    day = local[0].date()
    open_ = datetime.combine(day, session_start, B3_TZ)
    close = datetime.combine(day, session_end, B3_TZ)
    points = [open_, *(t for t in local if open_ <= t <= close), close]
    return [Gap(a, b) for a, b in zip(points, points[1:], strict=False) if b - a > max_silence]
