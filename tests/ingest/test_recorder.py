from datetime import UTC, datetime

import polars as pl
import pytest

from neural_finance.ingest.recorder import B3_TZ, SnapshotRecorder

FIELDS = ["ULT", "NEG", "OCP"]


def at(hour: int, minute: int, second: int = 0, day: int = 30) -> datetime:
    """Horário de Brasília convertido para UTC, como o gravador recebe."""
    return datetime(2026, 11, day, hour, minute, second, tzinfo=B3_TZ).astimezone(UTC)


def test_state_carries_forward_and_keeps_raw_text(tmp_path):
    rec = SnapshotRecorder(tmp_path, "WINZ26", FIELDS)
    rec.update({"ULT": "151.250", "NEG": 10}, at(10, 0))
    rec.update({"OCP": "151.245"}, at(10, 0, 1))
    (path,) = rec.flush()

    df = pl.read_parquet(path)
    assert path.parent.name == "date=2026-11-30"
    assert path.parent.parent.name == "WIN"
    assert df["ULT"].to_list() == ["151.250", "151.250"]
    assert df["NEG"].to_list() == ["10", "10"]
    assert df["OCP"].to_list() == [None, "151.245"]
    assert df["changed"].to_list() == ["NEG,ULT", "OCP"]
    assert rec.rows_written == 2


def test_flush_splits_rows_by_trading_day(tmp_path):
    rec = SnapshotRecorder(tmp_path, "WINZ26", FIELDS)
    rec.update({"ULT": "1"}, at(23, 59, 59, day=29))
    rec.update({"ULT": "2"}, at(9, 0, 0, day=30))
    paths = rec.flush()
    assert [p.parent.name for p in paths] == ["date=2026-11-29", "date=2026-11-30"]


def test_flush_happens_automatically_after_n_rows(tmp_path):
    rec = SnapshotRecorder(tmp_path, "WINZ26", FIELDS, flush_rows=2)
    rec.update({"ULT": "1"}, at(10, 0))
    rec.update({"ULT": "2"}, at(10, 1))
    assert rec.rows_written == 2
    assert rec.flush() == []


def test_naive_timestamp_is_rejected(tmp_path):
    rec = SnapshotRecorder(tmp_path, "WINZ26", FIELDS)
    with pytest.raises(ValueError):
        rec.update({"ULT": "1"}, datetime(2026, 11, 30, 10, 0))
