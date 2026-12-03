from datetime import UTC, datetime, time

import polars as pl
import pytest

from neural_finance.venues.b3.recorder import B3_TZ, EventLog, SnapshotRecorder, find_gaps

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


def test_rtd_error_values_are_marked_but_kept(tmp_path):
    rec = SnapshotRecorder(tmp_path, "WINZ26", FIELDS)
    rec.update({"ULT": "#N/A", "NEG": "5"}, at(10, 0))
    rec.update({"ULT": "151.250"}, at(10, 0, 1))
    (path,) = rec.flush()
    df = pl.read_parquet(path)
    assert df["ULT"].to_list() == ["#N/A", "151.250"]
    # OCP ainda não chegou (None): ausente não é erro.
    assert df["invalid"].to_list() == ["ULT", ""]


def test_event_log_goes_to_the_b3_day_folder(tmp_path):
    log = EventLog(tmp_path, "WIN")
    log.write("disconnected", at(10, 0), "caiu")
    lines = (tmp_path / "rtd" / "WIN" / "date=2026-11-30" / "events.jsonl").read_text("utf-8")
    assert '"kind": "disconnected"' in lines and "caiu" in lines


def test_find_gaps_covers_start_middle_and_end():
    ts = [at(9, 0, 10), at(9, 0, 20), at(9, 5, 0), at(18, 24, 50)]
    gaps = find_gaps(ts, time(9, 0), time(18, 25))
    assert [(g.start.astimezone(B3_TZ).time(), g.end.astimezone(B3_TZ).time()) for g in gaps] == [
        (time(9, 0, 20), time(9, 5, 0)),
        (time(9, 5, 0), time(18, 24, 50)),
    ]


def test_find_gaps_reports_late_start():
    gaps = find_gaps([at(9, 10)], time(9, 0), time(9, 10))
    assert len(gaps) == 1 and gaps[0].seconds == 600


def test_find_gaps_with_no_data_is_empty():
    assert find_gaps([], time(9, 0), time(18, 25)) == []
