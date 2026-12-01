from neural_finance.ingest.rtd import FIELDS, pairs_from_refresh, topic


def test_topic_for_futures_and_stocks():
    assert topic("WINZ26", "ULT") == ("WINZ26_F_0", "ULT")
    assert topic("PETR4", "OCP", exchange="B") == ("PETR4_B_0", "OCP")


def test_pairs_from_refresh_uses_ids_row_and_values_row():
    data = ((3, 7, 9), ("151.250", 1520, None))
    assert pairs_from_refresh(3, data) == [(3, "151.250"), (7, 1520), (9, None)]


def test_pairs_from_refresh_two_topics_is_not_ambiguous():
    assert pairs_from_refresh(2, ((1, 2), ("a", "b"))) == [(1, "a"), (2, "b")]


def test_pairs_from_refresh_empty():
    assert pairs_from_refresh(0, ()) == []
    assert pairs_from_refresh(0, None) == []


def test_fields_cover_what_the_bars_need():
    assert {"ULT", "NEG", "QTT", "OCP", "OVD", "HOR"} <= FIELDS.keys()
