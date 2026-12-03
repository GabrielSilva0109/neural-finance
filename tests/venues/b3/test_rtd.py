from neural_finance.venues.b3.rtd import FIELDS, pairs_from_refresh, topic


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


def test_should_refresh_only_on_notice_or_timeout():
    from neural_finance.venues.b3.rtd import FORCED_REFRESH_SECONDS, should_refresh

    assert should_refresh(True, 0.0)
    assert not should_refresh(False, 0.1)
    assert should_refresh(False, FORCED_REFRESH_SECONDS)


def test_is_rtd_error():
    from neural_finance.venues.b3.rtd import is_rtd_error

    for bad in ["#N/A", "#VALOR!", "Aguardando dados", "", "  "]:
        assert is_rtd_error(bad), bad
    for ok in ["151.250", "151,250", 0, "10:00:01", None]:
        assert not is_rtd_error(ok), ok


def test_data_config_loads():
    from neural_finance.venues.b3.config import load_data_config

    cfg = load_data_config()
    assert cfg.session.start < cfg.session.end
    assert cfg.root.is_absolute()
