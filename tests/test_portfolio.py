"""Carteira: painel, features por ativo, universo, retorno futuro e backtest."""

import numpy as np
import pytest

from neural_finance.backtest.portfolio import run_portfolio, summarize, target_weights
from neural_finance.features.cross_section import (
    FEATURES,
    compute_features,
    cross_rank,
    eligible,
    forward_returns,
    rolling_sum,
)
from neural_finance.venues.binance.panel import Panel


def make_panel(n_t: int = 2000, n_s: int = 6, seed: int = 0) -> Panel:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n_t, n_s)), axis=0))
    open_ = np.vstack([close[:1], close[:-1]])
    qv = rng.uniform(1e5, 1e6, (n_t, n_s)) * (1 + np.arange(n_s))  # ativo 5 é o mais líquido
    funding = np.zeros((n_t, n_s))
    funding[::8] = rng.normal(1e-4, 1e-4, (len(funding[::8]), n_s))
    hours = np.arange(n_t).astype("timedelta64[h]") + np.datetime64("2024-01-01T00", "h")
    return Panel(
        hours.astype("datetime64[ms]"), [f"S{i}" for i in range(n_s)], open_, close, qv,
        qv * rng.uniform(0.3, 0.7, (n_t, n_s)), funding,
    )  # fmt: skip


def test_rolling_sum_matches_naive_and_handles_nan():
    x = np.arange(10, dtype=float)[:, None]
    x[4] = np.nan
    out = rolling_sum(x, 3, min_frac=0.6)
    assert np.isnan(out[1, 0])
    assert out[3, 0] == 1 + 2 + 3 and out[5, 0] == 3 + 5 and out[9, 0] == 7 + 8 + 9


@pytest.mark.parametrize("t", [800, 1500, 1999])
def test_cross_section_features_do_not_look_ahead(t):
    p = make_panel()
    before = compute_features(p)
    for name in ("open", "close", "quote_volume", "taker_buy_quote", "funding"):
        getattr(p, name)[t:] *= 1.7  # muda tudo a partir da hora t
    after = compute_features(p)
    for f in FEATURES:
        np.testing.assert_array_equal(before[f][t], after[f][t], err_msg=f)
    assert all(np.isfinite(before[f][1999]).all() for f in FEATURES)


def test_eligible_uses_past_volume_only():
    p = make_panel()
    rows = np.array([1600])
    first = eligible(p, rows, top_n=2, min_history_h=100)
    assert first[0].tolist() == [False, False, False, False, True, True]
    p.quote_volume[1600:, 0] *= 1e6  # o ativo 0 dispara de volume a partir de agora
    assert (eligible(p, rows, top_n=2, min_history_h=100) == first).all()


def test_eligible_requires_history_and_trading():
    p = make_panel()
    p.open[:1500, 5] = np.nan
    p.close[:1500, 5] = np.nan  # lançado na hora 1500
    p.open[1600, 4] = np.nan  # sem negociação nesta hora
    mask = eligible(p, np.array([1600]), top_n=2, min_history_h=200)
    assert mask[0].tolist() == [False, False, True, True, False, False]


def test_forward_returns_and_retired_asset():
    p = make_panel(n_t=100, n_s=2)
    p.open[:, :] = 100.0
    p.close[:, :] = 100.0
    p.open[30, 0] = 110.0
    p.open[25:, 1] = np.nan  # ativo 1 é retirado: última barra é a 24
    p.close[25:, 1] = np.nan
    p.close[24, 1] = 50.0
    p.funding[:] = 0.0
    p.funding[[20, 28], 0] = [1e-4, 2e-4]
    ret, fund = forward_returns(p, np.array([20]), horizon=10)
    assert ret[0, 0] == pytest.approx(0.10)
    assert ret[0, 1] == pytest.approx(-0.50)  # sai no último fechamento
    assert fund[0, 0] == pytest.approx(3e-4)  # cobranças das horas 20 a 29
    ret, _ = forward_returns(p, np.array([95]), horizon=10)
    assert np.isnan(ret).all()  # sem 10 horas à frente


def test_target_weights_and_cross_rank():
    score = np.array([0.1, 0.9, 0.5, np.nan, 0.3, 0.7])
    mask = np.array([True, True, True, True, True, False])
    w = target_weights(score, mask, k=1)
    assert w.tolist() == [-0.5, 0.5, 0, 0, 0, 0]
    assert target_weights(score, mask, k=3).sum() == 0  # só 4 elegíveis com nota
    r = cross_rank(np.array([[3.0, 1.0, 2.0, np.nan]]), np.array([[True, True, True, True]]))
    assert r[0, :3].tolist() == [1.0, 0.0, 0.5] and np.isnan(r[0, 3])


def test_portfolio_turnover_costs_and_funding_sign():
    times = np.array(["2024-01-01T01", "2024-01-01T09"], dtype="datetime64[ms]")
    score = np.array([[1.0, 2.0, 3.0, 4.0], [4.0, 2.0, 3.0, 1.0]])
    mask = np.ones_like(score, dtype=bool)
    ret = np.array([[0.0, 0.0, 0.0, 0.02], [0.0, 0.0, 0.0, 0.0]])
    fund = np.array([[0.001, 0.0, 0.0, 0.001], [0.0, 0.0, 0.0, 0.0]])
    out = run_portfolio(times, score, mask, ret, fund, k=1, cost_per_side=0.001)
    first, second = out.row(0, named=True), out.row(1, named=True)
    # comprado no ativo 3 (+0,5), vendido no 0 (−0,5): bruto 0,5·2% = 1%
    assert first["gross"] == pytest.approx(0.01)
    # comprado paga 0,1% × 0,5; vendido recebe 0,1% × 0,5: zera
    assert first["funding"] == pytest.approx(0.0)
    assert first["turnover"] == pytest.approx(1.0) and first["cost"] == pytest.approx(0.001)
    assert second["turnover"] == pytest.approx(2.0)  # inverte as duas pontas
    s = summarize(out, periods_per_year=365 * 3)
    assert s["turnover"] == pytest.approx(1.5)


def test_buffer_keeps_positions_inside_the_exit_zone():
    from neural_finance.backtest.portfolio import buffered_weights

    mask = np.ones(8, dtype=bool)
    prev = np.zeros(8)
    prev[[2]], prev[[5]] = 0.5, -0.5  # comprado no 2, vendido no 5
    score = np.array([8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0])  # 2 é o 3º; 5 é o 3º pior
    w = buffered_weights(score, mask, prev, k=1, k_exit=3)
    assert w.tolist() == [0, 0, 0.5, 0, 0, -0.5, 0, 0]  # ficam: ainda na faixa
    w = buffered_weights(score, mask, prev, k=1, k_exit=2)
    assert w.tolist() == [0.5, 0, 0, 0, 0, 0, 0, -0.5]  # saem: fora da faixa, entram os melhores
    np.testing.assert_array_equal(
        buffered_weights(score, mask, prev, k=2, k_exit=2), target_weights(score, mask, k=2)
    )


def test_buffer_reduces_turnover():
    rng = np.random.default_rng(0)
    n_t, n_s = 300, 30
    times = np.arange(n_t).astype("timedelta64[h]") * 8 + np.datetime64("2024-01-01T01", "h")
    score = np.cumsum(rng.normal(0, 1, (n_t, n_s)), axis=0)  # notas que mudam devagar
    mask = np.ones_like(score, dtype=bool)
    ret = rng.normal(0, 0.01, (n_t, n_s))
    fund = np.zeros_like(ret)
    args = (times.astype("datetime64[ms]"), score, mask, ret, fund, 5, 0.001)
    plain = run_portfolio(*args)["turnover"].mean()
    buffered = run_portfolio(*args, k_exit=10)["turnover"].mean()
    assert buffered < 0.7 * plain


def test_vol_target_scales_exposure_using_past_only():
    n_t, n_s = 200, 10
    times = np.arange(n_t).astype("timedelta64[h]") * 8 + np.datetime64("2024-01-01T01", "h")
    score = np.tile(np.arange(n_s, dtype=float), (n_t, 1))
    mask = np.ones_like(score, dtype=bool)
    rng = np.random.default_rng(1)
    ret = rng.normal(0, 0.05, (n_t, n_s))  # carteira muito volátil
    fund = np.zeros_like(ret)
    out = run_portfolio(
        times.astype("datetime64[ms]"), score, mask, ret, fund, 2, 0.0,
        target_vol=0.2, periods_per_year=365 * 3, vol_window=60, prior_vol=0.6,
    )  # fmt: skip
    exp = out["exposure"].to_numpy()
    assert exp[0] == pytest.approx(0.2 / 0.6)  # sem histórico: usa prior_vol
    assert (exp <= 1).all() and exp[-1] < exp[0]  # volatilidade alta: expõe menos
    # mudar o retorno do último período não muda a exposição de nenhum período
    ret2 = ret.copy()
    ret2[-1] *= 10
    out2 = run_portfolio(
        times.astype("datetime64[ms]"), score, mask, ret2, fund, 2, 0.0,
        target_vol=0.2, periods_per_year=365 * 3, vol_window=60, prior_vol=0.6,
    )  # fmt: skip
    np.testing.assert_array_equal(out2["exposure"].to_numpy(), exp)


def test_eligible_min_liquidity_drops_thin_assets():
    p = make_panel()
    rows = np.array([1600])
    everyone = eligible(p, rows, top_n=6, min_history_h=100)
    assert everyone[0].all()
    thick = eligible(p, rows, top_n=6, min_history_h=100, min_liquidity=float(
        np.median(p.quote_volume[880:1600].sum(0))))  # fmt: skip
    assert thick[0].sum() == 3 and thick[0][-3:].all()


def test_cap_extremes_removes_only_values_beyond_cap():
    from neural_finance.features.cross_section import cap_extremes

    value = np.array([[0.001, -0.05, 0.2, np.nan]])
    mask = np.ones((1, 4), bool)
    assert cap_extremes(value, mask, None).tolist() == mask.tolist()
    assert cap_extremes(value, mask, 0.1)[0].tolist() == [True, True, False, True]


def test_stops_exit_on_the_first_bad_close_and_match_no_stop_otherwise():
    from neural_finance.features.cross_section import forward_stops

    p = make_panel(n_t=100, n_s=3)
    p.close[:] = p.open[:] = 100.0
    p.close[13:, 0] = 90.0  # ativo 0 cai 10% na hora 12 (fecha em 13)
    p.close[15:, 1] = 108.0  # ativo 1 sobe 8%
    p.open[13:, 0] = 90.0
    p.open[15:, 1] = 108.0
    p.funding[12, 0] = 0.001
    p.funding[15, 0] = 0.5  # depois do stop: não pode entrar
    ret, fund = forward_returns(p, np.array([10]), 8)
    st = forward_stops(p, np.array([10]), 8, 0.05)
    assert st.hit_long[0].tolist() == [True, False, False]
    assert st.hit_short[0].tolist() == [False, True, False]
    assert st.ret_long[0, 0] == pytest.approx(-0.10)
    assert st.fund_long[0, 0] == pytest.approx(0.001)  # só até a hora do stop
    assert st.ret_short[0, 1] == pytest.approx(0.08)  # vendido: o stop mede o preço subindo
    assert st.ret_long[0, 1] == ret[0, 1]  # comprado no que sobe: não para
    r, f, hit = st.pick(0, np.array([0.1, -0.1, 0.0]), ret[0], fund[0])
    assert hit.tolist() == [True, True, False] and r[0] == st.ret_long[0, 0]


def test_run_portfolio_charges_stop_exit_and_never_improves_a_losing_stop_for_free():
    from neural_finance.backtest.portfolio import iter_portfolio
    from neural_finance.features.cross_section import forward_stops

    p = make_panel(n_t=1200, n_s=6, seed=3)
    rows = np.arange(800, 1180, 8)
    mask = eligible(p, rows, 6, 50)
    score = cross_rank(compute_features(p)["mom_24h"][rows], mask)
    ret, fund = forward_returns(p, rows, 8)
    args = (p.hours[rows], score, mask, ret, fund, 1, 0.0007)
    plain = list(iter_portfolio(*args))
    stopped = list(iter_portfolio(*args, stops=forward_stops(p, rows, 8, 0.01)))
    n_stop = sum(s.stopped for s in stopped)
    assert n_stop > 0
    extra = sum(b.cost - a.cost for a, b in zip(plain, stopped, strict=True))
    assert extra > 0  # cada saída antecipada paga custo


def test_range_24h_measures_the_last_day_without_looking_ahead():
    from neural_finance.features.cross_section import range_24h

    p = make_panel(n_t=300, n_s=3)
    p.close[:] = 100.0
    p.close[200:224, 0] = np.linspace(100, 190, 24)  # dobra de preço num dia
    r = range_24h(p)
    assert r[100, 0] == pytest.approx(0.0)
    assert r[224, 0] == pytest.approx(0.9)  # a barra 223 já fechou
    assert r[223, 0] < 0.9  # na hora 223 ainda não se sabe da barra 223
    before = range_24h(p)[210].copy()
    p.close[210:] *= 3  # mudar tudo da hora 210 em diante não mexe na linha 210
    np.testing.assert_array_equal(range_24h(p)[210], before)
