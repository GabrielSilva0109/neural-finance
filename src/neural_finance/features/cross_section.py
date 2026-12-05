"""Features por ativo para a carteira, em matrizes hora × ativo.

O valor na linha t é o que se sabe no início da hora t: usa só barras que fecharam até
t (a barra t-1 e anteriores). O teste anti-vazamento altera tudo a partir da hora t e
confere que nada na linha t muda (regra 1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neural_finance.venues.binance.panel import Panel

FEATURES = [
    "mom_4h", "mom_24h", "mom_72h", "mom_168h", "mom_720h",
    "vol_24h", "vol_168h", "vol_ratio", "qv_rel_24h", "liquidity_720h",
    "taker_imb_24h", "taker_imb_168h", "funding_24h", "funding_72h",
]  # fmt: skip


def _shift(x: np.ndarray, n: int = 1) -> np.ndarray:
    """Linha t passa a ter o valor da linha t-n."""
    out = np.full_like(x, np.nan)
    out[n:] = x[:-n]
    return out


def rolling_sum(x: np.ndarray, n: int, min_frac: float = 0.8) -> np.ndarray:
    """Soma das linhas t-n+1 .. t (inclusive), ignorando NaN; NaN se houver poucos dados."""
    valid = np.isfinite(x)
    cs = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(np.where(valid, x, 0.0), axis=0)])
    cn = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(valid, axis=0)])
    total = np.full_like(x, np.nan)
    count = np.zeros_like(x)
    total[n - 1 :] = cs[n:] - cs[:-n]
    count[n - 1 :] = cn[n:] - cn[:-n]
    return np.where(count >= min_frac * n, total, np.nan)


def rolling_std(x: np.ndarray, n: int) -> np.ndarray:
    s1, s2 = rolling_sum(x, n), rolling_sum(x * x, n)
    count = rolling_sum(np.isfinite(x).astype(float), n, min_frac=0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        var = (s2 - s1 * s1 / count) / (count - 1)
    return np.sqrt(np.maximum(var, 0.0))


def history_hours(panel: Panel) -> np.ndarray:
    """Quantas horas com barra cada ativo tem antes de t (até t-1)."""
    has = np.isfinite(panel.close).astype(float)
    return _shift(np.cumsum(has, axis=0))


def compute_features(panel: Panel) -> dict[str, np.ndarray]:
    with np.errstate(invalid="ignore", divide="ignore"):
        lc = np.log(panel.close)
        r = lc - _shift(lc)
        qv, tbq = panel.quote_volume, panel.taker_buy_quote
        fund_known = np.where(np.isfinite(panel.close), panel.funding, np.nan)

        raw = {
            **{f"mom_{n}h": lc - _shift(lc, n) for n in (4, 24, 72, 168, 720)},
            "vol_24h": rolling_std(r, 24),
            "vol_168h": rolling_std(r, 168),
            "qv_rel_24h": rolling_sum(qv, 24) / (rolling_sum(qv, 720) / 30),
            "liquidity_720h": np.log(rolling_sum(qv, 720)),
            "taker_imb_24h": 2 * rolling_sum(tbq, 24) / rolling_sum(qv, 24) - 1,
            "taker_imb_168h": 2 * rolling_sum(tbq, 168) / rolling_sum(qv, 168) - 1,
            "funding_24h": rolling_sum(fund_known, 24, min_frac=0.5),
            "funding_72h": rolling_sum(fund_known, 72, min_frac=0.5),
        }
        raw["vol_ratio"] = raw["vol_24h"] / raw["vol_168h"]
    # tudo acima termina na linha t (barra t inclusive); a decisão no início de t usa t-1
    return {k: _shift(np.where(np.isfinite(raw[k]), raw[k], np.nan)) for k in FEATURES}


def range_24h(panel: Panel) -> np.ndarray:
    """Faixa de preço das últimas 24 h fechadas: máximo / mínimo dos fechamentos - 1.

    Mede quanto a moeda andou num dia, para cima ou para baixo. É uma guarda, não um fator de
    ranking (fica fora de FEATURES). Mesma regra das features: a linha t só usa barras até t-1.
    """
    from numpy.lib.stride_tricks import sliding_window_view

    c = panel.close
    ok = np.isfinite(c)
    hi = sliding_window_view(np.where(ok, c, -np.inf), 24, axis=0).max(-1)
    lo = sliding_window_view(np.where(ok, c, np.inf), 24, axis=0).min(-1)
    n = sliding_window_view(ok, 24, axis=0).sum(-1)
    raw = np.full(c.shape, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        raw[23:] = np.where(n >= 12, hi / lo - 1, np.nan)
    return _shift(raw)


def cross_rank(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Percentil de cada ativo entre os elegíveis da mesma hora (0 a 1); NaN fora do grupo."""
    out = np.full_like(x, np.nan, dtype=float)
    for t in range(x.shape[0]):
        ok = mask[t] & np.isfinite(x[t])
        n = int(ok.sum())
        if n >= 2:
            order = x[t, ok].argsort(kind="stable").argsort(kind="stable")
            out[t, ok] = order / (n - 1)
    return out


def eligible(
    panel: Panel,
    rows: np.ndarray,
    top_n: int,
    min_history_h: int = 60 * 24,
    min_liquidity: float | None = None,
) -> np.ndarray:
    """Universo em cada linha de `rows`: negocia na hora, tem histórico mínimo e está entre
    os `top_n` de volume financeiro dos últimos 30 dias (só passado).

    min_liquidity: piso, em USDT, do volume dos últimos 30 dias. Moeda pequena ou recém-listada
    pode estar no top-N de um painel curto e ainda assim ser fina demais para operar.
    """
    liquidity = _shift(rolling_sum(panel.quote_volume, 720))[rows]
    hist = history_hours(panel)[rows]
    trading = np.isfinite(panel.open[rows])
    base = trading & (hist >= min_history_h) & np.isfinite(liquidity)
    if min_liquidity is not None:
        with np.errstate(invalid="ignore"):
            base &= liquidity >= min_liquidity
    out = np.zeros_like(base)
    for i in range(len(rows)):
        cand = np.flatnonzero(base[i])
        if len(cand):
            best = cand[np.argsort(-liquidity[i, cand], kind="stable")[:top_n]]
            out[i, best] = True
    return out


def forward_returns(panel: Panel, rows: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Retorno de comprar na abertura de t e vender na abertura de t+horizon, e o funding
    cobrado nesse intervalo (horas t .. t+horizon-1).

    Se o ativo parar de negociar no meio, sai no último fechamento disponível (é assim que
    as retiradas aparecem). Linhas sem horizon horas à frente no painel ficam NaN.
    """
    n_t = panel.shape[0]
    close = panel.close
    # último fechamento válido até cada hora
    idx = np.where(np.isfinite(close), np.arange(n_t)[:, None], -1)
    last_valid = np.maximum.accumulate(idx, axis=0)
    ret = np.full((len(rows), panel.shape[1]), np.nan)
    fund = np.full_like(ret, np.nan)
    cf = np.vstack([np.zeros((1, panel.shape[1])), np.cumsum(panel.funding, axis=0)])
    cols = np.arange(panel.shape[1])
    for i, t in enumerate(rows):
        end = t + horizon
        if end >= n_t:
            continue
        exit_px = panel.open[end].copy()
        missing = ~np.isfinite(exit_px)
        lv = last_valid[end - 1, missing]
        fallback = np.where(lv >= t, close[np.maximum(lv, 0), cols[missing]], np.nan)
        exit_px[missing] = fallback
        ret[i] = exit_px / panel.open[t] - 1
        fund[i] = cf[end] - cf[t]
    return ret, fund


def cap_extremes(value: np.ndarray, mask: np.ndarray, cap: float | None) -> np.ndarray:
    """Tira do universo quem tem |valor| acima de `cap`. Funding muito fora do normal costuma
    ser aperto (squeeze) em moeda fina, não carry a colher; o preço manda mais que o funding."""
    if cap is None:
        return mask
    with np.errstate(invalid="ignore"):
        return mask & ~(np.abs(value) > cap)


@dataclass
class Stops:
    """Resultado de cada ativo se a posição for encerrada no stop, comprado ou vendido.

    A posição sai no fechamento da primeira hora em que o preço anda `stop` contra ela (em
    relação à abertura do período). Matrizes linhas × ativos, no mesmo formato de
    `forward_returns`. `hit_*` marca quem foi parado.
    """

    ret_long: np.ndarray
    fund_long: np.ndarray
    hit_long: np.ndarray
    ret_short: np.ndarray
    fund_short: np.ndarray
    hit_short: np.ndarray

    def rows(self, idx: np.ndarray) -> Stops:
        arrays = (self.ret_long, self.fund_long, self.hit_long,
                  self.ret_short, self.fund_short, self.hit_short)  # fmt: skip
        return Stops(*(a[idx] for a in arrays))

    def pick(
        self, i: int, base: np.ndarray, ret: np.ndarray, fund: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(retorno, funding, parado) de uma linha, conforme o lado de cada posição."""
        long, short = base > 0, base < 0
        r = np.where(long, self.ret_long[i], np.where(short, self.ret_short[i], ret))
        f = np.where(long, self.fund_long[i], np.where(short, self.fund_short[i], fund))
        hit = (long & self.hit_long[i]) | (short & self.hit_short[i])
        return r, f, hit


def forward_stops(panel: Panel, rows: np.ndarray, horizon: int, stop: float) -> Stops:
    """Para cada linha de `rows`, o resultado de comprar e de vender cada ativo com stop.

    Só usa fechamentos horários (sem olhar dentro da barra): a saída é o fechamento da hora
    que passou do stop, o que é pior ou igual ao stop de verdade. Quem não é parado (ou não
    tem preço) fica com o resultado de `forward_returns`.
    """
    ret, fund = forward_returns(panel, rows, horizon)
    n_t, n_s = panel.shape
    cf = np.vstack([np.zeros((1, n_s)), np.cumsum(panel.funding, axis=0)])
    src = {"rl": ret, "fl": fund, "rs": ret, "fs": fund}
    out = {k: a.copy() for k, a in src.items()}
    hit_l, hit_s = np.zeros(ret.shape, bool), np.zeros(ret.shape, bool)
    cols = np.arange(n_s)
    for i, t in enumerate(rows):
        if t + horizon >= n_t:
            continue
        path = panel.close[t : t + horizon] / panel.open[t] - 1  # hora m fecha em t+m+1
        with np.errstate(invalid="ignore"):
            bad_l, bad_s = path <= -stop, path >= stop
        for bad, key_r, key_f, hit in (
            (bad_l, "rl", "fl", hit_l), (bad_s, "rs", "fs", hit_s)
        ):
            any_hit = bad.any(axis=0)
            m = bad.argmax(axis=0)
            hit[i] = any_hit
            out[key_r][i] = np.where(any_hit, path[m, cols], ret[i])
            out[key_f][i] = np.where(any_hit, cf[t + m + 1, cols] - cf[t, cols], fund[i])
    return Stops(out["rl"], out["fl"], hit_l, out["rs"], out["fs"], hit_s)
