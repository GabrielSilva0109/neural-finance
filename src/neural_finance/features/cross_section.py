"""Features por ativo para a carteira, em matrizes hora × ativo.

O valor na linha t é o que se sabe no início da hora t: usa só barras que fecharam até
t (a barra t-1 e anteriores). O teste anti-vazamento altera tudo a partir da hora t e
confere que nada na linha t muda (regra 1).
"""

from __future__ import annotations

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
    panel: Panel, rows: np.ndarray, top_n: int, min_history_h: int = 60 * 24
) -> np.ndarray:
    """Universo em cada linha de `rows`: negocia na hora, tem histórico mínimo e está entre
    os `top_n` de volume financeiro dos últimos 30 dias (só passado)."""
    liquidity = _shift(rolling_sum(panel.quote_volume, 720))[rows]
    hist = history_hours(panel)[rows]
    trading = np.isfinite(panel.open[rows])
    base = trading & (hist >= min_history_h) & np.isfinite(liquidity)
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
