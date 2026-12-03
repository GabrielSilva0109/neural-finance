"""Triple barrier: alvo, stop e tempo limite, com o resultado de comprar e de vender.

Decisão no fechamento da barra t, entrada na abertura de t+1. As barreiras ficam a
±width da entrada. Olhando as barras t+1 .. t+horizon:

- toca a de cima primeiro: rótulo +1 (compra ganha, venda perde);
- toca a de baixo primeiro: rótulo -1;
- toca as duas na mesma barra: não dá para saber a ordem. Rótulo 0 e, por cautela,
  as duas direções contam como stop;
- não toca nenhuma: rótulo 0, sai no fechamento de t+horizon.

O alvo é preenchido no preço da barreira (ordem limitada). O stop é preenchido no pior
entre a barreira e a abertura da barra, para o caso de o preço saltar a barreira.
"""

from __future__ import annotations

import numpy as np
import polars as pl

_NONE = np.iinfo(np.int32).max


def barrier_width(vol: np.ndarray, horizon: int, k: float, min_width: float) -> np.ndarray:
    """Largura da barreira (fração do preço): k desvios do horizonte, com um piso.

    `vol` é o desvio padrão dos retornos de 1 minuto até a barra t (feature vol_60).
    """
    return np.maximum(k * vol * np.sqrt(horizon), min_width)


def triple_barrier(bars: pl.DataFrame, width: np.ndarray, horizon: int) -> pl.DataFrame:
    """Uma linha por barra: label, exit_offset (barras até a saída), long_ret e short_ret.

    Barras sem `horizon` barras à frente, ou sem largura definida, ficam com nulos.
    """
    o, h, lo, c = (bars[col].to_numpy().astype(float) for col in ("open", "high", "low", "close"))
    n = len(c)
    width = np.asarray(width, dtype=float)
    entry = np.full(n, np.nan)
    entry[:-1] = o[1:]
    up, dn = entry * (1 + width), entry * (1 - width)

    first_up = np.full(n, _NONE, dtype=np.int32)
    first_dn = np.full(n, _NONE, dtype=np.int32)
    for j in range(1, horizon + 1):
        if j >= n:
            break
        fu, fd = first_up[: n - j], first_dn[: n - j]
        fu[(h[j:] >= up[: n - j]) & (fu == _NONE)] = j
        fd[(lo[j:] <= dn[: n - j]) & (fd == _NONE)] = j

    valid = (np.arange(n) + horizon < n) & np.isfinite(entry) & np.isfinite(width)
    hit = np.minimum(first_up, first_dn)
    exit_offset = np.where(hit == _NONE, horizon, hit)
    exit_idx = np.minimum(np.arange(n) + exit_offset, n - 1)
    exit_open = o[exit_idx]

    upper_first = first_up < first_dn
    lower_first = first_dn < first_up
    both = (first_up == first_dn) & (hit != _NONE)
    timeout = hit == _NONE

    with np.errstate(invalid="ignore", divide="ignore"):
        long_stop = np.minimum(dn, exit_open) / entry - 1
        short_stop = 1 - np.maximum(up, exit_open) / entry
        timeout_ret = c[exit_idx] / entry - 1

    long_ret = np.select(
        [upper_first, lower_first | both, timeout], [width, long_stop, timeout_ret], np.nan
    )
    short_ret = np.select(
        [lower_first, upper_first | both, timeout], [width, short_stop, -timeout_ret], np.nan
    )
    label = np.select([upper_first, lower_first], [1, -1], 0)

    return pl.DataFrame(
        {
            "label": np.where(valid, label, 0).astype(np.int8),
            "exit_offset": exit_offset.astype(np.int32),
            "long_ret": np.where(valid, long_ret, np.nan),
            "short_ret": np.where(valid, short_ret, np.nan),
            "ambiguous": both & valid,
            "valid": valid,
        }
    ).with_columns(
        pl.when(pl.col("valid")).then(pl.col(x)).otherwise(None).alias(x)
        for x in ("label", "exit_offset", "long_ret", "short_ret")
    )
