"""Walk-forward em ordem temporal, com purga, embargo e hold-out (regra 4).

Cada janela treina com os `train_months` meses anteriores e testa no mês seguinte.
Purga: sai do treino toda amostra cujo rótulo termina depois de (início do teste −
embargo), porque o rótulo dela usa preços do período de teste.
Hold-out: nada a partir de `holdout_start` entra em treino nem em teste.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta

import numpy as np


@dataclass(frozen=True)
class Fold:
    test_start: date
    test_end: date  # exclusivo
    train_idx: np.ndarray
    test_idx: np.ndarray


def add_months(d: date, months: int) -> date:
    y, m = divmod(d.month - 1 + months, 12)
    return date(d.year + y, m + 1, 1)


def _np(d: date | datetime) -> np.datetime64:
    return np.datetime64(d.isoformat() if isinstance(d, date) else d, "ms")


def walk_forward(
    ts: np.ndarray,
    exit_ts: np.ndarray,
    first_test: date,
    holdout_start: date,
    train_months: int = 12,
    test_months: int = 1,
    embargo: timedelta = timedelta(0),
) -> list[Fold]:
    """`ts` e `exit_ts`: datetime64[ms] (UTC, sem fuso) de cada amostra e da saída dela."""
    folds = []
    start = date(first_test.year, first_test.month, 1)
    while start < holdout_start:
        end = min(add_months(start, test_months), holdout_start)
        t0, t1 = _np(start), _np(end)
        train_from = _np(add_months(start, -train_months))
        purge_at = t0 - np.timedelta64(int(embargo.total_seconds() * 1000), "ms")
        train = (ts >= train_from) & (exit_ts < purge_at)
        test = (ts >= t0) & (ts < t1) & (exit_ts < _np(holdout_start))
        folds.append(Fold(start, end, np.flatnonzero(train), np.flatnonzero(test)))
        start = end
    return folds
