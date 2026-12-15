"""Rodada 8: o alvo com magnitude e a nota neutra à volatilidade fazem o que dizem."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "cripto"))
from rede_r8 import neutralize, rank_target, z_target  # noqa: E402


def test_z_target_keeps_the_size_of_a_jump_that_the_rank_hides():
    raw = np.array([[0.01, 0.02, -0.01, 4.35, 0.0, np.nan]])  # uma moeda subiu 435%
    mask = np.array([[True, True, True, True, True, False]])
    rank = rank_target(raw, mask)
    z = z_target(raw, mask, clip=5.0)
    assert rank[0, 3] == 0.5  # no percentil, o salto é só "o primeiro"
    assert rank[0, 1] == 0.25  # e a 2ª maior alta fica logo atrás
    assert z[0, 3] > 1.9  # no z, o salto fica longe de todos
    assert abs(z[0, 1]) < 0.6
    assert np.isnan(z[0, 5])  # fora do universo continua de fora
    ok = np.isfinite(z[0])
    assert abs(z[0, ok].mean()) < 1e-12


def test_z_target_cuts_only_the_absurd():
    raw = np.r_[np.zeros(99), 1.0][None, :]
    z = z_target(raw, np.ones_like(raw, dtype=bool), clip=5.0)
    assert z.max() == 5.0  # sem o corte seria quase 10


def test_neutralize_removes_the_bet_on_volatility():
    rng = np.random.default_rng(0)
    vol = rng.random((50, 30))
    other = rng.normal(size=(50, 30))
    score = -2.0 * vol + other  # "compra calma, vende agitada" e algo mais
    mask = np.ones_like(score, dtype=bool)
    mask[:, -1] = False
    out = neutralize(score, vol, mask)
    for r in range(50):
        ok = mask[r]
        assert abs(np.corrcoef(out[r, ok], vol[r, ok])[0, 1]) < 1e-10  # nada sobra da vol
        assert np.corrcoef(out[r, ok], other[r, ok])[0, 1] > 0.8  # o resto da nota fica
    assert np.isnan(out[:, -1]).all()
