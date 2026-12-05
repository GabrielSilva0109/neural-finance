"""Nomes dos sinais de modelo da pesquisa da carteira: que features cada um usa."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "cripto"))
from carteira import model_spec  # noqa: E402

from neural_finance.features.cross_section import FEATURES  # noqa: E402
from neural_finance.features.positioning import POSITIONING  # noqa: E402


def test_model_signals_map_to_kind_and_features():
    assert model_spec("modelo") == (None, FEATURES)
    assert model_spec("rede_mlp") == ("mlp", FEATURES)
    assert model_spec("rede_cnn") == ("cnn", FEATURES)
    assert model_spec("modelo_pos") == (None, FEATURES + POSITIONING)
    assert model_spec("rede_mlp_pos") == ("mlp", FEATURES + POSITIONING)
    assert model_spec("rede_cnn_pos") == ("cnn", FEATURES + POSITIONING)


def test_factors_and_unknown_names_are_not_models():
    for name in ("funding", "combo", "momentum_30d", "rede_gru", "modelo_x", "_pos"):
        assert model_spec(name) is None


def test_positioning_features_are_new_and_distinct():
    assert not set(POSITIONING) & set(FEATURES)
    assert len(set(POSITIONING)) == len(POSITIONING) == 7
