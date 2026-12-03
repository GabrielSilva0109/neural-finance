"""Caminhos do projeto e leitura dos arquivos de configuração em configs/<mercado>/."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS = PROJECT_ROOT / "configs"


def load_yaml(market: str, name: str) -> dict[str, Any]:
    """Ex.: load_yaml('b3', 'data') lê configs/b3/data.yaml."""
    path = CONFIGS / market / f"{name}.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def resolve(path: Path) -> Path:
    """Caminho relativo à raiz do projeto, se não for absoluto."""
    return path if path.is_absolute() else PROJECT_ROOT / path
