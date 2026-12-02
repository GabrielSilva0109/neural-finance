"""Leitura dos arquivos de configuração em configs/."""

from __future__ import annotations

from datetime import time
from pathlib import Path

import yaml
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS = PROJECT_ROOT / "configs"


class Session(BaseModel):
    start: time
    end: time


class Recording(BaseModel):
    flush_seconds: float = 30
    status_seconds: float = 60
    reconnect_seconds: float = 10


class Gaps(BaseModel):
    max_silence_seconds: float = 30


class DataConfig(BaseModel):
    data_root: Path
    series: str = "WIN"
    rtd_exchange: str = "F"
    session: Session
    recording: Recording = Recording()
    gaps: Gaps = Gaps()

    @property
    def root(self) -> Path:
        """data_root resolvido a partir da raiz do projeto."""
        return self.data_root if self.data_root.is_absolute() else PROJECT_ROOT / self.data_root


def load_data_config(path: Path = CONFIGS / "data.yaml") -> DataConfig:
    return DataConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
