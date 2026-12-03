"""Configuração da coleta na B3 (configs/b3/data.yaml)."""

from __future__ import annotations

from datetime import time
from pathlib import Path

from pydantic import BaseModel

from neural_finance.config import load_yaml, resolve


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
        return resolve(self.data_root)


def load_data_config() -> DataConfig:
    return DataConfig.model_validate(load_yaml("b3", "data"))
