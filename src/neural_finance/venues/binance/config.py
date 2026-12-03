"""Configuração da coleta de cripto (configs/cripto/data.yaml)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from pydantic import BaseModel

from neural_finance.config import load_yaml, resolve


class History(BaseModel):
    start: date
    kinds: list[str] = ["aggTrades", "klines_1m", "fundingRate"]


class Recording(BaseModel):
    flush_seconds: float = 30
    status_seconds: float = 60
    reconnect_seconds: float = 5


class Gaps(BaseModel):
    max_silence_seconds: float = 10


class CryptoConfig(BaseModel):
    data_root: Path
    symbols: list[str]
    rest_url: str
    demo_rest_url: str = "https://demo-fapi.binance.com"  # conta demo (saldo virtual)
    ws_url: str
    history_url: str
    history: History
    recording: Recording = Recording()
    gaps: Gaps = Gaps()

    @property
    def root(self) -> Path:
        return resolve(self.data_root) / "binance" / "um"


def load_crypto_config() -> CryptoConfig:
    return CryptoConfig.model_validate(load_yaml("cripto", "data"))
