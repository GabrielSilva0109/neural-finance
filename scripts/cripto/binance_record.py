"""Grava ao vivo os perpétuos da Binance (pares em configs/cripto/data.yaml).

Não precisa de conta nem chave: são dados públicos. Ctrl+C para parar.
    uv run python scripts/cripto/binance_record.py
    uv run python scripts/cripto/binance_record.py --pares BTCUSDT

Se a conexão cair (a Binance também derruba toda conexão a cada 24 h), salva o que tem,
registra em _events/ e reconecta.
"""

from __future__ import annotations

import argparse
import asyncio
import time
from datetime import UTC, datetime

from neural_finance.venues.binance.config import load_crypto_config
from neural_finance.venues.binance.recorder import StreamRecorder, write_event
from neural_finance.venues.binance.stream import combined_url, messages, parse_message


def now() -> datetime:
    return datetime.now(UTC)


async def record(url: str, recorder: StreamRecorder, cfg) -> None:
    last_flush = last_status = time.monotonic()
    write_event(cfg.root, "connected", now())
    async for raw in messages(url):
        kind, row = parse_message(raw)
        recorder.add(kind, row, int(time.time() * 1000))
        t = time.monotonic()
        if t - last_flush >= cfg.recording.flush_seconds:
            recorder.flush()
            last_flush = t
        if t - last_status >= cfg.recording.status_seconds:
            counts = "  ".join(f"{k} {v}" for k, v in sorted(recorder.received.items()))
            print(f"{datetime.now():%H:%M:%S}  {counts}  gravadas {recorder.rows_written}")
            last_status = t
    raise ConnectionError("a Binance fechou a conexão")


async def main_async(symbols: list[str]) -> None:
    cfg = load_crypto_config()
    url = combined_url(cfg.ws_url, symbols)
    recorder = StreamRecorder(cfg.root)
    write_event(cfg.root, "start", now(), ",".join(symbols))
    print(f"Gravando {', '.join(symbols)} em {cfg.root}. Ctrl+C para parar.")
    try:
        while True:
            try:
                await record(url, recorder, cfg)
            except Exception as exc:  # noqa: BLE001 (qualquer falha da conexão: reconecta)
                recorder.flush()
                write_event(cfg.root, "disconnected", now(), repr(exc))
                print(f"{datetime.now():%H:%M:%S}  conexão perdida ({exc!r}). Reconectando...")
                await asyncio.sleep(cfg.recording.reconnect_seconds)
    finally:
        recorder.flush()
        write_event(cfg.root, "stop", now(), f"linhas={recorder.rows_written}")
        print(f"Total de linhas gravadas: {recorder.rows_written}")


def main() -> None:
    cfg = load_crypto_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pares", nargs="+", default=cfg.symbols)
    args = parser.parse_args()
    try:
        asyncio.run(main_async([s.upper() for s in args.pares]))
    except KeyboardInterrupt:
        print("Parado.")


if __name__ == "__main__":
    main()
