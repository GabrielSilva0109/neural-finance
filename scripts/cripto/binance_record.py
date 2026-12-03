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
from neural_finance.venues.binance.stream import connection_urls, messages, parse_message


def now() -> datetime:
    return datetime.now(UTC)


async def connection(name: str, url: str, recorder: StreamRecorder, cfg) -> None:
    """Uma conexão (market ou public), reconectando para sempre."""
    while True:
        try:
            write_event(cfg.root, "connected", now(), name)
            async for raw in messages(url):
                recorder.add(*parse_message(raw), int(time.time() * 1000))
            raise ConnectionError("a Binance fechou a conexão")
        except Exception as exc:  # noqa: BLE001 (qualquer falha da conexão: reconecta)
            write_event(cfg.root, "disconnected", now(), f"{name}: {exc!r}")
            print(f"{datetime.now():%H:%M:%S}  {name}: conexão perdida ({exc!r}). Reconectando...")
            await asyncio.sleep(cfg.recording.reconnect_seconds)


async def housekeeping(recorder: StreamRecorder, cfg) -> None:
    last_status = time.monotonic()
    while True:
        await asyncio.sleep(cfg.recording.flush_seconds)
        recorder.flush()
        if time.monotonic() - last_status >= cfg.recording.status_seconds:
            counts = "  ".join(f"{k} {v}" for k, v in sorted(recorder.received.items()))
            print(f"{datetime.now():%H:%M:%S}  {counts}  gravadas {recorder.rows_written}")
            last_status = time.monotonic()


async def main_async(symbols: list[str]) -> None:
    cfg = load_crypto_config()
    recorder = StreamRecorder(cfg.root)
    write_event(cfg.root, "start", now(), ",".join(symbols))
    print(f"Gravando {', '.join(symbols)} em {cfg.root}. Ctrl+C para parar.")
    try:
        await asyncio.gather(
            housekeeping(recorder, cfg),
            *(
                connection(name, url, recorder, cfg)
                for name, url in connection_urls(cfg.ws_url, symbols).items()
            ),
        )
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
