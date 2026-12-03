"""Grava ao vivo o contrato atual do WIN a partir do RTD do Rico Trader.

Abra o Rico Trader, faça login e rode (Ctrl+C para parar):
    uv run python scripts/b3/rtd_record.py
    uv run python scripts/b3/rtd_record.py --simbolo WINZ26 --ate 18:30

Se o Rico Trader fechar ou a conexão cair, salva o que tem, registra a queda em
events.jsonl e tenta de novo a cada `recording.reconnect_seconds` (configs/b3/data.yaml).
"""

from __future__ import annotations

import argparse
import time
from datetime import UTC, date, datetime

from neural_finance.venues.b3 import active_contract
from neural_finance.venues.b3.config import load_data_config
from neural_finance.venues.b3.recorder import B3_TZ, EventLog, SnapshotRecorder
from neural_finance.venues.b3.rtd import FIELDS, RtdClient


def now_utc() -> datetime:
    return datetime.now(UTC)


def main() -> None:
    cfg = load_data_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simbolo", default=active_contract(date.today()))
    parser.add_argument("--bolsa", default=cfg.rtd_exchange, help="sufixo no RTD: F ou B")
    parser.add_argument("--ate", help="horário de parar, HH:MM (padrão: fim do pregão)")
    args = parser.parse_args()
    stop_at = datetime.strptime(args.ate, "%H:%M").time() if args.ate else cfg.session.end

    def running() -> bool:
        return datetime.now(B3_TZ).time() < stop_at

    recorder = SnapshotRecorder(cfg.root, args.simbolo, list(FIELDS), series=cfg.series)
    events = EventLog(cfg.root, cfg.series)
    name = f"{args.simbolo}_{args.bolsa}_0"
    events.write("start", now_utc(), name)
    print(f"Gravando {name} em {recorder.base} até {stop_at:%H:%M}. Ctrl+C para parar.")
    try:
        while running():
            try:
                record(recorder, name, cfg, running)
            except (ConnectionError, RuntimeError, OSError) as exc:
                recorder.flush()
                events.write("disconnected", now_utc(), str(exc))
                print(
                    f"{datetime.now(B3_TZ):%H:%M:%S}  conexão perdida: {exc}. Tentando de novo..."
                )
                time.sleep(cfg.recording.reconnect_seconds)
    except KeyboardInterrupt:
        print("\nParando...")
    finally:
        recorder.flush()
        events.write("stop", now_utc(), f"linhas={recorder.rows_written}")
        print(f"Total de linhas gravadas: {recorder.rows_written}")


def record(recorder: SnapshotRecorder, name: str, cfg, running) -> None:
    """Uma sessão de conexão. Sai normalmente no horário; levanta erro se cair."""
    with RtdClient() as rtd:
        field_by_id = {rtd.subscribe((name, field))[0]: field for field in FIELDS}
        EventLog(cfg.root, cfg.series).write("connected", now_utc(), name)
        last_flush = last_status = time.monotonic()
        while running():
            changes = {field_by_id[i]: v for i, v in rtd.poll() if i in field_by_id}
            if changes:
                recorder.update(changes, now_utc())
            now = time.monotonic()
            if now - last_flush >= cfg.recording.flush_seconds:
                recorder.flush()
                last_flush = now
            if now - last_status >= cfg.recording.status_seconds:
                state = recorder.state
                print(
                    f"{datetime.now(B3_TZ):%H:%M:%S}  último {state['ULT']}  "
                    f"negócios {state['NEG']}  leituras {rtd.refreshes}  "
                    f"linhas gravadas {recorder.rows_written}"
                )
                last_status = now


if __name__ == "__main__":
    main()
