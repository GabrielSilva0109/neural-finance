"""Grava ao vivo o contrato atual do WIN a partir do RTD do Rico Trader.

Abra o Rico Trader, faça login e rode (Ctrl+C para parar):
    uv run python scripts/rtd_record.py
    uv run python scripts/rtd_record.py --simbolo WINZ26 --ate 18:30
"""

from __future__ import annotations

import argparse
import time
from datetime import UTC, date, datetime
from pathlib import Path

from neural_finance.ingest.recorder import B3_TZ, SnapshotRecorder
from neural_finance.ingest.rtd import FIELDS, RtdClient
from neural_finance.market import active_contract

DATA_ROOT = Path(__file__).resolve().parents[1] / "data" / "raw"
FLUSH_SECONDS = 30.0
STATUS_SECONDS = 60.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simbolo", default=active_contract(date.today()))
    parser.add_argument("--bolsa", default="F", help="sufixo do ativo no RTD: F futuros, B Bovespa")
    parser.add_argument("--ate", help="horário de parar, HH:MM (horário de Brasília)")
    args = parser.parse_args()
    stop_at = datetime.strptime(args.ate, "%H:%M").time() if args.ate else None

    recorder = SnapshotRecorder(DATA_ROOT, args.simbolo, list(FIELDS))
    with RtdClient() as rtd:
        name = f"{args.simbolo}_{args.bolsa}_0"
        field_by_id = {rtd.subscribe((name, field))[0]: field for field in FIELDS}
        print(f"Gravando {name} em {recorder.base}. Ctrl+C para parar.")
        last_flush = last_status = time.monotonic()
        try:
            while stop_at is None or datetime.now(B3_TZ).time() < stop_at:
                changes = {field_by_id[i]: v for i, v in rtd.poll() if i in field_by_id}
                if changes:
                    recorder.update(changes, datetime.now(UTC))
                now = time.monotonic()
                if now - last_flush >= FLUSH_SECONDS:
                    recorder.flush()
                    last_flush = now
                if now - last_status >= STATUS_SECONDS:
                    state = recorder.state
                    print(
                        f"{datetime.now(B3_TZ):%H:%M:%S}  último {state['ULT']}  "
                        f"negócios {state['NEG']}  linhas gravadas {recorder.rows_written}"
                    )
                    last_status = now
        except KeyboardInterrupt:
            print("\nParando...")
        finally:
            recorder.flush()
            print(f"Total de linhas gravadas: {recorder.rows_written}")


if __name__ == "__main__":
    main()
