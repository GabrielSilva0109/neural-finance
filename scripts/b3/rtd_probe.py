"""Testa a conexão com o RTD do Rico Trader e mostra o que ele devolve.

Abra o Rico Trader, faça login e rode:
    uv run python scripts/b3/rtd_probe.py              # contrato atual do WIN
    uv run python scripts/b3/rtd_probe.py WINZ26 20    # símbolo e segundos de escuta
"""

from __future__ import annotations

import sys
import time
from collections import Counter
from datetime import date

from neural_finance.venues.b3 import active_contract
from neural_finance.venues.b3.rtd import FIELDS, RtdClient


def listen(rtd: RtdClient, seconds: float) -> tuple[dict[int, object], Counter[int]]:
    last: dict[int, object] = {}
    hits: Counter[int] = Counter()
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        for topic_id, value in rtd.poll(0.1):
            last[topic_id] = value
            hits[topic_id] += 1
    return last, hits


def main() -> None:
    symbol = sys.argv[1] if len(sys.argv) > 1 else active_contract(date.today())
    seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 15.0
    with RtdClient() as rtd:
        print(f"Conectado ao RTD. Testando formatos do ativo {symbol}...")
        candidates = [f"{symbol}_F_0", f"{symbol}_B_0", symbol]
        ids = {name: rtd.subscribe((name, "ULT")) for name in candidates}
        for name, (_, initial) in ids.items():
            print(f"  {name:14} ULT inicial = {initial!r}")
        last, hits = listen(rtd, 5)
        for name, (topic_id, _) in ids.items():
            value, n = last.get(topic_id), hits[topic_id]
            print(f"  {name:14} ULT depois de 5 s = {value!r} ({n} atualizações)")

        def answered(name: str) -> bool:
            topic_id, initial = ids[name]
            value = last.get(topic_id, initial)
            return value not in (None, "", 0) and "erro" not in str(value).lower()

        chosen = next((name for name in candidates if answered(name)), None)
        for topic_id, _ in ids.values():
            rtd.unsubscribe(topic_id)
        if chosen is None:
            print("\nNenhum formato respondeu. Confira se o ativo aparece na grade de cotações.")
            return

        print(f"\nFormato que respondeu: {chosen}. Ouvindo todos os campos por {seconds:.0f} s...")
        by_id = {rtd.subscribe((chosen, field))[0]: field for field in FIELDS}
        last, hits = listen(rtd, seconds)
        print(f"\n{'campo':8} {'atualiz.':>8}  valor (tipo)                    descrição")
        for topic_id, field in by_id.items():
            value = last.get(topic_id)
            shown = f"{value!r} ({type(value).__name__})"
            print(f"{field:8} {hits[topic_id]:8d}  {shown:32} {FIELDS[field]}")


if __name__ == "__main__":
    main()
