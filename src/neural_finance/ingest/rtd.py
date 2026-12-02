"""Cliente RTD do Rico Trader (Profit, da Nelogica).

O Rico Trader registra no Windows um servidor RTD (`RTDTrading.RtdServer`), o mesmo que
alimenta a função RTD do Excel. Este cliente fala direto com ele via COM, sem Excel.

O Rico Trader precisa estar aberto e logado. Se não estiver, o Windows abriria uma
instância nova pedindo login, então o cliente se recusa a conectar.

Tópico: uma tupla de textos, como os argumentos da fórmula do Excel
`=RTD("rtdtrading.rtdserver";;"WINZ26_F_0";"ULT")`. O sufixo do ativo ("_F_0" para
futuros) ainda precisa ser confirmado com o Rico Trader aberto (scripts/rtd_probe.py).
"""

from __future__ import annotations

import os
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

PROGID = "RTDTrading.RtdServer"
PROCESS_NAME = "profitchart.exe"
DEFAULT_EXE = Path(os.environ.get("APPDATA", "")) / "Nelogica" / "RicoTrader" / PROCESS_NAME
HEARTBEAT_SECONDS = 15.0
# Se o servidor não avisar por UpdateNotify, lê assim mesmo a cada tanto (rede de segurança).
FORCED_REFRESH_SECONDS = 1.0

# Campos do manual do ProfitChart (servidor DDE) e da grade de cotações.
FIELDS: dict[str, str] = {
    "HOR": "data e hora do último negócio",
    "ULT": "último preço",
    "QUL": "quantidade do último negócio",
    "NEG": "número de negócios no dia",
    "QTT": "quantidade negociada no dia",
    "VOL": "volume financeiro no dia",
    "OCP": "melhor oferta de compra",
    "OVD": "melhor oferta de venda",
    "VOC": "quantidade na melhor oferta de compra",
    "VOV": "quantidade na melhor oferta de venda",
    "ACP": "agente comprador do último negócio",
    "AVD": "agente vendedor do último negócio",
    "ABE": "abertura",
    "MAX": "máxima",
    "MIN": "mínima",
    "MED": "preço médio",
    "FEC": "fechamento anterior",
    "VAR": "variação percentual",
    "VARPTS": "variação em pontos",
}


def topic(symbol: str, field: str, exchange: str = "F") -> tuple[str, str]:
    """Ex.: ('WINZ26', 'ULT') -> ('WINZ26_F_0', 'ULT'). exchange: 'F' futuros, 'B' Bovespa."""
    return (f"{symbol}_{exchange}_0", field)


def pairs_from_refresh(count: int, data: Any) -> list[tuple[int, Any]]:
    """Converte o retorno de RefreshData em pares (id do tópico, valor).

    Pelo contrato do RTD, o servidor devolve uma matriz 2 x N (linha 0: ids, linha 1:
    valores), que o comtypes entrega como duas tuplas de N.
    """
    if not count or not data:
        return []
    ids, values = data
    return [(int(i), v) for i, v in zip(ids, values, strict=True)]


def should_refresh(pending: bool, seconds_since_last: float) -> bool:
    return pending or seconds_since_last >= FORCED_REFRESH_SECONDS


def is_rtd_error(value: Any) -> bool:
    """Valores que o servidor manda no lugar de dado: '#N/A', 'Aguardando...', vazio."""
    if value is None:
        return False
    text = str(value).strip()
    return text == "" or text.startswith("#") or text.lower().startswith("aguard")


def is_rico_trader_running() -> bool:
    out = subprocess.run(
        ["tasklist", "/FI", f"IMAGENAME eq {PROCESS_NAME}", "/NH"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    return PROCESS_NAME.lower() in out.lower()


class RtdClient:
    """Conexão com o servidor RTD. Use como context manager."""

    def __init__(self, exe_path: Path = DEFAULT_EXE) -> None:
        self.exe_path = exe_path
        self.topics: dict[int, tuple[str, ...]] = {}
        self._server: Any = None
        self._events: Any = None
        self._next_id = 0
        self._last_heartbeat = 0.0
        self._last_refresh = 0.0
        self.refreshes = 0

    def __enter__(self) -> RtdClient:
        self.connect()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def connect(self) -> None:
        if not is_rico_trader_running():
            raise RuntimeError("Abra o Rico Trader e faça login antes de conectar ao RTD.")
        import comtypes
        import comtypes.client

        module = comtypes.client.GetModule(str(self.exe_path))
        self._server = comtypes.client.CreateObject(
            PROGID, clsctx=comtypes.CLSCTX_LOCAL_SERVER, interface=module.IRtdServer
        )
        self._events = _make_update_event(module)
        status = self._server.ServerStart(self._events.QueryInterface(module.IRTDUpdateEvent))
        if status <= 0:
            raise RuntimeError(f"o servidor RTD recusou a conexão (ServerStart = {status})")
        self._last_heartbeat = time.monotonic()

    def subscribe(self, strings: Sequence[str]) -> tuple[int, Any]:
        """Assina um tópico. Devolve o id e o valor inicial que o servidor mandar."""
        self._next_id += 1
        topic_id = self._next_id
        result = self._server.ConnectData(topic_id, tuple(strings), True)
        self.topics[topic_id] = tuple(strings)
        return topic_id, result[-1] if isinstance(result, tuple) else result

    def unsubscribe(self, topic_id: int) -> None:
        if self.topics.pop(topic_id, None) is not None:
            self._server.DisconnectData(topic_id)

    def poll(self, wait: float = 0.05) -> list[tuple[int, Any]]:
        """Processa as mensagens do Windows por `wait` segundos e lê o que mudou.

        Só pede os dados ao servidor quando ele avisou que há novidade (UpdateNotify),
        ou depois de FORCED_REFRESH_SECONDS sem aviso.
        """
        import comtypes.client

        comtypes.client.PumpEvents(wait)
        if self._events.disconnected:
            raise ConnectionError("o Rico Trader encerrou a conexão RTD")
        now = time.monotonic()
        if now - self._last_heartbeat > HEARTBEAT_SECONDS:
            if self._server.Heartbeat() <= 0:
                raise ConnectionError("o servidor RTD parou de responder")
            self._last_heartbeat = now
        if not should_refresh(self._events.pending, now - self._last_refresh):
            return []
        self._events.pending = False
        self._last_refresh = now
        self.refreshes += 1
        count, data = self._server.RefreshData(0)
        return pairs_from_refresh(count, data)

    def close(self) -> None:
        if self._server is None:
            return
        try:
            for topic_id in list(self.topics):
                self.unsubscribe(topic_id)
            self._server.ServerTerminate()
        finally:
            self._server = None
            self._events = None


def _make_update_event(module: Any) -> Any:
    """Objeto COM que o servidor chama para avisar que há dados novos."""
    import comtypes

    class UpdateEvent(comtypes.COMObject):
        _com_interfaces_ = [module.IRTDUpdateEvent]

        def __init__(self) -> None:
            super().__init__()
            self.pending = True
            self.disconnected = False
            self._heartbeat_ms = int(HEARTBEAT_SECONDS * 1000)

        def UpdateNotify(self) -> None:  # noqa: N802 (nome da interface COM)
            self.pending = True

        def _get_HeartbeatInterval(self) -> int:  # noqa: N802
            return self._heartbeat_ms

        def _set_HeartbeatInterval(self, value: int) -> None:  # noqa: N802
            self._heartbeat_ms = value

        def Disconnect(self) -> None:  # noqa: N802
            self.disconnected = True

    return UpdateEvent()
