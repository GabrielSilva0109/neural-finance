"""Janela da carteira cripto, para deixar na frente do app da Binance.

Iniciar: lê a decisão oficial no diário (e toma a da hora, se ainda faltar), busca os
preços de agora e as suas posições na conta demo, e mostra o que falta executar. Atualiza
a cada 30 s até Parar. Duplo clique numa linha copia a quantidade da ordem.

A estratégia só muda às 22h, 06h e 14h (Brasília). Entre esses horários a janela mostra a
última decisão oficial, com quantidades no preço do momento.

    uv run python scripts/iniciar.py cripto janela
    uv run python scripts/iniciar.py cripto janela --capital 5000   # em vez do saldo do demo
    uv run python scripts/iniciar.py cripto janela --iniciar        # já abre analisando

Conta demo: BINANCE_DEMO_API_KEY e BINANCE_DEMO_API_SECRET no .env (chave só de leitura,
criada em demo.binance.com). Sem chave, a janela mostra as ordens sem conferir posições.
"""

from __future__ import annotations

import argparse
import contextlib
import math
import queue
import threading
import time
import tkinter as tk
import traceback
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from tkinter import ttk

import duckdb

from neural_finance.config import git_version, read_env, resolve
from neural_finance.journal.store import Journal
from neural_finance.live.carteira import (
    Run,
    SignalsConfig,
    consolidate,
    decide_now,
    load_signals_config,
    official_runs,
    slot_at,
)
from neural_finance.live.orders import OrderLine, plan_orders
from neural_finance.venues.binance.config import CryptoConfig, load_crypto_config
from neural_finance.venues.binance.live import (
    AccountError,
    Market,
    Rest,
    SignedRest,
    fetch_equity,
    fetch_market,
    fetch_positions,
    fetch_prices,
    server_time_ms,
)

BRT = timedelta(hours=-3)
FONT = "Segoe UI"
REFRESH_MS = 30_000
MARKET_TTL_S = 600  # regras de ordem e lista de pares: recarrega a cada 10 min
TASK_GRACE = timedelta(minutes=10)  # a janela só decide se a tarefa agendada não decidiu antes
COLORS = {"comprar": "#1e8e3e", "vender": "#c62828", "reduzir": "#e65100", "fechar": "#e65100",
          "ok": "#757575", "abaixo do mínimo": "#9e9e9e", "sem par": "#9e9e9e"}  # fmt: skip
COLUMNS = (("symbol", "Moeda", 120), ("status", "Situação", 130), ("order", "Falta (qtd)", 110),
           ("order_usdt", "Falta USDT", 90), ("target", "Alvo (qtd)", 100),
           ("held", "Na conta", 100), ("price", "Preço", 90))  # fmt: skip


def brt(ts: datetime, fmt: str = "%H:%M") -> str:
    return (ts + BRT).strftime(fmt)


def num(x: float | None, fmt: str = "g") -> str:
    return "-" if x is None or math.isnan(x) else format(x, fmt)


@dataclass
class Snapshot:
    now: datetime
    runs: list[Run]
    waiting: dict[str, datetime]
    lines: list[OrderLine]
    cancelled: set[str]
    capital: float
    capital_source: str
    account: str  # situação da conta demo
    notes: list[str] = field(default_factory=list)


class Worker:
    """Tudo o que usa rede ou diário. Roda fora da thread da janela."""

    def __init__(self, cfg: SignalsConfig, data: CryptoConfig, capital: float | None):
        self.cfg, self.data, self.capital = cfg, data, capital
        self.rest = Rest(data.rest_url)
        self.exec_rest = Rest(data.demo_rest_url)
        key, secret = read_env("BINANCE_DEMO_API_KEY"), read_env("BINANCE_DEMO_API_SECRET")
        self.account = SignedRest(data.demo_rest_url, key, secret) if key and secret else None
        self._markets: dict[str, tuple[float, Market]] = {}
        self._synced = False

    def market(self, rest: Rest) -> Market:
        cached = self._markets.get(rest.base_url)
        if cached is None or time.monotonic() - cached[0] > MARKET_TTL_S:
            cached = (time.monotonic(), fetch_market(rest))
            self._markets[rest.base_url] = cached
        return cached[1]

    def decisions(self, now_ms: int, notes: list[str]) -> tuple[list[Run], dict[str, datetime]]:
        cfg = self.cfg
        now = datetime.fromtimestamp(now_ms / 1000, UTC).replace(tzinfo=None)
        try:
            with Journal.open(resolve(cfg.journal), wait_s=5) as journal:
                runs, pending, waiting = official_runs(journal, cfg, now)
                delay = timedelta(minutes=cfg.run_delay_minutes)
                after = delay + TASK_GRACE  # a tarefa agendada tem a preferência
                due = [n for n in pending if now >= slot_at(
                    now, cfg.strategies[n].horizon_h, cfg.rebalance_hour) + after]  # fmt: skip
                if due:  # a tarefa agendada não rodou (computador dormindo?): decide aqui
                    notes.append(f"decisão da hora tomada pela janela: {', '.join(due)}")
                    decide_now(cfg, journal, self.rest, self.market(self.rest), now_ms,
                               git_version())  # fmt: skip
                    runs, pending, waiting = official_runs(journal, cfg, now)
                for n in pending:
                    tau = slot_at(now, cfg.strategies[n].horizon_h, cfg.rebalance_hour)
                    notes.append(f"{n}: decisão das {brt(tau)} sai às {brt(tau + delay)}"
                                 " pela tarefa agendada")  # fmt: skip
        except duckdb.IOException:
            notes.append("diário em uso pela tarefa agendada; tento de novo em 30 s")
            return [], {}
        return runs, waiting

    def snapshot(self) -> Snapshot:
        notes: list[str] = []
        now_ms = server_time_ms(self.rest)
        now = datetime.fromtimestamp(now_ms / 1000, UTC).replace(tzinfo=None)
        runs, waiting = self.decisions(now_ms, notes)
        target, _, cancelled = (
            consolidate(runs, self.cfg.allocation, self.cfg.net_min_share) if runs
            else ({}, {}, set())
        )  # fmt: skip

        positions, equity, account = None, None, "sem conta demo (.env sem chave)"
        rest = self.rest
        if self.account is not None:
            rest = self.exec_rest  # ordens e preços de onde você executa
            try:
                if not self._synced:
                    self.account.sync_clock()
                    self._synced = True
                positions, equity = fetch_positions(self.account), fetch_equity(self.account)
                account = f"demo conectado · {len(positions)} posições abertas"
            except AccountError as exc:
                account = f"demo: {exc}"
        market = self.market(rest)
        prices = fetch_prices(rest)
        if self.capital:
            capital, source = self.capital, "definido por você"
        elif equity:
            capital, source = equity, "patrimônio do demo"
        else:
            capital, source = self.cfg.capital_usdt, "do config"
        lines = plan_orders(target, capital, prices, market.specs, positions)
        return Snapshot(now, runs, waiting, lines, cancelled, capital, source, account, notes)


class App:
    def __init__(self, root: tk.Tk, worker: Worker):
        self.root, self.worker = root, worker
        self.running = False
        self.busy = False
        self.results: queue.Queue = queue.Queue()
        self.next_slot: datetime | None = None
        self.lines: dict[str, OrderLine] = {}
        self._build()
        self._tick()

    def _build(self) -> None:
        r = self.root
        r.title("neural-finance · carteira cripto")
        r.geometry("780x470")
        r.minsize(640, 360)
        r.attributes("-topmost", True)
        style = ttk.Style(r)
        style.configure("Treeview", rowheight=24, font=(FONT, 10))
        style.configure("Treeview.Heading", font=(FONT, 9, "bold"))

        top = ttk.Frame(r, padding=(10, 8, 10, 4))
        top.pack(fill="x")
        self.title = ttk.Label(top, text="Clique em Iniciar", font=(FONT, 12, "bold"))
        self.title.pack(side="left")
        self.ontop = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="Sempre na frente", variable=self.ontop,
                        command=lambda: r.attributes("-topmost", self.ontop.get())
                        ).pack(side="right")  # fmt: skip
        self.stop_btn = ttk.Button(top, text="■ Parar", command=self.stop, state="disabled")
        self.stop_btn.pack(side="right", padx=4)
        self.start_btn = ttk.Button(top, text="▶ Iniciar", command=self.start)
        self.start_btn.pack(side="right")

        info = ttk.Frame(r, padding=(10, 0, 10, 4))
        info.pack(fill="x")
        self.clock = ttk.Label(info, font=(FONT, 9))
        self.clock.pack(anchor="w")
        self.summary = ttk.Label(info, font=(FONT, 9), foreground="#444")
        self.summary.pack(anchor="w")

        body = ttk.Frame(r, padding=(10, 0, 10, 0))
        body.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(body, columns=[c for c, _, _ in COLUMNS], show="headings")
        for key, label, width in COLUMNS:
            self.tree.heading(key, text=label)
            self.tree.column(key, width=width, anchor="w" if key in ("symbol", "status") else "e")
        for status, color in COLORS.items():
            self.tree.tag_configure(status, foreground=color)
        self.tree.pack(fill="both", expand=True)
        self.tree.bind("<Double-1>", self._copy)

        self.footer = ttk.Label(r, padding=(10, 4), font=(FONT, 9), foreground="#555",
                                wraplength=750, justify="left")  # fmt: skip
        self.footer.pack(fill="x")
        self.status = ttk.Label(r, padding=(10, 2, 10, 6), font=(FONT, 8),
                                foreground="#777")  # fmt: skip
        self.status.pack(fill="x")

    # controle

    def start(self) -> None:
        self.running = True
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self._cycle()

    def stop(self) -> None:
        self.running = False
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.status.configure(text="Parado.", foreground="#777")

    def _cycle(self) -> None:
        if not self.running:
            return
        if not self.busy:
            self.busy = True
            self.status.configure(text="Analisando...", foreground="#777")
            threading.Thread(target=self._work, daemon=True).start()
            self.root.after(200, self._poll)
        self.root.after(REFRESH_MS, self._cycle)

    def _work(self) -> None:
        try:
            self.results.put(("ok", self.worker.snapshot()))
        except Exception as exc:  # noqa: BLE001 - mostra na janela e tenta no próximo ciclo
            traceback.print_exc()
            self.results.put(("erro", f"{type(exc).__name__}: {exc}"))

    def _poll(self) -> None:
        try:
            kind, payload = self.results.get_nowait()
        except queue.Empty:
            self.root.after(200, self._poll)
            return
        self.busy = False
        if kind == "ok":
            self._render(payload)
        else:
            self.status.configure(text=f"Falhou: {payload} (tento de novo em 30 s)",
                                  foreground="#c62828")  # fmt: skip

    # exibição

    def _render(self, snap: Snapshot) -> None:
        cfg = self.worker.cfg
        if snap.runs:
            last = max(r.ts for r in snap.runs)
            self.title.configure(text=f"Decisão oficial das {brt(last)}")
        else:
            self.title.configure(text="Sem decisão em papel ainda")
        self.next_slot = min(
            slot_at(snap.now, s.horizon_h, cfg.rebalance_hour) + timedelta(hours=s.horizon_h)
            for s in cfg.strategies.values()
        )
        parts = [f"{r.strategy} {brt(r.ts)} · exp. {r.decision.exposure * 100:.0f}%"
                 for r in snap.runs]  # fmt: skip
        parts += [f"{n} começa {brt(t)}" for n, t in snap.waiting.items()]
        self.summary.configure(
            text=f"Capital {snap.capital:,.0f} USDT ({snap.capital_source}) · {snap.account}\n"
            + " | ".join(parts)
        )

        self.tree.delete(*self.tree.get_children())
        self.lines = {}
        connected = any(x.position_qty is not None for x in snap.lines)
        for x in snap.lines:
            status = x.status
            if status == "sem par":
                status = "não existe no demo" if connected else "fora de negociação"
            values = (x.symbol, status, num(x.order_qty, "+g"), num(x.order_usdt, "+,.2f"),
                      num(x.target_qty, "+g"), num(x.position_qty, "+g"), num(x.price, ".6g"))
            self.tree.insert("", "end", iid=x.symbol, values=values, tags=(x.status,))  # fmt: skip
            self.lines[x.symbol] = x

        todo = sum(x.status in ("comprar", "vender", "reduzir", "fechar") for x in snap.lines)
        foot = [f"{todo} ordem(ns) para executar." if todo else "Nada a executar: no alvo."]
        if snap.cancelled:
            names = ", ".join(sorted(snap.cancelled))
            foot.append(f"Não operar (as estratégias se anulam): {names}.")
        if not connected:
            foot.append("Sem conta conectada: 'Falta' supõe carteira vazia.")
        foot += [n[0].upper() + n[1:] + "." for n in snap.notes]
        self.footer.configure(text=" ".join(foot))
        self.status.configure(
            text=f"Atualizado às {brt(snap.now, '%H:%M:%S')} · Fechar posição: use Reduce-Only."
            " · Duplo clique copia a quantidade.", foreground="#777",
        )  # fmt: skip

    def _copy(self, _event: object) -> None:
        item = self.tree.focus()
        line = self.lines.get(item)
        if line is None or math.isnan(line.order_qty) or not line.order_qty:
            return
        qty = format(abs(line.order_qty), "g")
        self.root.clipboard_clear()
        self.root.clipboard_append(qty)
        self.status.configure(text=f"Copiado: {qty} ({line.symbol}, {line.status})",
                              foreground="#1e8e3e")  # fmt: skip

    def _tick(self) -> None:
        now = datetime.now(UTC).replace(tzinfo=None)
        text = f"Agora {brt(now, '%H:%M:%S')} (Brasília)"
        if self.next_slot:
            left = max(0, int((self.next_slot - now).total_seconds()))
            text += (f" · próximo rebalanceamento {brt(self.next_slot)} "
                     f"(em {left // 3600}:{left % 3600 // 60:02d}:{left % 60:02d})")  # fmt: skip
        self.clock.configure(text=text)
        self.root.after(1000, self._tick)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="sinais")
    parser.add_argument("--capital", type=float, help="USDT (em vez do patrimônio do demo)")
    parser.add_argument("--iniciar", action="store_true", help="já abre analisando")
    args = parser.parse_args()
    with contextlib.suppress(AttributeError, OSError):  # nitidez em telas de alta resolução
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    root = tk.Tk()
    app = App(root, Worker(load_signals_config(args.config), load_crypto_config(), args.capital))
    if args.iniciar:
        app.start()
    root.mainloop()


if __name__ == "__main__":
    main()
