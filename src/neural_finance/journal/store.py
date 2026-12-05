"""Diário de decisões da carteira (DuckDB), um arquivo por mercado.

Cada rebalanceamento grava uma linha em `decisions` e uma linha por ativo elegível em
`positions` (inclusive os que ficaram de fora, com peso 0: o que não foi escolhido
também é informação). Quando o período termina, o resultado vai para `outcomes`.

mode: 'paper' é sinal ao vivo sem dinheiro; 'replay' é reconstrução com dados passados,
usada só para aquecer o estado (faixa de tolerância e volatilidade) e nunca entra no
acompanhamento.

A memória do aprendizado também mora aqui: `asset_results` (o resultado de cada posição
depois que o período fecha), `cycle_reports` (o que o relatório de fim de ciclo previu) e
`lessons` (padrões que se repetiram, só valem depois de aprovados por você).
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TypeVar

import duckdb
import polars as pl

SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    strategy VARCHAR NOT NULL,
    ts TIMESTAMP NOT NULL,          -- hora do rebalanceamento (UTC)
    mode VARCHAR NOT NULL,          -- paper | replay
    horizon_h INTEGER NOT NULL,
    exposure DOUBLE,                -- escala de risco aplicada aos pesos
    vol DOUBLE,                     -- volatilidade anual usada na escala
    turnover DOUBLE,
    cost DOUBLE,
    n_eligible INTEGER,
    positions INTEGER,
    git VARCHAR,                    -- versão do código que decidiu
    created_at TIMESTAMP NOT NULL,  -- quando rodou (UTC); a diferença para ts é o atraso
    PRIMARY KEY (strategy, ts)
);
CREATE TABLE IF NOT EXISTS positions (
    strategy VARCHAR NOT NULL,
    ts TIMESTAMP NOT NULL,
    symbol VARCHAR NOT NULL,
    score DOUBLE,                   -- nota no rebalanceamento (maior = comprar)
    value DOUBLE,                   -- valor da feature que gerou a nota
    base_weight DOUBLE,             -- peso sem a escala de risco
    weight DOUBLE,                  -- peso efetivo, fração do capital da estratégia
    ref_price DOUBLE,               -- abertura da hora do rebalanceamento
    PRIMARY KEY (strategy, ts, symbol)
);
CREATE TABLE IF NOT EXISTS outcomes (
    strategy VARCHAR NOT NULL,
    ts TIMESTAMP NOT NULL,          -- a decisão a que o resultado se refere
    end_ts TIMESTAMP NOT NULL,
    gross DOUBLE,
    funding DOUBLE,
    cost DOUBLE,
    net DOUBLE,
    unscaled DOUBLE,                -- sem a escala de risco (alimenta a volatilidade)
    positions INTEGER,
    PRIMARY KEY (strategy, ts)
);
CREATE TABLE IF NOT EXISTS fetches (
    ts TIMESTAMP NOT NULL,          -- hora corrente do painel (UTC)
    created_at TIMESTAMP NOT NULL,  -- quando rodou (UTC)
    symbols INTEGER,                -- ativos no painel
    from_cache INTEGER,             -- só as horas novas vieram da API
    full_downloads INTEGER,         -- histórico inteiro: novo, sem cache ou conferência semanal
    requests INTEGER,
    weight INTEGER,                 -- peso da API usado no último minuto
    seconds DOUBLE,
    with_open INTEGER,              -- com a abertura da hora corrente
    gap_hours INTEGER,              -- horas faltando no meio do histórico
    gap_symbols VARCHAR,
    revised INTEGER,                -- barras e cobranças que a Binance mudou depois de guardadas
    revised_symbols VARCHAR,
    no_funding VARCHAR,             -- com preço, mas sem cobrança de funding nas últimas 72 h
    missing VARCHAR,                -- a Binance não tem mais
    git VARCHAR,
    PRIMARY KEY (ts, created_at)
);
CREATE TABLE IF NOT EXISTS asset_results (
    strategy VARCHAR NOT NULL,
    ts TIMESTAMP NOT NULL,          -- a decisão a que a posição pertence
    symbol VARCHAR NOT NULL,
    side INTEGER NOT NULL,          -- 1 comprado, -1 vendido
    weight DOUBLE,                  -- peso efetivo, fração do capital da estratégia
    ref_price DOUBLE,
    exit_price DOUBLE,
    ret DOUBLE,                     -- retorno do ativo no período (sem sinal de lado)
    funding DOUBLE,                 -- funding do ativo no período (quem compra paga se > 0)
    gross DOUBLE,                   -- contribuição: weight × ret
    funding_cost DOUBLE,            -- weight × funding
    PRIMARY KEY (strategy, ts, symbol)
);
CREATE TABLE IF NOT EXISTS cycle_reports (
    strategy VARCHAR NOT NULL,
    ts TIMESTAMP NOT NULL,          -- a decisão a que o relatório se refere
    generated_at TIMESTAMP NOT NULL,
    minutes_left INTEGER,           -- quanto faltava para o período fechar
    gross DOUBLE,
    funding DOUBLE,
    cost DOUBLE,
    net DOUBLE,                     -- parcial: o preço de saída era o de agora
    positions INTEGER,
    PRIMARY KEY (strategy, ts)
);
CREATE TABLE IF NOT EXISTS lessons (
    id VARCHAR PRIMARY KEY,         -- dimensão:chave:direção
    rule VARCHAR NOT NULL,
    dimension VARCHAR NOT NULL,
    key VARCHAR NOT NULL,
    direction INTEGER NOT NULL,     -- 1 ganha, -1 perde
    n INTEGER,
    mean DOUBLE,
    t_stat DOUBLE,
    p_adj DOUBLE,                   -- p-valor com correção para muitas comparações
    days INTEGER,                   -- dias diferentes com casos (até 04/12/2026: semanas)
    status VARCHAR NOT NULL,        -- candidata | ativa | recusada | vencida
    created_at TIMESTAMP NOT NULL,
    updated_at TIMESTAMP NOT NULL,
    valid_until TIMESTAMP NOT NULL
);
"""
TABLES = (
    "decisions", "positions", "outcomes", "fetches", "asset_results", "cycle_reports", "lessons",
)  # fmt: skip


@dataclass(frozen=True)
class Decision:
    strategy: str
    ts: datetime
    mode: str
    horizon_h: int
    exposure: float
    cost: float
    positions: int


@dataclass(frozen=True)
class Holding:
    symbol: str
    score: float | None
    value: float | None
    base_weight: float
    weight: float
    ref_price: float


@dataclass(frozen=True)
class Fetch:
    """Uma coleta do painel: quanto custou e se os dados chegaram inteiros."""

    ts: datetime
    created_at: datetime
    symbols: int
    from_cache: int
    full_downloads: int
    requests: int
    weight: int
    seconds: float
    with_open: int
    gap_hours: int
    gap_symbols: str
    revised: int
    revised_symbols: str
    no_funding: str
    missing: str
    git: str


LESSON_COLUMNS = (
    "id", "rule", "dimension", "key", "direction", "n", "mean", "t_stat", "p_adj", "days",
    "status", "created_at", "updated_at", "valid_until",
)  # fmt: skip

# A memória aprende com o papel e com a reconstrução (mesmo código, mesmos dados, só que
# medida depois). O acompanhamento contra o backtest continua só com o papel.
MEMORY_MODES = ("paper", "replay")

T = TypeVar("T")


def _when_free(attempt: Callable[[], T], wait_s: float, pause_s: float = 0.5) -> T:
    """Repete enquanto o arquivo estiver travado por outro processo."""
    deadline = time.monotonic() + wait_s
    while True:
        try:
            return attempt()
        except duckdb.IOException:
            if time.monotonic() + pause_s > deadline:
                raise
            time.sleep(pause_s)


class Journal:
    def __init__(self, con: duckdb.DuckDBPyConnection):
        self.con = con
        self.con.execute(SCHEMA)
        # 04/12/2026: a régua das lições passou de semanas para dias
        renamed = """SELECT 1 FROM duckdb_columns() WHERE database_name = current_database()
                     AND table_name = 'lessons' AND column_name = 'weeks'"""
        if self.con.execute(renamed).fetchone():
            self.con.execute("ALTER TABLE lessons RENAME COLUMN weeks TO days")

    @classmethod
    def open(cls, path: Path, scratch: bool = False, wait_s: float = 120) -> Journal:
        """scratch: cópia em memória (para simular sem gravar nada no arquivo).

        O DuckDB deixa um processo por vez no arquivo. Se outro estiver com ele (a janela,
        a tarefa agendada), espera até wait_s segundos antes de desistir.
        """
        if not scratch:
            path.parent.mkdir(parents=True, exist_ok=True)
            return cls(_when_free(lambda: duckdb.connect(str(path)), wait_s))
        journal = cls(duckdb.connect(":memory:"))
        if path.exists():
            attach = f"ATTACH '{path.as_posix()}' AS src (READ_ONLY)"
            _when_free(lambda: journal.con.execute(attach), wait_s)
            listed = "SELECT table_name FROM duckdb_tables() WHERE database_name = 'src'"
            present = {r[0] for r in journal.con.execute(listed).fetchall()}
            for table in TABLES:
                if table in present:  # diário antigo pode não ter as tabelas novas
                    journal.con.execute(f"INSERT INTO {table} SELECT * FROM src.{table}")
            journal.con.execute("DETACH src")
        return journal

    def close(self) -> None:
        self.con.close()

    def __enter__(self) -> Journal:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # leitura

    def decision(self, strategy: str, ts: datetime) -> Decision | None:
        return self._one("WHERE strategy = ? AND ts = ?", [strategy, ts])

    def last_decision(
        self, strategy: str, before: datetime, mode: str | None = None
    ) -> Decision | None:
        where = "WHERE strategy = ? AND ts < ?" + (" AND mode = ?" if mode else "")
        params = [strategy, before, *([mode] if mode else [])]
        return self._one(where + " ORDER BY ts DESC LIMIT 1", params)

    def first_decision(self, strategy: str, mode: str) -> Decision | None:
        return self._one("WHERE strategy = ? AND mode = ? ORDER BY ts LIMIT 1", [strategy, mode])

    def _one(self, where: str, params: list) -> Decision | None:
        row = self.con.execute(
            "SELECT strategy, ts, mode, horizon_h, exposure, cost, positions FROM decisions "
            + where,
            params,
        ).fetchone()
        return Decision(*row) if row else None

    def holdings(self, strategy: str, ts: datetime) -> list[Holding]:
        rows = self.con.execute(
            "SELECT symbol, score, value, base_weight, weight, ref_price FROM positions "
            "WHERE strategy = ? AND ts = ? ORDER BY weight DESC, symbol",
            [strategy, ts],
        ).fetchall()
        return [Holding(*r) for r in rows]

    def symbol_history(
        self, strategy: str, symbol: str, until: datetime, limit: int = 400
    ) -> list[tuple[datetime, str, float | None, float | None]]:
        """(decisão, modo, peso, preço de referência) de um ativo, da mais recente para trás.

        Peso None: o ativo não estava nem no universo nem na carteira naquela decisão.
        """
        return self.con.execute(
            "SELECT d.ts, d.mode, p.weight, p.ref_price FROM decisions d "
            "LEFT JOIN positions p ON p.strategy = d.strategy AND p.ts = d.ts AND p.symbol = ? "
            "WHERE d.strategy = ? AND d.ts <= ? ORDER BY d.ts DESC LIMIT ?",
            [symbol, strategy, until, limit],
        ).fetchall()

    def has_outcome(self, strategy: str, ts: datetime) -> bool:
        q = "SELECT 1 FROM outcomes WHERE strategy = ? AND ts = ?"
        return self.con.execute(q, [strategy, ts]).fetchone() is not None

    def history(self, strategy: str, until: datetime) -> list[float]:
        """Retornos sem escala dos períodos com posição encerrados até `until`, em ordem."""
        rows = self.con.execute(
            "SELECT unscaled FROM outcomes WHERE strategy = ? AND end_ts <= ? "
            "AND positions > 0 AND unscaled IS NOT NULL ORDER BY ts",
            [strategy, until],
        ).fetchall()
        return [r[0] for r in rows]

    def held_symbols(self) -> set[str]:
        """Ativos com peso na decisão mais recente de cada estratégia."""
        rows = self.con.execute(
            """SELECT DISTINCT p.symbol FROM positions p
               JOIN (SELECT strategy, max(ts) AS ts FROM decisions GROUP BY strategy) d
                 USING (strategy, ts)
               WHERE p.weight != 0"""
        ).fetchall()
        return {r[0] for r in rows}

    def _frame(self, query: str, params: list | None = None) -> pl.DataFrame:
        """Resultado como DataFrame, pelo Arrow. No DuckDB 2 o resultado do execute não tem
        mais .pl(), e con.sql() recusa a conexão se um fetchone() deixou resultado pela
        metade; o execute fecha o anterior."""
        with warnings.catch_warnings():  # a cópia a mais avisada é pequena aqui
            warnings.filterwarnings("ignore", message="Arrow output on a DB-API result")
            table = self.con.execute(query, params or []).to_arrow_table()
        return pl.DataFrame(pl.from_arrow(table))

    def outcomes(self, mode: str | tuple[str, ...] = "paper") -> pl.DataFrame:
        modes = (mode,) if isinstance(mode, str) else mode
        marks = ", ".join("?" for _ in modes)
        return self._frame(
            f"""SELECT o.*, d.exposure, d.created_at, d.mode FROM outcomes o
               JOIN decisions d USING (strategy, ts)
               WHERE d.mode IN ({marks}) ORDER BY o.strategy, o.ts""",
            list(modes),
        )

    def decisions(self, mode: str | None = "paper") -> pl.DataFrame:
        if mode is None:
            return self._frame("SELECT * FROM decisions ORDER BY strategy, ts")
        return self._frame("SELECT * FROM decisions WHERE mode = ? ORDER BY strategy, ts", [mode])

    def all_positions(self) -> pl.DataFrame:
        """Peso e preço de referência de cada ativo em cada decisão (para o acerto)."""
        return self._frame(
            "SELECT strategy, ts, symbol, weight, ref_price FROM positions "
            "ORDER BY strategy, symbol, ts"
        )

    def last_fetch(self) -> Fetch | None:
        row = self.con.execute(
            "SELECT * FROM fetches ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
        return Fetch(*row) if row else None

    # escrita

    def write_decision(
        self,
        decision: Decision,
        vol: float,
        turnover: float,
        n_eligible: int,
        git: str,
        created_at: datetime,
        holdings: list[Holding],
    ) -> None:
        d = decision
        self.con.execute(
            "INSERT INTO decisions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [d.strategy, d.ts, d.mode, d.horizon_h, d.exposure, vol, turnover, d.cost,
             n_eligible, d.positions, git, created_at],
        )  # fmt: skip
        if holdings:
            rows = pl.DataFrame(
                [(d.strategy, d.ts, h.symbol, h.score, h.value, h.base_weight, h.weight,
                  h.ref_price) for h in holdings],
                schema={"strategy": pl.String, "ts": pl.Datetime("us"), "symbol": pl.String,
                        "score": pl.Float64, "value": pl.Float64, "base_weight": pl.Float64,
                        "weight": pl.Float64, "ref_price": pl.Float64},
                orient="row",
            )  # fmt: skip
            self.con.register("_new_positions", rows)
            self.con.execute("INSERT INTO positions SELECT * FROM _new_positions")
            self.con.unregister("_new_positions")

    def write_outcome(
        self,
        strategy: str,
        ts: datetime,
        end_ts: datetime,
        gross: float,
        funding: float,
        cost: float,
        unscaled: float,
        positions: int,
    ) -> None:
        self.con.execute(
            "INSERT INTO outcomes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [strategy, ts, end_ts, gross, funding, cost, gross - funding - cost, unscaled,
             positions],
        )  # fmt: skip

    def write_fetch(self, f: Fetch) -> None:
        self.con.execute(
            f"INSERT OR REPLACE INTO fetches VALUES ({', '.join('?' * 16)})",
            [f.ts, f.created_at, f.symbols, f.from_cache, f.full_downloads, f.requests, f.weight,
             f.seconds, f.with_open, f.gap_hours, f.gap_symbols, f.revised, f.revised_symbols,
             f.no_funding, f.missing, f.git],
        )  # fmt: skip

    def delete_from(self, strategy: str, ts: datetime) -> None:
        """Apaga as decisões de `strategy` a partir de `ts` (para refazer)."""
        for table in ("outcomes", "asset_results", "cycle_reports", "positions", "decisions"):
            self.con.execute(f"DELETE FROM {table} WHERE strategy = ? AND ts >= ?", [strategy, ts])

    def delete_replay_before(self, strategy: str, before: datetime) -> int:
        """Apaga a reconstrução ('replay') de `strategy` anterior a `before`, com posições e
        resultados, para refazê-la. As decisões em papel e as reconstruções feitas depois de
        `before` (buracos de coleta) ficam. Devolve quantas decisões apagou."""
        where = "strategy = ? AND mode = 'replay' AND ts < ?"
        params = [strategy, before]
        n = self.con.execute(f"SELECT count(*) FROM decisions WHERE {where}", params).fetchone()[0]
        for table in ("outcomes", "asset_results", "cycle_reports", "positions"):
            self.con.execute(
                f"DELETE FROM {table} WHERE strategy = ? AND ts IN "
                f"(SELECT ts FROM decisions WHERE {where})", [strategy, *params]
            )  # fmt: skip
        self.con.execute(f"DELETE FROM decisions WHERE {where}", params)
        return int(n)

    # memória do aprendizado

    def unrecorded_periods(self) -> pl.DataFrame:
        """Períodos já fechados (papel e reconstrução) sem o resultado por ativo gravado."""
        return self._frame(
            """SELECT d.strategy, d.ts, d.horizon_h, o.gross, o.funding FROM decisions d
               JOIN outcomes o USING (strategy, ts)
               WHERE d.mode IN ('paper', 'replay') AND o.gross IS NOT NULL AND NOT EXISTS (
                   SELECT 1 FROM asset_results a WHERE a.strategy = d.strategy AND a.ts = d.ts)
               AND EXISTS (SELECT 1 FROM positions p WHERE p.strategy = d.strategy
                           AND p.ts = d.ts AND p.weight != 0)
               ORDER BY d.ts, d.strategy"""
        )

    def write_asset_results(self, rows: list[tuple]) -> None:
        """(strategy, ts, symbol, side, weight, ref_price, exit_price, ret, funding, gross,
        funding_cost) por linha."""
        if rows:
            self.con.executemany(
                "INSERT OR REPLACE INTO asset_results VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )

    def asset_results(self, modes: tuple[str, ...] = MEMORY_MODES) -> pl.DataFrame:
        """Resultado por ativo dos períodos fechados; `mode` diz se foi papel ou reconstrução."""
        marks = ", ".join("?" for _ in modes)
        return self._frame(
            f"""SELECT a.*, d.exposure, d.horizon_h, d.mode FROM asset_results a
               JOIN decisions d USING (strategy, ts) WHERE d.mode IN ({marks})
               ORDER BY a.ts, a.strategy, a.symbol""",
            list(modes),
        )

    def write_cycle_report(
        self, strategy: str, ts: datetime, generated_at: datetime, minutes_left: int,
        gross: float | None, funding: float | None, cost: float, net: float | None,
        positions: int,
    ) -> None:  # fmt: skip
        self.con.execute(
            "INSERT OR REPLACE INTO cycle_reports VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [strategy, ts, generated_at, minutes_left, gross, funding, cost, net, positions],
        )

    def reconciled_reports(self, strategy: str, limit: int = 1) -> pl.DataFrame:
        """Relatórios de fim de ciclo cujo período já fechou: o previsto e o oficial."""
        return self._frame(
            """SELECT r.ts, r.minutes_left, r.net AS predicted, o.net AS final
               FROM cycle_reports r JOIN outcomes o USING (strategy, ts)
               WHERE r.strategy = ? AND r.net IS NOT NULL AND o.net IS NOT NULL
               ORDER BY r.ts DESC LIMIT ?""",
            [strategy, limit],
        )

    def lessons(self, status: str | None = None) -> pl.DataFrame:
        where, params = ("WHERE status = ?", [status]) if status else ("", [])
        return self._frame(f"SELECT * FROM lessons {where} ORDER BY created_at, id", params)

    def upsert_lesson(self, row: dict) -> None:
        self.con.execute(
            "INSERT OR REPLACE INTO lessons VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [row[c] for c in LESSON_COLUMNS],
        )

    def set_lesson_status(self, lesson_id: str, status: str, now: datetime) -> bool:
        found = self.con.execute("SELECT 1 FROM lessons WHERE id = ?", [lesson_id]).fetchone()
        if found:
            self.con.execute(
                "UPDATE lessons SET status = ?, updated_at = ? WHERE id = ?",
                [status, now, lesson_id],
            )
        return found is not None

    def transaction(self) -> _Transaction:
        return _Transaction(self.con)


class _Transaction:
    def __init__(self, con: duckdb.DuckDBPyConnection):
        self.con = con

    def __enter__(self) -> None:
        self.con.execute("BEGIN TRANSACTION")

    def __exit__(self, exc_type: object, *_: object) -> None:
        self.con.execute("ROLLBACK" if exc_type else "COMMIT")
