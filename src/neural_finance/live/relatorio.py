"""Relatório de fim de ciclo e memória de lições da carteira de perpétuos.

Meia hora antes de cada rebalanceamento, o relatório olha para a decisão que está de pé:
o que ela comprou e vendeu, quanto cada posição deu até agora (preço de agora no lugar da
abertura do próximo rebalanceamento, por isso é parcial), o que acertou, o que errou e se o
resultado cabe no que o backtest previu. Quando o período fecha de verdade, o resultado de
cada posição vai para a memória (`asset_results`) e o relatório seguinte mostra quanto o
parcial errou.

A partir dessa memória, `mine_lessons` procura padrões que se repetem (um lado que perde,
um horário, uma moeda). Um padrão só vira **lição candidata** com amostra mínima, teste
estatístico corrigido para muitas comparações e repetição em dias diferentes. Lição
candidata não muda nada: só vale depois de você aprovar, e mesmo aprovada ela não altera
a decisão da carteira (os parâmetros são os da pesquisa; mudá-los exige nova rodada).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
from scipy import stats

from neural_finance.features.cross_section import forward_returns, forward_stops
from neural_finance.journal.store import Holding, Journal
from neural_finance.live.carteira import Reference, Run, SignalsConfig, official_runs
from neural_finance.venues.binance.collect import PanelCache, live_panel
from neural_finance.venues.binance.live import Getter, fetch_prices
from neural_finance.venues.binance.panel import Panel

BRT = timedelta(hours=-3)

# Regras para uma lição candidata (docs/ARQUITETURA.md, "Memória de lições")
# Desde 04/12/2026: 10 ciclos em 3+ dias, a pedido (antes: 30 ciclos em 3+ semanas). Com
# pouca amostra, quem segura o acaso é a correção para muitas comparações: Benjamini-Hochberg
# desde 15/12/2026 (antes, Bonferroni). Para o grupo mais forte as duas pedem o mesmo; o BH
# baixa a régua quando vários grupos ficam fortes juntos.
MIN_CASES = 10  # períodos observados no grupo
MIN_DAYS = 3  # dias diferentes com casos
DAY_AGREEMENT = 2 / 3  # fração dos dias que tem o mesmo sinal da média
ALPHA = 0.05  # taxa de falsas descobertas aceita (Benjamini-Hochberg)
VALID_DAYS = 30


def brt(ts: datetime, fmt: str = "%d/%m %H:%M") -> str:
    return (ts + BRT).strftime(fmt)


def pct(x: float | None, digits: int = 2) -> str:
    return "n/d" if x is None or not math.isfinite(x) else f"{x * 100:+.{digits}f}%"


def _finite(x: float | None) -> float | None:
    return None if x is None or not math.isfinite(x) else float(x)


# ---------------------------------------------------------------- resultado por posição


@dataclass(frozen=True)
class AssetLine:
    symbol: str
    side: int  # 1 comprado, -1 vendido
    weight: float  # fração do capital da estratégia, já com a escala de risco
    ref_price: float
    exit_price: float  # de agora (parcial) ou a abertura do rebalanceamento (fechado)
    ret: float  # retorno do ativo, sem o sinal do lado
    funding: float  # funding do ativo no período (quem compra paga se > 0)
    stopped: bool = False  # saiu no stop antes do fim do período

    @property
    def gross(self) -> float:
        return self.weight * self.ret

    @property
    def funding_cost(self) -> float:
        return self.weight * self.funding

    @property
    def net(self) -> float:
        """Contribuição líquida de funding (o custo de negociar é do período, não do ativo)."""
        return self.gross - self.funding_cost


def asset_line(h: Holding, exit_price: float, funding: float, stopped: bool = False) -> AssetLine:
    ok = math.isfinite(exit_price) and h.ref_price and h.ref_price > 0
    ret = exit_price / h.ref_price - 1 if ok else math.nan
    return AssetLine(h.symbol, 1 if h.weight > 0 else -1, h.weight, h.ref_price, exit_price,
                     ret, 0.0 if not math.isfinite(funding) else funding, stopped)  # fmt: skip


@dataclass
class CycleReport:
    strategy: str
    ts: datetime
    end_ts: datetime
    horizon_h: int
    exposure: float
    cost: float  # custo de negociar a decisão, fração do capital da estratégia
    minutes_left: int
    lines: list[AssetLine]
    entered: int = 0
    exited: int = 0
    warnings: list[str] = field(default_factory=list)

    @property
    def measured(self) -> list[AssetLine]:
        return [x for x in self.lines if math.isfinite(x.ret)]

    @property
    def gross(self) -> float:
        return float(sum(x.gross for x in self.measured))

    @property
    def funding(self) -> float:
        return float(sum(x.funding_cost for x in self.measured))

    @property
    def net(self) -> float:
        return self.gross - self.funding - self.cost

    @property
    def stopped(self) -> list[AssetLine]:
        return [x for x in self.lines if x.stopped]

    @property
    def hits(self) -> int:
        return sum(x.net > 0 for x in self.measured)

    def side_net(self, side: int) -> float:
        return float(sum(x.net for x in self.measured if x.side == side))


def current_report(
    run: Run, now: datetime, panel: Panel, prices: dict[str, float], stop: float | None = None,
    cost_per_side: float = 0.0,
) -> CycleReport:
    """O período em aberto da decisão `run`, medido com o preço de agora.

    stop: posição que já passou do stop numa hora fechada sai no fechamento dela (como no
    resultado final) e paga a saída (`cost_per_side`), que entra no custo do período."""
    d = run.decision
    h = d.horizon_h
    ts64 = np.datetime64(run.ts, "ms")
    row = int(np.searchsorted(panel.hours, ts64))
    in_panel = row < len(panel.hours) and panel.hours[row] == ts64
    col = {s: j for j, s in enumerate(panel.symbols)}
    # o funding cobrado até agora (a cobrança das 00, 08 e 16 UTC já saiu)
    last = min(len(panel.hours) - 1, row + h - 1)
    paid = panel.funding[row : last + 1].sum(axis=0) if in_panel else None

    lines, warnings = [], []
    for x in run.holdings:
        if x.weight == 0:
            continue
        j = col.get(x.symbol)
        px = prices.get(x.symbol)
        if (px is None or not math.isfinite(px)) and j is not None:
            closes = panel.close[:, j][np.isfinite(panel.close[:, j])]
            px = float(closes[-1]) if len(closes) else math.nan
        fund = float(paid[j]) if paid is not None and j is not None else math.nan
        hit = False
        if stop and in_panel and j is not None and x.ref_price:
            # parado numa hora que já fechou: sai no fechamento dela, como no resultado final
            path = panel.close[row : last + 1, j] / x.ref_price - 1
            with np.errstate(invalid="ignore"):
                bad = np.flatnonzero(path * (1 if x.weight > 0 else -1) <= -stop)
            if len(bad):
                hit = True
                px = float(panel.close[row + bad[0], j])
                fund = float(panel.funding[row : row + bad[0] + 1, j].sum())
        lines.append(asset_line(x, px if px is not None else math.nan, fund, hit))
    end = run.ts + timedelta(hours=h)
    exit_cost = sum(abs(x.weight) for x in lines if x.stopped and math.isfinite(x.ret))
    cost = d.cost + exit_cost * cost_per_side
    report = CycleReport(run.strategy, run.ts, end, h, d.exposure, cost,
                         int((end - now).total_seconds() // 60), lines)  # fmt: skip
    missing = [x.symbol for x in lines if not math.isfinite(x.ret)]
    if missing:
        warnings.append(f"sem preço para {', '.join(missing)}: fora do resultado")
    if not in_panel:
        warnings.append("a hora da decisão não está no painel: funding não medido")
    before = {x.symbol for x in run.previous if x.weight != 0}
    after = {x.symbol for x in run.holdings if x.weight != 0}
    report.entered, report.exited = len(after - before), len(before - after)
    report.warnings = warnings
    return report


def closed_lines(
    panel: Panel, ts: datetime, horizon_h: int, holdings: list[Holding],
    stop: float | None = None,
) -> list[AssetLine] | None:
    """Resultado final de cada posição de um período fechado, com as mesmas contas do
    backtest (`forward_returns`). None: a hora da decisão ou um ativo não está no painel."""
    ts64 = np.datetime64(ts, "ms")
    row = int(np.searchsorted(panel.hours, ts64))
    if row >= len(panel.hours) or panel.hours[row] != ts64:
        return None
    col = {s: j for j, s in enumerate(panel.symbols)}
    held = [x for x in holdings if x.weight != 0]
    if any(x.symbol not in col for x in held):
        return None
    ret, fund = forward_returns(panel, np.array([row]), horizon_h)
    if stop:  # o resultado de cada posição já considera o stop, como o oficial
        base = np.zeros(len(panel.symbols))
        for x in held:
            base[col[x.symbol]] = x.weight
        ret, fund, _ = (a[None] for a in forward_stops(panel, np.array([row]), horizon_h, stop)
                        .pick(0, base, ret[0], fund[0]))  # fmt: skip
    out = []
    for x in held:
        r, f = float(ret[0, col[x.symbol]]), float(fund[0, col[x.symbol]])
        exit_price = x.ref_price * (1 + r) if math.isfinite(r) else math.nan
        out.append(asset_line(x, exit_price, f))
    return out


def backfill(
    journal: Journal, panel: Panel, stops: dict[str, float | None] | None = None
) -> tuple[int, list[str]]:
    """Grava o resultado por ativo dos períodos já fechados. Devolve (períodos, avisos)."""
    done, warnings = 0, []
    for r in journal.unrecorded_periods().iter_rows(named=True):
        lines = closed_lines(
            panel, r["ts"], r["horizon_h"], journal.holdings(r["strategy"], r["ts"]),
            (stops or {}).get(r["strategy"]),
        )
        if lines is None:
            warnings.append(f"{r['strategy']} {brt(r['ts'])}: fora do painel, resultado por "
                            "ativo não gravado")  # fmt: skip
            continue
        gross = sum(x.gross for x in lines if math.isfinite(x.ret))
        if abs(gross - r["gross"]) > 1e-9:
            warnings.append(f"{r['strategy']} {brt(r['ts'])}: soma por ativo {pct(gross, 4)} "
                            f"difere do oficial {pct(r['gross'], 4)}")  # fmt: skip
        journal.write_asset_results([
            (r["strategy"], r["ts"], x.symbol, x.side, x.weight, x.ref_price, _finite(x.exit_price),
             _finite(x.ret), x.funding, _finite(x.gross), _finite(x.funding_cost))
            for x in lines
        ])  # fmt: skip
        done += 1
    return done, warnings


# ---------------------------------------------------------------- acompanhamento


def band(total: float, n: int, ref: Reference) -> tuple[float, float, str]:
    """(esperado, meia-largura, situação) do acumulado de `n` períodos contra o backtest."""
    expected, half = n * ref.mean, 2 * ref.sd * math.sqrt(n)
    if n == 0:
        return expected, half, "sem dados"
    if total < expected - half:
        return expected, half, "ABAIXO da faixa"
    if total > expected + half:
        return expected, half, "acima da faixa"
    return expected, half, "dentro da faixa"


def verdict_key(net: float, ref: Reference) -> tuple[str, float]:
    """('abaixo' | 'dentro' | 'acima', desvios): um período contra o backtest."""
    z = (net - ref.mean) / ref.sd
    return ("abaixo" if z < -2 else "acima" if z > 2 else "dentro"), z


def verdict(net: float, ref: Reference) -> str:
    """Um período contra a média e o desvio por período do backtest."""
    key, z = verdict_key(net, ref)
    word = {"abaixo": "muito abaixo do", "acima": "muito acima do", "dentro": "dentro do"}[key]
    return f"{word} esperado ({z:+.1f} desvios)"


# ---------------------------------------------------------------- o ciclo em aberto


@dataclass
class Cycle:
    now: datetime
    reports: list[CycleReport]  # um por estratégia com período em aberto
    waiting: dict[str, datetime]  # estratégia que ainda não começou → quando começa
    stale: list[str]  # sem período aberto: a decisão da hora ainda não saiu
    pending: list[str]
    stored: int = 0  # períodos fechados cujo resultado por ativo foi gravado agora
    warnings: list[str] = field(default_factory=list)


def build_cycle(
    journal: Journal,
    cfg: SignalsConfig,
    rest: Getter,
    now_ms: int,
    write: bool,
    cache: PanelCache | None = None,
) -> Cycle:
    """Mede o período em aberto de cada estratégia com o preço de agora.

    write=True também grava o resultado por ativo dos períodos fechados e o que este
    relatório previu (é o que a tarefa agendada faz). write=False só lê: serve à tela.
    O cache das barras, se vier, é só lido: busca na API apenas as horas que faltam.
    """
    now = datetime.fromtimestamp(now_ms / 1000, tz=UTC).replace(tzinfo=None)
    runs, pending, waiting = official_runs(journal, cfg, now)
    live = [r for r in runs if r.ts + timedelta(hours=r.decision.horizon_h) > now]
    stale = [r.strategy for r in runs if r not in live]
    unrecorded = journal.unrecorded_periods() if write else pl.DataFrame({"ts": [], "strategy": []})
    cycle = Cycle(now, [], waiting, stale, pending)
    if not live and not unrecorded.height:
        return cycle

    starts = [r.ts for r in live] + unrecorded["ts"].to_list()
    symbols = {x.symbol for r in live for x in r.holdings if x.weight != 0}
    for row in unrecorded.iter_rows(named=True):
        symbols |= {x.symbol for x in journal.holdings(row["strategy"], row["ts"]) if x.weight}
    span = int((now - min(starts)).total_seconds() // 3600)
    longest = max(s.horizon_h for s in cfg.strategies.values())
    panel, _ = live_panel(rest, sorted(symbols), max(48, span + longest + 4), now_ms, cache)
    prices = fetch_prices(rest)

    def measure() -> None:
        for r in live:
            rep = current_report(r, now, panel, prices, cfg.strategies[r.strategy].stop_loss,
                                 cfg.cost_per_side)
            cycle.reports.append(rep)
            if write:
                ok = bool(rep.measured)
                journal.write_cycle_report(
                    rep.strategy, rep.ts, now, rep.minutes_left,
                    rep.gross if ok else None, rep.funding if ok else None,
                    rep.cost, rep.net if ok else None, len(rep.lines),
                )  # fmt: skip

    if write:
        with journal.transaction():
            stops = {n: x.stop_loss for n, x in cfg.strategies.items()}
            cycle.stored, cycle.warnings = backfill(journal, panel, stops)
            measure()
    else:
        measure()
    return cycle


def coin_totals(reports: list[CycleReport], allocation: dict[str, float]) -> list[dict]:
    """Resultado de cada moeda na carteira inteira (fração do capital total), com a parte
    de cada estratégia. Uma estratégia pode comprar o que outra vende: elas se compensam."""
    coins: dict[str, dict] = {}
    for r in reports:
        share = allocation.get(r.strategy, 0.0)
        for x in r.measured:
            c = coins.setdefault(x.symbol, {"symbol": x.symbol, "net": 0.0, "parts": {}})
            c["net"] += share * x.net
            c["parts"][r.strategy] = (x.side, share * x.net)
    return sorted(coins.values(), key=lambda c: c["net"])


def headline(reports: list[CycleReport], allocation: dict[str, float], capital: float,
             names: dict[str, str]) -> str:  # fmt: skip
    """Uma frase simples sobre o ciclo: quanto deu e o que mais pesou."""
    if not reports:
        return "Nenhum período em aberto para medir."
    total = sum(r.net * allocation.get(r.strategy, 0.0) for r in reports)
    state = "Quase zerado" if abs(total) < 0.001 else "No lucro" if total > 0 else "No prejuízo"
    coins = coin_totals(reports, allocation)
    if not coins:
        return f"{state}."
    big = max(coins, key=lambda c: sum(abs(v) for _, v in c["parts"].values()))
    gross = sum(abs(v) for _, v in big["parts"].values())
    sides = {side for side, _ in big["parts"].values()}
    if len(big["parts"]) > 1 and len(sides) > 1 and abs(big["net"]) < 0.25 * gross:
        who = {1: [], -1: []}
        for k, (side, _) in big["parts"].items():
            who[side].append(names.get(k, k))
        return (f"{state}. {big['symbol']} foi o maior movimento, mas {' e '.join(who[1])} "
                f"compra{'m' if len(who[1]) > 1 else ''} e {' e '.join(who[-1])} "
                f"vende{'m' if len(who[-1]) > 1 else ''}: um ganho cancela o outro.")  # fmt: skip
    usdt = big["net"] * capital
    return (f"{state}. Maior movimento: {big['symbol']} "
            f"({'+' if usdt >= 0 else '−'}{abs(usdt):,.2f} USDT).")  # fmt: skip


# ---------------------------------------------------------------- lições


@dataclass(frozen=True)
class Evidence:
    dimension: str
    key: str
    n: int
    mean: float
    t_stat: float
    p_adj: float
    days: int
    agree: float  # fração dos dias com o mesmo sinal da média

    @property
    def direction(self) -> int:
        return 1 if self.mean > 0 else -1

    @property
    def id(self) -> str:
        return f"{self.dimension}:{self.key}:{self.direction}"

    @property
    def rule(self) -> str:
        verb = "ganha" if self.direction > 0 else "perde"
        if self.dimension == "estrategia_lado":
            strategy, side = self.key.split("|")
            what = f"em {strategy}, as {'compras' if side == 'compra' else 'vendas'}"
        elif self.dimension == "estrategia_hora":
            strategy, hour = self.key.split("|")
            what = f"{strategy}, no rebalanceamento das {hour}"
        else:
            what = f"posições em {self.key}"
        return f"{what} {verb} de forma sistemática ({pct(self.mean, 3)} por período)"


@dataclass
class Scan:
    found: list[Evidence]
    groups: int  # grupos com amostra suficiente, somando as famílias
    largest: int  # maior amostra entre todos os grupos
    best_key: str
    watching: list[Watch] = field(default_factory=list)  # todos os grupos, com o andamento
    families: dict[str, int] = field(default_factory=dict)  # comparações de cada família


# Famílias da correção para muitas comparações (desde 15/12/2026, a pedido). As moedas são
# dezenas e trocam com a carteira; lados e horários são poucos e fixos. Juntas, as moedas
# encareciam a régua dos lados e horários. Cada família faz o seu Benjamini-Hochberg.
FAMILIES = {"estrutura": "lados e horários", "moeda": "moedas"}


def family(dimension: str) -> str:
    return "moeda" if dimension == "moeda" else "estrutura"


@dataclass
class Watch:
    """Um grupo da memória a caminho de virar lição (ou não)."""

    dimension: str
    key: str
    n: int
    days: int
    mean: float
    t_stat: float  # 0 quando ainda não dá para medir
    step: int = 1  # degrau do Benjamini-Hochberg ao alcance: 1 se nenhum outro grupo está forte
    last: datetime | None = None  # o ciclo mais recente do grupo
    comparisons: int = 0  # grupos testados na família dele: a régua divide o ALPHA por eles


def observations(assets: pl.DataFrame, outcomes: pl.DataFrame) -> pl.DataFrame:
    """Uma linha por (dimensão, grupo, período): `value` é o resultado daquele grupo."""
    schema = {"dimension": pl.String, "key": pl.String, "ts": pl.Datetime("us"),
              "value": pl.Float64}  # fmt: skip
    parts = []
    if not assets.is_empty():
        a = assets.with_columns((pl.col("gross") - pl.col("funding_cost")).alias("net"))
        side = a.group_by("strategy", "ts", "side").agg(pl.col("net").sum().alias("value"))
        parts.append(side.select(
            pl.lit("estrategia_lado").alias("dimension"),
            (pl.col("strategy") + "|" + pl.when(pl.col("side") > 0).then(pl.lit("compra"))
             .otherwise(pl.lit("venda"))).alias("key"), "ts", "value"))  # fmt: skip
        coin = a.group_by("symbol", "ts").agg(pl.col("net").sum().alias("value"))
        parts.append(coin.select(pl.lit("moeda").alias("dimension"), pl.col("symbol").alias("key"),
                                 "ts", "value"))  # fmt: skip
    o = outcomes.filter(pl.col("net").is_not_null()) if "net" in outcomes.columns else outcomes
    if not o.is_empty():
        parts.append(o.select(
            pl.lit("estrategia_hora").alias("dimension"),
            (pl.col("strategy") + "|" + pl.col("ts").dt.strftime("%Hh UTC")).alias("key"),
            "ts", pl.col("net").alias("value")))  # fmt: skip
    if not parts:
        return pl.DataFrame(schema=schema)
    return pl.concat(parts).select(schema.keys()).cast(schema)


def _p_value(v: np.ndarray, sign: float) -> float:
    """p-valor bilateral de média zero; 1 se a média trocou de sinal ou não dá para medir."""
    if len(v) < 2 or v.std(ddof=1) == 0 or np.sign(v.mean()) != sign:
        return 1.0
    t = v.mean() / (v.std(ddof=1) / math.sqrt(len(v)))
    return float(2 * stats.t.sf(abs(t), len(v) - 1))


def _bh_reach(p: np.ndarray, m: int) -> int:
    """O degrau mais alto do Benjamini-Hochberg que os p-valores `p` sustentam: o maior k com
    pelo menos k - 1 deles abaixo de k·ALPHA/m. Um grupo de fora dos `p` alcança esse degrau."""
    if m < 1 or not len(p):
        return 1
    k = np.arange(1, m + 1)
    below = (p[:, None] < k * ALPHA / m).sum(axis=0)
    return int(k[below >= k - 1].max())


def _bh_steps(p: np.ndarray, m: int) -> np.ndarray:
    """Para cada grupo, o degrau k do Benjamini-Hochberg ao seu alcance, com os outros como estão.

    O grupo i é descoberta se, e só se, p_i < k_i·ALPHA/m: com pelo menos k - 1 outros abaixo de
    k·ALPHA/m, os k menores ficam todos abaixo, e o BH rejeita os k. Quando ninguém mais está
    forte, k = 1 e a régua é a de Bonferroni.
    """
    if m < 1 or not len(p):
        return np.ones(len(p), dtype=int)
    k = np.arange(1, m + 1)
    below = p[:, None] < k * ALPHA / m
    others = below.sum(axis=0)[None, :] - below
    return np.where(others >= k - 1, k, 0).max(axis=1)


def _robust_p(v: np.ndarray, day: np.ndarray, days: np.ndarray, p: float,
              sign: float) -> tuple[float, float]:  # fmt: skip
    """(p que vale para o grupo, fração dos dias com o sinal da média).

    Vale o pior entre o p de todos os dias e o de tirar cada dia sozinho. Com menos de
    `MIN_DAYS` dias, ou sem o mesmo sinal na maioria deles, o grupo não pode passar: p = 1.
    """
    agree = float(np.mean([np.sign(v[day == d].mean()) == sign for d in days]))
    if len(days) < MIN_DAYS or agree < DAY_AGREEMENT:
        return 1.0, agree
    worst = max((_p_value(v[day != d], sign) for d in days), default=1.0)
    return max(p, worst), agree


def _bh_family(tested: list[tuple], members: list[Watch]) -> list[Evidence]:
    """Benjamini-Hochberg numa família: anota o degrau e o tamanho da família em cada grupo
    (`members` são todos os grupos dela, testáveis ou não) e devolve as descobertas."""
    m = len(tested)
    raw = np.array([x[-1] for x in tested], dtype=float)
    # Tirar um dia e falhar nos dias só aumentam o p. Com o p simples de todos, nenhum degrau
    # passa de `reach`; quem fica acima de reach·ALPHA/m não passa nem conta para os outros, e o
    # valor exato dele não muda nada: pula a conta mais cara.
    limit = _bh_reach(raw, m) * ALPHA / m if m else 0.0
    robust, agreement = raw.copy(), {}
    for i, (w, v, day, days, p) in enumerate(tested):
        if p < limit:
            robust[i], agreement[i] = _robust_p(v, day, days, p, np.sign(w.mean))
    steps = _bh_steps(robust, m)
    outside = _bh_reach(robust, m)
    for w in members:
        w.step, w.comparisons = outside, m
    found = []
    for i, (w, _, _, days, _) in enumerate(tested):
        w.step = int(steps[i])
        p_adj = min(1.0, robust[i] * m / w.step)
        if p_adj < ALPHA:
            found.append(Evidence(w.dimension, w.key, w.n, w.mean, w.t_stat, p_adj, len(days),
                                  agreement[i]))  # fmt: skip
    return found


def mine_lessons(obs: pl.DataFrame) -> Scan:
    """Procura grupos cujo resultado médio é diferente de zero de forma robusta.

    Para virar candidata, a média do grupo tem que: ter `MIN_CASES` períodos em `MIN_DAYS`
    dias ou mais; ter o mesmo sinal na maioria dos dias; e passar no teste t com a correção de
    Benjamini-Hochberg (uma comparação por grupo com amostra suficiente, dentro da família dele:
    moedas de um lado, lados e horários do outro), usando o pior p-valor entre o de todos os
    dias e o de tirar qualquer dia sozinho (um efeito de um dia só não é padrão). Grupo que
    falha nos dias entra no BH com p = 1: conta como comparação, mas não ajuda ninguém a descer
    de régua.
    """
    tested, watching, largest, best_key = [], [], 0, "-"
    for (dim, key), g in obs.group_by("dimension", "key"):
        n = g.height
        if n > largest:
            largest, best_key = n, f"{key}"
        v, day = g["value"].to_numpy(), g["ts"].dt.date().to_numpy()
        days = np.unique(day)
        mean = float(v.mean())
        sd = float(v.std(ddof=1)) if n > 1 else 0.0
        t = mean / (sd / math.sqrt(n)) if sd > 0 else 0.0
        w = Watch(dim, key, n, len(days), mean, t, last=g["ts"].max())
        watching.append(w)
        if n < MIN_CASES or sd == 0:
            continue
        tested.append((w, v, day, days, _p_value(v, np.sign(mean))))
    found, sizes = [], {}
    for fam in FAMILIES:
        mine = [x for x in tested if family(x[0].dimension) == fam]
        sizes[fam] = len(mine)
        found += _bh_family(mine, [w for w in watching if family(w.dimension) == fam])
    found.sort(key=lambda e: e.p_adj)
    watching.sort(key=lambda w: (-w.n, w.dimension, w.key))
    return Scan(found, len(tested), largest, best_key, watching, sizes)


def bar_t(n: int, groups: int, step: int = 1) -> float:
    """O |t| que um grupo com `n` ciclos precisa passar, com `groups` comparações, no degrau
    `step` do Benjamini-Hochberg (p < step·ALPHA/groups; com step = 1 é a régua de Bonferroni)."""
    if n < 2 or groups < 1:
        return math.inf
    return float(stats.t.isf(ALPHA * min(step, groups) / (2 * groups), n - 1))


def chance_level(groups: list[tuple[int, int]], q: float = 0.5) -> float | None:
    """Até onde o acaso sozinho costuma levar o grupo mais forte, em fração da régua.

    `groups` traz, para cada grupo, (ciclos, comparações na família dele). Sem efeito nenhum, o
    |t| de um grupo com n ciclos segue uma t de Student com n - 1 graus de liberdade, e a régua
    de cada um é a do degrau 1 (ninguém forte por perto). Devolve o quantil `q` (a mediana, por
    padrão) do maior |t|/régua entre eles. Com dezenas de grupos fica em 65–75%: o mais forte
    parado ali não é padrão, é o tamanho do acaso.
    """
    ok = [(n, m) for n, m in groups if n >= 2 and m >= 1]
    if not ok:
        return None
    df = np.array([n - 1 for n, _ in ok], dtype=float)
    bar = stats.t.isf(ALPHA / (2 * np.array([m for _, m in ok], dtype=float)), df)
    lo, hi = 0.0, 2.0
    for _ in range(30):  # P(todos abaixo de x) = produto dos P(|t| < x·régua)
        x = (lo + hi) / 2
        if np.prod(1 - 2 * stats.t.sf(x * bar, df)) < q:
            lo = x
        else:
            hi = x
    return (lo + hi) / 2


@dataclass
class Snapshot:
    """O que a memória sabia logo depois de um ciclo fechar."""

    at: datetime  # quando o último ciclo contado fechou
    periods: int
    paper: int
    replay: int
    scan: Scan


def memory_history(assets: pl.DataFrame, outcomes: pl.DataFrame) -> list[Snapshot]:
    """A memória refeita ciclo a ciclo: em cada fechamento, a varredura com o que já tinha fechado.

    É a mesma conta do relatório, só que olhando para trás; os ciclos reconstruídos entram na
    data em que fecharam, como se tivessem sido gravados na hora.
    """
    if assets.is_empty():
        return []
    a = assets.with_columns(
        (pl.col("ts") + pl.duration(hours=pl.col("horizon_h"))).alias("closed_at")
    )
    o = outcomes
    if not o.is_empty():
        o = o.with_columns(pl.col("end_ts").alias("closed_at"))
    periods = a.select("strategy", "ts", "mode", "closed_at").unique()
    out = []
    for at in sorted(periods["closed_at"].unique().to_list()):
        sa = a.filter(pl.col("closed_at") <= at)
        so = o.filter(pl.col("closed_at") <= at) if not o.is_empty() else o
        done = periods.filter(pl.col("closed_at") <= at)
        out.append(Snapshot(at, done.height, done.filter(pl.col("mode") == "paper").height,
                            done.filter(pl.col("mode") == "replay").height,
                            mine_lessons(observations(sa, so))))  # fmt: skip
    return out


def update_lessons(journal: Journal, scan: Scan, now: datetime) -> dict[str, list[str]]:
    """Aplica a varredura à tabela de lições. Devolve o que mudou, por tipo de mudança.

    Candidata: aparece uma vez e espera a sua decisão. Ativa (aprovada) que para de se
    confirmar, ou passa da validade, vira vencida. Recusada nunca volta sozinha.
    """
    existing = {r["id"]: r for r in journal.lessons().iter_rows(named=True)}
    changes: dict[str, list[str]] = {"nova": [], "vencida": [], "reaberta": []}
    seen = set()
    for e in scan.found:
        seen.add(e.id)
        old = existing.get(e.id)
        status, created = "candidata", now
        valid_until = now + timedelta(days=VALID_DAYS)
        if old:
            created = old["created_at"]
            if old["status"] in ("ativa", "recusada"):
                status, valid_until = old["status"], old["valid_until"]
            elif old["status"] == "vencida":
                changes["reaberta"].append(e.rule)
        else:
            changes["nova"].append(e.rule)
        journal.upsert_lesson({
            "id": e.id, "rule": e.rule, "dimension": e.dimension, "key": e.key,
            "direction": e.direction, "n": e.n, "mean": e.mean, "t_stat": e.t_stat,
            "p_adj": e.p_adj, "days": e.days, "status": status, "created_at": created,
            "updated_at": now, "valid_until": valid_until,
        })  # fmt: skip
    for lid, old in existing.items():
        expired = old["valid_until"] < now
        gone = lid not in seen
        if old["status"] == "ativa" and (gone or expired):
            journal.set_lesson_status(lid, "vencida", now)
            changes["vencida"].append(old["rule"])
        elif old["status"] == "candidata" and gone:
            journal.set_lesson_status(lid, "vencida", now)
    return changes


# ---------------------------------------------------------------- texto


def _contrib(x: AssetLine) -> str:
    tag = " [stop]" if x.stopped else ""
    return f"{x.symbol} ({'compra' if x.side > 0 else 'venda'}{tag}) {pct(x.net, 3)}"


def render_strategy(r: CycleReport, ref: Reference, capital: float, share: float,
                    closed_net: list[float], last: dict | None) -> list[str]:  # fmt: skip
    state = "fecha" if r.minutes_left >= 0 else "fechou"
    left = f"{abs(r.minutes_left) // 60} h {abs(r.minutes_left) % 60:02d} min"
    out = [f"== {r.strategy} · decisão de {brt(r.ts)} · {state} em {left} "
           f"(resultado parcial, preço de agora)"]  # fmt: skip
    usdt = r.net * capital * share
    out.append(f"   Líquido {pct(r.net)} = bruto {pct(r.gross)} · funding {pct(-r.funding)} · "
               f"custo {pct(-r.cost)}  (≈ {usdt:+.2f} USDT em {capital * share:,.0f})")  # fmt: skip
    out.append(f"   Contra o backtest: {verdict(r.net, ref)}; esperado por período "
               f"{pct(ref.mean)} ± {ref.sd * 100:.2f}%")  # fmt: skip
    n = len(r.measured)
    if n:
        out.append(f"   Acertou {r.hits} de {n} posições · compras {pct(r.side_net(1))} · "
                   f"vendas {pct(r.side_net(-1))} · exposição {r.exposure * 100:.0f}% · "
                   f"{r.entered} entraram e {r.exited} saíram nesta decisão")  # fmt: skip
        if r.stopped:
            names = " · ".join(f"{x.symbol} {pct(x.ret * x.side, 1)}" for x in r.stopped)
            out.append(f"   Paradas no stop ({len(r.stopped)}): {names}; "
                       "saída no fechamento da hora em que o stop disparou")  # fmt: skip
        ranked = sorted(r.measured, key=lambda x: x.net)
        best = [x for x in ranked[::-1][:3] if x.net > 0]
        worst = [x for x in ranked[:3] if x.net < 0]
        if best:
            out.append("   Deu certo:  " + " · ".join(_contrib(x) for x in best))
        if worst:
            out.append("   Deu errado: " + " · ".join(_contrib(x) for x in worst))
    total = sum(closed_net) + r.net
    expected, half, status = band(total, len(closed_net) + 1, ref)
    small = " (poucos períodos: só pega desastre)" if len(closed_net) < 30 else ""
    out.append(f"   Acumulado em papel ({len(closed_net)} fechados + este): {pct(total)} · faixa "
               f"{pct(expected - half)} a {pct(expected + half)} · {status}{small}")  # fmt: skip
    if last:
        diff = last["final"] - last["predicted"]
        out.append(f"   Relatório anterior ({brt(last['ts'])}): previu {pct(last['predicted'])}, "
                   f"fechou {pct(last['final'])} (erro do parcial {pct(diff)})")  # fmt: skip
    for w in r.warnings:
        out.append(f"   ! {w}")
    return out


def render_lessons(journal: Journal, scan: Scan | None, changes: dict[str, list[str]]) -> list[str]:
    out = ["== O que a memória aprendeu"]
    active = journal.lessons("ativa")
    cand = journal.lessons("candidata")
    if scan is not None:
        if not scan.largest:
            out.append("   Nenhum período fechado com resultado por ativo ainda: só o registro.")
        elif not scan.groups:
            out.append(f"   Ainda não há amostra para concluir nada: o maior grupo tem "
                       f"{scan.largest} período(s) ({scan.best_key}); o mínimo é {MIN_CASES}, "
                       f"em {MIN_DAYS}+ dias.")  # fmt: skip
        else:
            split = ", ".join(f"{scan.families[k]} {label}" for k, label in FAMILIES.items()
                              if scan.families.get(k))  # fmt: skip
            out.append(f"   Procurei padrões em {scan.groups} grupos com {MIN_CASES}+ "
                       f"períodos ({split}, cada família com a sua régua; maior: "
                       f"{scan.largest}); candidatas: {len(scan.found)}.")  # fmt: skip
    for kind, label in (("nova", "Nova lição candidata"), ("vencida", "Lição vencida"),
                        ("reaberta", "Lição de volta para revisão")):  # fmt: skip
        out += [f"   {label}: {rule}" for rule in changes.get(kind, [])]
    for row in active.iter_rows(named=True):
        out.append(f"   Ativa: {row['rule']} (válida até {brt(row['valid_until'], '%d/%m')})")
    if cand.height:
        out.append(f"   {cand.height} lição(ões) candidata(s) esperando a sua decisão: "
                   "cripto licoes")  # fmt: skip
    return out


def render_total(reports: list[CycleReport], cfg: SignalsConfig) -> list[str]:
    capital = cfg.capital_usdt
    net = sum(r.net * cfg.allocation.get(r.strategy, 0.0) for r in reports)
    return [f"== Carteira (as {len(reports)} estratégias somadas, capital {capital:,.0f} USDT): "
            f"{pct(net)} parcial ≈ {net * capital:+.2f} USDT"]  # fmt: skip
