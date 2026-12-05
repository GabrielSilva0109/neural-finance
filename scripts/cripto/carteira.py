"""Carteira comprada e vendida em vários perpétuos: existe vantagem líquida?

Lê configs/cripto/carteira_rN.yaml e o universo montado por binance_universe.py.
Fatores com direção fixada antes, uma combinação deles e um LightGBM em walk-forward.
Tudo com custo sobre o giro e funding. O hold-out não é lido.

    uv run python scripts/cripto/carteira.py
    uv run python scripts/cripto/carteira.py --config carteira_r3
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import BaseModel

from neural_finance.backtest.portfolio import run_portfolio, summarize
from neural_finance.config import CONFIGS, load_yaml, resolve
from neural_finance.features.cross_section import (
    FEATURES,
    compute_features,
    cross_rank,
    eligible,
    forward_returns,
)
from neural_finance.features.positioning import (
    POSITIONING,
    load_positioning,
    positioning_features,
)
from neural_finance.training.walkforward import walk_forward
from neural_finance.venues.binance.config import load_crypto_config
from neural_finance.venues.binance.panel import load_panel


class Signal(BaseModel):
    feature: str
    sign: int


class ModelCfg(BaseModel):
    train_months: int = 12
    step_h: int = 8
    seq_len: int = 12  # passos de 8 h que a rede convolucional enxerga (4 dias)
    seeds: int = 3  # redes treinadas por janela, com a previsão em média


class Cost(BaseModel):
    name: str
    per_side: float


class Criteria(BaseModel):
    min_sharpe: float = 1.0
    min_months_positive: float = 0.55
    max_top5_share: float = 0.5
    both_halves_positive: bool = True
    max_drawdown: float | None = None


class Research(BaseModel):
    panel_start: date
    eval_start: date
    holdout_start: date
    universe_top: int
    min_history_days: int = 60
    k: int
    horizons_h: list[int]
    rebalance_hour: int = 1
    signals: dict[str, Signal]
    combo: bool = True
    model: ModelCfg = ModelCfg()
    run_signals: list[str] | None = None  # None: todos (fatores, combo e modelo)
    only: list[str] | None = None  # combinações "sinal@horas" a rodar (None: todas)
    report_from: date | None = None  # mede só a partir desta data (a carteira roda antes)
    k_exit: int | None = None  # faixa de tolerância para sair da carteira
    target_vol: float | None = None  # volatilidade anual desejada (None: sem escala)
    vol_window_days: int = 30
    prior_vol: float = 0.6
    costs: list[Cost]
    decision_cost: str | None = None  # cenário que decide a aprovação (None: todos)
    criteria: Criteria = Criteria()
    output: Path


MODEL_PARAMS = {
    "n_estimators": 300, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 200,
    "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "verbose": -1,
}  # fmt: skip


def grid_rows(panel, start: date, step_h: int, first_hour: int) -> np.ndarray:
    """Linhas do painel a partir de `start`, nas horas first_hour + múltiplos de step_h."""
    hours = panel.hours.astype("datetime64[h]").astype("int64") % 24
    after = panel.hours >= np.datetime64(start.isoformat(), "ms")
    return np.flatnonzero(after & ((hours - first_hour) % step_h == 0))


REDES = {"rede_mlp": "mlp", "rede_cnn": "cnn"}  # sinal -> tipo em models/rede.py
POS_SUFFIX = "_pos"  # "modelo_pos", "rede_mlp_pos"...: as 14 features mais as de posicionamento


def model_spec(name: str) -> tuple[str | None, list[str]] | None:
    """(tipo da rede ou None para o LightGBM, features) de um sinal de modelo.

    `modelo`, `rede_mlp` e `rede_cnn` usam as 14 features; com o sufixo `_pos` ganham as de
    posicionamento. Devolve None se `name` não for um modelo (é um fator ou a combinação).
    """
    base = name.removesuffix(POS_SUFFIX)
    if base != "modelo" and base not in REDES:
        return None
    return REDES.get(base), (FEATURES + POSITIONING if name.endswith(POS_SUFFIX) else FEATURES)


def model_scores(
    cfg, panel, ranks, horizon, rows_8h, mask_8h, ret, fund,
    rede: str | None = None, features: list[str] = FEATURES,
) -> np.ndarray:  # fmt: skip
    """Previsões fora da amostra em `rows_8h` (walk-forward mensal com purga).

    `rede=None`: LightGBM (o baseline). `rede="mlp"` ou `"cnn"`: a rede da fase 2, com o mesmo
    alvo, as mesmas janelas de treino e teste e a mesma purga. `features`: quais percentis
    entram (as 14 de sempre, ou elas mais as de posicionamento).
    """
    import lightgbm as lgb

    from neural_finance.models.rede import Rede, RedeParams, build_sequences

    n_r, n_s = mask_8h.shape
    x = np.stack([ranks[f][rows_8h] for f in features], axis=-1)  # (linhas, ativos, feats)
    seq_len = cfg.model.seq_len if rede == "cnn" else 1
    target = ret - np.nan_to_num(fund)
    y = cross_rank(target, mask_8h & np.isfinite(target)) - 0.5
    r_idx, s_idx = np.nonzero(mask_8h & np.isfinite(y))
    ts = panel.hours[rows_8h][r_idx]
    exit_ts = ts + np.timedelta64(horizon, "h").astype("timedelta64[ms]")
    folds = walk_forward(ts, exit_ts, cfg.eval_start, cfg.holdout_start, cfg.model.train_months)
    # amostras de teste: todas as linhas elegíveis do mês, mesmo sem alvo conhecido
    all_r, all_s = np.nonzero(mask_8h)
    all_ts = panel.hours[rows_8h][all_r]
    score = np.full((n_r, n_s), np.nan)
    for f in folds:
        if len(f.train_idx) < 2000:
            continue
        tr = f.train_idx
        t0 = np.datetime64(f.test_start.isoformat(), "ms")
        t1 = np.datetime64(f.test_end.isoformat(), "ms")
        te = np.flatnonzero((all_ts >= t0) & (all_ts < t1))
        if rede is None:
            model = lgb.LGBMRegressor(**MODEL_PARAMS, random_state=0)
            model.fit(x[r_idx[tr], s_idx[tr]], y[r_idx[tr], s_idx[tr]])
            if len(te):
                score[all_r[te], all_s[te]] = model.predict(x[all_r[te], all_s[te]])
        else:
            net = Rede(RedeParams(kind=rede, seeds=cfg.model.seeds))
            net.fit(
                build_sequences(x, r_idx[tr], s_idx[tr], seq_len), y[r_idx[tr], s_idx[tr]],
                ts[tr], exit_ts[tr],
            )  # fmt: skip
            if len(te):
                score[all_r[te], all_s[te]] = net.predict(
                    build_sequences(x, all_r[te], all_s[te], seq_len)
                )
    return score


def passes(s: dict, halves: tuple[float, float], c: Criteria) -> bool:
    return (
        s["sharpe"] >= c.min_sharpe
        and s["months_positive"] >= c.min_months_positive
        and np.isfinite(s["top5_share"])
        and s["top5_share"] <= c.max_top5_share
        and (not c.both_halves_positive or min(halves) > 0)
        and (c.max_drawdown is None or s["max_drawdown"] <= c.max_drawdown)
    )


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # "✓" e "—" quebram em pipe no Windows (cp1252)
    parser = argparse.ArgumentParser(description=__doc__)
    latest = sorted(p.stem for p in (CONFIGS / "cripto").glob("carteira_r*.yaml"))[-1]
    parser.add_argument("--config", default=latest)
    args = parser.parse_args()
    cfg = Research.model_validate(load_yaml("cripto", args.config))
    data = load_crypto_config()

    t0 = time.monotonic()
    universe = json.loads((data.root / "_universe" / "candidates.json").read_text())
    symbols = universe["candidates"]
    panel = load_panel(data.root, symbols, cfg.panel_start, cfg.holdout_start)
    feats = compute_features(panel)
    print(
        f"[{args.config}] Painel: {panel.shape[0]:,} horas × {panel.shape[1]} ativos "
        f"({len(universe['retired'])} retirados no meio do caminho). "
        f"Avaliação de {cfg.eval_start} a {cfg.holdout_start}. ({time.monotonic() - t0:.0f} s)"
    )

    # base de 8 h para o modelo; as grades de cada horizonte são subconjuntos dela
    rows_8h = grid_rows(panel, cfg.panel_start + timedelta(days=60), 8, cfg.rebalance_hour)
    mask_8h = eligible(panel, rows_8h, cfg.universe_top, cfg.min_history_days * 24)
    need_pos = any(n.endswith(POS_SUFFIX) for n in cfg.run_signals or [])
    if need_pos:
        t_pos = time.monotonic()
        metrics = load_positioning(data.root, panel.symbols, cfg.panel_start, cfg.holdout_start)
        feats.update(positioning_features(panel, metrics))
        print(
            f"Posicionamento: {len(metrics)} ativos com leituras. "
            f"({time.monotonic() - t_pos:.0f} s)"
        )
        del metrics
    names = FEATURES + (POSITIONING if need_pos else [])
    ranks = {f: np.full(panel.shape, np.nan) for f in names}
    for f in names:
        ranks[f][rows_8h] = cross_rank(feats[f][rows_8h], mask_8h)
    del feats
    print(f"Universo médio por rebalanceamento: {mask_8h.sum(1).mean():.1f} ativos.")
    if need_pos:  # só presença de dado, sem olhar retorno: não decide nada
        before = (panel.hours[rows_8h] < np.datetime64(cfg.eval_start.isoformat(), "ms"))[:, None]
        print("Cobertura do posicionamento entre os elegíveis (antes de "
              f"{cfg.eval_start} / depois):")  # fmt: skip
        for f in POSITIONING:
            have = np.isfinite(ranks[f][rows_8h])
            pre = have[mask_8h & before].mean()
            post = have[mask_8h & ~before].mean()
            print(f"   {f:17s} {pre:5.0%} / {post:5.0%}")

    eval_from = np.datetime64(cfg.eval_start.isoformat(), "ms")
    report_from = np.datetime64((cfg.report_from or cfg.eval_start).isoformat(), "ms")
    mid = report_from + (np.datetime64(cfg.holdout_start.isoformat(), "ms") - report_from) // 2
    run = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    out = resolve(cfg.output) / "carteira" / f"{args.config}-{run}"
    out.mkdir(parents=True, exist_ok=True)
    results = []

    for horizon in cfg.horizons_h:
        t1 = time.monotonic()
        ret8, fund8 = forward_returns(panel, rows_8h, horizon)
        scores = {name: s.sign * ranks[s.feature][rows_8h] for name, s in cfg.signals.items()}
        if cfg.combo:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # linhas sem universo
                scores["combo"] = np.nanmean(np.stack(list(scores.values())), axis=0)
        wanted = cfg.run_signals or [*scores, "modelo"]
        for name in wanted:
            spec = model_spec(name)
            if spec is not None:
                t2 = time.monotonic()
                scores[name] = model_scores(
                    cfg, panel, ranks, horizon, rows_8h, mask_8h, ret8, fund8, *spec
                )
                print(f"   {name}: treinado em {time.monotonic() - t2:.0f} s")
        scores = {name: scores[name] for name in wanted}
        per_year = 365 * 24 / horizon

        # rebalanceamentos deste horizonte, só no período avaliado e com saída antes do hold-out
        times = panel.hours[rows_8h]
        step = (times.astype("datetime64[h]").astype("int64") - cfg.rebalance_hour) % horizon
        exit_ok = times + np.timedelta64(horizon, "h") <= np.datetime64(
            cfg.holdout_start.isoformat(), "ms"
        )
        sel = np.flatnonzero((times >= eval_from) & (step == 0) & exit_ok)
        print(f"\n== Rebalanceamento a cada {horizon} h: {len(sel)} períodos "
              f"({time.monotonic() - t1:.0f} s)")  # fmt: skip
        print(
            "   sinal          custo   ret a.a.  vol a.a.  Sharpe  max DD  meses+  top5   "
            "giro  expos.  bruto  funding  custo   2023    2024    2025    2026"
        )
        for name, sc in scores.items():
            if cfg.only is not None and f"{name}@{horizon}" not in cfg.only:
                continue
            for cost in cfg.costs:
                periods = run_portfolio(
                    times[sel], sc[sel], mask_8h[sel], ret8[sel], fund8[sel], cfg.k,
                    cost.per_side, k_exit=cfg.k_exit, target_vol=cfg.target_vol,
                    periods_per_year=per_year,
                    vol_window=int(cfg.vol_window_days * 24 / horizon), prior_vol=cfg.prior_vol,
                )  # fmt: skip
                periods.write_parquet(out / f"{name}_h{horizon}_{cost.name}.parquet")
                periods = periods.filter(pl.col("ts") >= report_from)
                s = summarize(periods, per_year)
                halves = (
                    float(periods.filter(pl.col("ts") < mid)["net"].sum()),
                    float(periods.filter(pl.col("ts") >= mid)["net"].sum()),
                )
                yearly = periods.group_by(pl.col("ts").dt.year().alias("y")).agg(
                    pl.col("net").sum()
                )
                by_year = {int(r["y"]): float(r["net"]) for r in yearly.iter_rows(named=True)}
                decides = cfg.decision_cost is None or cost.name == cfg.decision_cost
                ok = decides and passes(s, halves, cfg.criteria)
                results.append({"signal": name, "horizon_h": horizon, "cost": cost.name, **s,
                                "halves": halves, "by_year": by_year, "passes": ok})  # fmt: skip
                top5 = f"{s['top5_share']:5.0%}" if np.isfinite(s["top5_share"]) else "    —"
                years = "  ".join(f"{by_year.get(y, 0):+6.0%}" for y in (2023, 2024, 2025, 2026))
                print(
                    f"   {name:13s}  {cost.name:5s}  {s['ann_return']:+8.1%}  {s['ann_vol']:8.1%}"
                    f"  {s['sharpe']:+6.2f}  {s['max_drawdown']:6.1%}  {s['months_positive']:6.0%}"
                    f"  {top5}  {s['turnover']:5.2f}  {s['exposure']:5.2f}"
                    f"  {s['gross_ann']:+6.0%}  "
                    f"{-s['funding_ann']:+6.0%}  {-s['cost_ann']:+6.0%}  {years}"
                    f"{'  ✓' if ok else ''}"
                )

    c = cfg.criteria
    print(
        f"\nCritério (definido antes): Sharpe ≥ {c.min_sharpe}, ≥ {c.min_months_positive:.0%} "
        f"dos meses positivos, ≤ {c.max_top5_share:.0%} do lucro nos 5 melhores dias, as "
        "duas metades do período positivas"
        + (f", queda máxima ≤ {c.max_drawdown:.0%}" if c.max_drawdown is not None else "")
        + (f"; decide o custo '{cfg.decision_cost}'" if cfg.decision_cost else "")
        + "."
    )
    approved = [r for r in results if r["passes"]]
    if not approved:
        print("Nenhuma combinação aprovada.")
    for r in approved:
        print(f"  Aprovada: {r['signal']} · {r['horizon_h']} h · {r['cost']} "
              f"(Sharpe {r['sharpe']:.2f})")  # fmt: skip
    (out / "summary.json").write_text(
        json.dumps(
            {"config": cfg.model_dump(mode="json"), "results": results}, indent=2, default=str
        ),  # fmt: skip
        encoding="utf-8",
    )
    print(f"\nResultados em {out}")


if __name__ == "__main__":
    main()
