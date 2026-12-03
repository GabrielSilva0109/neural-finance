"""Fase 1 em cripto: existe vantagem líquida?

Barras de 1 min -> features -> triple barrier -> LightGBM em walk-forward -> backtest com
taxas, slippage e funding, em cada cenário de custo. O hold-out não é tocado.
Cada rodada tem sua config em configs/cripto/ (fase1_r1.yaml, fase1_r2.yaml...).

    uv run python scripts/cripto/fase1.py                    # rodada mais recente
    uv run python scripts/cripto/fase1.py --config fase1_r1  # repete a rodada 1
    uv run python scripts/cripto/fase1.py --horizontes 1440
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import BaseModel

from neural_finance.backtest.engine import Costs, run_backtest, signals, top_days_share
from neural_finance.config import CONFIGS, load_yaml, resolve
from neural_finance.features.context import build_features, feature_names
from neural_finance.labels.triple_barrier import barrier_width, triple_barrier
from neural_finance.models.baseline import Baseline
from neural_finance.training.walkforward import walk_forward
from neural_finance.venues.binance.bars import load_funding, load_klines, load_metrics
from neural_finance.venues.binance.config import load_crypto_config


class Horizon(BaseModel):
    minutes: int
    k: float


class WalkForward(BaseModel):
    first_test: date
    train_months: int = 12
    sample_every: int = 5


class CostScenario(BaseModel):
    name: str
    fee: float
    slippage: float

    @property
    def costs(self) -> Costs:
        return Costs(self.fee, self.slippage)


class Criteria(BaseModel):
    """Definido antes de rodar. Uma linha (limiar) passa se cumprir tudo."""

    min_trades: int = 100
    min_months_positive: float = 0.5
    max_top5_share: float = 0.5
    min_thresholds_passing: int = 3  # de quantos limiares a combinação precisa


class Research(BaseModel):
    symbol: str
    cross_symbol: str | None = None
    feature_variants: dict[str, list[str]] = {"base": ["base"]}
    vol_feature: str = "vol_60"
    horizons: list[Horizon]
    min_width: float
    thresholds: list[float]
    walk_forward: WalkForward
    holdout_start: date
    costs: list[CostScenario]
    criteria: Criteria = Criteria()
    output: Path


def naive_ms(s: pl.Series) -> np.ndarray:
    return s.dt.replace_time_zone(None).cast(pl.Datetime("ms")).to_numpy()


def evaluate(trades: pl.DataFrame, scenario: CostScenario, days: float) -> dict:
    if trades.is_empty():
        return {"net_bps": 0.0, "total_net": 0.0, "months_positive": 0.0, "top5": float("nan")}
    t = trades.with_columns(
        (pl.col("gross") - scenario.costs.round_trip - pl.col("funding")).alias("net")
    )
    monthly = t.group_by(pl.col("signal_ts").dt.truncate("1mo")).agg(pl.col("net").sum())
    return {
        "net_bps": float(t["net"].mean() * 1e4),
        "total_net": float(t["net"].sum()),
        "months_positive": float((monthly["net"] > 0).mean()),
        "top5": top_days_share(t),
    }


def passes(row: dict, c: Criteria) -> bool:
    return (
        row["trades"] >= c.min_trades
        and row["net_bps"] > 0
        and row["months_positive"] >= c.min_months_positive
        and np.isfinite(row["top5"])
        and row["top5"] <= c.max_top5_share
    )


def run_one(variant, sets, hz, cfg, bars, feats, funding, out) -> list[dict]:
    t0 = time.monotonic()
    names = feature_names(sets)
    width = barrier_width(feats[cfg.vol_feature].to_numpy(), hz.minutes, hz.k, cfg.min_width)
    lab = triple_barrier(bars, width, hz.minutes)
    ts = naive_ms(bars["ts"])
    valid = lab["valid"].to_numpy()
    offset = lab["exit_offset"].fill_null(0).to_numpy()
    exit_ts = ts + (offset + 1).astype("timedelta64[m]")
    exit_ts[~valid] = np.datetime64("9999-01-01")  # inválidas nunca entram no treino

    folds = walk_forward(
        ts, exit_ts, cfg.walk_forward.first_test, cfg.holdout_start,
        cfg.walk_forward.train_months, embargo=timedelta(minutes=hz.minutes),
    )  # fmt: skip
    x = feats.select(names).to_numpy()
    y = lab["label"].to_numpy()
    proba = np.full((len(ts), 3), np.nan)
    in_test = np.zeros(len(ts), dtype=bool)
    gain = np.zeros(len(names))
    for f in folds:
        train = f.train_idx[valid[f.train_idx]][:: cfg.walk_forward.sample_every]
        test = f.test_idx[valid[f.test_idx]]
        if len(train) < 10_000 or len(test) == 0:
            continue
        model = Baseline().fit(x[train], y[train])
        proba[test] = model.predict_proba(x[test])
        in_test[test] = True
        gain += model.model.booster_.feature_importance("gain")

    counts = lab.filter(pl.Series(in_test))["label"].value_counts(normalize=True)
    rates = {int(r["label"]): float(r["proportion"]) for r in counts.iter_rows(named=True)}
    print(
        f"\n== {hz.minutes} min · {variant} ({len(names)} features) · largura mediana "
        f"{np.nanmedian(width[in_test]) * 1e4:.0f} bps · rótulos: sobe {rates.get(1, 0):.0%}, "
        f"desce {rates.get(-1, 0):.0%}, nada {rates.get(0, 0):.0%} · {time.monotonic() - t0:.0f} s"
    )
    top = np.argsort(gain)[::-1][:8]
    share = gain / max(gain.sum(), 1e-12)
    print("   mais usadas: " + ", ".join(f"{names[i]} {share[i]:.0%}" for i in top))
    pl.DataFrame(
        {"ts": ts[in_test], "p_down": proba[in_test, 0], "p_flat": proba[in_test, 1],
         "p_up": proba[in_test, 2], "label": y[in_test]}
    ).write_parquet(out / f"preds_{variant}_h{hz.minutes}.parquet")  # fmt: skip

    f_ts, f_rate = naive_ms(funding["ts"]), funding["rate"].to_numpy()
    days = (cfg.holdout_start - cfg.walk_forward.first_test).days
    long_ret, short_ret = lab["long_ret"].to_numpy(), lab["short_ret"].to_numpy()
    print(
        "   limiar  trades  /dia  bruto bps  "
        + "  ".join(
            f"{s.name + ' (' + format(s.costs.round_trip * 1e4, '.0f') + ' bps)':>22}"
            for s in cfg.costs
        )  # fmt: skip
    )
    rows = []
    for thr in cfg.thresholds:
        sig = signals(np.nan_to_num(proba[:, 0]), np.nan_to_num(proba[:, 2]), thr)
        sig[~in_test] = 0
        # custo zero aqui: cada cenário desconta o seu em evaluate()
        trades = run_backtest(ts, sig, long_ret, short_ret, offset, Costs(0, 0), f_ts, f_rate)
        trades.write_parquet(out / f"trades_{variant}_h{hz.minutes}_t{thr:.2f}.parquet")
        gross = float(trades["gross"].mean() * 1e4) if trades.height else 0.0
        cells = []
        for s in cfg.costs:
            e = evaluate(trades, s, days)
            row = {
                "variant": variant, "horizon": hz.minutes, "threshold": thr,
                "scenario": s.name, "trades": trades.height, "gross_bps": gross, **e,
            }  # fmt: skip
            row["passes"] = passes(row, cfg.criteria)
            rows.append(row)
            mark = "✓" if row["passes"] else " "
            cells.append(f"{e['net_bps']:+7.1f} bps {e['months_positive']:4.0%} meses{mark}")
        print(
            f"   {thr:6.2f}  {trades.height:6d}  {trades.height / days:4.1f}  {gross:+9.1f}  "
            + "  ".join(f"{c:>22}" for c in cells)
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    latest = sorted(p.stem for p in (CONFIGS / "cripto").glob("fase1_r*.yaml"))[-1]
    parser.add_argument("--config", default=latest)
    parser.add_argument("--horizontes", nargs="+", type=int)
    args = parser.parse_args()
    cfg = Research.model_validate(load_yaml("cripto", args.config))
    if args.horizontes:
        cfg.horizons = [h for h in cfg.horizons if h.minutes in args.horizontes]

    data = load_crypto_config()
    t0 = time.monotonic()
    end = cfg.holdout_start - timedelta(days=1)
    bars = load_klines(data.root, cfg.symbol, end=end)
    funding = load_funding(data.root, cfg.symbol)
    metrics = load_metrics(data.root, cfg.symbol)
    other = load_klines(data.root, cfg.cross_symbol, end=end) if cfg.cross_symbol else None
    all_sets = sorted({s for sets in cfg.feature_variants.values() for s in sets})
    feats = build_features(bars, all_sets, funding, metrics, other)
    print(
        f"[{args.config}] {cfg.symbol}: {bars.height:,} barras de {bars['ts'].min():%Y-%m-%d} "
        f"a {bars['ts'].max():%Y-%m-%d} ({int(bars['filled'].sum()):,} minutos preenchidos), "
        f"{funding.height} cobranças de funding, {metrics.height:,} leituras de posicionamento. "
        f"Hold-out a partir de {cfg.holdout_start}. ({time.monotonic() - t0:.0f} s)"
    )

    run = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    out = resolve(cfg.output) / cfg.symbol / f"{args.config}-{run}"
    out.mkdir(parents=True, exist_ok=True)
    rows = [
        r
        for hz in cfg.horizons
        for variant, sets in cfg.feature_variants.items()
        for r in run_one(variant, sets, hz, cfg, bars, feats, funding, out)
    ]

    c = cfg.criteria
    print(
        f"\nCritério (definido antes): líquido > 0, ≥ {c.min_months_positive:.0%} dos meses "
        f"positivos, ≤ {c.max_top5_share:.0%} do lucro nos 5 melhores dias e ≥ {c.min_trades} "
        f"trades, em pelo menos {c.min_thresholds_passing} dos {len(cfg.thresholds)} limiares."
    )
    verdicts = (
        pl.DataFrame(rows)
        .group_by("variant", "horizon", "scenario", maintain_order=True)
        .agg(pl.col("passes").sum().alias("limiares_ok"))
        .with_columns((pl.col("limiares_ok") >= c.min_thresholds_passing).alias("aprovado"))
    )
    approved = verdicts.filter("aprovado")
    if approved.is_empty():
        print("Nenhuma combinação aprovada.")
    else:
        print("Aprovadas (ainda precisam do hold-out e de revisão):")
        for r in approved.iter_rows(named=True):
            print(f"  {r['variant']} · {r['horizon']} min · {r['scenario']}: {r['limiares_ok']}")
    (out / "summary.json").write_text(
        json.dumps(
            {
                "config": cfg.model_dump(mode="json"),
                "results": rows,
                "verdicts": verdicts.to_dicts(),
            },
            indent=2,
            default=str,
        ),  # fmt: skip
        encoding="utf-8",
    )
    print(f"\nResultados em {out}")


if __name__ == "__main__":
    main()
