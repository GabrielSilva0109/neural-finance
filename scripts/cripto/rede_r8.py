"""Rodada 8 (15/12/2026): a rede com alvo de magnitude e nota neutra à volatilidade.

A grade, o mecanismo de cada variante e as regras de decisão estão em configs/cripto/rede_r8.yaml,
commitados antes de rodar. Mesmo painel, walk-forward, custo e critério da rodada 5; o período
reservado (a partir de 01/06/2026) não é lido.

Régua: a variante `posto` tem de repetir a rodada 5 exatamente (LightGBM e MLP). Se não repetir, o
código novo tem erro e a rodada vale nada.

    uv run python scripts/cripto/rede_r8.py
"""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
import carteira as C  # noqa: E402
from rede_diagnostico import extremes, ic_by_period, spread_by_period, t_stat  # noqa: E402

from neural_finance.backtest.portfolio import run_portfolio, summarize  # noqa: E402
from neural_finance.config import load_yaml, resolve  # noqa: E402
from neural_finance.features.cross_section import (  # noqa: E402
    FEATURES,
    compute_features,
    cross_rank,
    eligible,
    forward_returns,
)
from neural_finance.models.rede import Rede, RedeParams, build_sequences  # noqa: E402
from neural_finance.training.walkforward import walk_forward  # noqa: E402
from neural_finance.venues.binance.config import load_crypto_config  # noqa: E402
from neural_finance.venues.binance.panel import load_panel  # noqa: E402


def rank_target(raw: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """O alvo de hoje: percentil entre os elegíveis da hora, centrado em 0."""
    return cross_rank(raw, mask & np.isfinite(raw)) - 0.5


def z_target(raw: np.ndarray, mask: np.ndarray, clip: float) -> np.ndarray:
    """Alvo com magnitude: z-score entre os elegíveis da hora, cortado em ±clip."""
    out = np.full(raw.shape, np.nan)
    for r in range(raw.shape[0]):
        ok = mask[r] & np.isfinite(raw[r])
        if ok.sum() >= 2:
            v = raw[r, ok]
            sd = v.std()
            if sd > 0:
                out[r, ok] = np.clip((v - v.mean()) / sd, -clip, clip)
    return out


def neutralize(score: np.ndarray, factor: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Tira de cada linha a parte da nota explicada pelo fator (regressão entre os elegíveis)."""
    out = np.full(score.shape, np.nan)
    for r in range(score.shape[0]):
        ok = mask[r] & np.isfinite(score[r]) & np.isfinite(factor[r])
        if ok.sum() >= 5:
            s, f = score[r, ok], factor[r, ok]
            fc = f - f.mean()
            beta = (fc @ (s - s.mean())) / (fc @ fc) if fc @ fc > 0 else 0.0
            out[r, ok] = s - s.mean() - beta * fc
    return out


def fit_scores(cfg, panel, ranks, horizon, rows_8h, mask_8h, y: np.ndarray,
               model: str) -> np.ndarray:  # fmt: skip
    """O laço de carteira.model_scores, com o alvo `y` dado (LightGBM ou MLP)."""
    import lightgbm as lgb

    n_r, n_s = mask_8h.shape
    x = np.stack([ranks[f][rows_8h] for f in FEATURES], axis=-1)
    r_idx, s_idx = np.nonzero(mask_8h & np.isfinite(y))
    ts = panel.hours[rows_8h][r_idx]
    exit_ts = ts + np.timedelta64(horizon, "h").astype("timedelta64[ms]")
    folds = walk_forward(ts, exit_ts, cfg.eval_start, cfg.holdout_start, cfg.model.train_months)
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
        if model == "modelo":
            m = lgb.LGBMRegressor(**C.MODEL_PARAMS, random_state=0)
            m.fit(x[r_idx[tr], s_idx[tr]], y[r_idx[tr], s_idx[tr]])
            if len(te):
                score[all_r[te], all_s[te]] = m.predict(x[all_r[te], all_s[te]])
        else:
            net = Rede(RedeParams(kind="mlp", seeds=cfg.model.seeds))
            net.fit(build_sequences(x, r_idx[tr], s_idx[tr], 1), y[r_idx[tr], s_idx[tr]],
                    ts[tr], exit_ts[tr])  # fmt: skip
            if len(te):
                score[all_r[te], all_s[te]] = net.predict(
                    build_sequences(x, all_r[te], all_s[te], 1))  # fmt: skip
    return score


def paired(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """(diferença média, t) entre duas séries alinhadas por período."""
    d = a - b
    d = d[np.isfinite(d)]
    return float(d.mean()), float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    grid = load_yaml("cripto", "rede_r8")
    cfg = C.Research.model_validate(load_yaml("cripto", grid["base_config"]))
    data = load_crypto_config()
    t0 = time.monotonic()
    universe = json.loads((data.root / "_universe" / "candidates.json").read_text())
    panel = load_panel(data.root, universe["candidates"], cfg.panel_start, cfg.holdout_start)
    feats = compute_features(panel)
    rows_8h = C.grid_rows(panel, cfg.panel_start + timedelta(days=60), 8, cfg.rebalance_hour)
    mask_8h = eligible(panel, rows_8h, cfg.universe_top, cfg.min_history_days * 24)
    ranks = {f: np.full(panel.shape, np.nan) for f in FEATURES}
    for f in FEATURES:
        ranks[f][rows_8h] = cross_rank(feats[f][rows_8h], mask_8h)
    del feats
    factor = ranks[grid["neutral_feature"]][rows_8h]
    print(f"Painel {panel.shape[0]:,} h × {panel.shape[1]} ativos ({time.monotonic() - t0:.0f} s)")

    cost = next(c for c in cfg.costs if c.name == cfg.decision_cost).per_side
    eval_from = np.datetime64(cfg.eval_start.isoformat(), "ms")
    report_from = np.datetime64((cfg.report_from or cfg.eval_start).isoformat(), "ms")
    mid = report_from + (np.datetime64(cfg.holdout_start.isoformat(), "ms") - report_from) // 2
    results: dict = {}
    regua_ok = True

    for horizon in cfg.horizons_h:
        t1 = time.monotonic()
        ret, fund = forward_returns(panel, rows_8h, horizon)
        raw = ret - np.nan_to_num(fund)
        times = panel.hours[rows_8h]
        step = (times.astype("datetime64[h]").astype("int64") - cfg.rebalance_hour) % horizon
        exit_ok = times + np.timedelta64(horizon, "h") <= np.datetime64(
            cfg.holdout_start.isoformat(), "ms")  # fmt: skip
        sel = np.flatnonzero((times >= eval_from) & (step == 0) & exit_ok)
        targets = {"posto": rank_target(raw, mask_8h),
                   "z": z_target(raw, mask_8h, grid["z_clip"])}  # fmt: skip
        trained = {(t, m): fit_scores(cfg, panel, ranks, horizon, rows_8h, mask_8h, y, m)
                   for t, y in targets.items() for m in grid["models"]}  # fmt: skip
        per_year = 365 * 24 / horizon
        print(f"\n== {horizon} h: {len(sel)} rebalanceamentos ({time.monotonic() - t1:.0f} s)")
        print("   variante  modelo     Sharpe   ret a.a.  max DD  meses+  top5   giro   "
              "IC      spread  mediana  pior 1%  critério")
        for variant in grid["variants"]:
            for model in grid["models"]:
                sc = trained[("z" if variant.startswith("z") else "posto", model)]
                if "neutro" in variant:
                    sc = neutralize(sc, factor, mask_8h)
                periods = run_portfolio(
                    times[sel], sc[sel], mask_8h[sel], ret[sel], fund[sel], cfg.k, cost,
                    k_exit=cfg.k_exit, target_vol=cfg.target_vol, periods_per_year=per_year,
                    vol_window=int(cfg.vol_window_days * 24 / horizon), prior_vol=cfg.prior_vol,
                )  # fmt: skip
                periods = periods.filter(pl.col("ts") >= report_from)
                s = summarize(periods, per_year)
                halves = (float(periods.filter(pl.col("ts") < mid)["net"].sum()),
                          float(periods.filter(pl.col("ts") >= mid)["net"].sum()))  # fmt: skip
                ok = C.passes(s, halves, cfg.criteria)
                ic = ic_by_period(sc, raw, mask_8h, sel)
                spread = spread_by_period(sc, raw, mask_8h, sel, cfg.k)
                worst = np.sort(spread[np.isfinite(spread)])
                worst1 = float(worst[: max(1, len(worst) // 100)].mean() * 1e4)
                res = {"sharpe": s["sharpe"], "summary": s, "halves": halves, "passes": ok,
                       "ic": float(np.nanmean(ic)), "ic_t": t_stat(ic),
                       "spread_bps": float(np.nanmean(spread) * 1e4),
                       "spread_mediana_bps": float(np.nanmedian(spread) * 1e4),
                       "pior_1pct_bps": worst1,
                       "pontas": extremes(sc, raw, mask_8h, sel, cfg.k, factor),
                       "_spread": spread, "_ic": ic}  # fmt: skip
                results[(variant, model, horizon)] = res
                if variant == "posto":
                    want = grid["regua"][model][horizon]
                    same = abs(s["sharpe"] - want) < 5e-5
                    regua_ok &= same
                top5 = f"{s['top5_share']:5.0%}" if np.isfinite(s["top5_share"]) else "    —"
                print(f"   {variant:9s} {model:9s} {s['sharpe']:+6.3f}  {s['ann_return']:+8.1%}"
                      f"  {s['max_drawdown']:6.1%}  {s['months_positive']:6.0%}  {top5}"
                      f"  {s['turnover']:5.2f}  {res['ic']:+.4f}  {res['spread_bps']:+6.1f}"
                      f"  {res['spread_mediana_bps']:+7.1f}  {worst1:+7.0f}"
                      f"  {'✓' if ok else ''}"
                      + (f"  régua {'ok' if same else 'DIFERENTE'}" if variant == "posto"
                         else ""))  # fmt: skip

    print("\n== Regras (definidas antes, configs/cripto/rede_r8.yaml)")
    if not regua_ok:
        print("A régua NÃO repetiu a rodada 5: a rodada vale nada.")
    verdict = {}
    for variant in grid["variants"]:
        if variant == "posto":
            continue
        base8 = results[("posto", "rede_mlp", 8)]
        base24 = results[("posto", "rede_mlp", 24)]
        v8 = results[(variant, "rede_mlp", 8)]
        v24 = results[(variant, "rede_mlp", 24)]
        d8, t8 = paired(v8["_spread"], base8["_spread"])
        d24, t24 = paired(v24["_spread"], base24["_spread"])
        ic_ok = (v8["ic"] >= base8["ic"] - grid["max_ic_drop"]
                 and v24["ic"] >= base24["ic"] - grid["max_ic_drop"])  # fmt: skip
        r1 = t8 >= grid["improve_t_8h"] and d24 > 0 and ic_ok
        r2 = all(results[(variant, "rede_mlp", h)]["sharpe"]
                 > results[(variant, "modelo", h)]["sharpe"] for h in cfg.horizons_h)  # fmt: skip
        r3 = r2 and all(results[(variant, "rede_mlp", h)]["passes"] for h in cfg.horizons_h)
        lg8, lt8 = paired(results[(variant, "modelo", 8)]["_spread"],
                          results[("posto", "modelo", 8)]["_spread"])  # fmt: skip
        verdict[variant] = {"spread_8h": [d8 * 1e4, t8], "spread_24h": [d24 * 1e4, t24],
                            "ic_ok": ic_ok, "regra1_melhora_rede": r1,
                            "regra2_ganha_do_lgbm": r2, "regra3_candidata": r3,
                            "lgbm_spread_8h": [lg8 * 1e4, lt8]}  # fmt: skip
        print(f"   {variant:9s} rede: spread {d8 * 1e4:+.1f} bps a 8 h (t {t8:+.2f}), "
              f"{d24 * 1e4:+.1f} a 24 h (t {t24:+.2f}), IC {'ok' if ic_ok else 'caiu'} → "
              f"regra 1 {'SIM' if r1 else 'não'} · regra 2 {'SIM' if r2 else 'não'} · "
              f"regra 3 {'SIM' if r3 else 'não'} · no LightGBM: {lg8 * 1e4:+.1f} bps "
              f"(t {lt8:+.2f})")  # fmt: skip

    dest = resolve(cfg.output) / "rede"
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"rede_r8-{datetime.now(UTC):%Y%m%d-%H%M%S}.json"
    clean = {f"{v}|{m}|{h}": {k: val for k, val in r.items() if not k.startswith("_")}
             for (v, m, h), r in results.items()}  # fmt: skip
    path.write_text(json.dumps({"regua_ok": regua_ok, "resultados": clean,
                                "veredito": verdict}, indent=2, default=str),
                    encoding="utf-8")  # fmt: skip
    print(f"\nSalvo em {path}")


if __name__ == "__main__":
    main()
