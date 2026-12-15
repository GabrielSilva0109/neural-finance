"""Fase 2 reaberta (15/12/2026, a pedido): por que a rede não aprende? Só mede, não muda nada.

Antes de propor qualquer melhoria, este script mede a rede da rodada 5 (MLP sobre as 14
features) contra o LightGBM e o funding, no mesmo walk-forward e no mesmo período de pesquisa
(2023-01 a 2026-05). O período reservado (a partir de 01/06/2026) não é lido.

O que mede, por horizonte (8 e 24 h):
  - IC: a correlação de postos (Spearman) entre a nota e o resultado do período (retorno menos
    funding), entre os elegíveis, em cada rebalanceamento. É a medida direta de "a nota ordena
    as moedas". Com ~3.700 rebalanceamentos ela tem muito mais poder que o Sharpe da carteira.
  - spread: o resultado médio das 5 melhores notas menos o das 5 piores, antes do custo.
  - persistência: a correlação de postos da nota de um rebalanceamento para o seguinte. Nota
    que muda muito faz a carteira girar, e o giro é o que come o resultado.
  - treino da rede: em que época a parada antecipada escolheu o modelo, e quanto do erro de
    validação ela tira em relação a prever sempre o meio (R² de validação).
  - concordância entre as sementes: a correlação entre as previsões das redes de cada semente.

Régua: os Sharpes da carteira (custo misto) do funding, do LightGBM e do MLP têm de repetir os
da rodada 5 (summary.json de carteira_r5-20261205-132320). Se não repetirem, há erro aqui e o
diagnóstico vale nada.

    uv run python scripts/cripto/rede_diagnostico.py
"""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import carteira as C  # noqa: E402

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

R5_RUN = "carteira_r5-20261205-132320"


def rede_scores(cfg, panel, ranks, horizon, rows_8h, mask_8h, ret, fund,
                params: RedeParams) -> tuple[np.ndarray, list[dict], list[float]]:  # fmt: skip
    """O mesmo laço de carteira.model_scores para a rede, guardando o que o treino fez.

    Devolve (notas, registro de cada semente em cada janela, concordância entre sementes por
    janela). A régua confere que as notas são as mesmas da rodada 5.
    """
    n_r, n_s = mask_8h.shape
    x = np.stack([ranks[f][rows_8h] for f in FEATURES], axis=-1)
    seq_len = cfg.model.seq_len if params.kind == "cnn" else 1
    target = ret - np.nan_to_num(fund)
    y = cross_rank(target, mask_8h & np.isfinite(target)) - 0.5
    r_idx, s_idx = np.nonzero(mask_8h & np.isfinite(y))
    ts = panel.hours[rows_8h][r_idx]
    exit_ts = ts + np.timedelta64(horizon, "h").astype("timedelta64[ms]")
    folds = walk_forward(ts, exit_ts, cfg.eval_start, cfg.holdout_start, cfg.model.train_months)
    all_r, all_s = np.nonzero(mask_8h)
    all_ts = panel.hours[rows_8h][all_r]
    score = np.full((n_r, n_s), np.nan)
    traces, agree = [], []
    for f in folds:
        if len(f.train_idx) < 2000:
            continue
        tr = f.train_idx
        t0 = np.datetime64(f.test_start.isoformat(), "ms")
        t1 = np.datetime64(f.test_end.isoformat(), "ms")
        te = np.flatnonzero((all_ts >= t0) & (all_ts < t1))
        net = Rede(params)
        net.fit(build_sequences(x, r_idx[tr], s_idx[tr], seq_len), y[r_idx[tr], s_idx[tr]],
                ts[tr], exit_ts[tr])  # fmt: skip
        traces += [{**t, "fold": str(f.test_start)} for t in net.trace]
        if len(te):
            xs = build_sequences(x, all_r[te], all_s[te], seq_len)
            score[all_r[te], all_s[te]] = net.predict(xs)
            if len(net.models) > 1:
                import torch

                with torch.no_grad():
                    each = np.stack([m(torch.from_numpy(xs)).numpy() for m in net.models])
                c = np.corrcoef(each)
                agree.append(float(c[np.triu_indices(len(each), 1)].mean()))
    return score, traces, agree


def ic_by_period(score: np.ndarray, target: np.ndarray, mask: np.ndarray,
                 sel: np.ndarray) -> np.ndarray:  # fmt: skip
    out = np.full(len(sel), np.nan)
    for i, r in enumerate(sel):
        ok = mask[r] & np.isfinite(score[r]) & np.isfinite(target[r])
        if ok.sum() >= 10:
            out[i] = stats.spearmanr(score[r, ok], target[r, ok]).statistic
    return out


def spread_by_period(score, target, mask, sel, k: int) -> np.ndarray:
    out = np.full(len(sel), np.nan)
    for i, r in enumerate(sel):
        ok = np.flatnonzero(mask[r] & np.isfinite(score[r]) & np.isfinite(target[r]))
        if len(ok) >= 2 * k:
            order = ok[np.argsort(score[r, ok])]
            out[i] = target[r, order[-k:]].mean() - target[r, order[:k]].mean()
    return out


def extremes(score, target, mask, sel, k: int, vol_rank: np.ndarray) -> dict[str, float]:
    """O que acontece nas pontas, onde a carteira opera: as k melhores e as k piores notas.

    Separa posto de magnitude: `spread_posto` é o percentil médio do resultado das k melhores
    menos o das k piores (só a ordem); `spread_bps` é o mesmo em resultado. Pernas contra a
    média do universo, a mediana do spread (o mesmo sem os extremos) e a volatilidade de 7 dias
    (em percentil) das moedas escolhidas.
    """
    rank_t = cross_rank(target, mask & np.isfinite(target))
    cols = {k_: [] for k_ in ("posto", "bps", "compra", "venda", "vol")}
    for r in sel:
        ok = np.flatnonzero(mask[r] & np.isfinite(score[r]) & np.isfinite(target[r]))
        if len(ok) < 2 * k:
            continue
        order = ok[np.argsort(score[r, ok])]
        top, bot = order[-k:], order[:k]
        mean_all = target[r, ok].mean()
        cols["posto"].append(rank_t[r, top].mean() - rank_t[r, bot].mean())
        cols["bps"].append(target[r, top].mean() - target[r, bot].mean())
        cols["compra"].append(target[r, top].mean() - mean_all)
        cols["venda"].append(mean_all - target[r, bot].mean())
        cols["vol"].append(np.nanmean(vol_rank[r, np.r_[top, bot]]))
    bps = np.array(cols["bps"])
    return {"spread_posto": float(np.mean(cols["posto"])),
            "spread_bps": float(bps.mean() * 1e4),
            "spread_mediana_bps": float(np.median(bps) * 1e4),
            "perna_compra_bps": float(np.mean(cols["compra"]) * 1e4),
            "perna_venda_bps": float(np.mean(cols["venda"]) * 1e4),
            "vol_das_escolhidas": float(np.nanmean(cols["vol"]))}  # fmt: skip


def persistence(score, mask, sel) -> float:
    vals = []
    for a, b in zip(sel[:-1], sel[1:], strict=True):
        ok = mask[a] & mask[b] & np.isfinite(score[a]) & np.isfinite(score[b])
        if ok.sum() >= 10:
            vals.append(stats.spearmanr(score[a, ok], score[b, ok]).statistic)
    return float(np.nanmean(vals))


def t_stat(v: np.ndarray) -> float:
    v = v[np.isfinite(v)]
    return float(v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))) if len(v) > 2 else float("nan")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = C.Research.model_validate(load_yaml("cripto", "carteira_r5"))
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
    vol_rank = ranks["vol_168h"][rows_8h]
    dest = resolve(cfg.output) / "rede"
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Painel {panel.shape[0]:,} h × {panel.shape[1]} ativos ({time.monotonic() - t0:.0f} s)")

    r5 = json.loads((resolve(cfg.output) / "carteira" / R5_RUN / "summary.json")
                    .read_text(encoding="utf-8"))  # fmt: skip
    ref = {(r["signal"], r["horizon_h"]): r["sharpe"] for r in r5["results"]
           if r["cost"] == "misto"}  # fmt: skip
    cost = next(c for c in cfg.costs if c.name == "misto").per_side
    eval_from = np.datetime64(cfg.eval_start.isoformat(), "ms")
    report: dict = {"run": datetime.now(UTC).isoformat(), "horizons": {}}

    for horizon in cfg.horizons_h:
        t1 = time.monotonic()
        ret, fund = forward_returns(panel, rows_8h, horizon)
        target = ret - np.nan_to_num(fund)
        times = panel.hours[rows_8h]
        step = (times.astype("datetime64[h]").astype("int64") - cfg.rebalance_hour) % horizon
        exit_ok = times + np.timedelta64(horizon, "h") <= np.datetime64(
            cfg.holdout_start.isoformat(), "ms")  # fmt: skip
        sel = np.flatnonzero((times >= eval_from) & (step == 0) & exit_ok)
        scores = {"funding": -ranks["funding_72h"][rows_8h],
                  "modelo": C.model_scores(cfg, panel, ranks, horizon, rows_8h, mask_8h, ret,
                                           fund)}  # fmt: skip
        mlp, traces, agree = rede_scores(cfg, panel, ranks, horizon, rows_8h, mask_8h, ret, fund,
                                         RedeParams(kind="mlp", seeds=cfg.model.seeds))  # fmt: skip
        scores["rede_mlp"] = mlp
        print(f"\n== {horizon} h: {len(sel)} rebalanceamentos ({time.monotonic() - t1:.0f} s)")
        per_year = 365 * 24 / horizon
        out = {}
        for name, sc in scores.items():
            periods = run_portfolio(
                times[sel], sc[sel], mask_8h[sel], ret[sel], fund[sel], cfg.k, cost,
                k_exit=cfg.k_exit, target_vol=cfg.target_vol, periods_per_year=per_year,
                vol_window=int(cfg.vol_window_days * 24 / horizon), prior_vol=cfg.prior_vol,
            )  # fmt: skip
            s = summarize(periods, per_year)
            want = ref.get((name, horizon))
            same = want is not None and abs(s["sharpe"] - want) < 1e-6
            ic = ic_by_period(sc, target, mask_8h, sel)
            spread = spread_by_period(sc, target, mask_8h, sel, cfg.k)
            years = times[sel].astype("datetime64[Y]").astype(int) + 1970
            by_year = {int(y): float(np.nanmean(ic[years == y])) for y in np.unique(years)}
            out[name] = {"sharpe": s["sharpe"], "sharpe_r5": want, "regua_ok": same,
                         "ic": float(np.nanmean(ic)), "ic_t": t_stat(ic),
                         "ic_por_ano": by_year,
                         "spread_bps": float(np.nanmean(spread) * 1e4),
                         "persistencia": persistence(sc, mask_8h, sel),
                         "giro": s["turnover"], "bruto_aa": s["gross_ann"],
                         "custo_aa": s["cost_ann"],
                         "pontas": extremes(sc, target, mask_8h, sel, cfg.k, vol_rank)}  # fmt: skip
            o = out[name]
            yrs = " ".join(f"{y}:{v:+.3f}" for y, v in by_year.items())
            print(f"   {name:9s} Sharpe {s['sharpe']:+.4f} (r5 {want:+.4f} "
                  f"{'ok' if same else 'DIFERENTE'}) · IC {o['ic']:+.4f} (t {o['ic_t']:+.1f}) "
                  f"· spread {o['spread_bps']:+.1f} bps · persistência {o['persistencia']:.2f} "
                  f"· giro {o['giro']:.2f} · {yrs}")  # fmt: skip
            p = o["pontas"]
            print(f"             pontas: spread em posto {p['spread_posto']:+.3f} · mediana "
                  f"{p['spread_mediana_bps']:+.1f} bps · compra {p['perna_compra_bps']:+.1f} / "
                  f"venda {p['perna_venda_bps']:+.1f} bps · vol das escolhidas "
                  f"{p['vol_das_escolhidas']:.2f}")  # fmt: skip
        np.savez_compressed(dest / f"notas_h{horizon}.npz", target=target, mask=mask_8h, sel=sel,
                            times=times, **scores)  # fmt: skip
        best = np.array([t["best_epoch"] for t in traces])
        r2 = np.array([1 - t["val"] / t["const"] for t in traces])
        out["treino_mlp"] = {"melhor_epoca_media": float(best.mean()),
                             "parou_na_epoca_1_ou_2": float((best <= 2).mean()),
                             "r2_validacao_medio": float(r2.mean()),
                             "r2_validacao_quantis": [float(q) for q in
                                                      np.quantile(r2, [0.1, 0.5, 0.9])],
                             "concordancia_sementes": float(np.mean(agree)),
                             "janelas": len(traces) // cfg.model.seeds}  # fmt: skip
        tm = out["treino_mlp"]
        print(f"   treino do MLP: melhor época média {tm['melhor_epoca_media']:.1f} "
              f"({tm['parou_na_epoca_1_ou_2']:.0%} na 1ª ou 2ª) · R² de validação "
              f"{tm['r2_validacao_medio']:+.4f} (10/50/90%: "
              f"{', '.join(f'{q:+.4f}' for q in tm['r2_validacao_quantis'])}) · concordância "
              f"entre sementes {tm['concordancia_sementes']:.2f}")  # fmt: skip
        report["horizons"][str(horizon)] = out

    path = dest / f"diagnostico-{datetime.now(UTC):%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSalvo em {path}")


if __name__ == "__main__":
    main()
