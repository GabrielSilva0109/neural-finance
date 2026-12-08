"""Rodada 7 (08/12/2026): concentração por moeda. Só pesquisa; não toca nos sinais ao vivo.

Pergunta: uma moeda extrema (o caso EVAA: -96% em dois dias, 64% da perda do funding_8h em papel)
pesa demais na carteira? Hoje cada posição vale 0,5/k do capital da estratégia, igual para todas,
seja uma moeda calma ou uma que anda 50% por dia. Os ajustes de risco já ligados (stop e guarda de
24 h, ab_filtros.py) limitam a perda DEPOIS que ela começa. Aqui se testa limitar o PESO ANTES.

Base = a configuração que roda ao vivo hoje (sinais.yaml: faixa, escala de risco, stop 6%/12% e
guarda de 24 h a 50%). Cada variante muda só o peso (ou o k) e mantém o resto. A grade abaixo foi
fixada ANTES de rodar: não acrescentar variantes depois de ver o resultado.

    k8, k10        mais posições por lado, cada uma pesa menos (k_exit = k + 5, como na
                   rodada 4, que usou k 5 e k_exit 10)
    peso 1/vol     peso de cada posição proporcional a 1/volatilidade de 7 dias da moeda
                   (soma 0,5 por lado, como antes)
    teto 1x, 2x    o peso igual é reduzido para moedas mais voláteis que a mediana do universo:
                   peso = 0,5/k × min(1, c × vol_mediana / vol_da_moeda). O que sobra fica em caixa;
                   a escala de risco da carteira ajusta a exposição depois.

Régua (se falhar, a rodada vale nada): o laço daqui, com pesos iguais, tem de dar exatamente os
mesmos números de iter_portfolio / ab_filtros (variante GUARDA50+STOP).

Regras de decisão, definidas antes:
 1. Uma variante "melhora" uma estratégia se, na pesquisa (2023-01 a 2026-05) E no reservado
    (2026-06 a 2026-11): a queda máxima é menor que a da base, o pior período é igual ou menos
    negativo, e (só na pesquisa, a amostra longa) o Sharpe não cai mais que 0,3. O erro de um
    Sharpe em 3,4 anos é de cerca de 0,5 e no reservado, de cerca de 1,4: diferença de Sharpe
    menor que isso é ruído, então o Sharpe só entra como trava.
 2. A variante só vale se melhorar pelo menos 2 das 3 estratégias.
 3. O reservado já foi lido na rodada 4 e no ab_filtros: ele confirma, não é mais virgem. A janela
    do replay (a partir de 15/10) é onde o problema apareceu: serve para conferir, nunca prova.
 4. São 5 variantes: uma aprovação isolada pode ser sorte. Aprovada vale como candidata para
    uma decisão do usuário sobre o sinais.yaml, nunca como mudança automática.
 5. Se nada passar, fica registrado que limitar o peso por moeda, nestes formatos, não ajuda além
    do stop e da guarda que já estão ligados.

    uv run python scripts/iniciar.py cripto ab_concentracao
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from ab_filtros import WINDOWS, Variant, simulate, stats  # noqa: E402

from neural_finance.backtest.portfolio import decide, exposure_for, period_result  # noqa: E402
from neural_finance.features.cross_section import (  # noqa: E402
    cap_extremes,
    compute_features,
    cross_rank,
    eligible,
    forward_returns,
    forward_stops,
    range_24h,
)
from neural_finance.live.carteira import SignalsConfig, load_signals_config  # noqa: E402
from neural_finance.venues.binance.config import load_crypto_config  # noqa: E402
from neural_finance.venues.binance.panel import Panel, load_panel  # noqa: E402


@dataclass(frozen=True)
class Peso:
    name: str
    k: int | None = None  # None: o k do sinais.yaml
    inv_vol: bool = False  # peso proporcional a 1/vol
    risk_cap: float | None = None  # teto: c × vol mediana / vol da moeda


GRID = [
    Peso("atual (pesos iguais)"),
    Peso("k8", k=8),
    Peso("k10", k=10),
    Peso("peso 1/vol", inv_vol=True),
    Peso("teto 1x", risk_cap=1.0),
    Peso("teto 2x", risk_cap=2.0),
]
LIVE = Variant("GUARDA50+STOP", range_cap=0.5, stop8=0.06, stop24=0.12)


def reweight(base: np.ndarray, vol: np.ndarray, vol_ref: float, p: Peso) -> np.ndarray:
    """Troca os pesos iguais de `base` pelos da variante, lado a lado. Sem vol, fica como está."""
    out = base.copy()
    for side in (1.0, -1.0):
        idx = np.flatnonzero(np.sign(base) == side)
        v = vol[idx]
        if len(idx) == 0 or not np.isfinite(v).all() or (v <= 0).any():
            continue
        if p.inv_vol:
            w = (1 / v) / (1 / v).sum() * 0.5
        else:
            w = abs(base[idx]) * np.minimum(1.0, p.risk_cap * vol_ref / v)
        out[idx] = side * w
    return out


def simulate_weights(
    panel: Panel, feats: dict, cfg: SignalsConfig, name: str, p: Peso
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ts, líquido por período, pior perda de uma moeda no período) com a configuração ao vivo.

    É o laço de iter_portfolio com um passo a mais: trocar os pesos iguais pelos da variante.
    Com pesos iguais o resultado tem de ser idêntico ao do ab_filtros (conferido em main).
    """
    s = cfg.strategies[name]
    h, k = s.horizon_h, p.k or cfg.k
    k_exit = k + 5 if p.k else cfg.k_exit
    ep = panel.hours.astype("datetime64[h]").astype("int64")
    slots = np.flatnonzero((ep - cfg.rebalance_hour) % h == 0)
    slots = slots[(slots >= 60 * 24) & (slots + h < len(panel.hours))]
    mask = eligible(panel, slots, cfg.universe_top, cfg.min_history_days * 24, None)
    mask = cap_extremes(feats["range_24h"][slots], mask, cfg.max_range_24h)
    score = s.sign * cross_rank(feats[s.feature][slots], mask)
    ret, fund = forward_returns(panel, slots, h)
    stops = forward_stops(panel, slots, h, s.stop_loss) if s.stop_loss else None
    vol = feats["vol_168h"][slots]  # só passado: a linha t usa barras até t-1
    ppy, window = cfg.periods_per_year(name), cfg.vol_window(name)

    state_base = np.zeros(score.shape[1])
    state_w = np.zeros(score.shape[1])
    history: list[float] = []
    nets, worst = [], []
    for i in range(len(slots)):
        base = decide(score[i], mask[i], state_base, k, k_exit)
        held = base != 0
        if held.any() and not np.isfinite(ret[i, held]).all():
            base = np.zeros_like(base)
            held = base != 0
        if held.any() and (p.inv_vol or p.risk_cap):
            ref = float(np.nanmedian(vol[i][mask[i]])) if mask[i].any() else np.nan
            base = reweight(base, vol[i], ref, p)
        scale, _ = exposure_for(history, cfg.target_vol, ppy, window, cfg.prior_vol)
        w = base * scale
        turnover = float(np.abs(w - state_w).sum())
        r_i, f_i, hit = ret[i], fund[i], np.zeros(len(base), bool)
        if stops is not None:
            r_i, f_i, hit = stops.pick(i, base, r_i, f_i)
            hit &= held
        gross, funding, unscaled = period_result(base, scale, r_i, f_i)
        cost = (turnover + float(np.abs(w[hit]).sum())) * cfg.cost_per_side
        nets.append(gross - funding - cost)
        contrib = w[held] * r_i[held] if held.any() else np.zeros(1)
        worst.append(float(contrib.min()))
        if held.any():
            history.append(unscaled)
        state_base, state_w = np.where(hit, 0.0, base), np.where(hit, 0.0, w)
    return panel.hours[slots][: len(nets)], np.array(nets), np.array(worst)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="sinais")
    parser.add_argument("--desde", type=date.fromisoformat, default=date(2022, 6, 1))
    parser.add_argument("--saida", default=None, help="grava o resultado em JSON")
    args = parser.parse_args()
    cfg = load_signals_config(args.config)
    data = load_crypto_config()
    t0 = time.monotonic()
    symbols = json.loads((data.root / "_universe" / "candidates.json").read_text())["candidates"]
    panel = load_panel(data.root, symbols, args.desde, date(2026, 12, 1))
    feats = {**compute_features(panel), "range_24h": range_24h(panel)}
    print(f"Painel: {panel.shape[0]:,} h × {panel.shape[1]} ativos, de {args.desde} a "
          f"{str(panel.hours[-1])[:10]} ({time.monotonic() - t0:.0f} s)\n")  # fmt: skip

    out: dict = {}
    for name in cfg.strategies:
        per_year = cfg.periods_per_year(name)
        ts_ref, net_ref, _ = simulate(panel, feats, cfg, name, LIVE)  # ab_filtros, para a régua
        print(
            f"== {name}  (líquido por período, em %; t contra zero; S = Sharpe anual; "
            "moeda = pior perda de uma moeda num período, em % do capital da estratégia)"
        )
        print(
            f"{'variante':<22}"
            + "".join(f"| {w:<9} n    média     t     S   queda  pior  moeda " for w in WINDOWS)
        )
        for p in GRID:
            ts, net, worst_coin = simulate_weights(panel, feats, cfg, name, p)
            if p is GRID[0]:
                ok = len(net) == len(net_ref) and np.allclose(net, net_ref, rtol=0, atol=1e-12)
                print(f"   régua: o laço daqui {'reproduz' if ok else 'NÃO reproduz'} o ab_filtros "
                      f"(GUARDA50+STOP): {len(net)} períodos")  # fmt: skip
                if not ok:
                    raise SystemExit("A régua falhou: a rodada vale nada. Corrigir o código.")
            cells, rec = [], {}
            for w, (a, b) in WINDOWS.items():
                sel = (ts >= np.datetime64(a, "ms")) & (ts < np.datetime64(b, "ms"))
                n, mean, t, sharpe, dd, worst = stats(net[sel], per_year)
                coin = float(worst_coin[sel].min()) if sel.any() else 0.0
                cells.append(
                    f"| {'':<9} {n:<4} {mean * 100:+7.3f} {t:+5.1f} {sharpe:+5.1f} "
                    f"{dd * 100:5.1f}% {worst * 100:+5.1f}% {coin * 100:+5.1f}% "
                )
                rec[w] = {"n": n, "mean": mean, "t": t, "sharpe": sharpe, "dd": dd,
                          "worst": worst, "worst_coin": coin}  # fmt: skip
            print(f"{p.name:<22}" + "".join(cells))
            out.setdefault(name, {})[p.name] = rec
        print()

    print(
        "== Regra de decisão (definida antes): melhora = queda menor E pior período igual ou "
        "melhor na pesquisa e no reservado, com Sharpe da pesquisa a menos de 0,3 abaixo da base"
    )
    for p in GRID[1:]:
        wins = []
        for name in cfg.strategies:
            base, v = out[name][GRID[0].name], out[name][p.name]
            good = all(v[w]["dd"] < base[w]["dd"] and v[w]["worst"] >= base[w]["worst"]
                       for w in ("pesquisa", "reservado"))  # fmt: skip
            good &= v["pesquisa"]["sharpe"] >= base["pesquisa"]["sharpe"] - 0.3
            wins.append(good)
        print(f"   {p.name:<12} melhora {sum(wins)} de {len(wins)} estratégias"
              f"{'  -> VALE como candidata' if sum(wins) >= 2 else ''}")  # fmt: skip
    if args.saida:
        with open(args.saida, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
    print(f"\n({time.monotonic() - t0:.0f} s)")


if __name__ == "__main__":
    main()
