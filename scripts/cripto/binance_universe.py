"""Monta o universo de perpétuos para a carteira e baixa os dados dos candidatos.

1. Lista todos os perpétuos USDT-M que já existiram, inclusive os retirados.
2. Baixa as barras diárias de cada um (um arquivo por mês).
3. Candidatos: quem esteve entre os `--top` maiores em volume financeiro em algum mês.
4. Baixa as barras de 1 hora e o funding dos candidatos.

Retoma de onde parou. A escolha mês a mês, na carteira, usa só o volume passado; esta
lista de candidatos serve apenas para não baixar dados de ativos que nunca seriam usados.

    uv run python scripts/cripto/binance_universe.py
    uv run python scripts/cripto/binance_universe.py --top 40 --desde 2021-11 --ate 2026-11
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import polars as pl

from neural_finance.venues.binance.config import load_crypto_config
from neural_finance.venues.binance.history import HistoryFile, download
from neural_finance.venues.binance.universe import all_usdt_perps, available_months


def fetch(
    jobs: list[HistoryFile], base: str, root, workers: int, label: str, get=None
) -> None:
    """Baixa os arquivos em paralelo. `get`: uma `KeepAliveGet()` para muitos arquivos pequenos."""
    counts: dict[str, int] = {}
    extra = {"get": get} if get is not None else {}
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(download, f, base, root, **extra) for f in jobs]
        for i, fut in enumerate(futures, 1):
            try:
                status = fut.result()
            except Exception as exc:  # noqa: BLE001
                status = "erro"
                print(f"  erro: {exc}")
            counts[status] = counts.get(status, 0) + 1
            if i % 1000 == 0 or i == len(jobs):
                print(f"  {label}: {i}/{len(jobs)} {counts}", flush=True)


def main() -> None:
    cfg = load_crypto_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top", type=int, default=40)
    parser.add_argument("--desde", default="2021-11")
    parser.add_argument("--ate", default="2026-11")
    parser.add_argument("--paralelo", type=int, default=16)
    args = parser.parse_args()
    folder = cfg.root / "_universe"
    folder.mkdir(parents=True, exist_ok=True)

    symbols = all_usdt_perps()
    print(f"{len(symbols)} perpétuos USDT-M na história (inclui retirados).")
    cache = folder / "months_1d.json"
    months: dict[str, list[str]] = json.loads(cache.read_text()) if cache.exists() else {}
    missing = [s for s in symbols if s not in months]
    if missing:
        print(f"Listando os meses de {len(missing)} ativos...")
        with ThreadPoolExecutor(8) as pool:  # a listagem aguenta menos conexões
            results = zip(missing, pool.map(available_months, missing), strict=True)
            for i, (s, m) in enumerate(results, 1):
                months[s] = m
                if i % 100 == 0 or i == len(missing):
                    cache.write_text(json.dumps(months))  # progresso salvo
                    print(f"  {i}/{len(missing)}", flush=True)

    def in_range(m: str) -> bool:
        return args.desde <= m <= args.ate

    daily = [HistoryFile("klines_1d", s, m) for s in symbols for m in months[s] if in_range(m)]
    print(f"Barras diárias: {len(daily)} arquivos.")
    fetch(daily, cfg.history_url, cfg.root, args.paralelo, "diárias")

    frames = []
    for s in symbols:
        files = sorted((cfg.root / s / "hist_klines_1d").glob("date=*.parquet"))
        for p in files:
            month = p.stem.removeprefix("date=")
            if in_range(month):
                qv = pl.read_parquet(p, columns=["quote_volume"])["quote_volume"].cast(pl.Float64)
                frames.append((s, month, float(qv.sum())))
    vol = pl.DataFrame(frames, schema=["symbol", "month", "quote_volume"], orient="row")
    ranked = vol.with_columns(
        pl.col("quote_volume").rank("ordinal", descending=True).over("month").alias("rank")
    )
    candidates = sorted(ranked.filter(pl.col("rank") <= args.top)["symbol"].unique().to_list())
    retired = [s for s in candidates if months[s] and months[s][-1] < args.ate]
    print(
        f"Candidatos (top {args.top} em algum mês): {len(candidates)}, "
        f"dos quais {len(retired)} pararam de negociar antes de {args.ate}."
    )
    (folder / "candidates.json").write_text(
        json.dumps(
            {"top": args.top, "desde": args.desde, "ate": args.ate, "criado": str(date.today()),
             "candidates": candidates, "retired": retired},
            indent=2,
        )
    )  # fmt: skip
    ranked.write_parquet(folder / "monthly_volume.parquet")

    hourly = [
        HistoryFile(kind, s, m)
        for s in candidates
        for m in months[s]
        if in_range(m)
        for kind in ("klines_1h", "fundingRate")
    ]
    print(f"Barras de 1 h e funding dos candidatos: {len(hourly)} arquivos.")
    fetch(hourly, cfg.history_url, cfg.root, args.paralelo, "1h+funding")


if __name__ == "__main__":
    main()
