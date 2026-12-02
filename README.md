# neural-finance

Rede neural para day trade do mini-índice (WIN) na B3. Decisões e desenho: [docs/ARQUITETURA.md](docs/ARQUITETURA.md).

## Ambiente

Requer Windows, Python 3.11, [uv](https://docs.astral.sh/uv/) e o Rico Trader instalado. Os dados ao vivo vêm do servidor RTD do Rico Trader, que só existe com ele aberto e logado.

```
uv sync                 # dados, baseline e testes
uv sync --extra nn      # + PyTorch com CUDA 12.8 (fase 2)
uv run pytest
uv run ruff check .
```

## Dados ao vivo

Com o Rico Trader aberto e logado:

```
uv run python scripts/rtd_probe.py      # testa a conexão e mostra o que o RTD devolve
uv run python scripts/rtd_record.py     # grava o contrato atual do WIN em data/raw/rtd/ (Ctrl+C para parar)
uv run python scripts/rtd_gaps.py       # buracos, erros e quedas de conexão do dia
```

Horário do pregão, pasta dos dados e tempos de reconexão ficam em [configs/data.yaml](configs/data.yaml).
