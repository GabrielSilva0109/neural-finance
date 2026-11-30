# neural-finance

Rede neural para day trade do mini-índice (WIN) na B3. Decisões e desenho: [docs/ARQUITETURA.md](docs/ARQUITETURA.md).

## Ambiente

Requer Windows (o pacote `MetaTrader5` só roda nele), Python 3.11 e [uv](https://docs.astral.sh/uv/).

```
uv sync                 # dados, baseline e testes
uv sync --extra nn      # + PyTorch com CUDA 12.8 (fase 2)
uv run pytest
uv run ruff check .
```
