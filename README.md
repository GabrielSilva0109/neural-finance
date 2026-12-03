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

## Iniciar

O sistema tem dois mercados separados. Escolha um ao iniciar:

```
uv run python scripts/iniciar.py                 # pergunta o mercado e a ação
uv run python scripts/iniciar.py cripto gravar
uv run python scripts/iniciar.py b3 buracos --dia 2026-12-01
```

### Cripto (futuros perpétuos da Binance)

Dados públicos: não precisa de conta nem de chave de API.

| Ação | O que faz |
|---|---|
| `historico` | Baixa o histórico oficial de data.binance.vision para `data/raw/binance/um/`. Retoma de onde parou |
| `gravar` | Grava ao vivo negócios, melhor oferta e mark price/funding. Reconecta sozinho |
| `buracos` | Trechos sem dados e quedas de conexão de um dia (UTC) |

Pares, datas e endereços: [configs/cripto/data.yaml](configs/cripto/data.yaml).

### B3 (WIN pelo Rico Trader)

Precisa do Rico Trader aberto e logado.

| Ação | O que faz |
|---|---|
| `testar` | Testa a conexão RTD e mostra o que ela devolve |
| `gravar` | Grava o contrato atual do WIN em `data/raw/rtd/` |
| `buracos` | Buracos, erros e quedas de conexão do dia |

Horário do pregão e tempos de gravação: [configs/b3/data.yaml](configs/b3/data.yaml).
