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
| `universo` | Monta o universo de perpétuos (inclusive os retirados) e baixa as barras de 1 h e o funding |
| `fase1` | Pesquisa de um ativo por vez (rodadas 1 e 2) |
| `carteira` | Pesquisa da carteira comprada e vendida (rodadas 3 e 4) |
| `sinais` | **Fase 3.** Sinais da carteira em papel, gravados no diário. Guarda as barras já baixadas em `data/cache/binance_1h` e só busca as horas novas. `--loop` roda a cada 8 h; `--simular` mostra sem gravar (nem no cache); `--capital 5000` muda o capital das quantidades |
| `acompanhamento` | Resultado dos sinais em papel contra a faixa do backtest, o acerto das posições (em papel e na reconstrução), o giro e a última coleta de dados |
| `relatorio` | Relatório de fim de ciclo, 30 min antes de cada rebalanceamento: o que cada estratégia decidiu, o resultado parcial (o que deu certo e o que deu errado, em % e em USDT), contra a faixa do backtest. Grava na memória o resultado por moeda dos períodos fechados (em papel e reconstruídos) e procura padrões que se repetem. `--simular` não grava nada. Salva em `data/journal/relatorios/` |
| `licoes` | Lições candidatas que a memória encontrou. `--aprovar <id>` ou `--recusar <id>`. Só valem depois de aprovadas, e não mudam a decisão da carteira |
| `janela` | Janela sempre na frente (Edge em modo aplicativo), para usar ao lado do app da Binance: decisão oficial, preço de agora e o que falta executar na conta demo. Atualiza a cada 5 s. Clique numa moeda para ver o porquê da decisão, as entradas, o funding e a regra de saída. A coluna **Desde a entrada** mostra quanto cada recomendação andou a favor desde que chegou a você. A seção **Como está indo** traz o acerto, o giro e a qualidade dos dados. `--iniciar` já abre analisando. O detalhe de uma moeda começa pelo resumo do trade: quando foi decidida, a entrada, a favor ou contra e a saída. A aba **Memória** mostra a memória como um cérebro 3D: cada neurônio é um grupo observado, com sinais correndo pelas ligações. Mostra também a curva da inteligência, com quantos grupos ela já consegue julgar e o quanto o padrão mais forte está perto da régua, e um diário curto do que ela aprendeu em cada relatório. A aba **Relatório** resume o ciclo em uma tela: resultado do ciclo em USDT, uma frase sobre o que pesou, um cartão por estratégia (dentro, abaixo ou acima do esperado; o que deu certo e errado), as moedas que mais ajudaram e atrapalharam, os ciclos já fechados e o que a memória aprendeu |

**Conta demo na janela.** Crie uma chave em demo.binance.com > API Management: "System generated", só com leitura. Copie `.env.example` para `.env` e preencha `BINANCE_DEMO_API_KEY` e `BINANCE_DEMO_API_SECRET`. Sem chave, a janela mostra as ordens supondo carteira vazia.

Pares, datas e endereços: [configs/cripto/data.yaml](configs/cripto/data.yaml). Estratégias dos sinais: [configs/cripto/sinais.yaml](configs/cripto/sinais.yaml).

Os sinais saem às 22h, 06h e 14h (Brasília), 2 min depois da hora cheia. A tarefa também roda às 09h, 12h, 15h e 18h só para atualizar: os dados, uma decisão que tenha faltado e as quantidades no preço da hora. Para rodar sozinho, agende no Windows (sem janela, só com você logado; a saída vai para `data/journal/sinais.log`):

```
powershell -ExecutionPolicy Bypass -File scripts/cripto/agendar_sinais.ps1            # agenda
powershell -ExecutionPolicy Bypass -File scripts/cripto/agendar_sinais.ps1 -Remover   # remove
```

O mesmo script agenda o relatório (`cripto relatorio`) às 21:30, 05:30 e 13:30 em Brasília, 30 min antes de cada rebalanceamento; a saída vai para `data/journal/relatorio.log`. Ele também abre a janela (`cripto janela --iniciar`) 1 min depois de você entrar no Windows. Depois de reiniciar, o Windows reabre a janela antiga sem o programa; a nova fecha a antiga ao abrir.

Ou deixe `cripto sinais --loop` aberto num terminal. Se o computador ficar desligado, a próxima execução refaz os rebalanceamentos perdidos (marcados como `replay`, fora do acompanhamento).

### B3 (WIN pelo Rico Trader)

Precisa do Rico Trader aberto e logado.

| Ação | O que faz |
|---|---|
| `testar` | Testa a conexão RTD e mostra o que ela devolve |
| `gravar` | Grava o contrato atual do WIN em `data/raw/rtd/` |
| `buracos` | Buracos, erros e quedas de conexão do dia |

Horário do pregão e tempos de gravação: [configs/b3/data.yaml](configs/b3/data.yaml).
