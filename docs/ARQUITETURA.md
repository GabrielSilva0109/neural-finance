# Arquitetura — neural-finance

Rede neural para day trade do mini-índice (WIN) na B3. Este documento registra as decisões do projeto. Quando uma decisão mudar, atualize aqui.

## Decisões (29/11/2026)

| Tema | Decisão |
|---|---|
| Ativo | WIN (mini-índice), em série contínua com rolagem de contrato |
| Dados e execução | MetaTrader 5 pela corretora, com o pacote Python `MetaTrader5` (só roda no Windows) |
| Operação | Robô automático. Passa por paper trading em conta demo antes de operar dinheiro real |
| Horizonte | Intraday de minutos: barras de 1 min, posições de ~5 a 60 min, zerado no fim do dia |
| Stack | Python 3.11, uv, Polars, DuckDB, Parquet, LightGBM, PyTorch (CUDA 12.8), pydantic, MLflow local, pytest, ruff |
| Máquina | RTX 4070 12 GB, Ryzen 7 5700X3D, 32 GB RAM. Sobra para os modelos que fazem sentido aqui |

## Regras que não podem escorregar

1. **Nada olha o futuro.** A feature no instante t usa só dados até t. Cada feature tem um teste que altera os dados depois de t e confere que o valor em t não muda.
2. **Treino e operação usam o mesmo código** de barras e features. O módulo `live` chama as mesmas funções, sem reimplementar nada.
3. **A rede precisa ganhar do baseline** (LightGBM) no mesmo walk-forward e com custos. Se não ganhar, não vai para produção.
4. **Validação só em ordem temporal**: walk-forward com purga e embargo, nunca com dados embaralhados. Um período final fica separado (hold-out) e só é usado no fim.
5. **Backtest sempre com custo**: emolumentos, corretagem e slippage de pelo menos 1 tick por lado.
6. **O risco manda no modelo.** O módulo de risco é separado e pode recusar qualquer ordem: limite de perda diária, posição máxima, horário permitido e botão de desligar.
7. **Toda decisão fica registrada** no diário, com a versão do modelo que a tomou, inclusive os sinais que não viraram ordem.

## Fluxo

```
ticks (MT5) → Parquet bruto por dia → barras de 1 min → features → rótulos (triple barrier)
  → treino walk-forward → backtest com custos → paper trading → conta real
```

Os ticks brutos são a única coisa que não se recupera. Todo o resto é recalculado a partir deles.

Backtest, paper e conta real gravam cada decisão e o resultado dela no diário, que alimenta o retreino e o meta-modelo (ver [Ciclo de aprendizado](#ciclo-de-aprendizado)).

## Estrutura

```
neural-finance/
├── configs/              # data, features, model, backtest, risk (.yaml)
├── data/                 # fora do git
│   ├── raw/ticks/WIN/    # date=AAAA-MM-DD/*.parquet
│   ├── bars/
│   ├── datasets/         # features + rótulos prontos para treino
│   └── journal.duckdb    # diário de decisões
├── docs/
├── src/neural_finance/
│   ├── market/           # calendário B3, especificação do WIN, vencimento e rolagem
│   ├── ingest/           # adaptador MT5 + coletor diário
│   ├── bars/
│   ├── features/
│   ├── labels/           # triple barrier
│   ├── models/           # baseline e redes
│   ├── training/         # walk-forward, purga/embargo, métricas
│   ├── backtest/         # simulador com custos
│   ├── risk/
│   ├── journal/          # diário: versões de modelo, decisões, ordens, resultados
│   └── live/             # loop de sinal/ordem + adaptador da corretora
├── scripts/              # collect_ticks, build_dataset, train, backtest, run_live
├── notebooks/            # só exploração, nunca código de produção
└── tests/
```

## O que o código assume sobre o mercado

- **WIN:** tick de 5 pontos, R$ 0,20 por ponto, ou seja, R$ 1,00 por tick por contrato.
- **Vencimento:** meses pares (G, J, M, Q, V, Z), na quarta-feira mais próxima do dia 15. Se não houver pregão nesse dia, vence no pregão seguinte. O código do contrato é WIN + letra + ano (ex.: WINZ26).
- **Calendário:** regra de feriados da B3 válida a partir de 2022 (`market/calendar.py`). Fechamentos extraordinários entram como `extra_closures`. Conferir o calendário oficial da B3 todo ano.

## Rótulo e modelos

- **Triple barrier:** para cada barra, define um alvo de +X, um stop de −Y e um tempo limite de T minutos. O rótulo é a barreira tocada primeiro: compra, venda ou nada. X, Y e T são parâmetros de pesquisa, medidos em ticks e ajustados à volatilidade.
- **Baseline:** LightGBM sobre as features da barra atual.
- **Rede:** PyTorch sobre a sequência das últimas N barras. Ordem de teste: 1D-CNN/TCN, depois GRU, depois um transformer pequeno (só se o volume de dados justificar).

## Ciclo de aprendizado

O sistema melhora com o histórico das próprias decisões, mas sem decorar ruído. Um trade perdedor não é necessariamente uma decisão errada: se o modelo dá 60% de chance de bater o alvo, ele perde 4 em cada 10 vezes por definição. O erro que importa é o sistemático: probabilidade mal calibrada (dizia 60% e acertou 45%) ou um padrão de perda (um horário, um regime de volatilidade, dia de notícia).

### Diário de decisões

Fica em `journal/`, gravando em `data/journal.duckdb`. Backtest, paper e conta real usam o mesmo formato (coluna `modo`), para dar para comparar os três.

| Tabela | O que guarda |
|---|---|
| `model_versions` | Versão, janela de dados do treino, hiperparâmetros, lista de features, commit do git, métricas de validação |
| `decisions` | Instante, contrato, versão do modelo, vetor de features usado, probabilidades, sinal, limiar, veredito do risco (aprovado ou vetado, e o motivo), modo |
| `orders` | Ordem enviada, preço pedido, preço executado, slippage em ticks |
| `outcomes` | Como terminou (alvo, stop, tempo, zeragem), resultado em pontos e em R$ líquido de custos, rótulo verdadeiro |

- Todo sinal é registrado, inclusive os não executados (abaixo do limiar ou vetados pelo risco). Com 1 contrato o robô não move o preço, então o resultado de cada sinal é conhecido mesmo sem ter operado. Sem isso, o histórico mostraria só o que o robô fez, nunca o que ele deixou de ganhar ou de perder.
- O vetor de features gravado ao vivo é comparado com o recalculado a partir dos ticks. Se divergir, há bug (regra 2).

### Três usos do histórico

1. **Retreino periódico (campeão × desafiante).** Toda semana treina um desafiante com os dados novos. Ele só substitui o campeão se ganhar, líquido de custos, num período recente que nenhum dos dois viu. Toda versão fica registrada e dá para voltar à anterior. Padrão: a promoção precisa de aprovação humana.
2. **Meta-modelo (meta-labeling).** Um segundo modelo aprende quando o primeiro erra. Ele recebe o sinal e o contexto (horário, volatilidade, acertos recentes do modelo, proximidade de notícia) e devolve a probabilidade de o trade dar certo. Serve para filtrar sinais e definir o tamanho da posição. Começa com as previsões fora da amostra do walk-forward, que são anos de decisões passadas com resultado conhecido, sem esperar o histórico ao vivo.
3. **Análise de erro e vigilância.** Relatório semanal: onde o modelo perde (horário, regime, notícia), calibração das probabilidades e slippage real contra o do backtest. O robô desliga sozinho se a perda ao vivo passar do que o backtest considera plausível.

### O que fica de fora

- **Aprendizado online** (pesos ajustados a cada trade) e **reinforcement learning puro**: poucas amostras e muito ruído. O modelo passa a perseguir a semana anterior e deixa de ser possível dizer qual versão tomou qual decisão. O retreino periódico com portão dá o mesmo ganho, com controle.
- **Treinar só nos trades perdedores**, ou dar peso extra a eles: ensina o modelo a decorar ruído.

## Fases

| Fase | Entrega | Termina quando |
|---|---|---|
| 0. Coleta | Coletor diário de ticks do MT5 + histórico disponível | O coletor roda todo pregão e acusa dias faltantes |
| 1. Baseline | Barras, features, rótulos, walk-forward, backtest com custos, diário de decisões | Sabemos se existe vantagem líquida: resultado positivo na maioria das janelas do walk-forward, sem depender de poucos dias |
| 2. Rede | Modelos em PyTorch e meta-modelo, no mesmo walk-forward | A rede ganha do baseline depois dos custos, ou fica registrado que não ganha |
| 3. Paper trading | Robô em conta demo com o mesmo código do backtest, relatório semanal e retreino campeão × desafiante | 4 semanas ou mais, resultado dentro da faixa do backtest e sem falha operacional |
| 4. Conta real | 1 contrato, com limites de risco definidos | — |

## Em aberto

- Corretora e conta MT5. O terminal ainda não está instalado nesta máquina.
- Quanto histórico de ticks a corretora libera: medir na fase 0.
- Horário do pregão do WIN e horário de zeragem da corretora: confirmar e colocar em config.
- Custos reais (emolumentos da B3 por faixa de volume e corretagem): pegar com a corretora.
- Rolagem: quantos pregões antes do vencimento trocar de contrato. Decidir pelo volume quando houver dados.
- Limites de risco da fase 4 (perda diária máxima, número de operações por dia).
- Promoção de modelo novo: começa com aprovação manual. Decidir se, e quando, passa a ser automática.
