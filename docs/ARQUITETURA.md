# Arquitetura — neural-finance

Rede neural para day trade do mini-índice (WIN) na B3. Este documento registra as decisões do projeto. Quando uma decisão mudar, atualize aqui.

## Decisões (29/11/2026, revistas em 30/11/2026)

| Tema | Decisão |
|---|---|
| Ativo | WIN (mini-índice), em série contínua com rolagem de contrato |
| Dados em tempo real | Rico Trader (Profit, da Nelogica) aberto na máquina, lido pelo Python via RTD (COM, pacote `comtypes`). A Rico não oferece MetaTrader 5 |
| Histórico | Formado gravando tudo o que chega pelo RTD, desde o primeiro dia. Complemento opcional: o arquivo diário de negócios da B3, baixado à mão (a B3 proíbe coleta automatizada) |
| Ordens | O sistema dá o sinal e você executa no Rico Trader. Enviar ordem exige corretora; automatizar só se decide na fase 4 |
| Horizonte | Intraday de minutos: barras de 1 min, posições de ~5 a 60 min, zerado no fim do dia |
| Stack | Python 3.11, uv, Polars, DuckDB, Parquet, LightGBM, PyTorch (CUDA 12.8), pydantic, MLflow local, pytest, ruff |
| Máquina | RTX 4070 12 GB, Ryzen 7 5700X3D, 32 GB RAM. Sobra para os modelos que fazem sentido aqui |

## Segundo mercado: cripto na Binance (decidido em 03/12/2026)

O sistema passa a ter dois mercados independentes. Ao iniciar, você escolhe um: `--mercado b3` ou `--mercado cripto`. A parte da B3 descrita no resto deste documento não muda.

| Tema | B3 | Cripto |
|---|---|---|
| Ativos | WIN | Futuros perpétuos USDT-M da Binance: BTCUSDT, ETHUSDT e outros, com a lista em config |
| Dados ao vivo | RTD do Rico Trader | WebSocket público da Binance: negócios agregados, livro, funding e mark price. Não exige chave |
| Histórico | Gravado dia a dia | Baixado de data.binance.vision (oficial, anos de dados), mais a gravação ao vivo |
| Ordens | Você executa no Rico Trader | Você executa na Binance. O sistema só dá o sinal |
| Horário | Pregão, com zeragem no fim do dia | 24 h por dia, 7 dias por semana. Sem zeragem diária; risco por janela de 24 h |
| Custo no backtest | Emolumentos, corretagem e 1 tick | Taxa taker e maker, funding a cada 8 h e slippage |
| Horizonte | Minutos | A definir pelo backtest. Taxas maiores devem empurrar para 15 min a algumas horas |

O que muda só na parte de cripto:
- **Alavancagem:** o sinal informa entrada, stop, alvo e tamanho sugerido. O risco calcula a distância até o preço de liquidação e veta o sinal se o stop estiver perto demais dela. A alavancagem máxima fica em `configs/`.
- **Funding** entra no custo das posições que atravessam um horário de cobrança e também é usado como feature.
- **Chave da API:** os sinais não precisam de chave. Se um dia for preciso ler a conta, a chave fica só no `.env`, só com permissão de leitura e presa ao IP.

Pendências:
- Confirmar se a Binance libera futuros para residentes no Brasil.
- Verificar a tributação com um contador.

Estrutura: cada mercado tem sua própria pasta de coleta e de especificação. O que é comum a todos fica em um só lugar: barras, features, rótulos, treino, backtest, risco, diário e memória.

```
src/neural_finance/
├── venues/
│   ├── b3/        # market/ e ingest/ atuais (calendário, WIN, RTD)
│   └── binance/   # specs dos pares (exchangeInfo), WebSocket, download do histórico
├── bars/ features/ labels/ models/ training/ backtest/ risk/ journal/ live/   # comuns
configs/b3/  configs/cripto/
data/raw/rtd/WIN/   data/raw/binance/um/BTCUSDT/
```

Os modelos, o diário e as lições ficam separados por mercado: nada que se aprende no WIN vale automaticamente para BTC.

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
cotações ao vivo (Rico Trader via RTD) → Parquet bruto por dia → barras de 1 min → features
  → rótulos (triple barrier) → treino walk-forward → backtest com custos → sinais ao vivo → conta real
```

As leituras brutas do RTD são a única coisa que não se recupera. Todo o resto é recalculado a partir delas.

O RTD entrega o estado da cotação (último preço, melhor compra e venda, contadores do dia), não cada negócio. Os negócios entre duas leituras são reconstruídos pela diferença dos contadores (`NEG`, `QTT`), e o lado agressor é estimado comparando o preço com a melhor oferta. Como o treino usa essas mesmas gravações, o modelo aprende com o mesmo tipo de dado que vê ao vivo (regra 2).

Backtest, sinais ao vivo e conta real gravam cada decisão e o resultado dela no diário, que alimenta o retreino e o meta-modelo (ver [Ciclo de aprendizado](#ciclo-de-aprendizado)).

## Estrutura

```
neural-finance/
├── configs/              # data, features, model, backtest, risk (.yaml)
├── data/                 # fora do git
│   ├── raw/rtd/WIN/      # date=AAAA-MM-DD/part-*.parquet (leituras cruas do RTD)
│   ├── bars/
│   ├── datasets/         # features + rótulos prontos para treino
│   └── journal.duckdb    # diário de decisões
├── docs/
├── src/neural_finance/
│   ├── market/           # calendário B3, especificação do WIN, vencimento e rolagem
│   ├── ingest/           # cliente RTD do Rico Trader + gravador
│   ├── bars/
│   ├── features/
│   ├── labels/           # triple barrier
│   ├── models/           # baseline e redes
│   ├── training/         # walk-forward, purga/embargo, métricas
│   ├── backtest/         # simulador com custos
│   ├── risk/
│   ├── journal/          # diário: versões de modelo, decisões, ordens, resultados
│   └── live/             # loop de sinais ao vivo (ordens só se automatizar na fase 4)
├── scripts/              # rtd_probe, rtd_record, build_dataset, train, backtest, run_live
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

Fica em `journal/`, com um arquivo por mercado (`data/journal/cripto.duckdb` em cripto). Backtest, sinais ao vivo e conta real usam o mesmo formato (coluna `mode`), para dar para comparar os três. As tabelas abaixo são o plano para o WIN; a carteira de cripto já grava `decisions`, `positions` e `outcomes` (ver [Fase 3 em cripto](#fase-3-em-cripto-sinais-em-papel-desde-03122026)).

| Tabela | O que guarda |
|---|---|
| `model_versions` | Versão, janela de dados do treino, hiperparâmetros, lista de features, commit do git, métricas de validação |
| `decisions` | Instante, contrato, versão do modelo, vetor de features usado, probabilidades, sinal, limiar, veredito do risco (aprovado ou vetado, e o motivo), modo |
| `orders` | Execução (simulada, ou a que você fez na Rico), preço de referência, preço executado, slippage em ticks |
| `outcomes` | Como terminou (alvo, stop, tempo, zeragem), resultado em pontos e em R$ líquido de custos, rótulo verdadeiro |

- Todo sinal é registrado, inclusive os não executados (abaixo do limiar ou vetados pelo risco). Com 1 contrato o robô não move o preço, então o resultado de cada sinal é conhecido mesmo sem ter operado. Sem isso, o histórico mostraria só o que o robô fez, nunca o que ele deixou de ganhar ou de perder.
- O vetor de features gravado ao vivo é comparado com o recalculado a partir dos ticks. Se divergir, há bug (regra 2).

### Três usos do histórico

1. **Retreino periódico (campeão × desafiante).** Toda semana treina um desafiante com os dados novos. Ele só substitui o campeão se ganhar, líquido de custos, num período recente que nenhum dos dois viu. Toda versão fica registrada e dá para voltar à anterior. Padrão: a promoção precisa de aprovação humana.
2. **Meta-modelo (meta-labeling).** Um segundo modelo aprende quando o primeiro erra. Ele recebe o sinal e o contexto (horário, volatilidade, acertos recentes do modelo, proximidade de notícia) e devolve a probabilidade de o trade dar certo. Serve para filtrar sinais e definir o tamanho da posição. Começa com as previsões fora da amostra do walk-forward, que são anos de decisões passadas com resultado conhecido, sem esperar o histórico ao vivo.
3. **Análise de erro e vigilância.** Relatório semanal: onde o modelo perde (horário, regime, notícia), calibração das probabilidades e slippage real contra o do backtest. O robô desliga sozinho se a perda ao vivo passar do que o backtest considera plausível.

### Memória de lições (decidido em 02/12/2026)

É a camada que transforma o diário em conhecimento acumulado. Ela tem três ritmos:

1. **Diário (durante o pregão).** Cada decisão é gravada com:
   - o contexto de mercado: horário, volatilidade, tendência, volume e distância da abertura;
   - a agenda econômica do dia (Copom, payroll, IPCA e outros), vinda de um calendário econômico em `configs/`;
   - a sua execução: se você seguiu o sinal, com que atraso e a que preço na Rico.
2. **Revisão diária (fim do pregão).** Uma rotina:
   - cruza o resultado de cada sinal com o contexto;
   - procura padrões de erro e de acerto que se repetem;
   - escreve a nota do dia, um resumo em texto do que deu certo e do que deu errado.

   Um padrão só vira **lição candidata** se reunir três condições: muitos casos (mínimo a definir, por exemplo 30), um teste estatístico com correção para muitas comparações, e repetição em semanas diferentes. Cada lição guarda a regra, a evidência (casos e resultado), a data de criação e a data de validade.
3. **Aprovação e uso.**
   - Lições candidatas não valem até você aprovar.
   - Uma lição aprovada vira filtro ou ajuste de confiança no meta-modelo. Ela nunca aumenta a posição além do limite do risco.
   - Lições vencidas, ou que pararam de se confirmar, voltam para revisão.
   - A rede principal só muda no retreino semanal (campeão × desafiante).

Tabelas novas em `journal.duckdb`: `lessons` (regra, evidência, status: candidata, ativa, recusada ou vencida, e as datas), `daily_notes` e `econ_calendar`. Cada decisão registra quais lições estavam ativas, para medir se cada lição ajudou ou atrapalhou.

**Visualização:** uma página web local, que mostra:
- a evolução do resultado e da calibração;
- a lista de lições, com botões de aprovar e recusar;
- a nota de cada dia.

### O que fica de fora

- **Aprendizado online** (pesos ajustados a cada trade) e **reinforcement learning puro**: poucas amostras e muito ruído. O modelo passa a perseguir a semana anterior e deixa de ser possível dizer qual versão tomou qual decisão. O retreino periódico com portão dá o mesmo ganho, com controle.
- **Treinar só nos trades perdedores**, ou dar peso extra a eles: ensina o modelo a decorar ruído.

## Fases

| Fase | Entrega | Termina quando |
|---|---|---|
| 0. Coleta | Gravador do RTD rodando todo pregão | Grava todo pregão sem buraco e acusa dias ou trechos faltantes |
| 1. Baseline | Barras, features, rótulos, walk-forward, backtest com custos, diário de decisões | Sabemos se existe vantagem líquida: resultado positivo na maioria das janelas do walk-forward, sem depender de poucos dias |
| 2. Rede | Modelos em PyTorch e meta-modelo, no mesmo walk-forward | A rede ganha do baseline depois dos custos, ou fica registrado que não ganha |
| 3. Sinais ao vivo | O sistema dá sinais em tempo real e registra a execução simulada, com relatório semanal e retreino campeão × desafiante | 4 semanas ou mais, resultado dentro da faixa do backtest e sem falha operacional |
| 4. Conta real | Você executa os sinais na Rico com 1 contrato e limites de risco definidos. Aqui se decide se vale automatizar as ordens | — |

## Pesquisa em cripto: resultados

Cada rodada tem a config em `configs/cripto/` e os resultados em `data/research/cripto/`. O período reservado (hold-out, a partir de 01/06/2026) foi usado uma vez, em 03/12/2026, nas 3 configurações aprovadas na rodada 4 (ver abaixo).

| Rodada | O que testou | Resultado |
|---|---|---|
| 1 (03/12/2026) | BTC, um ativo por vez. Features de preço de curto prazo; horizontes de 15, 60 e 240 min | Ganho antes do custo de 0 a 5 bps por trade, contra 12 bps de custo. Negativo em todas as combinações |
| 2 (03/12/2026) | BTC. Horizontes de 4, 12 e 24 h; alvo mínimo de 1%; mais posicionamento, ETH, escalas longas e funding médio; três cenários de custo | Os dados novos melhoram o resultado antes do custo, mas só para cerca de 5 bps. Só o horizonte de 4 h com features completas mostra sinal acima do ruído. Nenhuma combinação aprovada, nem com custo de 4 bps |

**Decisão (03/12/2026):** parar de prever a direção de um ativo só. O próximo passo é uma carteira de vários perpétuos: ordenar 20 a 30 ativos por sinal, comprar os melhores e vender os piores. A rede neural (fase 2) só entra depois que um baseline passar no critério.

### Carteira de perpétuos

O universo vem de `scripts/cripto/binance_universe.py`: 387 candidatos, inclusive 13 que saíram de negociação (LUNA, MATIC, RNDR...). Em cada rebalanceamento entram os 30 de maior volume financeiro nos 30 dias anteriores. A carteira fica com 5 ativos comprados e 5 vendidos, com pesos iguais. O custo é cobrado sobre o giro, e o funding é cobrado e recebido.

| Rodada | O que testou | Resultado |
|---|---|---|
| 3 (03/12/2026) | 4 fatores com direção fixada antes, uma combinação deles e o LightGBM; rebalanceamento a cada 8 ou 24 h | Existe ganho antes do custo (funding, momentum de 30 dias, modelo), mas o giro consome quase tudo. Só passaram 2 combinações, ambas com custo otimista |
| 4 (03/12/2026) | A rodada 3 com faixa de tolerância (entra entre os 5 melhores, só sai ao deixar os 10 melhores) e exposição para 20% de volatilidade; decide o custo de 0,07% por lado | Aprovadas: funding a cada 8 h (Sharpe 1,17), funding a cada 24 h (1,18) e momentum de 30 dias a cada 8 h (1,07). A combinação e o modelo não passaram |
| Período reservado (jun–nov/2026, rodado uma vez) | As 3 aprovadas, sem mudança. Critério: líquido positivo e queda até 35% | As 3 passaram: +13%, +16% e +16% em 6 meses, com quedas de 10% a 16%. Mas sem os 5 melhores dias as 3 ficam negativas, e o lucro veio de outubro e novembro. A exposição caiu para cerca de 0,33 porque o mercado ficou mais volátil |
| 5 (05/12/2026), fase 2 | Duas redes em PyTorch contra o LightGBM, no mesmo walk-forward, com o mesmo custo e o mesmo critério da rodada 4: um MLP sobre as 14 features e uma CNN 1D sobre os últimos 4 dias (12 passos de 8 h). O `funding` entrou como régua | Nenhuma rede passou, e nenhuma ganhou do LightGBM. No custo de 0,07%, o Sharpe do MLP foi −0,45 a 8 h e −0,91 a 24 h; o da CNN, −0,83 e −0,62; o do LightGBM, −0,25 e −0,23. Nem com o custo mais baixo (0,04%) alguma rede fica positiva. Antes de funding e custo, as redes ganham menos que o LightGBM (a 8 h, +15% e +5% contra +23% ao ano). Só o `funding` passou, com os mesmos números da rodada 4 |
| 6 (05/12/2026), fase 2 | A rodada 5 com 7 features de posicionamento a mais (open interest e razão long/short da Binance, a cada 5 min, de 270 ativos; `cripto metrics`): LightGBM, MLP e CNN 1D, com a mesma comparação e o mesmo critério. Os metrics vão até 31/05/2026 | Nenhuma passou. No custo de 0,07%, o Sharpe do LightGBM foi de −0,25 para +0,08 a 8 h e de −0,23 para +0,19 a 24 h; o do MLP, −0,34 e −0,10; o da CNN, −0,85 e −0,67. O posicionamento acrescenta 8 a 10 pontos de retorno bruto ao ano ao LightGBM, mas o resultado fica longe do critério: os 5 melhores dias valem mais que o lucro inteiro e a queda é de 38% e 45%. A melhora é da ordem do ruído (o erro de um Sharpe em 3,4 anos é de cerca de 0,5). As redes não ganharam do LightGBM. Só o `funding` passou, outra vez com os números da rodada 4 |
| 7 (08/12/2026), concentração | A configuração que roda ao vivo (faixa, escala de risco, stop de 6% e 12% e guarda de 24 h a 50%) com o peso por moeda limitado: k de 8 e de 10, peso proporcional a 1/volatilidade de 7 dias e um teto de peso para as moedas mais voláteis que a mediana (1x e 2x). Só pesquisa, nas 3 estratégias; `cripto ab_concentracao` | Nenhuma variante melhorou nem 1 das 3 estratégias pela regra fixada antes (queda máxima menor e pior período igual ou melhor, na pesquisa e no reservado). Os tetos cortam pela metade a pior perda de uma moeda na pesquisa (de −5,0%, −5,7% e −5,5% para −2,0%, −3,1% e −2,3% do capital da estratégia, no teto 1x), mas o retorno médio cai e, no reservado, a queda máxima sobe de 8–11% para 15–21%. Com k maior, o pior período melhora um pouco e a queda máxima do funding de 8 h piora (de 37% para 43% e 46%) |
| 8 (15/12/2026), fase 2 reaberta a pedido | Primeiro um diagnóstico, sem mudar nada (`rede_diagnostico.py`, com régua repetindo a rodada 5 até a 4ª casa). Depois, 3 correções da rede escolhidas pelo diagnóstico, no LightGBM e no MLP, com a mesma comparação: alvo com magnitude (z-score cortado em ±5), nota neutra à volatilidade e as duas juntas. Grade e regras em [rede_r8.yaml](../configs/cripto/rede_r8.yaml), commitadas antes de rodar; `rede_r8.py` | **Diagnóstico:** a rede aprende tanto quanto o LightGBM (IC 0,089 a 8 h e 0,104 a 24 h, contra 0,088 e 0,105, estável em todos os anos), com treino saudável e sementes 97% concordantes. O que falta são as pontas: o spread (5 melhores menos 5 piores) mediano é igual ao do LightGBM (+22 bps a 8 h), mas o médio é +0,5 contra +9,3 bps. A rede compra as moedas mais calmas (vol no percentil 0,15, contra 0,24) e vende as mais agitadas (0,83 contra 0,80). Vender moeda agitada tem perda sem teto (uma das vendidas subiu 435%), e o alvo em percentil esconde o tamanho dela. **Correções:** nenhuma passou na regra 1. O spread da rede melhora (+4,6, +6,6 e +5,5 bps a 8 h; +27 a +30 a 24 h), mas com t de 1,0 a 1,9, contra os 2,4 combinados. A neutralização triplica o giro (de 0,15 para 0,45). Nenhuma rede ganhou do LightGBM nos dois horizontes, e nada chegou perto do critério: o melhor Sharpe foi +0,43 a 24 h (rede com z e neutro, e LightGBM neutro), dentro do erro de ~0,5 |

**Leitura:** as 3 configurações não quebraram fora da amostra. Mas 6 meses e um lucro concentrado em poucos dias são evidência fraca. O período reservado já foi usado e não serve mais como teste independente. A próxima prova são os sinais ao vivo (fase 3), sem dinheiro.

**Decisão (05/12/2026):** a rede não vai para os sinais (regra 3). Ela não ganhou do LightGBM, e o LightGBM, por sua vez, não passa no critério. O que funciona na carteira é o carry do funding, uma regra simples que não precisa de rede. Foi testado um desenho de cada rede, sem ajuste, com a grade fixada antes ([carteira_r5.yaml](../configs/cripto/carteira_r5.yaml)). Ressalvas: a rede não treina com os últimos 15% de cada janela (ficam para a parada antecipada), e GRU e transformer não foram testados. Não vamos ajustar as redes nestes dados: o período reservado já foi usado, e cada tentativa nova sobre 2023–2026 vira ajuste no teste. A fase 2 só reabre com dado novo que o LightGBM ainda não viu (a rodada 6 testou o posicionamento), com a mesma comparação e o mesmo critério. Nos sinais em papel continuam só as 3 configurações aprovadas na rodada 4.

**Decisão (05/12/2026), rodada 6:** nada passou, então termina aqui a pesquisa de modelo (LightGBM ou rede) sobre os dados públicos desta carteira. O posicionamento deu ao LightGBM uma melhora que não se distingue de ruído, e as redes não ganharam dele. Os sinais em papel seguem só com as 3 regras aprovadas na rodada 4, e a prova que falta é a da fase 3 (4 semanas ou mais dentro da faixa do backtest). A pesquisa de modelo só reabre com dado que não seja o público da Binance, com a mesma comparação e o mesmo critério. A grade e as regras de decisão ficaram fixadas antes da rodada em [carteira_r6.yaml](../configs/cripto/carteira_r6.yaml).

**Decisão (08/12/2026), rodada 7:** limitar o peso por moeda não vale. O caso EVAA (64% da perda do funding de 8 h em papel até 08/12) pede uma resposta, mas a pesquisa mostra que a queda da carteira não vem de uma moeda só: cortar a pior perda de uma moeda pela metade não reduz a queda máxima de forma consistente e custa retorno. Os sinais em papel seguem como estão, e o `sinais.yaml` não mudou. A grade e a regra ficaram fixadas antes de rodar em [ab_concentracao.py](../scripts/cripto/ab_concentracao.py), com a régua conferida (o laço novo, com pesos iguais, reproduz o ab_filtros exatamente). Resultado completo em `data/research/ab/concentracao_20261208.txt`. Um achado que não era o objetivo: com o stop e a guarda ligados, a configuração ao vivo tem Sharpe de 0,8 (funding de 8 h), 1,5 (funding de 24 h) e 0,5 (momentum) na pesquisa de 2023 a 05/2026, abaixo dos 1,2, 1,2 e 1,1 da rodada 4, e a queda máxima do funding de 8 h é de 37%, acima do limite de 35%. As proteções foram ligadas pelo que fizeram no reservado e no replay (ab_filtros), e custam retorno na amostra longa. Quem decide se isso importa é o teste ao vivo.

**Decisão (15/12/2026), rodada 8:** a rede continua fora dos sinais. A pergunta mudou: a rede não deixa de aprender, ela aprende o mesmo que o LightGBM. O que ela aprende (a ordem do meio do ranking e uma aposta contra as moedas agitadas) não paga nas pontas depois do custo. As três correções que atacam esse mecanismo andaram na direção certa, mas sem força para separar de ruído, e nenhuma chegou perto do critério. O período reservado (jun–nov/2026), que nenhum modelo leu, continua guardado: só uma variante aprovada aqui ganharia essa rodada, e nenhuma foi aprovada. Mais variantes sobre 2023–2026 viram ajuste no teste: este período já foi lido por oito rodadas. O próximo teste limpo é com dado novo, e o papel junta cerca de 270 rebalanceamentos de 8 h por trimestre. A `Rede` passa a registrar o treino (`trace`: épocas, melhor época e erro de validação contra prever o meio), sem mudar o que calcula: a régua repete a rodada 5 até a 4ª casa.

### Fase 3 em cripto: sinais em papel (desde 03/12/2026)

`cripto sinais` roda nos rebalanceamentos (01, 09 e 17 UTC = 22h, 06h e 14h em Brasília) e dá as posições das 3 configurações aprovadas, com os parâmetros da rodada 4 ([configs/cripto/sinais.yaml](../configs/cripto/sinais.yaml)). Ele não manda ordem e não usa chave: você executa, se quiser.

A tarefa agendada também roda às 09h, 12h, 15h e 18h em Brasília (desde 03/12/2026). Essas execuções não decidem nada novo: mantêm o cache em dia, tomam a decisão que tiver faltado (computador desligado na hora) e põem no log as quantidades no preço da hora.

**Como funciona.** A cada execução:
1. Busca pela API pública as barras de 1 h e o funding dos últimos 110 dias. São os 80 perpétuos de maior volume em 24 h, mais os que estão em carteira. O que já foi baixado fica no cache (abaixo), e só as horas novas vêm da API.
2. Monta o painel e decide com as mesmas funções do backtest (`panel_from_frames`, `compute_features`, `eligible`, `decide`, `exposure_for`, `period_result`).
3. Lê o estado no diário: os pesos em carteira, para a faixa de tolerância, e os retornos passados, para a escala de risco.

O ao vivo é o backtest continuado a partir do diário.

**Cache de barras (`venues/binance/collect.py`, 03/12/2026):** um arquivo por ativo e tipo em `data/cache/binance_1h` (barras e funding), só com barras fechadas.
- Cada execução busca só as horas novas e baixa de novo as últimas 24 h guardadas, para pegar correções da Binance. O que mudou é contado como revisão.
- Uma vez por semana cada ativo vem inteiro de novo e é conferido. Arquivo estragado é baixado de novo, e ativo novo na lista vem inteiro.
- Guarda 150 dias e nunca corta dentro da janela pedida.
- A janela e o `--simular` só leem o cache. Quem grava é a tarefa.
- A conexão HTTPS é reaproveitada (keep-alive), com até 16 pedidos em paralelo. Se a API passar do limite de peso do minuto, o código espera o minuto virar.
- Medido em 03/12/2026: com o cache, a coleta leva 3,4 a 3,7 s e pesa 124 a 152 (o limite é 2.400 por minuto). Sem ele, leva 6 s e pesa 1.600. Antes do cache e do keep-alive, levava 15 s.

**Ordens consolidadas:** para executar, as 3 estratégias são somadas, com 1/3 do capital para cada uma. Às vezes uma compra o que a outra vende: o funding vende as moedas que mais subiram, porque nelas o funding é alto, e o momentum compra essas mesmas moedas. Se o líquido de um ativo for menor que 25% da soma do que cada estratégia pede, ele não é operado, porque o custo não compensa. O registro em papel não muda: cada estratégia continua medida separada.

**Conferências (regra 2):**
- O painel da API e o painel do histórico baixado são iguais em 100% dos valores (25 ativos, cerca de 2.450 horas). As features batem até 1e-16.
- Um teste roda o ao vivo hora a hora sobre um mercado sintético e compara com o backtest contínuo. A comparação vale com e sem buraco, e decisões e resultados batem exatamente.
- O mesmo teste falha se o estado do diário for ignorado, ou se a decisão olhar a barra ainda aberta.
- O painel montado com o cache é igual ao baixado inteiro: 0 diferenças em preço, volume e funding nos 80 ativos. Isso foi conferido ao vivo, inclusive depois da virada da hora com uma cobrança de funding nova.

**Diário:** `data/journal/cripto.duckdb`, com quatro tabelas:
- `decisions`: uma linha por rebalanceamento e estratégia;
- `positions`: todos os elegíveis, com a nota e o valor da feature, inclusive os que ficaram de fora;
- `outcomes`: o resultado de cada período quando ele termina;
- `fetches`: uma linha por coleta de uma decisão. Guarda quantos ativos vieram do cache e quantos inteiros, os pedidos, o peso e o tempo, quantos ativos têm o preço da hora, as horas faltando, as revisões da Binance e os ativos sem funding. O `sinais` mostra isso nas linhas "Coleta" e "Dados", com "!" quando falta algo.

A coluna `mode` separa `paper` (sinal dado na hora) de `replay` (reconstrução com dados passados). A reconstrução aquece o estado na primeira execução e cobre os rebalanceamentos perdidos com o computador desligado. Ela nunca entra no acompanhamento.

**Regras próprias do ao vivo:**
- A primeira decisão em papel de cada estratégia só sai na hora, até 60 min depois do rebalanceamento. Começar com uma decisão velha poria no registro horas em que não dava para seguir o sinal.
- Ativo com retirada marcada pela Binance, ou fora de negociação, não entra. O backtest não tinha como saber disso.
- A hora vem de `/fapi/v1/time`. O `serverTime` do `exchangeInfo` vem de cache e estava 8 h atrasado.

**Janela (`cripto janela`):** é uma janela do Windows sempre na frente, para usar ao lado do app da Binance.
- **Como funciona:** o script serve uma página (`scripts/cripto/janela.html`) em 127.0.0.1 e abre o Edge em modo aplicativo (sem barra de endereço), com perfil próprio em `data/janela/edge`. Não há dependência nova. A API (`/api/estado`, `/api/ativo`, `/api/topo`, `/api/ping`) só responde a quem tem o código sorteado na abertura e chama pelo endereço local.
- **Sempre na frente:** `SetWindowPos` com `HWND_TOPMOST`. O Edge desfaz esse pedido vindo de outro programa quando trata `WM_WINDOWPOSCHANGING` (só aceita no 1º uso do perfil, com um diálogo aberto). Por isso a chamada leva `SWP_NOSENDCHANGING`, e a página confere de novo a cada 10 s.
- **Fechar:** a página manda um sinal a cada 10 s e um aviso ao fechar. O script sai 12 s depois do aviso (um F5 não derruba) ou 45 s depois do último sinal.
- **Abrir sozinha** (desde 04/12/2026): uma terceira tarefa do `agendar_sinais.ps1` abre a janela, já analisando, 1 min depois de você entrar no Windows.
- **Detalhe da moeda:** o topo resume o trade. Mostra o lado, se está a favor ou contra desde a recomendação (em % e em USDT), quando foi decidida e até quando foi mantida, a entrada, o preço de agora e a saída. O modelo não tem preço-alvo: a saída é a revisão no próximo rebalanceamento, se a moeda cair do 10º lugar. Com várias estratégias, uma tabela mostra cada uma. O resto (por que, entrada do modelo, funding, o que esperar) fica recolhido.
- **Janela de antes:** depois de reiniciar, o Windows reabre a janela do Edge com o código antigo, mas não o programa por trás, e ela fica em "Sem atualização". Há duas proteções:
  - ao abrir, o script fecha as janelas do perfil `data/janela/edge` que apontam para a porta dele ou para uma porta sem ninguém; ele acha essas janelas pela linha de comando do Edge;
  - a página se fecha sozinha quando o servidor recusa o código dela (403). Isso cobre a janela que aparece depois da nova.
- **Decisões:** mostra a última decisão oficial de cada estratégia. Entre 22h, 06h e 14h a estratégia não muda, e só as quantidades acompanham o preço do momento. Se a decisão da hora faltar (por exemplo, com o computador dormindo na hora da tarefa), a janela toma a decisão com o mesmo `decide_now` da tarefa, respeitando a folga de 2 min.
- **Preços:** os de agora, lidos a cada 5 s: os do demo quando há chave (as quantidades são para lá), senão os do mercado real.
- **Conta demo:** com a chave do demo no `.env`, só de leitura, lê as posições e o patrimônio da conta. `plan_orders` calcula o que falta em cada ativo: comprar, vender, reduzir, fechar, ok, abaixo do mínimo ou "não existe no demo". O demo não tem todos os perpétuos novos (em 03/12/2026 faltavam MMT, BTW, PUMP, EVAA e PIEVERSE). Se o demo nunca aceitou a chave do `.env` (por exemplo, uma chave da conta real), a janela usa os preços e as moedas do mercado real, como se não houvesse chave, e avisa. Depois que a chave funciona uma vez, uma falha passageira não troca o mercado.
- **Detalhe de uma moeda** (`live/asset.py`): para cada estratégia, a posição da moeda no ranking do seu lado (entra até a 5ª, fica até a 10ª), o valor da feature, o peso e a escala de risco. A entrada do modelo é a abertura da hora da primeira decisão seguida com a posição do mesmo lado. Antes do papel começar, essa decisão é da reconstrução. Mostra ainda o gráfico do preço com as entradas, o funding (próxima taxa, quem paga, a soma de 72 h usada no ranking) e, com o demo, a entrada, o resultado aberto e a liquidação da sua posição.
- **Sem alvo nem stop:** o modelo não define preço-alvo, stop nem ganho por moeda. A saída é a abertura do rebalanceamento em que a moeda passa do 10º lugar. O "o que esperar" mostra a média e o desvio por período do backtest de cada estratégia, que valem para a carteira dela inteira, não para a moeda.
- **Execução:** você executa no app. A janela não envia ordens.
- **Desde a entrada** (`live/tracking.py`): quanto o preço andou a favor desde que a recomendação chegou a você, isto é, desde a abertura da 1ª decisão em papel da posição. Com mais de uma estratégia no mesmo ativo, cada uma pesa pela sua fatia do capital. Se o modelo já tinha a posição na reconstrução, a entrada dele aparece à parte, na dica e no detalhe ("Entrada do modelo"). É só o preço: sem custo e sem funding. Ao lado do título, o placar conta quantas recomendações de agora estão a favor. Desde 04/12/2026, ele conta só as moedas que entram de verdade na carteira: ficam de fora as de "Sem ação agora", que são pequenas demais para a ordem mínima ou não existem no demo. Esse grupo fica recolhido até você abrir, e a janela lembra a escolha.
- **Como está indo:** o papel contra a faixa do backtest, o acerto das posições encerradas, o giro e o custo da última decisão, e a qualidade da última coleta. Cada cartão tem "Ver os números".
- **Largura:** a tabela muda de forma pela largura da própria lista (container query). São três formas: larga; compacta, com as estratégias empilhadas e "na conta" embaixo da quantidade; e cartões, dois por linha quando cabem. Na janela padrão, de 1.100 px, aparece a compacta.
- **Relógio:** a diferença para o relógio da Binance é lida a cada 10 min, não a cada 5 s.

**Acompanhamento:** `cripto acompanhamento` soma o líquido dos períodos em papel de cada estratégia. Depois compara com a faixa do backtest: n × média ± 2 desvios × √n, por período, como está em `reference` no config. Mostra também:
- **Acerto das posições:** uma posição é uma sequência de decisões seguidas da mesma estratégia com o ativo do mesmo lado. Vai da abertura da hora em que entrou à da hora em que saiu. Ela sai quando o ativo muda de lado ou some da decisão; nesse caso, o preço da saída vem do cache. Acertou se o preço andou a favor. É o acerto da direção, sem custo e sem funding: nas estratégias de funding, parte do ganho é a taxa recebida, e esta conta não a pega.
- **Papel × reconstrução:** em papel, a posição conta da 1ª decisão em papel até a saída, mesmo que o modelo já a tivesse antes. A reconstrução conta só as posições inteiras de antes do papel. Saída sem preço no cache fica fora da conta e aparece como "sem preço de saída".
- **Giro:** quanto a última decisão em papel mexeu na carteira (soma de \|peso novo − antigo\|) e o custo disso, contra o giro médio da reconstrução. A 1ª decisão em papel monta a carteira do zero, por isso gira mais.
- **Última coleta:** a tabela `fetches`.

O duckdb 2 tirou o `.pl()` dos resultados, e por isso o diário lê as tabelas pelo Arrow. Sem essa troca, o `acompanhamento` quebrava com o duckdb 2.0.1.

**Relatório de fim de ciclo e memória (`cripto relatorio`, `cripto licoes`; 03/12/2026):** 30 min antes de cada rebalanceamento (00:30, 08:30 e 16:30 UTC), uma segunda tarefa agendada mede a decisão que está de pé.
- **O relatório** dá, por estratégia: o líquido parcial (bruto, funding e custo, em % e em USDT), se cabe no que o backtest previu (desvios por período e faixa acumulada), quantas posições acertaram, compras contra vendas, as 3 moedas que mais ajudaram e as 3 que mais atrapalharam. O resultado é parcial: o preço de saída é o de agora, o do rebalanceamento sai 30 min depois. O funding do ciclo já está todo cobrado (a última cobrança é às 00, 08 e 16 UTC). O relatório seguinte mostra quanto o parcial errou. Fica em `data/journal/relatorios/`.
- **A memória** é o próprio diário, com três tabelas novas: `asset_results` (o resultado de cada posição depois que o período fecha, calculado com `forward_returns`, a mesma conta do backtest; um teste confere que a soma bate com `outcomes`), `cycle_reports` (o que cada relatório previu) e `lessons`.
- **Papel e reconstrução na memória (04/12/2026):** a memória aprende com os períodos em papel e também com os reconstruídos (`replay`: os rebalanceamentos que ficaram para trás, refeitos depois com o mesmo código e os mesmos dados). `asset_results()` devolve a coluna `mode`, e a tela mostra quantos ciclos vieram de cada um. O acompanhamento contra a faixa do backtest continua só com o papel. No primeiro relatório com a mudança, entraram 347 períodos reconstruídos (15/10 a 03/12): foram 50 grupos testados e nenhuma lição.
- **Cérebro, curva da inteligência e diário (04/12/2026):** a aba Memória mostra os grupos como neurônios num cérebro 3D desenhado em canvas: córtex com giros e sulcos, cerebelo e tronco. As moedas ficam no hemisfério esquerdo, e os lados e os horários no direito. As estratégias são núcleos no centro, e sinais correm pelas fibras. A cada ciclo novo, uma onda atravessa o cérebro. `memory_history` (em `live/relatorio.py`) refaz a memória ciclo a ciclo com a mesma varredura do relatório. Dela saem duas curvas e o diário:
  - a curva dos grupos que a memória já consegue julgar (10+ ciclos em 3+ dias);
  - a do padrão mais forte em % da régua: o |t| que ele precisaria, no degrau do Benjamini-Hochberg ao seu alcance (`bar_t`). Desde 15/12/2026 a curva traz também a **zona do acaso** (`chance_level`): a mediana de onde o mais forte fica sem padrão nenhum, com o mesmo número de grupos e de ciclos. Com dezenas de grupos, ela fica em 65–75%, e a régua de 100% é mais ou menos o ponto de 95% do acaso. Foi por isso que a curva "travou" em 82% de 25/11 a 14/12, com o líder trocando entre STRK e IDOL: era o tamanho do acaso, não um defeito;
  - **moeda parada:** um grupo sem ciclo novo há 3 dias (`PARKED_DAYS`, na janela) saiu da carteira, e o número dele congelou. Ele continua contando como comparação, mas sai da disputa do "mais perto de virar lição", a cor apaga e o resumo diz desde quando está parado. Em 15/12/2026, 27 dos 57 grupos testados estavam parados, entre eles IDOL (desde 03/12) e FIL (desde 11/11), que eram os dois primeiros da curva;
  - o diário do que mudou em cada relatório: ciclos que entraram, grupos novos, grupos que começaram a ser testados, quem ganhou ou perdeu força, lições.
  
  A janela só recalcula quando entra ciclo novo. `mine_lessons` pula o teste de tirar um dia quando o grupo já não passa no teste simples, isto é, quando o p de todos os dias já está acima do degrau mais alto que o BH pode alcançar: o resultado é o mesmo e a conta fica bem mais rápida.
- **Mapa da memória:** a aba **Memória** da janela (`/api/memoria`) mostra a memória como um grafo 3D, desenhado em canvas e sem biblioteca. As estratégias ficam no centro. Em volta ficam os grupos testados (lados, horários, moedas), com o tamanho pelo número de ciclos e a cor pela força da evidência (t; cinza é ruído). Um anel mostra o caminho até o teste, e a lição acende. O grafo cresce a cada ciclo fechado, e o que é novo aparece com um anel. A lista "Em observação" traz os mesmos dados em texto. Não é rede neural: ainda não há rede em cripto.
- **Tela:** a aba **Relatório** da janela (`cripto janela`) mostra o mesmo resumo, só leitura e atualizada a cada minuto: o resultado do ciclo em USDT com uma frase do que pesou, um cartão por estratégia, as moedas que mais ajudaram e atrapalharam (somadas na carteira, com a parte de cada estratégia), os ciclos já fechados e as lições. Ela usa `build_cycle(write=False)`, o mesmo código da tarefa agendada, sem gravar nada: quem grava na memória é a tarefa. Tela e tarefa leem as barras do cache (`data/cache/binance_1h`) sem gravar nele: da API vêm só as horas que faltam.
- **Lições** seguem a regra da memória de lições do WIN: um padrão (um lado de uma estratégia, um horário de rebalanceamento, uma moeda) só vira **candidata** com 10 ou mais períodos em 3 dias ou mais, teste t com correção para o número de grupos testados, o mesmo sinal na maioria dos dias e significância mantida mesmo tirando o dia mais influente. Até 04/12/2026 a régua era 30 períodos em 3 semanas. Foi baixada a pedido, para a memória responder antes. Com pouca amostra, quem segura o acaso é a correção.
  - **Benjamini-Hochberg no lugar de Bonferroni (15/12/2026, a pedido):** o BH controla a fração de falsas descobertas, a 5%, e não a chance de uma só. O p que entra no BH é o pior entre o de todos os dias e o de tirar cada dia. Grupo com menos de 3 dias, ou sem o mesmo sinal na maioria deles, entra com p = 1: conta como comparação, mas não ajuda ninguém a descer de régua. Cada grupo tem o seu **degrau** k (`Watch.step`): o maior k em que pelo menos k − 1 outros grupos estão abaixo de k·5%/m. O grupo passa se o p dele fica abaixo de k·5%/m, e o `p_adj` gravado é p·m/k. **Para o grupo mais forte, sozinho, o BH pede o mesmo que o Bonferroni (k = 1).** A régua só desce quando vários grupos ficam fortes juntos: no teste com 6 grupos de efeito real e 14 de ruído, o BH acha os 6, e o Bonferroni deixaria 2 de fora. Com os dados de 15/12 nada muda: todos os grupos estão no degrau 1 e nenhum passa.
  - **Duas famílias na correção (15/12/2026, a pedido):** moedas de um lado (`moeda`) e lados e horários do outro (`estrutura`), cada família com o seu Benjamini-Hochberg (`FAMILIES`, `family`, `Watch.comparisons`). As moedas são dezenas e trocam com a carteira, e somadas encareciam a régua dos poucos lados e horários, que são as perguntas sobre a regra da carteira. Em 15/12, com 13 lados e horários e 44 moedas, a régua de um lado com 179 ciclos caiu de 3,38 para 2,93. A de um horário com 59 ciclos caiu de 3,51 para 3,01. A das moedas caiu pouco (FIGHT, com 37 ciclos, de 3,63 para 3,54). Nenhum grupo passou: o mais forte ficou em 54%, e a zona do acaso, em 73%. **O custo:** cada família controla 5% de falsas descobertas por conta própria, então sem efeito nenhum a chance de aparecer alguma lição falsa fica perto do dobro de antes (cerca de 5% por família). No teste com 3 lados e horários e 40 moedas de ruído, um lado que perde 0,07% por período passa com a régua da família dele e ficaria de fora com as moedas na conta. Na simulação com a reconstrução tratada como papel (170 ciclos, 36 grupos testados), nenhum grupo passou. Candidata não vale nada até você aprovar (`cripto licoes --aprovar <id>`). Vence em 30 dias ou quando deixa de se confirmar. **Mesmo aprovada, não muda a decisão da carteira:** os parâmetros são os da pesquisa, e mudá-los exige nova rodada com o período reservado. A lição aparece no relatório como alerta.
- **Fica de fora, de propósito:** ajustar sozinho o peso de cada estratégia pelo desempenho recente. Com 3 decisões por dia e uma vantagem que só se confirma em semanas, o ajuste perseguiria a semana anterior (ver "O que fica de fora"). A mudança da carteira continua sendo rodada de pesquisa, não ajuste automático.
- **Ainda não existe rede neural em cripto:** as decisões são as regras da carteira (fase 3). A rede foi testada nas rodadas 5 e 6 (05/12/2026), sem e com posicionamento, e na rodada 8 (15/12/2026), com o alvo e a nota corrigidos nas pontas. Não ganhou do LightGBM, então não entrou. O relatório e a memória valem para qualquer decisor, inclusive a rede quando ela entrar (fase 2), com um modelo versionado no lugar do `git` da decisão.

**Critério para terminar (fase 3):** pelo menos 4 semanas, até 31/12/2026, com três condições:
- cada estratégia fica acima do limite inferior da faixa;
- nenhum rebalanceamento perdido fica sem reconstrução;
- nenhuma falha de dados passa sem aviso.

Com 4 semanas a faixa é larga, cerca de ±13% para o funding de 8 h contra um esperado de +2%. Por isso esse teste só pega desastre ou bug: não confirma a vantagem. A exposição ao vivo começou em 15 a 18%, porque a volatilidade dos últimos 30 dias está em 110 a 130% ao ano. Isso também deixa o resultado esperado menor que o do backtest.

**Situação em 08/12/2026 e regra para 31/12 (fixada antes):** depois de 5 dias de papel, o funding de 8 h está em −7,5% em 12 ciclos, abaixo do limite inferior da faixa (−4,6%); o funding de 24 h, em −1,9% em 4 ciclos, e o momentum, em +0,65% em 12 ciclos, estão dentro. Da perda bruta de 7,7 pontos do funding de 8 h, a EVAA responde por 4,9, e os 4 primeiros ciclos (03 e 04/12, antes do stop e da guarda) por 5,5. Sem a EVAA a perda seria de 2,8%, dentro da faixa, mas a EVAA é o tipo de moeda que o funding escolhe, então isso não a desculpa. A faixa se abre com a raiz do número de ciclos (±5% com 12 ciclos, ±13% com 84), então o alarme de hoje pode se desfazer sozinho. Regra: nenhum parâmetro muda até 31/12 (a rodada 7 mostrou que o peso por moeda não é a saída). Em 31/12 vale o critério acima, estratégia por estratégia. O funding de 8 h que estiver abaixo do limite inferior da faixa sai dos sinais em papel; o que fazer com a parcela dele fica para decidir na hora. Cinco dias de papel não confirmam nem desmentem a vantagem.

## Em aberto

- Formato do ativo no RTD (sufixo `_F_0`) e dos valores (separador decimal, data e hora): confirmar com `scripts/rtd_probe.py` com o Rico Trader aberto.
- Frequência de atualização do RTD: medir na fase 0. Ela define quanto dos negócios entre leituras precisa ser reconstruído.
- A gravação depende do Rico Trader aberto e do PC ligado durante o pregão. Queda de internet ou do programa abre buraco nos dados, e o gravador precisa acusar.
- O Rico Trader é grátis só para quem opera pelo menos 1 minicontrato (ou R$ 100 de corretagem) no mês; senão custa R$ 89,90 por mês.
- Horário do pregão do WIN e horário de zeragem da Rico: confirmar e colocar em config.
- Custos reais (emolumentos da B3 por faixa de volume e corretagem da Rico): confirmar com a Rico.
- Rolagem: quantos pregões antes do vencimento trocar de contrato. Decidir pelo volume quando houver dados.
- Limites de risco da fase 4 (perda diária máxima, número de operações por dia).
- Promoção de modelo novo: começa com aprovação manual. Decidir se, e quando, passa a ser automática.
