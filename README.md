<div align="center">

# 🧠 neural-finance

### A neural network that learns the chart patterns of crypto and B3 assets.

Research-grade pipeline that turns raw market data into honest, cost-aware, walk-forward-validated trading signals — for **Binance perpetual futures** and **B3 (Brazil) futures**.

<br/>

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%2012.8-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-baseline-2ECC71?style=for-the-badge)
![Polars](https://img.shields.io/badge/Polars-DuckDB-CD792C?style=for-the-badge&logo=polars&logoColor=white)
![uv](https://img.shields.io/badge/uv-managed-DE5FE9?style=for-the-badge)
![Status](https://img.shields.io/badge/status-paper%20trading-F5A623?style=for-the-badge)

</div>

---

## ✨ What is this?

**neural-finance** is an ongoing effort to build a **neural network that learns recurring patterns in price charts** — first on **crypto assets** (Binance USDT-M perpetuals) and then on **B3 assets** (starting with the WIN mini-index future).

Instead of chasing a magic predictor, the project is built around one idea: **a model is only worth deploying if it survives realistic validation.** Every layer — bars, features, labels, training, backtest, risk — is designed so that a good-looking result can't come from look-ahead bias, leakage, or ignored costs.

> **Status:** research and paper trading. The system *emits signals*; it does **not** place orders. Nothing here is financial advice.

## 🧭 How it works

```mermaid
flowchart LR
    A[Live & historical<br/>market data] --> B[Bars<br/>1 min / 1 h]
    B --> C[Features<br/>no look-ahead]
    C --> D[Labels<br/>triple barrier]
    D --> E[Walk-forward<br/>training]
    E --> F[Backtest<br/>with real costs]
    F --> G[Risk module<br/>can veto anything]
    G --> H[Signals<br/>paper trading]
    H --> I[(Journal &<br/>memory)]
    I -. lessons .-> E
```

| Stage | What happens |
|---|---|
| **Data** | Crypto: public Binance WebSocket + official history from `data.binance.vision` (no API key needed). B3: live quotes from the Rico Trader RTD server. |
| **Bars & features** | Time bars, cross-sectional percentile features, funding rate, volatility and context features. Same code for training and live. |
| **Labels** | **Triple barrier**: profit target, stop and time limit — the first barrier touched is the label. |
| **Models** | **LightGBM** baseline vs. **PyTorch** networks (MLP and 1D-CNN over a sequence of bars; GRU / small transformer planned). |
| **Validation** | Walk-forward with purge and embargo, plus an untouched hold-out. Never shuffled data. |
| **Backtest** | Taker/maker fees, funding every 8 h and slippage — always. |
| **Risk** | Independent module: per-position stop, 24 h loss guard, liquidation-distance check, kill switch. |
| **Journal & memory** | Every decision is stored with the model version that made it. A memory layer looks for patterns that repeat and proposes *lessons* — which only count after you approve them. |

## 🛡️ Rules that can't slip

1. **Nothing looks at the future.** Each feature has a test that mutates data after `t` and asserts the value at `t` is unchanged.
2. **Training and live use the same code** for bars and features.
3. **The neural network must beat the LightGBM baseline** in the same walk-forward, with costs. If it doesn't, it doesn't ship.
4. **Temporal validation only**: purge, embargo, and a final hold-out.
5. **Backtests always include costs.**
6. **Risk overrules the model** and can refuse any signal.
7. **Every decision is journaled** — including signals that never became orders.

## 🌍 Two markets, kept separate

| | 🪙 Crypto | 🇧🇷 B3 |
|---|---|---|
| Assets | Binance USDT-M perpetuals (BTC, ETH and a configurable universe, including delisted ones) | WIN mini-index future, continuous series with contract roll |
| Live data | Public WebSocket (trades, book, funding, mark price) | Rico Trader RTD (COM) |
| History | `data.binance.vision` + live recording | Recorded tick by tick from day one |
| Horizon | Hours (long/short portfolio rebalanced every 8 h) | Minutes (intraday, flat at close) |
| Execution | You execute on Binance (demo account supported) | You execute on Rico Trader |

Models, journals and lessons are stored **per market** — what is learned on WIN does not automatically apply to BTC.

## 🖥️ Live window

An always-on-top desktop window (Edge in app mode) designed to sit next to the Binance app:

- **Official decision** per coin, live price, and what is still left to execute on the demo account
- **Since entry** — how far each recommendation has moved in your favor
- Per-coin drill-down: why it was chosen, entries, funding, exit rule
- **Memory tab** — a 3D "brain" where each neuron is an observed group and signals flow along the links, plus the intelligence curve and a short diary of what was learned each cycle
- **Report tab** — cycle P&L in USDT, what worked and what didn't, per-strategy cards (below / within / above the backtest band)

## 🚀 Getting started

**Requirements:** Windows, Python 3.11, [uv](https://docs.astral.sh/uv/). The B3 side also needs Rico Trader open and logged in.

```bash
uv sync                 # data, baseline and tests
uv sync --extra nn      # + PyTorch with CUDA 12.8 (neural networks)
uv run pytest
uv run ruff check .
```

Launch (it asks for the market and the action if you omit them):

```bash
uv run python scripts/iniciar.py
uv run python scripts/iniciar.py cripto gravar
uv run python scripts/iniciar.py b3 buracos --dia 2026-12-01
```

### Crypto actions

| Action | What it does |
|---|---|
| `historico` | Downloads official history to `data/raw/binance/um/` (resumable) |
| `gravar` | Records trades, best bid/ask and mark price/funding live; reconnects on its own |
| `buracos` | Reports data gaps and disconnections for a UTC day |
| `universo` | Builds the perpetual universe (delisted included) and downloads 1 h bars and funding |
| `metrics` | Downloads positioning data (open interest, long/short ratios) only for the assets the portfolio actually uses (resumable) |
| `fase1` / `carteira` | Research: one asset at a time, then the long/short portfolio |
| `sinais` | **Phase 3** — paper signals written to the journal (`--loop`, `--simular`, `--capital`) |
| `acompanhamento` | Paper results vs. the backtest band, hit rate, turnover, last data collection |
| `relatorio` | End-of-cycle report 30 min before each rebalance; feeds the memory |
| `licoes` | Candidate lessons the memory found — `--aprovar <id>` / `--recusar <id>` |
| `janela` | The always-on-top live window |

**Demo account:** create a read-only key at *demo.binance.com → API Management*, copy `.env.example` to `.env` and fill in `BINANCE_DEMO_API_KEY` / `BINANCE_DEMO_API_SECRET`. Without a key, the window assumes an empty wallet.

**Scheduling (Windows):** signals run at 22:00, 06:00 and 14:00 (Brasília); reports 30 min earlier.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/cripto/agendar_sinais.ps1            # schedule
powershell -ExecutionPolicy Bypass -File scripts/cripto/agendar_sinais.ps1 -Remover   # remove
```

### B3 actions

| Action | What it does |
|---|---|
| `testar` | Tests the RTD connection and shows what it returns |
| `gravar` | Records the current WIN contract to `data/raw/rtd/` |
| `buracos` | Gaps, errors and disconnections of the day |

## 🗂️ Project layout

```
neural-finance/
├── configs/            # per-market YAML: data, strategies, risk
├── scripts/            # entry points (iniciar.py, cripto/, b3/)
├── src/neural_finance/
│   ├── venues/         # binance/ and b3/ — collection & specs
│   ├── bars/ features/ labels/
│   ├── models/         # LightGBM baseline + PyTorch networks
│   ├── training/       # walk-forward, purge/embargo
│   ├── backtest/       # cost-aware simulator
│   ├── risk/ journal/ live/
├── tests/
└── docs/ARQUITETURA.md # design decisions (Portuguese)
```

## 📚 Documentation

Design decisions and the full learning cycle live in [docs/ARQUITETURA.md](docs/ARQUITETURA.md) *(written in Portuguese)*. Pairs, dates and endpoints: [configs/cripto/data.yaml](configs/cripto/data.yaml); strategy settings: [configs/cripto/sinais.yaml](configs/cripto/sinais.yaml).

## ⚠️ Disclaimer

This is a research project. Past or simulated performance does not guarantee future results, and trading leveraged derivatives can lose more than you expect. Use at your own risk — and verify taxation and legality in your jurisdiction.

<div align="center">
<sub>Built to find out what's real — and to say so when it isn't.</sub>
</div>
