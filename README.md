# Algo-Engine

A modular **Python 3.11+** algorithmic trading engine for **Equities & Futures** (Interactive Brokers via `ib_async`) and **Crypto Spot & Linear Perpetuals** (Bybit via `pybit`).

Designed with institutional-style separation of concerns: broker-decoupled strategies, UTC-only market data, a mandatory pre-trade `RiskManager` gate, passive `PostOnly` maker execution, walk-forward and multi-asset portfolio backtesting, and full SQLite execution telemetry.

---

## Core Architectural Rules

1. **Zero Hardcoded Secrets** — All API keys, account IDs, ports, and webhook URLs load exclusively from `.env` via `pydantic-settings` (`config/settings.py`). `.env` and `data_store/` are strictly gitignored.
2. **Paper-First Safety Gate** — Defaults to IBKR paper ports (`7497` / `4002`) and Bybit `testnet=True`. Live endpoints are blocked unless **both** `LIVE_TRADING=true` and `LIVE_TRADING_CONFIRMED=true` are set in `.env`, plus interactive `CONFIRM LIVE` acknowledgement in `--mode live`.
3. **Strategy / Broker Decoupling** — Modules in `strategy/` never import `brokers/` or `execution/`. All execution flows through the unified async `BaseBroker` interface (`brokers/base.py`).
4. **UTC & Canonical OHLCV** — Every timestamp is timezone-aware UTC (`datetime` / pandas `datetime64[ns, UTC]`), and all asset classes share one canonical OHLCV schema.
5. **Mandatory Risk Gate** — Every `OrderRequest` must pass through `RiskManager.evaluate()` (stop-based position sizing, per-symbol notional cap, total portfolio leverage cap, daily loss kill switch with auto-cancel/flatten, and same-bar idempotency).

---

## Project Layout

```text
Algo-engine/
├── main.py                    # CLI entrypoint (--mode backtest | paper | live)
├── PROJECT_SPEC.md            # Architectural specification & safety invariants
├── requirements.txt           # Python 3.11+ dependencies
├── config/
│   ├── .env.example           # Safe environment template (copy to project root as .env)
│   ├── settings.py            # Typed pydantic-settings loader & paper/live validators
│   └── watchlist.yaml         # Active instruments, exchange specs & timeframes
├── core/
│   └── models.py              # AssetClass, Instrument (tick/step/multiplier), Bar, Signal, OrderRequest/Result, Position
├── brokers/
│   ├── base.py                # Abstract async BaseBroker interface
│   ├── ibkr_adapter.py        # Interactive Brokers (ib_async) with contract qualification & minTick rounding
│   └── bybit_adapter.py       # Bybit v5 Spot & Linear Perps (pybit) with kline pagination & exchange filters
├── data/
│   ├── store.py               # Partitioned Parquet Bar store + gap & timezone mismatch detector
│   ├── historical.py          # Broker-agnostic historical bar fetcher
│   ├── streams.py             # Live WebSocket bar manager with rolling UTC buffers
│   └── sentiment.py           # Live Bybit funding-rate & open-interest sentiment client
├── strategy/
│   ├── base.py                # Abstract BaseStrategy
│   ├── mtf_trend_breakout.py  # Multi-timeframe EMA trend + Donchian breakout + ATR SL/TP
│   ├── starter_momentum.py    # Donchian channel breakout with ratcheting ATR trailing stop
│   ├── crypto_algos.py        # Supertrend+ADX, TrendPullback, BB/RSI Mean Reversion, ADX Regime-Switching
│   ├── crypto_research.py     # Keltner Squeeze, KAMA+HMA, Ichimoku+VWAP, MACD, Volume Breakout, Chandelier, Triple EMA, Z-Score
│   └── cross_sectional.py     # Market-neutral cross-sectional relative-strength Long/Short ranker
├── risk/
│   └── manager.py             # Sizing, exposure/leverage caps, daily drawdown kill switch & idempotency
├── backtest/
│   ├── engine.py              # Event-driven no-lookahead simulator with per-asset-class friction & CSV export
│   ├── walk_forward.py        # Rolling/anchored out-of-sample walk-forward validator
│   └── portfolio.py           # Multi-asset shared-equity portfolio simulator, EnsembleStrategy & correlation scaling
├── execution/
│   ├── state_db.py            # Async SQLite (WAL) audit store for signals, risk decisions, orders, fills & heartbeats
│   ├── maker_executor.py      # Passive PostOnly limit order executor with timeout cancel & exit market fallback
│   ├── runner.py              # Multi-broker async LiveRunner, 60s reconciliation, SIGINT/SIGTERM shutdown & webhooks
│   └── telemetry.py           # Implementation shortfall (live slippage), uptime & risk rejection analyzer
├── scripts/
│   ├── verify_connections.py  # Paper/testnet connectivity smoke test
│   ├── daily_digest.py        # Live SQLite telemetry digest (optional Discord/Telegram webhook)
│   └── ...                    # Universe screening, 12-strategy benchmark, portfolio & leverage sweep scripts
└── tests/                     # 62-test pytest suite (unit + async integration)
```

---

## Quick Start

### 1. Install Dependencies (Python 3.11+)
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure `.env`
Copy the template to `.env` in the project root and add your **paper / testnet** credentials:
```bash
cp config/.env.example .env
```

### 3. Run the Test Suite
```bash
pytest -v
```

---

## CLI Usage

```bash
# Offline backtest against cached Parquet bars
python main.py --mode backtest --strategy supertrend

# Paper trading (IBKR Paper 7497/4002 & Bybit Testnet)
python main.py --mode paper --strategy supertrend --maker

# Live trading (requires LIVE_TRADING=true & LIVE_TRADING_CONFIRMED=true in .env + typing 'CONFIRM LIVE')
python main.py --mode live --strategy supertrend --maker
```

Available `--strategy` options: `supertrend` (default), `mtf`, `pullback`, `starter`.
Add `--maker` to place passive `PostOnly` limit orders at best bid/ask (`2.0 bps` maker fee vs `5.5 bps` taker) with automatic `MARKET` fallback on protective `reduce_only` exits.

### Live Telemetry & Daily Digest
Inspect live equity, uptime, fills, risk rejections, and implementation shortfall from `data_store/trades.db` at any time:
```bash
python scripts/daily_digest.py --hours 24
# Push to configured Discord/Telegram webhook:
python scripts/daily_digest.py --hours 24 --send-webhook
```

---

## Disclaimer

This software is provided for educational and research purposes. Algorithmic trading involves substantial risk of financial loss. Always validate strategies thoroughly in backtesting and paper/testnet environments before deploying live capital.
