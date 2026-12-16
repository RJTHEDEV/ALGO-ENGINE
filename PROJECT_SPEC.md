# PROJECT_SPEC.md — Algorithmic Trading Engine

## 1. Overview

This repository is a modular Python 3.11+ algorithmic trading engine supporting:
- **Equities & Futures** via Interactive Brokers (`ib_async`)
- **Crypto Spot & Linear Perpetuals** via Bybit (`pybit`)

The codebase enforces strict separation of concerns between market data, strategy research, risk gating, backtesting, and live/paper execution.

---

## 2. Non-Negotiable Architectural Rules

### Rule 1: Zero Hardcoded Secrets, Account IDs, or Ports
- **Never** hardcode API keys, API secrets, account IDs, hostnames, or broker ports anywhere in source code, tests, or committed config files.
- All environment-specific configuration and credentials **must** be loaded from `.env` (or process environment variables) via `config.settings.Settings` (`pydantic-settings`).
- `.env` is strictly gitignored. Only `config/.env.example` with safe placeholder values is committed.

### Rule 2: Paper Trading by Default (Strict Live Gate)
- The system **must** default to paper trading / testnet:
  - **Interactive Brokers**: Paper ports `7497` (TWS Paper) or `4002` (IB Gateway Paper).
  - **Bybit**: `testnet=True`.
- Live trading is **blocked by default** and requires **both**:
  1. `LIVE_TRADING=true`
  2. `LIVE_TRADING_CONFIRMED=true`
- Even when `LIVE_TRADING=true`, if `LIVE_TRADING_CONFIRMED` is not explicitly `true`, configuration validation fails closed.
- Attempting to configure live IBKR ports (`7496` or `4001`) or `BYBIT_TESTNET=false` without both live flags raises a validation error at startup.

### Rule 3: Strategy-Broker Decoupling
- Strategy modules (`strategy/`) **must never** import from `brokers/` or `execution/`.
- All broker interactions go through the unified `BaseBroker` (`BrokerAdapter`) abstract interface in `brokers/base.py`.
- Strategies consume standardized `Bar` / OHLCV DataFrames and `Position` snapshots from `core/models.py` and emit pure `Signal` objects.

### Rule 4: UTC Timestamps & Standardized OHLCV Schema
- Every timestamp across the engine **must** be timezone-aware **UTC**:
  - Python objects: `datetime` with `tzinfo=timezone.utc`.
  - Pandas series/indexes: `datetime64[ns, UTC]`.
- Naive timestamps are rejected or explicitly coerced to UTC at system boundaries (`core.models.ensure_utc`).
- All OHLCV DataFrames across equities, futures, crypto spot, and crypto perps conform to one canonical schema (`core.models.OHLCV_COLUMNS`):
  - `timestamp` (`datetime64[ns, UTC]`)
  - `open` (`float64`)
  - `high` (`float64`)
  - `low` (`float64`)
  - `close` (`float64`)
  - `volume` (`float64`)

### Rule 5: Mandatory RiskManager Gate
- **No order may reach any broker adapter without passing through `RiskManager.evaluate(...)`**.
- The `RiskManager` enforces:
  1. **Position sizing** (risk-per-trade and max notional caps).
  2. **Max daily drawdown kill switch** (halts new entries when daily drawdown exceeds threshold).
  3. **Duplicate order guard** (blocks duplicate client order IDs and rapid-fire identical orders within a configurable cooldown window).
  4. **Exposure & open-position limits**.
- Both `BacktestEngine` and `LiveRunner` route orders through `RiskManager`.

---

## 3. Directory Layout

```text
Algo-engine/
├── PROJECT_SPEC.md          # Architectural contract & non-negotiable rules
├── requirements.txt         # Python 3.11+ dependencies
├── .gitignore               # Ignores .env, *.db, *.parquet, caches, venvs
├── config/
│   ├── .env.example         # Safe template (copy to project root as .env)
│   └── settings.py          # pydantic-settings configuration & safety validators
├── core/
│   └── models.py            # AssetType, Bar, Signal, OrderRequest, Position, UTC/OHLCV helpers
├── brokers/
│   ├── base.py              # Abstract BaseBroker / BrokerAdapter interface
│   ├── ibkr.py              # Interactive Brokers adapter (ib_async)
│   └── bybit.py             # Bybit Spot & Linear Perps adapter (pybit)
├── data/
│   ├── storage.py           # Parquet OHLCV store & SQLite metadata helper
│   ├── historical.py        # Broker-agnostic historical bar fetcher
│   └── streams.py           # Live bar stream manager
├── strategy/
│   ├── base.py              # Abstract BaseStrategy
│   └── mtf_trend_breakout.py# Multi-timeframe trend/breakout reference strategy
├── risk/
│   └── manager.py           # RiskManager (sizing, daily drawdown kill switch, duplicate guard)
├── backtest/
│   └── engine.py            # Event-driven simulator (fees, slippage, tick/step rounding)
├── execution/
│   ├── trade_logger.py      # Async SQLite logger for orders, fills, and heartbeats
│   └── runner.py            # Live/paper runner with broker reconciliation loop
└── tests/                   # Pytest unit & async integration test suite
```

---

## 4. Quick Start

1. Create a Python 3.11+ virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   pip install -r requirements.txt
   ```
2. Copy `config/.env.example` to `.env` in the project root and populate your **paper/testnet** credentials.
3. Run the test suite:
   ```bash
   pytest -q
   ```
