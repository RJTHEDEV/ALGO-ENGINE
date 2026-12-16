# Algo-Engine

A modular **Python 3.11+** algorithmic trading engine for **Equities & Futures** (Interactive Brokers via `ib_async`) and **Crypto Spot & Linear Perpetuals** (Bybit via `pybit`).

Built with institutional separation of concerns: broker-decoupled strategies, UTC-only market data, a mandatory pre-trade `RiskManager` gate with percentage auto-compounding, live correlation & equity-curve drawdown throttling, pre-trade spread & funding microstructure checks, dynamic server-side trailing stop-losses, passive `PostOnly` maker execution, walk-forward & multi-asset portfolio backtesting, a live Rich terminal dashboard, external dead-man's-switch heartbeat monitoring, and 24/7 Docker deployment support.

---

## Core Architectural Rules

1. **Zero Hardcoded Secrets** — All API keys, account IDs, ports, and webhook URLs load exclusively from `.env` via `pydantic-settings` (`config/settings.py`). `.env`, `data_store/`, and `logs/` are strictly gitignored.
2. **Paper-First Safety Gate** — Defaults to IBKR paper ports (`7497` / `4002`) and Bybit `testnet=True`. Live endpoints are blocked unless **both** `LIVE_TRADING=true` and `LIVE_TRADING_CONFIRMED=true` are set in `.env`, plus interactive `CONFIRM LIVE` acknowledgement in `--mode live`.
3. **Strategy / Broker Decoupling** — Modules in `strategy/` never import `brokers/` or `execution/`. All execution flows through the unified async `BaseBroker` interface (`brokers/base.py`).
4. **UTC & Canonical OHLCV** — Every timestamp is timezone-aware UTC (`datetime` / pandas `datetime64[ns, UTC]`), and all asset classes share one canonical OHLCV schema.
5. **Mandatory Institutional Risk Gate** — Every `OrderRequest` must pass through `RiskManager` (stop-based position sizing, equity-percentage auto-compounding, soft peak-to-trough drawdown throttle with hysteresis, 48h rolling correlation scaling, optional directional cap, pre-trade spread & 8h funding-rate microstructure gate, per-symbol notional & portfolio leverage caps, daily loss kill switch with auto-cancel/flatten, and same-bar idempotency).

---

## Project Layout

```text
Algo-engine/
├── main.py                    # CLI entrypoint (--mode backtest | paper | live)
├── PROJECT_SPEC.md            # Architectural specification & safety invariants
├── Dockerfile                 # 24/7 container image (python:3.11-slim)
├── docker-compose.yml         # Unattended VPS deployment (restart: unless-stopped)
├── requirements.txt           # Python 3.11+ dependencies
├── config/
│   ├── .env.example           # Safe environment template (copy to project root as .env)
│   ├── settings.py            # Typed pydantic-settings loader & paper/live validators
│   ├── logging_setup.py       # Console + 10MB x 5 rotating UTF-8 file logger (logs/algo_engine.log)
│   └── watchlist.yaml         # Active 25-pair watchlist, exchange specs & timeframes
├── core/
│   └── models.py              # AssetClass, Instrument (tick/step/multiplier), Bar, Signal, OrderRequest/Result, Position
├── brokers/
│   ├── base.py                # Abstract async BaseBroker interface
│   ├── ibkr_adapter.py        # Interactive Brokers (ib_async) with contract qualification & minTick rounding
│   └── bybit_adapter.py       # Bybit v5 Spot/Perps (pybit): kline pagination, exchange filters, market snapshots & server-side SL/TP
├── data/
│   ├── store.py               # Partitioned Parquet Bar store + gap & timezone mismatch detector
│   ├── historical.py          # Broker-agnostic historical bar fetcher
│   ├── streams.py             # Live WebSocket bar manager with rolling UTC buffers
│   └── sentiment.py           # Live Bybit funding-rate & open-interest sentiment client
├── strategy/
│   ├── base.py                # Abstract BaseStrategy
│   ├── mtf_trend_breakout.py  # Multi-timeframe EMA trend + Donchian breakout + ATR SL/TP
│   ├── starter_momentum.py    # Donchian channel breakout with ratcheting ATR trailing stop
│   ├── crypto_algos.py        # Supertrend+ADX, SupertrendEnsemble (Trend+Range), TrendPullback, BB/RSI Mean Reversion, Regime-Switching
│   ├── crypto_research.py     # Keltner Squeeze, KAMA+HMA, Ichimoku+VWAP, MACD, Volume Breakout, Chandelier, Triple EMA, Z-Score
│   └── cross_sectional.py     # Market-neutral cross-sectional relative-strength Long/Short ranker
├── risk/
│   └── manager.py             # Auto-compounding sizing, drawdown throttle, correlation scaling, microstructure gate & kill switch
├── backtest/
│   ├── engine.py              # Event-driven no-lookahead simulator with per-asset-class friction & CSV export
│   ├── walk_forward.py        # Rolling/anchored out-of-sample walk-forward validator
│   └── portfolio.py           # Multi-asset shared-equity portfolio simulator, EnsembleStrategy & correlation scaling
├── execution/
│   ├── state_db.py            # Async SQLite (WAL) audit & restart-safe KV state store
│   ├── maker_executor.py      # Passive PostOnly limit order executor with timeout cancel & exit market fallback
│   ├── trailing_stop.py       # Strictly monotonic server-side trailing SL & +1.5R breakeven ratchet manager
│   ├── runner.py              # Multi-broker LiveRunner, serialized order lock, 60s reconciliation, watchdog, external heartbeat & digest
│   └── telemetry.py           # Implementation shortfall (live slippage), uptime & risk rejection analyzer
├── scripts/
│   ├── run_overnight.ps1      # Windows overnight launcher with sleep prevention
│   ├── dashboard.py           # Live Rich dashboard (positions, SL/Liq, closed scorecard, BTC macro, kill-switch & throttle status)
│   ├── sync_data.py           # Incremental Parquet sync & gap health table
│   ├── panic_flatten.py       # One-command emergency cancel-all & flatten-all
│   ├── daily_digest.py        # Live SQLite telemetry digest (optional Discord/Telegram webhook)
│   ├── verify_connections.py  # Paper/testnet connectivity smoke test
│   └── ...                    # Universe screening, 12-strategy benchmark, portfolio & leverage sweep scripts
└── tests/                     # 76-test pytest suite (unit + async integration)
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
Copy the template to `.env` in the project root and configure your **paper / testnet** credentials and risk settings (`RISK_MAX_POSITION_EQUITY_PCT` enables automatic percentage compounding with account balance):
```bash
cp config/.env.example .env
```

### 3. Run the Test Suite
```bash
pytest -v
```

---

## CLI & Operations Cheat Sheet

### Trading Runner
```powershell
# Offline backtest against cached Parquet bars
.\.venv\Scripts\python.exe main.py --mode backtest --strategy supertrend

# Paper trading (IBKR Paper 7497/4002 & Bybit Testnet)
.\.venv\Scripts\python.exe main.py --mode paper --strategy supertrend --maker

# Live trading (requires LIVE_TRADING=true & LIVE_TRADING_CONFIRMED=true in .env + typing 'CONFIRM LIVE')
.\.venv\Scripts\python.exe main.py --mode live --strategy supertrend --maker

# Windows overnight launcher (prevents Windows sleep while running)
.\scripts\run_overnight.ps1
```

Available `--strategy` options: `supertrend` (default, `1h/4h` `SupertrendADX`), `ensemble` (`SupertrendADX` trend + `BBMeanReversion` range), `mtf` (`MTFTrendBreakout`), `pullback` (`TrendPullback`), `starter` (`StarterDonchianATR`).
Add `--maker` to place passive `PostOnly` limit orders at best bid/ask (`2.0 bps` maker vs `5.5 bps` taker) with automatic `MARKET` fallback on protective `reduce_only` exits.

### Institutional Risk & Protection Features
- **Server-Side Trailing SL Ratchet:** Automatically moves Bybit server-side stop-losses to breakeven (+0.10% fee buffer) at `+1.5R` and trails at `2.0x ATR` thereafter — strictly monotonic (never widens).
- **Equity-Curve Drawdown Throttle:** Halves position sizing (`50%`) when peak-to-trough drawdown reaches `8%` (before the `-10%` hard daily kill switch) and restores `100%` sizing upon recovery to within `4%` of peak.
- **Live Correlation Scaling & Microstructure Gate:** Scales correlated same-direction entries (`corr >= 0.75`) by `50%` and blocks entries when live bid-ask spread > `35 bps` or adverse 8h perp funding > `0.05%`.
- **External Dead-Man's Switch:** Set `HEARTBEAT_PING_URL` in `.env` (e.g., Healthchecks.io) to receive external alerts if your host or bot ever goes silent.

### Monitoring, Data & Emergency Controls
```powershell
# Live auto-refreshing Rich terminal dashboard (run in a second terminal)
.\.venv\Scripts\python.exe scripts\dashboard.py

# 24-hour performance telemetry & implementation shortfall digest
.\.venv\Scripts\python.exe scripts\daily_digest.py --hours 24 --send-webhook

# Incrementally sync watchlist Parquet bars & run gap health checks
.\.venv\Scripts\python.exe scripts\sync_data.py --days 60

# Emergency panic flatten (cancels all open orders & market-closes all positions)
.\.venv\Scripts\python.exe scripts\panic_flatten.py
```

### 24/7 Docker Deployment (Linux VPS)
```bash
docker compose up -d --build
docker compose logs -f
```

---

## Disclaimer

This software is provided for educational and research purposes. Algorithmic trading involves substantial risk of financial loss. Always validate strategies thoroughly in backtesting and paper/testnet environments before deploying live capital.
