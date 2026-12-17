# Algo-Engine

A modular **Python 3.11+** algorithmic trading engine for **Equities & Futures** (Interactive Brokers via `ib_async`) and **Crypto Spot & Linear Perpetuals** (Bybit via `pybit`).

Built with institutional separation of concerns: broker-decoupled strategies, real-time 50-level L2 order book & trade-tape microstructure (`orjson` + `uvloop`), cross-venue Binance lead-lag protection, Dynamic BBO-pegged `PostOnly` maker execution, authenticated private WebSocket execution with 5s reconciliation, a mandatory pre-trade `RiskManager` gate (auto-compounding, directional cap, correlation scaling, equity-curve drawdown throttle, spread/funding guards), dynamic server-side trailing stop-losses, L2/walk-forward/portfolio backtesting, a live Rich terminal dashboard, and 24/7 Docker deployment support.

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
│   └── models.py              # AssetClass, Instrument, Bar, Signal, OrderRequest/Result, Position, L2 OrderBookSnapshot, TradeTick, MicrostructureState, PrivateExecutionEvent
├── brokers/
│   ├── base.py                # Abstract async BaseBroker interface (including amend_order & subscribe_private_executions)
│   ├── ibkr_adapter.py        # Interactive Brokers (ib_async) with contract qualification, minTick rounding & private exec events
│   └── bybit_adapter.py       # Bybit v5 Spot/Perps (pybit + orjson): klines, L2 orderbook.50, publicTrade, amend_order, private WS & server-side SL/TP
├── data/
│   ├── store.py               # Partitioned Parquet store for OHLCV bars, L2 snapshots & trade ticks + gap detector
│   ├── historical.py          # Broker-agnostic historical bar fetcher
│   ├── streams.py             # LiveStreamManager: LocalOrderBook (sequence-gap + CRC32 + REST resync) & MicrostructureTracker (OBI, CVD, VPIN, Toxicity)
│   ├── lead_lag.py            # Cross-venue Binance BBO WebSocket watcher for real-time lead-lag quote pulling
│   └── sentiment.py           # Live Bybit funding-rate & open-interest sentiment client
├── strategy/
│   ├── base.py                # Abstract BaseStrategy (zero imports from brokers/ or execution/)
│   ├── mtf_trend_breakout.py  # Multi-timeframe EMA trend + Donchian breakout + ATR SL/TP
│   ├── starter_momentum.py    # Donchian channel breakout with ratcheting ATR trailing stop
│   ├── crypto_algos.py        # Supertrend+ADX (default), SupertrendEnsemble, TrendPullback, BB/RSI Mean Reversion, Regime-Switching
│   ├── crypto_research.py     # Keltner Squeeze, KAMA+HMA, Ichimoku+VWAP, MACD, Volume Breakout, Chandelier, Triple EMA, Z-Score
│   ├── cross_sectional.py     # Market-neutral cross-sectional relative-strength Long/Short ranker
│   ├── microstructure_flow.py # Regime-aware OBI + CVD divergence + liquidation-cascade exhaustion strategy
│   ├── funding_basis_arb.py   # Delta-neutral spot/perp funding & basis carry strategy with delta-drift rebalancing
│   ├── regime_allocator.py    # Live market regime classifier (TREND / CHOP / CASCADE) & dynamic sleeve weight allocator
│   ├── meta_labeler.py        # Out-of-sample L2-regularized Meta-Labeling chop filter (P(win) gating & conviction sizing)
│   ├── multi_sleeve.py        # Live Multi-Sleeve Coordinator (Trend + Cross-Sectional L/S + Spot/Perp Carry)
│   ├── l2_scalper.py          # 5m Maker-Only L2-confirmed micro-scalper (HTF trend + OBI/CVD + Binance lead-lag)
│   └── adaptive_bandit.py     # Bounded online multi-armed bandit allocator ('controlled free thinking' across sleeves)
├── risk/
│   └── manager.py             # Auto-compounding sizing, 2-per-direction cap, drawdown throttle, correlation scaling, microstructure gate & kill switch
├── backtest/
│   ├── engine.py              # Event-driven no-lookahead bar & L2/tick replay simulator (queue-fill probability, funding accruals & CSV export)
│   ├── walk_forward.py        # Rolling/anchored out-of-sample walk-forward validator
│   └── portfolio.py           # Multi-asset shared-equity portfolio simulator, EnsembleStrategy & correlation scaling
├── execution/
│   ├── state_db.py            # Async SQLite (WAL) audit & restart-safe KV state store
│   ├── maker_executor.py      # Dynamic BBO-pegged PostOnly maker engine (amend_order chase, queue-evap, toxicity & lead-lag pull)
│   ├── trailing_stop.py       # Strictly monotonic server-side trailing SL & +1.5R breakeven ratchet manager
│   ├── runner.py              # Multi-broker LiveRunner: private WS execs, 5s reconciliation, feed-stale pause, watchdog, external heartbeat & digest
│   ├── telegram_control.py    # Interactive Telegram remote control (/status, /positions, /pause, /resume, /flatten CONFIRM)
│   └── telemetry.py           # Implementation shortfall, latency percentiles (p50/p95/p99), maker-fill ratio & 1s/5s/30s markouts
├── scripts/
│   ├── run_overnight.ps1      # Windows overnight launcher with sleep prevention (defaults to live + supertrend + maker)
│   ├── dashboard.py           # Live Rich dashboard (L2/OBI/Tox/LL, Regime, Maker latency, SL/Liq, closed scorecard, BTC macro & SL/drift feed)
│   ├── verify_l2.py           # Live read-only Bybit L2 orderbook.50, trade tape & Binance lead-lag smoke test
│   ├── record_l2.py           # Lightweight background L2 order book & trade tape Parquet recorder for tick replay
│   ├── restore_sls.py         # One-shot safety utility to attach 2.5x ATR server-side SLs to any unprotected positions
│   ├── backtest_institutional.py # Benchmark suite for L2 replay, real 60d funding carry, RegimeAllocator & drawdown throttle
│   ├── train_meta_labeler.py  # Walk-forward 60/40 OOS trainer for config/meta_labeler_weights.json
│   ├── auto_rebalance_universe.py # Weekly walk-forward universe rebalancer (KEEP / PROMOTE / BENCH + IBKR multi-asset)
│   ├── sync_data.py           # Incremental Parquet sync & gap health table
│   ├── panic_flatten.py       # One-command emergency cancel-all & flatten-all
│   ├── daily_digest.py        # Live SQLite telemetry digest (optional Discord/Telegram webhook)
│   ├── verify_connections.py  # Paper/testnet connectivity smoke test
│   └── ...                    # Universe screening, 12-strategy benchmark, portfolio & leverage sweep scripts
└── tests/                     # 93-test pytest suite (unit + async integration + decoupling AST audit)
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

# Paper trading (IBKR Paper 7497/4002 & Bybit Testnet; Dynamic BBO Maker + L2 + Lead-Lag ON by default)
.\.venv\Scripts\python.exe main.py --mode paper

# Live trading (requires LIVE_TRADING=true & LIVE_TRADING_CONFIRMED=true in .env + typing 'CONFIRM LIVE')
.\.venv\Scripts\python.exe main.py --mode live

# Windows overnight launcher (prevents Windows sleep while running)
.\scripts\run_overnight.ps1
```

Available `--strategy` options: `supertrend` (default, `1h/4h` `SupertrendADX`), `ensemble` (`SupertrendADX` + `BBMeanReversion`), `microflow` (L2 OBI/CVD order flow), `mtf`, `pullback`, `starter`.
Dynamic BBO-pegged `PostOnly` maker execution (`2.0 bps` maker vs `5.5 bps` taker), 50-level L2 order books, and the Binance cross-venue lead-lag guard are **enabled by default** (pass `--taker` to submit direct market orders).

### Institutional Execution & Risk Protection Features
- **Dynamic BBO-Pegged Maker + Lead-Lag Shield:** Amends resting `PostOnly` quotes in-place within `12 bps` of anchor price, and pulls quotes immediately on queue evaporation, VPIN toxicity (`>= 0.75`), or Binance cross-venue lead-lag shocks (`>= 8 bps`).
- **L2 Sequence-Gap Protection:** Strict `update_id` / CRC32 validation pauses new entries on feed gaps and auto-resyncs via REST snapshot.
- **Server-Side Trailing SL Ratchet:** Automatically moves Bybit server-side stop-losses to breakeven (+0.10% fee buffer) at `+1.5R` and trails at `2.0x ATR` thereafter — strictly monotonic (never widens), and preserved across restarts (`orderFilter="Order"`).
- **Equity-Curve Drawdown Throttle & Directional Cap:** Halves sizing (`50%`) at `8%` peak-to-trough drawdown (before the `-10%` hard daily kill switch), caps same-direction positions at `2` of `3` slots, scales correlated entries (`corr >= 0.75`) by `50%`, and blocks entries when spread > `25 bps` or adverse 8h funding > `0.05%`.
- **Real-Time Private WS + 5s Reconciliation & Remote Mobile Control:** Sub-second fill/position updates via authenticated private WebSocket, 5s REST drift checks, optional `HEARTBEAT_PING_URL` (Healthchecks.io), and interactive Telegram commands (`/status`, `/positions`, `/pause`, `/resume`, `/flatten CONFIRM`) locked to your `TELEGRAM_CHAT_ID`.

### Monitoring, Data & Emergency Controls
```powershell
# Live auto-refreshing Rich terminal dashboard (run in a second terminal)
.\.venv\Scripts\python.exe scripts\dashboard.py

# Live read-only L2 orderbook.50, trade tape & Binance lead-lag verification
.\.venv\Scripts\python.exe scripts\verify_l2.py SOLUSDT

# Restore 2.5x ATR server-side stop-losses on any unprotected open positions
.\.venv\Scripts\python.exe scripts\restore_sls.py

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
