# Scripts Directory Index

To preserve 100% backward compatibility with active supervisors, scheduled tasks, and CLI shortcuts, all scripts remain directly runnable from `scripts/<name>`. They fall into three clear tiers:

## 1. Live Production Operations (`ops`)
- `run_overnight.ps1` — 24/7 Windows PowerShell supervisor (sleep prevention, interactive `CONFIRM LIVE` once, auto-restart on crash).
- `dashboard.py` — Read-only institutional Rich terminal cockpit (backed by `ui/data_loader.py` and `ui/cockpit.py`).
- `panic_flatten.py` — Emergency CLI kill switch cancelling all orders and flattening open positions.
- `restore_sls.py` — Audits open positions and restores missing server-side ATR stop-losses.
- `verify_connections.py` — Pre-flight connectivity & safety-gate check for Bybit and IBKR.
- `verify_l2.py` — Verifies live Bybit L2 `orderbook.50` + `publicTrade` WebSocket feeds.
- `daily_digest.py` — Generates an on-demand 24h execution & PnL telemetry report from `StateDB`.

## 2. Data Capture & Autonomous Model Maintenance
- `record_l2.py` — Streams and persists partitioned Parquet L2 snapshots (`orderbook.50`) and trade ticks (`publicTrade`).
- `sync_data.py` — Backfills historical OHLCV candles into `data_store/parquet/`.
- `sync_derivatives_history.py` — Backfills 1 year of hourly Bybit Open Interest + 8h Funding Rates into `data_store/parquet/derivatives/`.
- `auto_retrain_meta_labeler.py` — Purged K-Fold Walk-Forward Auto-Retrainer (`Shadow -> Promote`) for `config/meta_labeler_weights.json`.
- `auto_rebalance_universe.py` — Screens and rotates the active watchlist universe based on rolling walk-forward performance.
- `train_meta_labeler.py` — Initial OOS trainer for `MetaLabelerModel`.

## 3. Quantitative Research & 1-Year Benchmarks
- `benchmark_stage1_1year.py` — 1-Year 23-pair benchmark for Stage 1 (Vol-Target Risk Parity + Quarter-Kelly).
- `benchmark_stage2_1year.py` — 1-Year 23-pair benchmark for Stage 2 (Pod B Beta-Neutral Cross-Sectional Stat-Arb).
- `compare_slots_1year.py` — 1-Year shared-capital slot & leverage sweep (3 slots vs 5 slots).
- `compare_portfolio_1year.py`, `backtest_1year.py`, `backtest_all_strategies_1year.py`, `backtest_institutional.py` — Strategy & institutional module backtests.
- `screen_1year_universe.py`, `screen_1year_wave2.py`, `screen_ibkr_equities_1year.py`, `screen_bybit_universe.py`, `screen_more_bybit.py`, `screen_supertrend_25.py` — Historical universe screeners.
