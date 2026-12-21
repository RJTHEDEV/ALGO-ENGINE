# Algo-Engine

An institutional-grade **Python 3.11+** multi-broker algorithmic trading engine for **Crypto Spot & Linear Perpetuals** (Bybit V5 via `pybit`) and **Equities & Futures** (Interactive Brokers TWS / IB Gateway via `ib_async`).

Engineered for **all-weather survival and compounding across bull, bear, and choppy markets** with strict broker-strategy decoupling, real-time 50-level L2 order-book microstructure (`orjson` + sharded WebSockets + Multi-Level OFI + Hawkes cascade intensity), cross-venue fair-value & whale positioning feeds (Binance, Coinbase, Hyperliquid, Deribit DVOL, DefiLlama stablecoin liquidity), Student-$t$ Hidden Markov Model (HMM) regime filtering, Discounted Thompson Sampling + Shadow Arena pod competition, an LLVM-compiled `Numba` 3-year portfolio & Monte Carlo research engine (`~3,500x` faster than Python loops), a mandatory pre-trade `RiskManager` gate, a 4-tab live Rich terminal cockpit, and interactive Telegram mobile remote control.

---

## Table of Contents

1. [System Architecture & Execution Pipeline](#1-system-architecture--execution-pipeline)
2. [Five Non-Negotiable Safety Invariants](#2-five-non-negotiable-safety-invariants)
3. [Multi-Layer Alpha, Regime & Shield Stack](#3-multi-layer-alpha-regime--shield-stack)
4. [3-Year Zero-Lookahead Benchmark Summary](#4-3-year-zero-lookahead-benchmark-summary)
5. [Repository Structure](#5-repository-structure)
6. [Installation & `.env` Setup](#6-installation--env-setup)
7. [Functional Usage Guide (CLI, Overnight Supervisor & Backtesting)](#7-functional-usage-guide-cli-overnight-supervisor--backtesting)
8. [Live Terminal Cockpit (`scripts/dashboard.py`)](#8-live-terminal-cockpit-scriptsdashboardpy)
9. [Telegram Mobile Remote Control](#9-telegram-mobile-remote-control)
10. [Registered Strategies & Optional Pods](#10-registered-strategies--optional-pods)
11. [Operations, Data & Emergency Utilities](#11-operations-data--emergency-utilities)
12. [24/7 Docker VPS Deployment](#12-247-docker-vps-deployment)

---

## 1. System Architecture & Execution Pipeline

```mermaid
flowchart LR
    subgraph Feeds["Real-Time Market & Macro Feeds"]
        BY["Bybit V5 Sharded WS\n(5x L2 orderbook.50 + 2x Kline/Liq + Private WS)"]
        LL["Binance + Coinbase Spot WS\n(Synthetic Fair-Value BBO)"]
        INTEL["Cross-Exchange & Macro Intel\n(Hyperliquid Whale OI, Deribit DVOL,\nETH/BTC 4h, Stablecoin Mints, Bybit Announcements)"]
    end

    subgraph Alpha["Decoupled Strategy & Regime Stack"]
        MP["MultiPod v2 Coordinator\n(Supertrend 3.5/ADX28 + Chandelier/ADX28\n+ ER72 <= 0.355 Exhaustion Gate)"]
        HMM["Student-t HMM Regime &\nThompson Bandit / Shadow Arena"]
        SHIELDS["Pre-Trade Shields\n(Macro FOMC/CPI/NFP, VC Cliff Unlocks,\nCatalyst Veto Guard, Weekend/Funding Trim)"]
    end

    subgraph Exec["Risk & Execution Engine"]
        RANK["1.2s SignalBatchRanker\n(Top-of-Hour Priority Ranking)"]
        RISK["Mandatory RiskManager Gate\n(Vol-Targeted Risk Parity, 3 Slots / 2 Dir,\n5% Soft DD Throttle, 10% Kill Switch)"]
        MAKER["Dynamic BBO PostOnly MakerExecutor\n(Avellaneda-Stoikov Skew, OFI/VPIN/Hawkes\n& Lead-Lag Adverse-Selection Pull)"]
        SLTP["Server-Side SL & 2-Stage Climax TP\n(+1.5R Breakeven, 2x ATR Trail,\n+4.0R 20% & +7.0R 25% Scale-Out)"]
    end

    subgraph Ops["Audit & Operator Cockpits"]
        DB[("SQLite WAL StateDB\n(Restart-Safe KV + Audit Trail)")]
        UI["4-Tab Rich Terminal Cockpit\n(Read-Only, 1s Refresh)"]
        TG["Telegram Mobile Cockpit\n(/status /positions /pause /flatten)"]
    end

    Feeds --> Alpha --> RANK --> RISK --> MAKER --> SLTP
    RISK --> DB
    MAKER --> DB
    SLTP --> DB
    DB --> UI
    Exec <--> TG
```

---

## 2. Five Non-Negotiable Safety Invariants

Continuously enforced by static AST and runtime tests in `tests/test_architecture_invariants.py`:

1. **Zero Hardcoded Secrets:** Every API key, secret, account ID, port, and webhook token loads exclusively from `.env` / environment variables via `pydantic-settings` (`config/settings.py`). `.env`, `data_store/`, and `logs/` are strictly gitignored.
2. **Paper-First Double-Lock Gate:** Defaults strictly to IBKR paper ports (`7497` / `4002`), `BYBIT_TESTNET=true`, and `LIVE_TRADING=false`. Live endpoints are rejected at validation time unless **both** `LIVE_TRADING=true` **and** `LIVE_TRADING_CONFIRMED=true` are set in `.env`, **plus** an interactive `CONFIRM LIVE` prompt at CLI startup.
3. **Strict Strategy Decoupling:** `strategy/` has **zero** imports from `brokers/`, `execution/`, or `ui/`. Strategies operate purely on canonical `Bar`, `Instrument`, and `MicrostructureState` domain models, so the exact same strategy code executes identically in backtest, paper, Shadow Arena, and live trading.
4. **Canonical UTC Timestamps:** Every timestamp across klines, L2 books, SQLite audit logs, and Parquet partitions is strictly timezone-aware UTC (`datetime` / `datetime64[ns, UTC]`).
5. **Mandatory `RiskManager` Gate & Read-Only UI:** Every `OrderRequest` (entries, exits, partial TPs, and hedges) passes through `RiskManager` before reaching a broker adapter, and `ui/` + `scripts/dashboard.py` are strictly read-only consumers of `StateDB`.

---

## 3. Multi-Layer Alpha, Regime & Shield Stack

### Primary Alpha Engine (`multipod` — Default)
- **Dual Trend Pods (`1h` entry / `4h` trend):** Pairs `SupertrendADX(mult=3.5, ADX>=28)` with `ChandelierTrend(22, 3.0x ATR, 4h ADX>=28)` inside `MultiPodStrategy`.
- **72-Hour Vertical Exhaustion Gate (`ER72 <= 0.355`):** `HurstUniverseRotator` computes Kaufman's 3-day Efficiency Ratio and benches late vertical chase entries (`ER72 > 0.355`) while prioritizing coiled breakout setups (`Coiled`) and persistent trend leaders (`Lead`).
- **2-Stage Climax Partial Take-Profit + Monotonic Trailing Stop:** Banks a `20%` profit slice via reduce-only maker order at `+4.0R` and a second `25%` parabolic climax slice at `+7.0R` (with small-account `min_qty` and `$5.00` runner-notional safety), locks server-side SL to fee-buffered breakeven at `+1.5R`, and ratchets server-side SL strictly monotonically at `2.0x ATR`.

### Online Regime & Adaptive Capital Allocation
- **Heavy-Tailed Student-$t$ HMM (`strategy/hmm_regime.py`):** Online Bayesian filter ($\nu = 4.0$) outputting real-time posterior probabilities across `TREND`, `CHOP`, and `CASCADE` states alongside state velocity and Shannon entropy.
- **ETH/BTC 4h Alt-Season Filter & Cross-Market Breadth:** Automatically scales altcoin `LONG` sizing by `0.50x` during `BTC_DOMINANCE` (`ETH/BTC < 4h EMA50 * 0.998`) while keeping `SHORT` signals at full conviction during bear breakdowns.
- **Shadow Arena & Discounted Thompson Sampling (`execution/shadow_arena.py`, `execution/bandit_allocator.py`):** Runs 4 virtual `$1,000` challenger pods (`chandelier_trend`, `supertrend_ensemble`, `liq_exhaustion_sniper`, and information-driven `supertrend_adx_volcloc`) in parallel on live bars—warm-seeded over the trailing 36 hours on cold start, persisted to SQLite across restarts, and combined with real live closed trades via Discounted Thompson Sampling ($\gamma = 0.97$, `[0.65x, 1.30x]` bounded multiplier).

### Real-Time Microstructure & Cross-Exchange Shields
- **50-Level L2 Order Book, Multi-Level OFI & Hawkes Cascade Detector (`data/streams.py`, `data/ofi_hawkes.py`):** Tracks 5-level Order Flow Imbalance (`OFI`), VPIN order-flow toxicity, Stoikov micro-price edge, and self-exciting Hawkes liquidation cascade intensity across 5 balanced L2 WebSocket shards.
- **Dynamic BBO `PostOnly` Maker Executor (`execution/maker_executor.py`):** Quotes passively to capture `2.0 bps` maker fees (vs `5.5 bps` taker), amends quotes within `12 bps`, and aborts/pulls orders pre-fill (`$0` fee cost) on:
  - `TOXICITY_PULL` (`VPIN toxicity >= 0.75`)
  - `LEAD_LAG_PULL` (`Binance + Coinbase` Synthetic Fair-Value BBO diverging `>= 8.0 bps` against quote)
  - `HAWKES_CASCADE_PULL` (`Hawkes intensity >= 2.5`) & `OFI_ADVERSE_PULL` (`adverse OFI >= 0.70`)
- **Cross-Venue Whale, Macro & Token-Unlock Shields:**
  - **Hyperliquid On-Chain Whale OI + Bybit Spot-vs-Perp Basis (`data/alt_venue_intel.py`):** Trims leveraged retail perp-froth entries (`0.65x` when perp basis `>= +18 bps` on thin spot share) and boosts genuine spot-led accumulation (`1.10x`).
  - **Deribit Implied Volatility (`DVOL` + 25d Put Skew) & DefiLlama `USDT+USDC` 7d Mint/Burn Fuel.**
  - **Session & Funding Micro-Timing (`strategy/session_timing.py`):** 3-year-validated `0.85x` weekend thin-liquidity sizing trim + 20-minute pre-8h-funding adverse pin guard.
  - **VC Cliff Token Unlock Shield (`risk/token_unlock_shield.py`, `config/token_unlocks.yaml`):** Asymmetric `LONG`-only veto around `>= 1.5%` circulating-supply unlock cliffs (`SHORT` breakdowns remain enabled).
  - **Macro Event Shield (`FOMC / CPI / NFP`) & Catalyst Veto Guard (`risk/catalyst_guard.py`):** Tightens profitable open stops to breakeven before scheduled macro releases and polls public exchange announcements (deterministic delisting/exploit/depeg/halt engine + optional `gemini-3.5-flash-lite` structured-output classifier).

---

## 4. 3-Year Zero-Lookahead Benchmark Summary

Validated via the LLVM-compiled `Numba` causal portfolio engine (`backtest/fast_jit.py`, `scripts/screen_50_pairs_3year.py`) over **3 full years (`2023-12` to `2026-12`)** including maker/taker stop fees, slippage, `3` max open slots, `2` max same-direction slots, `3.0x` max gross leverage, and 5,000-path Stationary Block-Bootstrap Monte Carlo:

| Configuration | Year 1 (`2024`) | Year 2 (`2025` Chop) | Year 3 (`2026`) | Full 3Y Return | MaxDD | MC95 Tail DD | Sharpe | Profit Factor |
|---|---|---|---|---|---|---|---|---|
| Mature 24-Pair Baseline (`MultiPod v2` + Champion Rules) | — | — | — | `+405.1%` | `33.2%` | `44.5%` | `1.55` | `1.240` |
| 33-Pair Watchlist (`MultiPod v2` + Champion Rules) | `+99.8%` | `+12.4%` | `+129.3%` | `+414.8%` | `21.8%` | `38.9%` | `1.58` | `1.232` |
| **Active 40-Pair Slot-Accretive Watchlist (`0.75` Slot Cap)** | `+140.7%` | `+33.1%` | `+654.5%` | `+2,317.0%` | **`25.7%`** | **`32.7%`** | `2.40` | **`1.656`** |
| **Active 40-Pair Slot-Accretive Watchlist (`0.90` Slot Cap — Default)** | — | — | — | **`+2,869.4%`** | `28.0%` | `34.9%` | **`2.48`** | `1.587` |

*(By comparison, equal-weight buy-and-hold across the underlying altcoin universe suffered `-28.7%` 3-year return with `-79.7%` max drawdown over the same window.)*

---

## 5. Repository Structure

```text
Algo-engine/
├── main.py                          # CLI entrypoint (--mode backtest | paper | live)
├── PROJECT_SPEC.md                  # Architecture specification & non-negotiable invariants
├── Dockerfile                       # 24/7 container image (python:3.11-slim)
├── docker-compose.yml               # Unattended Linux VPS deployment
├── requirements.txt                 # Python 3.11+ dependencies
├── config/
│   ├── .env.example                 # Safe environment variable template (copy to .env)
│   ├── settings.py                  # Typed pydantic-settings loader & live safety validators
│   ├── watchlist.yaml               # Active 40-pair 3Y-validated Bybit watchlist (+ staged IBKR assets)
│   ├── strategies.yaml              # Strategy hyperparameters (decoupled from engine code)
│   ├── token_unlocks.yaml           # VC cliff unlock calendar (asymmetric LONG-only veto)
│   ├── conformal_sizer.json         # Trained Split-Conformal LightGBM quantile artifacts
│   └── evolution_manifest.json      # Latest nightly walk-forward Deflated-Sharpe tournament report
├── core/
│   └── models.py                    # Canonical Bar, Instrument, Signal, OrderRequest/Result, Position, L2 & Microstructure models
├── brokers/
│   ├── base.py                      # Abstract async BaseBroker interface
│   ├── bybit_adapter.py             # Bybit V5 Spot/Perps: 5x L2 WS shards, 2x Kline/Liq shards, private WS, amend_order & server SL
│   └── ibkr_adapter.py              # Interactive Brokers (ib_async) Equities & Futures adapter
├── data/
│   ├── store.py                     # Partitioned Parquet store for OHLCV bars, L2 snapshots & trade ticks
│   ├── streams.py                   # LocalOrderBook (CRC32 + gap resync) & MicrostructureTracker (OBI, CVD, VPIN, Toxicity)
│   ├── ofi_hawkes.py                # Multi-Level Order Flow Imbalance (OFI) & Hawkes liquidation cascade intensity
│   ├── volume_bars.py               # Adaptive Dollar-Volume Clock bar sampler
│   ├── lead_lag.py                  # Binance + Coinbase Spot WebSocket Synthetic Fair-Value engine (with 1000* contract scaling)
│   ├── cross_exchange_intel.py      # Coinbase BTC premium, ETH/BTC 4h regime, Deribit DVOL/skew, USDC peg & Fear/Greed
│   ├── alt_venue_intel.py           # Per-altcoin Bybit Spot-vs-Perp basis, Hyperliquid whale OI & Binance funding consensus
│   ├── stablecoin_liquidity.py      # DefiLlama USDT+USDC 7d/30d mint/burn liquidity tracker
│   └── dvol.py / sentiment.py       # Deribit DVOL volatility client & Bybit OI/funding sentiment client
├── strategy/
│   ├── registry.py                  # Plugin strategy registry (@register_strategy)
│   ├── multi_pod.py                 # MultiPodStrategy & ADXGatedStrategy coordinator
│   ├── universe_rotator.py          # Multi-Scale Hurst exponent ranker & ER72 <= 0.355 exhaustion gate
│   ├── hmm_regime.py                # Online Student-t Hidden Markov Model regime filter
│   ├── regime_allocator.py          # Universe-wide regime classifier (TREND / CHOP / CASCADE)
│   ├── session_timing.py            # 0.85x Weekend Thin-Liquidity trim & 8h pre-funding pin guard
│   ├── volume_clock_pod.py          # Dollar-volume clock strategy adapter
│   ├── dispersion_carry.py          # 1L/1S Market-Neutral 7d Relative-Strength Dispersion & Funding Carry pod
│   ├── conformal_sizer.py           # Split-Conformal LightGBM uncertainty interval meta-sizer
│   └── crypto_algos.py / ...        # SupertrendADX, ChandelierTrend, LiquidationExhaustion, L2MakerScalper, MTF, etc.
├── risk/
│   ├── manager.py                   # Mandatory RiskManager gate (vol-parity, Kelly, slots, direction cap, correlation, DD throttle, kill switch)
│   ├── sizing_pipeline.py           # Composable pre-trade sizing multiplier pipeline
│   ├── catalyst_guard.py            # Public announcement black-swan guard (deterministic + Gemini Interactions structured output)
│   ├── token_unlock_shield.py       # VC cliff supply-dilution shield
│   ├── liquidation_clusters.py      # Leverage liquidation pocket telemetry (25x/50x clusters)
│   ├── alpha_decay.py               # Page-Hinkley CUSUM per-symbol alpha-decay throttle
│   ├── macro_shield.py              # FOMC / CPI / NFP macro event blackout & breakeven SL lock
│   └── beta_hedge.py                # Optional BTCUSDT tail-stress crash beta hedger
├── execution/
│   ├── runner.py                    # Multi-broker async LiveRunner, 5s reconciliation, warm-seed & heartbeat persistence
│   ├── maker_executor.py            # Avellaneda-Stoikov BBO-pegged PostOnly maker engine & adverse-selection pull shield
│   ├── trailing_stop.py             # Monotonic +1.5R breakeven & 2.0x ATR server-side trailing SL manager
│   ├── partial_tp.py                # +4.0R 20% climax partial take-profit manager
│   ├── shadow_arena.py              # Parallel virtual challenger arena with 36h cold-start warm replay & SQLite persistence
│   ├── bandit_allocator.py          # Discounted Thompson Sampling multi-armed bandit capital allocator
│   ├── batch_ranker.py              # 1.2s top-of-hour signal micro-batch priority ranker
│   ├── state_db.py                  # Async SQLite (WAL) audit log & KV runtime state store
│   └── telegram_control.py          # Interactive Telegram mobile trading cockpit
├── backtest/
│   ├── fast_jit.py                  # Numba @njit 3-year multi-pair simulator, Block-Bootstrap Monte Carlo & Deflated Sharpe Ratio
│   ├── evolution_tournament.py      # Walk-forward Deflated-Sharpe parameter tournament engine
│   ├── engine.py / portfolio.py     # Event-driven single-asset, L2 tick-replay & shared-equity portfolio simulators
│   └── walk_forward.py              # Rolling/anchored OOS walk-forward validator
├── ui/
│   ├── cockpit.py                   # 4-Tab Rich terminal layout builder ([1] Overview [2] Watchlist [3] Orders [4] Intel & Pods)
│   └── data_loader.py               # Strictly read-only StateDB + cached exchange snapshot loader
├── scripts/                         # Launchers, dashboard, 3Y validators, universe screeners & emergency utilities
└── tests/                           # 170-test pytest suite (unit, async execution, Numba parity & AST architecture invariants)
```

---

## 6. Installation & `.env` Setup

### Prerequisites
- **Python 3.11+** (`uv` recommended, or standard `venv` + `pip`)
- **Bybit Unified Trading Account** (Testnet API keys for paper mode, or Mainnet Read-Write Trade API keys with IP restriction and **No Withdrawal** permissions for live mode)
- *(Optional)* **IBKR TWS or IB Gateway** running locally if trading equities/futures (`7497`/`4002` paper, `7496`/`4001` live)

### 1. Create Virtual Environment & Install Dependencies
```powershell
# Option A: Using uv (fast)
uv venv .venv --python 3.11
uv pip install -r requirements.txt

# Option B: Standard Python venv
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure `.env`
Copy `config/.env.example` to `.env` in the repository root:
```powershell
Copy-Item config\.env.example .env
```

Key `.env` variables (see `config/.env.example` for the full list):

| Variable | Default | Purpose |
|---|---|---|
| `LIVE_TRADING` | `false` | Master live switch (keep `false` for paper/testnet) |
| `LIVE_TRADING_CONFIRMED` | `false` | Second required confirmation flag for live capital |
| `BYBIT_TESTNET` | `true` | `true` = Bybit Testnet; `false` = Bybit Mainnet (requires both live flags) |
| `BYBIT_API_KEY` / `BYBIT_API_SECRET` | `""` | Bybit V5 Unified Trading API credentials |
| `RISK_MAX_OPEN_POSITIONS` | `3` | Max concurrent open positions across the 40-pair watchlist |
| `RISK_MAX_SAME_DIRECTION_POSITIONS` | `2` | Max concurrent `LONG` or `SHORT` positions (prevents altcoin beta wipeouts) |
| `RISK_MAX_RISK_PER_TRADE_PCT` | `0.03` | Base stop-loss dollar risk per trade (`3.0%` of live equity, auto-scaled by vol & shields) |
| `RISK_MAX_POSITION_EQUITY_PCT` | `0.90` | Max notional per slot as a fraction of live equity (`90%` auto-compounding within `3.0x` portfolio cap) |
| `RISK_MAX_PORTFOLIO_LEVERAGE` | `3.0` | Hard portfolio gross leverage ceiling (`3.0x`) |
| `RISK_SOFT_DRAWDOWN_THROTTLE_PCT` | `0.05` | Peak-to-trough drawdown (`5%`) where sizing automatically halves (`0.50x`) |
| `RISK_MAX_DAILY_DRAWDOWN_PCT` | `0.10` | Hard daily loss kill switch (`10%`) — cancels open orders, flattens, and halts entries |
| `TRAILING_STOP_ENABLED` | `true` | Server-side `+1.5R` breakeven lock + `2.0x ATR` monotonic trailing stop |
| `PARTIAL_TP_ENABLED` | `true` | 2-stage climax profit scale-out (`+4.0R` `20%` + `+7.0R` `25%` via reduce-only maker orders) |
| `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID` | `""` | Enables mobile notifications & two-way Telegram remote control |
| `GEMINI_API_KEY` | `""` | *(Optional)* Upgrades `CatalystGuard` from deterministic keyword rules to `gemini-3.5-flash-lite` |

### 3. Verify Installation & Architecture Invariants
```powershell
.\.venv\Scripts\pytest.exe -q
```

---

## 7. Functional Usage Guide (CLI, Overnight Supervisor & Backtesting)

### A. 24/7 Supervised Live / Paper Trading on Windows (Recommended)
`scripts/run_overnight.ps1` prevents Windows from sleeping (`SetThreadExecutionState`), prompts once for `CONFIRM LIVE`, runs `MultiPod v2` + Dynamic BBO Maker + L2 Shields across all 40 pairs, and automatically supervises/restarts the process on unexpected network crashes:

```powershell
# Default 24/7 Live Mode (MultiPod v2 + Dynamic BBO PostOnly Maker + All Shields)
.\scripts\run_overnight.ps1

# Supervised Paper / Bybit Testnet Mode
.\scripts\run_overnight.ps1 -Mode paper

# Override primary strategy or disable auto-restart
.\scripts\run_overnight.ps1 -Strategy volclock -NoAutoRestart
```

### B. Direct CLI Execution (`main.py`)
```powershell
# Paper / Testnet trading
.\.venv\Scripts\python.exe main.py --mode paper

# Live trading (prompts interactively for 'CONFIRM LIVE')
.\.venv\Scripts\python.exe main.py --mode live

# Enable optional Market-Neutral 7d RS Dispersion Pod during CHOP regimes
.\.venv\Scripts\python.exe main.py --mode live --dispersion-pod

# Enable optional Split-Conformal LightGBM uncertainty interval sizer
.\.venv\Scripts\python.exe main.py --mode live --conformal-filter

# Submit direct market/taker orders instead of BBO-pegged PostOnly maker orders
.\.venv\Scripts\python.exe main.py --mode paper --taker
```

### C. High-Speed 3-Year Backtesting, Monte Carlo & Universe Screening
```powershell
# Standard single-pair or watchlist event-driven backtest (with optional CSV trade log)
.\.venv\Scripts\python.exe main.py --mode backtest --strategy multipod --symbol SOLUSDT --export-csv trades.csv

# Numba LLVM-JIT 3-Year Portfolio Backtest + 5,000-Path Block-Bootstrap Monte Carlo (~1.5s warm)
.\.venv\Scripts\python.exe scripts\fast_3year_mc.py

# Nightly Walk-Forward Evolution Tournament (Deflated Sharpe Ratio gate -> config/evolution_manifest.json)
.\.venv\Scripts\python.exe scripts\nightly_evolution.py

# Screen Bybit USDT perpetuals for $68+ small-account min-notional & 3Y slot-accretive expansion
.\.venv\Scripts\python.exe scripts\screen_50_pairs_3year.py
```

---

## 8. Live Terminal Cockpit (`scripts/dashboard.py`)

Open a **second terminal window** alongside the trading bot to launch the read-only live Rich cockpit:

```powershell
.\.venv\Scripts\python.exe scripts\dashboard.py
```

### Interactive Keyboard Views & Controls
- **`1` — `[1] Overview`:** Top institutional telemetry bar (`Equity`, `24h %`, `$250` Goal progress bar, `UPL`, `Pos` slots & directional split, `Lev`, `KS` kill-switch meter, `HMM Regime %`, `BTC`, `Breadth`, `DVOL`, `Coinbase Prem`, `ETH/BTC`, `F&G`, `Stablecoin 7d Flow`, `40/40 L2 LIVE`, `OBI`, `OFI`, `Hawkes`, `Toxicity`, `Lead-Lag`, `Maker %`, `Amends`, `Pulls`), **Live Open Positions**, **Recent Execution Orders**, **Deduplicated Risk Gate & SL/Drift Events**, **Watchlist Microstructure Matrix**, and **Strategy Scorecard & 24h Equity Sparkline**.
- **`2` — `[2] Watchlist`:** Full 40-pair Watchlist Microstructure Matrix showing `4h ADX` state, exact `FlipΔ` distance to trigger, `RDY LONG/SHORT` vs `WAIT 1h`, live `Spread (bps)`, `OBI`, `Toxicity`, and `8h Funding`.
- **`3` — `[3] Orders`:** Expanded audit trail of fills, cancellations, risk rejections, and protective `SHIELD:` aborts (`SHIELD: TOXICITY_PULL`, `SHIELD: LEAD_LAG_PULL`, `SHIELD: HAWKES_CASCADE_PULL`).
- **`4` — `[4] Intel & Pods`:**
  - **Left Pane:** Live Student-$t$ HMM posterior (`TREND / CHOP / CASC %`, velocity & entropy), L2 `OFI & Hawkes` readings, `ETH/BTC` regime, Coinbase Spot Premium, Deribit `DVOL` & options skew, Hyperliquid Whale OI (`$800M+`), Spot-Led vs Perp-Froth coins, `USDT+USDC` 7d mint/burn fuel, VC Cliff Unlocks, Session & 8h Funding countdown, Macro Event Shield, Catalyst Veto Guard, `Universe Rotator` (`Lead:` / `Coiled:` / `Exhaustion Benched`), and `Nightly Evolution` status.
  - **Right Pane:** Live **Thompson Sampling Bandit & Shadow Arena Pods** leaderboard (`Ret%`, `MaxDD`, `PF`, `Opn/Tr` open vs closed trades, and live `Bandit Wt` multiplier).
- **`R`:** Force immediate refresh | **`Q`:** Quit dashboard cleanly (does not touch the running trading bot).

*(Tip: In **Live Open Positions**, `Liq = SAFE` in green indicates Cross-Margin reports zero active liquidation price because low portfolio leverage is fully covered by account equity; active liquidation prices are color-coded by distance.)*

---

## 9. Telegram Mobile Remote Control

When `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` are set in `.env`, the bot pushes real-time fill receipts, server-side trailing-SL ratchets, closed-trade PnL summaries, and risk alerts, and accepts authenticated commands **only** from your `TELEGRAM_CHAT_ID`:

| Command | Action |
|---|---|
| `/status` | Live equity, UPL, open slot utilization, drawdown meter, regime & interactive inline button menu |
| `/positions` | Open positions with live UPL, SL distance, age, and one-tap **Lock BE / Close 50% / Close 100%** buttons |
| `/radar` | Top watchlist setups ranked by proximity to flip + live L2 OBI & VPIN toxicity |
| `/chart` | Renders & sends a dark-mode 24-hour Equity & Drawdown PNG chart directly to Telegram |
| `/scorecard` | Realized closed-trade win rate, profit factor, average win/loss, and net PnL |
| `/shadow` | Live Shadow Arena pod leaderboard, Thompson Bandit weights & CUSUM alpha-decay status |
| `/alerts all \| fills \| critical` | Adjust mobile push notification verbosity on the fly |
| `/close <SYM>` | Immediately market/maker-close a single open position (e.g., `/close SOL`) |
| `/pause` / `/resume` | Pause new entries while keeping server-side SLs, trailing stops, and exits active |
| `/flatten CONFIRM` | Emergency cancel all working orders and flatten every open position |

---

## 10. Registered Strategies & Optional Pods

Selectable via `--strategy <name>` in `main.py` or `-Strategy <name>` in `scripts/run_overnight.ps1` (hyperparameters configurable in `config/strategies.yaml`):

| CLI Key | Strategy Class | Description |
|---|---|---|
| **`multipod`** *(default)* | `MultiPodStrategy` | **3-Year Champion:** `SupertrendADX(3.5, ADX>=28)` + `ChandelierTrend(ADX>=28)` + `ER72 <= 0.355` exhaustion gate |
| `volclock` | `VolumeClockStrategyAdapter` | Information-driven Adaptive Dollar-Volume Clock (`1.25x` bucket) wrapping `MultiPod v2` (`25.2%` 3Y MaxDD) |
| `supertrend` | `SupertrendADXStrategy` | Multi-timeframe `1h` Supertrend + `4h` Supertrend/ADX directional trend follower |
| `chandelier` | `ChandelierTrendStrategy` | 22-bar ATR Chandelier trailing breakout with `4h` EMA/Supertrend trend alignment |
| `ensemble` | `SupertrendEnsembleStrategy` | Regime-switching `SupertrendADX` (high ADX) + Bollinger/RSI mean-reversion (low ADX) |
| `liq_sniper` | `LiquidationExhaustionStrategy` | Capitulation wick + volume climax + Hawkes liquidation cascade exhaustion reversal pod |
| `scalper` | `L2MakerScalperStrategy` | `5m` Maker-only L2 OBI/CVD + cross-venue lead-lag micro-scalper |
| `microflow` | `MicrostructureFlowStrategy` | Real-time L2 OBI + Cumulative Volume Delta divergence strategy |
| `mtf` | `MTFTrendBreakoutStrategy` | `4h` EMA(10/30) trend filter + `1h` 20-bar Donchian breakout + ATR stop/target |
| `pullback` | `TrendPullbackStrategy` | Higher-timeframe trend pullback to dynamic EMA value zone |
| `starter` | `StarterDonchianATRStrategy` | Clean single-timeframe Donchian channel breakout with ratcheting ATR stop |

---

## 11. Operations, Data & Emergency Utilities

```powershell
# Verify live Bybit L2 orderbook.50, publicTrade & Binance/Coinbase Fair-Value BBO feeds (read-only)
.\.venv\Scripts\python.exe scripts\verify_l2.py SOLUSDT

# Record live downsampled L2 order-book & trade-tape snapshots to Parquet for tick-level replay
.\.venv\Scripts\python.exe scripts\record_l2.py --interval 1.0

# Attach 2.5x ATR server-side protective stop-losses to any manually opened / unprotected positions
.\.venv\Scripts\python.exe scripts\restore_sls.py

# Emergency one-command cancel-all & flatten-all across active brokers
.\.venv\Scripts\python.exe scripts\panic_flatten.py

# Sync historical OHLCV Parquet cache & check for timestamp gaps
.\.venv\Scripts\python.exe scripts\sync_data.py --days 90

# Train Split-Conformal LightGBM sizer (config/conformal_sizer.json)
.\.venv\Scripts\python.exe scripts\train_conformal_sizer.py

# Generate 24h execution quality, markout & PnL digest (optionally push to Discord/Telegram)
.\.venv\Scripts\python.exe scripts\daily_digest.py --hours 24 --send-webhook
```

---

## 12. 24/7 Docker VPS Deployment

For unattended Linux server deployment (`uvloop` enabled automatically on Linux):

```bash
cp config/.env.example .env
# Edit .env with your credentials and risk parameters
docker compose up -d --build
docker compose logs -f
```

---

## Disclaimer

This software is for educational, quantitative research, and personal automation purposes only and does not constitute financial or investment advice. Trading cryptocurrency derivatives, equities, and futures involves substantial risk of loss. Always verify configuration changes against the test suite (`pytest`), 3-year out-of-sample backtests, and paper/testnet accounts before trading live capital.
