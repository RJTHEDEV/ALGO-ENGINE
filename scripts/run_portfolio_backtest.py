"""Multi-asset portfolio backtest across all 16 watchlist Bybit pairs on one shared $20 account."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backtest.portfolio import EnsembleStrategy, PortfolioBacktestConfig, PortfolioBacktestEngine
from config.settings import Settings
from core.models import standardize_ohlcv_df
from data.store import ParquetBarStore
from execution.runner import load_watchlist
from risk.manager import RiskConfig, RiskManager
from strategy.crypto_algos import SupertrendADXConfig, SupertrendADXStrategy
from strategy.crypto_research import KeltnerSqueezeConfig, KeltnerSqueezeStrategy
from strategy.mtf_trend_breakout import MTFTrendBreakoutConfig, MTFTrendBreakoutStrategy


def _resample_4h(df_1h: pd.DataFrame) -> pd.DataFrame:
    out = (
        df_1h.set_index("timestamp")
        .resample("4h")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna(subset=["open", "high", "low", "close"])
        .reset_index()
    )
    return standardize_ohlcv_df(out)


def main() -> int:
    s = Settings()
    store = ParquetBarStore(s.data_parquet_dir)
    entries = [e for e in load_watchlist(s.watchlist_path) if e.broker == "bybit"]

    instruments = {}
    bars_1h = {}
    bars_4h = {}
    for entry in entries:
        inst = entry.instrument
        df = store.load_dataframe(inst, "1h")
        if not df.empty:
            instruments[inst.symbol] = inst
            bars_1h[inst.symbol] = df
            bars_4h[inst.symbol] = _resample_4h(df)

    print(f"Loaded {len(instruments)} real Bybit pairs (60-day 1h/4h) on shared $20.00 portfolio.", flush=True)

    runs = [
        (
            "MTF (Taker 5.5bps - Live)",
            MTFTrendBreakoutStrategy(MTFTrendBreakoutConfig(entry_timeframe="1h", trend_timeframe="4h")),
            5.5,
            2.0,
        ),
        (
            "MTF (Maker 2.0bps - PostOnly)",
            MTFTrendBreakoutStrategy(MTFTrendBreakoutConfig(entry_timeframe="1h", trend_timeframe="4h")),
            2.0,
            0.0,
        ),
        (
            "SupertrendADX (Taker)",
            SupertrendADXStrategy(SupertrendADXConfig(entry_timeframe="1h", trend_timeframe="4h", st_multiplier=2.5, adx_threshold=20.0)),
            5.5,
            2.0,
        ),
        (
            "Ensemble (MTF+ST+Squeeze)",
            EnsembleStrategy(
                [
                    MTFTrendBreakoutStrategy(MTFTrendBreakoutConfig(entry_timeframe="1h", trend_timeframe="4h")),
                    SupertrendADXStrategy(SupertrendADXConfig(entry_timeframe="1h", trend_timeframe="4h", st_multiplier=2.5, adx_threshold=20.0)),
                    KeltnerSqueezeStrategy(KeltnerSqueezeConfig(entry_timeframe="1h", trend_timeframe="4h")),
                ]
            ),
            5.5,
            2.0,
        ),
    ]

    rows = []
    for label, strat, taker_bps, slip_bps in runs:
        risk_cfg = RiskConfig(
            max_risk_per_trade_pct=s.risk_max_risk_per_trade_pct,
            max_position_notional_usd=s.risk_max_position_notional_usd,
            max_portfolio_leverage=s.risk_max_portfolio_leverage,
            max_daily_loss_pct=s.risk_max_daily_drawdown_pct,
            max_open_positions=s.risk_max_open_positions,
            duplicate_order_window_seconds=0,
        )
        bt_cfg = PortfolioBacktestConfig(
            initial_capital=20.0,
            bybit_perp_taker_bps=taker_bps,
            crypto_slippage_bps=slip_bps,
            fill_on_next_open=True,
            max_lookback_window=120,
            correlation_lookback=48,
            max_correlation_threshold=0.75,
            correlated_size_scale=0.5,
        )
        res = PortfolioBacktestEngine(strat, RiskManager(risk_cfg), bt_cfg).run(
            instruments=instruments,
            bars_by_symbol=bars_1h,
            htf_bars_by_symbol=bars_4h,
        )
        sm = res.summary()
        rows.append(
            {
                "Portfolio": label,
                "Final($)": sm["final_equity"],
                "Return%": f"{sm['total_return_pct']:+.2f}%",
                "CAGR%": f"{sm['cagr_pct']:+.1f}%",
                "MaxDD%": f"{sm['max_drawdown_pct']:.2f}%",
                "Sharpe": f"{sm['sharpe_ratio']:.2f}",
                "Win%": f"{sm['win_rate_pct']:.1f}%",
                "PF": f"{sm['profit_factor']:.2f}",
                "Trades": sm["trade_count"],
                "Fees($)": f"{sm['total_fees']:.2f}",
                "Fund($)": f"{sm['total_funding']:+.2f}",
            }
        )

    print("\n=== Shared $20 Portfolio Backtest Across All 16 Real Bybit Pairs (Max 3 Open, 2x Lev, Corr-Scaled) ===", flush=True)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
