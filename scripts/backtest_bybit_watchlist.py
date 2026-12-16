"""Fetch real 90-day 15m Bybit bars for config/watchlist.yaml and compare all built-in strategies.

Read-only market data fetch (zero orders placed). Runs both:
  1. StarterDonchianATRStrategy (15m Donchian breakout + ATR trailing stop)
  2. MTFTrendBreakoutStrategy   (1h EMA trend filter + 15m Donchian breakout + ATR SL/TP)
using your actual .env risk limits and realistic Bybit perp fees, slippage, and 8h funding.
"""

from __future__ import annotations

import asyncio
import sys
from datetime import timedelta
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backtest.engine import BacktestConfig, BacktestEngine
from brokers.bybit_adapter import BybitAdapter
from config.settings import Settings
from core.models import bars_to_dataframe, standardize_ohlcv_df, utc_now
from data.store import ParquetBarStore
from execution.runner import load_watchlist
from risk.manager import RiskConfig, RiskManager
from strategy.mtf_trend_breakout import MTFTrendBreakoutConfig, MTFTrendBreakoutStrategy
from strategy.starter_momentum import StarterDonchianATRConfig, StarterDonchianATRStrategy


def _resample_1h(df_15m: pd.DataFrame) -> pd.DataFrame:
    indexed = df_15m.set_index("timestamp")
    htf = (
        indexed.resample("1h")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna(subset=["open", "high", "low", "close"])
        .reset_index()
    )
    return standardize_ohlcv_df(htf)


async def _fetch_real_bars(days: int = 90) -> dict[str, tuple[object, pd.DataFrame]]:
    settings = Settings()
    entries = load_watchlist(settings.watchlist_path)
    store = ParquetBarStore(settings.data_parquet_dir)
    bybit = BybitAdapter(settings)
    end_utc = utc_now()
    start_utc = end_utc - timedelta(days=days)

    data_by_symbol: dict[str, tuple[object, pd.DataFrame]] = {}
    await bybit.connect()
    try:
        for entry in entries:
            if entry.broker != "bybit":
                continue
            inst = entry.instrument
            bars = await bybit.fetch_historical_bars(inst, entry.timeframe, start_utc, end_utc)
            df = bars_to_dataframe(bars)
            store.save_bars(inst, entry.timeframe, df, merge=False)
            data_by_symbol[inst.symbol] = (entry, df)
            print(f"Fetched {len(df)} real {entry.timeframe} bars for {inst.symbol} ({df['timestamp'].iloc[0].date()} -> {df['timestamp'].iloc[-1].date()})")
    finally:
        await bybit.disconnect()
    return data_by_symbol


def main() -> int:
    settings = Settings()
    data_by_symbol = asyncio.run(_fetch_real_bars(days=60))

    initial_capital = 20.0
    rows: list[dict[str, object]] = []

    for symbol, (entry, df) in data_by_symbol.items():
        inst = entry.instrument
        tf = entry.timeframe
        htf_df = _resample_1h(df)

        strategies = [
            (
                "StarterDonchianATR",
                StarterDonchianATRStrategy(
                    StarterDonchianATRConfig(
                        timeframe=tf,
                        entry_lookback=20,
                        atr_period=14,
                        atr_stop_multiplier=2.0,
                        target_risk_pct=settings.risk_max_risk_per_trade_pct,
                    )
                ),
                None,
            ),
            (
                "MTFTrendBreakout",
                MTFTrendBreakoutStrategy(
                    MTFTrendBreakoutConfig(
                        entry_timeframe=tf,
                        trend_timeframe="1h",
                        trend_ema_fast=10,
                        trend_ema_slow=30,
                        breakout_lookback=20,
                        exit_lookback=10,
                        atr_period=14,
                        atr_stop_multiplier=2.0,
                        atr_tp_multiplier=3.0,
                    )
                ),
                htf_df,
            ),
        ]

        for strat_name, strat, htf in strategies:
            risk_cfg = RiskConfig(
                max_risk_per_trade_pct=settings.risk_max_risk_per_trade_pct,
                max_position_notional_usd=settings.risk_max_position_notional_usd,
                max_portfolio_leverage=settings.risk_max_portfolio_leverage,
                max_daily_loss_pct=settings.risk_max_daily_drawdown_pct,
                max_open_positions=settings.risk_max_open_positions,
                duplicate_order_window_seconds=0,
            )
            bt_cfg = BacktestConfig(
                initial_capital=initial_capital,
                fill_on_next_open=True,
                max_lookback_window=120,
            )
            res = BacktestEngine(strat, RiskManager(risk_cfg), bt_cfg).run(inst, df, htf_bars=htf)
            s = res.summary()
            rows.append(
                {
                    "Strategy": strat_name,
                    "Symbol": symbol,
                    "Bars": len(df),
                    "Final ($)": f"{s['final_equity']:.2f}",
                    "Return %": f"{s['total_return_pct']:+.2f}%",
                    "Max DD %": f"{s['max_drawdown_pct']:.2f}%",
                    "Sharpe": f"{s['sharpe_ratio']:.2f}",
                    "Win Rate": f"{s['win_rate_pct']:.1f}%",
                    "PF": f"{s['profit_factor']:.2f}",
                    "Trades": s["trade_count"],
                    "Fees ($)": f"{s['total_fees']:.2f}",
                    "Funding ($)": f"{s['total_funding']:+.2f}",
                }
            )

    out_df = pd.DataFrame(rows)
    print("\n" + "=" * 124)
    print(f"Real 60-Day 15m Bybit Backtest Comparison (${initial_capital:.2f} Capital, .env Risk Limits, Bybit Taker Fees + Funding)")
    print("=" * 124)
    print(out_df.to_string(index=False))
    print("=" * 124)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
