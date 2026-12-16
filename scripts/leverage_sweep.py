"""Parallel leverage sweep (2x, 5x, 10x) on the 16-coin shared $20 Bybit portfolio."""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backtest.portfolio import PortfolioBacktestConfig, PortfolioBacktestEngine
from config.settings import Settings
from core.models import Instrument, standardize_ohlcv_df
from data.store import ParquetBarStore
from execution.runner import load_watchlist
from risk.manager import RiskConfig, RiskManager
from strategy.crypto_algos import SupertrendADXConfig, SupertrendADXStrategy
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


def _worker(task: tuple[str, float, float, float, str, list[dict[str, Any]]]) -> dict[str, Any]:
    strat_name, lev, pos_notional, risk_pct, parquet_dir, inst_dicts = task
    store = ParquetBarStore(parquet_dir)
    instruments = {}
    bars_1h = {}
    bars_4h = {}
    for d in inst_dicts:
        inst = Instrument(**d)
        df = store.load_dataframe(inst, "1h")
        if not df.empty:
            instruments[inst.symbol] = inst
            bars_1h[inst.symbol] = df
            bars_4h[inst.symbol] = _resample_4h(df)

    if strat_name == "SupertrendADX":
        strat = SupertrendADXStrategy(
            SupertrendADXConfig(entry_timeframe="1h", trend_timeframe="4h", st_multiplier=2.5, adx_threshold=20.0)
        )
    else:
        strat = MTFTrendBreakoutStrategy(MTFTrendBreakoutConfig(entry_timeframe="1h", trend_timeframe="4h"))

    risk_cfg = RiskConfig(
        max_risk_per_trade_pct=risk_pct,
        max_position_notional_usd=pos_notional,
        max_portfolio_leverage=lev,
        max_daily_drawdown_pct=0.10,
        max_open_positions=3,
        duplicate_order_window_seconds=0,
    )
    bt_cfg = PortfolioBacktestConfig(
        initial_capital=20.0,
        bybit_perp_taker_bps=2.0,  # Maker PostOnly
        crypto_slippage_bps=0.0,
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
    min_eq = min(pt["equity"] for pt in res.equity_curve) if res.equity_curve else 20.0
    return {
        "Strategy": strat_name,
        "Lev": f"{lev:.0f}x",
        "MaxPos$": f"${pos_notional:.0f}",
        "Risk%": f"{risk_pct:.1%}",
        "Final($)": round(sm["final_equity"], 2),
        "MinEq($)": round(min_eq, 2),
        "Return%": f"{sm['total_return_pct']:+.2f}%",
        "MaxDD%": f"{sm['max_drawdown_pct']:.2f}%",
        "Sharpe": f"{sm['sharpe_ratio']:.2f}",
        "PF": f"{sm['profit_factor']:.2f}",
        "Trades": sm["trade_count"],
        "Fees($)": f"{sm['total_fees']:.2f}",
    }


def main() -> int:
    s = Settings()
    entries = [e for e in load_watchlist(s.watchlist_path) if e.broker == "bybit"]
    inst_dicts = [e.instrument.model_dump() for e in entries]

    # (strategy, leverage, per-position notional cap, risk_per_trade_pct)
    grid = [
        ("SupertrendADX", 2.0, 12.0, 0.03),
        ("SupertrendADX", 5.0, 33.0, 0.075),
        ("SupertrendADX", 10.0, 66.0, 0.15),
        ("MTFTrendBreakout", 2.0, 12.0, 0.03),
        ("MTFTrendBreakout", 5.0, 33.0, 0.075),
        ("MTFTrendBreakout", 10.0, 66.0, 0.15),
    ]
    tasks = [(st, lv, pn, rp, str(s.data_parquet_dir), inst_dicts) for st, lv, pn, rp in grid]
    workers = min(len(tasks), max(1, (os.cpu_count() or 4) - 1))
    print(f"Running {len(tasks)} leverage portfolio simulations on {workers} workers...", flush=True)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_worker, tasks))

    print("\n=== Leverage Sweep: 2x vs 5x vs 10x (16 Real Bybit Pairs, Shared $20, Maker 2bps, 10% Daily Kill Switch) ===", flush=True)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
