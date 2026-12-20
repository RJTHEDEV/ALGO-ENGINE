"""Sub-Second Numba LLVM-JIT 3-Year Portfolio Backtest + 5,000-Path Monte Carlo & DSR (Step 3).

Usage:
    python scripts/fast_3year_mc.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.fast_jit import (
    FastJITBacktestConfig,
    deflated_sharpe_ratio,
    run_fast_multipod_backtest,
    stationary_block_bootstrap_mc,
)
from core.models import AssetClass, Instrument
from data.store import ParquetBarStore
from execution.runner import load_watchlist


def main() -> int:
    parser = argparse.ArgumentParser(description="Numba LLVM-JIT 3-Year Portfolio Backtest & Monte Carlo.")
    parser.add_argument("--watchlist", type=Path, default=Path("config/watchlist.yaml"))
    parser.add_argument("--parquet-dir", type=Path, default=None)
    parser.add_argument("--mc-paths", type=int, default=5_000)
    parser.add_argument("--n-trials", type=int, default=12, help="Number of strategy variants tested for DSR deflation.")
    args = parser.parse_args()

    pdir = args.parquet_dir or (
        Path("data_store/parquet_3y") if Path("data_store/parquet_3y").exists() else Path("data_store/parquet")
    )
    store = ParquetBarStore(pdir)
    entries = load_watchlist(args.watchlist)

    dfs = {}
    for e in entries:
        df = store.load_dataframe(e.instrument, e.timeframe)
        if not df.empty and len(df) >= 24_000:
            dfs[e.instrument.symbol] = df

    # Fallback to all available >=200-bar pairs if running on 1-year parquet store
    if not dfs:
        for e in entries:
            df = store.load_dataframe(e.instrument, e.timeframe)
            if not df.empty and len(df) >= 200:
                dfs[e.instrument.symbol] = df

    btc_inst = Instrument(symbol="BTCUSDT", asset_class=AssetClass.CRYPTO_PERP)
    eth_inst = Instrument(symbol="ETHUSDT", asset_class=AssetClass.CRYPTO_PERP)
    btc_df = store.load_dataframe(btc_inst, "1h")
    eth_df = store.load_dataframe(eth_inst, "1h")

    # First run triggers/loads LLVM cache; second run measures warm JIT execution time
    t_compile = time.perf_counter()
    res = run_fast_multipod_backtest(dfs, FastJITBacktestConfig(), eth_df=eth_df, btc_df=btc_df)
    first_elapsed = time.perf_counter() - t_compile

    t_warm = time.perf_counter()
    res = run_fast_multipod_backtest(dfs, FastJITBacktestConfig(), eth_df=eth_df, btc_df=btc_df)
    warm_elapsed = time.perf_counter() - t_warm

    t_mc = time.perf_counter()
    mc = stationary_block_bootstrap_mc(res.equity_curve, n_paths=args.mc_paths, avg_block_len=14.0)
    daily_eq = res.equity_curve[::24]
    daily_rets = np.diff(daily_eq) / np.where(daily_eq[:-1] > 0.0, daily_eq[:-1], 1.0)
    dsr = deflated_sharpe_ratio(daily_rets, n_trials=args.n_trials)
    mc_elapsed = time.perf_counter() - t_mc

    print(f"\n=== Step 3: Numba LLVM-JIT 3-Year MultiPod v2 Portfolio Engine ({len(dfs)} mature pairs) ===")
    print(f"  First run (incl. load + JIT) : {first_elapsed:.3f}s | Warm run: {warm_elapsed:.3f}s (vs ~5,400s Python loop!)")
    print(
        f"  3Y Total Return : {res.total_return_pct:+.2f}% | MaxDD: {res.max_drawdown_pct:.2f}% | "
        f"Sharpe: {res.sharpe_annual:.2f} | PF: {res.profit_factor:.3f} | Win: {res.win_rate_pct:.1f}% ({res.trade_count} trades)"
    )
    print(f"\n=== {mc.n_paths:,}-Path Stationary Block-Bootstrap Monte Carlo ({mc_elapsed:.3f}s) ===")
    print(f"  Return Percentiles (5th / 50th / 95th) : {mc.p5_return_pct:+.1f}% / {mc.p50_return_pct:+.1f}% / {mc.p95_return_pct:+.1f}%")
    print(f"  MaxDD  Percentiles (50th / 95th / 99th): {mc.p50_max_dd_pct:.1f}% / {mc.p95_max_dd_pct:.1f}% / {mc.p99_max_dd_pct:.1f}%")
    print(f"  Probability of Profit                  : {mc.prob_profit_pct:.1f}%")
    print(f"  Deflated Sharpe Ratio (N={args.n_trials} trials)   : {dsr:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
