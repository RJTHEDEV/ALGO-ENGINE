"""Head-to-head 1-Year (365-day) shared-capital portfolio backtest: ChandelierTrend vs SupertrendADX.

Uses exact live RiskManager rules across the 13-pair watchlist:
- max_open_positions=3, max_same_direction_positions=2, max_portfolio_leverage=3.0
- max_risk_per_trade_pct=0.045, max_position_equity_pct=0.90
- soft_drawdown_throttle_pct=0.08 (50% sizing), max_daily_drawdown_pct=0.10
- 2 bps maker fees, 8h perp funding, 200-bar rolling lookback
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.portfolio import PortfolioBacktestConfig, PortfolioBacktestEngine
from data.store import ParquetBarStore
from execution.runner import load_watchlist
from risk.manager import RiskConfig, RiskManager
from strategy.crypto_algos import SupertrendADXConfig, SupertrendADXStrategy
from strategy.crypto_research import ChandelierTrendConfig, ChandelierTrendStrategy


def _run_portfolio(strategy_name: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    entries = load_watchlist(Path("config/watchlist.yaml"))
    store = ParquetBarStore(Path("data_store/parquet"))
    insts, dfs = {}, {}
    for e in entries:
        df = store.load_dataframe(e.instrument, e.timeframe)
        if not df.empty:
            insts[e.instrument.symbol] = e.instrument
            dfs[e.instrument.symbol] = df

    if strategy_name == "ChandelierTrend":
        strat = ChandelierTrendStrategy(ChandelierTrendConfig(entry_timeframe="1h", trend_timeframe="4h"))
    else:
        strat = SupertrendADXStrategy(
            SupertrendADXConfig(entry_timeframe="1h", trend_timeframe="4h", st_multiplier=2.5, adx_threshold=20.0)
        )

    rm = RiskManager(
        RiskConfig(
            max_open_positions=3,
            max_same_direction_positions=2,
            max_portfolio_leverage=3.0,
            max_risk_per_trade_pct=0.045,
            max_position_equity_pct=0.90,
            max_daily_drawdown_pct=0.10,
            soft_drawdown_throttle_pct=0.08,
            throttle_scale=0.50,
            max_correlation=0.75,
            correlation_scale=0.50,
        )
    )
    cfg = PortfolioBacktestConfig(
        initial_capital=1_000.0,
        use_maker_fees=True,
        max_lookback_window=200,
    )
    res = PortfolioBacktestEngine(strat, rm, cfg).run(insts, dfs)
    s = res.summary()
    s["strategy"] = strategy_name
    s["elapsed_s"] = round(time.perf_counter() - t0, 1)
    return s


def main() -> None:
    print("Running 1-Year shared-capital portfolio head-to-head (13 pairs, 3 slots, 2/dir, 3x lev, 8% throttle)...")
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(_run_portfolio, ["ChandelierTrend", "SupertrendADX"]))

    print("\n" + "=" * 102)
    print("1-YEAR SHARED-CAPITAL PORTFOLIO HEAD-TO-HEAD (13 Watchlist Pairs, Exact Live Risk Rules)")
    print("=" * 102)
    for r in results:
        print(
            f"  {r['strategy']:16s} | Final=${r['final_equity']:8.2f} | Ret={r['total_return_pct']:+7.2f}% | "
            f"MaxDD={r['max_drawdown_pct']:5.2f}% | Sharpe={r['sharpe_ratio']:+5.2f} | "
            f"PF={r['profit_factor']:4.2f} | Win={r['win_rate_pct']:4.1f}% | Trades={r['trade_count']:4d} | "
            f"Fees=${r['total_fees']:6.2f} ({r['elapsed_s']}s)"
        )


if __name__ == "__main__":
    main()
