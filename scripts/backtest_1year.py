"""1-Year (365-day) backtest across all 25 watchlist pairs with quarterly bull/bear/chop breakdown."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.engine import BacktestConfig, BacktestEngine
from data.store import ParquetBarStore
from execution.runner import load_watchlist
from risk.manager import RiskConfig, RiskManager
from strategy.crypto_algos import SupertrendADXConfig, SupertrendADXStrategy


def main() -> None:
    entries = load_watchlist(Path("config/watchlist.yaml"))
    store = ParquetBarStore(Path("data_store/parquet"))

    rows: list[dict[str, Any]] = []
    quarterly_pnl: dict[str, list[float]] = {}
    quarterly_trades: dict[str, int] = {}

    for entry in entries:
        inst = entry.instrument
        bars = store.load_bars(inst, entry.timeframe)
        if len(bars) < 500:
            print(f"Skipping {inst.symbol}: only {len(bars)} bars")
            continue

        strat = SupertrendADXStrategy(
            SupertrendADXConfig(
                entry_timeframe="1h",
                trend_timeframe="4h",
                st_multiplier=2.5,
                adx_threshold=20.0,
            )
        )
        rm = RiskManager(
            RiskConfig(
                max_risk_per_trade_pct=0.045,
                max_position_notional_usd=25_000.0,
                max_position_equity_pct=0.90,
                max_portfolio_leverage=3.0,
                max_daily_drawdown_pct=0.10,
                soft_drawdown_throttle_pct=0.08,
                throttle_scale=0.50,
            )
        )
        cfg = BacktestConfig(
            initial_capital=1_000.0,
            max_lookback_window=200,
            bybit_perp_taker_bps=2.0,  # Dynamic BBO Maker fee tier
            crypto_slippage_bps=1.0,
        )
        res = BacktestEngine(strat, rm, cfg).run(inst, bars)
        s = res.summary()
        days = (bars[-1].timestamp - bars[0].timestamp).total_seconds() / 86400.0

        # Underlying buy-and-hold return for regime context
        bh_pct = (bars[-1].close - bars[0].open) / bars[0].open * 100.0
        rows.append(
            {
                "symbol": inst.symbol,
                "days": days,
                "bh_pct": bh_pct,
                "ret_pct": s["total_return_pct"],
                "max_dd_pct": s["max_drawdown_pct"],
                "sharpe": s["sharpe_ratio"],
                "win_pct": s["win_rate_pct"],
                "pf": min(s["profit_factor"], 99.9),
                "trades": s["trade_count"],
                "fees": s["total_fees"],
            }
        )

        # Bucket closed trade PnL by calendar quarter
        for tr in res.trades:
            q_label = f"{tr.exit_time.year}-Q{(tr.exit_time.month - 1) // 3 + 1}"
            quarterly_pnl.setdefault(q_label, []).append(tr.net_pnl)
            quarterly_trades[q_label] = quarterly_trades.get(q_label, 0) + 1

    rows.sort(key=lambda r: r["ret_pct"], reverse=True)

    print("=" * 104)
    print(f"1-YEAR (365-DAY) BACKTEST — SupertrendADX (1h/4h, 2bps Maker, 8% Soft Throttle) — {len(rows)} Pairs")
    print("=" * 104)
    print(
        f"{'Symbol':10s} | {'Days':>4s} | {'Buy&Hold':>9s} | {'Algo Ret':>9s} | "
        f"{'MaxDD':>6s} | {'Sharpe':>6s} | {'Win%':>5s} | {'PF':>5s} | {'Trades':>6s}"
    )
    print("-" * 104)
    for r in rows:
        print(
            f"{r['symbol']:10s} | {r['days']:4.0f} | {r['bh_pct']:+8.1f}% | {r['ret_pct']:+8.2f}% | "
            f"{r['max_dd_pct']:5.2f}% | {r['sharpe']:+6.2f} | {r['win_pct']:4.1f}% | {r['pf']:5.2f} | {r['trades']:6d}"
        )

    profitable = sum(1 for r in rows if r["ret_pct"] > 0)
    print("-" * 104)
    print(
        f"SUMMARY ({len(rows)} pairs): Profitable={profitable}/{len(rows)} ({profitable / max(1, len(rows)) * 100:.0f}%) | "
        f"Avg Algo Ret={np.mean([r['ret_pct'] for r in rows]):+.2f}% (Med={np.median([r['ret_pct'] for r in rows]):+.2f}%) | "
        f"Avg Buy&Hold={np.mean([r['bh_pct'] for r in rows]):+.1f}% | "
        f"Avg MaxDD={np.mean([r['max_dd_pct'] for r in rows]):.2f}% | "
        f"Avg PF={np.mean([r['pf'] for r in rows]):.2f} | "
        f"Total Trades={sum(r['trades'] for r in rows)}"
    )

    print("\n" + "=" * 72)
    print("QUARTERLY BREAKDOWN (Aggregate Net PnL across $1,000/pair)")
    print("=" * 72)
    for q in sorted(quarterly_pnl.keys()):
        pnls = quarterly_pnl[q]
        wins = sum(1 for x in pnls if x > 0)
        print(
            f"  {q} | Trades={len(pnls):4d} | WinRate={wins / max(1, len(pnls)) * 100:5.1f}% | "
            f"Net PnL=${sum(pnls):+9.2f} | Avg Trade=${np.mean(pnls):+6.2f}"
        )


if __name__ == "__main__":
    main()
