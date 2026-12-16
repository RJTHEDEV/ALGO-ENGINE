"""Parallel 1-Year (365-day) benchmark of ALL 15 strategies across all active watchlist pairs.

Uses the exact zero-lookahead BacktestEngine + RiskManager (2 bps maker fees, 1 bps slippage,
8h perp funding, 8% soft drawdown throttle) across multiple CPU cores.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.engine import BacktestConfig, BacktestEngine
from core.models import AssetClass, Instrument
from data.store import ParquetBarStore
from execution.runner import load_watchlist
from risk.manager import RiskConfig, RiskManager
from strategy.base import BaseStrategy
from strategy.crypto_algos import (
    BBMeanReversionConfig,
    BBMeanReversionStrategy,
    RegimeSwitchingConfig,
    RegimeSwitchingStrategy,
    SupertrendADXConfig,
    SupertrendADXStrategy,
    SupertrendEnsembleConfig,
    SupertrendEnsembleStrategy,
    TrendPullbackConfig,
    TrendPullbackStrategy,
)
from strategy.crypto_research import (
    ChandelierTrendStrategy,
    IchimokuVWAPStrategy,
    KAMAHullRibbonStrategy,
    KeltnerSqueezeStrategy,
    MACDMomentumStrategy,
    TripleEMAStrategy,
    VolumeBreakoutStrategy,
    ZScoreMomentumStrategy,
)
from strategy.mtf_trend_breakout import MTFTrendBreakoutConfig, MTFTrendBreakoutStrategy
from strategy.starter_momentum import StarterDonchianATRConfig, StarterDonchianATRStrategy

STRATEGY_NAMES: list[str] = [
    "SupertrendADX",
    "SupertrendEnsemble",
    "TrendPullback",
    "BBMeanReversion",
    "RegimeSwitching",
    "MTFTrendBreakout",
    "StarterDonchianATR",
    "KeltnerSqueeze",
    "KAMAHullRibbon",
    "IchimokuVWAP",
    "MACDMomentum",
    "VolumeBreakout",
    "ChandelierTrend",
    "TripleEMA",
    "ZScoreMomentum",
]


def _make_strategy(name: str) -> BaseStrategy:
    if name == "SupertrendADX":
        return SupertrendADXStrategy(
            SupertrendADXConfig(entry_timeframe="1h", trend_timeframe="4h", st_multiplier=2.5, adx_threshold=20.0)
        )
    if name == "SupertrendEnsemble":
        return SupertrendEnsembleStrategy(
            SupertrendEnsembleConfig(entry_timeframe="1h", trend_timeframe="4h", st_multiplier=2.5, trend_adx_min=20.0, range_adx_max=18.0)
        )
    if name == "TrendPullback":
        return TrendPullbackStrategy(TrendPullbackConfig(entry_timeframe="1h", trend_timeframe="4h"))
    if name == "BBMeanReversion":
        return BBMeanReversionStrategy(BBMeanReversionConfig(entry_timeframe="1h", trend_timeframe="4h"))
    if name == "RegimeSwitching":
        return RegimeSwitchingStrategy(RegimeSwitchingConfig(entry_timeframe="1h", trend_timeframe="4h"))
    if name == "MTFTrendBreakout":
        return MTFTrendBreakoutStrategy(MTFTrendBreakoutConfig(entry_timeframe="1h", trend_timeframe="4h"))
    if name == "StarterDonchianATR":
        return StarterDonchianATRStrategy(StarterDonchianATRConfig(timeframe="1h"))
    if name == "KeltnerSqueeze":
        return KeltnerSqueezeStrategy()
    if name == "KAMAHullRibbon":
        return KAMAHullRibbonStrategy()
    if name == "IchimokuVWAP":
        return IchimokuVWAPStrategy()
    if name == "MACDMomentum":
        return MACDMomentumStrategy()
    if name == "VolumeBreakout":
        return VolumeBreakoutStrategy()
    if name == "ChandelierTrend":
        return ChandelierTrendStrategy()
    if name == "TripleEMA":
        return TripleEMAStrategy()
    if name == "ZScoreMomentum":
        return ZScoreMomentumStrategy()
    raise ValueError(f"Unknown strategy: {name}")


def _run_one(task: tuple[str, dict[str, Any], str]) -> dict[str, Any] | None:
    strat_name, spec, parquet_dir = task
    inst = Instrument(
        symbol=spec["symbol"],
        exchange="BYBIT",
        currency="USDT",
        asset_class=AssetClass.CRYPTO_PERP,
        tick_size=spec["tick_size"],
        qty_step=spec["qty_step"],
        min_qty=spec["min_qty"],
    )
    store = ParquetBarStore(Path(parquet_dir))
    bars = store.load_bars(inst, "1h")
    if len(bars) < 4000:
        return None

    strat = _make_strategy(strat_name)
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
        bybit_perp_taker_bps=2.0,
        crypto_slippage_bps=1.0,
    )
    res = BacktestEngine(strat, rm, cfg).run(inst, bars)
    s = res.summary()
    return {
        "strategy": strat_name,
        "symbol": inst.symbol,
        "ret_pct": round(s["total_return_pct"], 2),
        "max_dd_pct": round(s["max_drawdown_pct"], 2),
        "sharpe": round(s["sharpe_ratio"], 2),
        "win_pct": round(s["win_rate_pct"], 1),
        "pf": round(min(s["profit_factor"], 20.0), 2),
        "trades": int(s["trade_count"]),
        "fees": round(s["total_fees"], 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="1-Year benchmark across all strategies and pairs.")
    parser.add_argument("--all-cached", action="store_true", help="Run across all 52 cached 365-day pairs instead of active watchlist.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    parquet_dir = str(Path("data_store/parquet"))
    specs: list[dict[str, Any]] = []

    if args.all_cached:
        base = Path("data_store/parquet/crypto_perp")
        for p in sorted(base.glob("*/1h.parquet")):
            sym = p.parent.name
            specs.append({"symbol": sym, "tick_size": 0.0001, "qty_step": 0.1, "min_qty": 0.1})
    else:
        for e in load_watchlist(Path("config/watchlist.yaml")):
            specs.append(
                {
                    "symbol": e.instrument.symbol,
                    "tick_size": e.instrument.tick_size,
                    "qty_step": e.instrument.qty_step,
                    "min_qty": e.instrument.effective_min_qty,
                }
            )

    tasks = [(sname, spec, parquet_dir) for sname in STRATEGY_NAMES for spec in specs]
    workers = max(1, min(os.cpu_count() or 4, 12))
    print(f"Running {len(tasks)} full 1-year backtests ({len(STRATEGY_NAMES)} strategies x {len(specs)} pairs) on {workers} CPU cores...")

    rows: list[dict[str, Any]] = []
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_run_one, t) for t in tasks]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                rows.append(res)
            done += 1
            if done % 30 == 0 or done == len(tasks):
                elapsed = time.perf_counter() - t0
                print(f"  Progress: {done}/{len(tasks)} ({elapsed:.0f}s elapsed)", flush=True)

    df = pd.DataFrame(rows)
    out_json = Path("data_store/all_strategies_1year.json")
    out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    # 1. Strategy Leaderboard
    print("\n" + "=" * 108)
    print(f"1-YEAR STRATEGY LEADERBOARD ({len(specs)} Pairs, 365 Days, 2bps Maker, 8% Soft Throttle)")
    print("=" * 108)
    print(
        f"{'Rank':>4s} | {'Strategy':20s} | {'WinPairs':>8s} | {'Avg Ret':>8s} | {'Med Ret':>8s} | "
        f"{'Avg DD':>7s} | {'Sharpe':>6s} | {'Win%':>5s} | {'Avg PF':>6s} | {'Trades':>6s}"
    )
    print("-" * 108)

    board: list[dict[str, Any]] = []
    for sname, grp in df.groupby("strategy"):
        n = len(grp)
        wins = int((grp["ret_pct"] > 0).sum())
        board.append(
            {
                "strategy": sname,
                "win_pairs": f"{wins}/{n}",
                "avg_ret": float(grp["ret_pct"].mean()),
                "med_ret": float(grp["ret_pct"].median()),
                "avg_dd": float(grp["max_dd_pct"].mean()),
                "avg_sharpe": float(grp["sharpe"].mean()),
                "avg_win": float(grp["win_pct"].mean()),
                "avg_pf": float(grp["pf"].mean()),
                "trades": int(grp["trades"].sum()),
            }
        )
    board.sort(key=lambda b: b["avg_ret"], reverse=True)
    for rank, b in enumerate(board, 1):
        print(
            f"{rank:4d} | {b['strategy']:20s} | {b['win_pairs']:>8s} | {b['avg_ret']:+7.2f}% | "
            f"{b['med_ret']:+7.2f}% | {b['avg_dd']:6.2f}% | {b['avg_sharpe']:+6.2f} | "
            f"{b['avg_win']:4.1f}% | {b['avg_pf']:6.2f} | {b['trades']:6d}"
        )

    # 2. Best Strategy per Pair
    print("\n" + "=" * 88)
    print("BEST STRATEGY PER PAIR (1-Year Return)")
    print("=" * 88)
    for sym, grp in df.groupby("symbol"):
        best = grp.sort_values("ret_pct", ascending=False).iloc[0]
        print(
            f"  {sym:10s} -> {best['strategy']:20s} | Ret={best['ret_pct']:+7.2f}% | "
            f"MaxDD={best['max_dd_pct']:5.2f}% | PF={best['pf']:5.2f} | Trades={int(best['trades']):3d}"
        )

    print(f"\nCompleted in {time.perf_counter() - t0:.1f}s. Saved raw matrix to {out_json}")


if __name__ == "__main__":
    main()
