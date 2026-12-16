"""Parallel 12-strategy x 16-coin benchmark on real 60-day 1h/4h Bybit perpetual data."""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backtest.engine import BacktestConfig, BacktestEngine
from config.settings import Settings
from core.models import Instrument, standardize_ohlcv_df
from data.store import ParquetBarStore
from execution.runner import load_watchlist
from risk.manager import RiskConfig, RiskManager
from strategy.crypto_algos import (
    SupertrendADXConfig,
    SupertrendADXStrategy,
    TrendPullbackConfig,
    TrendPullbackStrategy,
)
from strategy.crypto_research import (
    ChandelierTrendConfig,
    ChandelierTrendStrategy,
    IchimokuVWAPConfig,
    IchimokuVWAPStrategy,
    KAMAHullRibbonConfig,
    KAMAHullRibbonStrategy,
    KeltnerSqueezeConfig,
    KeltnerSqueezeStrategy,
    MACDMomentumConfig,
    MACDMomentumStrategy,
    TripleEMAConfig,
    TripleEMAStrategy,
    VolumeBreakoutConfig,
    VolumeBreakoutStrategy,
    ZScoreMomentumConfig,
    ZScoreMomentumStrategy,
)
from strategy.mtf_trend_breakout import MTFTrendBreakoutConfig, MTFTrendBreakoutStrategy
from strategy.starter_momentum import StarterDonchianATRConfig, StarterDonchianATRStrategy


STRATEGY_NAMES = [
    "MTFTrendBreakout",
    "SupertrendADX",
    "KeltnerSqueeze",
    "KAMAHullRibbon",
    "IchimokuVWAP",
    "MACDMomentum",
    "VolumeBreakout",
    "ChandelierTrend",
    "TripleEMAFan",
    "ZScoreMomentum",
    "TrendPullback",
    "StarterDonchianATR",
]


def _make_strategy(name: str, risk_pct: float):
    if name == "MTFTrendBreakout":
        return MTFTrendBreakoutStrategy(MTFTrendBreakoutConfig(entry_timeframe="1h", trend_timeframe="4h"))
    if name == "SupertrendADX":
        return SupertrendADXStrategy(SupertrendADXConfig(entry_timeframe="1h", trend_timeframe="4h", st_multiplier=2.5, adx_threshold=20.0))
    if name == "KeltnerSqueeze":
        return KeltnerSqueezeStrategy(KeltnerSqueezeConfig(entry_timeframe="1h", trend_timeframe="4h"))
    if name == "KAMAHullRibbon":
        return KAMAHullRibbonStrategy(KAMAHullRibbonConfig(entry_timeframe="1h", trend_timeframe="4h"))
    if name == "IchimokuVWAP":
        return IchimokuVWAPStrategy(IchimokuVWAPConfig(entry_timeframe="1h", trend_timeframe="4h"))
    if name == "MACDMomentum":
        return MACDMomentumStrategy(MACDMomentumConfig(entry_timeframe="1h", trend_timeframe="4h"))
    if name == "VolumeBreakout":
        return VolumeBreakoutStrategy(VolumeBreakoutConfig(entry_timeframe="1h", trend_timeframe="4h"))
    if name == "ChandelierTrend":
        return ChandelierTrendStrategy(ChandelierTrendConfig(entry_timeframe="1h", trend_timeframe="4h"))
    if name == "TripleEMAFan":
        return TripleEMAStrategy(TripleEMAConfig(entry_timeframe="1h", trend_timeframe="4h"))
    if name == "ZScoreMomentum":
        return ZScoreMomentumStrategy(ZScoreMomentumConfig(entry_timeframe="1h", trend_timeframe="4h"))
    if name == "TrendPullback":
        return TrendPullbackStrategy(TrendPullbackConfig(entry_timeframe="1h", trend_timeframe="4h"))
    return StarterDonchianATRStrategy(StarterDonchianATRConfig(timeframe="1h", target_risk_pct=risk_pct))


def _resample_4h(df_1h: pd.DataFrame) -> pd.DataFrame:
    out = (
        df_1h.set_index("timestamp")
        .resample("4h")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna(subset=["open", "high", "low", "close"])
        .reset_index()
    )
    return standardize_ohlcv_df(out)


def _run_symbol_worker(args: tuple[dict[str, Any], str, dict[str, Any]]) -> list[dict[str, Any]]:
    inst_dict, parquet_dir, risk_dict = args
    inst = Instrument(**inst_dict)
    store = ParquetBarStore(parquet_dir)
    df_1h = store.load_dataframe(inst, "1h")
    if df_1h.empty:
        return []
    df_4h = _resample_4h(df_1h)

    rows: list[dict[str, Any]] = []
    for strat_name in STRATEGY_NAMES:
        strat = _make_strategy(strat_name, risk_dict["max_risk_per_trade_pct"])
        rm = RiskManager(RiskConfig(**risk_dict))
        bt_cfg = BacktestConfig(initial_capital=20.0, fill_on_next_open=True, max_lookback_window=120)
        htf = None if strat_name == "StarterDonchianATR" else df_4h
        res = BacktestEngine(strat, rm, bt_cfg).run(inst, df_1h, htf_bars=htf)
        sm = res.summary()
        rows.append(
            {
                "Strategy": strat_name,
                "Symbol": inst.symbol,
                "Ret%": sm["total_return_pct"],
                "DD%": sm["max_drawdown_pct"],
                "Sharpe": sm["sharpe_ratio"],
                "Win%": sm["win_rate_pct"],
                "PF": min(sm["profit_factor"], 10.0),  # cap inf/999 for clean average PF
                "Trades": sm["trade_count"],
                "Fees$": sm["total_fees"],
                "Fund$": sm["total_funding"],
            }
        )
    return rows


def main() -> int:
    s = Settings()
    entries = [e for e in load_watchlist(s.watchlist_path) if e.broker == "bybit"]
    risk_dict = {
        "max_risk_per_trade_pct": s.risk_max_risk_per_trade_pct,
        "max_position_notional_usd": s.risk_max_position_notional_usd,
        "max_portfolio_leverage": s.risk_max_portfolio_leverage,
        "max_daily_drawdown_pct": s.risk_max_daily_drawdown_pct,
        "max_open_positions": s.risk_max_open_positions,
        "duplicate_order_window_seconds": 0,
    }
    tasks = [(e.instrument.model_dump(), str(s.data_parquet_dir), risk_dict) for e in entries]
    workers = min(len(tasks), max(1, (os.cpu_count() or 4) - 1))
    print(f"Running {len(STRATEGY_NAMES)} strategies x {len(tasks)} coins ({len(STRATEGY_NAMES)*len(tasks)} backtests) on {workers} workers...", flush=True)

    all_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for symbol_rows in pool.map(_run_symbol_worker, tasks):
            all_rows.extend(symbol_rows)

    df = pd.DataFrame(all_rows)
    out_json = Path("data_store/benchmark_12_algos.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")

    agg = (
        df.groupby("Strategy", as_index=False)
        .agg(
            Avg_Ret=("Ret%", "mean"),
            Med_Ret=("Ret%", "median"),
            Pos_Coins=("Ret%", lambda x: int((x > 0).sum())),
            Avg_DD=("DD%", "mean"),
            Avg_Sharpe=("Sharpe", "mean"),
            Avg_PF=("PF", "mean"),
            Avg_Win=("Win%", "mean"),
            Total_Trades=("Trades", "sum"),
            Avg_Fees=("Fees$", "mean"),
            Avg_Fund=("Fund$", "mean"),
        )
        .sort_values("Avg_Ret", ascending=False)
    )
    print("\n=== 12-Strategy Leaderboard Across All 16 Real Bybit Pairs (60-Day 1h/4h, $20 Capital) ===", flush=True)
    print(agg.round(2).to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
