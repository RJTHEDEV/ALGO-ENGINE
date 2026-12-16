"""Head-to-head comparison of all 6 crypto strategies on real 60-day Bybit 1h/4h data."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backtest.engine import BacktestConfig, BacktestEngine
from config.settings import Settings
from core.models import standardize_ohlcv_df
from data.store import ParquetBarStore
from execution.runner import load_watchlist
from risk.manager import RiskConfig, RiskManager
from strategy.crypto_algos import (
    BBMeanReversionConfig,
    BBMeanReversionStrategy,
    RegimeSwitchingConfig,
    RegimeSwitchingStrategy,
    SupertrendADXConfig,
    SupertrendADXStrategy,
    TrendPullbackConfig,
    TrendPullbackStrategy,
)
from strategy.mtf_trend_breakout import MTFTrendBreakoutConfig, MTFTrendBreakoutStrategy
from strategy.starter_momentum import StarterDonchianATRConfig, StarterDonchianATRStrategy


def _resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    out = (
        df.set_index("timestamp")
        .resample(rule)
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna(subset=["open", "high", "low", "close"])
        .reset_index()
    )
    return standardize_ohlcv_df(out)


def main() -> int:
    s = Settings()
    store = ParquetBarStore(s.data_parquet_dir)
    entries = [e for e in load_watchlist(s.watchlist_path) if e.broker == "bybit"]

    rows: list[dict[str, object]] = []
    for entry in entries:
        inst = entry.instrument
        df_15m = store.load_dataframe(inst, "15m")
        if df_15m.empty:
            print(f"Missing cached 15m Parquet for {inst.symbol}; run scripts/backtest_bybit_watchlist.py first.")
            return 1
        df_1h = _resample(df_15m, "1h")
        df_4h = _resample(df_15m, "4h")

        strategies = [
            ("StarterDonchianATR", StarterDonchianATRStrategy(StarterDonchianATRConfig(timeframe="1h", target_risk_pct=s.risk_max_risk_per_trade_pct)), None),
            ("MTFTrendBreakout", MTFTrendBreakoutStrategy(MTFTrendBreakoutConfig(entry_timeframe="1h", trend_timeframe="4h")), df_4h),
            ("SupertrendADX", SupertrendADXStrategy(SupertrendADXConfig(entry_timeframe="1h", trend_timeframe="4h")), df_4h),
            ("TrendPullback", TrendPullbackStrategy(TrendPullbackConfig(entry_timeframe="1h", trend_timeframe="4h")), df_4h),
            ("BBMeanReversion", BBMeanReversionStrategy(BBMeanReversionConfig(entry_timeframe="1h", trend_timeframe="4h")), df_4h),
            ("RegimeSwitching", RegimeSwitchingStrategy(RegimeSwitchingConfig(entry_timeframe="1h", trend_timeframe="4h")), df_4h),
        ]

        for strat_name, strat, htf in strategies:
            risk_cfg = RiskConfig(
                max_risk_per_trade_pct=s.risk_max_risk_per_trade_pct,
                max_position_notional_usd=s.risk_max_position_notional_usd,
                max_portfolio_leverage=s.risk_max_portfolio_leverage,
                max_daily_loss_pct=s.risk_max_daily_drawdown_pct,
                max_open_positions=s.risk_max_open_positions,
                duplicate_order_window_seconds=0,
            )
            bt_cfg = BacktestConfig(initial_capital=20.0, fill_on_next_open=True, max_lookback_window=120)
            res = BacktestEngine(strat, RiskManager(risk_cfg), bt_cfg).run(inst, df_1h, htf_bars=htf)
            sm = res.summary()
            rows.append(
                {
                    "Strategy": strat_name,
                    "Symbol": inst.symbol,
                    "Final($)": sm["final_equity"],
                    "Ret%": sm["total_return_pct"],
                    "DD%": sm["max_drawdown_pct"],
                    "Sharpe": sm["sharpe_ratio"],
                    "Win%": sm["win_rate_pct"],
                    "PF": sm["profit_factor"],
                    "Trades": sm["trade_count"],
                    "Fees($)": sm["total_fees"],
                    "Fund($)": sm["total_funding"],
                }
            )

    res_df = pd.DataFrame(rows)
    print("\n=== All 6 Strategies Head-to-Head (Real 60-Day Bybit 1h/4h Data, $20 Capital) ===")
    print(res_df.to_string(index=False))

    print("\n=== Strategy Leaderboard (Averaged Across SOL, XRP, DOGE, SUI) ===")
    agg = (
        res_df.groupby("Strategy", as_index=False)
        .agg(
            Avg_Ret_Pct=("Ret%", "mean"),
            Min_Ret_Pct=("Ret%", "min"),
            Avg_DD_Pct=("DD%", "mean"),
            Avg_Sharpe=("Sharpe", "mean"),
            Avg_PF=("PF", "mean"),
            Avg_Win_Pct=("Win%", "mean"),
            Avg_Trades=("Trades", "mean"),
            Avg_Fees=("Fees($)", "mean"),
        )
        .sort_values("Avg_Ret_Pct", ascending=False)
    )
    print(agg.round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
