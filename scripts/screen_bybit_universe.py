"""Screen 12 liquid, low-minimum Bybit perps on real 60-day 1h/4h data across 3 strategy configs."""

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
from core.models import AssetClass, Instrument, bars_to_dataframe, standardize_ohlcv_df, utc_now
from data.store import ParquetBarStore
from risk.manager import RiskConfig, RiskManager
from strategy.crypto_algos import SupertrendADXConfig, SupertrendADXStrategy
from strategy.mtf_trend_breakout import MTFTrendBreakoutConfig, MTFTrendBreakoutStrategy

CANDIDATES = [
    "SOLUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "SUIUSDT",
    "ADAUSDT",
    "AVAXUSDT",
    "LINKUSDT",
    "NEARUSDT",
    "APTUSDT",
    "ARBUSDT",
    "OPUSDT",
    "1000PEPEUSDT",
]


def _resample_4h(df_1h: pd.DataFrame) -> pd.DataFrame:
    out = (
        df_1h.set_index("timestamp")
        .resample("4h")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna(subset=["open", "high", "low", "close"])
        .reset_index()
    )
    return standardize_ohlcv_df(out)


async def _fetch_universe(days: int = 60) -> list[tuple[Instrument, pd.DataFrame, float]]:
    s = Settings()
    store = ParquetBarStore(s.data_parquet_dir)
    bybit = BybitAdapter(s)
    end_utc = utc_now()
    start_utc = end_utc - timedelta(days=days)

    loaded: list[tuple[Instrument, pd.DataFrame, float]] = []
    await bybit.connect()
    try:
        for sym in CANDIDATES:
            base_inst = Instrument(symbol=sym, exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP)
            try:
                flt = await bybit.get_instrument_filter(base_inst)
                inst = Instrument(
                    symbol=sym,
                    exchange="BYBIT",
                    currency="USDT",
                    asset_class=AssetClass.CRYPTO_PERP,
                    tick_size=float(flt.tick_size),
                    qty_step=float(flt.qty_step),
                    min_qty=float(flt.min_order_qty),
                )
                bars = await bybit.fetch_historical_bars(inst, "1h", start_utc, end_utc)
                df_1h = bars_to_dataframe(bars)
                if len(df_1h) < 300:
                    print(f"Skipping {sym}: only {len(df_1h)} 1h bars")
                    continue
                store.save_bars(inst, "1h", df_1h, merge=False)
                min_notional = float(flt.min_order_qty) * float(df_1h["close"].iloc[-1])
                loaded.append((inst, df_1h, min_notional))
                print(f"Loaded {sym:12s} | bars={len(df_1h)} | tick={flt.tick_size} | step={flt.qty_step} | minQty={flt.min_order_qty} (~${min_notional:.2f})")
            except Exception as exc:
                print(f"Failed {sym}: {exc}")
    finally:
        await bybit.disconnect()
    return loaded


def main() -> int:
    s = Settings()
    universe = asyncio.run(_fetch_universe(days=60))

    rows: list[dict[str, object]] = []
    for inst, df_1h, min_notional in universe:
        df_4h = _resample_4h(df_1h)
        configs = [
            (
                "MTF_20_10",
                MTFTrendBreakoutStrategy(
                    MTFTrendBreakoutConfig(
                        entry_timeframe="1h",
                        trend_timeframe="4h",
                        breakout_lookback=20,
                        exit_lookback=10,
                    )
                ),
            ),
            (
                "MTF_12_7",
                MTFTrendBreakoutStrategy(
                    MTFTrendBreakoutConfig(
                        entry_timeframe="1h",
                        trend_timeframe="4h",
                        breakout_lookback=12,
                        exit_lookback=7,
                    )
                ),
            ),
            (
                "Supertrend_20_2.5",
                SupertrendADXStrategy(
                    SupertrendADXConfig(
                        entry_timeframe="1h",
                        trend_timeframe="4h",
                        st_multiplier=2.5,
                        adx_threshold=20.0,
                    )
                ),
            ),
        ]

        for name, strat in configs:
            risk_cfg = RiskConfig(
                max_risk_per_trade_pct=s.risk_max_risk_per_trade_pct,
                max_position_notional_usd=s.risk_max_position_notional_usd,
                max_portfolio_leverage=s.risk_max_portfolio_leverage,
                max_daily_loss_pct=s.risk_max_daily_drawdown_pct,
                max_open_positions=s.risk_max_open_positions,
                duplicate_order_window_seconds=0,
            )
            bt_cfg = BacktestConfig(initial_capital=20.0, fill_on_next_open=True, max_lookback_window=120)
            res = BacktestEngine(strat, RiskManager(risk_cfg), bt_cfg).run(inst, df_1h, htf_bars=df_4h)
            sm = res.summary()
            rows.append(
                {
                    "Config": name,
                    "Symbol": inst.symbol,
                    "MinNot$": round(min_notional, 2),
                    "Ret%": sm["total_return_pct"],
                    "DD%": sm["max_drawdown_pct"],
                    "Sharpe": sm["sharpe_ratio"],
                    "Win%": sm["win_rate_pct"],
                    "PF": sm["profit_factor"],
                    "Trades": sm["trade_count"],
                    "Fees$": sm["total_fees"],
                }
            )

    df_res = pd.DataFrame(rows)
    print("\n=== Config Summary Across All 12 Coins (Real 60-Day 1h/4h Bybit Data) ===")
    agg = (
        df_res.groupby("Config", as_index=False)
        .agg(
            Avg_Ret=("Ret%", "mean"),
            Pos_Coins=("Ret%", lambda x: int((x > 0).sum())),
            Avg_DD=("DD%", "mean"),
            Avg_Sharpe=("Sharpe", "mean"),
            Avg_PF=("PF", "mean"),
            Total_Trades=("Trades", "sum"),
            Avg_Fees=("Fees$", "mean"),
        )
        .sort_values("Avg_Ret", ascending=False)
    )
    print(agg.round(2).to_string(index=False))

    print("\n=== Top Performers by Coin (MTF_20_10 vs MTF_12_7) ===")
    pivot = df_res[df_res["Config"].isin(["MTF_20_10", "MTF_12_7"])].sort_values(["Config", "Ret%"], ascending=[True, False])
    print(pivot.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
