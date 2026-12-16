"""Screen 25 additional liquid Bybit perps on real 60-day 1h/4h data for MTF_20_10."""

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
from strategy.mtf_trend_breakout import MTFTrendBreakoutConfig, MTFTrendBreakoutStrategy

NEW_CANDIDATES = [
    "DOTUSDT",
    "ATOMUSDT",
    "LTCUSDT",
    "UNIUSDT",
    "FILUSDT",
    "ICPUSDT",
    "ETCUSDT",
    "HBARUSDT",
    "XLMUSDT",
    "ALGOUSDT",
    "VETUSDT",
    "RENDERUSDT",
    "INJUSDT",
    "TIAUSDT",
    "SEIUSDT",
    "TONUSDT",
    "TRXUSDT",
    "WLDUSDT",
    "ONDOUSDT",
    "STXUSDT",
    "KASUSDT",
    "ENAUSDT",
    "JUPUSDT",
    "WIFUSDT",
    "BONKUSDT",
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


async def _fetch_one(
    sem: asyncio.Semaphore,
    bybit: BybitAdapter,
    store: ParquetBarStore,
    sym: str,
    start_utc,
    end_utc,
):
    async with sem:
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
            if len(df_1h) < 1000:
                return None
            min_notional = float(flt.min_order_qty) * float(df_1h["close"].iloc[-1])
            if min_notional > 10.0:
                return None
            store.save_bars(inst, "1h", df_1h, merge=False)
            return (inst, df_1h, min_notional)
        except Exception:
            return None


async def _fetch_all(days: int = 60):
    s = Settings()
    store = ParquetBarStore(s.data_parquet_dir)
    bybit = BybitAdapter(s)
    end_utc = utc_now()
    start_utc = end_utc - timedelta(days=days)
    sem = asyncio.Semaphore(4)

    await bybit.connect()
    try:
        results = await asyncio.gather(
            *(_fetch_one(sem, bybit, store, sym, start_utc, end_utc) for sym in NEW_CANDIDATES)
        )
    finally:
        await bybit.disconnect()
    return [r for r in results if r is not None]


def main() -> int:
    s = Settings()
    loaded = asyncio.run(_fetch_all(days=60))
    print(f"Successfully loaded {len(loaded)} eligible Bybit perps (min_notional <= $10).", flush=True)

    rows = []
    for inst, df_1h, min_notional in loaded:
        df_4h = _resample_4h(df_1h)
        strat = MTFTrendBreakoutStrategy(
            MTFTrendBreakoutConfig(
                entry_timeframe="1h",
                trend_timeframe="4h",
                breakout_lookback=20,
                exit_lookback=10,
            )
        )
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
                "Symbol": inst.symbol,
                "Tick": inst.tick_size,
                "Step": inst.qty_step,
                "MinQty": inst.min_qty,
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

    df_res = pd.DataFrame(rows).sort_values("Ret%", ascending=False)
    print("\n=== All 25 Screened Candidates (MTF_20_10, 60-Day Real 1h/4h Bybit Data) ===", flush=True)
    print(df_res.to_string(index=False), flush=True)

    winners = df_res[df_res["Ret%"] > 0]
    print(f"\nProfitable new candidates: {len(winners)} / {len(df_res)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
