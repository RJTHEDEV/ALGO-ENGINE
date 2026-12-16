"""Screen 35+ liquid Bybit perpetuals on real 60-day 1h/4h data using SupertrendADX (Maker 2bps)."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
from pathlib import Path
from typing import Any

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

UNIVERSE = [
    # Existing 16
    "FILUSDT", "XRPUSDT", "ICPUSDT", "KASUSDT", "STXUSDT", "WIFUSDT", "APTUSDT", "ETCUSDT",
    "DOGEUSDT", "ALGOUSDT", "LTCUSDT", "UNIUSDT", "SEIUSDT", "ONDOUSDT", "TRXUSDT", "SOLUSDT",
    # Previously fetched strong alts
    "AVAXUSDT", "ADAUSDT", "SUIUSDT", "LINKUSDT", "NEARUSDT", "OPUSDT", "JUPUSDT", "WLDUSDT",
    "TIAUSDT", "ATOMUSDT", "RENDERUSDT",
    # New liquid Bybit perps
    "AAVEUSDT", "CRVUSDT", "FETUSDT", "IMXUSDT", "LDOUSDT", "ORDIUSDT", "PENDLEUSDT",
    "POLUSDT", "PYTHUSDT", "RUNEUSDT", "SANDUSDT", "SNXUSDT", "STRKUSDT", "TONUSDT",
    "GALAUSDT", "GRTUSDT", "MANAUSDT", "CHZUSDT", "FLOWUSDT", "ENSUSDT",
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


async def _fetch_one(sem, bybit: BybitAdapter, store: ParquetBarStore, sym: str, start_utc, end_utc):
    async with sem:
        base = Instrument(symbol=sym, exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP)
        try:
            flt = await bybit.get_instrument_filter(base)
            inst = Instrument(
                symbol=sym,
                exchange="BYBIT",
                currency="USDT",
                asset_class=AssetClass.CRYPTO_PERP,
                tick_size=float(flt.tick_size),
                qty_step=float(flt.qty_step),
                min_qty=float(flt.min_order_qty),
            )
            cached = store.load_dataframe(inst, "1h")
            if len(cached) >= 1200:
                df_1h = cached
            else:
                bars = await bybit.fetch_historical_bars(inst, "1h", start_utc, end_utc)
                df_1h = bars_to_dataframe(bars)
                if len(df_1h) < 1000:
                    return None
                store.save_bars(inst, "1h", df_1h, merge=False)

            min_notional = float(flt.min_order_qty) * float(df_1h["close"].iloc[-1])
            if min_notional > 12.0:
                return None
            return (inst.model_dump(), min_notional)
        except Exception:
            return None


async def _load_all() -> list[tuple[dict[str, Any], float]]:
    s = Settings()
    store = ParquetBarStore(s.data_parquet_dir)
    bybit = BybitAdapter(s)
    end_utc = utc_now()
    start_utc = end_utc - timedelta(days=60)
    sem = asyncio.Semaphore(4)
    await bybit.connect()
    try:
        res = await asyncio.gather(*(_fetch_one(sem, bybit, store, sym, start_utc, end_utc) for sym in UNIVERSE))
    finally:
        await bybit.disconnect()
    return [r for r in res if r is not None]


def _bt_worker(args: tuple[dict[str, Any], float, str]) -> dict[str, Any]:
    inst_dict, min_notional, parquet_dir = args
    inst = Instrument(**inst_dict)
    df_1h = ParquetBarStore(parquet_dir).load_dataframe(inst, "1h")
    df_4h = _resample_4h(df_1h)

    strat = SupertrendADXStrategy(
        SupertrendADXConfig(entry_timeframe="1h", trend_timeframe="4h", st_multiplier=2.5, adx_threshold=20.0)
    )
    risk_cfg = RiskConfig(
        max_risk_per_trade_pct=0.045,
        max_position_equity_pct=0.90,
        max_position_notional_usd=25_000.0,
        max_portfolio_leverage=3.0,
        max_daily_drawdown_pct=0.10,
        max_open_positions=3,
        duplicate_order_window_seconds=0,
    )
    bt_cfg = BacktestConfig(
        initial_capital=20.0,
        bybit_perp_taker_bps=2.0,  # Maker PostOnly
        crypto_slippage_bps=0.0,
        fill_on_next_open=True,
        max_lookback_window=120,
    )
    res = BacktestEngine(strat, RiskManager(risk_cfg), bt_cfg).run(inst, df_1h, htf_bars=df_4h)
    sm = res.summary()
    return {
        "Symbol": inst.symbol,
        "Tick": inst.tick_size,
        "Step": inst.qty_step,
        "MinQty": inst.min_qty,
        "MinNot$": round(min_notional, 2),
        "Ret%": sm["total_return_pct"],
        "DD%": sm["max_drawdown_pct"],
        "Sharpe": sm["sharpe_ratio"],
        "Win%": sm["win_rate_pct"],
        "PF": min(sm["profit_factor"], 10.0),
        "Trades": sm["trade_count"],
        "Fees$": sm["total_fees"],
    }


def main() -> int:
    s = Settings()
    eligible = asyncio.run(_load_all())
    print(f"Loaded {len(eligible)} eligible Bybit perps (min_notional <= $12).", flush=True)

    tasks = [(d, mn, str(s.data_parquet_dir)) for d, mn in eligible]
    workers = min(len(tasks), max(1, (os.cpu_count() or 4) - 1))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_bt_worker, tasks))

    df = pd.DataFrame(rows).sort_values(["Ret%", "Sharpe"], ascending=[False, False])
    out_path = Path("data_store/supertrend_universe_screen.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(df.to_dict(orient="records"), indent=2), encoding="utf-8")

    winners = df[(df["Ret%"] > 0) & (df["Trades"] >= 2)]
    print(f"\n=== SupertrendADX (1h/4h Maker) Universe Screen: {len(winners)} / {len(df)} Profitable ===", flush=True)
    print(df.to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
