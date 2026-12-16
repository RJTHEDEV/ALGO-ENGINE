"""Parallel 1-Year (365-day) universe screener for liquid Bybit linear perpetuals.

1. Fetches live Bybit instrument filters (tickSize, qtyStep, minOrderQty, lastPrice)
   and keeps only pairs tradable on a small account (min_notional <= $12).
2. Downloads 365 days (8,760 1h bars) concurrently with caching into Parquet.
3. Backtests all candidates in parallel across CPU cores on 1h/4h SupertrendADX.
4. Outputs ranked full-year winners (and optionally writes a JSON report for watchlist update).
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.engine import BacktestConfig, BacktestEngine
from brokers.bybit_adapter import BybitAdapter
from config.settings import Settings
from core.models import AssetClass, Instrument, bars_to_dataframe, utc_now
from data.store import ParquetBarStore
from risk.manager import RiskConfig, RiskManager
from strategy.crypto_algos import SupertrendADXConfig, SupertrendADXStrategy

# 9 already-proven 1-year winners from current watchlist
EXISTING_WINNERS = [
    "UNIUSDT",
    "LDOUSDT",
    "TRXUSDT",
    "FLOWUSDT",
    "TIAUSDT",
    "ONDOUSDT",
    "SOLUSDT",
    "LINKUSDT",
    "ETCUSDT",
]

# Fresh liquid Bybit linear perpetuals to screen over 365 days
CANDIDATE_SYMBOLS = [
    "AVAXUSDT",
    "SUIUSDT",
    "AAVEUSDT",
    "NEARUSDT",
    "OPUSDT",
    "ARBUSDT",
    "ADAUSDT",
    "DOTUSDT",
    "TONUSDT",
    "BCHUSDT",
    "HBARUSDT",
    "INJUSDT",
    "RENDERUSDT",
    "FETUSDT",
    "STXUSDT",
    "ICPUSDT",
    "RUNEUSDT",
    "IMXUSDT",
    "JUPUSDT",
    "ENAUSDT",
    "WIFUSDT",
    "APEUSDT",
    "CHZUSDT",
    "DYDXUSDT",
    "GMXUSDT",
    "GRTUSDT",
    "MKRUSDT",
    "SNXUSDT",
    "SUSHIUSDT",
    "XTZUSDT",
]


def _backtest_one(args: tuple[dict[str, Any], str]) -> dict[str, Any] | None:
    """Worker function for ProcessPoolExecutor."""
    spec, parquet_dir = args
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
        bybit_perp_taker_bps=2.0,
        crypto_slippage_bps=1.0,
    )
    res = BacktestEngine(strat, rm, cfg).run(inst, bars)
    s = res.summary()
    days = (bars[-1].timestamp - bars[0].timestamp).total_seconds() / 86400.0
    bh_pct = (bars[-1].close - bars[0].open) / bars[0].open * 100.0
    return {
        "symbol": inst.symbol,
        "tick_size": spec["tick_size"],
        "qty_step": spec["qty_step"],
        "min_qty": spec["min_qty"],
        "min_notional": spec["min_notional"],
        "days": round(days, 0),
        "bh_pct": round(bh_pct, 1),
        "ret_pct": round(s["total_return_pct"], 2),
        "max_dd_pct": round(s["max_drawdown_pct"], 2),
        "sharpe": round(s["sharpe_ratio"], 2),
        "win_pct": round(s["win_rate_pct"], 1),
        "pf": round(min(s["profit_factor"], 99.9), 2),
        "trades": int(s["trade_count"]),
    }


async def _fetch_specs_and_bars(symbols: list[str], max_min_notional: float = 12.0) -> list[dict[str, Any]]:
    settings = Settings()
    brk = BybitAdapter(settings)
    await brk.connect()
    http = brk._ensure_http()
    store = ParquetBarStore(settings.data_parquet_dir)

    try:
        # 1. Fetch all linear tickers & instrument info in 2 bulk calls
        info_resp = await asyncio.to_thread(http.get_instruments_info, category="linear", limit=1000)
        tick_resp = await asyncio.to_thread(http.get_tickers, category="linear")
        info_map = {item["symbol"]: item for item in info_resp.get("result", {}).get("list", [])}
        price_map = {
            item["symbol"]: float(item.get("lastPrice") or 0.0)
            for item in tick_resp.get("result", {}).get("list", [])
        }

        eligible: list[dict[str, Any]] = []
        for sym in symbols:
            info = info_map.get(sym)
            last_px = price_map.get(sym, 0.0)
            if not info or last_px <= 0 or info.get("status") != "Trading":
                continue
            pf = info.get("priceFilter", {})
            lf = info.get("lotSizeFilter", {})
            tick_size = float(pf.get("tickSize") or 0.001)
            qty_step = float(lf.get("qtyStep") or 0.1)
            min_qty = float(lf.get("minOrderQty") or qty_step)
            min_notional = max(min_qty * last_px, float(lf.get("minNotionalValue") or 5.0))
            if min_notional > max_min_notional:
                print(f"  [SKIP] {sym}: min_notional=${min_notional:.2f} > ${max_min_notional:.0f}")
                continue
            eligible.append(
                {
                    "symbol": sym,
                    "tick_size": tick_size,
                    "qty_step": qty_step,
                    "min_qty": min_qty,
                    "min_notional": round(min_notional, 2),
                }
            )

        print(f"Eligible candidates (min_notional <= ${max_min_notional:.0f}): {len(eligible)}/{len(symbols)}")

        # 2. Download 365 days concurrently (5 at a time)
        sem = asyncio.Semaphore(5)
        end_utc = utc_now()
        target_start = end_utc - timedelta(days=365)

        async def _download_one(spec: dict[str, Any]) -> None:
            async with sem:
                inst = Instrument(
                    symbol=spec["symbol"],
                    exchange="BYBIT",
                    currency="USDT",
                    asset_class=AssetClass.CRYPTO_PERP,
                    tick_size=spec["tick_size"],
                    qty_step=spec["qty_step"],
                    min_qty=spec["min_qty"],
                )
                existing = store.load_dataframe(inst, "1h")
                if not existing.empty and len(existing) >= 8500:
                    return
                try:
                    bars = await brk.fetch_historical_bars(inst, "1h", target_start, end_utc)
                    if bars:
                        store.save_bars(inst, "1h", bars_to_dataframe(bars), merge=True)
                except Exception as exc:
                    print(f"  [ERR] {spec['symbol']}: {exc}")

        await asyncio.gather(*(_download_one(s) for s in eligible))
        return eligible
    finally:
        await brk.disconnect()


def main() -> None:
    eligible = asyncio.run(_fetch_specs_and_bars(CANDIDATE_SYMBOLS, max_min_notional=12.0))
    workers = max(1, min(os.cpu_count() or 4, 8))
    print(f"\nRunning 1-year backtests across {len(eligible)} candidates using {workers} CPU workers...")

    parquet_dir = str(Path("data_store/parquet"))
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(_backtest_one, [(s, parquet_dir) for s in eligible]):
            if res is not None:
                results.append(res)

    results.sort(key=lambda r: r["ret_pct"], reverse=True)
    print("\n" + "=" * 108)
    print(f"NEW 1-YEAR CANDIDATE SCREENING RESULTS ({len(results)} Pairs, 365d, 1h/4h SupertrendADX)")
    print("=" * 108)
    print(
        f"{'Symbol':11s} | {'MinNot':>6s} | {'Days':>4s} | {'Buy&Hold':>9s} | {'Algo Ret':>9s} | "
        f"{'MaxDD':>6s} | {'Sharpe':>6s} | {'Win%':>5s} | {'PF':>5s} | {'Trades':>6s}"
    )
    print("-" * 108)
    for r in results:
        print(
            f"{r['symbol']:11s} | ${r['min_notional']:5.2f} | {r['days']:4.0f} | {r['bh_pct']:+8.1f}% | "
            f"{r['ret_pct']:+8.2f}% | {r['max_dd_pct']:5.2f}% | {r['sharpe']:+6.2f} | "
            f"{r['win_pct']:4.1f}% | {r['pf']:5.2f} | {r['trades']:6d}"
        )

    winners = [r for r in results if r["ret_pct"] > 0 and r["pf"] >= 1.05]
    print("-" * 108)
    print(f"NEW PROFITABLE 1-YEAR WINNERS FOUND: {len(winners)}/{len(results)}")
    out_path = Path("data_store/screen_1year_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved full screening report to {out_path}")


if __name__ == "__main__":
    main()
