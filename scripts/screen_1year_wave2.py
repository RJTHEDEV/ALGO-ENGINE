"""Wave 2 Parallel 1-Year (365-day) Universe Screener to expand watchlist from 13 to 20+ pairs.

1. Queries Bybit live linear perpetuals sorted by 24h USD turnover (highest liquidity first).
2. Excludes all symbols already cached/screened in Wave 1 and filters for min_notional <= $12.
3. Downloads 365 days (8,760 1h bars) concurrently for the top 40 most liquid untested pairs.
4. Backtests all 40 in parallel across CPU cores on 1h/4h SupertrendADX (2bps Maker, 8% Soft Throttle).
5. Saves results to data_store/screen_1year_wave2.json so the top 7+ new winners can be added to watchlist.yaml.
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

# Stablecoins / synthetic indices to skip
SKIP_PREFIXES = ("USDC", "USDE", "FDUSD", "DAI", "TUSD", "BUSD", "PAXG", "XAUT")


def _backtest_one(args: tuple[dict[str, Any], str]) -> dict[str, Any] | None:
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
    # Require at least ~300 days (7200 hourly bars) so we only pick full-year proven coins
    if len(bars) < 7200:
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
        "turnover_24h_m": round(spec["turnover_24h"] / 1e6, 1),
        "days": round(days, 0),
        "bh_pct": round(bh_pct, 1),
        "ret_pct": round(s["total_return_pct"], 2),
        "max_dd_pct": round(s["max_drawdown_pct"], 2),
        "sharpe": round(s["sharpe_ratio"], 2),
        "win_pct": round(s["win_rate_pct"], 1),
        "pf": round(min(s["profit_factor"], 99.9), 2),
        "trades": int(s["trade_count"]),
    }


async def _discover_and_download(top_n: int = 40, max_min_notional: float = 12.0) -> list[dict[str, Any]]:
    settings = Settings()
    store = ParquetBarStore(settings.data_parquet_dir)
    already_cached = {p.parent.name.upper() for p in Path("data_store/parquet/crypto_perp").glob("*/1h.parquet")}

    brk = BybitAdapter(settings)
    await brk.connect()
    http = brk._ensure_http()
    try:
        info_resp = await asyncio.to_thread(http.get_instruments_info, category="linear", limit=1000)
        tick_resp = await asyncio.to_thread(http.get_tickers, category="linear")
        info_map = {item["symbol"]: item for item in info_resp.get("result", {}).get("list", [])}

        candidates: list[dict[str, Any]] = []
        for t in tick_resp.get("result", {}).get("list", []):
            sym = str(t.get("symbol", "")).upper()
            if not sym.endswith("USDT") or sym in already_cached or sym.startswith(SKIP_PREFIXES):
                continue
            info = info_map.get(sym)
            if not info or info.get("status") != "Trading":
                continue
            last_px = float(t.get("lastPrice") or 0.0)
            turnover = float(t.get("turnover24h") or 0.0)
            if last_px <= 0 or turnover < 2_000_000:  # At least $2M/day volume for clean L2 fills
                continue
            pf = info.get("priceFilter", {})
            lf = info.get("lotSizeFilter", {})
            tick_size = float(pf.get("tickSize") or 0.001)
            qty_step = float(lf.get("qtyStep") or 0.1)
            min_qty = float(lf.get("minOrderQty") or qty_step)
            min_notional = max(min_qty * last_px, float(lf.get("minNotionalValue") or 5.0))
            if min_notional > max_min_notional:
                continue
            candidates.append(
                {
                    "symbol": sym,
                    "tick_size": tick_size,
                    "qty_step": qty_step,
                    "min_qty": min_qty,
                    "min_notional": round(min_notional, 2),
                    "turnover_24h": turnover,
                }
            )

        candidates.sort(key=lambda c: c["turnover_24h"], reverse=True)
        selected = candidates[:top_n]
        print(f"Selected top {len(selected)} untested liquid Bybit perps (min_notional <= ${max_min_notional:.0f}, vol >= $2M/d)...")

        sem = asyncio.Semaphore(6)
        end_utc = utc_now()
        target_start = end_utc - timedelta(days=365)

        async def _dl(spec: dict[str, Any]) -> None:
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
                try:
                    bars = await brk.fetch_historical_bars(inst, "1h", target_start, end_utc)
                    if bars:
                        store.save_bars(inst, "1h", bars_to_dataframe(bars), merge=True)
                except Exception as exc:
                    print(f"  [ERR] {spec['symbol']}: {exc}")

        await asyncio.gather(*(_dl(s) for s in selected))
        return selected
    finally:
        await brk.disconnect()


def main() -> None:
    selected = asyncio.run(_discover_and_download(top_n=40, max_min_notional=12.0))
    workers = max(1, min(os.cpu_count() or 4, 12))
    print(f"\nBacktesting {len(selected)} Wave-2 candidates over 365 days using {workers} CPU workers...")

    parquet_dir = str(Path("data_store/parquet"))
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(_backtest_one, [(s, parquet_dir) for s in selected]):
            if res is not None:
                results.append(res)

    results.sort(key=lambda r: r["ret_pct"], reverse=True)
    print("\n" + "=" * 116)
    print(f"WAVE-2 1-YEAR SCREENING RESULTS ({len(results)} Full-Year Liquid Pairs, 1h/4h SupertrendADX)")
    print("=" * 116)
    print(
        f"{'Symbol':14s} | {'Vol24h':>7s} | {'MinNot':>6s} | {'Buy&Hold':>9s} | {'Algo Ret':>9s} | "
        f"{'MaxDD':>6s} | {'Sharpe':>6s} | {'Win%':>5s} | {'PF':>5s} | {'Trades':>6s}"
    )
    print("-" * 116)
    for r in results:
        print(
            f"{r['symbol']:14s} | ${r['turnover_24h_m']:5.1f}M | ${r['min_notional']:5.2f} | {r['bh_pct']:+8.1f}% | "
            f"{r['ret_pct']:+8.2f}% | {r['max_dd_pct']:5.2f}% | {r['sharpe']:+6.2f} | "
            f"{r['win_pct']:4.1f}% | {r['pf']:5.2f} | {r['trades']:6d}"
        )

    winners = [r for r in results if r["ret_pct"] > 0 and r["pf"] >= 1.05]
    print("-" * 116)
    print(f"NEW PROFITABLE 1-YEAR WINNERS FOUND IN WAVE 2: {len(winners)}/{len(results)}")
    out_path = Path("data_store/screen_1year_wave2.json")
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved Wave-2 report to {out_path}")


if __name__ == "__main__":
    main()
