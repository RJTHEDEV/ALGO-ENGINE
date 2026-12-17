"""Screen 16 liquid, affordable US stocks & ETFs via live IBKR Gateway over 1 year (1h bars).

1. Connects read-only to IBKR using a dedicated client_id (+55) so it never collides.
2. Fetches 365 days of 1h bars for each symbol and caches to ParquetBarStore.
3. Backtests all symbols on 1h/4h SupertrendADX (Long-Only for cash accounts + Long/Short for margin)
   with realistic IBKR Pro Tiered commissions ($0.005/share, $0.35 min) and 2 bps slippage.
"""

from __future__ import annotations

import asyncio
import logging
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

logging.getLogger("ib_async").setLevel(logging.CRITICAL)
logging.getLogger("eventkit").setLevel(logging.CRITICAL)

from backtest.engine import BacktestConfig, BacktestEngine
from brokers.ibkr_adapter import IBKRAdapter
from config.settings import Settings
from core.models import AssetClass, Instrument, bars_to_dataframe, utc_now
from data.store import ParquetBarStore
from risk.manager import RiskConfig, RiskManager
from strategy.crypto_algos import SupertrendADXConfig, SupertrendADXStrategy

IBKR_SYMBOLS: list[str] = [
    "F",
    "SOFI",
    "NU",
    "INTC",
    "VALE",
    "BAC",
    "T",
    "MARA",
    "RIOT",
    "CLF",
    "SNAP",
    "AAL",
    "SLV",
    "GDX",
    "XLF",
    "SPY",
]


def _backtest_equity(args: tuple[str, str]) -> dict[str, Any] | None:
    sym, parquet_dir = args
    inst = Instrument(
        symbol=sym,
        exchange="SMART",
        currency="USD",
        asset_class=AssetClass.EQUITY,
        tick_size=0.01,
        qty_step=1.0,
        min_qty=1.0,
    )
    store = ParquetBarStore(Path(parquet_dir))
    bars = store.load_bars(inst, "1h")
    if len(bars) < 300:
        return None

    def _run(allow_short: bool) -> dict[str, Any]:
        strat = SupertrendADXStrategy(
            SupertrendADXConfig(
                entry_timeframe="1h",
                trend_timeframe="4h",
                st_multiplier=2.5,
                adx_threshold=20.0,
                allow_short=allow_short,
            )
        )
        rm = RiskManager(
            RiskConfig(
                max_risk_per_trade_pct=0.03,
                max_position_notional_usd=50_000.0,
                max_position_equity_pct=0.90,
                max_portfolio_leverage=1.0 if not allow_short else 2.0,
                max_daily_drawdown_pct=0.05,
            )
        )
        cfg = BacktestConfig(
            initial_capital=1_000.0,
            max_lookback_window=200,
            equity_commission_per_share=0.005,
            equity_min_commission=0.35,  # IBKR Pro Tiered minimum
            equity_slippage_bps=2.0,
        )
        return BacktestEngine(strat, rm, cfg).run(inst, bars).summary()

    s_long = _run(False)
    s_both = _run(True)
    last_px = bars[-1].close
    bh_pct = (bars[-1].close - bars[0].open) / bars[0].open * 100.0
    return {
        "symbol": sym,
        "bars": len(bars),
        "price": round(last_px, 2),
        "bh_pct": round(bh_pct, 1),
        "lo_ret": round(s_long["total_return_pct"], 2),
        "lo_dd": round(s_long["max_drawdown_pct"], 2),
        "lo_pf": round(min(s_long["profit_factor"], 20.0), 2),
        "lo_trades": int(s_long["trade_count"]),
        "ls_ret": round(s_both["total_return_pct"], 2),
        "ls_dd": round(s_both["max_drawdown_pct"], 2),
        "ls_pf": round(min(s_both["profit_factor"], 20.0), 2),
        "ls_trades": int(s_both["trade_count"]),
    }


async def _fetch_all() -> list[str]:
    settings = Settings()
    ib_settings = settings.model_copy(update={"ibkr_client_id": settings.ibkr_client_id + 55})
    brk = IBKRAdapter(settings=ib_settings, max_reconnect_attempts=2)
    store = ParquetBarStore(settings.data_parquet_dir)
    fetched: list[str] = []

    await brk.connect()
    end_utc = utc_now()
    start_utc = end_utc - timedelta(days=365)
    try:
        for sym in IBKR_SYMBOLS:
            inst = Instrument(symbol=sym, exchange="SMART", currency="USD", asset_class=AssetClass.EQUITY)
            existing = store.load_dataframe(inst, "1h")
            if len(existing) >= 1200:
                print(f"  [CACHE] {sym}: {len(existing)} bars")
                fetched.append(sym)
                continue
            try:
                bars = await asyncio.wait_for(
                    brk.fetch_historical_bars(inst, "1h", start_utc, end_utc),
                    timeout=25.0,
                )
                if bars:
                    store.save_bars(inst, "1h", bars_to_dataframe(bars), merge=True)
                    print(f"  [OK]    {sym}: {len(bars)} bars (latest=${bars[-1].close:.2f})")
                    fetched.append(sym)
                else:
                    print(f"  [EMPTY] {sym}")
            except Exception as exc:
                print(f"  [SKIP]  {sym}: {exc}")
            await asyncio.sleep(0.5)
    finally:
        await brk.disconnect()
    return fetched


def main() -> None:
    print(f"Fetching 1-year 1h bars from IBKR Gateway for {len(IBKR_SYMBOLS)} liquid stocks/ETFs...")
    fetched = asyncio.run(_fetch_all())
    if not fetched:
        print("No IBKR bars fetched. Ensure IB Gateway is open.")
        return

    workers = max(1, min(os.cpu_count() or 4, 8))
    parquet_dir = str(Path("data_store/parquet"))
    print(f"\nBacktesting {len(fetched)} IBKR equities/ETFs on {workers} CPU cores (IBKR Pro Tiered $0.35 min)...")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for r in pool.map(_backtest_equity, [(s, parquet_dir) for s in fetched]) if r is not None]

    rows.sort(key=lambda r: max(r["lo_ret"], r["ls_ret"]), reverse=True)
    print("\n" + "=" * 114)
    print("IBKR 1-YEAR AFFORDABLE EQUITIES & ETFs BACKTEST (1h/4h SupertrendADX, $1,000/pair, $0.35 min comm)")
    print("=" * 114)
    print(
        f"{'Symbol':7s} | {'Price':>7s} | {'B&H':>7s} | {'LongOnly':>9s} {'DD':>6s} {'PF':>5s} {'Tr':>3s} | "
        f"{'Long/Shrt':>9s} {'DD':>6s} {'PF':>5s} {'Tr':>3s}"
    )
    print("-" * 114)
    for r in rows:
        print(
            f"{r['symbol']:7s} | ${r['price']:6.2f} | {r['bh_pct']:+6.1f}% | "
            f"{r['lo_ret']:+8.2f}% {r['lo_dd']:5.1f}% {r['lo_pf']:5.2f} {r['lo_trades']:3d} | "
            f"{r['ls_ret']:+8.2f}% {r['ls_dd']:5.1f}% {r['ls_pf']:5.2f} {r['ls_trades']:3d}"
        )


if __name__ == "__main__":
    main()
