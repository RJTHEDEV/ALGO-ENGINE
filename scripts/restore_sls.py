"""One-shot safety utility to attach protective 2.5x ATR server-side stop-losses to any unprotected Bybit positions."""

from __future__ import annotations

import asyncio
import sys
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brokers.bybit_adapter import BybitAdapter
from config.settings import Settings
from core.models import bars_to_dataframe, utc_now
from execution.trailing_stop import _compute_atr


async def main() -> int:
    settings = Settings()
    brk = BybitAdapter(settings)
    await brk.connect()
    try:
        positions = await brk.get_positions()
        unprotected = [p for p in positions if not p.is_flat and not p.stop_loss]
        if not unprotected:
            print("All open Bybit positions already have active server-side stop-losses.")
            return 0

        end_utc = utc_now()
        start_utc = end_utc - timedelta(hours=40)
        for pos in unprotected:
            bars = await brk.fetch_historical_bars(pos.instrument, "1h", start_utc, end_utc)
            df = bars_to_dataframe(bars)
            atr = _compute_atr(df, 14)
            mark = pos.market_price or pos.avg_entry_price
            dist = atr * 2.5 if atr > 0 else mark * 0.025
            # Cap SL distance to a sensible 1.5%-4.5% band around mark price
            dist = max(mark * 0.015, min(dist, mark * 0.045))
            sl_price = (mark - dist) if pos.quantity > 0 else (mark + dist)
            ok = await brk.modify_position_sl(pos.instrument, sl_price)
            side = "LONG" if pos.quantity > 0 else "SHORT"
            status = "RESTORED" if ok else "FAILED"
            print(f"[{status}] {pos.instrument.symbol} ({side}) mark={mark:.5g} -> server-side SL={sl_price:.5g} ({dist / mark * 100:.2f}% away)")
        return 0
    finally:
        await brk.disconnect()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
