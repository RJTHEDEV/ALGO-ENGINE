"""Read-only live verification for Bybit L2 orderbook.50, publicTrade tape, REST resync, and Binance lead-lag."""

from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brokers.bybit_adapter import BybitAdapter
from config.settings import Settings
from core.models import AssetClass, Instrument
from data.lead_lag import CrossVenueLeadLagWatcher
from data.streams import LiveStreamManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


async def verify_l2(symbol: str = "SOLUSDT", seconds: float = 8.0) -> int:
    settings = Settings()
    brk = BybitAdapter(settings)
    await brk.connect()

    inst = Instrument(
        symbol=symbol,
        exchange="BYBIT",
        currency="USDT",
        asset_class=AssetClass.CRYPTO_PERP,
        tick_size=0.01,
        qty_step=0.1,
    )

    try:
        # 1. Verify REST L2 snapshot
        rest_snap = await brk.fetch_orderbook_snapshot(inst, depth=50)
        print(
            f"[REST L2 OK] {symbol} uid={rest_snap.update_id} "
            f"bid={rest_snap.best_bid} ({rest_snap.best_bid_size}) "
            f"ask={rest_snap.best_ask} ({rest_snap.best_ask_size}) "
            f"spread={rest_snap.spread_bps:.2f}bps obi5={rest_snap.imbalance(5):+.3f} "
            f"levels={len(rest_snap.bids)}/{len(rest_snap.asks)}"
        )

        # 2. Verify live WebSocket L2 orderbook.50 + publicTrade + Binance lead-lag
        mgr = LiveStreamManager(brk)
        book_updates = 0
        trade_updates = 0

        def _on_book(_snap, _micro) -> None:
            nonlocal book_updates
            book_updates += 1

        def _on_trade(_tick, _micro) -> None:
            nonlocal trade_updates
            trade_updates += 1

        await mgr.subscribe_orderbook(inst, _on_book, depth=50)
        await mgr.subscribe_trades(inst, _on_trade)

        watcher = CrossVenueLeadLagWatcher(
            [symbol],
            local_mid_provider=lambda sym: (
                b.mid_price if (b := mgr.get_orderbook(sym)) is not None else None
            ),
            on_dislocation=mgr.set_lead_lag_dislocation,
        )
        await watcher.start()
        await asyncio.sleep(seconds)
        await watcher.stop()

        live_snap = mgr.get_orderbook(symbol)
        micro = mgr.get_microstructure(symbol)
        stale = mgr.is_feed_stale(symbol)
        book_obj = mgr._orderbooks.get(symbol)
        gaps = book_obj.gap_count if book_obj else -1

        print(
            f"[WS L2 SUMMARY] updates={book_updates} | trades={trade_updates} | "
            f"stale={stale} | gaps={gaps}"
        )
        if live_snap is not None:
            print(
                f"[LIVE BOOK] uid={live_snap.update_id} bid={live_snap.best_bid} "
                f"ask={live_snap.best_ask} spread={live_snap.spread_bps:.2f}bps "
                f"obi5={live_snap.imbalance(5):+.3f}"
            )
        if micro is not None:
            print(
                f"[MICROSTATE] obi={micro.obi:+.3f} cvd={micro.cvd:+.2f} "
                f"intensity={micro.trade_intensity:.2f}/s vpin={micro.vpin:.3f} "
                f"tox={micro.toxicity_score:.3f} lead_lag={micro.lead_lag_dislocation_bps:+.2f}bps"
            )
        print(f"[BINANCE BBO] {watcher.get_external_bbo(symbol)}")

        return 0 if (book_updates > 0 and not stale and live_snap is not None) else 1
    finally:
        await brk.disconnect()


if __name__ == "__main__":
    sym = sys.argv[1].upper() if len(sys.argv) > 1 else "SOLUSDT"
    raise SystemExit(asyncio.run(verify_l2(sym)))
