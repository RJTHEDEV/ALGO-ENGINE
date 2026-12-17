"""Lightweight background L2 Order Book & Trade Tape Parquet recorder for real tick backtesting.

Subscribes to live Bybit v5 ``orderbook.50`` and ``publicTrade`` streams, downsamples snapshots
to a configurable interval (default 1.0s/symbol to keep disk footprint tiny), and flushes
chronological UTC records into ``ParquetBarStore`` every 60 seconds and on graceful Ctrl+C exit.

Usage:
    python scripts/record_l2.py --symbols SOLUSDT,UNIUSDT,TRXUSDT
    python scripts/record_l2.py --interval 1.0 --duration 3600
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brokers.bybit_adapter import BybitAdapter
from config.settings import Settings
from core.models import AssetClass, Instrument, OrderBookSnapshot, TradeTick
from data.store import ParquetBarStore
from data.streams import LiveStreamManager
from execution.runner import load_watchlist

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("record_l2")


async def record_l2(
    *,
    symbols: list[str] | None = None,
    snapshot_interval_s: float = 1.0,
    flush_interval_s: float = 60.0,
    duration_s: float | None = None,
) -> int:
    settings = Settings()
    store = ParquetBarStore(settings.data_parquet_dir)
    entries = load_watchlist(settings.watchlist_path)

    if symbols:
        wanted = {s.strip().upper() for s in symbols if s.strip()}
        selected = [e.instrument for e in entries if e.instrument.symbol.upper() in wanted]
        # Allow recording symbols not currently in watchlist.yaml
        found = {i.symbol.upper() for i in selected}
        for sym in sorted(wanted - found):
            selected.append(
                Instrument(symbol=sym, exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP)
            )
    else:
        selected = [e.instrument for e in entries if e.broker == "bybit"]

    if not selected:
        logger.error("No symbols selected for L2 recording.")
        return 1

    brk = BybitAdapter(settings)
    await brk.connect()
    stream_mgr = LiveStreamManager(brk)

    inst_map = {inst.symbol: inst for inst in selected}
    snap_buf: dict[str, list[OrderBookSnapshot]] = defaultdict(list)
    tick_buf: dict[str, list[TradeTick]] = defaultdict(list)
    last_snap_ts: dict[str, float] = {}
    totals = {"snaps": 0, "ticks": 0}
    stop_event = asyncio.Event()

    def _on_book(snap: OrderBookSnapshot, _micro: Any) -> None:
        now_m = time.monotonic()
        if now_m - last_snap_ts.get(snap.symbol, 0.0) >= snapshot_interval_s:
            last_snap_ts[snap.symbol] = now_m
            snap_buf[snap.symbol].append(snap)

    def _on_trade(tick: TradeTick, _micro: Any) -> None:
        tick_buf[tick.symbol].append(tick)

    def _flush() -> None:
        flushed_s = 0
        flushed_t = 0
        for sym, inst in inst_map.items():
            if snap_buf[sym]:
                batch = snap_buf[sym]
                snap_buf[sym] = []
                store.save_orderbook_snapshots(inst, batch, merge_existing=True)
                flushed_s += len(batch)
            if tick_buf[sym]:
                tbatch = tick_buf[sym]
                tick_buf[sym] = []
                store.save_trade_ticks(inst, tbatch, merge_existing=True)
                flushed_t += len(tbatch)
        totals["snaps"] += flushed_s
        totals["ticks"] += flushed_t
        if flushed_s or flushed_t:
            logger.info(
                "Flushed %d L2 snapshots & %d trade ticks to Parquet (session total: %d snaps, %d ticks)",
                flushed_s,
                flushed_t,
                totals["snaps"],
                totals["ticks"],
            )

    for inst in selected:
        await stream_mgr.subscribe_orderbook(inst, _on_book, depth=50)
        await stream_mgr.subscribe_trades(inst, _on_trade)

    logger.info(
        "Recording L2 orderbook.50 + publicTrade for %d symbols (interval=%.1fs, flush=%.0fs). Press Ctrl+C to stop.",
        len(selected),
        snapshot_interval_s,
        flush_interval_s,
    )

    loop = asyncio.get_running_loop()

    def _stop(*_args: Any) -> None:
        loop.call_soon_threadsafe(stop_event.set)

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _stop)
        except (NotImplementedError, RuntimeError):
            signal.signal(sig, _stop)

    start_m = time.monotonic()
    try:
        while not stop_event.is_set():
            wait_s = flush_interval_s
            if duration_s is not None:
                rem = duration_s - (time.monotonic() - start_m)
                if rem <= 0:
                    break
                wait_s = min(wait_s, rem)
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=max(0.1, wait_s))
            except asyncio.TimeoutError:
                pass
            _flush()
    finally:
        _flush()
        await brk.disconnect()
        logger.info("L2 recorder stopped cleanly (total: %d snaps, %d ticks).", totals["snaps"], totals["ticks"])
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Record live Bybit L2 order book & trade tape to Parquet.")
    parser.add_argument("--symbols", type=str, default="", help="Comma-separated symbols (default: active watchlist).")
    parser.add_argument("--interval", type=float, default=1.0, help="Snapshot sampling interval in seconds (default: 1.0).")
    parser.add_argument("--flush", type=float, default=60.0, help="Parquet flush interval in seconds (default: 60).")
    parser.add_argument("--duration", type=float, default=None, help="Optional recording duration in seconds.")
    args = parser.parse_args()
    syms = [s.strip() for s in args.symbols.split(",") if s.strip()] if args.symbols else None
    return asyncio.run(
        record_l2(
            symbols=syms,
            snapshot_interval_s=args.interval,
            flush_interval_s=args.flush,
            duration_s=args.duration,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
