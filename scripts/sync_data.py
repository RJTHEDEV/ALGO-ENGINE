"""One-command incremental Parquet data sync & gap-health check for config/watchlist.yaml.

Usage:
    python scripts/sync_data.py --days 60
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import timedelta
from pathlib import Path

from rich.console import Console
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from brokers.base import BaseBroker
from brokers.bybit_adapter import BybitAdapter
from brokers.ibkr_adapter import IBKRAdapter
from config.settings import Settings
from core.models import bars_to_dataframe, utc_now
from data.store import ParquetBarStore, detect_gaps
from execution.runner import load_watchlist


async def _sync(days: int) -> int:
    settings = Settings()
    entries = load_watchlist(settings.watchlist_path)
    store = ParquetBarStore(settings.data_parquet_dir)
    active_names = {e.broker.lower() for e in entries}

    brokers: dict[str, BaseBroker] = {}
    if "bybit" in active_names:
        brokers["bybit"] = BybitAdapter(settings=settings)
    if "ibkr" in active_names:
        brokers["ibkr"] = IBKRAdapter(settings=settings)

    for brk in brokers.values():
        await brk.connect()

    table = Table(title=f"Market Data Sync & Gap Health Check ({len(entries)} Symbols)")
    table.add_column("Symbol", style="bold")
    table.add_column("Broker")
    table.add_column("TF")
    table.add_column("Bars", justify="right")
    table.add_column("Start UTC", style="dim")
    table.add_column("End UTC", style="dim")
    table.add_column("Missing", justify="right")
    table.add_column("Health")

    end_utc = utc_now()
    try:
        for entry in entries:
            inst = entry.instrument
            tf = entry.timeframe
            brk = brokers[entry.broker]

            existing = store.load_dataframe(inst, tf)
            target_start = end_utc - timedelta(days=days)

            try:
                if existing.empty:
                    new_bars = await brk.fetch_historical_bars(inst, tf, target_start, end_utc)
                    if new_bars:
                        store.save_bars(inst, tf, bars_to_dataframe(new_bars), merge=True)
                else:
                    # 1. Backfill earlier history if requested --days reaches before cached start
                    existing_start = existing["timestamp"].iloc[0].to_pydatetime()
                    if target_start < existing_start - timedelta(hours=2):
                        older_bars = await brk.fetch_historical_bars(
                            inst, tf, target_start, existing_start + timedelta(hours=1)
                        )
                        if older_bars:
                            store.save_bars(inst, tf, bars_to_dataframe(older_bars), merge=True)

                    # 2. Forward-sync latest candles up to now
                    existing_end = existing["timestamp"].iloc[-1].to_pydatetime()
                    newer_bars = await brk.fetch_historical_bars(
                        inst, tf, existing_end - timedelta(hours=2), end_utc
                    )
                    if newer_bars:
                        store.save_bars(inst, tf, bars_to_dataframe(newer_bars), merge=True)

                full_df = store.load_dataframe(inst, tf)
                report = detect_gaps(full_df, tf)
                start_s = str(full_df["timestamp"].iloc[0])[:16] if not full_df.empty else "-"
                end_s = str(full_df["timestamp"].iloc[-1])[:16] if not full_df.empty else "-"
                status = "[green]CLEAN[/green]" if report.is_clean else f"[yellow]{report.total_missing_candles} GAPS[/yellow]"
                table.add_row(
                    inst.symbol,
                    entry.broker,
                    tf,
                    str(len(full_df)),
                    start_s,
                    end_s,
                    str(report.total_missing_candles),
                    status,
                )
            except Exception as exc:
                table.add_row(inst.symbol, entry.broker, tf, "-", "-", "-", "-", f"[red]ERR: {exc}[/red]")
    finally:
        for brk in brokers.values():
            await brk.disconnect()

    Console().print(table)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Incrementally sync watchlist Parquet data and run gap checks.")
    parser.add_argument("--days", type=int, default=60, help="Initial backfill lookback in days (default: 60).")
    args = parser.parse_args()
    return asyncio.run(_sync(args.days))


if __name__ == "__main__":
    raise SystemExit(main())
