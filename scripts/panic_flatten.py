"""Emergency one-command panic flatten: cancels all open orders and flattens all open positions.

Usage:
    python scripts/panic_flatten.py          # Prompts for 'FLATTEN' confirmation
    python scripts/panic_flatten.py --yes    # Immediate execution (no prompt)
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from brokers.base import BaseBroker
from brokers.bybit_adapter import BybitAdapter
from brokers.ibkr_adapter import IBKRAdapter
from config.settings import Settings
from execution.runner import WebhookAlerter, load_watchlist
from execution.state_db import StateDB
from risk.manager import RiskManager


async def panic_flatten_brokers(
    brokers: dict[str, BaseBroker],
    *,
    state_db: StateDB | None = None,
    alerter: WebhookAlerter | None = None,
) -> dict[str, Any]:
    """Cancel all open orders and submit reduce_only MARKET flatten orders on every broker."""
    summary: dict[str, Any] = {}
    if state_db is not None:
        await state_db.initialize()

    for name, brk in brokers.items():
        await brk.connect()
        try:
            try:
                cancelled = await brk.cancel_all_orders(None, include_stop_orders=True)
            except TypeError:
                cancelled = await brk.cancel_all_orders(None)
            positions = await brk.get_positions()
            flatten_orders = RiskManager.build_flatten_orders(positions)

            results = []
            for order in flatten_orders:
                res = await brk.place_order(order)
                results.append(res)
                if state_db is not None:
                    await state_db.log_order_update(
                        broker=brk.name,
                        order=order,
                        result=res,
                        risk_reason="PANIC_FLATTEN",
                    )

            summary[name] = {
                "cancelled_orders": cancelled,
                "flattened_positions": len(results),
            }
            if alerter is not None:
                await alerter.send(
                    "PANIC_FLATTEN",
                    f"{name.upper()}: cancelled {cancelled} orders, flattened {len(results)} positions.",
                )
        finally:
            await brk.disconnect()
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Emergency cancel-all & flatten-all across active brokers.")
    parser.add_argument("--yes", action="store_true", help="Skip interactive confirmation prompt.")
    args = parser.parse_args(argv)

    settings = Settings()
    entries = load_watchlist(settings.watchlist_path)
    active_names = {e.broker.lower() for e in entries}

    if not args.yes:
        print("!" * 64)
        print(f"EMERGENCY PANIC FLATTEN on brokers: {sorted(active_names)}")
        print("This will CANCEL ALL OPEN ORDERS and MARKET-CLOSE ALL POSITIONS.")
        print("!" * 64)
        if input("Type 'FLATTEN' to confirm: ").strip() != "FLATTEN":
            print("Aborted.")
            return 1

    brokers: dict[str, BaseBroker] = {}
    if "ibkr" in active_names:
        brokers["ibkr"] = IBKRAdapter(settings=settings)
    if "bybit" in active_names:
        brokers["bybit"] = BybitAdapter(settings=settings)

    result = asyncio.run(
        panic_flatten_brokers(
            brokers,
            state_db=StateDB(settings.execution_sqlite_path),
            alerter=WebhookAlerter(settings),
        )
    )
    print("\nPanic Flatten Complete:")
    for name, info in result.items():
        print(f"  {name}: cancelled_orders={info['cancelled_orders']}, flattened_positions={info['flattened_positions']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
