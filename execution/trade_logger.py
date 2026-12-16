"""Async SQLite logger for orders, fills, reconciliations, and system heartbeats."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import aiosqlite

from core.models import OrderRequest, OrderResult, OrderStatus, ensure_utc, utc_now


class TradeLogger:
    """Persists execution audit trail and heartbeats to SQLite via ``aiosqlite``."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)

    async def initialize(self) -> None:
        async with aiosqlite.connect(self._db_path) as db:
            await db.executescript(
                """
                CREATE TABLE IF NOT EXISTS orders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    client_order_id TEXT NOT NULL,
                    broker_order_id TEXT,
                    broker TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    asset_class TEXT NOT NULL,
                    side TEXT NOT NULL,
                    quantity REAL NOT NULL,
                    order_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    filled_qty REAL NOT NULL DEFAULT 0.0,
                    avg_fill_price REAL NOT NULL DEFAULT 0.0,
                    commission REAL NOT NULL DEFAULT 0.0,
                    strategy_id TEXT NOT NULL DEFAULT '',
                    risk_reason TEXT NOT NULL DEFAULT '',
                    timestamp TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS heartbeats (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    component TEXT NOT NULL,
                    broker TEXT NOT NULL,
                    status TEXT NOT NULL,
                    equity REAL NOT NULL DEFAULT 0.0,
                    open_positions INTEGER NOT NULL DEFAULT 0,
                    message TEXT NOT NULL DEFAULT '',
                    timestamp TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS reconciliations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    broker TEXT NOT NULL,
                    discrepancy_count INTEGER NOT NULL,
                    discrepancies_json TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                );
                """
            )
            await db.commit()

    async def log_order(
        self,
        *,
        broker: str,
        order: OrderRequest,
        result: OrderResult | None = None,
        status: OrderStatus | None = None,
        risk_reason: str = "",
        timestamp: datetime | None = None,
    ) -> None:
        ts = ensure_utc(timestamp) if timestamp is not None else utc_now()
        final_status = (result.status if result is not None else status or OrderStatus.PENDING).value
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                """
                INSERT INTO orders (
                    client_order_id, broker_order_id, broker, symbol, asset_class,
                    side, quantity, order_type, status, filled_qty, avg_fill_price,
                    commission, strategy_id, risk_reason, timestamp
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    order.client_order_id,
                    result.broker_order_id if result else None,
                    broker,
                    order.instrument.symbol,
                    order.instrument.asset_class.value,
                    order.side.value,
                    order.quantity,
                    order.order_type.value,
                    final_status,
                    result.filled_qty if result else 0.0,
                    result.avg_fill_price if result else 0.0,
                    result.commission if result else 0.0,
                    order.strategy_id,
                    risk_reason,
                    ts.isoformat(),
                ),
            )
            await db.commit()

    async def log_heartbeat(
        self,
        *,
        component: str,
        broker: str,
        status: str,
        equity: float = 0.0,
        open_positions: int = 0,
        message: str = "",
        timestamp: datetime | None = None,
    ) -> None:
        ts = ensure_utc(timestamp) if timestamp is not None else utc_now()
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                """
                INSERT INTO heartbeats
                    (component, broker, status, equity, open_positions, message, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (component, broker, status, equity, open_positions, message, ts.isoformat()),
            )
            await db.commit()

    async def log_reconciliation(
        self,
        *,
        broker: str,
        discrepancies: list[dict[str, Any]],
        timestamp: datetime | None = None,
    ) -> None:
        ts = ensure_utc(timestamp) if timestamp is not None else utc_now()
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                """
                INSERT INTO reconciliations (broker, discrepancy_count, discrepancies_json, timestamp)
                VALUES (?, ?, ?, ?)
                """,
                (broker, len(discrepancies), json.dumps(discrepancies), ts.isoformat()),
            )
            await db.commit()

    async def get_recent_orders(self, limit: int = 50) -> list[dict[str, Any]]:
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT * FROM orders ORDER BY id DESC LIMIT ?",
                (limit,),
            )
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]

    async def get_latest_heartbeat(self) -> dict[str, Any] | None:
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("SELECT * FROM heartbeats ORDER BY id DESC LIMIT 1")
            row = await cursor.fetchone()
            return dict(row) if row is not None else None
