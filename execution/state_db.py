"""Async SQLite state database persisting signals, risk decisions, orders, fills, and heartbeats."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import aiosqlite

from core.models import OrderRequest, OrderResult, OrderStatus, Signal, ensure_utc, utc_now
from risk.manager import RiskDecision


class StateDB:
    """Async SQLite audit and state store using ``aiosqlite``."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def db_path(self) -> Path:
        return self._db_path

    async def initialize(self) -> None:
        """Create schema tables and indexes if they do not exist."""
        async with aiosqlite.connect(self._db_path) as db:
            await db.executescript(
                """
                PRAGMA journal_mode=WAL;

                CREATE TABLE IF NOT EXISTS signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    strategy_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    asset_class TEXT NOT NULL,
                    action TEXT NOT NULL,
                    entry_price REAL,
                    stop_loss_price REAL,
                    target_risk_pct REAL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    timestamp TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS risk_decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    client_order_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    asset_class TEXT NOT NULL,
                    side TEXT NOT NULL,
                    quantity REAL NOT NULL,
                    approved INTEGER NOT NULL,
                    reason TEXT NOT NULL,
                    equity REAL NOT NULL,
                    timestamp TEXT NOT NULL
                );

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
                    limit_price REAL,
                    stop_price REAL,
                    status TEXT NOT NULL,
                    filled_qty REAL NOT NULL DEFAULT 0.0,
                    avg_fill_price REAL NOT NULL DEFAULT 0.0,
                    commission REAL NOT NULL DEFAULT 0.0,
                    strategy_id TEXT NOT NULL DEFAULT '',
                    risk_reason TEXT NOT NULL DEFAULT '',
                    timestamp TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS fills (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    client_order_id TEXT NOT NULL,
                    broker_order_id TEXT,
                    broker TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    asset_class TEXT NOT NULL,
                    side TEXT NOT NULL,
                    filled_qty REAL NOT NULL,
                    avg_fill_price REAL NOT NULL,
                    commission REAL NOT NULL DEFAULT 0.0,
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

                CREATE TABLE IF NOT EXISTS bot_state (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_signals_symbol_ts ON signals (symbol, timestamp);
                CREATE INDEX IF NOT EXISTS idx_orders_client_id ON orders (client_order_id);
                CREATE INDEX IF NOT EXISTS idx_fills_symbol_ts ON fills (symbol, timestamp);
                CREATE INDEX IF NOT EXISTS idx_heartbeats_broker_ts ON heartbeats (broker, timestamp);
                """
            )
            await db.commit()

    async def log_signal(self, signal: Signal, *, timestamp: datetime | None = None) -> None:
        ts = ensure_utc(timestamp) if timestamp is not None else ensure_utc(signal.timestamp)
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                """
                INSERT INTO signals (
                    strategy_id, symbol, asset_class, action, entry_price,
                    stop_loss_price, target_risk_pct, metadata_json, timestamp
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    signal.strategy_id,
                    signal.instrument.symbol,
                    signal.instrument.asset_class.value,
                    signal.action.value,
                    signal.entry_price,
                    signal.stop_loss_price,
                    signal.target_risk_pct,
                    json.dumps(signal.metadata, default=str),
                    ts.isoformat(),
                ),
            )
            await db.commit()

    async def log_risk_decision(
        self,
        *,
        order: OrderRequest,
        decision: RiskDecision,
        equity: float,
        timestamp: datetime | None = None,
    ) -> None:
        ts = ensure_utc(timestamp) if timestamp is not None else utc_now()
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                """
                INSERT INTO risk_decisions (
                    client_order_id, symbol, asset_class, side, quantity,
                    approved, reason, equity, timestamp
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    order.client_order_id,
                    order.instrument.symbol,
                    order.instrument.asset_class.value,
                    order.side.value,
                    order.quantity,
                    1 if decision.approved else 0,
                    decision.reason,
                    equity,
                    ts.isoformat(),
                ),
            )
            await db.commit()

    async def log_order_update(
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
                    side, quantity, order_type, limit_price, stop_price, status,
                    filled_qty, avg_fill_price, commission, strategy_id, risk_reason, timestamp
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    result.limit_price if result and result.limit_price is not None else order.limit_price,
                    result.stop_price if result and result.stop_price is not None else order.stop_price,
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

    async def log_fill(
        self,
        *,
        broker: str,
        result: OrderResult,
        timestamp: datetime | None = None,
    ) -> None:
        ts = ensure_utc(timestamp) if timestamp is not None else ensure_utc(result.timestamp)
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                """
                INSERT INTO fills (
                    client_order_id, broker_order_id, broker, symbol, asset_class,
                    side, filled_qty, avg_fill_price, commission, timestamp
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.client_order_id,
                    result.broker_order_id,
                    broker,
                    result.instrument.symbol,
                    result.instrument.asset_class.value,
                    result.side.value,
                    result.filled_qty,
                    result.avg_fill_price,
                    result.commission,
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

    async def save_state(self, key: str, value: Any, *, timestamp: datetime | None = None) -> None:
        """Persist arbitrary JSON-serializable bot state (e.g., active trailing stops) across restarts."""
        ts = ensure_utc(timestamp) if timestamp is not None else utc_now()
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                """
                INSERT INTO bot_state (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (key, json.dumps(value, default=str), ts.isoformat()),
            )
            await db.commit()

    async def set_state(self, key: str, value: Any, *, timestamp: datetime | None = None) -> None:
        """Alias for ``save_state``."""
        await self.save_state(key, value, timestamp=timestamp)

    async def load_state(self, key: str, default: Any = None) -> Any:
        """Load persisted JSON state by key, returning ``default`` if absent."""
        rows = await self._fetch_rows("SELECT value_json FROM bot_state WHERE key = ?", (key,))
        if not rows:
            return default
        return json.loads(rows[0]["value_json"])

    async def get_signals(self, limit: int = 50) -> list[dict[str, Any]]:
        return await self._fetch_rows("SELECT * FROM signals ORDER BY id DESC LIMIT ?", (limit,))

    async def get_risk_decisions(self, limit: int = 50) -> list[dict[str, Any]]:
        return await self._fetch_rows("SELECT * FROM risk_decisions ORDER BY id DESC LIMIT ?", (limit,))

    async def get_recent_orders(self, limit: int = 50) -> list[dict[str, Any]]:
        return await self._fetch_rows("SELECT * FROM orders ORDER BY id DESC LIMIT ?", (limit,))

    async def get_fills(self, limit: int = 50) -> list[dict[str, Any]]:
        return await self._fetch_rows("SELECT * FROM fills ORDER BY id DESC LIMIT ?", (limit,))

    async def get_reconciliations(self, limit: int = 50) -> list[dict[str, Any]]:
        return await self._fetch_rows("SELECT * FROM reconciliations ORDER BY id DESC LIMIT ?", (limit,))

    async def get_latest_heartbeat(self, broker: str | None = None) -> dict[str, Any] | None:
        if broker is not None:
            rows = await self._fetch_rows(
                "SELECT * FROM heartbeats WHERE broker = ? ORDER BY id DESC LIMIT 1",
                (broker,),
            )
        else:
            rows = await self._fetch_rows("SELECT * FROM heartbeats ORDER BY id DESC LIMIT 1", ())
        return rows[0] if rows else None

    async def _fetch_rows(self, query: str, params: tuple[Any, ...]) -> list[dict[str, Any]]:
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(query, params)
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]
