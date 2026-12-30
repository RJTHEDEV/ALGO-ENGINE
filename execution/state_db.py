"""Async SQLite state database persisting signals, risk decisions, orders, fills, and heartbeats."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import aiosqlite

from core.models import OrderRequest, OrderResult, OrderStatus, Signal, ensure_utc, utc_now
from risk.manager import RiskDecision


class StateDB:
    """Async SQLite audit and state store using ``aiosqlite`` with connection pooling and fill deduplication."""

    def __init__(self, db_path: Path | str, *, persistent: bool = False) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._persistent: bool = persistent
        self._conn: aiosqlite.Connection | None = None
        self._conn_loop: asyncio.AbstractEventLoop | None = None
        self._lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None

    @property
    def db_path(self) -> Path:
        return self._db_path

    def enable_persistent_pool(self) -> None:
        """Enable persistent single-connection WAL pooling for long-lived ``LiveRunner`` sessions."""
        self._persistent = True

    def _get_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not loop:
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        return self._lock

    async def _open_configured_conn(self) -> aiosqlite.Connection:
        conn_ctx = aiosqlite.connect(self._db_path)
        conn_ctx._thread.daemon = True
        conn = await conn_ctx
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA journal_mode=WAL;")
        await conn.execute("PRAGMA synchronous=NORMAL;")
        await conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    async def _get_conn(self) -> tuple[aiosqlite.Connection, bool]:
        """Return ``(connection, should_close_after_op)``."""
        if not self._persistent:
            return await self._open_configured_conn(), True
        loop = asyncio.get_running_loop()
        if self._conn is not None and self._conn_loop is loop:
            return self._conn, False
        if self._conn is not None:
            try:
                if self._conn_loop is not None and self._conn_loop.is_closed():
                    self._conn.stop()
                else:
                    await self._conn.close()
            except Exception:
                pass
            self._conn = None
        conn = await self._open_configured_conn()
        self._conn = conn
        self._conn_loop = loop
        return conn, False

    async def close(self) -> None:
        """Close the pooled SQLite connection cleanly."""
        self._persistent = False
        if self._conn is not None:
            conn = self._conn
            conn_loop = self._conn_loop
            self._conn = None
            self._conn_loop = None
            try:
                if conn_loop is not None and conn_loop.is_closed():
                    conn.stop()
                else:
                    await conn.close()
            except Exception:
                pass

    @asynccontextmanager
    async def _session(self) -> AsyncIterator[aiosqlite.Connection]:
        async with self._get_lock():
            db, close_after = await self._get_conn()
            try:
                yield db
            finally:
                if close_after:
                    await db.close()

    async def initialize(self) -> None:
        """Create schema tables, migrations, and indexes if they do not exist."""
        async with self._session() as db:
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
                    exec_id TEXT,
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

                CREATE TABLE IF NOT EXISTS operator_commands (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    command TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    result_text TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL DEFAULT 'web_cockpit',
                    created_at TEXT NOT NULL,
                    executed_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_operator_commands_status ON operator_commands (status, id);

                CREATE INDEX IF NOT EXISTS idx_signals_symbol_ts ON signals (symbol, timestamp);
                CREATE INDEX IF NOT EXISTS idx_orders_client_id ON orders (client_order_id);
                CREATE INDEX IF NOT EXISTS idx_fills_symbol_ts ON fills (symbol, timestamp);
                CREATE INDEX IF NOT EXISTS idx_fills_broker_order ON fills (broker, broker_order_id);
                CREATE INDEX IF NOT EXISTS idx_heartbeats_broker_ts ON heartbeats (broker, timestamp);
                """
            )
            # Backward-compatible migration for existing SQLite files created before exec_id column
            cursor = await db.execute("PRAGMA table_info(fills)")
            cols = {row[1] for row in await cursor.fetchall()}
            if "exec_id" not in cols:
                await db.execute("ALTER TABLE fills ADD COLUMN exec_id TEXT")
            await db.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_fills_unique_exec "
                "ON fills (broker, exec_id) WHERE exec_id IS NOT NULL AND exec_id != ''"
            )
            await db.commit()

    async def log_signal(self, signal: Signal, *, timestamp: datetime | None = None) -> None:
        ts = ensure_utc(timestamp) if timestamp is not None else ensure_utc(signal.timestamp)
        async with self._session() as db:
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
        async with self._session() as db:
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
        async with self._session() as db:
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
        """Persist an execution fill idempotently across concurrent REST and Private WS callbacks."""
        ts = ensure_utc(timestamp) if timestamp is not None else ensure_utc(result.timestamp)
        raw = result.raw if isinstance(result.raw, dict) else {}
        exec_id = str(raw.get("execId") or raw.get("exec_id") or "").strip() or None
        b_oid = (result.broker_order_id or "").strip() or None

        async with self._session() as db:
            if b_oid:
                cur = await db.execute(
                    "SELECT id, exec_id, filled_qty, commission FROM fills WHERE broker = ? AND broker_order_id = ?",
                    (broker, b_oid),
                )
                existing = await cur.fetchall()
                if exec_id:
                    # Private WS execution with authoritative execId + commission:
                    # 1. Skip if exact execId already stored
                    if any(str(r["exec_id"] or "") == exec_id for r in existing):
                        return
                    # 2. If REST already logged an un-keyed summary row, upgrade it in-place rather than double-counting
                    unkeyed = [r for r in existing if not r["exec_id"]]
                    if unkeyed and abs(float(unkeyed[0]["filled_qty"]) - result.filled_qty) <= 1e-8:
                        await db.execute(
                            """
                            UPDATE fills
                            SET exec_id = ?, avg_fill_price = ?, commission = ?, timestamp = ?
                            WHERE id = ?
                            """,
                            (
                                exec_id,
                                result.avg_fill_price or 0.0,
                                result.commission,
                                ts.isoformat(),
                                unkeyed[0]["id"],
                            ),
                        )
                        await db.commit()
                        return
                else:
                    # Cumulative REST summary (no execId): skip if Private WS/REST already recorded >= filled_qty
                    recorded_qty = sum(float(r["filled_qty"] or 0.0) for r in existing)
                    if recorded_qty >= result.filled_qty - 1e-8:
                        return

            await db.execute(
                """
                INSERT OR IGNORE INTO fills (
                    client_order_id, broker_order_id, exec_id, broker, symbol, asset_class,
                    side, filled_qty, avg_fill_price, commission, timestamp
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.client_order_id,
                    b_oid,
                    exec_id,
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
        async with self._session() as db:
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
        async with self._session() as db:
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
        await self.save_states_batch({key: value}, timestamp=timestamp)

    async def save_states_batch(
        self,
        items: dict[str, Any],
        *,
        timestamp: datetime | None = None,
    ) -> None:
        """Atomically persist multiple ``bot_state`` keys in a single SQLite transaction."""
        if not items:
            return
        ts_iso = (ensure_utc(timestamp) if timestamp is not None else utc_now()).isoformat()
        rows = [(k, json.dumps(v, default=str), ts_iso) for k, v in items.items()]
        async with self._session() as db:
            await db.executemany(
                """
                INSERT INTO bot_state (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                rows,
            )
            await db.commit()

    async def prune_old_records(self, *, keep_days: int = 7, now: datetime | None = None) -> dict[str, int]:
        """Prune high-frequency heartbeats and clean reconciliations older than ``keep_days``.

        Never deletes orders, fills, signals, risk_decisions, or non-zero drift reconciliations.
        """
        cutoff = ((ensure_utc(now) if now is not None else utc_now()) - timedelta(days=max(1, keep_days))).isoformat()
        async with self._session() as db:
            cur1 = await db.execute("DELETE FROM heartbeats WHERE timestamp < ?", (cutoff,))
            cur2 = await db.execute(
                "DELETE FROM reconciliations WHERE discrepancy_count = 0 AND timestamp < ?",
                (cutoff,),
            )
            await db.commit()
            return {"heartbeats_deleted": cur1.rowcount or 0, "reconciliations_deleted": cur2.rowcount or 0}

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

    async def enqueue_operator_command(self, command: str, *, source: str = "web_cockpit") -> int:
        """Queue a local operator command (e.g. ``/lockbe ZEC``, ``/pause``) for ``LiveRunner`` execution."""
        now_iso = utc_now().isoformat()
        async with self._session() as db:
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS operator_commands (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    command TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    result_text TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL DEFAULT 'web_cockpit',
                    created_at TEXT NOT NULL,
                    executed_at TEXT
                )
                """
            )
            cur = await db.execute(
                "INSERT INTO operator_commands (command, status, source, created_at) VALUES (?, 'PENDING', ?, ?)",
                (command.strip(), source.strip() or "web_cockpit", now_iso),
            )
            await db.commit()
            return int(cur.lastrowid or 0)

    async def claim_pending_operator_commands(
        self,
        *,
        limit: int = 10,
        max_age_seconds: int = 120,
    ) -> list[dict[str, Any]]:
        """Atomically claim fresh ``PENDING`` operator commands and expire stale ones."""
        now_dt = utc_now()
        cutoff_iso = (now_dt - timedelta(seconds=max(10, max_age_seconds))).isoformat()
        async with self._session() as db:
            await db.execute(
                "UPDATE operator_commands SET status = 'EXPIRED', result_text = 'Expired while bot was offline', "
                "executed_at = ? WHERE status = 'PENDING' AND created_at < ?",
                (now_dt.isoformat(), cutoff_iso),
            )
            cur = await db.execute(
                "SELECT id, command, source, created_at FROM operator_commands "
                "WHERE status = 'PENDING' ORDER BY id ASC LIMIT ?",
                (limit,),
            )
            rows = [dict(r) for r in await cur.fetchall()]
            if rows:
                ids = [int(r["id"]) for r in rows]
                placeholders = ",".join("?" for _ in ids)
                await db.execute(
                    f"UPDATE operator_commands SET status = 'PROCESSING' WHERE id IN ({placeholders})",
                    tuple(ids),
                )
            await db.commit()
            return rows

    async def complete_operator_command(
        self,
        cmd_id: int,
        *,
        status: str = "DONE",
        result_text: str = "",
    ) -> None:
        async with self._session() as db:
            await db.execute(
                "UPDATE operator_commands SET status = ?, result_text = ?, executed_at = ? WHERE id = ?",
                (status, result_text[:600], utc_now().isoformat(), int(cmd_id)),
            )
            await db.commit()

    async def get_operator_command(self, cmd_id: int) -> dict[str, Any] | None:
        rows = await self._fetch_rows("SELECT * FROM operator_commands WHERE id = ?", (int(cmd_id),))
        return rows[0] if rows else None

    async def _fetch_rows(self, query: str, params: tuple[Any, ...]) -> list[dict[str, Any]]:
        async with self._session() as db:
            cursor = await db.execute(query, params)
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]
