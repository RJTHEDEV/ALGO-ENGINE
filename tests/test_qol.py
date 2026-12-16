"""Unit tests for Quality of Life (QoL) tooling: rotating logs, dashboard snapshot, and panic flatten."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from brokers.base import BarCallback, BaseBroker
from config.logging_setup import setup_logging
from core.models import (
    AssetClass,
    Bar,
    Instrument,
    OrderRequest,
    OrderResult,
    OrderStatus,
    Position,
    Side,
)
from execution.state_db import StateDB
from scripts.dashboard import main as dashboard_main
from scripts.panic_flatten import panic_flatten_brokers


class _PanicMockBroker(BaseBroker):
    def __init__(self, positions: list[Position]) -> None:
        self._positions = positions
        self.cancelled = False
        self.placed: list[OrderRequest] = []
        self.connected = False

    @property
    def name(self) -> str:
        return "mock_bybit"

    @property
    def supported_asset_classes(self) -> frozenset[AssetClass]:
        return frozenset({AssetClass.CRYPTO_PERP})

    async def connect(self) -> None:
        self.connected = True

    async def disconnect(self) -> None:
        self.connected = False

    async def health_check(self) -> bool:
        return self.connected

    async def fetch_historical_bars(self, instrument, timeframe, start_utc, end_utc) -> list[Bar]:
        return []

    async def subscribe_bars(self, instrument, timeframe, callback: BarCallback) -> None:
        return None

    async def place_order(self, order: OrderRequest) -> OrderResult:
        self.placed.append(order)
        return OrderResult(
            client_order_id=order.client_order_id,
            broker_order_id=f"PF-{len(self.placed)}",
            instrument=order.instrument,
            side=order.side,
            order_type=order.order_type,
            quantity=order.quantity,
            status=OrderStatus.FILLED,
            filled_qty=order.quantity,
            avg_fill_price=50.0,
        )

    async def amend_order(self, broker_order_id, instrument, *, new_price=None, new_quantity=None) -> OrderResult:
        return OrderResult(
            client_order_id=broker_order_id,
            broker_order_id=broker_order_id,
            instrument=instrument,
            side=Side.BUY,
            limit_price=new_price,
            quantity=new_quantity or 0.0,
            status=OrderStatus.SUBMITTED,
        )

    async def subscribe_private_executions(self, callback) -> None:
        return None

    async def cancel_all_orders(self, instrument: Optional[Instrument] = None) -> int:
        self.cancelled = True
        return 3

    async def get_positions(self) -> list[Position]:
        return list(self._positions)

    async def get_account_balance(self) -> dict[str, Any]:
        return {"equity": 20.0}


def test_setup_logging_creates_rotating_log_file(tmp_path: Path) -> None:
    log_path = setup_logging(level="INFO", log_dir=tmp_path / "logs", filename="test_bot.log")
    logging.getLogger("qol_test").info("hello rotating log")
    for h in logging.getLogger().handlers:
        h.flush()
    assert log_path.exists()
    assert "hello rotating log" in log_path.read_text(encoding="utf-8")


async def test_panic_flatten_cancels_orders_and_flattens_positions(tmp_path: Path) -> None:
    sol = Instrument(symbol="SOLUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP, tick_size=0.01, qty_step=0.1)
    xrp = Instrument(symbol="XRPUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP, tick_size=0.0001, qty_step=0.1)
    broker = _PanicMockBroker(
        [
            Position(instrument=sol, quantity=0.5, avg_entry_price=55.0),
            Position(instrument=xrp, quantity=-10.0, avg_entry_price=0.73),
        ]
    )
    db = StateDB(tmp_path / "panic.db")
    summary = await panic_flatten_brokers({"bybit": broker}, state_db=db)

    assert summary["bybit"]["cancelled_orders"] == 3
    assert summary["bybit"]["flattened_positions"] == 2
    assert broker.cancelled is True
    assert broker.connected is False
    sides = {o.instrument.symbol: (o.side, o.reduce_only) for o in broker.placed}
    assert sides["SOLUSDT"] == (Side.SELL, True)
    assert sides["XRPUSDT"] == (Side.BUY, True)
    assert len(await db.get_recent_orders()) == 2


def test_dashboard_once_renders_cleanly(tmp_path: Path) -> None:
    import asyncio

    async def _seed() -> None:
        db = StateDB(tmp_path / "dash.db")
        await db.initialize()
        await db.log_heartbeat(component="LiveRunner", broker="bybit", status="OK", equity=20.5, open_positions=1)

    asyncio.run(_seed())
    code = dashboard_main(["--once", "--db", str(tmp_path / "dash.db")])
    assert code == 0
