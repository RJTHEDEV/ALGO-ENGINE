"""Unit & async integration tests for TelegramController remote operations."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from brokers.base import BaseBroker
from config.settings import Settings
from core.models import (
    AssetClass,
    Bar,
    Instrument,
    OrderRequest,
    OrderResult,
    OrderStatus,
    Position,
    Side,
    Signal,
    SignalAction,
)
from execution.runner import LiveRunner, WatchlistEntry
from execution.state_db import StateDB
from execution.telegram_control import TelegramController
from risk.manager import RiskConfig, RiskManager
from strategy.base import BaseStrategy


class _RemoteMockBroker(BaseBroker):
    def __init__(self) -> None:
        self.placed: list[OrderRequest] = []
        self.cancelled = 0
        self.open_positions: list[Position] = []

    @property
    def name(self) -> str:
        return "bybit"

    @property
    def supported_asset_classes(self) -> frozenset[AssetClass]:
        return frozenset({AssetClass.CRYPTO_PERP})

    async def connect(self) -> None:
        pass

    async def disconnect(self) -> None:
        pass

    async def health_check(self) -> bool:
        return True

    async def fetch_historical_bars(self, *args: Any, **kwargs: Any) -> list[Bar]:
        return []

    async def subscribe_bars(self, *args: Any, **kwargs: Any) -> None:
        pass

    async def subscribe_private_executions(self, callback: Any) -> None:
        pass

    async def amend_order(self, broker_order_id, instrument, *, new_price=None, new_quantity=None) -> OrderResult:
        return OrderResult(
            client_order_id=broker_order_id,
            broker_order_id=broker_order_id,
            instrument=instrument,
            side=Side.BUY,
            status=OrderStatus.SUBMITTED,
        )

    async def cancel_all_orders(self, instrument: Any = None, *, include_stop_orders: bool = False) -> int:
        self.cancelled += 1
        return 2

    async def get_positions(self) -> list[Position]:
        return list(self.open_positions)

    async def get_account_balance(self) -> dict[str, Any]:
        return {"equity": 500.0}

    async def place_order(self, order: OrderRequest) -> OrderResult:
        self.placed.append(order)
        if order.reduce_only:
            self.open_positions = [p for p in self.open_positions if p.instrument.symbol != order.instrument.symbol]
        return OrderResult(
            client_order_id=order.client_order_id,
            broker_order_id=f"TG-{len(self.placed)}",
            instrument=order.instrument,
            side=order.side,
            order_type=order.order_type,
            quantity=order.quantity,
            status=OrderStatus.FILLED,
            filled_qty=order.quantity,
            avg_fill_price=100.0,
            timestamp=order.timestamp,
        )


class _DummyLongStrat(BaseStrategy):
    @property
    def strategy_id(self) -> str:
        return "dummy_long"

    @property
    def timeframes(self) -> tuple[str, ...]:
        return ("1h",)

    @property
    def lookback_bars(self) -> int:
        return 1

    def on_bars(self, instrument: Instrument, bars_by_tf: dict[str, pd.DataFrame], current_position: Position | None = None) -> Signal | None:
        df = bars_by_tf["1h"]
        return Signal(
            strategy_id=self.strategy_id,
            instrument=instrument,
            action=SignalAction.LONG,
            timestamp=df["timestamp"].iloc[-1].to_pydatetime(),
            entry_price=float(df["close"].iloc[-1]),
            stop_loss_price=float(df["close"].iloc[-1]) * 0.95,
        )


@pytest.mark.asyncio
async def test_telegram_rejects_unauthorized_chat_and_handles_commands(tmp_path: Path) -> None:
    inst = Instrument(symbol="SOLUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP, tick_size=0.01, qty_step=0.1)
    broker = _RemoteMockBroker()
    pos = Position(instrument=inst, quantity=-2.0, avg_entry_price=100.0, market_price=98.0, unrealized_pnl=4.0, stop_loss=104.0, liq_price=150.0)
    broker.open_positions = [pos]

    settings = Settings(
        _env_file=None,
        execution_sqlite_path=tmp_path / "tg.db",
        telegram_bot_token="123456:FAKE_TOKEN",
        telegram_chat_id="999999",
    )
    db = StateDB(tmp_path / "tg.db")
    await db.initialize()

    runner = LiveRunner(
        settings=settings,
        brokers={"bybit": broker},
        watchlist=[WatchlistEntry(broker="bybit", instrument=inst, timeframe="1h")],
        strategy=_DummyLongStrat(),
        risk_manager=RiskManager(RiskConfig.from_settings(settings)),
        state_db=db,
    )
    runner._broker_equities["bybit"] = 500.0
    runner._positions["SOLUSDT"] = pos

    sent_messages: list[str] = []

    def _mock_post(url: str, json: dict[str, Any], timeout: int = 10) -> Any:
        sent_messages.append(json["text"])
        return {"ok": True}

    ctrl = TelegramController(settings, runner, post_fn=_mock_post)

    # 1. Unauthorized chat_id is strictly ignored
    res_unauth = await ctrl.handle_update({"message": {"chat": {"id": 111111}, "text": "/flatten CONFIRM"}})
    assert res_unauth is None
    assert len(sent_messages) == 0
    assert len(broker.placed) == 0

    # 2. Authorized /status & /positions
    status_reply = await ctrl.handle_update({"message": {"chat": {"id": 999999}, "text": "/status"}})
    assert status_reply is not None and "$500.00" in status_reply and "1/3" in status_reply

    pos_reply = await ctrl.handle_update({"message": {"chat": {"id": 999999}, "text": "/positions"}})
    assert pos_reply is not None and "SOLUSDT SHORT 2" in pos_reply and "SL 104" in pos_reply

    # 3. /pause blocks new entry signals in handle_bar; /resume restores them
    await ctrl.handle_update({"message": {"chat": {"id": 999999}, "text": "/pause"}})
    assert runner.entries_paused is True
    ts = datetime(2026, 1, 1, 1, 0, tzinfo=timezone.utc)
    bar = Bar(timestamp=ts, open=100, high=101, low=99, close=100, volume=100, instrument=inst, timeframe="1h")
    df = pd.DataFrame([{"timestamp": ts, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 100.0}])
    assert await runner.handle_bar(bar, df) is None
    assert len(broker.placed) == 0

    await ctrl.handle_update({"message": {"chat": {"id": 999999}, "text": "/resume"}})
    assert runner.entries_paused is False

    # 4. /flatten without CONFIRM only warns; /flatten CONFIRM cancels & closes all positions
    warn_reply = await ctrl.handle_update({"message": {"chat": {"id": 999999}, "text": "/flatten"}})
    assert warn_reply is not None and "CONFIRM" in warn_reply
    assert len(broker.placed) == 0

    flat_reply = await ctrl.handle_update({"message": {"chat": {"id": 999999}, "text": "/flatten CONFIRM"}})
    assert flat_reply is not None and "FLATTEN COMPLETE" in flat_reply
    assert broker.cancelled == 1
    assert len(broker.placed) == 1
    assert broker.placed[0].reduce_only is True
    assert broker.placed[0].side == Side.BUY
    assert runner.entries_paused is True


@pytest.mark.asyncio
async def test_telegram_inline_buttons_scorecard_and_close_single_symbol(tmp_path: Path) -> None:
    inst = Instrument(symbol="TIAUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP, tick_size=0.0001, qty_step=0.1)
    broker = _RemoteMockBroker()

    class _MockHTTP:
        def get_closed_pnl(self, **kwargs: Any) -> dict[str, Any]:
            return {"result": {"list": [{"closedPnl": "2.50"}, {"closedPnl": "-0.50"}]}}

    broker._ensure_http = lambda: _MockHTTP()  # type: ignore[attr-defined]
    pos = Position(instrument=inst, quantity=-50.0, avg_entry_price=0.23, market_price=0.22, unrealized_pnl=0.50, stop_loss=0.24)
    broker.open_positions = [pos]

    settings = Settings(
        _env_file=None,
        execution_sqlite_path=tmp_path / "tg2.db",
        telegram_bot_token="123456:FAKE_TOKEN",
        telegram_chat_id="999999",
    )
    db = StateDB(tmp_path / "tg2.db")
    await db.initialize()

    runner = LiveRunner(
        settings=settings,
        brokers={"bybit": broker},
        watchlist=[WatchlistEntry(broker="bybit", instrument=inst, timeframe="1h")],
        strategy=_DummyLongStrat(),
        risk_manager=RiskManager(RiskConfig.from_settings(settings)),
        state_db=db,
    )
    runner._positions["TIAUSDT"] = pos

    posted: list[dict[str, Any]] = []
    ctrl = TelegramController(settings, runner, post_fn=lambda url, json, timeout=10: posted.append({"url": url, "json": json}))

    # 1. Unauthorized inline button tap ignored
    assert await ctrl.handle_update({"callback_query": {"id": "cb1", "message": {"chat": {"id": 111}}, "data": "/pause"}}) is None

    # 2. Authorized inline button tap for /scorecard
    sc_reply = await ctrl.handle_update({"callback_query": {"id": "cb2", "message": {"chat": {"id": 999999}}, "data": "/scorecard"}})
    assert sc_reply is not None and "$+2.00" in sc_reply and "1W / 1L" in sc_reply

    # 3. /close TIA (short symbol without USDT suffix) surgically closes TIAUSDT
    close_reply = await ctrl.handle_update({"message": {"chat": {"id": 999999}, "text": "/close TIA"}})
    assert close_reply is not None and "CLOSED TIAUSDT" in close_reply
    assert len(broker.placed) == 1
    assert broker.placed[0].reduce_only is True
    assert broker.placed[0].instrument.symbol == "TIAUSDT"
