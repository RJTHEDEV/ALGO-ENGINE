"""Tests for Parquet/SQLite storage, TradeLogger, and LiveRunner risk gating & reconciliation."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from brokers.base import BarCallback, BaseBroker
from config.settings import Settings
from core.models import (
    AssetClass,
    Bar,
    Instrument,
    OrderRequest,
    OrderResult,
    OrderStatus,
    Position,
    Signal,
    SignalAction,
    standardize_ohlcv_df,
)
from data.storage import ParquetOHLCVStore, SQLiteMarketStore
from execution.runner import LiveRunner
from execution.trade_logger import TradeLogger
from risk.manager import RiskConfig, RiskManager
from strategy.base import BaseStrategy


class _FakeBroker(BaseBroker):
    def __init__(self, equity: float = 100_000.0) -> None:
        self._connected = False
        self._equity = equity
        self.submitted_orders: list[OrderRequest] = []
        self.broker_positions: list[Position] = []

    @property
    def name(self) -> str:
        return "fake_paper"

    @property
    def supported_asset_classes(self) -> frozenset[AssetClass]:
        return frozenset({AssetClass.EQUITY, AssetClass.CRYPTO_PERP})

    async def connect(self) -> None:
        self._connected = True

    async def disconnect(self) -> None:
        self._connected = False

    async def health_check(self) -> bool:
        return self._connected

    async def fetch_historical_bars(self, instrument, timeframe, start_utc, end_utc) -> list[Bar]:
        return []

    async def subscribe_bars(self, instrument, timeframe, callback: BarCallback) -> None:
        return None

    async def place_order(self, order: OrderRequest) -> OrderResult:
        self.submitted_orders.append(order)
        return OrderResult(
            client_order_id=order.client_order_id,
            broker_order_id=f"BRK-{len(self.submitted_orders)}",
            instrument=order.instrument,
            side=order.side,
            order_type=order.order_type,
            quantity=order.quantity,
            status=OrderStatus.FILLED,
            filled_qty=order.quantity,
            avg_fill_price=150.0,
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
        return 0

    async def get_positions(self) -> list[Position]:
        return list(self.broker_positions)

    async def get_account_balance(self) -> dict[str, Any]:
        return {
            "broker": self.name,
            "account_id": "PAPER-001",
            "currency": "USD",
            "equity": self._equity,
            "cash": self._equity,
            "buying_power": self._equity,
        }


class _AlwaysLongStrategy(BaseStrategy):
    @property
    def strategy_id(self) -> str:
        return "always_long"

    @property
    def timeframes(self) -> tuple[str, ...]:
        return ("15m",)

    def on_bars(self, instrument, bars_by_tf, current_position=None) -> Signal | None:
        ts = bars_by_tf["15m"]["timestamp"].iloc[-1].to_pydatetime()
        close = float(bars_by_tf["15m"]["close"].iloc[-1])
        return Signal(
            strategy_id=self.strategy_id,
            instrument=instrument,
            action=SignalAction.LONG,
            timestamp=ts,
            entry_price=close,
            stop_loss=close * 0.98,
        )


def test_parquet_store_roundtrip_preserves_utc(tmp_path: Path) -> None:
    store = ParquetOHLCVStore(tmp_path / "parquet")
    aapl = Instrument(symbol="AAPL", exchange="SMART", currency="USD", asset_class=AssetClass.EQUITY)
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=3, freq="15min", tz="UTC"),
            "open": [100.0, 101.0, 102.0],
            "high": [101.0, 102.0, 103.0],
            "low": [99.0, 100.0, 101.0],
            "close": [100.5, 101.5, 102.5],
            "volume": [10.0, 20.0, 30.0],
        }
    )
    store.save_bars(aapl, "15m", df)
    loaded = store.load_bars(aapl, "15m")
    assert len(loaded) == 3
    assert str(loaded["timestamp"].dtype) == "datetime64[ns, UTC]"


async def test_sqlite_market_store_upsert_and_load(tmp_path: Path) -> None:
    store = SQLiteMarketStore(tmp_path / "market.db")
    await store.initialize()
    eth = Instrument(symbol="ETHUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP)
    bar = Bar(
        timestamp=datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc),
        open=3000.0,
        high=3050.0,
        low=2990.0,
        close=3020.0,
        volume=123.4,
        instrument=eth,
        timeframe="15m",
    )
    await store.upsert_bar(bar)
    loaded = await store.load_bars("ETHUSDT", AssetClass.CRYPTO_PERP, "15m")
    assert len(loaded) == 1
    assert loaded.iloc[0]["close"] == 3020.0
    assert str(loaded["timestamp"].dtype) == "datetime64[ns, UTC]"


async def test_live_runner_enforces_risk_gate_reconciliation_and_heartbeat(tmp_path: Path) -> None:
    settings = Settings(_env_file=None)
    broker = _FakeBroker(equity=100_000.0)
    logger = TradeLogger(tmp_path / "trades.db")
    await logger.initialize()
    await broker.connect()

    risk = RiskManager(RiskConfig(max_daily_drawdown_pct=0.03, duplicate_order_window_seconds=30))
    aapl = Instrument(symbol="AAPL", exchange="SMART", currency="USD", asset_class=AssetClass.EQUITY)
    runner = LiveRunner(
        settings=settings,
        broker=broker,
        strategy=_AlwaysLongStrategy(),
        risk_manager=risk,
        trade_logger=logger,
        instruments={"AAPL": aapl},
    )

    ts = datetime(2026, 3, 1, 15, 0, tzinfo=timezone.utc)
    bar = Bar(
        timestamp=ts,
        open=150.0,
        high=151.0,
        low=149.0,
        close=150.0,
        volume=1000.0,
        instrument=aapl,
        timeframe="15m",
    )
    df = standardize_ohlcv_df(
        pd.DataFrame(
            [
                {
                    "timestamp": ts,
                    "open": 150.0,
                    "high": 151.0,
                    "low": 149.0,
                    "close": 150.0,
                    "volume": 1000.0,
                }
            ]
        )
    )

    res1 = await runner.handle_bar(bar, df)
    assert res1 is not None
    assert len(broker.submitted_orders) == 1

    res2 = await runner.handle_bar(bar, df)
    assert res2 is None
    assert len(broker.submitted_orders) == 1

    orders = await logger.get_recent_orders()
    assert len(orders) == 2
    assert orders[0]["status"] == OrderStatus.REJECTED.value

    broker.broker_positions = [Position(instrument=aapl, quantity=10.0, avg_entry_price=150.0)]
    discrepancies = await runner.reconcile_once()
    assert len(discrepancies) == 1
    assert runner.positions["AAPL"].quantity == 10.0

    await runner.emit_heartbeat()
    hb = await logger.get_latest_heartbeat()
    assert hb is not None
    assert hb["broker"] == "fake_paper"
    assert hb["open_positions"] == 1
