"""Tests for execution/state_db.py, execution/runner.py (multi-broker, shutdown, alerts), and main.py CLI."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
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
from data.store import ParquetBarStore
from execution.runner import LiveRunner, WatchlistEntry, WebhookAlerter, load_watchlist
from execution.state_db import StateDB
from main import confirm_live_mode, main as cli_main
from risk.manager import RiskConfig, RiskManager
from strategy.base import BaseStrategy


class _MockExecBroker(BaseBroker):
    def __init__(self, broker_name: str, asset_classes: frozenset[AssetClass], equity: float = 100_000.0) -> None:
        self._name = broker_name
        self._asset_classes = asset_classes
        self.equity = equity
        self.connected = False
        self.healthy = True
        self.submitted_orders: list[OrderRequest] = []
        self.cancel_all_calls: int = 0
        self.broker_positions: list[Position] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def supported_asset_classes(self) -> frozenset[AssetClass]:
        return self._asset_classes

    async def connect(self) -> None:
        self.connected = True

    async def disconnect(self) -> None:
        self.connected = False

    async def health_check(self) -> bool:
        return self.connected and self.healthy

    async def fetch_historical_bars(self, instrument, timeframe, start_utc, end_utc) -> list[Bar]:
        return [
            Bar(
                timestamp=start_utc + timedelta(minutes=15 * i),
                open=100.0 + i * 0.1,
                high=100.2 + i * 0.1,
                low=99.9 + i * 0.1,
                close=100.1 + i * 0.1,
                volume=500.0,
                instrument=instrument,
                timeframe=timeframe,
            )
            for i in range(30)
        ]

    async def subscribe_bars(self, instrument, timeframe, callback: BarCallback) -> None:
        return None

    async def place_order(self, order: OrderRequest) -> OrderResult:
        self.submitted_orders.append(order)
        return OrderResult(
            client_order_id=order.client_order_id,
            broker_order_id=f"{self._name.upper()}-{len(self.submitted_orders)}",
            instrument=order.instrument,
            side=order.side,
            order_type=order.order_type,
            quantity=order.quantity,
            status=OrderStatus.FILLED,
            filled_qty=order.quantity,
            avg_fill_price=150.0,
            commission=1.0,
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
        self.cancel_all_calls += 1
        return 2

    async def get_positions(self) -> list[Position]:
        return list(self.broker_positions)

    async def get_account_balance(self) -> dict[str, Any]:
        return {
            "broker": self._name,
            "account_id": "PAPER",
            "currency": "USD",
            "equity": self.equity,
            "cash": self.equity,
            "buying_power": self.equity,
        }


class _EmitLongStrategy(BaseStrategy):
    @property
    def strategy_id(self) -> str:
        return "emit_long"

    @property
    def timeframes(self) -> tuple[str, ...]:
        return ("1h",)

    def on_bars(self, instrument, bars_by_tf, current_position=None) -> Signal | None:
        row = bars_by_tf["1h"].iloc[-1]
        close = float(row["close"])
        return Signal(
            strategy_id=self.strategy_id,
            instrument=instrument,
            action=SignalAction.LONG,
            timestamp=row["timestamp"].to_pydatetime(),
            target_risk_pct=0.01,
            entry_price=close,
            stop_loss_price=close * 0.98,
        )


def test_load_watchlist_yaml() -> None:
    entries = load_watchlist(Path("config/watchlist.yaml"))
    symbols = {e.instrument.symbol for e in entries}
    brokers = {e.broker for e in entries}
    timeframes = {e.timeframe for e in entries}
    assert len(entries) >= 15
    assert {"FILUSDT", "XRPUSDT", "SOLUSDT", "DOGEUSDT"}.issubset(symbols)
    assert brokers == {"bybit"}
    assert timeframes == {"1h"}


async def test_multi_broker_runner_state_db_alerts_and_graceful_shutdown(tmp_path: Path) -> None:
    posted_alerts: list[tuple[str, dict[str, Any]]] = []
    settings = Settings(
        _env_file=None,
        execution_sqlite_path=tmp_path / "state.db",
        discord_webhook_url="https://discord.example/webhook",
        reconciliation_interval_seconds=60,
        heartbeat_interval_seconds=60,
    )
    alerter = WebhookAlerter(settings, post_fn=lambda url, payload: posted_alerts.append((url, payload)))
    state_db = StateDB(tmp_path / "state.db")

    ibkr = _MockExecBroker("ibkr", frozenset({AssetClass.EQUITY, AssetClass.FUTURE}), equity=100_000.0)
    bybit = _MockExecBroker("bybit", frozenset({AssetClass.CRYPTO_SPOT, AssetClass.CRYPTO_PERP}), equity=50_000.0)

    aapl = Instrument(symbol="AAPL", exchange="SMART", currency="USD", asset_class=AssetClass.EQUITY)
    btc = Instrument(symbol="BTCUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP, tick_size=0.1, qty_step=0.001)
    watchlist = [
        WatchlistEntry(broker="ibkr", instrument=aapl, timeframe="1h"),
        WatchlistEntry(broker="bybit", instrument=btc, timeframe="1h"),
    ]

    risk = RiskManager(RiskConfig(max_daily_loss_pct=0.02, duplicate_order_window_seconds=30))
    runner = LiveRunner(
        settings=settings,
        brokers={"ibkr": ibkr, "bybit": bybit},
        watchlist=watchlist,
        strategy=_EmitLongStrategy(),
        risk_manager=risk,
        state_db=state_db,
        alerter=alerter,
    )

    await runner.start()
    assert ibkr.connected is True
    assert bybit.connected is True
    # Warmup seeding preloaded historical bars into each broker's stream manager
    assert len(runner._streams["ibkr"].get_dataframe(aapl, "1h")) == 30
    assert len(runner._streams["bybit"].get_dataframe(btc, "1h")) == 30

    ts = datetime.now(timezone.utc).replace(hour=1, minute=0, second=0, microsecond=0)
    aapl_bar = Bar(timestamp=ts, open=150, high=151, low=149, close=150, volume=1000, instrument=aapl, timeframe="1h")
    btc_bar = Bar(timestamp=ts, open=60000, high=60500, low=59800, close=60000, volume=10, instrument=btc, timeframe="1h")

    aapl_df = standardize_ohlcv_df(pd.DataFrame([{"timestamp": ts, "open": 150, "high": 151, "low": 149, "close": 150, "volume": 1000}]))
    btc_df = standardize_ohlcv_df(pd.DataFrame([{"timestamp": ts, "open": 60000, "high": 60500, "low": 59800, "close": 60000, "volume": 10}]))

    res_aapl = await runner.handle_bar(aapl_bar, aapl_df)
    res_btc = await runner.handle_bar(btc_bar, btc_df)

    assert res_aapl is not None and len(ibkr.submitted_orders) == 1
    assert res_btc is not None and len(bybit.submitted_orders) == 1

    # Verify StateDB persisted signals, risk decisions, orders, and fills
    assert len(await state_db.get_signals()) == 2
    assert len(await state_db.get_risk_decisions()) == 2
    assert len(await state_db.get_recent_orders()) == 2
    assert len(await state_db.get_fills()) == 2
    assert any("[FILL]" in payload["content"] for _, payload in posted_alerts)

    # Simulate disconnect on Bybit -> DISCONNECT webhook alert fired on heartbeat
    bybit.healthy = False
    await runner.emit_heartbeat()
    assert any("[DISCONNECT]" in payload["content"] for _, payload in posted_alerts)
    bybit.healthy = True

    # Simulate 3% drawdown on IBKR -> KILL_SWITCH webhook alert + cancel_all_orders
    ibkr.equity = 96_000.0
    ts2 = ts + timedelta(hours=1)
    aapl_bar2 = Bar(timestamp=ts2, open=145, high=146, low=144, close=145, volume=1000, instrument=aapl, timeframe="1h")
    aapl_df2 = standardize_ohlcv_df(pd.DataFrame([{"timestamp": ts2, "open": 145, "high": 146, "low": 144, "close": 145, "volume": 1000}]))
    res_blocked = await runner.handle_bar(aapl_bar2, aapl_df2)
    assert res_blocked is None
    assert risk.kill_switch_active is True
    assert any("[KILL_SWITCH]" in payload["content"] for _, payload in posted_alerts)

    # Graceful shutdown cancels open working orders, logs STOPPED heartbeat, and disconnects both brokers
    await runner.stop()
    assert ibkr.connected is False
    assert bybit.connected is False
    assert ibkr.cancel_all_calls >= 1
    assert bybit.cancel_all_calls >= 1
    latest_hb = await state_db.get_latest_heartbeat("ibkr")
    assert latest_hb is not None and latest_hb["status"] == "STOPPED"


def test_cli_live_mode_requires_env_flag_and_confirm_live_prompt() -> None:
    paper_settings = Settings(_env_file=None)
    assert confirm_live_mode(paper_settings, input_fn=lambda _: "CONFIRM LIVE") is False

    live_settings = Settings(
        _env_file=None,
        live_trading=True,
        live_trading_confirmed=True,
        ibkr_port=7496,
        bybit_testnet=False,
    )
    assert confirm_live_mode(live_settings, input_fn=lambda _: "yes") is False
    assert confirm_live_mode(live_settings, input_fn=lambda _: "CONFIRM LIVE") is True

    # Calling cli_main with --mode live and paper settings fails closed with exit code 1
    assert cli_main(["--mode", "live"], input_fn=lambda _: "CONFIRM LIVE", settings=paper_settings) == 1


def test_cli_backtest_mode_runs_and_exports_csv(tmp_path: Path) -> None:
    store = ParquetBarStore(tmp_path / "parquet")
    sol = Instrument(
        symbol="SOLUSDT",
        exchange="BYBIT",
        currency="USDT",
        asset_class=AssetClass.CRYPTO_PERP,
        tick_size=0.01,
        qty_step=0.1,
    )
    n = 40
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC"),
            "open": [150.0 + i * 0.5 for i in range(n)],
            "high": [150.3 + i * 0.5 for i in range(n)],
            "low": [149.8 + i * 0.5 for i in range(n)],
            "close": [150.2 + i * 0.5 for i in range(n)],
            "volume": [1000.0] * n,
        }
    )
    store.save_bars(sol, "1h", df)

    csv_out = tmp_path / "bt_trades.csv"
    settings = Settings(_env_file=None, data_parquet_dir=tmp_path / "parquet")
    code = cli_main(
        ["--mode", "backtest", "--strategy", "starter", "--symbol", "SOLUSDT", "--export-csv", str(csv_out)],
        settings=settings,
    )
    assert code == 0
    assert csv_out.exists()


async def test_concurrent_top_of_hour_bars_never_exceed_max_open_positions(tmp_path: Path) -> None:
    """Simultaneous bar closes must serialize through _order_lock and obey max_open_positions."""
    import asyncio

    settings = Settings(_env_file=None, execution_sqlite_path=tmp_path / "race.db")
    broker = _MockExecBroker("bybit", frozenset({AssetClass.CRYPTO_PERP}), equity=100.0)
    await broker.connect()

    symbols = ["SOLUSDT", "XRPUSDT", "DOGEUSDT", "TIAUSDT", "UNIUSDT"]
    insts = [
        Instrument(symbol=sym, exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP, tick_size=0.01, qty_step=0.1)
        for sym in symbols
    ]
    watchlist = [WatchlistEntry(broker="bybit", instrument=i, timeframe="1h") for i in insts]

    risk = RiskManager(
        RiskConfig(
            max_open_positions=3,
            max_position_notional_usd=50.0,
            max_portfolio_leverage=5.0,
            duplicate_order_window_seconds=0,
        )
    )
    runner = LiveRunner(
        settings=settings,
        brokers={"bybit": broker},
        watchlist=watchlist,
        strategy=_EmitLongStrategy(),
        risk_manager=risk,
        state_db=StateDB(tmp_path / "race.db"),
    )
    await runner._db.initialize()

    ts = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    tasks = []
    for inst in insts:
        bar = Bar(timestamp=ts, open=150.0, high=151.0, low=149.0, close=150.0, volume=100.0, instrument=inst, timeframe="1h")
        df = standardize_ohlcv_df(pd.DataFrame([{"timestamp": ts, "open": 150.0, "high": 151.0, "low": 149.0, "close": 150.0, "volume": 100.0}]))
        tasks.append(runner.handle_bar(bar, df))

    results = await asyncio.gather(*tasks)
    filled = [r for r in results if r is not None]
    assert len(filled) == 3
    assert len(broker.submitted_orders) == 3
    assert len(runner.positions) == 3
