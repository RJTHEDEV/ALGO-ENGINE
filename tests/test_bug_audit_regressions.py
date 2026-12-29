"""Regression tests for full-codebase & live-log bug audit fixes."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from brokers.base import BarCallback, BaseBroker
from brokers.bybit_adapter import BybitAdapter
from config.settings import Settings
from core.models import (
    AssetClass,
    Bar,
    Instrument,
    OrderBookLevel,
    OrderBookSnapshot,
    OrderRequest,
    OrderResult,
    OrderStatus,
    OrderType,
    Position,
    PrivateExecutionEvent,
    Side,
    Signal,
    SignalAction,
    standardize_ohlcv_df,
)
from data.streams import LiveStreamManager, LocalOrderBook
from execution.runner import LiveRunner, WatchlistEntry, WebhookAlerter
from execution.state_db import StateDB
from execution.telegram_control import TelegramController
from risk.manager import RiskConfig, RiskManager
from strategy.base import BaseStrategy
from strategy.multi_pod import MultiPodStrategy


def _make_df(n: int = 30, close: float = 100.0) -> pd.DataFrame:
    base = datetime(2026, 12, 23, 0, 0, tzinfo=timezone.utc)
    rows = [
        {
            "timestamp": base + timedelta(hours=i),
            "open": close - 0.5,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": 500.0,
        }
        for i in range(n)
    ]
    return standardize_ohlcv_df(pd.DataFrame(rows))


class _AuditMockBroker(BaseBroker):
    def __init__(self) -> None:
        self.placed: list[OrderRequest] = []
        self.positions_list: list[Position] = []
        self.closed_pnl_rows: list[dict[str, Any]] = []
        self.bar_sub_count = 0
        self.ob_sub_count = 0
        self.mid_bid = 100.0
        self.mid_ask = 100.02

    @property
    def name(self) -> str:
        return "bybit"

    @property
    def supported_asset_classes(self) -> frozenset[AssetClass]:
        return frozenset({AssetClass.CRYPTO_PERP})

    async def connect(self) -> None:
        return None

    async def disconnect(self) -> None:
        return None

    async def health_check(self) -> bool:
        return True

    async def fetch_historical_bars(self, instrument, timeframe, start_utc, end_utc) -> list[Bar]:
        return []

    async def subscribe_bars(self, instrument, timeframe, callback: BarCallback) -> None:
        self.bar_sub_count += 1
        self._bar_cb = callback

    async def subscribe_orderbook(self, instrument, callback, *, depth=50) -> None:
        self.ob_sub_count += 1

    async def subscribe_trades(self, instrument, callback) -> None:
        return None

    async def subscribe_private_executions(self, callback) -> None:
        return None

    async def amend_order(
        self,
        broker_order_id: str,
        instrument: Instrument,
        *,
        new_price: float | None = None,
        new_quantity: float | None = None,
    ) -> OrderResult:
        return OrderResult(
            client_order_id=broker_order_id,
            broker_order_id=broker_order_id,
            instrument=instrument,
            side=Side.BUY,
            order_type=OrderType.LIMIT,
            quantity=new_quantity or 1.0,
            limit_price=new_price,
            status=OrderStatus.SUBMITTED,
        )

    async def fetch_orderbook_snapshot(self, instrument, *, depth=50) -> OrderBookSnapshot:
        return OrderBookSnapshot(
            symbol=instrument.symbol,
            timestamp_utc=datetime.now(timezone.utc),
            update_id=42,
            bids=(OrderBookLevel(price=self.mid_bid, size=50.0),),
            asks=(OrderBookLevel(price=self.mid_ask, size=50.0),),
        )

    async def modify_position_sl(self, instrument: Instrument, stop_loss: float) -> bool:
        self.last_sl = stop_loss
        return True

    async def place_order(self, order: OrderRequest) -> OrderResult:
        self.placed.append(order)
        return OrderResult(
            client_order_id=order.client_order_id,
            broker_order_id=f"OID-{len(self.placed)}",
            instrument=order.instrument,
            side=order.side,
            order_type=order.order_type,
            quantity=order.quantity,
            limit_price=order.limit_price,
            status=OrderStatus.FILLED,
            filled_qty=order.quantity,
            avg_fill_price=order.limit_price or self.mid_bid,
        )

    async def cancel_all_orders(self, instrument=None, *, include_stop_orders: bool = False) -> int:
        return 1

    async def get_positions(self) -> list[Position]:
        return list(self.positions_list)

    async def get_account_balance(self) -> dict[str, Any]:
        return {"equity": 65.0, "cash": 65.0, "buying_power": 195.0}

    def _ensure_http(self) -> Any:
        rows = self.closed_pnl_rows

        class _H:
            def get_closed_pnl(self, **kwargs: Any) -> dict[str, Any]:
                return {"result": {"list": list(rows)}}

        return _H()


class _NoopStrategy(BaseStrategy):
    @property
    def strategy_id(self) -> str:
        return "multipod_v2"

    @property
    def timeframes(self) -> tuple[str, ...]:
        return ("1h",)

    def on_bars(self, instrument, bars_by_tf, current_position=None) -> Signal | None:
        return None


@pytest.mark.asyncio
async def test_no_phantom_close_receipt_on_inflight_or_stale_closed_pnl(tmp_path: Path) -> None:
    inst = Instrument(
        symbol="RIVERUSDT",
        exchange="BYBIT",
        currency="USDT",
        asset_class=AssetClass.CRYPTO_PERP,
        tick_size=0.001,
        qty_step=0.1,
        min_qty=0.1,
    )
    brk = _AuditMockBroker()
    # Stale 3-day-old closed PnL record on Bybit
    now = datetime.now(timezone.utc)
    stale_ms = int((now - timedelta(days=3)).timestamp() * 1000)
    brk.closed_pnl_rows = [
        {
            "symbol": "RIVERUSDT",
            "orderId": "old-order-1",
            "closedPnl": "-1.85",
            "avgExitPrice": "3.100",
            "updatedTime": str(stale_ms),
        }
    ]

    alerts: list[tuple[str, dict[str, Any]]] = []
    settings = Settings(
        _env_file=None,
        execution_sqlite_path=tmp_path / "audit1.db",
        telegram_bot_token="123:FAKE",
        telegram_chat_id="999",
    )
    db = StateDB(tmp_path / "audit1.db")
    await db.initialize()
    runner = LiveRunner(
        settings=settings,
        brokers={"bybit": brk},
        watchlist=[WatchlistEntry(broker="bybit", instrument=inst, timeframe="1h")],
        strategy=_NoopStrategy(),
        risk_manager=RiskManager(RiskConfig.from_settings(settings)),
        state_db=db,
        alerter=WebhookAlerter(settings, post_fn=lambda u, p: alerts.append((u, p))),
    )
    runner._running = True

    # 1. Simulate optimistic in-flight maker reservation + Bybit 0-qty private WS echo during cancel
    dummy_order = OrderRequest(instrument=inst, side=Side.BUY, order_type=OrderType.LIMIT, limit_price=4.0, quantity=2.0)
    runner._inflight_orders["RIVERUSDT"] = dummy_order
    runner._optimistic_reservations.add("RIVERUSDT")
    runner._positions["RIVERUSDT"] = Position(
        instrument=inst,
        quantity=2.0,
        avg_entry_price=4.0,
        market_price=4.0,
        updated_at=now,
    )

    await runner._on_private_execution(
        PrivateExecutionEvent(
            broker="bybit",
            event_type="position",
            symbol="RIVERUSDT",
            timestamp_utc=now,
            position_qty=0.0,
        )
    )
    # In-flight reservation must NOT be popped and must NOT emit a phantom close receipt!
    assert "RIVERUSDT" in runner.positions
    await asyncio.sleep(0.05)
    assert alerts == []
    assert runner._alpha_decay.export_state() == {}

    # 2. Even if _inflight_orders already cleared millisecond earlier, unfilled _optimistic_reservations must not emit
    runner._inflight_orders.pop("RIVERUSDT", None)
    await runner._on_private_execution(
        PrivateExecutionEvent(
            broker="bybit",
            event_type="position",
            symbol="RIVERUSDT",
            timestamp_utc=now,
            position_qty=0.0,
        )
    )
    await asyncio.sleep(0.05)
    assert alerts == []
    assert runner._alpha_decay.export_state() == {}

    # 3. Genuine confirmed position closes, while Bybit get_closed_pnl only has the 3-day-old loss (-$1.85):
    # must reject the 3-day-old row and compute from actual position (+0.40 profit) instead of poisoning CUSUM!
    real_open = Position(
        instrument=inst,
        quantity=2.0,
        avg_entry_price=4.00,
        market_price=4.20,
        updated_at=now - timedelta(minutes=20),
    )
    runner._positions["RIVERUSDT"] = real_open
    await runner._emit_trade_closed_receipt("bybit", real_open, settle_delay_seconds=0.0)
    assert len(alerts) == 1
    assert "$+0.40" in alerts[0][1]["text"]  # Rejected stale -$1.85 from 3 days ago!
    await db.close()


@pytest.mark.asyncio
async def test_l2_resync_apply_snapshot_and_watchdog_listener_dedup(tmp_path: Path) -> None:
    inst = Instrument(
        symbol="VVVUSDT",
        exchange="BYBIT",
        currency="USDT",
        asset_class=AssetClass.CRYPTO_PERP,
        tick_size=0.001,
        qty_step=0.01,
        min_qty=0.01,
    )
    brk = _AuditMockBroker()

    # Direct positional OrderBookSnapshot accepted by LocalOrderBook.apply_snapshot
    snap = await brk.fetch_orderbook_snapshot(inst)
    local_book = LocalOrderBook("VVVUSDT")
    applied = local_book.apply_snapshot(snap)
    assert not local_book.is_stale
    assert applied.best_bid == 100.0

    # LiveStreamManager resync + reconnect subscription reset without listener duplication
    sm = LiveStreamManager(brk)
    calls = 0

    async def _listener(_b: Bar, _df: pd.DataFrame) -> None:
        nonlocal calls
        calls += 1

    await sm.subscribe(inst, "1h", _listener)
    await sm.subscribe(inst, "1h", _listener)  # Duplicate registration ignored
    sm.reset_subscriptions()
    await sm.subscribe(inst, "1h", _listener)  # Reconnect re-subscribes broker WS without duplicating listener
    assert brk.bar_sub_count == 2

    bar = Bar(
        timestamp=datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc),
        open=100.0,
        high=101.0,
        low=99.0,
        close=100.5,
        volume=10.0,
        instrument=inst,
        timeframe="1h",
    )
    await sm._on_bar(bar)
    assert calls == 1  # Fired exactly ONCE, not 3x!

    settings = Settings(_env_file=None, execution_sqlite_path=tmp_path / "l2.db", enable_l2_streams=True)
    db = StateDB(tmp_path / "l2.db")
    await db.initialize()
    runner = LiveRunner(
        settings=settings,
        brokers={"bybit": brk},
        watchlist=[WatchlistEntry(broker="bybit", instrument=inst, timeframe="1h")],
        strategy=_NoopStrategy(),
        risk_manager=RiskManager(RiskConfig.from_settings(settings)),
        state_db=db,
    )
    await runner._subscribe_entry_streams(WatchlistEntry(broker="bybit", instrument=inst, timeframe="1h"), resync_l2=True)
    assert not runner._streams["bybit"].is_feed_stale("VVVUSDT")
    assert runner._streams["bybit"].get_orderbook("VVVUSDT") is not None
    await db.close()


@pytest.mark.asyncio
async def test_bybit_get_positions_fractional_qty_step_and_kill_switch_flatten() -> None:
    class _FractionalBybitHTTP:
        def get_instruments_info(self, **kwargs: Any) -> dict[str, Any]:
            return {
                "result": {
                    "list": [
                        {
                            "symbol": "VVVUSDT",
                            "priceFilter": {"tickSize": "0.001"},
                            "lotSizeFilter": {"qtyStep": "0.01", "minOrderQty": "0.01"},
                        }
                    ]
                }
            }

        def get_positions(self, **kwargs: Any) -> dict[str, Any]:
            return {
                "result": {
                    "list": [
                        {
                            "symbol": "VVVUSDT",
                            "side": "Buy",
                            "size": "0.28",
                            "avgPrice": "30.998",
                            "markPrice": "32.500",
                            "unrealisedPnl": "0.42",
                            "stopLoss": "31.030",
                        },
                        {
                            "symbol": "BCHUSDT",
                            "side": "Sell",
                            "size": "0.18",
                            "avgPrice": "450.25",
                            "markPrice": "448.10",
                            "unrealisedPnl": "0.38",
                            "stopLoss": "0",
                        },
                    ]
                }
            }

        def cancel_all_orders(self, **kwargs: Any) -> dict[str, Any]:
            return {"result": {"list": []}}

        def place_order(self, **kwargs: Any) -> dict[str, Any]:
            return {"retCode": 0, "result": {"orderId": f"FLAT-{kwargs['symbol']}"}}

    settings = Settings(_env_file=None, bybit_testnet=True, live_trading=False)
    adapter = BybitAdapter(settings, http_client=_FractionalBybitHTTP())
    positions = await adapter.get_positions()
    assert len(positions) == 2

    by_sym = {p.instrument.symbol: p for p in positions}
    assert by_sym["VVVUSDT"].instrument.qty_step == 0.01
    assert by_sym["VVVUSDT"].instrument.tick_size == 0.001
    # BCHUSDT wasn't in get_instruments_info -> decimal fallback infers 0.01 step so 0.18 never rounds to 0.0!
    assert by_sym["BCHUSDT"].instrument.qty_step == 0.01

    rm = RiskManager(RiskConfig())
    rm.trip_kill_switch("unit_test_kill_switch")
    ks_res = await rm.enforce_kill_switch(adapter)
    flattened_qtys = {r.instrument.symbol: r.quantity for r in ks_res["flattened_orders"]}
    assert flattened_qtys == {"VVVUSDT": 0.28, "BCHUSDT": 0.18}


@pytest.mark.asyncio
async def test_runner_intrabar_stage2_partial_tp_and_directional_lockbe(tmp_path: Path) -> None:
    inst = Instrument(
        symbol="ONDOUSDT",
        exchange="BYBIT",
        currency="USDT",
        asset_class=AssetClass.CRYPTO_PERP,
        tick_size=0.01,
        qty_step=1.0,
        min_qty=1.0,
    )
    brk = _AuditMockBroker()
    settings = Settings(
        _env_file=None,
        execution_sqlite_path=tmp_path / "ptp.db",
        telegram_bot_token="123:FAKE",
        telegram_chat_id="999",
    )
    db = StateDB(tmp_path / "ptp.db")
    await db.initialize()
    rm = RiskManager(RiskConfig(duplicate_order_window_seconds=0))
    runner = LiveRunner(
        settings=settings,
        brokers={"bybit": brk},
        watchlist=[WatchlistEntry(broker="bybit", instrument=inst, timeframe="1h")],
        strategy=_NoopStrategy(),
        risk_manager=rm,
        state_db=db,
    )
    runner._running = True
    runner._broker_equities["bybit"] = 65.0

    # Entry = 1.00, SL = 0.90 (1R = 0.10), Qty = 20
    runner._positions["ONDOUSDT"] = Position(
        instrument=inst,
        quantity=20.0,
        avg_entry_price=1.00,
        market_price=1.45,  # +4.5R -> triggers Stage 1 (20% = 4.0)
        stop_loss=0.90,
    )
    await runner._evaluate_partial_tp_intrabar()
    assert runner._partial_tp.current_stage("ONDOUSDT") == 1
    assert not runner._partial_tp.is_fully_scaled("ONDOUSDT")
    assert len(brk.placed) == 1 and brk.placed[0].quantity == 4.0

    # Runner remaining = 16.0, mark jumps to 1.75 (+7.5R) -> must reach Stage 2 (25% of 16 = 4.0)!
    runner._positions["ONDOUSDT"] = runner._positions["ONDOUSDT"].model_copy(
        update={"quantity": 16.0, "market_price": 1.75}
    )
    await runner._evaluate_partial_tp_intrabar()
    assert runner._partial_tp.current_stage("ONDOUSDT") == 2
    assert runner._partial_tp.is_fully_scaled("ONDOUSDT")
    assert len(brk.placed) == 2 and brk.placed[1].quantity == 4.0

    # Coarse tick (0.01) directional /lockbe on LONG @ 1.00: 1.00 * 1.0012 = 1.0012 -> rounds UP to 1.01 (never 1.00!)
    runner._positions["ONDOUSDT"] = Position(
        instrument=inst,
        quantity=16.0,
        avg_entry_price=1.00,
        market_price=1.05,
        stop_loss=0.95,
    )
    ctrl = TelegramController(settings, runner, post_fn=lambda *a, **kw: {"ok": True})
    reply = await ctrl.handle_command("/lockbe ONDO")
    assert "LOCKED BREAKEVEN" in reply
    assert brk.last_sl >= 1.01
    await db.close()


def test_multipod_prefer_highest_confidence_without_attribute_error() -> None:
    class _FixedSigPod(BaseStrategy):
        def __init__(self, pid: str, prob: float) -> None:
            self._pid = pid
            self._prob = prob

        @property
        def strategy_id(self) -> str:
            return self._pid

        @property
        def timeframes(self) -> tuple[str, ...]:
            return ("1h",)

        def on_bars(self, instrument, bars_by_tf, current_position=None) -> Signal | None:
            return Signal(
                strategy_id=self._pid,
                instrument=instrument,
                action=SignalAction.LONG,
                strength=0.6,
                metadata={"meta_prob": self._prob},
            )

    inst = Instrument(symbol="SOLUSDT", asset_class=AssetClass.CRYPTO_PERP)
    mp = MultiPodStrategy(
        [_FixedSigPod("pod_low", 0.54), _FixedSigPod("pod_high", 0.81)],
        prefer_highest_confidence=True,
    )
    sig = mp.on_bars(inst, {"1h": _make_df(10)})
    assert sig is not None
    assert sig.metadata["pod_id"] == "pod_high"


def test_bybit_clock_offset_sync_and_tui_logger_handler_guard() -> None:
    import logging
    import time
    import pybit._helpers as pybit_helpers
    from pybit.unified_trading import HTTP
    import brokers.bybit_adapter as ba
    from ui.data_loader import silence_tui_background_loggers

    prev_offset = ba._BYBIT_CLOCK_OFFSET_MS
    try:
        # Simulate local PC clock lagging Bybit server by 21.5 seconds (ErrCode 10002 trigger)
        fake_srv_ms = int(time.time() * 1000) + 21_500

        class _DriftedServerHTTP:
            def get_server_time(self) -> dict[str, Any]:
                return {"retCode": 0, "result": {"timeNano": str(fake_srv_ms * 1_000_000)}}

        offset = ba.sync_bybit_clock(_DriftedServerHTTP(), force=True)
        assert 21_000 <= offset <= 22_000
        synced_ts = pybit_helpers.generate_timestamp()
        assert -600 <= (synced_ts - fake_srv_ms) <= 50

        # TUI logger guard prevents pybit HTTP() from accumulating stderr StreamHandlers across refreshes
        silence_tui_background_loggers()
        hm_logger = logging.getLogger("pybit._http_manager")
        for _ in range(5):
            HTTP(testnet=True)
        assert len(hm_logger.handlers) == 0
        assert hm_logger.propagate is False
    finally:
        ba._BYBIT_CLOCK_OFFSET_MS = prev_offset


def test_expected_alpha_ioc_routes_high_adx_breakout_without_meta_prob() -> None:
    from core.models import MicrostructureState
    from execution.maker_executor import MakerExecutionConfig, MakerOrderExecutor

    inst = Instrument(symbol="ONDOUSDT", asset_class=AssetClass.CRYPTO_PERP, tick_size=0.0001, qty_step=1.0)
    ex = MakerOrderExecutor(MakerExecutionConfig())
    assert ex.config.timeout_seconds == 45.0
    assert ex.config.max_chase_bps == 16.0
    assert ex.config.max_adverse_lead_lag_bps == 16.0

    micro = MicrostructureState(
        symbol="ONDOUSDT",
        timestamp_utc=datetime.now(timezone.utc),
        spread_bps=4.0,
        lead_lag_dislocation_bps=5.5,
        micro_price_edge_bps=1.2,
    )
    high_adx_order = OrderRequest(
        instrument=inst,
        side=Side.BUY,
        quantity=20.0,
        metadata={"htf_adx": 34.0},
    )
    route, reason = ex.should_route_expected_alpha_ioc(high_adx_order, micro)
    assert route is True and "ALPHA_IOC" in reason

    low_adx_order = OrderRequest(
        instrument=inst,
        side=Side.BUY,
        quantity=20.0,
        metadata={"htf_adx": 22.0},
    )
    route_low, _ = ex.should_route_expected_alpha_ioc(low_adx_order, micro)
    assert route_low is False


@pytest.mark.asyncio
async def test_bybit_kline_dedup_stale_throttle_clear_and_scalper_major_whitelist() -> None:
    from strategy.l2_scalper import L2MakerScalperConfig, L2MakerScalperStrategy

    # 1. Stale 5% throttle_active=True clears automatically when config is raised to 12% (at 7.37% DD)
    rm_new = RiskManager(RiskConfig(soft_drawdown_throttle_pct=0.12))
    rm_new.restore_runtime_state(
        {
            "peak_equity": 69.35,
            "last_equity": 64.24,
            "throttle_active": True,
            "soft_drawdown_throttle_pct": 0.05,
        }
    )
    assert rm_new.throttle_active is False
    assert rm_new.current_risk_scale == 1.0

    # 2. BybitAdapter.subscribe_bars deduplicates 3x duplicate confirm=True packets for the same candle
    captured_ws_cb: dict[str, Any] = {}

    class _MockWS:
        def kline_stream(self, *, interval: str, symbol: str, callback: Any) -> None:
            captured_ws_cb["cb"] = callback

    settings = Settings(_env_file=None, bybit_testnet=True, live_trading=False)
    adapter = BybitAdapter(settings, ws_clients={"linear": _MockWS()})
    inst = Instrument(symbol="ZECUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP)
    received: list[Bar] = []
    await adapter.subscribe_bars(inst, "1h", lambda b: received.append(b))

    kline_pkt = {
        "data": [
            {
                "start": 1798498800000,
                "open": "810.0",
                "high": "820.0",
                "low": "809.0",
                "close": "817.67",
                "volume": "150.0",
                "confirm": True,
            }
        ]
    }
    captured_ws_cb["cb"](kline_pkt)
    captured_ws_cb["cb"](kline_pkt)
    captured_ws_cb["cb"](kline_pkt)
    assert len(received) == 1

    # 3. champion_v2 L2 scalper blocks illiquid micro-caps (BLESSUSDT) even when spread/OFI pass
    scalper = L2MakerScalperStrategy(L2MakerScalperConfig.champion_v2())
    bless_inst = Instrument(symbol="BLESSUSDT", asset_class=AssetClass.CRYPTO_PERP, tick_size=0.00001, qty_step=10.0)
    wed_t0 = datetime(2026, 12, 23, 14, 0, tzinfo=timezone.utc)
    up_1h = pd.DataFrame(
        [
            {
                "timestamp": wed_t0 + timedelta(hours=i),
                "open": 0.0100 + i * 0.0001,
                "high": 0.0102 + i * 0.0001,
                "low": 0.0099 + i * 0.0001,
                "close": 0.0101 + i * 0.0001,
                "volume": 50000.0,
            }
            for i in range(25)
        ]
    )
    scalper.seed_symbol_bars("BLESSUSDT", up_1h)
    from core.models import MicrostructureState

    ts_tick = wed_t0 + timedelta(hours=26)
    book = OrderBookSnapshot(
        symbol="BLESSUSDT",
        timestamp_utc=ts_tick,
        update_id=1,
        bids=(OrderBookLevel(0.01260, 50000.0),),
        asks=(OrderBookLevel(0.01261, 5000.0),),
    )
    micro = MicrostructureState(
        symbol="BLESSUSDT",
        timestamp_utc=ts_tick,
        obi=0.70,
        ofi=0.40,
        cvd=50000.0,
        toxicity_score=0.20,
        spread_bps=book.spread_bps,
        micro_price_edge_bps=book.micro_price_edge_bps,
    )
    assert scalper.on_l2_tick(bless_inst, book, micro, None) is None


def test_adx_gated_chandelier_metadata_and_batch_ranker_4h_adx_priority() -> None:
    from core.models import MicrostructureState
    from execution.batch_ranker import score_entry_signal
    from strategy.crypto_research import ChandelierTrendConfig, ChandelierTrendStrategy
    from strategy.multi_pod import ADXGatedStrategy
    from strategy.universe_rotator import HurstGatedStrategy, HurstUniverseRotator, UniverseRotatorConfig

    inst = Instrument(symbol="VVVUSDT", asset_class=AssetClass.CRYPTO_PERP)
    base = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    # Build steady 1h coil followed by clean upside breakout with strong 4h ADX >= 28
    rows_1h = []
    px = 30.0
    for i in range(160):
        step = 0.04 if i < 120 else 0.18
        px += step if (i % 3 != 0 or i >= 120) else -0.05
        rows_1h.append(
            {
                "timestamp": base + timedelta(hours=i),
                "open": px - 0.10,
                "high": px + 0.22,
                "low": px - 0.18,
                "close": px + (0.65 if i == 159 else 0.0),
                "volume": 2000.0,
            }
        )
    df_1h = standardize_ohlcv_df(pd.DataFrame(rows_1h))

    ch = ChandelierTrendStrategy(ChandelierTrendConfig(entry_timeframe="1h", trend_timeframe="4h"))
    gated = HurstGatedStrategy(
        ADXGatedStrategy(ch, min_htf_adx=28.0, entry_tf="1h", trend_tf="4h"),
        HurstUniverseRotator(UniverseRotatorConfig(entry_timeframe="1h", max_exhaustion_er=0.95)),
        preserve_strategy_id=True,
    )
    sig = gated.on_bars(inst, {"1h": df_1h})
    assert sig is not None and sig.action == SignalAction.LONG
    assert float(sig.metadata["htf_adx"]) >= 28.0
    assert "atr" in sig.metadata and "er72" in sig.metadata

    # High-ADX breakout (ADX=46.5) must outrank marginal-ADX coin (ADX=28.5) despite 0.007 higher toxicity
    sig_strong = Signal(
        strategy_id="multipod_st_chand",
        instrument=inst,
        action=SignalAction.LONG,
        metadata={"htf_adx": 46.5, "er72": 0.18},
    )
    sig_weak = Signal(
        strategy_id="multipod_st_chand",
        instrument=Instrument(symbol="BLESSUSDT", asset_class=AssetClass.CRYPTO_PERP),
        action=SignalAction.LONG,
        metadata={"htf_adx": 28.5, "er72": 0.24},
    )
    now_utc = datetime.now(timezone.utc)
    micro_strong = MicrostructureState(symbol="VVVUSDT", timestamp_utc=now_utc, toxicity_score=0.318, spread_bps=3.2)
    micro_weak = MicrostructureState(symbol="BLESSUSDT", timestamp_utc=now_utc, toxicity_score=0.311, spread_bps=3.0)
    assert score_entry_signal(sig_strong, micro_strong) > score_entry_signal(sig_weak, micro_weak)


def test_multipod_owner_persistence_and_restart_recovery_without_premature_exit() -> None:
    class _ExitWhenOpenPod(BaseStrategy):
        """Simulates SupertrendADX (_pods[0]) wanting to emit FLAT on a ChandelierTrend trade."""

        @property
        def strategy_id(self) -> str:
            return "supertrend_adx"

        @property
        def timeframes(self) -> tuple[str, ...]:
            return ("1h",)

        def on_bars(self, instrument, bars_by_tf, current_position=None) -> Signal | None:
            if current_position is not None and not current_position.is_flat:
                return Signal(strategy_id=self.strategy_id, instrument=instrument, action=SignalAction.FLAT)
            return None

    class _HoldingChandPod(BaseStrategy):
        def __init__(self) -> None:
            self.should_exit = False

        @property
        def strategy_id(self) -> str:
            return "chandelier_trend_adx28"

        @property
        def timeframes(self) -> tuple[str, ...]:
            return ("1h",)

        def on_bars(self, instrument, bars_by_tf, current_position=None) -> Signal | None:
            if current_position is not None and not current_position.is_flat:
                if self.should_exit:
                    return Signal(strategy_id=self.strategy_id, instrument=instrument, action=SignalAction.FLAT)
                return None
            return Signal(strategy_id=self.strategy_id, instrument=instrument, action=SignalAction.LONG)

    inst = Instrument(symbol="ZECUSDT", asset_class=AssetClass.CRYPTO_PERP)
    df = _make_df(15)
    chand_1 = _HoldingChandPod()
    mp_1 = MultiPodStrategy([_ExitWhenOpenPod(), chand_1], strategy_id="multipod_st_chand")

    entry_sig = mp_1.on_bars(inst, {"1h": df}, None)
    assert entry_sig is not None and entry_sig.action == SignalAction.LONG
    saved_state = mp_1.export_state()
    assert saved_state == {"ZECUSDT": "chandelier_trend_adx28"}

    open_pos = Position(instrument=inst, quantity=0.01, avg_entry_price=819.56, market_price=824.27)

    # 1. Warm restart WITH persisted StateDB payload -> restores chandelier_trend_adx28 and holds position
    chand_2 = _HoldingChandPod()
    mp_2 = MultiPodStrategy([_ExitWhenOpenPod(), chand_2], strategy_id="multipod_st_chand")
    mp_2.restore_state(saved_state)
    assert mp_2.on_bars(inst, {"1h": df}, open_pos) is None

    # 2. Cold restart WITHOUT persisted StateDB payload -> infers chandelier_trend_adx28 instead of _pods[0] FLAT!
    chand_3 = _HoldingChandPod()
    mp_3 = MultiPodStrategy([_ExitWhenOpenPod(), chand_3], strategy_id="multipod_st_chand")
    assert mp_3.on_bars(inst, {"1h": df}, open_pos) is None
    assert mp_3.export_state() == {"ZECUSDT": "chandelier_trend_adx28"}

    # Once Chandelier genuinely trips its trailing stop, MultiPod emits FLAT and clears ownership
    chand_3.should_exit = True
    exit_sig = mp_3.on_bars(inst, {"1h": df}, open_pos)
    assert exit_sig is not None and exit_sig.action == SignalAction.FLAT
    assert mp_3.export_state() == {}


def test_order_sizing_pipeline_bounds_stacked_soft_haircuts_while_preserving_decay() -> None:
    from risk.pipeline import OrderSizingPipeline

    rm = RiskManager(RiskConfig())
    pipeline = OrderSizingPipeline(rm)
    inst = Instrument(symbol="SOLUSDT", asset_class=AssetClass.CRYPTO_PERP)
    sig = Signal(strategy_id="multipod_st_chand", instrument=inst, action=SignalAction.LONG, target_risk_pct=0.05)

    # 4 stacked soft macro trims (0.50 * 0.70 * 0.70 * 0.65 = 0.159 raw) must stay bounded >= 0.70x when healthy
    bd_healthy = pipeline.compute_combined_scale(
        signal=sig,
        broker_equity=500.0,
        sentiment_scale=0.70,
        breadth_scale=0.70,
        dvol_scale=0.65,
        decay_scale=1.0,
        is_symbol_decaying=False,
    )
    assert bd_healthy.combined_scale >= 0.70

    # Decaying symbol (CUSUM tripped) still throttles down to 0.25x
    bd_decay = pipeline.compute_combined_scale(
        signal=sig,
        broker_equity=500.0,
        sentiment_scale=0.70,
        breadth_scale=0.70,
        dvol_scale=0.65,
        decay_scale=0.25,
        is_symbol_decaying=True,
    )
    assert bd_decay.combined_scale == pytest.approx(0.25)


@pytest.mark.asyncio
async def test_maker_executor_clean_timeout_ioc_fallback_and_drift_maker_only_guards() -> None:
    from core.models import MicrostructureState, TimeInForce
    from execution.maker_executor import MakerExecutionConfig, MakerOrderExecutor

    class _TimeoutMakerBroker(_AuditMockBroker):
        def __init__(self) -> None:
            super().__init__()
            self.cancelled_ids: list[str] = []
            self.micro: MicrostructureState | None = None

        async def get_best_bid_ask(self, instrument: Instrument) -> tuple[float, float]:
            return (self.mid_bid, self.mid_ask)

        async def place_order(self, order: OrderRequest) -> OrderResult:
            self.placed.append(order)
            if order.time_in_force == TimeInForce.POST_ONLY:
                return OrderResult(
                    client_order_id=order.client_order_id,
                    broker_order_id=f"POST-{len(self.placed)}",
                    instrument=order.instrument,
                    side=order.side,
                    order_type=OrderType.LIMIT,
                    quantity=order.quantity,
                    limit_price=order.limit_price,
                    status=OrderStatus.SUBMITTED,
                    filled_qty=0.0,
                )
            return OrderResult(
                client_order_id=order.client_order_id,
                broker_order_id=f"IOC-{len(self.placed)}",
                instrument=order.instrument,
                side=order.side,
                order_type=order.order_type,
                quantity=order.quantity,
                status=OrderStatus.FILLED,
                filled_qty=order.quantity,
                avg_fill_price=self.mid_ask if order.side == Side.BUY else self.mid_bid,
            )

        async def get_order_status(self, broker_order_id: str, instrument: Instrument) -> OrderResult:
            return OrderResult(
                client_order_id=broker_order_id,
                broker_order_id=broker_order_id,
                instrument=instrument,
                side=Side.BUY,
                order_type=OrderType.LIMIT,
                quantity=1.0,
                limit_price=self.mid_bid,
                status=OrderStatus.SUBMITTED,
                filled_qty=0.0,
            )

        async def cancel_order(self, broker_order_id: str, instrument: Instrument) -> bool:
            self.cancelled_ids.append(broker_order_id)
            return True

    class _FakeStreamMgr:
        def __init__(self, brk: _TimeoutMakerBroker) -> None:
            self._brk = brk

        def get_orderbook(self, symbol: str) -> None:
            return None

        def get_microstructure(self, symbol: str) -> MicrostructureState | None:
            return self._brk.micro

    inst = Instrument(symbol="SOLUSDT", asset_class=AssetClass.CRYPTO_PERP, tick_size=0.01, qty_step=0.1, min_qty=0.1)
    cfg = MakerExecutionConfig(
        timeout_seconds=0.04,
        poll_interval_seconds=0.015,
        fallback_to_market_on_entry=True,
        max_entry_fallback_slippage_bps=25.0,
    )

    # 1. Clean timeout with tight drift (+2 bps <= 25 bps) -> cancels PostOnly and crosses remaining qty via IOC
    brk1 = _TimeoutMakerBroker()
    ex1 = MakerOrderExecutor(cfg, stream_manager=_FakeStreamMgr(brk1))
    res1 = await ex1.execute(brk1, OrderRequest(instrument=inst, side=Side.BUY, quantity=1.0))
    assert res1.status == OrderStatus.FILLED
    assert len(brk1.cancelled_ids) == 1
    assert brk1.placed[-1].time_in_force == TimeInForce.IOC

    # 2. maker_only=True (scalper_v2) -> NEVER crosses spread on timeout
    brk2 = _TimeoutMakerBroker()
    ex2 = MakerOrderExecutor(cfg, stream_manager=_FakeStreamMgr(brk2))
    res2 = await ex2.execute(
        brk2,
        OrderRequest(instrument=inst, side=Side.BUY, quantity=1.0, metadata={"maker_only": True}),
    )
    assert res2.status == OrderStatus.CANCELLED
    assert all(o.time_in_force == TimeInForce.POST_ONLY for o in brk2.placed)

    # 3. Excessive price drift (> 25 bps) during timeout -> aborts IOC fallback instead of chasing runaway fill
    brk3 = _TimeoutMakerBroker()
    ex3 = MakerOrderExecutor(cfg, stream_manager=_FakeStreamMgr(brk3))

    orig_status = brk3.get_order_status

    async def _drift_on_poll(oid: str, ins: Instrument) -> OrderResult:
        brk3.mid_bid = 100.40
        brk3.mid_ask = 100.45  # +45 bps above 100.00 anchor (> 25 bps limit)
        return await orig_status(oid, ins)

    brk3.get_order_status = _drift_on_poll  # type: ignore[method-assign]
    res3 = await ex3.execute(brk3, OrderRequest(instrument=inst, side=Side.BUY, quantity=1.0))
    assert res3.status == OrderStatus.CANCELLED
    assert all(o.time_in_force != TimeInForce.IOC for o in brk3.placed)




