"""Regression & integration tests for the 9 system-wide reliability, execution, and quant hardening upgrades."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from brokers.base import BarCallback, BaseBroker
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
    Side,
    Signal,
    SignalAction,
    standardize_ohlcv_df,
)
from execution.maker_executor import MakerExecutionConfig, MakerOrderExecutor
from execution.runner import LiveRunner, WatchlistEntry
from execution.state_db import StateDB
from execution.trailing_stop import TrailingStopConfig, TrailingStopManager
from risk.manager import RiskConfig, RiskManager
from strategy.base import BaseStrategy
from strategy.crypto_algos import _resample_ohlcv


def _inst(sym: str) -> Instrument:
    return Instrument(
        symbol=sym,
        exchange="BYBIT",
        currency="USDT",
        asset_class=AssetClass.CRYPTO_PERP,
        tick_size=0.01,
        qty_step=0.1,
        min_qty=0.1,
    )


def _make_bars_df(n: int = 30, start: datetime | None = None, close: float = 100.0) -> pd.DataFrame:
    base = start or datetime(2026, 12, 16, 0, 0, tzinfo=timezone.utc)
    rows = [
        {
            "timestamp": base + timedelta(hours=i),
            "open": close - 0.5,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": 1000.0,
        }
        for i in range(n)
    ]
    return standardize_ohlcv_df(pd.DataFrame(rows))


async def test_statedb_fill_dedup_batch_state_and_pruning(tmp_path: Path) -> None:
    db = StateDB(tmp_path / "hardening.db", persistent=True)
    await db.initialize()
    inst = _inst("SOLUSDT")
    now = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)

    # Case A: REST logs un-keyed cumulative fill first (commission=0.0), then Private WS arrives with execId + real fee
    rest_res = OrderResult(
        client_order_id="cid-1",
        broker_order_id="oid-1",
        instrument=inst,
        side=Side.BUY,
        quantity=2.0,
        filled_qty=2.0,
        avg_fill_price=100.0,
        commission=0.0,
        status=OrderStatus.FILLED,
        timestamp=now,
    )
    ws_res = rest_res.model_copy(
        update={
            "avg_fill_price": 99.98,
            "commission": 0.0399,
            "raw": {"execId": "exec-abc-1"},
        }
    )
    await db.log_fill(broker="bybit", result=rest_res)
    await db.log_fill(broker="bybit", result=ws_res)
    # Duplicate WS replay with same execId must also be ignored
    await db.log_fill(broker="bybit", result=ws_res)

    # Case B: Private WS arrives first, then REST cumulative summary arrives second
    ws_first = OrderResult(
        client_order_id="cid-2",
        broker_order_id="oid-2",
        instrument=inst,
        side=Side.SELL,
        quantity=3.0,
        filled_qty=3.0,
        avg_fill_price=101.5,
        commission=0.06,
        status=OrderStatus.FILLED,
        timestamp=now,
        raw={"execId": "exec-abc-2"},
    )
    rest_second = ws_first.model_copy(update={"commission": 0.0, "raw": {}})
    await db.log_fill(broker="bybit", result=ws_first)
    await db.log_fill(broker="bybit", result=rest_second)

    fills = await db.get_fills(limit=20)
    assert len(fills) == 2
    by_oid = {f["broker_order_id"]: f for f in fills}
    assert abs(by_oid["oid-1"]["commission"] - 0.0399) < 1e-8
    assert by_oid["oid-1"]["exec_id"] == "exec-abc-1"
    assert abs(by_oid["oid-2"]["commission"] - 0.06) < 1e-8

    # Atomic batch bot_state persistence
    await db.save_states_batch({"k1": {"a": 1}, "k2": [1, 2, 3]}, timestamp=now)
    assert await db.load_state("k1") == {"a": 1}
    assert await db.load_state("k2") == [1, 2, 3]

    # Retention pruning: deletes >7d heartbeats & 0-drift reconciliations, preserves non-zero drift & fills
    old_ts = now - timedelta(days=10)
    await db.log_heartbeat(component="LiveRunner", broker="bybit", status="OK", equity=20.0, timestamp=old_ts)
    await db.log_heartbeat(component="LiveRunner", broker="bybit", status="OK", equity=21.0, timestamp=now)
    await db.log_reconciliation(broker="bybit", discrepancies=[], timestamp=old_ts)
    await db.log_reconciliation(
        broker="bybit",
        discrepancies=[{"symbol": "TIAUSDT", "local_qty": 0.0, "broker_qty": -76.8}],
        timestamp=old_ts,
    )

    pruned = await db.prune_old_records(keep_days=7, now=now)
    assert pruned["heartbeats_deleted"] == 1
    assert pruned["reconciliations_deleted"] == 1
    assert len(await db.get_fills()) == 2
    recs = await db.get_reconciliations()
    assert len(recs) == 1 and recs[0]["discrepancy_count"] == 1
    await db.close()


def test_risk_and_trailing_stop_persistence_and_intrabar_ratchet() -> None:
    now = datetime(2026, 12, 16, 15, 0, tzinfo=timezone.utc)
    cfg = RiskConfig(max_daily_drawdown_pct=0.10, soft_drawdown_throttle_pct=0.08)
    rm1 = RiskManager(cfg)
    rm1.update_equity(100.0, now=now - timedelta(hours=3))
    rm1.update_equity(91.5, now=now)  # 8.5% DD -> soft throttle active, 1.5% away from 10% kill switch
    assert rm1.throttle_active is True
    saved = rm1.export_runtime_state()

    # Simulate mid-day bot restart: restored RiskManager remembers $100 daily start & peak equity
    rm2 = RiskManager(cfg)
    rm2.restore_runtime_state(saved, now=now + timedelta(minutes=5))
    assert rm2.peak_equity == 100.0
    assert rm2.throttle_active is True
    # Dropping another $2 (to $89.5 = 10.5% daily DD from $100) must trip the 10% kill switch!
    killed = rm2.update_equity(89.5, now=now + timedelta(minutes=6))
    assert killed is True

    # TrailingStopManager 1R persistence + intra-hour live L2 mid-price breakeven ratchet
    inst = _inst("TIAUSDT")
    df = _make_bars_df(30, close=10.0)  # ATR = 2.0, bar close still at 10.0
    pos = Position(instrument=inst, quantity=-10.0, avg_entry_price=10.0, market_price=10.0, stop_loss=10.40)

    tsm1 = TrailingStopManager(TrailingStopConfig(breakeven_r_multiple=1.5, breakeven_buffer_pct=0.002))
    # At bar close 10.0, no ratchet yet, but initial 1R (0.40) is anchored
    new_sl, _ = tsm1.compute_new_stop(pos, df)
    assert new_sl is None
    sl_state = tsm1.export_state()
    assert abs(sl_state["TIAUSDT"] - 0.40) < 1e-8

    # Restart + intra-hour drop to 9.30 (+1.75R profit for short while 1h bar close is still 10.0!)
    tsm2 = TrailingStopManager(TrailingStopConfig(breakeven_r_multiple=1.5, breakeven_buffer_pct=0.002))
    tsm2.restore_state(sl_state)
    intrabar_sl, reason = tsm2.compute_new_stop(pos, df, live_mark_price=9.30)
    assert intrabar_sl is not None
    assert intrabar_sl < 10.0  # Locked below short entry (profit locked intra-hour!)
    assert "BREAKEVEN_RATCHET" in reason or "ATR_TRAIL" in reason


def test_resample_ohlcv_drops_incomplete_4h_trailing_bin() -> None:
    # 90 hourly bars starting at 00:00 UTC -> 22 full 4h bins (88h) + 2 leftover hours (incomplete 23rd bin)
    base = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    df_90 = _make_bars_df(90, start=base, close=50.0)
    htf_clean = _resample_ohlcv(df_90, "4h", drop_incomplete=True)
    htf_raw = _resample_ohlcv(df_90, "4h", drop_incomplete=False)
    assert len(htf_raw) == 23
    assert len(htf_clean) == 22
    # When all 92 hours (23 * 4h) are complete, nothing is dropped
    df_92 = _make_bars_df(92, start=base, close=50.0)
    assert len(_resample_ohlcv(df_92, "4h", drop_incomplete=True)) == 23


class _SlowMakerBroker(BaseBroker):
    """Mock broker simulating a resting maker order + BBO amend + post-cancel fill race."""

    def __init__(self) -> None:
        self.bid = 10.00
        self.ask = 10.02
        self.amends: list[float] = []
        self.broker_positions: list[Position] = []
        self.arm_fill_on_cancel = False
        self.fill_during_cancel = False
        self.order_gate: asyncio.Event | None = None
        self.sub_ob_calls = 0
        self.sub_tr_calls = 0
        self.sub_priv_calls = 0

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
        return None

    async def subscribe_orderbook(self, instrument, callback, *, depth=50) -> None:
        self.sub_ob_calls += 1

    async def subscribe_trades(self, instrument, callback) -> None:
        self.sub_tr_calls += 1

    async def fetch_orderbook_snapshot(self, instrument, *, depth=50) -> OrderBookSnapshot:
        return OrderBookSnapshot(
            symbol=instrument.symbol,
            timestamp_utc=datetime.now(timezone.utc),
            update_id=1,
            bids=(OrderBookLevel(price=self.bid, size=100.0),),
            asks=(OrderBookLevel(price=self.ask, size=100.0),),
        )

    async def subscribe_private_executions(self, callback) -> None:
        self.sub_priv_calls += 1

    async def get_best_bid_ask(self, instrument: Instrument) -> tuple[float, float]:
        return self.bid, self.ask

    async def place_order(self, order: OrderRequest) -> OrderResult:
        if self.order_gate is not None:
            await self.order_gate.wait()
        return OrderResult(
            client_order_id=order.client_order_id,
            broker_order_id=f"ORD-{order.instrument.symbol}",
            instrument=order.instrument,
            side=order.side,
            order_type=order.order_type,
            quantity=order.quantity,
            limit_price=order.limit_price,
            status=OrderStatus.SUBMITTED if order.order_type == OrderType.LIMIT else OrderStatus.FILLED,
            filled_qty=0.0 if order.order_type == OrderType.LIMIT else order.quantity,
            avg_fill_price=0.0 if order.order_type == OrderType.LIMIT else 10.0,
        )

    async def get_order_status(self, broker_order_id: str, instrument: Instrument) -> OrderResult:
        if self.fill_during_cancel:
            return OrderResult(
                client_order_id=broker_order_id,
                broker_order_id=broker_order_id,
                instrument=instrument,
                side=Side.BUY,
                order_type=OrderType.LIMIT,
                quantity=1.8,
                filled_qty=1.8,
                avg_fill_price=self.bid,
                status=OrderStatus.FILLED,
            )
        return OrderResult(
            client_order_id=broker_order_id,
            broker_order_id=broker_order_id,
            instrument=instrument,
            side=Side.BUY,
            order_type=OrderType.LIMIT,
            quantity=1.8,
            filled_qty=0.0,
            status=OrderStatus.SUBMITTED,
        )

    async def amend_order(self, broker_order_id, instrument, *, new_price=None, new_quantity=None) -> OrderResult:
        if new_price is not None:
            self.amends.append(new_price)
        return OrderResult(
            client_order_id=broker_order_id,
            broker_order_id=broker_order_id,
            instrument=instrument,
            side=Side.BUY,
            order_type=OrderType.LIMIT,
            quantity=new_quantity or 1.8,
            limit_price=new_price,
            status=OrderStatus.SUBMITTED,
        )

    async def cancel_order(self, broker_order_id: str, instrument: Instrument) -> bool:
        if self.arm_fill_on_cancel:
            self.fill_during_cancel = True
        return True

    async def cancel_all_orders(self, instrument=None) -> int:
        return 0

    async def get_positions(self) -> list[Position]:
        return list(self.broker_positions)

    async def get_account_balance(self) -> dict[str, Any]:
        return {"equity": 20.0, "cash": 20.0, "buying_power": 60.0}


async def test_maker_executor_dynamic_equity_cap_and_post_cancel_fill() -> None:
    inst = _inst("SUIUSDT")
    # Equity = $20.00, dynamic cap = 90% ($18.00), while static USD cap = $25,000
    rm = RiskManager(RiskConfig(max_position_notional_usd=25_000.0, max_position_equity_pct=0.90))
    rm.update_equity(20.0)

    brk = _SlowMakerBroker()
    brk.bid = 10.00
    brk.ask = 10.20
    brk.arm_fill_on_cancel = True
    # 1.8 qty * $10.00 = $18.00 (right at 90% of $20 equity). Moving bid up to $10.05 -> $18.09 > $18.00 cap!
    order = OrderRequest(instrument=inst, side=Side.BUY, order_type=OrderType.MARKET, quantity=1.8)
    ex = MakerOrderExecutor(
        MakerExecutionConfig(timeout_seconds=0.08, poll_interval_seconds=0.02, max_chase_bps=100.0),
        risk_manager=rm,
    )

    async def _bump_bbo() -> None:
        await asyncio.sleep(0.01)
        brk.bid = 10.05  # Would exceed $18.00 dynamic equity cap -> amend must be skipped!

    task = asyncio.create_task(_bump_bbo())
    res = await ex.execute(brk, order, equity=20.0)
    await task

    assert brk.amends == []  # Amend above $18.00 dynamic cap was blocked!
    assert res.status == OrderStatus.FILLED and res.filled_qty == 1.8  # Post-cancel fill captured!


class _RankedMetaStrategy(BaseStrategy):
    def __init__(self, probs: dict[str, float]) -> None:
        self._probs = probs

    @property
    def strategy_id(self) -> str:
        return "ranked_meta"

    @property
    def timeframes(self) -> tuple[str, ...]:
        return ("1h",)

    def on_bars(self, instrument, bars_by_tf, current_position=None) -> Signal | None:
        p = self._probs.get(instrument.symbol)
        if p is None:
            return None
        row = bars_by_tf["1h"].iloc[-1]
        close = float(row["close"])
        return Signal(
            strategy_id=self.strategy_id,
            instrument=instrument,
            action=SignalAction.LONG,
            timestamp=row["timestamp"].to_pydatetime(),
            entry_price=close,
            stop_loss_price=close * 0.95,
            target_risk_pct=0.02,
            metadata={"meta_prob": p},
        )


async def test_inflight_reconcile_race_and_top_of_hour_signal_ranking(tmp_path: Path) -> None:
    brk = _SlowMakerBroker()
    syms = ["LOW1USDT", "LOW2USDT", "HIGH1USDT", "HIGH2USDT"]
    watchlist = [WatchlistEntry(broker="bybit", instrument=_inst(s), timeframe="1h") for s in syms]
    probs = {"LOW1USDT": 0.35, "LOW2USDT": 0.38, "HIGH1USDT": 0.62, "HIGH2USDT": 0.55}

    settings = Settings(
        _env_file=None,
        execution_sqlite_path=tmp_path / "race.db",
        signal_batch_window_seconds=0.08,
        reconciliation_interval_seconds=60,
        heartbeat_interval_seconds=60,
    )
    # Only 2 open slots allowed across 4 simultaneous signals!
    rm = RiskManager(
        RiskConfig(
            max_open_positions=2,
            max_same_direction_positions=2,
            max_position_equity_pct=0.45,
            max_portfolio_leverage=3.0,
            max_daily_drawdown_pct=0.10,
        )
    )
    db = StateDB(tmp_path / "race.db", persistent=True)
    await db.initialize()
    runner = LiveRunner(
        settings=settings,
        brokers={"bybit": brk},
        watchlist=watchlist,
        strategy=_RankedMetaStrategy(probs),
        risk_manager=rm,
        state_db=db,
    )
    runner._running = True

    # Hold broker execution open while running reconcile_once() mid-flight!
    brk.order_gate = asyncio.Event()
    ts = datetime(2026, 12, 16, 16, 0, tzinfo=timezone.utc)
    df = _make_bars_df(25, close=10.0)

    # Fire LOW probability bars FIRST, HIGH probability bars LAST
    tasks = [
        asyncio.create_task(
            runner.handle_bar(
                Bar(timestamp=ts, open=10, high=10.2, low=9.8, close=10.0, volume=100, instrument=_inst(s), timeframe="1h"),
                df,
            )
        )
        for s in syms
    ]

    # Wait for batch window (0.08s) + SQLite writes to rank and reserve the top 2 slots while order_gate is closed
    for _ in range(40):
        if len(runner._inflight_orders) >= 2:
            break
        await asyncio.sleep(0.05)
    assert set(runner._inflight_orders.keys()) == {"HIGH1USDT", "HIGH2USDT"}

    # Trigger 5s reconciliation while both orders are still resting in-flight (broker has 0 positions)
    discs = await runner.reconcile_once()
    assert discs == []  # Zero false STATE_DRIFT!
    assert set(runner.positions.keys()) == {"HIGH1USDT", "HIGH2USDT"}  # Slots NOT wiped!

    # Release fills and verify only HIGH1USDT and HIGH2USDT filled
    brk.order_gate.set()
    results = await asyncio.gather(*tasks)
    filled_syms = {res.instrument.symbol for res in results if res is not None and res.filled_qty > 0}
    assert filled_syms == {"HIGH1USDT", "HIGH2USDT"}

    # Also verify _subscribe_entry_streams with resync_l2 restores L2 + trade streams cleanly (watchdog path)
    await runner._subscribe_entry_streams(watchlist[0], resync_l2=True)
    assert brk.sub_ob_calls >= 1 and brk.sub_tr_calls >= 1

    runner._running = False
    await db.close()
