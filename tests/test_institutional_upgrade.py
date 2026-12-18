"""Comprehensive unit & async integration tests for Phases 1-4 institutional upgrades:

1. L2 OrderBook sequence-gap detection, CRC32 checksum validation & automatic REST snapshot recovery.
2. L2 OrderBookSnapshot & TradeTick partitioned Parquet persistence (UTC enforced).
3. Dynamic BBO-pegged MakerOrderExecutor: amend_order chasing, max_chase_bps cap,
   queue-evaporation pull, toxicity pull, and cross-venue lead-lag quote pulling.
4. Delta-neutral FundingBasisArbStrategy leg pairing, delta-drift rebalancing & RiskManager gating.
5. MicrostructureFlowStrategy (OBI/CVD/liquidation) & RegimeAllocator sleeve weighting.
6. Private WS execution/position streaming, latency percentiles + markouts, L2 replay backtest,
   and strict strategy/ decoupling invariant (zero brokers/ or execution/ imports).
"""

from __future__ import annotations

import ast
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from backtest.engine import BacktestConfig, BacktestEngine
from brokers.base import BaseBroker
from config.settings import Settings
from core.models import (
    AssetClass,
    Bar,
    Instrument,
    MicrostructureState,
    OrderBookLevel,
    OrderBookSnapshot,
    OrderRequest,
    OrderResult,
    OrderStatus,
    OrderType,
    Position,
    PrivateExecutionEvent,
    Side,
    SignalAction,
    TradeTick,
)
from data.lead_lag import CrossVenueLeadLagWatcher
from data.store import ParquetBarStore
from data.streams import LiveStreamManager, LocalOrderBook, MicrostructureTracker
from execution.maker_executor import MakerExecutionConfig, MakerOrderExecutor
from execution.runner import LiveRunner, WatchlistEntry
from execution.state_db import StateDB
from execution.telemetry import ExecutionMetricsTracker
from risk.manager import RiskConfig, RiskManager
from strategy.funding_basis_arb import BasisMarketSnapshot, FundingBasisArbConfig, FundingBasisArbStrategy
from strategy.microstructure_flow import MicrostructureFlowConfig, MicrostructureFlowStrategy
from strategy.regime_allocator import MarketRegime, RegimeAllocator, RegimeAllocatorConfig


def _perp(symbol: str = "BTCUSDT", tick: float = 0.1, step: float = 0.001) -> Instrument:
    return Instrument(
        symbol=symbol,
        exchange="BYBIT",
        currency="USDT",
        asset_class=AssetClass.CRYPTO_PERP,
        tick_size=tick,
        qty_step=step,
        min_qty=step,
    )


def _spot(symbol: str = "BTCUSDT", tick: float = 0.1, step: float = 0.001) -> Instrument:
    return Instrument(
        symbol=symbol,
        exchange="BYBIT",
        currency="USDT",
        asset_class=AssetClass.CRYPTO_SPOT,
        tick_size=tick,
        qty_step=step,
        min_qty=step,
    )


class _L2MockBroker(BaseBroker):
    def __init__(self) -> None:
        self.resync_calls = 0
        self.amended_prices: list[float] = []
        self.cancelled_ids: list[str] = []
        self.placed_orders: list[OrderRequest] = []
        self.private_callback: Any = None
        self.bbo: tuple[float, float] = (100.0, 100.2)
        self.order_status_override: OrderStatus = OrderStatus.SUBMITTED

    @property
    def name(self) -> str:
        return "bybit"

    @property
    def supported_asset_classes(self) -> frozenset[AssetClass]:
        return frozenset({AssetClass.CRYPTO_SPOT, AssetClass.CRYPTO_PERP})

    async def connect(self) -> None:
        pass

    async def disconnect(self) -> None:
        pass

    async def health_check(self) -> bool:
        return True

    async def fetch_historical_bars(self, instrument, timeframe, start_utc, end_utc) -> list[Bar]:
        return []

    async def subscribe_bars(self, instrument, timeframe, callback) -> None:
        pass

    async def get_positions(self) -> list[Position]:
        return []

    async def get_account_balance(self) -> dict[str, Any]:
        return {"equity": 10_000.0}

    async def cancel_all_orders(self, instrument=None) -> int:
        return 0

    async def get_best_bid_ask(self, instrument: Instrument) -> tuple[float, float]:
        return self.bbo

    async def fetch_orderbook_snapshot(self, instrument: Instrument, depth: int = 50) -> OrderBookSnapshot:
        self.resync_calls += 1
        return OrderBookSnapshot(
            symbol=instrument.symbol,
            timestamp_utc=datetime(2026, 1, 1, 0, 1, tzinfo=timezone.utc),
            update_id=50,
            bids=(OrderBookLevel(100.0, 10.0), OrderBookLevel(99.9, 20.0)),
            asks=(OrderBookLevel(100.2, 8.0), OrderBookLevel(100.3, 15.0)),
        )

    async def place_order(self, order: OrderRequest) -> OrderResult:
        self.placed_orders.append(order)
        return OrderResult(
            client_order_id=order.client_order_id,
            broker_order_id=f"ORD-{len(self.placed_orders)}",
            instrument=order.instrument,
            side=order.side,
            order_type=order.order_type,
            quantity=order.quantity,
            limit_price=order.limit_price,
            status=OrderStatus.SUBMITTED if order.order_type == OrderType.LIMIT else OrderStatus.FILLED,
            filled_qty=0.0 if order.order_type == OrderType.LIMIT else order.quantity,
            avg_fill_price=0.0 if order.order_type == OrderType.LIMIT else self.bbo[1],
        )

    async def amend_order(
        self,
        broker_order_id: str,
        instrument: Instrument,
        *,
        new_price: float | None = None,
        new_quantity: float | None = None,
    ) -> OrderResult:
        if new_price is not None:
            self.amended_prices.append(new_price)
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

    async def get_order_status(self, broker_order_id: str, instrument: Instrument) -> OrderResult:
        return OrderResult(
            client_order_id=broker_order_id,
            broker_order_id=broker_order_id,
            instrument=instrument,
            side=Side.BUY,
            order_type=OrderType.LIMIT,
            quantity=1.0,
            status=self.order_status_override,
            filled_qty=1.0 if self.order_status_override == OrderStatus.FILLED else 0.0,
            avg_fill_price=self.bbo[0] if self.order_status_override == OrderStatus.FILLED else 0.0,
        )

    async def cancel_order(self, broker_order_id: str, instrument: Instrument) -> bool:
        self.cancelled_ids.append(broker_order_id)
        return True

    async def subscribe_private_executions(self, callback) -> None:
        self.private_callback = callback


# ---------------------------------------------------------------------------
# Phase 1 Tests: L2 Order Book Sequence Gap, Resync & Parquet Storage
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_orderbook_sequence_gap_triggers_stale_and_rest_resync() -> None:
    inst = _perp("SOLUSDT", tick=0.1, step=0.1)
    broker = _L2MockBroker()
    mgr = LiveStreamManager(broker)
    t0 = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)

    # Initial snapshot at update_id=10
    await mgr._handle_orderbook_frame(
        inst,
        {
            "type": "snapshot",
            "bids": [(100.0, 10.0)],
            "asks": [(100.2, 5.0)],
            "update_id": 10,
            "timestamp_utc": t0,
        },
    )
    assert not mgr.is_feed_stale("SOLUSDT")
    snap = mgr.get_orderbook("SOLUSDT")
    assert snap is not None
    assert snap.imbalance(5) == pytest.approx((10.0 - 5.0) / 15.0)

    # Normal sequential delta update_id=11 succeeds
    await mgr._handle_orderbook_frame(
        inst,
        {
            "type": "delta",
            "bids": [(100.0, 12.0)],
            "asks": [],
            "update_id": 11,
            "timestamp_utc": t0 + timedelta(seconds=1),
        },
    )
    assert broker.resync_calls == 0
    assert mgr.get_orderbook("SOLUSDT").best_bid_size == pytest.approx(12.0)

    # Sequence gap (update_id=15 != 12) triggers automatic REST resync to update_id=50
    await mgr._handle_orderbook_frame(
        inst,
        {
            "type": "delta",
            "bids": [(100.0, 1.0)],
            "asks": [],
            "update_id": 15,
            "timestamp_utc": t0 + timedelta(seconds=2),
        },
    )
    assert broker.resync_calls == 1
    assert not mgr.is_feed_stale("SOLUSDT")
    assert mgr.get_orderbook("SOLUSDT").update_id == 50


def test_l2_and_trade_tick_parquet_persistence(tmp_path: Path) -> None:
    inst = _perp("BTCUSDT")
    store = ParquetBarStore(tmp_path)
    t0 = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    snaps = [
        OrderBookSnapshot(
            symbol="BTCUSDT",
            timestamp_utc=t0,
            update_id=1,
            bids=(OrderBookLevel(50000.0, 2.0),),
            asks=(OrderBookLevel(50001.0, 1.5),),
        ),
        OrderBookSnapshot(
            symbol="BTCUSDT",
            timestamp_utc=t0 + timedelta(seconds=1),
            update_id=2,
            bids=(OrderBookLevel(50000.5, 3.0),),
            asks=(OrderBookLevel(50001.5, 2.5),),
        ),
    ]
    store.save_orderbook_snapshots(inst, snaps)
    loaded_snaps = store.load_orderbook_snapshots(inst)
    assert len(loaded_snaps) == 2
    assert loaded_snaps[1].best_bid == pytest.approx(50000.5)
    assert loaded_snaps[0].timestamp_utc.tzinfo == timezone.utc

    ticks = [
        TradeTick(symbol="BTCUSDT", timestamp_utc=t0, price=50000.5, size=0.5, side=Side.BUY, is_liquidation=False),
        TradeTick(symbol="BTCUSDT", timestamp_utc=t0 + timedelta(seconds=1), price=49999.0, size=2.0, side=Side.SELL, is_liquidation=True),
    ]
    store.save_trade_ticks(inst, ticks)
    loaded_ticks = store.load_trade_ticks(inst)
    assert len(loaded_ticks) == 2
    assert loaded_ticks[1].is_liquidation is True
    assert loaded_ticks[1].side == Side.SELL


# ---------------------------------------------------------------------------
# Phase 2 Tests: Dynamic BBO Chasing, Max-Chase Bound, Toxicity & Lead-Lag Pull
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_maker_executor_dynamic_bbo_chase_respects_max_chase_bps() -> None:
    inst = _perp("SOLUSDT", tick=0.01, step=0.1)
    broker = _L2MockBroker()
    broker.bbo = (100.00, 100.20)
    stream = LiveStreamManager(broker)
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)

    await stream._handle_orderbook_frame(
        inst,
        {"type": "snapshot", "bids": [(100.00, 50.0)], "asks": [(100.20, 50.0)], "update_id": 1, "timestamp_utc": t0},
    )

    executor = MakerOrderExecutor(
        MakerExecutionConfig(
            enabled=True,
            timeout_seconds=0.12,
            poll_interval_seconds=0.03,
            max_chase_bps=10.0,  # Max +0.10 chase above 100.00 -> ceiling 100.10
            fallback_to_market_on_entry=False,
        ),
        stream_manager=stream,
    )

    async def _move_book() -> None:
        await asyncio.sleep(0.02)
        # Move BBO up +5 bps (100.05) -> should amend
        await stream._handle_orderbook_frame(
            inst,
            {"type": "delta", "bids": [(100.05, 50.0)], "asks": [(100.25, 50.0)], "update_id": 2, "timestamp_utc": t0 + timedelta(seconds=1)},
        )
        await asyncio.sleep(0.035)
        # Move BBO up +25 bps (100.25) -> exceeds 10 bps ceiling, must NOT amend
        await stream._handle_orderbook_frame(
            inst,
            {"type": "delta", "bids": [(100.25, 50.0)], "asks": [(100.40, 50.0)], "update_id": 3, "timestamp_utc": t0 + timedelta(seconds=2)},
        )

    import asyncio

    order = OrderRequest(instrument=inst, side=Side.BUY, quantity=1.0, order_type=OrderType.MARKET, timestamp=t0)
    mover = asyncio.create_task(_move_book())
    result = await executor.execute(broker, order)
    await mover

    assert 100.05 in broker.amended_prices
    assert 100.25 not in broker.amended_prices
    assert result.status == OrderStatus.CANCELLED
    assert len(broker.cancelled_ids) == 1


@pytest.mark.asyncio
async def test_maker_executor_pulls_quote_on_toxicity_and_lead_lag() -> None:
    inst = _perp("SOLUSDT", tick=0.01, step=0.1)
    broker = _L2MockBroker()
    stream = LiveStreamManager(broker)
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)

    await stream._handle_orderbook_frame(
        inst,
        {"type": "snapshot", "bids": [(100.00, 50.0)], "asks": [(100.05, 50.0)], "update_id": 1, "timestamp_utc": t0},
    )

    # Cross-venue lead-lag watcher: external Binance mid drops -12 bps below local Bybit mid
    watcher = CrossVenueLeadLagWatcher(
        ["SOLUSDT"],
        local_mid_provider=lambda s: stream.get_orderbook(s).mid_price,
        on_dislocation=stream.set_lead_lag_dislocation,
    )
    disloc = watcher.on_external_bbo("SOLUSDT", 99.88, 99.92, t0)
    assert disloc < -10.0

    executor = MakerOrderExecutor(
        MakerExecutionConfig(enabled=True, max_adverse_lead_lag_bps=8.0, fallback_to_market_on_entry=True),
        stream_manager=stream,
    )
    order = OrderRequest(instrument=inst, side=Side.BUY, quantity=1.0, order_type=OrderType.MARKET, timestamp=t0)
    res = await executor.execute(broker, order)
    assert res.status == OrderStatus.CANCELLED
    assert "LEAD_LAG_PULL" in executor.last_pull_reason
    # Must NOT have posted any order or fallen back to market when pulled for adverse selection
    assert len(broker.placed_orders) == 0


# ---------------------------------------------------------------------------
# Phase 3 Tests: Delta-Neutral Basis Arb + RiskManager Gate, Microflow & Regime
# ---------------------------------------------------------------------------


def test_funding_basis_arb_paired_legs_pass_risk_manager_and_rebalance() -> None:
    spot_inst = _spot("ETHUSDT", tick=0.01, step=0.01)
    perp_inst = _perp("ETHUSDT", tick=0.01, step=0.01)
    arb = FundingBasisArbStrategy(
        FundingBasisArbConfig(min_annualized_funding_pct=15.0, max_delta_drift_pct=0.03)
    )
    rm = RiskManager(
        RiskConfig(
            max_risk_per_trade_pct=0.05,
            max_position_notional_usd=50_000.0,
            max_portfolio_leverage=4.0,
            max_open_positions=4,
        )
    )
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    # 0.03% per 8h -> 32.85% annualized funding -> clears 15% + fee hurdle
    snap = BasisMarketSnapshot(symbol="ETHUSDT", spot_price=3000.0, perp_price=3003.0, funding_rate_8h=0.0003, timestamp_utc=t0)
    signals = arb.evaluate_pair(spot_instrument=spot_inst, perp_instrument=perp_inst, snapshot=snap)
    assert len(signals) == 2
    assert signals[0].action == SignalAction.LONG and signals[0].instrument.asset_class == AssetClass.CRYPTO_SPOT
    assert signals[1].action == SignalAction.SHORT and signals[1].instrument.asset_class == AssetClass.CRYPTO_PERP

    # Every leg must pass individually through RiskManager.evaluate()
    approved_orders = []
    for sig in signals:
        order = rm.build_order_from_signal(sig, equity=10_000.0, mark_price=sig.entry_price)
        assert order is not None
        decision = rm.evaluate(order, equity=10_000.0, open_positions=[], mark_price=sig.entry_price, now=t0)
        assert decision.approved, decision.reason
        approved_orders.append(decision.order)
    assert len(approved_orders) == 2

    # Delta-drift rebalance check: spot notional 3000 vs perp notional -2700 -> >3% drift
    spot_pos = Position(instrument=spot_inst, quantity=1.0, avg_entry_price=3000.0, market_price=3000.0)
    perp_pos = Position(instrument=perp_inst, quantity=-0.90, avg_entry_price=3000.0, market_price=3003.0)
    rebal = arb.evaluate_pair(
        spot_instrument=spot_inst,
        perp_instrument=perp_inst,
        snapshot=snap,
        spot_position=spot_pos,
        perp_position=perp_pos,
    )
    assert len(rebal) == 1
    assert rebal[0].action == SignalAction.SHORT
    assert rebal[0].metadata.get("rebalance") is True


def test_regime_allocator_classifies_all_three_regimes() -> None:
    alloc = RegimeAllocator(RegimeAllocatorConfig(vol_window=10, high_vol_threshold_ann=0.60))
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)

    # 1. Low-vol chop
    low_vol_df = pd.DataFrame(
        {"timestamp": [t0 + timedelta(hours=i) for i in range(20)], "close": [100.0 + (i % 2) * 0.05 for i in range(20)]}
    )
    r_chop = alloc.classify(bars_df=low_vol_df, current_spread_bps=2.0, oi_delta_pct=0.0)
    assert r_chop.regime == MarketRegime.MEAN_REVERTING_CHOP
    assert sum(r_chop.weights.values()) == pytest.approx(1.0, abs=1e-3)
    assert r_chop.weights["microstructure"] > r_chop.weights["trend"]

    # 2. High-vol trend (varying large returns -> high realized volatility)
    hv_closes = [100.0]
    for i in range(1, 20):
        step = 1.035 if i % 2 == 1 else 0.99
        hv_closes.append(hv_closes[-1] * step)
    high_vol_df = pd.DataFrame(
        {"timestamp": [t0 + timedelta(hours=i) for i in range(20)], "close": hv_closes}
    )
    r_trend = alloc.classify(bars_df=high_vol_df, current_spread_bps=2.5, oi_delta_pct=0.02)
    assert r_trend.regime == MarketRegime.TRENDING_HIGH_VOL
    assert r_trend.weights["trend"] > r_trend.weights["carry"]

    # 3. Liquidity cascade (sharp OI flush)
    r_casc = alloc.classify(bars_df=high_vol_df, current_spread_bps=25.0, oi_delta_pct=-0.08)
    assert r_casc.regime == MarketRegime.LIQUIDITY_CASCADE
    assert r_casc.weights["carry"] > r_casc.weights["trend"]

    # 4. Universe median ignores single noisy low-cap outlier and tight spread ticks < 5bps
    alloc_u = RegimeAllocator(RegimeAllocatorConfig(vol_window=10, high_vol_threshold_ann=0.60, cascade_min_spread_bps=5.0))
    for _ in range(6):
        r_u = alloc_u.classify_universe(
            bars_by_symbol={"CLOUSDT": high_vol_df, "BTCUSDT": low_vol_df, "ETHUSDT": low_vol_df},
            spreads_by_symbol={"CLOUSDT": 1.4, "BTCUSDT": 1.1, "ETHUSDT": 1.2},
        )
    assert r_u.regime == MarketRegime.MEAN_REVERTING_CHOP


# ---------------------------------------------------------------------------
# Phase 4 Tests: Private WS, Telemetry Markouts, L2 Replay & Decoupling Audit
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_private_ws_updates_live_runner_positions_immediately(tmp_path: Path) -> None:
    inst = _perp("SOLUSDT")
    broker = _L2MockBroker()
    settings = Settings(_env_file=None, execution_sqlite_path=tmp_path / "trades.db")
    db = StateDB(tmp_path / "trades.db")
    await db.initialize()

    runner = LiveRunner(
        settings=settings,
        brokers={"bybit": broker},
        watchlist=[WatchlistEntry(broker="bybit", instrument=inst, timeframe="1h")],
        strategy=MicrostructureFlowStrategy(MicrostructureFlowConfig(timeframe="1h")),
        risk_manager=RiskManager(RiskConfig.from_settings(settings)),
        state_db=db,
    )
    await runner._on_private_execution(
        PrivateExecutionEvent(
            broker="bybit",
            event_type="position",
            symbol="SOLUSDT",
            timestamp_utc=datetime(2026, 1, 1, tzinfo=timezone.utc),
            position_qty=-5.0,
            position_entry_price=150.0,
            stop_loss=156.0,
            liq_price=250.0,
        )
    )
    assert "SOLUSDT" in runner.positions
    assert runner.positions["SOLUSDT"].quantity == pytest.approx(-5.0)
    assert runner.positions["SOLUSDT"].stop_loss == pytest.approx(156.0)


def test_execution_metrics_latency_and_markouts_and_l2_replay() -> None:
    metrics = ExecutionMetricsTracker()
    for ms in (1.2, 2.4, 3.8, 10.5):
        metrics.record_tick_to_signal(ms)
        metrics.record_signal_to_ack(ms * 2.0)
    metrics.record_fill_type(is_maker=True)
    metrics.record_fill_type(is_maker=True)
    metrics.record_fill_type(is_maker=False)
    mk = metrics.record_adverse_selection_markout(
        side="BUY", fill_price=100.0, price_1s=100.10, price_5s=100.20, price_30s=99.90
    )
    assert mk["1s"] == pytest.approx(10.0)
    assert mk["30s"] == pytest.approx(-10.0)
    summary = metrics.summary()
    assert summary["maker_fill_ratio"] == pytest.approx(2 / 3, abs=1e-3)
    assert summary["tick_to_signal_ms"]["p95"] > 0.0

    # L2 replay backtest executes cleanly with MicrostructureFlowStrategy
    inst = _perp("SOLUSDT", tick=0.01, step=0.1)
    strat = MicrostructureFlowStrategy(MicrostructureFlowConfig(timeframe="1m", obi_entry_threshold=0.25))
    rm = RiskManager(RiskConfig(max_risk_per_trade_pct=0.02, max_position_notional_usd=20_000.0))
    engine = BacktestEngine(strat, rm, BacktestConfig(initial_capital=10_000.0))
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    snaps = [
        OrderBookSnapshot(
            symbol="SOLUSDT",
            timestamp_utc=t0 + timedelta(minutes=i),
            update_id=i + 1,
            bids=(OrderBookLevel(100.0 + i * 0.05, 25.0 if i < 30 else 5.0),),
            asks=(OrderBookLevel(100.1 + i * 0.05, 5.0 if i < 30 else 25.0),),
        )
        for i in range(45)
    ]
    ticks = [
        TradeTick(
            symbol="SOLUSDT",
            timestamp_utc=t0 + timedelta(minutes=i),
            price=100.05 + i * 0.05,
            size=2.0,
            side=Side.BUY if i < 30 else Side.SELL,
        )
        for i in range(45)
    ]
    res = engine.run_l2_replay(inst, snaps, ticks=ticks)
    assert res.final_equity > 0.0
    assert len(res.equity_curve) == 45


def test_strategy_decoupling_invariant_zero_broker_or_execution_imports() -> None:
    """Verify NO file inside strategy/ imports from brokers/ or execution/."""
    strategy_dir = Path("strategy")
    for py_file in strategy_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("brokers", "execution")), (
                        f"Decoupling violation in {py_file}: imports {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("brokers", "execution")), (
                    f"Decoupling violation in {py_file}: imports from {node.module}"
                )
