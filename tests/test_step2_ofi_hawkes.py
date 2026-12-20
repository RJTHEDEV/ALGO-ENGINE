"""Unit & integration tests for Step 2: Multi-Level OFI + Hawkes Cascade Detector."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from core.models import (
    AssetClass,
    Instrument,
    MicrostructureState,
    OrderBookLevel,
    OrderBookSnapshot,
    OrderRequest,
    OrderType,
    Side,
    SignalAction,
    TradeTick,
)
from data.ofi_hawkes import HawkesCascadeDetector, MultiLevelOFITracker
from data.streams import MicrostructureTracker
from execution.maker_executor import MakerExecutionConfig, MakerOrderExecutor
from strategy.liquidation_exhaustion import LiquidationExhaustionConfig, LiquidationExhaustionStrategy


def _make_book(
    ts: datetime,
    bids: list[tuple[float, float]],
    asks: list[tuple[float, float]],
    uid: int = 1,
) -> OrderBookSnapshot:
    return OrderBookSnapshot(
        symbol="SOLUSDT",
        timestamp_utc=ts,
        update_id=uid,
        bids=tuple(OrderBookLevel(price=p, size=s) for p, s in bids),
        asks=tuple(OrderBookLevel(price=p, size=s) for p, s in asks),
    )


def test_multi_level_ofi_detects_silent_bid_pull_at_constant_price() -> None:
    t0 = datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone.utc)
    tracker = MultiLevelOFITracker(levels=3, ewma_alpha=0.8)

    # Initial balanced book: static OBI = 0.0
    snap1 = _make_book(
        t0,
        bids=[(100.0, 50.0), (99.9, 50.0), (99.8, 50.0)],
        asks=[(100.1, 50.0), (100.2, 50.0), (100.3, 50.0)],
        uid=1,
    )
    assert tracker.update(snap1) == 0.0

    # Bids silently pull 80% of size while asks add size at unchanged BBO prices
    snap2 = _make_book(
        t0 + timedelta(milliseconds=100),
        bids=[(100.0, 10.0), (99.9, 10.0), (99.8, 10.0)],
        asks=[(100.1, 90.0), (100.2, 90.0), (100.3, 90.0)],
        uid=2,
    )
    ofi = tracker.update(snap2)
    assert ofi < -0.70

    # Bid price steps up aggressively -> strongly positive OFI impulse
    snap3 = _make_book(
        t0 + timedelta(milliseconds=200),
        bids=[(100.05, 120.0), (100.0, 100.0), (99.9, 80.0)],
        asks=[(100.15, 30.0), (100.25, 30.0), (100.35, 30.0)],
        uid=3,
    )
    ofi_up = tracker.update(snap3)
    assert ofi_up > 0.50


def test_hawkes_detector_self_excitation_and_exhaustion_rollover() -> None:
    with pytest.raises(ValueError, match="alpha < beta"):
        HawkesCascadeDetector(alpha=1.5, beta=1.2)

    t0 = datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone.utc)
    hawkes = HawkesCascadeDetector(mu=0.05, alpha=0.85, beta=1.25, cascade_threshold=1.50, rollover_ratio=0.70)
    assert 0.0 < hawkes.branching_ratio < 1.0

    # Burst of sell liquidations (longs getting liquidated) excites lambda above cascade_threshold
    for k in range(3):
        hawkes.on_event(t0 + timedelta(milliseconds=100 * k), notional_usd=25_000.0, side=Side.SELL, is_liquidation=True)

    t_peak = t0 + timedelta(milliseconds=200)
    assert hawkes.is_cascade_active(t_peak)
    assert hawkes.cascade_sign == -1
    # At peak, rollover is False even if OFI is positive
    assert not hawkes.is_exhaustion_rollover(t_peak, ofi=0.30)

    # 1.2s later with no further liquidations, intensity decays below 70% of peak -> rollover triggers when OFI > 0
    t_decay = t_peak + timedelta(seconds=1.2)
    assert hawkes.intensity_at(t_decay) < 0.70 * hawkes.episode_peak
    assert not hawkes.is_exhaustion_rollover(t_decay, ofi=-0.20)  # selling still continuing
    assert hawkes.is_exhaustion_rollover(t_decay, ofi=0.25)  # passive bids absorbing!


def test_microstructure_tracker_and_maker_quote_pulling() -> None:
    t0 = datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone.utc)
    mt = MicrostructureTracker("SOLUSDT")
    mt.on_orderbook(
        _make_book(t0, bids=[(100.0, 40.0), (99.9, 40.0)], asks=[(100.1, 40.0), (100.2, 40.0)], uid=1)
    )
    for k in range(3):
        mt.on_trade(
            TradeTick(
                symbol="SOLUSDT",
                timestamp_utc=t0 + timedelta(milliseconds=50 * (k + 1)),
                price=100.0,
                size=300.0,
                side=Side.SELL,
                is_liquidation=True,
            )
        )
    st = mt.state
    assert st.hawkes_intensity >= 2.50

    inst = Instrument(symbol="SOLUSDT", asset_class=AssetClass.CRYPTO_PERP, tick_size=0.01, qty_step=0.1)
    exec_engine = MakerOrderExecutor(MakerExecutionConfig(max_hawkes_intensity=2.50, max_adverse_ofi=0.65))
    buy_order = OrderRequest(instrument=inst, side=Side.BUY, order_type=OrderType.LIMIT, quantity=1.0, limit_price=100.0)
    reason = exec_engine._check_adverse_pull(
        order=buy_order,
        quote_price=100.0,
        initial_queue_vol=40.0,
        book=mt.latest_book,
        micro=st,
    )
    assert "HAWKES_CASCADE_PULL" in reason


def test_pod_c_blocks_accelerating_hawkes_and_snipes_rollover() -> None:
    inst = Instrument(symbol="SOLUSDT", asset_class=AssetClass.CRYPTO_PERP, tick_size=0.01, qty_step=0.1)
    t0 = datetime(2026, 12, 20, 0, 0, tzinfo=timezone.utc)
    rows = []
    px = 100.0
    for i in range(40):
        ts = t0 + timedelta(hours=i)
        if i < 38:
            c = px - 0.1 * (i % 3)
            rows.append({"timestamp": ts, "open": c, "high": c + 0.5, "low": c - 0.5, "close": c, "volume": 1000.0})
        elif i == 38:
            rows.append({"timestamp": ts, "open": 99.0, "high": 99.2, "low": 95.0, "close": 95.2, "volume": 2500.0})
        else:
            # Extreme >3x ATR flush + oversold RSI
            rows.append({"timestamp": ts, "open": 95.2, "high": 95.3, "low": 88.0, "close": 90.0, "volume": 6000.0})
    df = pd.DataFrame(rows)

    strat = LiquidationExhaustionStrategy(LiquidationExhaustionConfig(entry_timeframe="1h"))

    # 1. Accelerating Hawkes waterfall (hawkes_intensity=3.2, hawkes_exhaustion=False) -> MUST BLOCK knife-catch
    strat.update_microstructure(
        "SOLUSDT",
        MicrostructureState(
            symbol="SOLUSDT",
            timestamp_utc=t0 + timedelta(hours=39),
            obi=0.25,
            ofi=0.20,
            liquidation_imbalance=-500.0,
            liquidation_usd_60s=45_000.0,
            hawkes_intensity=3.20,
            hawkes_exhaustion=False,
        ),
    )
    assert strat.on_bars(inst, {"1h": df}) is None

    # 2. Hawkes rollover (intensity decayed + hawkes_exhaustion=True + positive OFI) -> SNIPES LONG
    strat.update_microstructure(
        "SOLUSDT",
        MicrostructureState(
            symbol="SOLUSDT",
            timestamp_utc=t0 + timedelta(hours=39),
            obi=0.05,
            ofi=0.28,
            liquidation_imbalance=-500.0,
            liquidation_usd_60s=45_000.0,
            hawkes_intensity=1.10,
            hawkes_exhaustion=True,
        ),
    )
    sig = strat.on_bars(inst, {"1h": df})
    assert sig is not None
    assert sig.action == SignalAction.LONG
    assert sig.metadata["trigger"] == "l2_hawkes_rollover"
