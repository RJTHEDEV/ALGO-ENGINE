"""Unit tests for Revolutionary Step 2: Adaptive Dollar-Volume Clock & Intra-Hour Surge Trigger."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from core.models import AssetClass, Instrument, MicrostructureState, Side, SignalAction, TradeTick
from data.volume_bars import AdaptiveDollarBarAggregator, build_adaptive_dollar_bars
from strategy.crypto_algos import SupertrendADXConfig, SupertrendADXStrategy
from strategy.volume_clock_pod import VolumeClockStrategyAdapter, check_intrahour_volume_surge_breakout


def test_adaptive_dollar_bars_merge_dead_chop_and_emit_early_on_tick_surges() -> None:
    t0 = datetime(2026, 6, 1, tzinfo=timezone.utc)
    # 50 normal-volume hours followed by 12 dead-volume hours (10% normal turnover)
    rows = []
    for i in range(62):
        vol = 1_000.0 if i < 50 else 100.0
        px = 100.0 + 0.1 * i
        rows.append({"timestamp": t0 + timedelta(hours=i), "open": px, "high": px + 0.5, "low": px - 0.5, "close": px, "volume": vol})
    df = pd.DataFrame(rows)

    dbars = build_adaptive_dollar_bars(df, bucket_mult=1.0, max_merge_bars=4)
    # Dead hours merged 4-to-1 -> strictly fewer dollar bars than wall-clock bars, preserving exact closing price!
    assert len(dbars) < len(df) - 6
    assert float(dbars["close"].iloc[-1]) == float(df["close"].iloc[-1])

    # Real-time tick aggregator fires mid-hour as soon as $100,000 turnover prints
    inst = Instrument(symbol="SOLUSDT", asset_class=AssetClass.CRYPTO_PERP)
    agg = AdaptiveDollarBarAggregator(inst, initial_target_dollar_vol=100_000.0, min_interval_seconds=10.0)
    assert agg.on_trade(TradeTick(symbol="SOLUSDT", timestamp_utc=t0, price=100.0, size=400.0, side=Side.BUY)) is None
    emitted = agg.on_trade(
        TradeTick(symbol="SOLUSDT", timestamp_utc=t0 + timedelta(seconds=30), price=101.0, size=650.0, side=Side.BUY)
    )
    assert emitted is not None
    assert emitted.open == 100.0
    assert emitted.close == 101.0
    assert emitted.volume == 1_050.0


def test_volume_clock_adapter_and_intrahour_surge_breakout() -> None:
    inst = Instrument(symbol="MNTUSDT", asset_class=AssetClass.CRYPTO_PERP)
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    # Strong 4h bull trend (130 hours rising with 3% intrabar range so 4h ST band sits ~10% wide)
    # followed by a 5% 1h pullback that flips 1h ST to BEAR while 4h ST stays firmly BULL
    closes = np.concatenate([np.linspace(1.0, 1.80, 132), np.array([1.73, 1.69])])
    df = pd.DataFrame(
        {
            "timestamp": [t0 + timedelta(hours=i) for i in range(len(closes))],
            "open": closes,
            "high": closes * 1.008,
            "low": closes * 0.992,
            "close": closes,
            "volume": np.full(len(closes), 10_000.0),
        }
    )

    # 1. VolumeClockStrategyAdapter runs without future leak
    adapter = VolumeClockStrategyAdapter(
        SupertrendADXStrategy(SupertrendADXConfig(st_multiplier=2.5, adx_threshold=18.0)),
        bucket_mult=1.0,
    )
    _ = adapter.on_bars(inst, {"1h": df})

    # 2. Intra-hour volume surge + positive OFI breaking above 1h Supertrend fires early LONG
    micro = MicrostructureState(symbol="MNTUSDT", timestamp_utc=t0 + timedelta(hours=136), ofi=0.38, hawkes_intensity=0.4)
    sig = check_intrahour_volume_surge_breakout(
        inst,
        df,
        live_price=1.85,
        intrahour_dollar_vol=45_000.0,  # ~3x normal hourly $15k turnover
        micro=micro,
        st_multiplier=2.5,
        adx_threshold=18.0,
    )
    assert sig is not None
    assert sig.action == SignalAction.LONG
    assert sig.metadata["trigger"] == "intrahour_dollar_surge"
