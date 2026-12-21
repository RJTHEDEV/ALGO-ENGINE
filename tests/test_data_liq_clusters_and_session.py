"""Unit tests for LiquidationClusterMapper & SessionTimingModel."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from core.models import Side
from risk.liquidation_clusters import LiquidationClusterConfig, LiquidationClusterMapper
from strategy.session_timing import SessionTimingConfig, SessionTimingModel


def test_liquidation_cluster_mapper_nudges_stop_past_25x_retail_pocket() -> None:
    t0 = datetime(2026, 6, 1, tzinfo=timezone.utc)
    rows = []
    for i in range(40):
        # Massive volume spike anchored at 100.0 (25x isolated long liq sits at 100 * (1 - 0.038) = 96.20)
        vol = 50_000.0 if i == 25 else 500.0
        px = 100.0 if i <= 25 else 101.0
        rows.append({"timestamp": t0 + timedelta(hours=i), "open": px - 0.1, "high": px + 0.3, "low": px - 0.2, "close": px, "volume": vol})
    df = pd.DataFrame(rows)

    mapper = LiquidationClusterMapper(LiquidationClusterConfig(enable_sl_nudge=True))
    # Proposed SL = 96.30 sits right inside +-45 bps of the 96.20 25x liquidation cluster!
    res = mapper.assess(symbol="SOLUSDT", df=df, side=Side.BUY, entry_price=101.0, proposed_sl=96.30)
    assert res is not None
    assert res.nudged is True
    assert res.adjusted_sl < 96.20
    assert res.nudge_bps <= 80.5


def test_session_timing_defers_imminent_adverse_funding_and_classifies_sessions() -> None:
    model = SessionTimingModel(SessionTimingConfig(weekend_size_multiplier=0.85, pre_funding_guard_minutes=12.0))

    # 1. 7 minutes before 16:00 UTC funding while paying +0.04% on LONG -> defer!
    ts_pre_fund = datetime(2026, 12, 17, 15, 53, tzinfo=timezone.utc)  # Thursday
    d1 = model.evaluate(ts_pre_fund, side=Side.BUY, funding_rate_8h=0.00040)
    assert d1.session == "US_INSTITUTIONAL"
    assert d1.minutes_to_funding == 7.0
    assert d1.defer_pre_funding_entry is True

    # 2. Same timestamp for SHORT (SHORT *receives* +0.04% funding!) -> do NOT defer!
    d2 = model.evaluate(ts_pre_fund, side=Side.SELL, funding_rate_8h=0.00040)
    assert d2.defer_pre_funding_entry is False

    # 3. Sunday thin liquidity -> WEEKEND_THIN multiplier
    ts_sun = datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc)
    d3 = model.evaluate(ts_sun, side=Side.BUY, funding_rate_8h=0.00005)
    assert d3.session == "WEEKEND_THIN"
    assert d3.size_multiplier == 0.85
