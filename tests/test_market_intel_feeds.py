"""Unit tests for the 4 zero-API-key market intelligence feeds:
1. Bybit Long/Short Retail Account Ratio contrarian crowding
2. Bybit allLiquidation cascade toxicity boost in MicrostructureTracker
3. 23-Pair Cross-Market Breadth Engine
4. Deribit Public BTC DVOL Options Implied Volatility stress throttle
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pytest

from core.models import Side, TradeTick
from data.market_intel import DeribitDVOLClient, compute_market_breadth
from data.sentiment import SentimentSnapshot
from data.streams import MicrostructureTracker


def test_long_short_ratio_contrarian_sizing() -> None:
    # Crowded retail long (78% accounts long) -> trims LONG to 0.80x, boosts SHORT to 1.10x
    crowded_long = SentimentSnapshot(symbol="SOLUSDT", long_short_buy_ratio=0.78)
    assert crowded_long.size_multiplier(Side.BUY) == 0.80
    assert crowded_long.size_multiplier(Side.SELL) == 1.10

    # Crowded retail short (22% accounts long) -> boosts LONG to 1.10x, trims SHORT to 0.80x
    crowded_short = SentimentSnapshot(symbol="SOLUSDT", long_short_buy_ratio=0.22)
    assert crowded_short.size_multiplier(Side.BUY) == 1.10
    assert crowded_short.size_multiplier(Side.SELL) == 0.80


def test_liquidation_cascade_boosts_microstructure_toxicity() -> None:
    now = datetime(2026, 12, 17, 15, 0, tzinfo=timezone.utc)
    t_normal = MicrostructureTracker("SOLUSDT")
    t_liq = MicrostructureTracker("SOLUSDT")

    for _ in range(5):
        t_normal.on_trade(TradeTick(symbol="SOLUSDT", timestamp_utc=now, price=100.0, size=10.0, side=Side.SELL, is_liquidation=False))
        t_liq.on_trade(TradeTick(symbol="SOLUSDT", timestamp_utc=now, price=100.0, size=10.0, side=Side.SELL, is_liquidation=True))

    assert t_liq.state.liquidation_imbalance == -50.0
    assert t_liq.state.toxicity_score > t_normal.state.toxicity_score + 0.10


def test_cross_market_breadth_regimes_and_tilt() -> None:
    # 8 BEAR, 2 BULL, 2 CHOP -> RISK_OFF (80% of trending pairs are BEAR, 66.7% of total)
    per_sym = {
        **{f"B{i}USDT": {"htf_trend": "BEAR", "htf_adx": 30.0} for i in range(8)},
        **{f"L{i}USDT": {"htf_trend": "BULL", "htf_adx": 28.0} for i in range(2)},
        **{f"C{i}USDT": {"htf_trend": "BULL", "htf_adx": 14.0} for i in range(2)},
    }
    snap = compute_market_breadth(per_sym)
    assert snap.regime == "RISK_OFF"
    assert snap.bear_count == 8 and snap.bull_count == 2 and snap.chop_count == 2
    assert snap.size_multiplier(Side.SELL) == 1.08
    assert snap.size_multiplier(Side.BUY) == 0.78


@pytest.mark.asyncio
async def test_deribit_dvol_client_stress_detection_and_caching() -> None:
    calls = 0

    def _mock_get(url: str, params: dict[str, Any], timeout: int = 6) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        # 20 calm hourly DVOL points around 50, then a sharp spike to 84 -> TAIL_STRESS
        rows = [[1700000000000 + i * 3600_000, 50.0, 51.0, 49.0, 50.0 + (i % 3) * 0.5] for i in range(20)]
        rows.append([1700000000000 + 21 * 3600_000, 75.0, 86.0, 74.0, 84.0])
        return {"result": {"data": rows}}

    client = DeribitDVOLClient(get_fn=_mock_get, cache_ttl_seconds=900.0)
    snap1 = await client.fetch_dvol()
    snap2 = await client.fetch_dvol()
    assert snap1 is not None and snap2 is not None
    assert calls == 1  # Served from 15-minute cache on second call
    assert snap1.regime == "TAIL_STRESS"
    assert snap1.size_multiplier == 0.65
