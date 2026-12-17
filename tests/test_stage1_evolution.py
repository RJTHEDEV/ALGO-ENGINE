"""Unit tests for Stage 1 Evolutionary Quant Upgrades (Stoikov Micro-Price, OI x Price Matrix, Vol-Targeting & Kelly)."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from core.models import AssetClass, Instrument, OrderBookLevel, OrderBookSnapshot, Side
from data.sentiment import SentimentSnapshot, classify_oi_price_regime
from data.streams import MicrostructureTracker
from risk.manager import RiskConfig, RiskManager


def test_stoikov_micro_price_and_book_slope() -> None:
    now = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
    # Heavy bid queue (90 vs 10) at top of book -> Stoikov micro-price leans strongly toward best_ask
    snap = OrderBookSnapshot(
        symbol="SOLUSDT",
        timestamp_utc=now,
        update_id=10,
        bids=(
            OrderBookLevel(price=100.00, size=90.0),
            OrderBookLevel(price=99.95, size=50.0),
        ),
        asks=(
            OrderBookLevel(price=100.10, size=10.0),
            OrderBookLevel(price=100.15, size=10.0),
        ),
    )
    assert snap.mid_price == 100.05
    # (100.00 * 10 + 100.10 * 90) / 100 = 100.09 -> +4 bps above mid
    assert abs(snap.micro_price - 100.09) < 1e-6
    assert snap.micro_price_edge_bps > 3.5
    assert snap.book_slope(20) > 0.60

    tracker = MicrostructureTracker("SOLUSDT")
    state = tracker.on_orderbook(snap)
    assert abs(state.micro_price_edge_bps - snap.micro_price_edge_bps) < 1e-6
    assert abs(state.book_slope - snap.book_slope(20)) < 1e-6


def test_oi_price_matrix_and_sentiment_size_multiplier() -> None:
    assert classify_oi_price_regime(+0.015, +0.020) == "fresh_long_trend"
    assert classify_oi_price_regime(-0.015, +0.020) == "fresh_short_trend"
    assert classify_oi_price_regime(+0.015, -0.020) == "short_squeeze_exhaustion"
    assert classify_oi_price_regime(-0.015, -0.020) == "long_liquidation_exhaustion"
    assert classify_oi_price_regime(+0.001, +0.001) == "neutral"

    # Fresh long trend with neutral funding boosts LONG, trims counter-trend SHORT
    s_fresh = SentimentSnapshot(symbol="SOLUSDT", regime="neutral", oi_price_regime="fresh_long_trend")
    assert s_fresh.size_multiplier(Side.BUY) == 1.10
    assert s_fresh.size_multiplier(Side.SELL) == 0.80

    # Crowded long + short squeeze exhaustion + extreme positive basis heavily throttles chasing LONG
    s_crowded = SentimentSnapshot(
        symbol="SOLUSDT",
        regime="crowded_long",
        oi_price_regime="short_squeeze_exhaustion",
        basis_bps=35.0,
    )
    assert s_crowded.size_multiplier(Side.BUY) == 0.40  # clamped floor
    assert s_crowded.size_multiplier(Side.SELL) == 1.15


def test_volatility_targeted_risk_parity_and_fractional_kelly() -> None:
    rm = RiskManager(
        RiskConfig(
            max_risk_per_trade_pct=0.045,
            vol_target_enabled=True,
            target_annual_vol=0.60,
            kelly_fraction=0.25,
            kelly_payoff_ratio=1.65,
        )
    )
    rng = np.random.default_rng(42)
    # Quiet asset (~35% annualized vol on 1h bars) -> scales UP (capped at 1.35x)
    quiet_rets = pd.Series(rng.normal(0.0, 0.35 / np.sqrt(8760.0), size=72))
    scale_q, ann_q = rm.compute_vol_target_scale(quiet_rets)
    assert scale_q > 1.10 and ann_q < 0.55

    # Hyper-volatile altcoin (~140% annualized vol on 1h bars) -> scales DOWN (floored at 0.50x)
    wild_rets = pd.Series(rng.normal(0.0, 1.40 / np.sqrt(8760.0), size=72))
    scale_w, ann_w = rm.compute_vol_target_scale(wild_rets)
    assert scale_w <= 0.55 and ann_w > 1.0

    # Quarter-Kelly sizing: negative expectancy (p=0.30, b=1.65 -> f* = -0.124) -> 0.0
    assert rm.compute_fractional_kelly_scale(0.30) == 0.0
    # Positive edge (p=0.55, b=1.65 -> f* = 0.277, 0.25*f* = 0.069 > 0.045 -> scales up to 1.30x cap)
    assert rm.compute_fractional_kelly_scale(0.55) == 1.30
    # Moderate edge (p=0.43, b=1.65 -> f* = 0.0845, 0.25*f* = 0.0211 -> floored at 0.50x)
    assert rm.compute_fractional_kelly_scale(0.43) == 0.50
