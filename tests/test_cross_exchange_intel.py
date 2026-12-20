"""Tests for Tier 1 & Tier 2 CrossExchangeIntel feeds."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np

from core.models import Side
from data.cross_exchange_intel import (
    CrossExchangeIntelClient,
    CrossExchangeIntelSnapshot,
    compute_coinbase_premium_bps,
    compute_eth_btc_regime,
    parse_deribit_options_summary,
)

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)


def test_coinbase_premium_and_eth_btc_regime() -> None:
    prem = compute_coinbase_premium_bps(45_045.0, 45_000.0)
    assert prem is not None and abs(prem - 10.0) < 0.01

    up = np.linspace(0.030, 0.038, 60)
    reg_up, ratio = compute_eth_btc_regime(up)
    assert reg_up == "ALT_SEASON" and ratio == 0.038

    dn = np.linspace(0.038, 0.030, 60)
    reg_dn, _ = compute_eth_btc_regime(dn)
    assert reg_dn == "BTC_DOMINANCE"


def test_deribit_options_term_structure_and_put_call_skew() -> None:
    exp7 = (NOW + timedelta(days=7)).strftime("%d%b%y").upper()
    exp30 = (NOW + timedelta(days=30)).strftime("%d%b%y").upper()
    rows = [
        {"instrument_name": f"BTC-{exp7}-45000-C", "mark_iv": 68.0, "underlying_price": 45_000.0},
        {"instrument_name": f"BTC-{exp7}-40000-P", "mark_iv": 74.0, "underlying_price": 45_000.0},
        {"instrument_name": f"BTC-{exp7}-50000-C", "mark_iv": 62.0, "underlying_price": 45_000.0},
        {"instrument_name": f"BTC-{exp30}-45000-C", "mark_iv": 58.0, "underlying_price": 45_000.0},
    ]
    iv7, iv30, slope, skew = parse_deribit_options_summary(rows, now=NOW)
    assert iv7 == 68.0 and iv30 == 58.0
    assert slope == 10.0  # backwardation stress
    assert skew == 12.0  # put skew > call skew


def test_snapshot_alerts_and_live_smoke_non_fatal() -> None:
    snap = CrossExchangeIntelSnapshot(
        timestamp_utc=NOW,
        usdc_peg_bps=-42.0,
        deribit_term_slope=5.0,
        deribit_put_call_skew=7.0,
    )
    assert snap.depeg_alert is True
    assert snap.options_stress is True

    # Offline/fail-safe check: client never raises even if endpoints are unreachable
    client = CrossExchangeIntelClient(timeout_seconds=0.01)
    assert client.latest is None

    dom_snap = CrossExchangeIntelSnapshot(timestamp_utc=NOW, eth_btc_regime="BTC_DOMINANCE")
    assert dom_snap.alt_long_size_multiplier("SOLUSDT", Side.BUY) == 0.5
    assert dom_snap.alt_long_size_multiplier("SOLUSDT", Side.SELL) == 1.0
    assert dom_snap.alt_long_size_multiplier("BTCUSDT", Side.BUY) == 1.0
    assert dom_snap.options_stress_size_multiplier() == 1.0
    stress_snap = CrossExchangeIntelSnapshot(timestamp_utc=NOW, deribit_term_slope=5.0)
    assert stress_snap.options_stress_size_multiplier() == 0.65
