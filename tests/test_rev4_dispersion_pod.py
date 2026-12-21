"""Unit tests for Revolutionary Step 4: 1L/1S Market-Neutral Dispersion & Funding-Carry Pod."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from core.models import AssetClass, Instrument, Position, SignalAction
from strategy.dispersion_carry import DispersionCarryConfig, DispersionFundingCarryPod


def _universe_bars(n: int = 200) -> tuple[dict[str, Instrument], dict[str, pd.DataFrame]]:
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    rng = np.random.default_rng(123)
    mkt = rng.normal(0.0005, 0.008, size=n)

    profiles = {
        "MNTUSDT": 0.0025,   # Strong idiosyncratic leader
        "SUIUSDT": 0.0008,
        "SOLUSDT": 0.0001,
        "TRXUSDT": -0.0004,
        "LTCUSDT": -0.0025,  # Weak idiosyncratic laggard
    }
    insts = {}
    dfs = {}
    for sym, alpha in profiles.items():
        insts[sym] = Instrument(symbol=sym, asset_class=AssetClass.CRYPTO_PERP)
        r = mkt + alpha + rng.normal(0.0, 0.004, size=n)
        c = 100.0 * np.exp(np.cumsum(r))
        dfs[sym] = pd.DataFrame(
            {
                "timestamp": [t0 + timedelta(hours=i) for i in range(n)],
                "open": c,
                "high": c * 1.008,
                "low": c * 0.992,
                "close": c,
                "volume": np.full(n, 5_000.0),
            }
        )
    return insts, dfs


def test_dispersion_carry_pod_emits_beta_neutral_1l_1s_in_chop_and_unwinds_on_cascade() -> None:
    insts, dfs = _universe_bars(200)
    pod = DispersionFundingCarryPod(DispersionCarryConfig(min_chop_posterior=0.55, min_spread_z=1.5))
    funding = {"MNTUSDT": -0.0002, "LTCUSDT": 0.0004}  # MNT pays longs, LTC pays shorts!

    # 1. Blocked when Student-t HMM says TREND (p_chop = 0.20 < 0.55)
    assert pod.evaluate_universe(instruments=insts, bars_by_symbol=dfs, open_positions={}, funding_by_symbol=funding, p_chop=0.20) == []

    # 2. Emits atomic 1-LONG (MNTUSDT) + 1-SHORT (LTCUSDT) when P(CHOP) = 0.72
    sigs = pod.evaluate_universe(instruments=insts, bars_by_symbol=dfs, open_positions={}, funding_by_symbol=funding, p_chop=0.72)
    assert len(sigs) == 2
    by_act = {s.action: s for s in sigs}
    assert by_act[SignalAction.LONG].instrument.symbol == "MNTUSDT"
    assert by_act[SignalAction.SHORT].instrument.symbol == "LTCUSDT"

    # 3. Emergency unwinds both legs if Student-t HMM detects LIQUIDITY_CASCADE (p_cascade >= 0.35)
    open_pos = {
        "MNTUSDT": Position(instrument=insts["MNTUSDT"], quantity=1.0, avg_entry_price=120.0, market_price=122.0),
        "LTCUSDT": Position(instrument=insts["LTCUSDT"], quantity=-1.0, avg_entry_price=80.0, market_price=79.0),
    }
    unwind = pod.evaluate_universe(
        instruments=insts,
        bars_by_symbol=dfs,
        open_positions=open_pos,
        funding_by_symbol=funding,
        p_chop=0.10,
        p_cascade=0.60,
    )
    assert len(unwind) == 2
    assert all(s.action == SignalAction.FLAT for s in unwind)
