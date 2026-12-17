"""Tests for Frontier 2: Pod C Forced-Liquidation Exhaustion Sniper."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from core.models import AssetClass, Instrument, MicrostructureState, Position, SignalAction
from strategy.liquidation_exhaustion import LiquidationExhaustionConfig, LiquidationExhaustionStrategy
from strategy.registry import build_strategy, list_strategies


def _make_inst(symbol: str = "SOLUSDT") -> Instrument:
    return Instrument(
        symbol=symbol,
        exchange="BYBIT",
        asset_class=AssetClass.CRYPTO_PERP,
        tick_size=0.01,
        qty_step=0.1,
        min_qty=0.1,
    )


def _make_base_df(n: int = 50, base_px: float = 100.0) -> pd.DataFrame:
    t0 = datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc)
    rng = np.random.default_rng(7)
    closes = base_px + np.cumsum(rng.normal(0.0, 0.15, n))
    opens = np.roll(closes, 1)
    opens[0] = base_px
    highs = np.maximum(opens, closes) + 0.25
    lows = np.minimum(opens, closes) - 0.25
    vols = np.full(n, 1_000.0) + rng.normal(0.0, 40.0, n)
    return pd.DataFrame(
        {
            "timestamp": [t0 + timedelta(hours=i) for i in range(n)],
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
        }
    )


def test_liq_sniper_registered_and_stays_flat_in_normal_market() -> None:
    assert "liq_sniper" in list_strategies()
    strat = build_strategy("liq_sniper", "1h")
    assert isinstance(strat, LiquidationExhaustionStrategy)

    df = _make_base_df(55)
    assert strat.on_bars(_make_inst(), {"1h": df}) is None


def test_liq_sniper_fires_long_on_forced_liquidation_with_l2_absorption_and_blocks_falling_knife() -> None:
    inst = _make_inst()
    strat = LiquidationExhaustionStrategy(LiquidationExhaustionConfig(entry_timeframe="1h"))
    df = _make_base_df(50, base_px=100.0)

    # Inject multi-bar selloff culminating in a violent forced-liquidation flush >3x ATR below EMA-20
    for offset, px in [(-4, 98.2), (-3, 96.8), (-2, 95.5)]:
        idx = len(df) + offset
        df.loc[idx, ["open", "high", "low", "close"]] = [px + 0.4, px + 0.5, px - 0.4, px]
    last = len(df) - 1
    df.loc[last, ["open", "high", "low", "close", "volume"]] = [95.4, 95.5, 91.0, 93.2, 4_500.0]

    # Case A: Falling knife (forced long liquidations, STILL heavy negative OBI & negative micro-edge) -> BLOCKED
    falling_knife_micro = MicrostructureState(
        symbol="SOLUSDT",
        timestamp_utc=df["timestamp"].iloc[-1].to_pydatetime(),
        spread_bps=2.5,
        obi=-0.45,
        micro_price_edge_bps=-2.0,
        liquidation_usd_60s=85_000.0,
        liquidation_imbalance=-0.82,
    )
    strat.update_microstructure("SOLUSDT", falling_knife_micro)
    assert strat.on_bars(inst, {"1h": df}) is None

    # Case B: Passive bids absorb the flush (OBI flips positive / Stoikov micro-price leads upward) -> LONG
    absorbed_micro = replace(falling_knife_micro, obi=0.28, micro_price_edge_bps=1.6)
    strat.update_microstructure("SOLUSDT", absorbed_micro)
    sig = strat.on_bars(inst, {"1h": df})
    assert sig is not None
    assert sig.action == SignalAction.LONG
    assert sig.stop_loss_price is not None and sig.stop_loss_price < 91.0
    assert sig.take_profit is not None and sig.take_profit > 93.2
    assert sig.metadata["trigger"] == "l2_liq_cascade"


def test_liq_sniper_ohlcv_blowoff_short_and_ema_mean_reversion_exit() -> None:
    inst = _make_inst()
    strat = LiquidationExhaustionStrategy(LiquidationExhaustionConfig(entry_timeframe="1h"))
    df = _make_base_df(50, base_px=100.0)

    for offset, px in [(-4, 101.8), (-3, 103.3), (-2, 104.8)]:
        idx = len(df) + offset
        df.loc[idx, ["open", "high", "low", "close"]] = [px - 0.4, px + 0.5, px - 0.5, px]
    last = len(df) - 1
    # Blow-off spike to 109.5 with big upper rejection wick closing at 106.2 on 5x climax volume
    df.loc[last, ["open", "high", "low", "close", "volume"]] = [105.0, 109.5, 104.8, 106.2, 5_200.0]

    sig = strat.on_bars(inst, {"1h": df})
    assert sig is not None
    assert sig.action == SignalAction.SHORT
    assert sig.stop_loss_price is not None and sig.stop_loss_price > 109.5
    assert sig.metadata["trigger"] == "ohlcv_climax_wick"

    # Once price snaps back down to EMA-20 (~99.5), an open SHORT emits immediate FLAT
    revert_row = pd.DataFrame(
        {
            "timestamp": [df["timestamp"].iloc[-1] + timedelta(hours=1)],
            "open": [106.2],
            "high": [106.3],
            "low": [99.0],
            "close": [99.4],
            "volume": [1_500.0],
        }
    )
    df_reverted = pd.concat([df, revert_row], ignore_index=True)
    open_short = Position(
        instrument=inst,
        quantity=-2.0,
        avg_entry_price=106.2,
        market_price=99.4,
        updated_at=revert_row["timestamp"].iloc[0].to_pydatetime(),
    )
    exit_sig = strat.on_bars(inst, {"1h": df_reverted}, current_position=open_short)
    assert exit_sig is not None
    assert exit_sig.action == SignalAction.FLAT
