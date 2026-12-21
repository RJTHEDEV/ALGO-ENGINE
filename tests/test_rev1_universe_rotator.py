"""Unit tests for Revolutionary Step 1: Dynamic Hurst-Exponent & Relative-Strength Universe Rotator."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from core.models import AssetClass, Instrument, Position, Signal, SignalAction
from strategy.base import BaseStrategy
from strategy.universe_rotator import (
    HurstGatedStrategy,
    HurstUniverseRotator,
    UniverseRotatorConfig,
    jit_multiscale_hurst_series,
)


class _AlwaysLongStrategy(BaseStrategy):
    @property
    def strategy_id(self) -> str:
        return "mock_trend"

    @property
    def timeframes(self) -> tuple[str, ...]:
        return ("1h",)

    @property
    def lookback_bars(self) -> int:
        return 10

    def on_bars(
        self,
        instrument: Instrument,
        bars_by_tf: dict[str, pd.DataFrame],
        current_position: Position | None = None,
    ) -> Signal | None:
        df = bars_by_tf["1h"]
        ts = df["timestamp"].iloc[-1].to_pydatetime()
        px = float(df["close"].iloc[-1])
        if current_position is not None and not current_position.is_flat:
            return Signal(strategy_id=self.strategy_id, instrument=instrument, action=SignalAction.FLAT, timestamp=ts, entry_price=px)
        return Signal(
            strategy_id=self.strategy_id,
            instrument=instrument,
            action=SignalAction.LONG,
            timestamp=ts,
            entry_price=px,
            stop_loss_price=px * 0.95,
            target_risk_pct=0.03,
        )


def _make_df(closes: np.ndarray) -> pd.DataFrame:
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return pd.DataFrame(
        {
            "timestamp": [t0 + timedelta(hours=i) for i in range(len(closes))],
            "open": closes,
            "high": closes * 1.005,
            "low": closes * 0.995,
            "close": closes,
            "volume": np.full(len(closes), 1_000.0),
        }
    )


def test_multiscale_hurst_distinguishes_persistent_trend_from_chop() -> None:
    rng = np.random.default_rng(42)
    n = 400
    # 1. Persistent momentum series (positively autocorrelated returns -> H > 0.60)
    raw = rng.normal(0.002, 0.008, size=n)
    smooth_rets = pd.Series(raw).ewm(span=8, adjust=False).mean().to_numpy()
    trend_closes = 100.0 * np.exp(np.cumsum(smooth_rets))

    # 2. Anti-persistent mean-reverting series (Ornstein-Uhlenbeck oscillation around 100 -> H < 0.35)
    ou_x = np.zeros(n)
    for i in range(1, n):
        ou_x[i] = -0.35 * ou_x[i - 1] + rng.normal(0.0, 0.01)
    chop_closes = 100.0 * np.exp(ou_x)

    h_trend = float(jit_multiscale_hurst_series(trend_closes, 240)[-1])
    h_chop = float(jit_multiscale_hurst_series(chop_closes, 240)[-1])
    assert h_trend > 0.60
    assert h_chop < 0.35

    rotator = HurstUniverseRotator(
        UniverseRotatorConfig(hurst_window=240, min_hurst=0.47, leader_hurst=0.55, max_exhaustion_er=0.85)
    )
    ranked = rotator.rank_universe({"MNTUSDT": _make_df(trend_closes), "LTCUSDT": _make_df(chop_closes)})
    assert ranked[0].symbol == "MNTUSDT"
    assert ranked[0].tier == "LEADER"
    assert ranked[1].symbol == "LTCUSDT"
    assert ranked[1].tier == "BENCHED_CHOP"


    # 3. Parabolic straight-line vertical blow-off on default live config (ER72 > 0.355 -> BENCHED_EXHAUSTED)
    default_rotator = HurstUniverseRotator()
    parabolic_closes = 100.0 * np.exp(np.linspace(0.0, 0.30, 120))
    exh_score = default_rotator.score_pair("BLOWOFFUSDT", _make_df(parabolic_closes))
    assert exh_score.tier == "BENCHED_EXHAUSTED"
    assert exh_score.size_multiplier == 0.0


def test_hurst_gated_strategy_benches_chop_entries_but_never_blocks_exits() -> None:
    rng = np.random.default_rng(7)
    ou_x = np.zeros(300)
    for i in range(1, 300):
        ou_x[i] = -0.40 * ou_x[i - 1] + rng.normal(0.0, 0.01)
    chop_df = _make_df(100.0 * np.exp(ou_x))

    inst = Instrument(symbol="LTCUSDT", asset_class=AssetClass.CRYPTO_PERP)
    gated = HurstGatedStrategy(_AlwaysLongStrategy(), HurstUniverseRotator(UniverseRotatorConfig(hurst_window=200, min_hurst=0.47)))

    # Blocks new LONG entry during BENCHED_CHOP
    assert gated.on_bars(inst, {"1h": chop_df}, current_position=None) is None

    # NEVER blocks FLAT/EXIT on an already open position
    open_pos = Position(instrument=inst, quantity=1.0, avg_entry_price=100.0, market_price=100.0)
    exit_sig = gated.on_bars(inst, {"1h": chop_df}, current_position=open_pos)
    assert exit_sig is not None
    assert exit_sig.action == SignalAction.FLAT
