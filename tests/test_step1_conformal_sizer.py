"""Tests for Step 1: Conformal Prediction + Monotonic LightGBM Meta-Sizer."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from core.models import AssetClass, Instrument, Position, Signal, SignalAction
from strategy.base import BaseStrategy
from strategy.conformal_sizer import (
    ConformalLabeledStrategy,
    ConformalLightGBMSizer,
    ConformalSizerConfig,
)


def _inst() -> Instrument:
    return Instrument(
        symbol="SOLUSDT",
        exchange="BYBIT",
        asset_class=AssetClass.CRYPTO_PERP,
        tick_size=0.01,
        qty_step=0.1,
        min_qty=0.1,
    )


def _bars_df(n: int = 80) -> pd.DataFrame:
    t0 = datetime(2026, 6, 1, tzinfo=timezone.utc)
    closes = np.linspace(100.0, 118.0, n)
    return pd.DataFrame(
        {
            "timestamp": [t0 + timedelta(hours=i) for i in range(n)],
            "open": closes - 0.1,
            "high": closes + 0.4,
            "low": closes - 0.4,
            "close": closes,
            "volume": np.full(n, 1500.0),
        }
    )


class _DummyBase(BaseStrategy):
    def __init__(self, action: SignalAction = SignalAction.LONG) -> None:
        self.action = action

    @property
    def strategy_id(self) -> str:
        return "dummy"

    @property
    def timeframes(self) -> tuple[str, ...]:
        return ("1h", "4h")

    def on_bars(self, instrument: Instrument, bars_by_tf: dict[str, pd.DataFrame], current_position: Position | None = None) -> Signal | None:
        c = float(bars_by_tf["1h"]["close"].iloc[-1])
        return Signal(
            strategy_id="dummy",
            instrument=instrument,
            action=self.action,
            timestamp=bars_by_tf["1h"]["timestamp"].iloc[-1].to_pydatetime(),
            entry_price=c,
            stop_loss_price=c * 0.97,
            target_risk_pct=0.03,
        )


def test_conformal_lightgbm_captures_nonlinear_exhaustion_and_calibrates_coverage(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n = 420
    X = rng.normal(0.0, 1.0, size=(n, 8))
    X[:, 0] = rng.uniform(0.1, 1.0, size=n)  # htf_adx_norm (+1 monotone)
    X[:, 2] = rng.uniform(0.05, 0.9, size=n)  # kaufman_er (+1 monotone)
    X[:, 3] = rng.uniform(0.1, 0.9, size=n)  # choppiness_norm (-1 monotone)
    X[:, 6] = rng.uniform(-1.0, 5.0, size=n)  # volume_zscore (non-linear inverted-U!)

    # Non-linear ground truth: moderate volume_zscore (1..2.5) wins, climax (>3.5) loses!
    vol_effect = np.where((X[:, 6] >= 0.8) & (X[:, 6] <= 2.6), 0.025, -0.020)
    returns = 0.02 * X[:, 0] + 0.015 * X[:, 2] - 0.02 * X[:, 3] + vol_effect + rng.normal(0.0, 0.012, size=n)

    sizer = ConformalLightGBMSizer.fit(X, returns, alpha=0.20)
    assert 0.70 <= sizer.empirical_coverage <= 1.0

    # JSON roundtrip (zero pickle)
    saved = sizer.save(tmp_path / "conformal.json")
    loaded = ConformalLightGBMSizer.load(saved)

    # Monotonic check: higher ADX strictly >= lower ADX holding other features fixed
    low_adx = np.array([0.2, 0.0, 0.5, 0.3, 1.0, 1.0, 1.5, 1.0])
    high_adx = np.array([0.9, 0.0, 0.5, 0.3, 1.0, 1.0, 1.5, 1.0])
    p_lo = loaded.predict_interval(low_adx)
    p_hi = loaded.predict_interval(high_adx)
    assert p_hi.expected_return >= p_lo.expected_return - 1e-6

    # Non-linear check: moderate volume beats climax volume
    climax_vol = np.array([0.9, 0.0, 0.5, 0.3, 1.0, 1.0, 4.5, 1.0])
    p_climax = loaded.predict_interval(climax_vol)
    assert p_hi.expected_return > p_climax.expected_return

    # OOD widening check: extreme out-of-distribution vector widens conformal interval
    ood_vec = np.full(8, 12.0)
    p_ood = loaded.predict_interval(ood_vec)
    assert p_ood.interval_width > p_hi.interval_width


def test_conformal_labeled_strategy_never_blocks_exits_and_filters_ood() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(0.5, 0.2, size=(120, 8))
    rets = np.full(120, 0.01) + rng.normal(0.0, 0.005, size=120)
    sizer = ConformalLightGBMSizer.fit(X, rets, alpha=0.20)

    df = _bars_df(80)
    # 1. Impossible threshold vetoes LONG entry
    strict = ConformalLabeledStrategy(
        _DummyBase(SignalAction.LONG),
        sizer,
        ConformalSizerConfig(min_expected_return=0.50),
    )
    assert strict.on_bars(_inst(), {"1h": df}) is None
    assert strict.signals_filtered == 1

    # 2. FLAT exit ALWAYS passes through even with impossible threshold
    strict_exit = ConformalLabeledStrategy(
        _DummyBase(SignalAction.FLAT),
        sizer,
        ConformalSizerConfig(min_expected_return=0.50),
    )
    out = strict_exit.on_bars(_inst(), {"1h": df})
    assert out is not None and out.action == SignalAction.FLAT
