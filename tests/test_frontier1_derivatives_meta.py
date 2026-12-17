"""Unit tests for Frontier 1 — 12-Feature Derivatives-Enriched MetaLabeler v2."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from core.models import SignalAction, standardize_ohlcv_df
from strategy.meta_labeler import (
    FEATURE_NAMES_V2,
    MetaLabelerModel,
    extract_meta_features,
    extract_meta_features_v2,
)


def _sample_bars_and_derivs(n: int = 100) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = datetime(2026, 11, 1, 0, 0, tzinfo=timezone.utc)
    ts = [base + timedelta(hours=i) for i in range(n)]
    close = 100.0 + np.linspace(0.0, 12.0, n)
    bars_df = standardize_ohlcv_df(
        pd.DataFrame(
            {
                "timestamp": ts,
                "open": close - 0.3,
                "high": close + 0.8,
                "low": close - 0.8,
                "close": close,
                "volume": 1000.0 + (np.arange(n) % 7) * 80.0,
            }
        )
    )
    deriv_df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(ts, utc=True),
            "open_interest": 50_000.0 + np.linspace(0.0, 10_000.0, n),
            "funding_rate": np.linspace(-0.0001, 0.0004, n),
        }
    )
    return bars_df, deriv_df


def test_extract_meta_features_v2_and_cross_dimension_model_compatibility() -> None:
    bars_df, deriv_df = _sample_bars_and_derivs(100)
    f8 = extract_meta_features({"1h": bars_df})
    f12_long = extract_meta_features_v2({"1h": bars_df}, action=SignalAction.LONG, derivatives_df=deriv_df)
    f12_short = extract_meta_features_v2({"1h": bars_df}, action=SignalAction.SHORT, derivatives_df=deriv_df)

    assert f8 is not None and len(f8) == 8
    assert f12_long is not None and len(f12_long) == 12
    assert f12_short is not None and len(f12_short) == 12
    assert np.allclose(f12_long[:8], f8)
    # Rising OI + rising price confirms LONG (+oi_price_confirm) and opposes SHORT (-oi_price_confirm)
    assert f12_long[9] > 0 and f12_short[9] < 0
    # Positive funding (+0.04%/8h) is adverse (+bps) for LONG and favorable (-bps) for SHORT
    assert f12_long[10] > 0 and f12_short[10] < 0

    # Fit 12-feature v2 model and verify backward-compatible scoring on both 12-dim and 8-dim inputs
    rng = np.random.default_rng(123)
    X12 = rng.normal(0.0, 1.0, size=(80, 12))
    y = (X12[:, 0] + 0.8 * X12[:, 9] - 0.6 * X12[:, 10] > 0).astype(float)
    m12 = MetaLabelerModel.fit(X12, y)
    assert m12.feature_names == list(FEATURE_NAMES_V2)

    p_full = m12.predict_proba(f12_long)
    p_fallback_8 = m12.predict_proba(f8)  # Missing derivatives gracefully pads neutral mean
    assert 0.0 < p_full < 1.0
    assert 0.0 < p_fallback_8 < 1.0

    # Conversely, an 8-feature legacy model cleanly accepts a 12-feature vector by slicing [:8]
    m8 = MetaLabelerModel.fit(X12[:, :8], y)
    assert abs(m8.predict_proba(f12_long) - m8.predict_proba(f8)) < 1e-9
