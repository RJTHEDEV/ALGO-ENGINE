"""Unit tests for Step 5: Causal 3-State Fat-Tailed Student-t HMM Regime Posterior."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from strategy.hmm_regime import StudentTHMMRegimeFilter
from strategy.regime_allocator import MarketRegime, RegimeAllocator, RegimeAllocatorConfig


def test_student_t_hmm_smooth_boundary_and_cascade_velocity() -> None:
    hmm = StudentTHMMRegimeFilter(nu=4.0, self_transition_prob=0.85)

    # Settle into CHOP
    for _ in range(5):
        p = hmm.update(vol_ratio=0.45, spread_stress=0.10, oi_drop_stress=0.0)
    assert p.dominant_index == 0
    assert p.p_chop > 0.85

    # Hover gently across threshold (vol_ratio 0.96 -> 1.04): posterior changes smoothly without 0->1 cliff!
    p_below = hmm.update(vol_ratio=0.96, spread_stress=0.10, oi_drop_stress=0.0)
    p_above = hmm.update(vol_ratio=1.04, spread_stress=0.10, oi_drop_stress=0.0)
    assert abs(p_above.p_trend - p_below.p_trend) < 0.35
    assert pytest.approx(p_above.p_chop + p_above.p_trend + p_above.p_cascade, abs=1e-6) == 1.0

    # Sudden cascade shock drives positive cascade_velocity
    p_casc = hmm.update(vol_ratio=1.80, spread_stress=2.20, oi_drop_stress=1.90)
    assert p_casc.dominant_index == 2
    assert p_casc.cascade_velocity > 0.40

    # Export / restore round-trip
    state = hmm.export_state()
    hmm2 = StudentTHMMRegimeFilter()
    hmm2.restore_state(state)
    assert np.allclose(hmm.posterior_vector, hmm2.posterior_vector, atol=1e-5)


def test_regime_allocator_posterior_blends_sleeve_weights_continuously() -> None:
    alloc = RegimeAllocator(RegimeAllocatorConfig(vol_window=10, high_vol_threshold_ann=0.75))
    t0 = datetime(2026, 12, 20, tzinfo=timezone.utc)

    # Borderline medium-volatility series -> blended trend weight lies strictly between pure chop (0.15) and pure trend (0.65)
    closes = [100.0]
    for i in range(1, 15):
        closes.append(closes[-1] * (1.0082 if i % 2 == 0 else 0.9922))
    df_mid = pd.DataFrame({"timestamp": [t0 + timedelta(hours=i) for i in range(15)], "close": closes})

    res = alloc.classify(bars_df=df_mid, current_spread_bps=1.8, oi_delta_pct=0.0)
    assert sum(res.weights.values()) == pytest.approx(1.0, abs=1e-3)
    assert 0.15 < res.weights["trend"] < 0.65
    assert set(res.posterior.keys()) == {"p_chop", "p_trend", "p_cascade", "cascade_velocity", "entropy"}
    assert res.regime in {MarketRegime.MEAN_REVERTING_CHOP, MarketRegime.TRENDING_HIGH_VOL}
