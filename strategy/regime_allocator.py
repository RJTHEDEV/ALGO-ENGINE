"""Live market regime classifier and dynamic multi-sleeve capital allocator.

Classifies market state into:
- ``TRENDING_HIGH_VOL``: high realized vol + normal spreads -> overweight trend sleeve.
- ``MEAN_REVERTING_CHOP``: low realized vol + tight spreads -> overweight microstructure & carry.
- ``LIQUIDITY_CASCADE``: extreme spread percentile or sharp OI flush -> defensive carry / exhaustion only.

Strictly decoupled from brokers/ and execution/.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field


class MarketRegime(str, Enum):
    TRENDING_HIGH_VOL = "TRENDING_HIGH_VOL"
    MEAN_REVERTING_CHOP = "MEAN_REVERTING_CHOP"
    LIQUIDITY_CASCADE = "LIQUIDITY_CASCADE"


@dataclass(frozen=True, slots=True)
class RegimeAllocation:
    """Classified market regime and normalized strategy sleeve weights (sum to 1.0)."""

    regime: MarketRegime
    weights: dict[str, float]
    realized_vol_ann: float
    spread_percentile: float
    oi_delta_pct: float


class RegimeAllocatorConfig(BaseModel):
    """Thresholds & target sleeve weights per market regime."""

    vol_window: int = Field(default=24, ge=5)
    high_vol_threshold_ann: float = Field(default=0.75, gt=0.0)
    cascade_spread_percentile: float = Field(default=0.90, gt=0.5, le=1.0)
    cascade_oi_drop_pct: float = Field(default=-0.05, lt=0.0)

    weights_trending: dict[str, float] = Field(
        default_factory=lambda: {"trend": 0.65, "microstructure": 0.20, "carry": 0.15}
    )
    weights_chop: dict[str, float] = Field(
        default_factory=lambda: {"trend": 0.15, "microstructure": 0.45, "carry": 0.40}
    )
    weights_cascade: dict[str, float] = Field(
        default_factory=lambda: {"trend": 0.10, "microstructure": 0.35, "carry": 0.55}
    )


class RegimeAllocator:
    """Meta-allocator dynamically weighting trend, microstructure, and delta-neutral carry sleeves."""

    def __init__(self, config: RegimeAllocatorConfig | None = None, *, spread_history_len: int = 200) -> None:
        self._config = config or RegimeAllocatorConfig()
        self._spread_history: deque[float] = deque(maxlen=max(20, spread_history_len))

    @property
    def config(self) -> RegimeAllocatorConfig:
        return self._config

    @staticmethod
    def _normalize(weights: dict[str, float]) -> dict[str, float]:
        total = sum(max(0.0, float(v)) for v in weights.values())
        if total <= 0:
            n = max(1, len(weights))
            return {k: 1.0 / n for k in weights}
        return {k: round(max(0.0, float(v)) / total, 4) for k, v in weights.items()}

    def classify(
        self,
        *,
        bars_df: pd.DataFrame,
        current_spread_bps: float,
        oi_delta_pct: float = 0.0,
        periods_per_year: float = 24.0 * 365.0,
    ) -> RegimeAllocation:
        """Classify live market regime and return dynamic sleeve weights."""
        cfg = self._config
        self._spread_history.append(float(current_spread_bps))

        # 1. Realized annualized volatility from log returns
        realized_vol = 0.0
        if not bars_df.empty and len(bars_df) >= cfg.vol_window + 1:
            closes = bars_df["close"].astype(float).tail(cfg.vol_window + 1).to_numpy()
            log_rets = np.diff(np.log(np.maximum(closes, 1e-12)))
            if len(log_rets) > 1:
                realized_vol = float(np.std(log_rets, ddof=1) * np.sqrt(periods_per_year))

        # 2. Spread percentile relative to rolling history
        if len(self._spread_history) >= 5:
            arr = np.fromiter(self._spread_history, dtype=float)
            spread_pct = float(np.mean(arr <= current_spread_bps))
        else:
            spread_pct = 0.5

        # 3. Regime decision
        if spread_pct >= cfg.cascade_spread_percentile or oi_delta_pct <= cfg.cascade_oi_drop_pct:
            regime = MarketRegime.LIQUIDITY_CASCADE
            weights = self._normalize(cfg.weights_cascade)
        elif realized_vol >= cfg.high_vol_threshold_ann:
            regime = MarketRegime.TRENDING_HIGH_VOL
            weights = self._normalize(cfg.weights_trending)
        else:
            regime = MarketRegime.MEAN_REVERTING_CHOP
            weights = self._normalize(cfg.weights_chop)

        return RegimeAllocation(
            regime=regime,
            weights=weights,
            realized_vol_ann=realized_vol,
            spread_percentile=spread_pct,
            oi_delta_pct=oi_delta_pct,
        )
