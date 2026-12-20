"""Live market regime classifier and dynamic multi-sleeve capital allocator.

Classifies market state into:
- ``TRENDING_HIGH_VOL``: high realized vol + normal spreads -> overweight trend sleeve.
- ``MEAN_REVERTING_CHOP``: low realized vol + tight spreads -> overweight microstructure & carry.
- ``LIQUIDITY_CASCADE``: extreme spread percentile or sharp OI flush -> defensive carry / exhaustion only.

Strictly decoupled from brokers/ and execution/.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from strategy.hmm_regime import HMMRegimePosterior, StudentTHMMRegimeFilter


class MarketRegime(str, Enum):
    TRENDING_HIGH_VOL = "TRENDING_HIGH_VOL"
    MEAN_REVERTING_CHOP = "MEAN_REVERTING_CHOP"
    LIQUIDITY_CASCADE = "LIQUIDITY_CASCADE"


@dataclass(frozen=True, slots=True)
class RegimeAllocation:
    """Classified market regime, posterior probabilities, and normalized sleeve weights (sum to 1.0)."""

    regime: MarketRegime
    weights: dict[str, float]
    realized_vol_ann: float
    spread_percentile: float
    oi_delta_pct: float
    posterior: dict[str, float] = field(default_factory=dict)
    cascade_velocity: float = 0.0


class RegimeAllocatorConfig(BaseModel):
    """Thresholds & target sleeve weights per market regime."""

    vol_window: int = Field(default=24, ge=5)
    high_vol_threshold_ann: float = Field(default=0.75, gt=0.0)
    cascade_spread_percentile: float = Field(default=0.90, gt=0.5, le=1.0)
    cascade_min_spread_bps: float = Field(
        default=5.0,
        ge=0.0,
        description="Absolute minimum spread (bps) required before spread percentile can trigger LIQUIDITY_CASCADE.",
    )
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
        self._hmm = StudentTHMMRegimeFilter()
        self._latest_posterior: HMMRegimePosterior | None = None

    @property
    def hmm(self) -> StudentTHMMRegimeFilter:
        return self._hmm

    @property
    def latest_posterior(self) -> HMMRegimePosterior | None:
        return self._latest_posterior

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

    def _realized_vol_ann(self, bars_df: pd.DataFrame, periods_per_year: float) -> float:
        cfg = self._config
        if bars_df.empty or len(bars_df) < cfg.vol_window + 1:
            return 0.0
        closes = bars_df["close"].astype(float).tail(cfg.vol_window + 1).to_numpy()
        log_rets = np.diff(np.log(np.maximum(closes, 1e-12)))
        if len(log_rets) <= 1:
            return 0.0
        return float(np.std(log_rets, ddof=1) * np.sqrt(periods_per_year))

    def _decide(self, *, realized_vol: float, current_spread_bps: float, oi_delta_pct: float) -> RegimeAllocation:
        cfg = self._config
        self._spread_history.append(float(current_spread_bps))
        if len(self._spread_history) >= 5:
            arr = np.fromiter(self._spread_history, dtype=float)
            spread_pct = float(np.mean(arr <= current_spread_bps))
        else:
            spread_pct = 0.5

        spread_cascade = (
            spread_pct >= cfg.cascade_spread_percentile
            and float(current_spread_bps) >= cfg.cascade_min_spread_bps
        )
        vol_ratio = realized_vol / max(cfg.high_vol_threshold_ann, 1e-6)
        spread_stress = (
            (float(current_spread_bps) / max(cfg.cascade_min_spread_bps, 0.5))
            if spread_cascade
            else (0.35 * min(1.0, float(current_spread_bps) / max(cfg.cascade_min_spread_bps, 1.0)))
        )
        oi_stress = (
            (oi_delta_pct / cfg.cascade_oi_drop_pct)
            if (oi_delta_pct < 0.0 and cfg.cascade_oi_drop_pct < 0.0)
            else 0.0
        )

        post = self._hmm.update(
            vol_ratio=vol_ratio,
            spread_stress=spread_stress,
            oi_drop_stress=oi_stress,
        )
        self._latest_posterior = post

        idx_to_regime = (
            MarketRegime.MEAN_REVERTING_CHOP,
            MarketRegime.TRENDING_HIGH_VOL,
            MarketRegime.LIQUIDITY_CASCADE,
        )
        regime = idx_to_regime[post.dominant_index]

        # Smooth posterior-expected sleeve allocation: E[w | y_{1:t}] = sum_k P(S_t = k) * w_k
        w_chop = self._normalize(cfg.weights_chop)
        w_trend = self._normalize(cfg.weights_trending)
        w_casc = self._normalize(cfg.weights_cascade)
        keys = set(w_chop) | set(w_trend) | set(w_casc)
        blended = {
            k: post.p_chop * w_chop.get(k, 0.0)
            + post.p_trend * w_trend.get(k, 0.0)
            + post.p_cascade * w_casc.get(k, 0.0)
            for k in keys
        }
        weights = self._normalize(blended)

        return RegimeAllocation(
            regime=regime,
            weights=weights,
            realized_vol_ann=realized_vol,
            spread_percentile=spread_pct,
            oi_delta_pct=oi_delta_pct,
            posterior=post.to_dict(),
            cascade_velocity=round(post.cascade_velocity, 4),
        )

    def classify(
        self,
        *,
        bars_df: pd.DataFrame,
        current_spread_bps: float,
        oi_delta_pct: float = 0.0,
        periods_per_year: float = 24.0 * 365.0,
    ) -> RegimeAllocation:
        """Classify live market regime and return dynamic sleeve weights."""
        realized_vol = self._realized_vol_ann(bars_df, periods_per_year)
        return self._decide(
            realized_vol=realized_vol,
            current_spread_bps=current_spread_bps,
            oi_delta_pct=oi_delta_pct,
        )

    def classify_universe(
        self,
        *,
        bars_by_symbol: dict[str, pd.DataFrame],
        spreads_by_symbol: dict[str, float] | None = None,
        oi_delta_pct: float = 0.0,
        periods_per_year: float = 24.0 * 365.0,
    ) -> RegimeAllocation:
        """Classify market-wide regime using median 24h volatility & median live spread across all pairs."""
        vols = [
            v
            for df in bars_by_symbol.values()
            if (v := self._realized_vol_ann(df, periods_per_year)) > 0.0
        ]
        median_vol = float(np.median(vols)) if vols else 0.0
        spreads = [float(s) for s in (spreads_by_symbol or {}).values() if float(s) > 0.0]
        median_spread = float(np.median(spreads)) if spreads else 2.0
        return self._decide(
            realized_vol=median_vol,
            current_spread_bps=median_spread,
            oi_delta_pct=oi_delta_pct,
        )
