"""Bounded Online Adaptive Bandit Allocator ('Controlled Free Thinking').

Continuously shifts capital weights across validated strategy sleeves
(``trend``, ``l2_scalper``, ``cross_sectional``, ``carry``) using exponentially weighted
realized R-multiples blended with ``RegimeAllocator`` priors — while enforcing strict
``[min_weight, max_weight]`` guardrails so no single sleeve can ever hijack risk.

Strictly decoupled from brokers/ and execution/.
"""

from __future__ import annotations

import math
from pydantic import BaseModel, Field

from strategy.regime_allocator import MarketRegime


class AdaptiveBanditConfig(BaseModel):
    """Parameters for bounded softmax/EXP3 online sleeve allocation."""

    sleeves: tuple[str, ...] = ("trend", "l2_scalper", "cross_sectional", "carry")
    learning_rate: float = Field(default=0.35, gt=0.0, le=2.0)
    decay: float = Field(default=0.92, gt=0.5, le=1.0, description="Exponential decay on older trade outcomes.")
    min_weight: float = Field(default=0.05, ge=0.0, le=0.25)
    max_weight: float = Field(default=0.70, gt=0.25, le=1.0)
    regime_prior_blend: float = Field(default=0.35, ge=0.0, le=1.0)


_REGIME_PRIORS: dict[MarketRegime, dict[str, float]] = {
    MarketRegime.TRENDING_HIGH_VOL: {"trend": 0.55, "l2_scalper": 0.25, "cross_sectional": 0.10, "carry": 0.10},
    MarketRegime.MEAN_REVERTING_CHOP: {"trend": 0.15, "l2_scalper": 0.35, "cross_sectional": 0.30, "carry": 0.20},
    MarketRegime.LIQUIDITY_CASCADE: {"trend": 0.10, "l2_scalper": 0.20, "cross_sectional": 0.15, "carry": 0.55},
}


class AdaptiveBanditAllocator:
    """Online adaptive multi-armed bandit for dynamic, risk-bounded sleeve capital weighting."""

    def __init__(self, config: AdaptiveBanditConfig | None = None) -> None:
        self._config = config or AdaptiveBanditConfig()
        self._scores: dict[str, float] = {s: 0.0 for s in self._config.sleeves}
        self._counts: dict[str, int] = {s: 0 for s in self._config.sleeves}

    @property
    def scores(self) -> dict[str, float]:
        return dict(self._scores)

    def record_trade_outcome(self, sleeve: str, r_multiple: float) -> None:
        """Update sleeve performance score with an exponentially decayed realized R-multiple."""
        if sleeve not in self._scores:
            return
        clipped_r = max(-3.0, min(5.0, float(r_multiple)))
        for s in self._scores:
            self._scores[s] *= self._config.decay
        self._scores[sleeve] += self._config.learning_rate * clipped_r
        self._counts[sleeve] += 1

    def get_weights(self, regime: MarketRegime | None = None) -> dict[str, float]:
        """Compute normalized sleeve weights in ``[min_weight, max_weight]`` summing to ``1.0``."""
        cfg = self._config
        max_s = max(self._scores.values()) if self._scores else 0.0
        exps = {s: math.exp(max(-10.0, min(10.0, v - max_s))) for s, v in self._scores.items()}
        tot = sum(exps.values()) or 1.0
        bandit_w = {s: v / tot for s, v in exps.items()}

        if regime is not None and regime in _REGIME_PRIORS:
            prior = _REGIME_PRIORS[regime]
            b = cfg.regime_prior_blend
            blended = {
                s: (1.0 - b) * bandit_w[s] + b * prior.get(s, 1.0 / len(cfg.sleeves))
                for s in cfg.sleeves
            }
        else:
            blended = bandit_w

        # Enforce [min_weight, max_weight] bounds and re-normalize to 1.0
        clamped = {s: max(cfg.min_weight, min(cfg.max_weight, w)) for s, w in blended.items()}
        norm = sum(clamped.values()) or 1.0
        return {s: round(w / norm, 4) for s, w in clamped.items()}
