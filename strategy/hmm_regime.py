"""Causal 3-State Heavy-Tailed Student-t Hidden Markov Model Regime Filter (New-Age Step 5).

Replaces brittle hard-threshold regime cliffs with a strictly causal Bayesian forward-filter
over 3 latent market states:
  - State 0: ``MEAN_REVERTING_CHOP``
  - State 1: ``TRENDING_HIGH_VOL``
  - State 2: ``LIQUIDITY_CASCADE``

Uses heavy-tailed Student-t (nu = 4.0) emission log-likelihoods (logarithmic tail penalty
``-0.5*(nu+1)*log(1 + z^2/nu)`` rather than Gaussian quadratic ``-0.5*z^2``) combined with a
sticky Markov transition matrix ``A`` to output smooth posterior probabilities
``[P(CHOP), P(TREND), P(CASCADE)]`` and ``cascade_velocity = P_t(CASCADE) - P_{t-1}(CASCADE)``.

Strictly decoupled from ``brokers/``, ``execution/``, and ``ui/``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class HMMRegimePosterior:
    """Filtered causal state probabilities and transition dynamics at step ``t``."""

    p_chop: float
    p_trend: float
    p_cascade: float
    dominant_index: int  # 0=CHOP, 1=TREND, 2=CASCADE
    cascade_velocity: float  # Delta P(CASCADE) vs prior step
    entropy: float  # Normalized Shannon uncertainty in [0, 1]

    def to_dict(self) -> dict[str, float]:
        return {
            "p_chop": round(self.p_chop, 4),
            "p_trend": round(self.p_trend, 4),
            "p_cascade": round(self.p_cascade, 4),
            "cascade_velocity": round(self.cascade_velocity, 4),
            "entropy": round(self.entropy, 4),
        }


def _student_t_logpdf(x: float, mu: float, scale: float, nu: float = 4.0) -> float:
    """Unnormalized (scale-adjusted) Student-t log-density up to additive constant independent of state when nu fixed."""
    s = max(scale, 1e-6)
    z = (x - mu) / s
    return -math.log(s) - 0.5 * (nu + 1.0) * math.log1p((z * z) / nu)


class StudentTHMMRegimeFilter:
    """Strictly causal 3-state forward-algorithm HMM with Student-t (nu=4) emission densities."""

    def __init__(
        self,
        *,
        nu: float = 4.0,
        self_transition_prob: float = 0.82,
    ) -> None:
        if nu <= 1.0:
            raise ValueError(f"Student-t degrees of freedom nu must be > 1.0, got {nu}.")
        p_stay = min(0.98, max(0.50, float(self_transition_prob)))
        rem = 1.0 - p_stay
        # Row-stochastic transition matrix A[i, j] = P(S_t = j | S_{t-1} = i)
        self._transition = np.array(
            [
                [p_stay, rem * 0.78, rem * 0.22],  # CHOP -> (CHOP, TREND, CASCADE)
                [rem * 0.72, p_stay, rem * 0.28],  # TREND -> (CHOP, TREND, CASCADE)
                [rem * 0.40, rem * 0.60, p_stay],  # CASCADE -> (CHOP, TREND, CASCADE)
            ],
            dtype=np.float64,
        )
        self._nu = float(nu)
        self._posterior = np.array([0.50, 0.40, 0.10], dtype=np.float64)
        self._prev_cascade_p: float = 0.10

    @property
    def posterior_vector(self) -> np.ndarray:
        return self._posterior.copy()

    def reset(self) -> None:
        self._posterior = np.array([0.50, 0.40, 0.10], dtype=np.float64)
        self._prev_cascade_p = 0.10

    def update(
        self,
        *,
        vol_ratio: float,
        spread_stress: float,
        oi_drop_stress: float = 0.0,
    ) -> HMMRegimePosterior:
        """Assimilate normalized causal observations and return filtered ``HMMRegimePosterior``.

        Args:
            vol_ratio: ``realized_vol_ann / high_vol_threshold_ann`` (>=1.0 means high-vol regime).
            spread_stress: ``0.0`` when spreads are benign; ``>=1.0`` when spread percentile & bps breach cascade floor.
            oi_drop_stress: ``max(0.0, oi_delta_pct / cascade_oi_drop_pct)`` (>=1.0 when OI flushes past threshold).
        """
        vr = max(0.0, float(vol_ratio))
        casc_stress = max(0.0, float(spread_stress), float(oi_drop_stress))

        # 1. Time-update (Chapman-Kolmogorov prediction step): pi_{t|t-1} = pi_{t-1|t-1} @ A
        prior = self._posterior @ self._transition
        prior = np.clip(prior, 1e-9, 1.0)
        prior /= np.sum(prior)

        # 2. Student-t (nu=4) emission log-likelihoods with monotone upper plateaus on tail states
        # State 0 (CHOP): low vol_ratio (~0.45), minimal cascade stress (~0.10)
        ll_chop = _student_t_logpdf(vr, mu=0.45, scale=0.24, nu=self._nu) + _student_t_logpdf(
            casc_stress, mu=0.10, scale=0.20, nu=self._nu
        )

        # State 1 (TREND): high vol_ratio (>=1.0, plateauing above 1.45), minimal cascade stress (~0.15)
        eff_vr_trend = min(vr, 1.45)
        ll_trend = _student_t_logpdf(eff_vr_trend, mu=1.45, scale=0.28, nu=self._nu) + _student_t_logpdf(
            casc_stress, mu=0.15, scale=0.22, nu=self._nu
        )

        # State 2 (CASCADE): elevated cascade stress (>=1.0, plateauing above 1.60)
        eff_casc = min(casc_stress, 1.60)
        ll_cascade = _student_t_logpdf(eff_casc, mu=1.60, scale=0.28, nu=self._nu) + _student_t_logpdf(
            min(vr, 1.60), mu=1.30, scale=0.65, nu=self._nu
        )

        log_post = np.log(prior) + np.array([ll_chop, ll_trend, ll_cascade], dtype=np.float64)
        log_post -= float(np.max(log_post))
        post = np.exp(log_post)
        post /= float(np.sum(post))

        prev_casc = float(self._posterior[2])
        self._prev_cascade_p = prev_casc
        self._posterior = post

        p_chop, p_trend, p_casc = float(post[0]), float(post[1]), float(post[2])
        vel = p_casc - prev_casc
        ent = -sum(p * math.log(max(p, 1e-12)) for p in (p_chop, p_trend, p_casc)) / math.log(3.0)
        dom = int(np.argmax(post))

        return HMMRegimePosterior(
            p_chop=p_chop,
            p_trend=p_trend,
            p_cascade=p_casc,
            dominant_index=dom,
            cascade_velocity=vel,
            entropy=min(1.0, max(0.0, ent)),
        )

    def export_state(self) -> dict[str, Any]:
        return {
            "posterior": [round(float(x), 6) for x in self._posterior],
            "prev_cascade_p": round(float(self._prev_cascade_p), 6),
        }

    def restore_state(self, payload: dict[str, Any]) -> None:
        if not isinstance(payload, dict):
            return
        vec = payload.get("posterior")
        if isinstance(vec, list) and len(vec) == 3:
            arr = np.clip(np.asarray(vec, dtype=np.float64), 1e-6, 1.0)
            self._posterior = arr / float(np.sum(arr))
        if "prev_cascade_p" in payload:
            self._prev_cascade_p = float(payload["prev_cascade_p"])
