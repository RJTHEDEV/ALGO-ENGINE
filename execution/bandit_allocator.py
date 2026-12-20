"""Discounted Bayesian Thompson Sampling Bandit over Strategy Pods & ShadowArena (Step 4).

Maintains exponential-forgetting (``gamma = 0.97``, ~23-trade half-life) conjugate Gaussian
posteriors over continuous net trade returns for each strategy pod / shadow challenger:
- Outperforming pods smoothly earn higher top-of-hour slot priority & bounded conviction tilt.
- Decaying pods automatically lose priority without brittle hard switches or forgetting exploration.
- Persists cleanly to SQLite ``bot_state["bandit_state"]``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class _ArmPosterior:
    arm_id: str
    eff_n: float = 0.0
    sum_r: float = 0.0
    sum_r2: float = 0.0
    eff_wins: float = 0.0
    total_trades: int = 0


class DiscountedThompsonBandit:
    """Non-stationary Discounted Gaussian Thompson Sampling allocator across strategy pods."""

    def __init__(
        self,
        arm_ids: list[str] | tuple[str, ...] = (),
        *,
        gamma: float = 0.97,
        prior_mean: float = 0.0,
        prior_std: float = 0.030,
        prior_strength: float = 4.0,
        min_multiplier: float = 0.65,
        max_multiplier: float = 1.30,
        temperature: float = 0.012,
    ) -> None:
        if not (0.50 <= gamma <= 1.0):
            raise ValueError(f"Discount factor gamma must be in [0.50, 1.0], got {gamma}.")
        if min_multiplier <= 0.0 or max_multiplier < min_multiplier:
            raise ValueError("Invalid multiplier bounds.")
        self._gamma = float(gamma)
        self._prior_mean = float(prior_mean)
        self._prior_var = max(1e-6, float(prior_std) ** 2)
        self._prior_strength = max(0.5, float(prior_strength))
        self._min_mult = float(min_multiplier)
        self._max_mult = float(max_multiplier)
        self._temp = max(1e-4, float(temperature))
        self._arms: dict[str, _ArmPosterior] = {}
        for aid in arm_ids:
            self.register_arm(aid)

    @property
    def arm_ids(self) -> list[str]:
        return list(self._arms.keys())

    def register_arm(self, arm_id: str) -> None:
        key = str(arm_id).strip()
        if key and key not in self._arms:
            self._arms[key] = _ArmPosterior(arm_id=key)

    def update(self, arm_id: str, net_return_frac: float) -> None:
        """Apply exponential forgetting ``gamma`` to ``arm_id`` and assimilate a realized trade return."""
        key = str(arm_id).strip()
        if not key:
            return
        self.register_arm(key)
        arm = self._arms[key]
        r = float(np.clip(net_return_frac, -0.30, 0.60))
        g = self._gamma
        arm.eff_n = g * arm.eff_n + 1.0
        arm.sum_r = g * arm.sum_r + r
        arm.sum_r2 = g * arm.sum_r2 + (r * r)
        arm.eff_wins = g * arm.eff_wins + (1.0 if r > 0.0 else 0.0)
        arm.total_trades += 1

    def posterior_params(self, arm_id: str) -> tuple[float, float]:
        """Return ``(posterior_mean, posterior_sem)`` for ``arm_id``."""
        arm = self._arms.get(str(arm_id).strip())
        k0 = self._prior_strength
        if arm is None or arm.eff_n <= 1e-9:
            return self._prior_mean, math.sqrt(self._prior_var / k0)

        denom = k0 + arm.eff_n
        post_mean = (k0 * self._prior_mean + arm.sum_r) / denom
        emp_mean = arm.sum_r / arm.eff_n
        emp_var = max(0.0, (arm.sum_r2 / arm.eff_n) - (emp_mean * emp_mean))
        blended_obs_var = (k0 * self._prior_var + arm.eff_n * emp_var) / denom
        post_sem = math.sqrt(max(1e-8, blended_obs_var / denom))
        return post_mean, post_sem

    def win_probability(self, arm_id: str) -> float:
        """Beta(2, 2)-smoothed discounted empirical win probability."""
        arm = self._arms.get(str(arm_id).strip())
        if arm is None:
            return 0.50
        return (1.5 + arm.eff_wins) / (3.0 + arm.eff_n)

    def _scores_to_multipliers(self, scores: dict[str, float]) -> dict[str, float]:
        if not scores:
            return {}
        keys = list(scores.keys())
        vals = np.array([scores[k] for k in keys], dtype=float)
        centered = (vals - float(np.mean(vals))) / self._temp
        # Smooth hyperbolic-tangent mapping keeps mean ~1.0 and strictly obeys [min_mult, max_mult]
        half_span_hi = self._max_mult - 1.0
        half_span_lo = 1.0 - self._min_mult
        out: dict[str, float] = {}
        for k, z in zip(keys, centered):
            t = math.tanh(float(z))
            mult = 1.0 + (half_span_hi * t if t >= 0.0 else half_span_lo * t)
            out[k] = round(max(self._min_mult, min(self._max_mult, mult)), 4)
        return out

    def sample_multipliers(self, rng: np.random.Generator | None = None) -> dict[str, float]:
        """Draw one Thompson sample per arm and map to bounded conviction/sizing multipliers."""
        gen = rng or np.random.default_rng()
        draws: dict[str, float] = {}
        for aid in self._arms:
            mu, sem = self.posterior_params(aid)
            draws[aid] = float(gen.normal(mu, sem))
        return self._scores_to_multipliers(draws)

    def deterministic_multipliers(self) -> dict[str, float]:
        """Return posterior-mean multipliers across all registered arms (for stable batch ranking)."""
        means = {aid: self.posterior_params(aid)[0] for aid in self._arms}
        return self._scores_to_multipliers(means)

    def deterministic_multiplier(self, arm_id: str) -> float:
        key = str(arm_id).strip()
        if key not in self._arms:
            return 1.0
        return self.deterministic_multipliers().get(key, 1.0)

    def summary(self) -> list[dict[str, Any]]:
        mults = self.deterministic_multipliers()
        rows: list[dict[str, Any]] = []
        for aid, arm in self._arms.items():
            mu, sem = self.posterior_params(aid)
            rows.append(
                {
                    "arm_id": aid,
                    "trades": arm.total_trades,
                    "eff_n": round(arm.eff_n, 2),
                    "mean_bps": round(mu * 10_000.0, 1),
                    "std_bps": round(sem * 10_000.0, 1),
                    "win_prob": round(self.win_probability(aid), 3),
                    "multiplier": round(mults.get(aid, 1.0), 3),
                }
            )
        rows.sort(key=lambda r: (r["multiplier"], r["mean_bps"]), reverse=True)
        return rows

    def export_state(self) -> dict[str, Any]:
        return {
            "gamma": self._gamma,
            "arms": {
                aid: {
                    "eff_n": round(a.eff_n, 6),
                    "sum_r": round(a.sum_r, 8),
                    "sum_r2": round(a.sum_r2, 8),
                    "eff_wins": round(a.eff_wins, 6),
                    "total_trades": int(a.total_trades),
                }
                for aid, a in self._arms.items()
            },
        }

    def restore_state(self, payload: dict[str, Any]) -> None:
        if not isinstance(payload, dict):
            return
        arms_raw = payload.get("arms")
        if not isinstance(arms_raw, dict):
            return
        for aid, data in arms_raw.items():
            if not isinstance(data, dict):
                continue
            self.register_arm(aid)
            arm = self._arms[aid]
            arm.eff_n = max(0.0, float(data.get("eff_n", 0.0)))
            arm.sum_r = float(data.get("sum_r", 0.0))
            arm.sum_r2 = max(0.0, float(data.get("sum_r2", 0.0)))
            arm.eff_wins = max(0.0, float(data.get("eff_wins", 0.0)))
            arm.total_trades = max(0, int(data.get("total_trades", 0)))
