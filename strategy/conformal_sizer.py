"""Conformal Prediction + Monotonic LightGBM Non-Linear Meta-Sizer (New-Age Step 1).

Replaces linear logistic meta-labeling with:
1. Shallow, heavily regularized Monotonic-Constrained Gradient Boosted Trees (``LightGBM``)
   predicting continuous net trade return ``r_hat(x)`` (capturing payoff asymmetry and
   non-linear exhaustion interactions such as high ADX + extreme stretch/climax volume).
2. Split Conformal Prediction (Angelopoulos & Bates finite-sample quantile calibration)
   producing distribution-free return intervals ``[r_low(x), r_high(x)]`` widened by
   out-of-distribution feature distance so bet sizing automatically shrinks in unfamiliar regimes.

Strictly decoupled from ``brokers/``, ``execution/``, and ``ui/``.
 Serializes safely to JSON (no pickle).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from core.models import Instrument, Position, Signal, SignalAction
from strategy.base import BaseStrategy
from strategy.meta_labeler import FEATURE_NAMES, extract_meta_features

# Domain monotonic constraints aligned with FEATURE_NAMES:
# [htf_adx_norm(+1), adx_slope(0), kaufman_er(+1), choppiness_norm(-1),
#  vol_expansion(0), atr_pct(0), volume_zscore(0), ema_spread_pct(0)]
DEFAULT_MONOTONE_CONSTRAINTS: tuple[int, ...] = (1, 0, 1, -1, 0, 0, 0, 0)


@dataclass(frozen=True, slots=True)
class ConformalPrediction:
    """Point return forecast and distribution-free conformal uncertainty interval."""

    expected_return: float
    lower_bound: float
    upper_bound: float
    interval_width: float
    ood_zscore: float


class ConformalLightGBMSizer(BaseModel):
    """JSON-serializable Monotonic LightGBM + Split Conformal interval predictor."""

    feature_names: list[str] = Field(default_factory=lambda: list(FEATURE_NAMES))
    booster_str: str
    alpha: float = Field(default=0.20, gt=0.0, lt=1.0, description="Miscoverage rate (0.20 -> 80% conformal interval).")
    q_lower: float = Field(default=0.02, ge=0.0)
    q_upper: float = Field(default=0.04, ge=0.0)
    feature_mean: list[float]
    feature_std: list[float]
    train_samples: int = 0
    cal_samples: int = 0
    empirical_coverage: float = 0.0

    def _booster(self) -> lgb.Booster:
        return lgb.Booster(model_str=self.booster_str)

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        returns: np.ndarray,
        *,
        alpha: float = 0.20,
        cal_fraction: float = 0.20,
        embargo: int = 5,
        num_boost_round: int = 75,
        learning_rate: float = 0.04,
        max_depth: int = 3,
        min_data_in_leaf: int = 50,
        lambda_l2: float = 10.0,
    ) -> "ConformalLightGBMSizer":
        """Fit monotonic GBDT on chronological train split and calibrate conformal quantiles on tail split."""
        X_arr = np.asarray(X, dtype=float)
        r_arr = np.asarray(returns, dtype=float)
        if X_arr.ndim != 2 or len(X_arr) != len(r_arr) or len(X_arr) < 40:
            raise ValueError(f"ConformalLightGBMSizer.fit requires >= 40 2D samples; got {X_arr.shape}.")

        n, d = X_arr.shape
        n_cal = max(10, int(round(n * cal_fraction)))
        split_train_end = max(20, n - n_cal - max(0, embargo))
        cal_start = min(n - 5, split_train_end + max(0, embargo))

        X_tr, r_tr = X_arr[:split_train_end], r_arr[:split_train_end]
        X_cal, r_cal = X_arr[cal_start:], r_arr[cal_start:]

        mu = np.mean(X_tr, axis=0)
        sd = np.where(np.std(X_tr, axis=0) > 1e-8, np.std(X_tr, axis=0), 1.0)

        mono = list(DEFAULT_MONOTONE_CONSTRAINTS[:d]) + [0] * max(0, d - len(DEFAULT_MONOTONE_CONSTRAINTS))
        eff_min_leaf = max(5, min(min_data_in_leaf, len(X_tr) // 4))
        params = {
            "objective": "huber",
            "alpha": 0.05,
            "verbosity": -1,
            "seed": 42,
            "learning_rate": learning_rate,
            "max_depth": max_depth,
            "num_leaves": min(2**max_depth - 1, 7),
            "min_data_in_leaf": eff_min_leaf,
            "feature_fraction": 0.85,
            "bagging_fraction": 0.85,
            "bagging_freq": 1,
            "lambda_l2": lambda_l2,
            "monotone_constraints": mono,
            "num_threads": 1,
        }
        dtrain = lgb.Dataset(X_tr, label=r_tr, free_raw_data=False)
        booster = lgb.train(params, dtrain, num_boost_round=num_boost_round)

        # Finite-sample Split Conformal quantiles on strictly post-embargo calibration residuals
        preds_cal = np.asarray(booster.predict(X_cal), dtype=float)
        lower_res = np.maximum(0.0, preds_cal - r_cal)  # shortfall below forecast
        upper_res = np.maximum(0.0, r_cal - preds_cal)  # upside above forecast

        m = len(r_cal)
        q_level = min(1.0, np.ceil((m + 1) * (1.0 - alpha / 2.0)) / m)
        q_lo = float(np.quantile(lower_res, q_level, method="higher"))
        q_hi = float(np.quantile(upper_res, q_level, method="higher"))

        covered = (r_cal >= (preds_cal - q_lo)) & (r_cal <= (preds_cal + q_hi))
        cov = float(np.mean(covered))

        names = list(FEATURE_NAMES[:d]) + [f"f_{i}" for i in range(len(FEATURE_NAMES), d)]
        return cls(
            feature_names=names,
            booster_str=booster.model_to_string(),
            alpha=alpha,
            q_lower=round(max(q_lo, 1e-5), 6),
            q_upper=round(max(q_hi, 1e-5), 6),
            feature_mean=[round(float(v), 6) for v in mu],
            feature_std=[round(float(v), 6) for v in sd],
            train_samples=int(len(X_tr)),
            cal_samples=int(m),
            empirical_coverage=round(cov, 4),
        )

    def predict_interval(self, features: np.ndarray | list[float]) -> ConformalPrediction:
        x = np.asarray(features, dtype=float).ravel()
        d = len(self.feature_mean)
        if len(x) > d:
            x = x[:d]
        elif len(x) < d:
            pad = np.asarray(self.feature_mean[len(x) :], dtype=float)
            x = np.concatenate([x, pad])

        mu = np.asarray(self.feature_mean, dtype=float)
        sd = np.asarray(self.feature_std, dtype=float)
        z = np.abs((x - mu) / np.where(sd > 1e-8, sd, 1.0))
        ood_z = float(np.sqrt(np.mean(z**2)))

        # Widen uncertainty interval smoothly when features drift out-of-distribution (RMS z > 2.0)
        ood_inflation = 1.0 + max(0.0, ood_z - 2.0) * 0.35
        r_hat = float(np.asarray(self._booster().predict(x.reshape(1, -1)))[0])
        lo = r_hat - self.q_lower * ood_inflation
        hi = r_hat + self.q_upper * ood_inflation
        return ConformalPrediction(
            expected_return=r_hat,
            lower_bound=lo,
            upper_bound=hi,
            interval_width=max(hi - lo, 1e-6),
            ood_zscore=ood_z,
        )

    def predict_batch(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fast vectorized batch prediction returning ``(expected_return, lower_bound, upper_bound)``."""
        X_arr = np.asarray(X, dtype=float)
        d = len(self.feature_mean)
        if X_arr.shape[1] > d:
            X_arr = X_arr[:, :d]
        mu = np.asarray(self.feature_mean, dtype=float)
        sd = np.where(np.asarray(self.feature_std, dtype=float) > 1e-8, np.asarray(self.feature_std, dtype=float), 1.0)
        z_rms = np.sqrt(np.mean(((X_arr - mu) / sd) ** 2, axis=1))
        infl = 1.0 + np.maximum(0.0, z_rms - 2.0) * 0.35
        r_hat = np.asarray(self._booster().predict(X_arr), dtype=float)
        return r_hat, r_hat - self.q_lower * infl, r_hat + self.q_upper * infl

    def save(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | str) -> "ConformalLightGBMSizer":
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


class ConformalSizerConfig(BaseModel):
    """Risk-scaling thresholds for ``ConformalLabeledStrategy``."""

    min_expected_return: float = Field(
        default=0.0015,
        description="Minimum predicted net trade return (0.0015 = +15 bps) required to allow an entry.",
    )
    min_lower_bound: float = Field(
        default=-0.045,
        description="Maximum acceptable conformal tail-loss bound (-4.5%); vetoes wide-uncertainty OOD setups.",
    )
    full_size_expected_return: float = Field(default=0.015, gt=0.0)
    min_risk_scale: float = Field(default=0.50, gt=0.0, le=1.0)
    max_risk_scale: float = Field(default=1.20, ge=1.0, le=2.0)
    base_risk_pct: float = Field(default=0.03, gt=0.0, le=0.25)
    entry_timeframe: str = "1h"
    trend_timeframe: str = "4h"


class ConformalLabeledStrategy(BaseStrategy):
    """Wraps any ``BaseStrategy`` with non-linear LightGBM + Conformal Uncertainty sizing."""

    def __init__(
        self,
        base_strategy: BaseStrategy,
        sizer: ConformalLightGBMSizer,
        config: ConformalSizerConfig | None = None,
    ) -> None:
        self._base = base_strategy
        self._sizer = sizer
        self._config = config or ConformalSizerConfig()
        self.signals_evaluated: int = 0
        self.signals_filtered: int = 0

    @property
    def strategy_id(self) -> str:
        return f"{self._base.strategy_id}_conformal"

    @property
    def timeframes(self) -> tuple[str, ...]:
        return self._base.timeframes

    @property
    def lookback_bars(self) -> int:
        return max(self._base.lookback_bars, 65)

    def update_microstructure(self, symbol: str, state: object, mark_price: float | None = None) -> None:
        if hasattr(self._base, "update_microstructure"):
            self._base.update_microstructure(symbol, state, mark_price)

    def on_bars(
        self,
        instrument: Instrument,
        bars_by_tf: dict[str, pd.DataFrame],
        current_position: Position | None = None,
    ) -> Signal | None:
        sig = self._base.on_bars(instrument, bars_by_tf, current_position)
        if sig is None or sig.action in {SignalAction.FLAT, SignalAction.EXIT}:
            return sig

        feats = extract_meta_features(
            bars_by_tf,
            entry_timeframe=self._config.entry_timeframe,
            trend_timeframe=self._config.trend_timeframe,
        )
        if feats is None:
            return sig

        self.signals_evaluated += 1
        pred = self._sizer.predict_interval(feats)
        if pred.expected_return < self._config.min_expected_return or pred.lower_bound < self._config.min_lower_bound:
            self.signals_filtered += 1
            return None

        span = max(1e-6, self._config.full_size_expected_return - self._config.min_expected_return)
        edge_frac = float(np.clip((pred.expected_return - self._config.min_expected_return) / span, 0.0, 1.0))
        # Penalize wide conformal intervals (OOD drift) smoothly
        uncertainty_damp = float(np.clip(1.0 / (1.0 + max(0.0, pred.ood_zscore - 1.8) * 0.25), 0.5, 1.0))
        scale = (
            self._config.min_risk_scale
            + edge_frac * (self._config.max_risk_scale - self._config.min_risk_scale)
        ) * uncertainty_damp
        scale = float(np.clip(scale, self._config.min_risk_scale, self._config.max_risk_scale))
        base_r = sig.target_risk_pct or self._config.base_risk_pct
        meta = dict(sig.metadata)
        meta.update(
            {
                "conformal_ret": round(pred.expected_return, 5),
                "conformal_lo": round(pred.lower_bound, 5),
                "conformal_ood": round(pred.ood_zscore, 2),
                "conformal_scale": round(scale, 3),
            }
        )
        return sig.model_copy(
            update={
                "confidence": float(np.clip(0.5 + pred.expected_return * 10.0, 0.05, 0.99)),
                "target_risk_pct": round(base_r * scale, 5),
                "metadata": meta,
            }
        )
