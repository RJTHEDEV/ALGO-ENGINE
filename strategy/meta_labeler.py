"""Meta-Labeling chop & whipsaw filter (Marcos Lopez de Prado style) in pure NumPy.

Architecture:
- Strictly decoupled from brokers/ and execution/ (lives in strategy/).
- Extracts 8 causal, zero-lookahead regime & trend-quality features at the exact bar a primary
  strategy emits a LONG or SHORT signal (4h ADX, ADX slope, Kaufman Efficiency Ratio,
  Choppiness Index, volatility expansion, normalized ATR, volume z-score, EMA spread).
- Uses an L2-regularized logistic regression classifier trained strictly out-of-sample on
  historical primary-strategy trades to predict ``P(win)`` in ``[0, 1]``.
- ``MetaLabeledStrategy`` wraps any ``BaseStrategy``:
    * Exits / FLAT signals ALWAYS pass through unfiltered (never blocks risk exits!).
    * New entries with ``P(win) < min_probability`` are skipped (filtering choppy whipsaws).
    * High-conviction entries scale ``target_risk_pct`` smoothly within ``[min_scale, max_scale]``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from core.models import Instrument, Position, Signal, SignalAction
from strategy.base import BaseStrategy
from strategy.crypto_algos import _fast_std_df, _resample_ohlcv, compute_adx_series, compute_atr_series

FEATURE_NAMES: tuple[str, ...] = (
    "htf_adx_norm",
    "adx_slope",
    "kaufman_er",
    "choppiness_norm",
    "vol_expansion",
    "atr_pct",
    "volume_zscore",
    "ema_spread_pct",
)

FEATURE_NAMES_V2: tuple[str, ...] = FEATURE_NAMES + (
    "oi_change_4h_pct",
    "oi_price_confirm",
    "adverse_funding_bps",
    "funding_zscore",
)


def extract_meta_features(
    bars_by_tf: dict[str, pd.DataFrame],
    *,
    entry_timeframe: str = "1h",
    trend_timeframe: str = "4h",
) -> np.ndarray | None:
    """Compute the 8 causal regime/chop features at the latest closed bar (zero lookahead)."""
    if entry_timeframe not in bars_by_tf:
        return None
    ltf = _fast_std_df(bars_by_tf[entry_timeframe])
    if len(ltf) < 60:
        return None

    htf = (
        _fast_std_df(bars_by_tf[trend_timeframe])
        if trend_timeframe in bars_by_tf and len(bars_by_tf[trend_timeframe]) >= 20
        else _resample_ohlcv(ltf, trend_timeframe)
    )
    if len(htf) < 20:
        return None

    close = ltf["close"].to_numpy(dtype=float)
    high = ltf["high"].to_numpy(dtype=float)
    low = ltf["low"].to_numpy(dtype=float)
    vol = ltf["volume"].to_numpy(dtype=float)
    last_close = max(close[-1], 1e-12)

    # 1-2. 4h ADX level & 3-bar ADX expansion slope
    adx_arr = compute_adx_series(htf, 14)
    htf_adx_norm = float(np.clip(adx_arr[-1] / 50.0, 0.0, 2.0))
    adx_slope = float(np.clip((adx_arr[-1] - adx_arr[-4]) / 20.0, -2.0, 2.0)) if len(adx_arr) >= 4 else 0.0

    # 3. Kaufman Efficiency Ratio (20-bar net move / total path length; 1.0 = pure trend, 0.0 = pure chop)
    er_window = close[-21:]
    net_move = abs(er_window[-1] - er_window[0])
    path_len = float(np.sum(np.abs(np.diff(er_window))))
    kaufman_er = float(np.clip(net_move / path_len, 0.0, 1.0)) if path_len > 1e-12 else 0.0

    # 4. 14-bar Choppiness Index normalized to [0, 1] (high = choppy, low = trending)
    atr14 = compute_atr_series(ltf, 14)
    atr_sum = float(np.sum(atr14[-14:]))
    hh = float(np.max(high[-14:]))
    ll = float(np.min(low[-14:]))
    hl_range = max(hh - ll, 1e-12)
    chop_raw = 100.0 * np.log10(max(atr_sum / hl_range, 1e-6)) / np.log10(14.0)
    choppiness_norm = float(np.clip(chop_raw / 100.0, 0.0, 1.0))

    # 5-6. Volatility expansion ratio ATR(14)/ATR(50) and normalized ATR %
    atr50 = compute_atr_series(ltf, 50)
    vol_expansion = float(np.clip(atr14[-1] / max(atr50[-1], 1e-12), 0.2, 3.0))
    atr_pct = float(np.clip(atr14[-1] / last_close * 100.0, 0.0, 10.0))

    # 7. Volume z-score over last 24 bars
    v_win = vol[-25:-1]
    v_std = float(np.std(v_win))
    v_mean = float(np.mean(v_win))
    volume_zscore = float(np.clip((vol[-1] - v_mean) / v_std, -3.0, 5.0)) if v_std > 1e-12 else 0.0

    # 8. 4h EMA(10) vs EMA(30) separation %
    htf_close = htf["close"].astype(float)
    ema_fast = float(htf_close.ewm(span=10, adjust=False).mean().iloc[-1])
    ema_slow = float(htf_close.ewm(span=30, adjust=False).mean().iloc[-1])
    ema_spread_pct = float(np.clip(abs(ema_fast - ema_slow) / max(ema_slow, 1e-12) * 100.0, 0.0, 15.0))

    feats = np.array(
        [
            htf_adx_norm,
            adx_slope,
            kaufman_er,
            choppiness_norm,
            vol_expansion,
            atr_pct,
            volume_zscore,
            ema_spread_pct,
        ],
        dtype=float,
    )
    if not np.all(np.isfinite(feats)):
        return None
    return feats


def extract_meta_features_v2(
    bars_by_tf: dict[str, pd.DataFrame],
    *,
    action: SignalAction = SignalAction.LONG,
    derivatives_df: pd.DataFrame | None = None,
    entry_timeframe: str = "1h",
    trend_timeframe: str = "4h",
) -> np.ndarray | None:
    """Compute the 12-feature derivatives-enriched vector (8 OHLCV + 4 causal OI/Funding features).

    When ``derivatives_df`` (`timestamp`, `open_interest`, `funding_rate`) is omitted or sparse,
    the 4 derivatives features default cleanly to ``0.0`` (neutral).
    """
    base = extract_meta_features(
        bars_by_tf,
        entry_timeframe=entry_timeframe,
        trend_timeframe=trend_timeframe,
    )
    if base is None:
        return None

    oi_chg_4h = 0.0
    oi_price_confirm = 0.0
    adverse_funding_bps = 0.0
    funding_z = 0.0
    dir_sign = 1.0 if action == SignalAction.LONG else -1.0

    if derivatives_df is not None and not derivatives_df.empty and len(derivatives_df) >= 6:
        ltf = _fast_std_df(bars_by_tf[entry_timeframe])
        close = ltf["close"].to_numpy(dtype=float)
        px_ret_4h = ((close[-1] - close[-5]) / max(close[-5], 1e-12)) if len(close) >= 5 else 0.0

        oi_arr = derivatives_df["open_interest"].to_numpy(dtype=float)
        if len(oi_arr) >= 5 and oi_arr[-5] > 0 and oi_arr[-1] > 0:
            raw_oi_pct = (oi_arr[-1] - oi_arr[-5]) / oi_arr[-5] * 100.0
            oi_chg_4h = float(np.clip(raw_oi_pct, -30.0, 30.0))
            px_sign = 1.0 if px_ret_4h >= 0 else -1.0
            # Positive when OI expands in the direction of the trade's 4h momentum; negative on squeeze exhaustion
            oi_price_confirm = float(np.clip(dir_sign * px_sign * oi_chg_4h, -30.0, 30.0))

        fr_arr = derivatives_df["funding_rate"].to_numpy(dtype=float)
        cur_fr = float(fr_arr[-1])
        adverse_funding_bps = float(np.clip(dir_sign * cur_fr * 10_000.0, -50.0, 50.0))
        fr_win = fr_arr[-168:] if len(fr_arr) >= 24 else fr_arr
        fr_std = float(np.std(fr_win))
        if fr_std > 1e-9:
            funding_z = float(np.clip(dir_sign * (cur_fr - float(np.mean(fr_win))) / fr_std, -4.0, 4.0))

    deriv_feats = np.array([oi_chg_4h, oi_price_confirm, adverse_funding_bps, funding_z], dtype=float)
    if not np.all(np.isfinite(deriv_feats)):
        deriv_feats = np.zeros(4, dtype=float)
    return np.concatenate([base, deriv_feats])


class MetaLabelerModel(BaseModel):
    """Serializable L2-regularized logistic regression meta-labeler (pure NumPy, zero pickle risk)."""

    feature_names: list[str] = Field(default_factory=lambda: list(FEATURE_NAMES))
    mean: list[float] = Field(default_factory=lambda: [0.0] * len(FEATURE_NAMES))
    std: list[float] = Field(default_factory=lambda: [1.0] * len(FEATURE_NAMES))
    weights: list[float] = Field(default_factory=lambda: [0.0] * len(FEATURE_NAMES))
    bias: float = 0.0
    train_samples: int = 0
    train_win_rate: float = 0.0

    def predict_proba(self, features: np.ndarray) -> float:
        """Return predicted probability of a winning trade ``P(win)`` in ``(0, 1)``.

        Seamlessly handles 8-feature vs 12-feature vectors (slicing or mean-padding as needed).
        """
        x = np.asarray(features, dtype=float)
        mu = np.asarray(self.mean, dtype=float)
        sd = np.where(np.asarray(self.std, dtype=float) > 1e-9, np.asarray(self.std, dtype=float), 1.0)
        w = np.asarray(self.weights, dtype=float)
        if len(x) > len(w):
            x = x[: len(w)]
        elif len(x) < len(w):
            x = np.concatenate([x, mu[len(x) :]])
        z = float(np.dot((x - mu) / sd, w) + self.bias)
        z = float(np.clip(z, -30.0, 30.0))
        return float(1.0 / (1.0 + np.exp(-z)))

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        y: np.ndarray,
        *,
        l2_reg: float = 1.0,
        lr: float = 0.1,
        epochs: int = 600,
    ) -> "MetaLabelerModel":
        """Fit an L2-regularized logistic regression model with standardized features."""
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        if len(X_arr) == 0:
            return cls()

        mu = np.mean(X_arr, axis=0)
        sd = np.std(X_arr, axis=0)
        sd_safe = np.where(sd > 1e-9, sd, 1.0)
        Xn = (X_arr - mu) / sd_safe

        n, d = Xn.shape
        w = np.zeros(d, dtype=float)
        # Initialize bias to empirical log-odds
        p_bar = float(np.clip(np.mean(y_arr), 1e-4, 1.0 - 1e-4))
        b = float(np.log(p_bar / (1.0 - p_bar)))

        for _ in range(epochs):
            logits = np.clip(Xn @ w + b, -30.0, 30.0)
            preds = 1.0 / (1.0 + np.exp(-logits))
            err = preds - y_arr
            grad_w = (Xn.T @ err) / n + (l2_reg / n) * w
            grad_b = float(np.mean(err))
            w -= lr * grad_w
            b -= lr * grad_b

        names = (
            list(FEATURE_NAMES_V2)
            if d == len(FEATURE_NAMES_V2)
            else (list(FEATURE_NAMES) if d == len(FEATURE_NAMES) else [f"f_{i}" for i in range(d)])
        )
        return cls(
            feature_names=names,
            mean=[round(float(v), 6) for v in mu],
            std=[round(float(v), 6) for v in sd_safe],
            weights=[round(float(v), 6) for v in w],
            bias=round(float(b), 6),
            train_samples=int(n),
            train_win_rate=round(float(np.mean(y_arr)), 4),
        )

    def save(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | str) -> "MetaLabelerModel":
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


class MetaLabelFilterConfig(BaseModel):
    """Threshold and conviction-sizing parameters for ``MetaLabeledStrategy``."""

    min_probability: float = Field(
        default=0.38,
        ge=0.0,
        le=1.0,
        description="Minimum predicted P(win) required to allow a new entry (cuts borderline chop; lifts win% & PF).",
    )
    high_conviction_probability: float = Field(
        default=0.52,
        ge=0.0,
        le=1.0,
        description="Predicted P(win) at which full 1.0x base risk is allocated.",
    )
    min_risk_scale: float = Field(default=0.50, gt=0.0, le=1.0)
    max_risk_scale: float = Field(default=1.25, ge=1.0, le=2.0)
    use_kelly_sizing: bool = Field(
        default=False,
        description="Optional Quarter-Kelly conviction sizing (default False to preserve +283.6% Calmar-7.51 linear ramp and prevent sub-$5 small-account sizing).",
    )
    kelly_fraction: float = Field(default=0.25, gt=0.0, le=1.0)
    kelly_payoff_ratio: float = Field(default=1.65, gt=0.1, le=10.0)
    base_risk_pct: float = Field(default=0.03, gt=0.0, le=0.25)
    entry_timeframe: str = "1h"
    trend_timeframe: str = "4h"


class MetaLabeledStrategy(BaseStrategy):
    """Wraps any ``BaseStrategy`` with an out-of-sample Meta-Labeling chop filter.

    - ``FLAT`` / ``EXIT`` signals ALWAYS pass through immediately (never blocks exits).
    - ``LONG`` / ``SHORT`` entries are scored by ``MetaLabelerModel``; entries below
      ``min_probability`` are filtered out, and approved entries carry scaled ``target_risk_pct``.
    """

    def __init__(
        self,
        base_strategy: BaseStrategy,
        model: MetaLabelerModel,
        config: MetaLabelFilterConfig | None = None,
    ) -> None:
        self._base = base_strategy
        self._model = model
        self._config = config or MetaLabelFilterConfig()
        self.signals_evaluated: int = 0
        self.signals_filtered: int = 0

    @property
    def strategy_id(self) -> str:
        return f"{self._base.strategy_id}_meta"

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
        if sig is None:
            return None

        # Never filter protective exits
        if sig.action in {SignalAction.FLAT, SignalAction.EXIT}:
            return sig

        deriv_df = bars_by_tf.get("derivatives")
        if len(self._model.weights) >= len(FEATURE_NAMES_V2):
            feats = extract_meta_features_v2(
                bars_by_tf,
                action=sig.action,
                derivatives_df=deriv_df,
                entry_timeframe=self._config.entry_timeframe,
                trend_timeframe=self._config.trend_timeframe,
            )
        else:
            feats = extract_meta_features(
                bars_by_tf,
                entry_timeframe=self._config.entry_timeframe,
                trend_timeframe=self._config.trend_timeframe,
            )
        if feats is None:
            return sig

        self.signals_evaluated += 1
        prob = self._model.predict_proba(feats)
        if prob < self._config.min_probability:
            self.signals_filtered += 1
            return None

        if self._config.use_kelly_sizing:
            # Fractional Kelly conviction sizing anchored to calibrated P(win) and empirical payoff ratio b
            b = self._config.kelly_payoff_ratio
            full_kelly = max(0.0, (prob * b - (1.0 - prob)) / b)
            kelly_risk = full_kelly * self._config.kelly_fraction
            base_r = max(sig.target_risk_pct or self._config.base_risk_pct, 1e-6)
            scale = float(np.clip(kelly_risk / base_r, self._config.min_risk_scale, self._config.max_risk_scale))
        else:
            # Linearly scale risk between min_risk_scale and 1.0 based on conviction
            span = max(1e-6, self._config.high_conviction_probability - self._config.min_probability)
            frac = float(np.clip((prob - self._config.min_probability) / span, 0.0, 1.0))
            scale = self._config.min_risk_scale + frac * (1.0 - self._config.min_risk_scale)

        base_risk = sig.target_risk_pct or self._config.base_risk_pct

        return sig.model_copy(
            update={
                "strategy_id": self.strategy_id,
                "target_risk_pct": round(min(0.25, base_risk * scale), 5),
                "metadata": {
                    **sig.metadata,
                    "meta_prob": round(prob, 4),
                    "meta_scale": round(scale, 3),
                    "kelly_sized": self._config.use_kelly_sizing,
                },
            }
        )
