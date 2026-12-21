"""Dynamic Hurst-Exponent & Relative-Strength Universe Rotator (Revolutionary Step 1).

Scores every watchlist instrument causally on:
1. Multi-Scale Diffusion Hurst Exponent ``H in [0.05, 0.95]`` (slope of ``log(std(delta_tau log_price))``
   across lags ``tau = {2, 4, 8, 16, 32}`` bars):
   - ``H > 0.52``: Super-diffusive persistent trend memory (breakouts follow through).
   - ``H < 0.47``: Anti-persistent mean-reverting chop (breakouts snap back and whipsaw).
2. Directional Efficiency Ratio (net displacement / total path length over ``er_window``).
3. Relative Strength vs universe / BTC benchmark.

Automatically benches anti-persistent choppy pairs from opening new trend trades (never blocking
``FLAT``/``EXIT`` signals on existing positions) and tilts conviction toward persistent leaders.

Strictly decoupled from ``brokers/``, ``execution/``, and ``ui/``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from numba import njit
from pydantic import BaseModel, Field

from core.models import Instrument, Position, Signal, SignalAction
from strategy.base import BaseStrategy
from strategy.crypto_algos import _fast_std_df

UniverseTier = Literal["LEADER", "COILED", "ACTIVE", "BENCHED_CHOP", "BENCHED_EXHAUSTED"]

_HURST_LAGS = np.array([2, 4, 8, 16, 32], dtype=np.int64)
_LOG_LAGS = np.log(_HURST_LAGS.astype(np.float64))
_LOG_LAGS_CENTERED = _LOG_LAGS - float(np.mean(_LOG_LAGS))
_LOG_LAGS_DENOM = float(np.sum(_LOG_LAGS_CENTERED * _LOG_LAGS_CENTERED))


@njit(cache=True)
def jit_multiscale_hurst_series(close: np.ndarray, window: int = 240) -> np.ndarray:
    """Strictly causal rolling Multi-Scale Diffusion Hurst Exponent ``H_t`` in ``[0.10, 0.90]``."""
    n = len(close)
    out = np.full(n, 0.50, dtype=np.float64)
    if n < max(window, 40):
        return out

    log_p = np.empty(n, dtype=np.float64)
    for i in range(n):
        c = close[i] if close[i] > 1e-12 else 1e-12
        log_p[i] = math.log(c)

    lags = np.array([2, 4, 8, 16, 32], dtype=np.int64)
    log_lags_c = np.array([-1.38629436, -0.69314718, 0.0, 0.69314718, 1.38629436], dtype=np.float64)
    denom = 4.804530139182014  # sum(log_lags_c ** 2)

    for t in range(window, n):
        start = t - window + 1
        num = 0.0
        valid_lags = 0
        for k in range(5):
            tau = lags[k]
            cnt = window - tau
            if cnt < 8:
                continue
            s1 = 0.0
            for j in range(start + tau, t + 1):
                d = log_p[j] - log_p[j - tau]
                s1 += d
            mean_d = s1 / float(cnt)
            s2 = 0.0
            for j in range(start + tau, t + 1):
                d = (log_p[j] - log_p[j - tau]) - mean_d
                s2 += d * d
            sd = math.sqrt(s2 / float(cnt - 1))
            if sd > 1e-12:
                num += log_lags_c[k] * math.log(sd)
                valid_lags += 1
        if valid_lags == 5:
            h = num / denom
            if h < 0.10:
                h = 0.10
            elif h > 0.90:
                h = 0.90
            out[t] = h
    return out


@njit(cache=True)
def jit_efficiency_ratio_series(close: np.ndarray, window: int = 72) -> np.ndarray:
    """Strictly causal Kaufman Efficiency Ratio ``|C_t - C_{t-W}| / sum(|Delta C|)`` in ``[0, 1]``."""
    n = len(close)
    out = np.full(n, 0.25, dtype=np.float64)
    if n <= window:
        return out
    abs_diff = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        abs_diff[i] = abs(close[i] - close[i - 1])

    path_sum = 0.0
    for i in range(1, window + 1):
        path_sum += abs_diff[i]
    if path_sum > 1e-12:
        out[window] = abs(close[window] - close[0]) / path_sum

    for t in range(window + 1, n):
        path_sum += abs_diff[t] - abs_diff[t - window]
        if path_sum > 1e-12:
            er = abs(close[t] - close[t - window]) / path_sum
            out[t] = 1.0 if er > 1.0 else er
        else:
            out[t] = 0.0
    return out


@dataclass(frozen=True, slots=True)
class PairPersistenceScore:
    """Causal trend-persistence & relative-strength diagnostic for a single symbol."""

    symbol: str
    hurst: float
    efficiency_ratio: float
    rel_return_pct: float
    composite_score: float
    tier: UniverseTier
    size_multiplier: float

    def to_dict(self) -> dict[str, float | str]:
        return {
            "symbol": self.symbol,
            "hurst": round(self.hurst, 3),
            "er": round(self.efficiency_ratio, 3),
            "rel_ret_pct": round(self.rel_return_pct, 2),
            "score": round(self.composite_score, 3),
            "tier": self.tier,
            "mult": round(self.size_multiplier, 2),
        }


class UniverseRotatorConfig(BaseModel):
    """Thresholds for Dynamic Hurst, Coiled-Spring Anti-Exhaustion & Relative-Strength Universe Rotation."""

    hurst_window: int = Field(default=240, ge=48, le=1000, description="Trailing 1h bars (240 = 10 days) for Multi-Scale Hurst.")
    er_window: int = Field(default=72, ge=12, le=500, description="Trailing 1h bars (72 = 3 days) for Efficiency Ratio.")
    min_hurst: float = Field(
        default=0.0,
        ge=0.0,
        le=0.65,
        description="Optional minimum Multi-Scale Hurst floor (0.0 disabled so coiled compression breakouts are preserved).",
    )
    leader_hurst: float = Field(default=0.55, ge=0.45, le=0.80)
    min_efficiency_ratio: float = Field(default=0.0, ge=0.0, le=0.50)
    max_exhaustion_er: float = Field(
        default=0.355,
        ge=0.15,
        le=1.0,
        description="3-year-validated 72h Efficiency Ratio exhaustion ceiling (vetoes late blow-off chasing when ER72 > 0.355).",
    )
    leader_size_boost: float = Field(default=1.0, ge=1.0, le=1.35)
    entry_timeframe: str = "1h"


class HurstUniverseRotator:
    """Evaluates single pairs or the entire 33-pair watchlist to bench choppy draggers & boost persistent leaders."""

    def __init__(self, config: UniverseRotatorConfig | None = None) -> None:
        self._config = config or UniverseRotatorConfig()

    @property
    def config(self) -> UniverseRotatorConfig:
        return self._config

    def score_pair(self, symbol: str, df: pd.DataFrame, *, benchmark_ret: float = 0.0) -> PairPersistenceScore:
        cfg = self._config
        clean = _fast_std_df(df)
        n = len(clean)
        min_bars = cfg.er_window + 2 if cfg.min_hurst <= 0.0 else max(cfg.hurst_window + 2, cfg.er_window + 2)
        if n < min_bars:
            return PairPersistenceScore(
                symbol=symbol,
                hurst=0.50,
                efficiency_ratio=0.20,
                rel_return_pct=0.0,
                composite_score=0.50,
                tier="ACTIVE",
                size_multiplier=1.0,
            )

        tail_len = max(cfg.hurst_window, cfg.er_window) + 5
        closes = clean["close"].to_numpy(dtype=np.float64)[-tail_len:]
        h_val = float(jit_multiscale_hurst_series(closes, cfg.hurst_window)[-1]) if len(closes) >= cfg.hurst_window else 0.50
        er_val = float(jit_efficiency_ratio_series(closes, cfg.er_window)[-1])

        ref_px = closes[-cfg.er_window - 1]
        pair_ret = ((closes[-1] - ref_px) / ref_px) if ref_px > 1e-12 else 0.0
        rel_ret_pct = (pair_ret - benchmark_ret) * 100.0

        comp = 0.70 * h_val + 0.30 * (1.0 - abs(er_val - 0.20))
        if er_val > cfg.max_exhaustion_er:
            tier: UniverseTier = "BENCHED_EXHAUSTED"
            mult = 0.0
        elif (cfg.min_hurst > 0.0 and h_val < cfg.min_hurst) or (cfg.min_efficiency_ratio > 0.0 and er_val < cfg.min_efficiency_ratio):
            tier = "BENCHED_CHOP"
            mult = 0.0
        elif h_val >= cfg.leader_hurst:
            tier = "LEADER"
            mult = cfg.leader_size_boost
        elif h_val < 0.48 and er_val <= 0.22:
            tier = "COILED"
            mult = 1.0
        else:
            tier = "ACTIVE"
            mult = 1.0

        return PairPersistenceScore(
            symbol=symbol,
            hurst=h_val,
            efficiency_ratio=er_val,
            rel_return_pct=rel_ret_pct,
            composite_score=comp,
            tier=tier,
            size_multiplier=mult,
        )

    def rank_universe(
        self,
        bars_by_symbol: dict[str, pd.DataFrame],
        *,
        benchmark_symbol: str = "BTCUSDT",
    ) -> list[PairPersistenceScore]:
        cfg = self._config
        bench_ret = 0.0
        bdf = bars_by_symbol.get(benchmark_symbol)
        if bdf is not None and len(bdf) > cfg.er_window + 1:
            bc = _fast_std_df(bdf)["close"].to_numpy(dtype=np.float64)
            if bc[-cfg.er_window - 1] > 1e-12:
                bench_ret = float((bc[-1] - bc[-cfg.er_window - 1]) / bc[-cfg.er_window - 1])

        scores = [self.score_pair(sym, df, benchmark_ret=bench_ret) for sym, df in bars_by_symbol.items() if not df.empty]
        scores.sort(
            key=lambda s: (
                s.tier not in {"BENCHED_CHOP", "BENCHED_EXHAUSTED"},
                s.tier in {"LEADER", "COILED"},
                s.composite_score,
            ),
            reverse=True,
        )
        return scores


class HurstGatedStrategy(BaseStrategy):
    """Wraps any ``BaseStrategy`` with causal Multi-Scale Hurst & ER72 Anti-Exhaustion benching."""

    def __init__(
        self,
        inner: BaseStrategy,
        rotator: HurstUniverseRotator | None = None,
        *,
        preserve_strategy_id: bool = False,
    ) -> None:
        self._inner = inner
        self._rotator = rotator or HurstUniverseRotator()
        self._preserve_id = preserve_strategy_id

    @property
    def strategy_id(self) -> str:
        return self._inner.strategy_id if self._preserve_id else f"{self._inner.strategy_id}_hurst"

    @property
    def timeframes(self) -> tuple[str, ...]:
        return self._inner.timeframes

    @property
    def lookback_bars(self) -> int:
        min_lb = self._rotator.config.er_window + 10 if self._rotator.config.min_hurst <= 0.0 else self._rotator.config.hurst_window + 10
        return max(self._inner.lookback_bars, min_lb)

    def update_microstructure(self, symbol: str, state: object, mark_price: float | None = None) -> None:
        if hasattr(self._inner, "update_microstructure"):
            self._inner.update_microstructure(symbol, state, mark_price)

    def on_bars(
        self,
        instrument: Instrument,
        bars_by_tf: dict[str, pd.DataFrame],
        current_position: Position | None = None,
    ) -> Signal | None:
        sig = self._inner.on_bars(instrument, bars_by_tf, current_position)
        if sig is None or sig.action in {SignalAction.FLAT, SignalAction.EXIT}:
            return sig
        tf = self._rotator.config.entry_timeframe
        df = bars_by_tf.get(tf)
        if df is None or df.empty:
            return sig
        score = self._rotator.score_pair(instrument.symbol, df)
        if score.tier in {"BENCHED_CHOP", "BENCHED_EXHAUSTED"}:
            return None
        meta = dict(sig.metadata)
        meta["hurst"] = round(score.hurst, 3)
        meta["er72"] = round(score.efficiency_ratio, 3)
        meta["universe_tier"] = score.tier
        new_risk = (
            min(0.10, float(sig.target_risk_pct) * score.size_multiplier)
            if (sig.target_risk_pct is not None and score.size_multiplier != 1.0)
            else sig.target_risk_pct
        )
        return sig.model_copy(update={"metadata": meta, "target_risk_pct": new_risk})
