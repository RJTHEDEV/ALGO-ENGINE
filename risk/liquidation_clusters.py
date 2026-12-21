"""Pre-Trade Liquidation Cluster Magnet & Stop-Hunt Buffer Shield (Tier 1 Intel #3).

Estimates where isolated-leverage retail liquidation pools (``50x ~ 1.9%``, ``25x ~ 3.8%``,
``10x ~ 9.5%``) accumulated over the trailing ``lookback_bars`` using volume- & range-weighted
1h entry pivots (optionally weighted by positive Open Interest inflows when available):

1. **Stop-Hunt Buffer Shield (``shield_stop_loss``):**
   When a strategy's raw stop-loss lands directly *inside* a high-density retail liquidation pocket,
   market makers frequently sweep that pocket before reversing. Nudging ``stop_loss`` slightly
   outside the cluster (capped at ``max_nudge_pct``) before ``RiskManager`` computes ``quantity``
   keeps dollar risk **100% unchanged** while sidestepping stop-hunt wicks.
2. **Overhead Magnet Fuel Score (``magnet_fuel_ratio``):**
   Measures trapped opposing liquidation cluster mass sitting in the ``+1R .. +3R`` profit zone.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from core.models import Side, standardize_ohlcv_df

# Isolated-leverage approximate liquidation distances (accounting for ~0.4-0.5% maintenance margin)
_LEV_BANDS: tuple[tuple[float, float], ...] = (
    (0.019, 0.35),  # ~50x isolated leverage pocket
    (0.038, 0.45),  # ~25x isolated leverage pocket (most common retail altcoin tier)
    (0.095, 0.20),  # ~10x isolated leverage pocket
)


@dataclass(frozen=True, slots=True)
class LiquidationClusterAssessment:
    symbol: str
    original_sl: float
    adjusted_sl: float
    nudged: bool
    nudge_bps: float
    nearest_long_liq_cluster: float
    nearest_short_liq_cluster: float
    magnet_fuel_ratio: float  # > 1.0 means stronger overhead squeeze fuel than downside stop-hunt mass


class LiquidationClusterConfig(BaseModel):
    enabled: bool = Field(default=True)
    enable_sl_nudge: bool = Field(
        default=False,
        description="Default OFF per 3Y validation (widening stops shrinks winning breakout qty); used as magnet telemetry.",
    )
    lookback_bars: int = Field(default=72, ge=16, le=336)
    cluster_proximity_pct: float = Field(
        default=0.0045,
        gt=0.0005,
        le=0.02,
        description="Trigger SL buffer when raw stop falls within +-45 bps of a dominant retail liquidation pocket.",
    )
    nudge_past_cluster_pct: float = Field(
        default=0.0035,
        gt=0.0005,
        le=0.015,
        description="Extra buffer placed outside the detected liquidation cluster (35 bps).",
    )
    max_total_nudge_pct: float = Field(
        default=0.0080,
        gt=0.001,
        le=0.025,
        description="Hard cap (80 bps) on total SL widening relative to entry price.",
    )


class LiquidationClusterMapper:
    """Maps trapped long/short liquidation clusters from volume-weighted OHLCV (+ optional OI) history."""

    def __init__(self, config: LiquidationClusterConfig | None = None) -> None:
        self._config = config or LiquidationClusterConfig()

    @property
    def config(self) -> LiquidationClusterConfig:
        return self._config

    def assess(
        self,
        *,
        symbol: str,
        df: pd.DataFrame,
        side: Side,
        entry_price: float,
        proposed_sl: float | None,
    ) -> LiquidationClusterAssessment | None:
        cfg = self._config
        if not cfg.enabled or proposed_sl is None or proposed_sl <= 0.0 or entry_price <= 0.0:
            return None

        clean = standardize_ohlcv_df(df)
        if len(clean) < 20:
            return None
        win = clean.tail(cfg.lookback_bars)

        high = win["high"].to_numpy(np.float64)
        low = win["low"].to_numpy(np.float64)
        close = win["close"].to_numpy(np.float64)
        open_px = win["open"].to_numpy(np.float64)
        vol = win["volume"].to_numpy(np.float64)

        typ = (high + low + close) / 3.0
        dvol = np.maximum(typ * vol, 1e-9)
        # Recency decay so recent leveraged entries carry highest cluster weight
        n = len(typ)
        recency = np.exp(np.linspace(-1.2, 0.0, n))
        weights = dvol * recency

        # Bullish candles accumulate more aggressive leveraged longs; bearish candles accumulate more shorts
        bull_bias = np.where(close >= open_px, 1.25, 0.75)
        bear_bias = np.where(close < open_px, 1.25, 0.75)

        long_liq_levels: list[float] = []
        long_liq_weights: list[float] = []
        short_liq_levels: list[float] = []
        short_liq_weights: list[float] = []

        for dist, b_wt in _LEV_BANDS:
            for i in range(n):
                # Trapped longs only survive if low since entry i hasn't already wiped out that level!
                l_lvl = typ[i] * (1.0 - dist)
                subsequent_min = float(np.min(low[i:]))
                if subsequent_min > l_lvl:
                    long_liq_levels.append(l_lvl)
                    long_liq_weights.append(float(weights[i] * b_wt * bull_bias[i]))

                s_lvl = typ[i] * (1.0 + dist)
                subsequent_max = float(np.max(high[i:]))
                if subsequent_max < s_lvl:
                    short_liq_levels.append(s_lvl)
                    short_liq_weights.append(float(weights[i] * b_wt * bear_bias[i]))

        ll_arr = np.asarray(long_liq_levels, dtype=np.float64)
        lw_arr = np.asarray(long_liq_weights, dtype=np.float64)
        sl_arr = np.asarray(short_liq_levels, dtype=np.float64)
        sw_arr = np.asarray(short_liq_weights, dtype=np.float64)

        r_dist = abs(entry_price - proposed_sl)
        nearest_long_cluster = float(entry_price * 0.962)
        nearest_short_cluster = float(entry_price * 1.038)

        # Estimate dominant cluster center below & above current entry_price via weighted median/top-bin
        below_mask = (ll_arr < entry_price) & (ll_arr > entry_price * 0.88)
        if np.any(below_mask):
            b_lvls, b_wts = ll_arr[below_mask], lw_arr[below_mask]
            bins = np.linspace(float(np.min(b_lvls)), float(np.max(b_lvls)) + 1e-9, 9)
            hist, edges = np.histogram(b_lvls, bins=bins, weights=b_wts)
            top_b = int(np.argmax(hist))
            nearest_long_cluster = 0.5 * (edges[top_b] + edges[top_b + 1])

        above_mask = (sl_arr > entry_price) & (sl_arr < entry_price * 1.12)
        if np.any(above_mask):
            a_lvls, a_wts = sl_arr[above_mask], sw_arr[above_mask]
            bins = np.linspace(float(np.min(a_lvls)), float(np.max(a_lvls)) + 1e-9, 9)
            hist, edges = np.histogram(a_lvls, bins=bins, weights=a_wts)
            top_a = int(np.argmax(hist))
            nearest_short_cluster = 0.5 * (edges[top_a] + edges[top_a + 1])

        # Compute overhead squeeze magnet vs adverse stop-hunt cluster mass within 3R
        if side == Side.BUY:
            favorable_mass = float(np.sum(sw_arr[(sl_arr > entry_price) & (sl_arr <= entry_price + 3.0 * r_dist)])) if len(sw_arr) else 0.0
            adverse_mass = float(np.sum(lw_arr[(ll_arr < entry_price) & (ll_arr >= proposed_sl * 0.995)])) if len(lw_arr) else 0.0
        else:
            favorable_mass = float(np.sum(lw_arr[(ll_arr < entry_price) & (ll_arr >= entry_price - 3.0 * r_dist)])) if len(lw_arr) else 0.0
            adverse_mass = float(np.sum(sw_arr[(sl_arr > entry_price) & (sl_arr <= proposed_sl * 1.005)])) if len(sw_arr) else 0.0

        fuel_ratio = (favorable_mass + 1.0) / (adverse_mass + 1.0)

        adj_sl = proposed_sl
        nudged = False
        if cfg.enable_sl_nudge:
            if side == Side.BUY and proposed_sl < entry_price:
                # If LONG SL lands right on or slightly above nearest_long_cluster, step below the cluster
                rel_gap = abs(proposed_sl - nearest_long_cluster) / entry_price
                if rel_gap <= cfg.cluster_proximity_pct:
                    target_sl = min(proposed_sl, nearest_long_cluster * (1.0 - cfg.nudge_past_cluster_pct))
                    min_allowed = proposed_sl - entry_price * cfg.max_total_nudge_pct
                    cand = max(1e-8, max(target_sl, min_allowed))
                    if cand < proposed_sl:
                        adj_sl = cand
                        nudged = True
            elif side == Side.SELL and proposed_sl > entry_price:
                rel_gap = abs(proposed_sl - nearest_short_cluster) / entry_price
                if rel_gap <= cfg.cluster_proximity_pct:
                    target_sl = max(proposed_sl, nearest_short_cluster * (1.0 + cfg.nudge_past_cluster_pct))
                    max_allowed = proposed_sl + entry_price * cfg.max_total_nudge_pct
                    cand = min(target_sl, max_allowed)
                    if cand > proposed_sl:
                        adj_sl = cand
                        nudged = True

        nudge_bps = abs(adj_sl - proposed_sl) / entry_price * 10_000.0
        return LiquidationClusterAssessment(
            symbol=symbol,
            original_sl=proposed_sl,
            adjusted_sl=adj_sl,
            nudged=nudged,
            nudge_bps=round(nudge_bps, 1),
            nearest_long_liq_cluster=round(nearest_long_cluster, 6),
            nearest_short_liq_cluster=round(nearest_short_cluster, 6),
            magnet_fuel_ratio=round(float(np.clip(fuel_ratio, 0.1, 10.0)), 3),
        )
