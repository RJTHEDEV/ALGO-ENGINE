"""Dynamic server-side trailing stop-loss and breakeven ratchet manager."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from core.models import Position


class TrailingStopConfig(BaseModel):
    """Configuration for hedge-fund-style server-side SL ratcheting."""

    enabled: bool = Field(default=True)
    breakeven_r_multiple: float = Field(
        default=1.5,
        gt=0.0,
        description="Move SL to breakeven (+ fee buffer) once profit reaches this multiple of initial R.",
    )
    breakeven_buffer_pct: float = Field(
        default=0.001,
        ge=0.0,
        le=0.05,
        description="Extra favorable buffer past entry price when ratcheting to breakeven (covers fees).",
    )
    atr_period: int = Field(default=14, ge=2)
    atr_trail_multiplier: float = Field(
        default=2.5,
        gt=0.1,
        description="3-year-validated 2.5x ATR trailing distance once atr_trail_start_r is reached.",
    )
    atr_trail_start_r: float = Field(
        default=2.5,
        ge=0.0,
        description="Minimum R-multiple profit required before ATR trailing tightens past breakeven (prevents choking early entries).",
    )
    min_step_improvement_pct: float = Field(
        default=0.0015,
        ge=0.0,
        description="Minimum relative SL improvement required before sending an exchange update.",
    )


def _compute_atr(df: pd.DataFrame, period: int) -> float:
    if len(df) < period + 1:
        return 0.0
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_series = tr.rolling(period).mean().dropna()
    if atr_series.empty:
        return 0.0
    val = float(atr_series.iloc[-1])
    return val if np.isfinite(val) and val > 0 else 0.0


class TrailingStopManager:
    """Computes strictly monotonic (ratchet-only) server-side stop-loss updates."""

    def __init__(self, config: TrailingStopConfig | None = None) -> None:
        self._config = config or TrailingStopConfig()
        self._initial_risk_per_unit: dict[str, float] = {}

    @property
    def config(self) -> TrailingStopConfig:
        return self._config

    def clear_symbol(self, symbol: str) -> None:
        self._initial_risk_per_unit.pop(symbol, None)

    def export_state(self) -> dict[str, float]:
        """Export anchored per-symbol ``1R`` distances for SQLite persistence across restarts."""
        return {k: float(v) for k, v in self._initial_risk_per_unit.items() if v > 0}

    def restore_state(self, state: dict[str, Any] | None) -> None:
        """Restore anchored per-symbol ``1R`` distances from persisted state."""
        if not isinstance(state, dict):
            return
        for sym, val in state.items():
            try:
                fval = float(val)
                if fval > 0:
                    self._initial_risk_per_unit[str(sym)] = fval
            except (TypeError, ValueError):
                continue

    def compute_new_stop(
        self,
        position: Position,
        bars_df: pd.DataFrame,
        *,
        live_mark_price: float | None = None,
    ) -> tuple[float | None, str]:
        """Return ``(new_stop_loss, reason)`` if SL should ratchet tighter, else ``(None, '')``.

        Supports intra-bar evaluation via ``live_mark_price`` (e.g. live L2 mid-price) while
        computing ATR from closed bars in ``bars_df``.

        Guarantees:
        - Never widens an existing stop-loss.
        - Never places a stop-loss on the wrong side of current market price.
        - Rounds output to ``position.instrument.tick_size``.
        """
        if not self._config.enabled or position.is_flat or bars_df.empty:
            return None, ""

        entry = float(position.avg_entry_price)
        current_price = (
            float(live_mark_price)
            if (live_mark_price is not None and live_mark_price > 0)
            else float(bars_df["close"].iloc[-1])
        )
        if entry <= 0 or current_price <= 0:
            return None, ""

        atr = _compute_atr(bars_df, self._config.atr_period)
        if atr <= 0:
            return None, ""

        sym = position.instrument.symbol
        current_sl = position.stop_loss

        # Record initial R once per open position so breakeven trigger stays anchored
        if sym not in self._initial_risk_per_unit:
            if current_sl is not None and current_sl > 0 and abs(entry - current_sl) > 0:
                self._initial_risk_per_unit[sym] = abs(entry - current_sl)
            else:
                self._initial_risk_per_unit[sym] = atr * self._config.atr_trail_multiplier

        initial_r = self._initial_risk_per_unit[sym]
        trail_dist = atr * self._config.atr_trail_multiplier

        if position.quantity > 0:
            # LONG position: never choke initial structural stop before +breakeven_r_multiple!
            profit = current_price - entry
            cur_r = profit / max(initial_r, 1e-12)
            if cur_r < self._config.breakeven_r_multiple and cur_r < self._config.atr_trail_start_r:
                return None, ""

            candidate: float | None = None
            reason = ""
            if cur_r >= self._config.breakeven_r_multiple:
                candidate = entry * (1.0 + self._config.breakeven_buffer_pct)
                reason = f"BREAKEVEN_RATCHET(>=+{self._config.breakeven_r_multiple:.1f}R)"

            if cur_r >= self._config.atr_trail_start_r:
                atr_cand = current_price - trail_dist
                if candidate is None or atr_cand > candidate:
                    candidate = atr_cand
                    reason = f"ATR_TRAIL({self._config.atr_trail_multiplier:.1f}x)"

            if candidate is None:
                return None, ""

            candidate = position.instrument.round_price(candidate)
            if candidate <= 0 or candidate >= current_price:
                return None, ""

            if current_sl is not None and current_sl > 0:
                min_allowed = current_sl * (1.0 + self._config.min_step_improvement_pct)
                if candidate <= min_allowed:
                    return None, ""
            return candidate, reason

        # SHORT position: never choke initial structural stop before +breakeven_r_multiple!
        profit = entry - current_price
        cur_r = profit / max(initial_r, 1e-12)
        if cur_r < self._config.breakeven_r_multiple and cur_r < self._config.atr_trail_start_r:
            return None, ""

        candidate = None
        reason = ""
        if cur_r >= self._config.breakeven_r_multiple:
            candidate = entry * (1.0 - self._config.breakeven_buffer_pct)
            reason = f"BREAKEVEN_RATCHET(>=+{self._config.breakeven_r_multiple:.1f}R)"

        if cur_r >= self._config.atr_trail_start_r:
            atr_cand = current_price + trail_dist
            if candidate is None or atr_cand < candidate:
                candidate = atr_cand
                reason = f"ATR_TRAIL({self._config.atr_trail_multiplier:.1f}x)"

        if candidate is None:
            return None, ""

        candidate = position.instrument.round_price(candidate)
        if candidate <= 0 or candidate <= current_price:
            return None, ""

        if current_sl is not None and current_sl > 0:
            max_allowed = current_sl * (1.0 - self._config.min_step_improvement_pct)
            if candidate >= max_allowed:
                return None, ""
        return candidate, reason
