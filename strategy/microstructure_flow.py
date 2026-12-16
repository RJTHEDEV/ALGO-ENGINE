"""Regime-aware microstructure alpha strategy combining OBI, CVD divergence, and liquidation exhaustion.

Strictly decoupled from brokers/ and execution/ (consumes core.models only).
"""

from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from core.models import (
    Instrument,
    MicrostructureState,
    Position,
    Signal,
    SignalAction,
)
from strategy.base import BaseStrategy


class MicrostructureFlowConfig(BaseModel):
    """Parameters for OBI + CVD divergence + liquidation-cascade exhaustion strategy."""

    strategy_id: str = "microstructure_flow"
    timeframe: str = "1m"
    obi_entry_threshold: float = Field(default=0.35, gt=0.0, le=1.0)
    obi_exit_threshold: float = Field(default=0.10, ge=0.0, le=1.0)
    cvd_divergence_lookback: int = Field(default=10, ge=3)
    max_entry_toxicity: float = Field(default=0.80, gt=0.0, le=1.0)
    liquidation_exhaustion_min_vol: float = Field(default=5.0, ge=0.0)
    atr_period: int = Field(default=14, ge=2)
    atr_stop_multiplier: float = Field(default=1.5, gt=0.1)
    atr_tp_multiplier: float = Field(default=2.5, gt=0.1)
    target_risk_pct: float | None = None


class MicrostructureFlowStrategy(BaseStrategy):
    """Combines multi-level OBI, rolling CVD divergence, and liquidation-cascade exhaustion."""

    def __init__(self, config: MicrostructureFlowConfig | None = None) -> None:
        self._config = config or MicrostructureFlowConfig()
        self._latest_micro: dict[str, MicrostructureState] = {}
        self._cvd_history: dict[str, deque[float]] = {}
        self._price_history: dict[str, deque[float]] = {}

    @property
    def strategy_id(self) -> str:
        return self._config.strategy_id

    @property
    def timeframes(self) -> tuple[str, ...]:
        return (self._config.timeframe,)

    @property
    def lookback_bars(self) -> int:
        return max(self._config.atr_period + 5, self._config.cvd_divergence_lookback + 5)

    def update_microstructure(self, symbol: str, state: MicrostructureState, mark_price: float | None = None) -> None:
        """Ingest real-time ``MicrostructureState`` updates without importing brokers/execution."""
        sym = symbol.upper()
        self._latest_micro[sym] = state
        maxlen = max(self._config.cvd_divergence_lookback * 2, 20)
        cvd_q = self._cvd_history.setdefault(sym, deque(maxlen=maxlen))
        cvd_q.append(state.cvd)
        if mark_price is not None and mark_price > 0:
            px_q = self._price_history.setdefault(sym, deque(maxlen=maxlen))
            px_q.append(float(mark_price))

    @staticmethod
    def _compute_atr(df: pd.DataFrame, period: int) -> float:
        if len(df) < period + 1:
            return 0.0
        high = df["high"].to_numpy(dtype=float)
        low = df["low"].to_numpy(dtype=float)
        close = df["close"].to_numpy(dtype=float)
        prev = np.roll(close, 1)
        prev[0] = close[0]
        tr = np.maximum(high - low, np.maximum(np.abs(high - prev), np.abs(low - prev)))
        val = float(pd.Series(tr).rolling(period).mean().iloc[-1])
        return val if np.isfinite(val) and val > 0 else 0.0

    def _detect_cvd_divergence(self, symbol: str) -> str:
        """Return 'BULLISH', 'BEARISH', or 'NONE' based on price vs rolling CVD slope."""
        lb = self._config.cvd_divergence_lookback
        px_q = self._price_history.get(symbol)
        cvd_q = self._cvd_history.get(symbol)
        if not px_q or not cvd_q or len(px_q) < lb or len(cvd_q) < lb:
            return "NONE"
        px_diff = px_q[-1] - px_q[-lb]
        cvd_diff = cvd_q[-1] - cvd_q[-lb]
        if px_diff < 0 and cvd_diff > 0:
            return "BULLISH"
        if px_diff > 0 and cvd_diff < 0:
            return "BEARISH"
        return "NONE"

    def on_microstructure(
        self,
        instrument: Instrument,
        state: MicrostructureState,
        bars_by_tf: dict[str, pd.DataFrame],
        current_position: Position | None = None,
    ) -> Signal | None:
        df = bars_by_tf.get(self._config.timeframe)
        mark = float(df["close"].iloc[-1]) if df is not None and not df.empty else None
        self.update_microstructure(instrument.symbol, state, mark_price=mark)
        return self.on_bars(instrument, bars_by_tf, current_position)

    def on_bars(
        self,
        instrument: Instrument,
        bars_by_tf: dict[str, pd.DataFrame],
        current_position: Position | None = None,
    ) -> Signal | None:
        sym = instrument.symbol.upper()
        state = self._latest_micro.get(sym)
        if state is None or state.is_feed_stale:
            return None

        df = bars_by_tf.get(self._config.timeframe)
        if df is None or len(df) < self._config.atr_period + 2:
            return None

        close = float(df["close"].iloc[-1])
        ts = state.timestamp_utc
        atr = self._compute_atr(df, self._config.atr_period)
        if atr <= 0:
            return None

        pos_qty = current_position.quantity if current_position is not None else 0.0
        cfg = self._config

        # Exit management: flatten if OBI flips sharply against open position
        if pos_qty > 0 and state.obi <= -cfg.obi_exit_threshold:
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.FLAT,
                timestamp=ts,
                entry_price=close,
                metadata={"reason": "obi_flip_exit_long", "obi": state.obi},
            )
        if pos_qty < 0 and state.obi >= cfg.obi_exit_threshold:
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.FLAT,
                timestamp=ts,
                entry_price=close,
                metadata={"reason": "obi_flip_exit_short", "obi": state.obi},
            )

        if pos_qty != 0.0:
            return None

        # Stand aside during active high-toxicity cascades
        if state.toxicity_score >= cfg.max_entry_toxicity:
            return None

        div = self._detect_cvd_divergence(sym)
        liq_bull_exhaustion = (
            state.liquidation_imbalance <= -cfg.liquidation_exhaustion_min_vol
            and state.obi >= cfg.obi_entry_threshold
        )
        liq_bear_exhaustion = (
            state.liquidation_imbalance >= cfg.liquidation_exhaustion_min_vol
            and state.obi <= -cfg.obi_entry_threshold
        )

        # LONG entry: strong positive OBI confirmed by positive CVD, bullish divergence, or sell-liq exhaustion
        if state.obi >= cfg.obi_entry_threshold and (state.cvd > 0 or div == "BULLISH" or liq_bull_exhaustion):
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.LONG,
                timestamp=ts,
                target_risk_pct=cfg.target_risk_pct,
                entry_price=close,
                stop_loss_price=max(1e-8, close - atr * cfg.atr_stop_multiplier),
                take_profit=close + atr * cfg.atr_tp_multiplier,
                metadata={
                    "obi": state.obi,
                    "cvd": state.cvd,
                    "divergence": div,
                    "liq_exhaustion": liq_bull_exhaustion,
                    "toxicity": state.toxicity_score,
                },
            )

        # SHORT entry: strong negative OBI confirmed by negative CVD, bearish divergence, or buy-liq exhaustion
        if state.obi <= -cfg.obi_entry_threshold and (state.cvd < 0 or div == "BEARISH" or liq_bear_exhaustion):
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.SHORT,
                timestamp=ts,
                target_risk_pct=cfg.target_risk_pct,
                entry_price=close,
                stop_loss_price=close + atr * cfg.atr_stop_multiplier,
                take_profit=max(1e-8, close - atr * cfg.atr_tp_multiplier),
                metadata={
                    "obi": state.obi,
                    "cvd": state.cvd,
                    "divergence": div,
                    "liq_exhaustion": liq_bear_exhaustion,
                    "toxicity": state.toxicity_score,
                },
            )

        return None
