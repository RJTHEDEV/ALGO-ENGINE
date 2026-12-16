"""Starter Donchian channel breakout strategy with ATR trailing stop."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from core.models import OHLCV_COLUMNS, Instrument, Position, Signal, SignalAction, standardize_ohlcv_df
from strategy.base import BaseStrategy


class StarterDonchianATRConfig(BaseModel):
    """Configuration for the Donchian breakout + ATR trailing stop starter strategy."""

    strategy_id: str = "starter_donchian_atr"
    timeframe: str = "1h"
    entry_lookback: int = Field(default=20, ge=2)
    atr_period: int = Field(default=14, ge=2)
    atr_stop_multiplier: float = Field(default=2.0, gt=0.0)
    target_risk_pct: float = Field(default=0.01, gt=0.0, le=0.25)
    allow_short: bool = True


class StarterDonchianATRStrategy(BaseStrategy):
    """Asset-class-agnostic Donchian channel breakout strategy with an ATR trailing stop.

    - **Long Entry (flat)**: Close breaks above the highest high of the prior ``entry_lookback`` bars.
      Emits ``SignalAction.LONG`` with ``target_risk_pct`` and initial ``stop_loss_price = close - ATR * mult``.
    - **Short Entry (flat, if allow_short)**: Close breaks below the lowest low of the prior
      ``entry_lookback`` bars. Emits ``SignalAction.SHORT`` with ``stop_loss_price = close + ATR * mult``.
    - **ATR Trailing Stop (in position)**:
      - Long: ratchets stop upward as ``max(prev_stop, close - ATR * mult)``; emits ``SignalAction.FLAT``
        when ``close <= trailing_stop`` (or ``low <= trailing_stop``).
      - Short: ratchets stop downward as ``min(prev_stop, close + ATR * mult)``; emits ``SignalAction.FLAT``
        when ``close >= trailing_stop`` (or ``high >= trailing_stop``).
    """

    def __init__(self, config: StarterDonchianATRConfig | None = None) -> None:
        self._config = config or StarterDonchianATRConfig()
        self._trailing_stops: dict[str, float] = {}

    @property
    def strategy_id(self) -> str:
        return self._config.strategy_id

    @property
    def timeframes(self) -> tuple[str, ...]:
        return (self._config.timeframe,)

    @property
    def lookback_bars(self) -> int:
        return max(self._config.entry_lookback, self._config.atr_period) + 2

    @property
    def config(self) -> StarterDonchianATRConfig:
        return self._config

    def trailing_stop_for(self, symbol: str) -> float | None:
        """Return the currently tracked ATR trailing stop for ``symbol``, if any."""
        return self._trailing_stops.get(symbol)

    @staticmethod
    def _compute_atr(df: pd.DataFrame, period: int) -> float:
        high = df["high"].to_numpy(dtype=float)
        low = df["low"].to_numpy(dtype=float)
        close = df["close"].to_numpy(dtype=float)
        prev_close = np.roll(close, 1)
        prev_close[0] = close[0]
        tr = np.maximum(
            high - low,
            np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)),
        )
        atr_series = pd.Series(tr).ewm(alpha=1.0 / period, adjust=False).mean()
        return float(atr_series.iloc[-1])

    def on_bars(
        self,
        instrument: Instrument,
        bars_by_tf: dict[str, pd.DataFrame],
        current_position: Position | None = None,
    ) -> Signal | None:
        cfg = self._config
        if cfg.timeframe not in bars_by_tf:
            return None

        raw_df = bars_by_tf[cfg.timeframe]
        if (
            tuple(raw_df.columns) == OHLCV_COLUMNS
            and str(raw_df["timestamp"].dtype) == "datetime64[ns, UTC]"
        ):
            df = raw_df
        else:
            df = standardize_ohlcv_df(raw_df)
        if len(df) < self.lookback_bars:
            return None

        latest = df.iloc[-1]
        ts = latest["timestamp"].to_pydatetime()
        high = float(latest["high"])
        low = float(latest["low"])
        close = float(latest["close"])
        atr = self._compute_atr(df, cfg.atr_period)

        pos_qty = current_position.quantity if current_position is not None else 0.0
        symbol = instrument.symbol

        # Manage open long position with ratcheting ATR trailing stop
        if pos_qty > 0:
            candidate_stop = max(1e-8, close - atr * cfg.atr_stop_multiplier)
            prev_stop = self._trailing_stops.get(symbol)
            trail_stop = max(prev_stop, candidate_stop) if prev_stop is not None else candidate_stop
            self._trailing_stops[symbol] = trail_stop

            if low <= trail_stop or close <= trail_stop:
                self._trailing_stops.pop(symbol, None)
                return Signal(
                    strategy_id=self.strategy_id,
                    instrument=instrument,
                    action=SignalAction.FLAT,
                    timestamp=ts,
                    entry_price=close,
                    stop_loss_price=trail_stop,
                    metadata={"reason": "atr_trailing_stop_long", "atr": atr, "trailing_stop": trail_stop},
                )
            return None

        # Manage open short position with ratcheting ATR trailing stop
        if pos_qty < 0:
            candidate_stop = close + atr * cfg.atr_stop_multiplier
            prev_stop = self._trailing_stops.get(symbol)
            trail_stop = min(prev_stop, candidate_stop) if prev_stop is not None else candidate_stop
            self._trailing_stops[symbol] = trail_stop

            if high >= trail_stop or close >= trail_stop:
                self._trailing_stops.pop(symbol, None)
                return Signal(
                    strategy_id=self.strategy_id,
                    instrument=instrument,
                    action=SignalAction.FLAT,
                    timestamp=ts,
                    entry_price=close,
                    stop_loss_price=trail_stop,
                    metadata={"reason": "atr_trailing_stop_short", "atr": atr, "trailing_stop": trail_stop},
                )
            return None

        # Flat -> reset stale trailing stop and evaluate Donchian breakout
        self._trailing_stops.pop(symbol, None)
        prior_high = float(df["high"].iloc[-cfg.entry_lookback - 1 : -1].max())
        prior_low = float(df["low"].iloc[-cfg.entry_lookback - 1 : -1].min())

        if close > prior_high:
            stop_loss = max(1e-8, close - atr * cfg.atr_stop_multiplier)
            self._trailing_stops[symbol] = stop_loss
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.LONG,
                timestamp=ts,
                target_risk_pct=cfg.target_risk_pct,
                entry_price=close,
                stop_loss_price=stop_loss,
                metadata={"donchian_high": prior_high, "atr": atr},
            )

        if cfg.allow_short and close < prior_low:
            stop_loss = close + atr * cfg.atr_stop_multiplier
            self._trailing_stops[symbol] = stop_loss
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.SHORT,
                timestamp=ts,
                target_risk_pct=cfg.target_risk_pct,
                entry_price=close,
                stop_loss_price=stop_loss,
                metadata={"donchian_low": prior_low, "atr": atr},
            )

        return None
