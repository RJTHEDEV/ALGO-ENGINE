"""Sample multi-timeframe trend + Donchian breakout strategy."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from core.models import Instrument, Position, Signal, SignalAction, standardize_ohlcv_df
from strategy.base import BaseStrategy

_PANDAS_RESAMPLE_MAP: dict[str, str] = {
    "1m": "1min",
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "1h": "1h",
    "4h": "4h",
    "1d": "1D",
}


class MTFTrendBreakoutConfig(BaseModel):
    """Hyperparameters for the multi-timeframe trend/breakout strategy."""

    strategy_id: str = "mtf_trend_breakout"
    entry_timeframe: str = "15m"
    trend_timeframe: str = "1h"
    trend_ema_fast: int = Field(default=10, ge=2)
    trend_ema_slow: int = Field(default=30, ge=3)
    breakout_lookback: int = Field(default=20, ge=2)
    exit_lookback: int = Field(default=10, ge=2)
    atr_period: int = Field(default=14, ge=2)
    atr_stop_multiplier: float = Field(default=2.0, gt=0.0)
    atr_tp_multiplier: float = Field(default=3.0, gt=0.0)
    allow_short: bool = True


class MTFTrendBreakoutStrategy(BaseStrategy):
    """Multi-timeframe trend-following Donchian breakout strategy."""

    def __init__(self, config: MTFTrendBreakoutConfig | None = None) -> None:
        self._config = config or MTFTrendBreakoutConfig()

    @property
    def strategy_id(self) -> str:
        return self._config.strategy_id

    @property
    def timeframes(self) -> tuple[str, ...]:
        return (self._config.entry_timeframe, self._config.trend_timeframe)

    @property
    def lookback_bars(self) -> int:
        # Ensure enough entry-timeframe bars to resample at least trend_ema_slow+1 HTF bars
        min_ltf = max(self._config.breakout_lookback, self._config.exit_lookback, self._config.atr_period) + 2
        return max(min_ltf, (self._config.trend_ema_slow + 2) * 4)

    @property
    def config(self) -> MTFTrendBreakoutConfig:
        return self._config

    @staticmethod
    def _resample_ohlcv(df: pd.DataFrame, target_tf: str) -> pd.DataFrame:
        rule = _PANDAS_RESAMPLE_MAP.get(target_tf)
        if not rule:
            raise ValueError(f"Unsupported resample timeframe: {target_tf!r}")
        indexed = df.set_index("timestamp")
        resampled = (
            indexed.resample(rule)
            .agg(
                {
                    "open": "first",
                    "high": "max",
                    "low": "min",
                    "close": "last",
                    "volume": "sum",
                }
            )
            .dropna(subset=["open", "high", "low", "close"])
            .reset_index()
        )
        return standardize_ohlcv_df(resampled)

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
        if cfg.entry_timeframe not in bars_by_tf:
            return None

        ltf = standardize_ohlcv_df(bars_by_tf[cfg.entry_timeframe])
        min_ltf = max(cfg.breakout_lookback, cfg.exit_lookback, cfg.atr_period) + 2
        if len(ltf) < min_ltf:
            return None

        if cfg.trend_timeframe in bars_by_tf and not bars_by_tf[cfg.trend_timeframe].empty:
            htf = standardize_ohlcv_df(bars_by_tf[cfg.trend_timeframe])
        else:
            htf = self._resample_ohlcv(ltf, cfg.trend_timeframe)

        if len(htf) < cfg.trend_ema_slow + 1:
            return None

        ema_fast = htf["close"].ewm(span=cfg.trend_ema_fast, adjust=False).mean().iloc[-1]
        ema_slow = htf["close"].ewm(span=cfg.trend_ema_slow, adjust=False).mean().iloc[-1]
        trend_bullish = bool(ema_fast > ema_slow)
        trend_bearish = bool(ema_fast < ema_slow)

        latest = ltf.iloc[-1]
        close = float(latest["close"])
        ts = latest["timestamp"].to_pydatetime()

        prior_breakout_high = float(ltf["high"].iloc[-cfg.breakout_lookback - 1 : -1].max())
        prior_breakout_low = float(ltf["low"].iloc[-cfg.breakout_lookback - 1 : -1].min())
        prior_exit_high = float(ltf["high"].iloc[-cfg.exit_lookback - 1 : -1].max())
        prior_exit_low = float(ltf["low"].iloc[-cfg.exit_lookback - 1 : -1].min())
        atr = self._compute_atr(ltf, cfg.atr_period)

        pos_qty = current_position.quantity if current_position is not None else 0.0

        if pos_qty > 0:
            if close < prior_exit_low or trend_bearish:
                return Signal(
                    strategy_id=self.strategy_id,
                    instrument=instrument,
                    action=SignalAction.EXIT,
                    timestamp=ts,
                    entry_price=close,
                    metadata={"reason": "exit_long_channel_or_trend", "atr": atr},
                )
            return None

        if pos_qty < 0:
            if close > prior_exit_high or trend_bullish:
                return Signal(
                    strategy_id=self.strategy_id,
                    instrument=instrument,
                    action=SignalAction.EXIT,
                    timestamp=ts,
                    entry_price=close,
                    metadata={"reason": "exit_short_channel_or_trend", "atr": atr},
                )
            return None

        if trend_bullish and close > prior_breakout_high:
            stop_loss = max(1e-8, close - atr * cfg.atr_stop_multiplier)
            take_profit = close + atr * cfg.atr_tp_multiplier
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.LONG,
                timestamp=ts,
                entry_price=close,
                stop_loss=stop_loss,
                take_profit=take_profit,
                metadata={
                    "htf_ema_fast": float(ema_fast),
                    "htf_ema_slow": float(ema_slow),
                    "breakout_level": prior_breakout_high,
                    "atr": atr,
                },
            )

        if cfg.allow_short and trend_bearish and close < prior_breakout_low:
            stop_loss = close + atr * cfg.atr_stop_multiplier
            take_profit = max(1e-8, close - atr * cfg.atr_tp_multiplier)
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.SHORT,
                timestamp=ts,
                entry_price=close,
                stop_loss=stop_loss,
                take_profit=take_profit,
                metadata={
                    "htf_ema_fast": float(ema_fast),
                    "htf_ema_slow": float(ema_slow),
                    "breakout_level": prior_breakout_low,
                    "atr": atr,
                },
            )

        return None
