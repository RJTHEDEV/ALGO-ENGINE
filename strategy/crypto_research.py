"""Eight additional quantitative crypto perpetual strategies for comparative research & live trading."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from core.models import Instrument, Position, Signal, SignalAction
from strategy.base import BaseStrategy
from strategy.crypto_algos import _fast_std_df, _resample_ohlcv, compute_atr_series


# ---------------------------------------------------------------------------
# Causal Indicator Helpers
# ---------------------------------------------------------------------------


def _ema(arr: np.ndarray, span: int) -> np.ndarray:
    return pd.Series(arr).ewm(span=span, adjust=False).mean().to_numpy(dtype=float)


def _wma(arr: np.ndarray, period: int) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan, dtype=float)
    if n < period:
        return out
    weights = np.arange(1, period + 1, dtype=float)
    w_sum = weights.sum()
    for i in range(period - 1, n):
        out[i] = float(np.dot(arr[i - period + 1 : i + 1], weights) / w_sum)
    # Backfill initial NaNs with first valid value for downstream stability
    first_valid = out[period - 1]
    out[: period - 1] = first_valid
    return out


def compute_hma(close: np.ndarray, period: int) -> np.ndarray:
    """Hull Moving Average: WMA(2*WMA(n/2) - WMA(n), sqrt(n))."""
    half = max(2, period // 2)
    sqrt_n = max(2, int(round(np.sqrt(period))))
    raw = 2.0 * _wma(close, half) - _wma(close, period)
    return _wma(raw, sqrt_n)


def compute_kama_and_er(
    close: np.ndarray,
    er_period: int = 10,
    fast_period: int = 2,
    slow_period: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Kaufman Adaptive Moving Average (KAMA) and Efficiency Ratio (ER)."""
    n = len(close)
    kama = np.copy(close)
    er = np.zeros(n, dtype=float)
    fast_sc = 2.0 / (fast_period + 1.0)
    slow_sc = 2.0 / (slow_period + 1.0)

    for i in range(er_period, n):
        change = abs(close[i] - close[i - er_period])
        volatility = float(np.sum(np.abs(np.diff(close[i - er_period : i + 1]))))
        er[i] = change / volatility if volatility > 1e-12 else 0.0
        sc = (er[i] * (fast_sc - slow_sc) + slow_sc) ** 2
        kama[i] = kama[i - 1] + sc * (close[i] - kama[i - 1])
    return kama, er


def _htf_ema_bias(ltf: pd.DataFrame, bars_by_tf: dict[str, pd.DataFrame], trend_tf: str, fast: int = 10, slow: int = 30) -> int:
    """Return +1 (bullish), -1 (bearish), or 0 (insufficient HTF data)."""
    htf = (
        _fast_std_df(bars_by_tf[trend_tf])
        if trend_tf in bars_by_tf and not bars_by_tf[trend_tf].empty
        else _resample_ohlcv(ltf, trend_tf)
    )
    if len(htf) < max(20, fast + 5):
        return 0
    c = htf["close"].to_numpy(dtype=float)
    ef = _ema(c, fast)[-1]
    es = _ema(c, slow)[-1]
    return 1 if ef > es else (-1 if ef < es else 0)


# ---------------------------------------------------------------------------
# 1. Keltner Squeeze & Momentum Breakout
# ---------------------------------------------------------------------------


class KeltnerSqueezeConfig(BaseModel):
    strategy_id: str = "keltner_squeeze"
    entry_timeframe: str = "1h"
    trend_timeframe: str = "4h"
    period: int = Field(default=20, ge=5)
    bb_std: float = Field(default=2.0, gt=0.5)
    kc_mult: float = Field(default=1.5, gt=0.5)
    atr_stop_multiplier: float = Field(default=2.0, gt=0.0)
    atr_tp_multiplier: float = Field(default=3.0, gt=0.0)


class KeltnerSqueezeStrategy(BaseStrategy):
    """Enters on volatility expansion when BB exits Keltner Channel squeeze aligned with 4h trend."""

    def __init__(self, config: KeltnerSqueezeConfig | None = None) -> None:
        self._config = config or KeltnerSqueezeConfig()

    @property
    def strategy_id(self) -> str:
        return self._config.strategy_id

    @property
    def timeframes(self) -> tuple[str, ...]:
        return (self._config.entry_timeframe, self._config.trend_timeframe)

    @property
    def lookback_bars(self) -> int:
        return 128

    def on_bars(self, instrument: Instrument, bars_by_tf: dict[str, pd.DataFrame], current_position: Position | None = None) -> Signal | None:
        cfg = self._config
        if cfg.entry_timeframe not in bars_by_tf:
            return None
        ltf = _fast_std_df(bars_by_tf[cfg.entry_timeframe])
        if len(ltf) < cfg.period + 5:
            return None
        bias = _htf_ema_bias(ltf, bars_by_tf, cfg.trend_timeframe)
        if bias == 0:
            return None

        close = ltf["close"].to_numpy(dtype=float)
        atr = compute_atr_series(ltf, cfg.period)
        sma = pd.Series(close).rolling(cfg.period).mean().to_numpy(dtype=float)
        std = pd.Series(close).rolling(cfg.period).std(ddof=0).to_numpy(dtype=float)

        bb_upper = sma + cfg.bb_std * std
        bb_lower = sma - cfg.bb_std * std
        kc_upper = sma + cfg.kc_mult * atr
        kc_lower = sma - cfg.kc_mult * atr

        squeeze_prev = bool(bb_upper[-2] < kc_upper[-2] and bb_lower[-2] > kc_lower[-2])
        squeeze_prev2 = bool(bb_upper[-3] < kc_upper[-3] and bb_lower[-3] > kc_lower[-3])
        released = bool(bb_upper[-1] >= kc_upper[-1] or bb_lower[-1] <= kc_lower[-1])
        mom = float(close[-1] - sma[-1])

        ts = ltf["timestamp"].iloc[-1].to_pydatetime()
        c_now = float(close[-1])
        atr_now = float(atr[-1])
        pos_qty = current_position.quantity if current_position is not None else 0.0

        if pos_qty > 0 and (mom < 0 or bias < 0):
            return Signal(strategy_id=self.strategy_id, instrument=instrument, action=SignalAction.FLAT, timestamp=ts, entry_price=c_now)
        if pos_qty < 0 and (mom > 0 or bias > 0):
            return Signal(strategy_id=self.strategy_id, instrument=instrument, action=SignalAction.FLAT, timestamp=ts, entry_price=c_now)
        if pos_qty != 0.0:
            return None

        if (squeeze_prev or squeeze_prev2) and released:
            if bias > 0 and mom > 0:
                return Signal(
                    strategy_id=self.strategy_id,
                    instrument=instrument,
                    action=SignalAction.LONG,
                    timestamp=ts,
                    entry_price=c_now,
                    stop_loss_price=max(1e-8, c_now - atr_now * cfg.atr_stop_multiplier),
                    take_profit=c_now + atr_now * cfg.atr_tp_multiplier,
                )
            if bias < 0 and mom < 0:
                return Signal(
                    strategy_id=self.strategy_id,
                    instrument=instrument,
                    action=SignalAction.SHORT,
                    timestamp=ts,
                    entry_price=c_now,
                    stop_loss_price=c_now + atr_now * cfg.atr_stop_multiplier,
                    take_profit=max(1e-8, c_now - atr_now * cfg.atr_tp_multiplier),
                )
        return None


# ---------------------------------------------------------------------------
# 2. KAMA + Hull Moving Average (HMA) Ribbon
# ---------------------------------------------------------------------------


class KAMAHullRibbonConfig(BaseModel):
    strategy_id: str = "kama_hull_ribbon"
    entry_timeframe: str = "1h"
    trend_timeframe: str = "4h"
    kama_er_period: int = Field(default=10, ge=3)
    min_er: float = Field(default=0.25, ge=0.0, le=1.0)
    hma_fast: int = Field(default=12, ge=4)
    hma_slow: int = Field(default=28, ge=8)
    atr_period: int = Field(default=14, ge=2)
    atr_stop_multiplier: float = Field(default=2.0, gt=0.0)


class KAMAHullRibbonStrategy(BaseStrategy):
    """Noise-adaptive KAMA efficiency filter with low-lag Hull MA crossover triggers."""

    def __init__(self, config: KAMAHullRibbonConfig | None = None) -> None:
        self._config = config or KAMAHullRibbonConfig()

    @property
    def strategy_id(self) -> str:
        return self._config.strategy_id

    @property
    def timeframes(self) -> tuple[str, ...]:
        return (self._config.entry_timeframe, self._config.trend_timeframe)

    @property
    def lookback_bars(self) -> int:
        return 128

    def on_bars(self, instrument: Instrument, bars_by_tf: dict[str, pd.DataFrame], current_position: Position | None = None) -> Signal | None:
        cfg = self._config
        if cfg.entry_timeframe not in bars_by_tf:
            return None
        ltf = _fast_std_df(bars_by_tf[cfg.entry_timeframe])
        if len(ltf) < cfg.hma_slow + 10:
            return None
        bias = _htf_ema_bias(ltf, bars_by_tf, cfg.trend_timeframe)
        if bias == 0:
            return None

        close = ltf["close"].to_numpy(dtype=float)
        kama, er = compute_kama_and_er(close, cfg.kama_er_period)
        hma_f = compute_hma(close, cfg.hma_fast)
        hma_s = compute_hma(close, cfg.hma_slow)
        atr_now = float(compute_atr_series(ltf, cfg.atr_period)[-1])

        ts = ltf["timestamp"].iloc[-1].to_pydatetime()
        c_now = float(close[-1])
        pos_qty = current_position.quantity if current_position is not None else 0.0

        if pos_qty > 0 and (hma_f[-1] < hma_s[-1] or bias < 0):
            return Signal(strategy_id=self.strategy_id, instrument=instrument, action=SignalAction.FLAT, timestamp=ts, entry_price=c_now)
        if pos_qty < 0 and (hma_f[-1] > hma_s[-1] or bias > 0):
            return Signal(strategy_id=self.strategy_id, instrument=instrument, action=SignalAction.FLAT, timestamp=ts, entry_price=c_now)
        if pos_qty != 0.0 or er[-1] < cfg.min_er:
            return None

        kama_slope = kama[-1] - kama[-2]
        if bias > 0 and kama_slope > 0 and hma_f[-2] <= hma_s[-2] and hma_f[-1] > hma_s[-1]:
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.LONG,
                timestamp=ts,
                entry_price=c_now,
                stop_loss_price=max(1e-8, c_now - atr_now * cfg.atr_stop_multiplier),
            )
        if bias < 0 and kama_slope < 0 and hma_f[-2] >= hma_s[-2] and hma_f[-1] < hma_s[-1]:
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.SHORT,
                timestamp=ts,
                entry_price=c_now,
                stop_loss_price=c_now + atr_now * cfg.atr_stop_multiplier,
            )
        return None


# ---------------------------------------------------------------------------
# 3. Ichimoku Cloud + Rolling VWAP Confluence
# ---------------------------------------------------------------------------


class IchimokuVWAPConfig(BaseModel):
    strategy_id: str = "ichimoku_vwap"
    entry_timeframe: str = "1h"
    trend_timeframe: str = "4h"
    tenkan: int = Field(default=9, ge=3)
    kijun: int = Field(default=26, ge=10)
    senkou_b: int = Field(default=52, ge=20)
    vwap_window: int = Field(default=24, ge=5)
    atr_period: int = Field(default=14, ge=2)
    atr_stop_multiplier: float = Field(default=2.0, gt=0.0)
    atr_tp_multiplier: float = Field(default=3.0, gt=0.0)


class IchimokuVWAPStrategy(BaseStrategy):
    """Ichimoku Cloud breakout + Tenkan/Kijun alignment confirmed by rolling 24h VWAP."""

    def __init__(self, config: IchimokuVWAPConfig | None = None) -> None:
        self._config = config or IchimokuVWAPConfig()

    @property
    def strategy_id(self) -> str:
        return self._config.strategy_id

    @property
    def timeframes(self) -> tuple[str, ...]:
        return (self._config.entry_timeframe, self._config.trend_timeframe)

    @property
    def lookback_bars(self) -> int:
        return 128

    def on_bars(self, instrument: Instrument, bars_by_tf: dict[str, pd.DataFrame], current_position: Position | None = None) -> Signal | None:
        cfg = self._config
        if cfg.entry_timeframe not in bars_by_tf:
            return None
        ltf = _fast_std_df(bars_by_tf[cfg.entry_timeframe])
        if len(ltf) < cfg.senkou_b + 5:
            return None

        high = ltf["high"].to_numpy(dtype=float)
        low = ltf["low"].to_numpy(dtype=float)
        close = ltf["close"].to_numpy(dtype=float)
        vol = ltf["volume"].to_numpy(dtype=float)

        tenkan_now = 0.5 * (np.max(high[-cfg.tenkan :]) + np.min(low[-cfg.tenkan :]))
        kijun_now = 0.5 * (np.max(high[-cfg.kijun :]) + np.min(low[-cfg.kijun :]))
        tenkan_prev = 0.5 * (np.max(high[-cfg.tenkan - 1 : -1]) + np.min(low[-cfg.tenkan - 1 : -1]))
        kijun_prev = 0.5 * (np.max(high[-cfg.kijun - 1 : -1]) + np.min(low[-cfg.kijun - 1 : -1]))

        senkou_a = 0.5 * (tenkan_now + kijun_now)
        senkou_b = 0.5 * (np.max(high[-cfg.senkou_b :]) + np.min(low[-cfg.senkou_b :]))
        cloud_top = max(senkou_a, senkou_b)
        cloud_bot = min(senkou_a, senkou_b)

        tp_arr = (high[-cfg.vwap_window :] + low[-cfg.vwap_window :] + close[-cfg.vwap_window :]) / 3.0
        v_arr = vol[-cfg.vwap_window :]
        v_sum = float(np.sum(v_arr))
        vwap = float(np.dot(tp_arr, v_arr) / v_sum) if v_sum > 0 else float(close[-1])

        atr_now = float(compute_atr_series(ltf, cfg.atr_period)[-1])
        c_now = float(close[-1])
        ts = ltf["timestamp"].iloc[-1].to_pydatetime()
        pos_qty = current_position.quantity if current_position is not None else 0.0

        if pos_qty > 0 and c_now < kijun_now:
            return Signal(strategy_id=self.strategy_id, instrument=instrument, action=SignalAction.FLAT, timestamp=ts, entry_price=c_now)
        if pos_qty < 0 and c_now > kijun_now:
            return Signal(strategy_id=self.strategy_id, instrument=instrument, action=SignalAction.FLAT, timestamp=ts, entry_price=c_now)
        if pos_qty != 0.0:
            return None

        if c_now > cloud_top and c_now > vwap and tenkan_prev <= kijun_prev and tenkan_now > kijun_now:
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.LONG,
                timestamp=ts,
                entry_price=c_now,
                stop_loss_price=max(1e-8, min(kijun_now, c_now - atr_now * cfg.atr_stop_multiplier)),
                take_profit=c_now + atr_now * cfg.atr_tp_multiplier,
            )
        if c_now < cloud_bot and c_now < vwap and tenkan_prev >= kijun_prev and tenkan_now < kijun_now:
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.SHORT,
                timestamp=ts,
                entry_price=c_now,
                stop_loss_price=max(kijun_now, c_now + atr_now * cfg.atr_stop_multiplier),
                take_profit=max(1e-8, c_now - atr_now * cfg.atr_tp_multiplier),
            )
        return None


# ---------------------------------------------------------------------------
# 4. Multi-Timeframe MACD Histogram + Volume Momentum
# ---------------------------------------------------------------------------


class MACDMomentumConfig(BaseModel):
    strategy_id: str = "macd_momentum"
    entry_timeframe: str = "1h"
    trend_timeframe: str = "4h"
    fast: int = Field(default=12, ge=3)
    slow: int = Field(default=26, ge=6)
    signal: int = Field(default=9, ge=2)
    vol_mult: float = Field(default=1.2, ge=0.0)
    atr_period: int = Field(default=14, ge=2)
    atr_stop_multiplier: float = Field(default=2.0, gt=0.0)
    atr_tp_multiplier: float = Field(default=3.0, gt=0.0)


class MACDMomentumStrategy(BaseStrategy):
    """4h trend bias + 1h MACD histogram zero-line cross confirmed by above-average volume."""

    def __init__(self, config: MACDMomentumConfig | None = None) -> None:
        self._config = config or MACDMomentumConfig()

    @property
    def strategy_id(self) -> str:
        return self._config.strategy_id

    @property
    def timeframes(self) -> tuple[str, ...]:
        return (self._config.entry_timeframe, self._config.trend_timeframe)

    @property
    def lookback_bars(self) -> int:
        return 128

    def on_bars(self, instrument: Instrument, bars_by_tf: dict[str, pd.DataFrame], current_position: Position | None = None) -> Signal | None:
        cfg = self._config
        if cfg.entry_timeframe not in bars_by_tf:
            return None
        ltf = _fast_std_df(bars_by_tf[cfg.entry_timeframe])
        if len(ltf) < cfg.slow + cfg.signal + 3:
            return None
        bias = _htf_ema_bias(ltf, bars_by_tf, cfg.trend_timeframe)
        if bias == 0:
            return None

        close = ltf["close"].to_numpy(dtype=float)
        vol = ltf["volume"].to_numpy(dtype=float)
        macd_line = _ema(close, cfg.fast) - _ema(close, cfg.slow)
        sig_line = _ema(macd_line, cfg.signal)
        hist = macd_line - sig_line
        vol_avg = float(np.mean(vol[-21:-1]))
        atr_now = float(compute_atr_series(ltf, cfg.atr_period)[-1])

        c_now = float(close[-1])
        ts = ltf["timestamp"].iloc[-1].to_pydatetime()
        pos_qty = current_position.quantity if current_position is not None else 0.0

        if pos_qty > 0 and (hist[-1] < 0 or bias < 0):
            return Signal(strategy_id=self.strategy_id, instrument=instrument, action=SignalAction.FLAT, timestamp=ts, entry_price=c_now)
        if pos_qty < 0 and (hist[-1] > 0 or bias > 0):
            return Signal(strategy_id=self.strategy_id, instrument=instrument, action=SignalAction.FLAT, timestamp=ts, entry_price=c_now)
        if pos_qty != 0.0 or vol[-1] < vol_avg * cfg.vol_mult:
            return None

        if bias > 0 and hist[-2] <= 0 and hist[-1] > 0:
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.LONG,
                timestamp=ts,
                entry_price=c_now,
                stop_loss_price=max(1e-8, c_now - atr_now * cfg.atr_stop_multiplier),
                take_profit=c_now + atr_now * cfg.atr_tp_multiplier,
            )
        if bias < 0 and hist[-2] >= 0 and hist[-1] < 0:
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.SHORT,
                timestamp=ts,
                entry_price=c_now,
                stop_loss_price=c_now + atr_now * cfg.atr_stop_multiplier,
                take_profit=max(1e-8, c_now - atr_now * cfg.atr_tp_multiplier),
            )
        return None


# ---------------------------------------------------------------------------
# 5. Institutional Volume-Surge Range Breakout
# ---------------------------------------------------------------------------


class VolumeBreakoutConfig(BaseModel):
    strategy_id: str = "volume_breakout"
    entry_timeframe: str = "1h"
    trend_timeframe: str = "4h"
    breakout_lookback: int = Field(default=20, ge=5)
    exit_lookback: int = Field(default=10, ge=3)
    vol_surge_mult: float = Field(default=1.6, ge=1.0)
    atr_period: int = Field(default=14, ge=2)
    atr_stop_multiplier: float = Field(default=2.0, gt=0.0)
    atr_tp_multiplier: float = Field(default=3.0, gt=0.0)


class VolumeBreakoutStrategy(BaseStrategy):
    """4h trend + 1h Donchian breakout requiring a >=1.6x volume surge to filter fakeouts."""

    def __init__(self, config: VolumeBreakoutConfig | None = None) -> None:
        self._config = config or VolumeBreakoutConfig()

    @property
    def strategy_id(self) -> str:
        return self._config.strategy_id

    @property
    def timeframes(self) -> tuple[str, ...]:
        return (self._config.entry_timeframe, self._config.trend_timeframe)

    @property
    def lookback_bars(self) -> int:
        return 128

    def on_bars(self, instrument: Instrument, bars_by_tf: dict[str, pd.DataFrame], current_position: Position | None = None) -> Signal | None:
        cfg = self._config
        if cfg.entry_timeframe not in bars_by_tf:
            return None
        ltf = _fast_std_df(bars_by_tf[cfg.entry_timeframe])
        if len(ltf) < cfg.breakout_lookback + 3:
            return None
        bias = _htf_ema_bias(ltf, bars_by_tf, cfg.trend_timeframe)
        if bias == 0:
            return None

        high = ltf["high"].to_numpy(dtype=float)
        low = ltf["low"].to_numpy(dtype=float)
        close = ltf["close"].to_numpy(dtype=float)
        vol = ltf["volume"].to_numpy(dtype=float)

        prior_high = float(np.max(high[-cfg.breakout_lookback - 1 : -1]))
        prior_low = float(np.min(low[-cfg.breakout_lookback - 1 : -1]))
        exit_high = float(np.max(high[-cfg.exit_lookback - 1 : -1]))
        exit_low = float(np.min(low[-cfg.exit_lookback - 1 : -1]))
        vol_avg = float(np.mean(vol[-cfg.breakout_lookback - 1 : -1]))
        atr_now = float(compute_atr_series(ltf, cfg.atr_period)[-1])

        c_now = float(close[-1])
        ts = ltf["timestamp"].iloc[-1].to_pydatetime()
        pos_qty = current_position.quantity if current_position is not None else 0.0

        if pos_qty > 0 and (c_now < exit_low or bias < 0):
            return Signal(strategy_id=self.strategy_id, instrument=instrument, action=SignalAction.FLAT, timestamp=ts, entry_price=c_now)
        if pos_qty < 0 and (c_now > exit_high or bias > 0):
            return Signal(strategy_id=self.strategy_id, instrument=instrument, action=SignalAction.FLAT, timestamp=ts, entry_price=c_now)
        if pos_qty != 0.0 or vol[-1] < vol_avg * cfg.vol_surge_mult:
            return None

        if bias > 0 and c_now > prior_high:
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.LONG,
                timestamp=ts,
                entry_price=c_now,
                stop_loss_price=max(1e-8, c_now - atr_now * cfg.atr_stop_multiplier),
                take_profit=c_now + atr_now * cfg.atr_tp_multiplier,
            )
        if bias < 0 and c_now < prior_low:
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.SHORT,
                timestamp=ts,
                entry_price=c_now,
                stop_loss_price=c_now + atr_now * cfg.atr_stop_multiplier,
                take_profit=max(1e-8, c_now - atr_now * cfg.atr_tp_multiplier),
            )
        return None


# ---------------------------------------------------------------------------
# 6. Chandelier Exit Volatility Breakout
# ---------------------------------------------------------------------------


class ChandelierTrendConfig(BaseModel):
    strategy_id: str = "chandelier_trend"
    entry_timeframe: str = "1h"
    trend_timeframe: str = "4h"
    ema_period: int = Field(default=20, ge=5)
    atr_period: int = Field(default=22, ge=5)
    entry_atr_mult: float = Field(default=1.5, gt=0.2)
    chandelier_mult: float = Field(default=3.0, gt=0.5)


class ChandelierTrendStrategy(BaseStrategy):
    """4h trend + 1h Keltner/ATR channel breakout trailed by Chuck LeBeau's Chandelier Exit."""

    def __init__(self, config: ChandelierTrendConfig | None = None) -> None:
        self._config = config or ChandelierTrendConfig()

    @property
    def strategy_id(self) -> str:
        return self._config.strategy_id

    @property
    def timeframes(self) -> tuple[str, ...]:
        return (self._config.entry_timeframe, self._config.trend_timeframe)

    @property
    def lookback_bars(self) -> int:
        return 128

    def on_bars(self, instrument: Instrument, bars_by_tf: dict[str, pd.DataFrame], current_position: Position | None = None) -> Signal | None:
        cfg = self._config
        if cfg.entry_timeframe not in bars_by_tf:
            return None
        ltf = _fast_std_df(bars_by_tf[cfg.entry_timeframe])
        if len(ltf) < max(cfg.ema_period, cfg.atr_period) + 3:
            return None
        bias = _htf_ema_bias(ltf, bars_by_tf, cfg.trend_timeframe)
        if bias == 0:
            return None

        high = ltf["high"].to_numpy(dtype=float)
        low = ltf["low"].to_numpy(dtype=float)
        close = ltf["close"].to_numpy(dtype=float)
        ema_val = float(_ema(close, cfg.ema_period)[-1])
        atr_now = float(compute_atr_series(ltf, cfg.atr_period)[-1])

        chand_long_stop = float(np.max(high[-cfg.atr_period :])) - cfg.chandelier_mult * atr_now
        chand_short_stop = float(np.min(low[-cfg.atr_period :])) + cfg.chandelier_mult * atr_now

        c_now = float(close[-1])
        ts = ltf["timestamp"].iloc[-1].to_pydatetime()
        pos_qty = current_position.quantity if current_position is not None else 0.0

        if pos_qty > 0 and (c_now < chand_long_stop or bias < 0):
            return Signal(strategy_id=self.strategy_id, instrument=instrument, action=SignalAction.FLAT, timestamp=ts, entry_price=c_now)
        if pos_qty < 0 and (c_now > chand_short_stop or bias > 0):
            return Signal(strategy_id=self.strategy_id, instrument=instrument, action=SignalAction.FLAT, timestamp=ts, entry_price=c_now)
        if pos_qty != 0.0:
            return None

        if bias > 0 and c_now > ema_val + cfg.entry_atr_mult * atr_now and c_now > chand_long_stop:
            safe_sl = min(chand_long_stop, c_now - 1.5 * atr_now)
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.LONG,
                timestamp=ts,
                entry_price=c_now,
                stop_loss_price=max(1e-8, safe_sl),
                metadata={"atr": round(atr_now, 6), "chandelier_stop": round(chand_long_stop, 6)},
            )
        if bias < 0 and c_now < ema_val - cfg.entry_atr_mult * atr_now and c_now < chand_short_stop:
            safe_sl = max(chand_short_stop, c_now + 1.5 * atr_now)
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.SHORT,
                timestamp=ts,
                entry_price=c_now,
                stop_loss_price=safe_sl,
                metadata={"atr": round(atr_now, 6), "chandelier_stop": round(chand_short_stop, 6)},
            )
        return None


# ---------------------------------------------------------------------------
# 7. Triple EMA Fan Alignment (8 / 21 / 55)
# ---------------------------------------------------------------------------


class TripleEMAConfig(BaseModel):
    strategy_id: str = "triple_ema_fan"
    entry_timeframe: str = "1h"
    trend_timeframe: str = "4h"
    fast: int = Field(default=8, ge=2)
    mid: int = Field(default=21, ge=5)
    slow: int = Field(default=55, ge=10)
    atr_period: int = Field(default=14, ge=2)
    atr_stop_multiplier: float = Field(default=2.0, gt=0.0)


class TripleEMAStrategy(BaseStrategy):
    """Multi-horizon 8/21/55 EMA fan alignment gated by 4h trend bias."""

    def __init__(self, config: TripleEMAConfig | None = None) -> None:
        self._config = config or TripleEMAConfig()

    @property
    def strategy_id(self) -> str:
        return self._config.strategy_id

    @property
    def timeframes(self) -> tuple[str, ...]:
        return (self._config.entry_timeframe, self._config.trend_timeframe)

    @property
    def lookback_bars(self) -> int:
        return 128

    def on_bars(self, instrument: Instrument, bars_by_tf: dict[str, pd.DataFrame], current_position: Position | None = None) -> Signal | None:
        cfg = self._config
        if cfg.entry_timeframe not in bars_by_tf:
            return None
        ltf = _fast_std_df(bars_by_tf[cfg.entry_timeframe])
        if len(ltf) < cfg.slow + 3:
            return None
        bias = _htf_ema_bias(ltf, bars_by_tf, cfg.trend_timeframe)
        if bias == 0:
            return None

        close = ltf["close"].to_numpy(dtype=float)
        ef = _ema(close, cfg.fast)
        em = _ema(close, cfg.mid)
        es = _ema(close, cfg.slow)
        atr_now = float(compute_atr_series(ltf, cfg.atr_period)[-1])

        c_now = float(close[-1])
        ts = ltf["timestamp"].iloc[-1].to_pydatetime()
        pos_qty = current_position.quantity if current_position is not None else 0.0

        if pos_qty > 0 and (ef[-1] < em[-1] or bias < 0):
            return Signal(strategy_id=self.strategy_id, instrument=instrument, action=SignalAction.FLAT, timestamp=ts, entry_price=c_now)
        if pos_qty < 0 and (ef[-1] > em[-1] or bias > 0):
            return Signal(strategy_id=self.strategy_id, instrument=instrument, action=SignalAction.FLAT, timestamp=ts, entry_price=c_now)
        if pos_qty != 0.0:
            return None

        aligned_bull_now = ef[-1] > em[-1] > es[-1]
        aligned_bull_prev = ef[-2] > em[-2] > es[-2]
        aligned_bear_now = ef[-1] < em[-1] < es[-1]
        aligned_bear_prev = ef[-2] < em[-2] < es[-2]

        if bias > 0 and aligned_bull_now and not aligned_bull_prev:
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.LONG,
                timestamp=ts,
                entry_price=c_now,
                stop_loss_price=max(1e-8, c_now - atr_now * cfg.atr_stop_multiplier),
            )
        if bias < 0 and aligned_bear_now and not aligned_bear_prev:
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.SHORT,
                timestamp=ts,
                entry_price=c_now,
                stop_loss_price=c_now + atr_now * cfg.atr_stop_multiplier,
            )
        return None


# ---------------------------------------------------------------------------
# 8. Statistical Z-Score Tail-Momentum Expansion
# ---------------------------------------------------------------------------


class ZScoreMomentumConfig(BaseModel):
    strategy_id: str = "zscore_momentum"
    entry_timeframe: str = "1h"
    trend_timeframe: str = "4h"
    window: int = Field(default=24, ge=8)
    entry_z: float = Field(default=2.0, gt=0.5)
    exit_z: float = Field(default=0.0, ge=-1.0)
    atr_period: int = Field(default=14, ge=2)
    atr_stop_multiplier: float = Field(default=2.0, gt=0.0)


class ZScoreMomentumStrategy(BaseStrategy):
    """Captures fat-tailed crypto momentum breakouts when 24h price Z-score exceeds +-2.0 with 4h trend."""

    def __init__(self, config: ZScoreMomentumConfig | None = None) -> None:
        self._config = config or ZScoreMomentumConfig()

    @property
    def strategy_id(self) -> str:
        return self._config.strategy_id

    @property
    def timeframes(self) -> tuple[str, ...]:
        return (self._config.entry_timeframe, self._config.trend_timeframe)

    @property
    def lookback_bars(self) -> int:
        return 128

    def on_bars(self, instrument: Instrument, bars_by_tf: dict[str, pd.DataFrame], current_position: Position | None = None) -> Signal | None:
        cfg = self._config
        if cfg.entry_timeframe not in bars_by_tf:
            return None
        ltf = _fast_std_df(bars_by_tf[cfg.entry_timeframe])
        if len(ltf) < cfg.window + 3:
            return None
        bias = _htf_ema_bias(ltf, bars_by_tf, cfg.trend_timeframe)
        if bias == 0:
            return None

        close = ltf["close"].to_numpy(dtype=float)
        win = close[-cfg.window :]
        mean = float(np.mean(win))
        std = float(np.std(win, ddof=0))
        z = (float(close[-1]) - mean) / std if std > 1e-12 else 0.0
        atr_now = float(compute_atr_series(ltf, cfg.atr_period)[-1])

        c_now = float(close[-1])
        ts = ltf["timestamp"].iloc[-1].to_pydatetime()
        pos_qty = current_position.quantity if current_position is not None else 0.0

        if pos_qty > 0 and (z < cfg.exit_z or bias < 0):
            return Signal(strategy_id=self.strategy_id, instrument=instrument, action=SignalAction.FLAT, timestamp=ts, entry_price=c_now)
        if pos_qty < 0 and (z > -cfg.exit_z or bias > 0):
            return Signal(strategy_id=self.strategy_id, instrument=instrument, action=SignalAction.FLAT, timestamp=ts, entry_price=c_now)
        if pos_qty != 0.0:
            return None

        if bias > 0 and z >= cfg.entry_z:
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.LONG,
                timestamp=ts,
                entry_price=c_now,
                stop_loss_price=max(1e-8, c_now - atr_now * cfg.atr_stop_multiplier),
            )
        if bias < 0 and z <= -cfg.entry_z:
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.SHORT,
                timestamp=ts,
                entry_price=c_now,
                stop_loss_price=c_now + atr_now * cfg.atr_stop_multiplier,
            )
        return None
