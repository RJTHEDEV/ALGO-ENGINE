"""Quantitative crypto perpetual strategies: Supertrend+ADX, Trend Pullback, BB/RSI Mean Reversion, and ADX Regime-Switching."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from core.models import OHLCV_COLUMNS, Instrument, Position, Signal, SignalAction, standardize_ohlcv_df
from strategy.base import BaseStrategy

_RESAMPLE_MAP: dict[str, str] = {
    "1m": "1min",
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "1h": "1h",
    "4h": "4h",
    "1d": "1D",
}


# ---------------------------------------------------------------------------
# Pure Vectorized Indicator Helpers (Zero Lookahead)
# ---------------------------------------------------------------------------


def _fast_std_df(df: pd.DataFrame) -> pd.DataFrame:
    if tuple(df.columns) == OHLCV_COLUMNS and str(df["timestamp"].dtype) == "datetime64[ns, UTC]":
        return df
    return standardize_ohlcv_df(df)


def _resample_ohlcv(df: pd.DataFrame, target_tf: str, *, drop_incomplete: bool = True) -> pd.DataFrame:
    rule = _RESAMPLE_MAP[target_tf]
    clean_in = _fast_std_df(df)
    out = (
        clean_in.set_index("timestamp")
        .resample(rule)
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna(subset=["open", "high", "low", "close"])
        .reset_index()
    )
    out = standardize_ohlcv_df(out)
    if drop_incomplete and len(out) > 18 and len(clean_in) >= 2:
        src_step = clean_in["timestamp"].iloc[-1] - clean_in["timestamp"].iloc[-2]
        tgt_step = pd.to_timedelta(rule)
        if src_step > pd.Timedelta(0) and tgt_step > src_step:
            last_src_end = clean_in["timestamp"].iloc[-1] + src_step
            last_bin_end = out["timestamp"].iloc[-1] + tgt_step
            if last_src_end < last_bin_end:
                out = out.iloc[:-1].reset_index(drop=True)
    return out


def compute_atr_series(df: pd.DataFrame, period: int = 14) -> np.ndarray:
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    prev_close = np.roll(close, 1)
    prev_close[0] = close[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)))
    return pd.Series(tr).ewm(alpha=1.0 / period, adjust=False).mean().to_numpy(dtype=float)


def compute_rsi_series(close: np.ndarray, period: int = 14) -> np.ndarray:
    delta = np.diff(close, prepend=close[0])
    gains = np.where(delta > 0, delta, 0.0)
    losses = np.where(delta < 0, -delta, 0.0)
    avg_gain = pd.Series(gains).ewm(alpha=1.0 / period, adjust=False).mean().to_numpy(dtype=float)
    avg_loss = pd.Series(losses).ewm(alpha=1.0 / period, adjust=False).mean().to_numpy(dtype=float)
    rs = np.divide(avg_gain, np.where(avg_loss > 1e-12, avg_loss, 1e-12))
    return 100.0 - (100.0 / (1.0 + rs))


def compute_adx_series(df: pd.DataFrame, period: int = 14) -> np.ndarray:
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    up_move = np.diff(high, prepend=high[0])
    down_move = -np.diff(low, prepend=low[0])

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    atr = compute_atr_series(df, period)
    safe_atr = np.where(atr > 1e-12, atr, 1e-12)
    plus_di = 100.0 * pd.Series(plus_dm).ewm(alpha=1.0 / period, adjust=False).mean().to_numpy(dtype=float) / safe_atr
    minus_di = 100.0 * pd.Series(minus_dm).ewm(alpha=1.0 / period, adjust=False).mean().to_numpy(dtype=float) / safe_atr
    denom = np.where((plus_di + minus_di) > 1e-12, plus_di + minus_di, 1e-12)
    dx = 100.0 * np.abs(plus_di - minus_di) / denom
    return pd.Series(dx).ewm(alpha=1.0 / period, adjust=False).mean().to_numpy(dtype=float)


def compute_supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Compute causal Supertrend line and direction (+1 bullish, -1 bearish)."""
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    atr = compute_atr_series(df, period)
    hl2 = (high + low) / 2.0

    basic_upper = hl2 + multiplier * atr
    basic_lower = hl2 - multiplier * atr

    n = len(close)
    final_upper = basic_upper.copy()
    final_lower = basic_lower.copy()
    direction = np.ones(n, dtype=int)
    st_line = np.zeros(n, dtype=float)

    for i in range(1, n):
        if basic_upper[i] < final_upper[i - 1] or close[i - 1] > final_upper[i - 1]:
            final_upper[i] = basic_upper[i]
        else:
            final_upper[i] = final_upper[i - 1]

        if basic_lower[i] > final_lower[i - 1] or close[i - 1] < final_lower[i - 1]:
            final_lower[i] = basic_lower[i]
        else:
            final_lower[i] = final_lower[i - 1]

        if direction[i - 1] == 1:
            if close[i] < final_lower[i]:
                direction[i] = -1
                st_line[i] = final_upper[i]
            else:
                direction[i] = 1
                st_line[i] = final_lower[i]
        else:
            if close[i] > final_upper[i]:
                direction[i] = 1
                st_line[i] = final_lower[i]
            else:
                direction[i] = -1
                st_line[i] = final_upper[i]

    st_line[0] = final_lower[0]
    return st_line, direction


def compute_pair_scanner_snapshot(
    ltf_df: pd.DataFrame,
    htf_df: pd.DataFrame | None = None,
    *,
    live_price: float | None = None,
    in_position_qty: float = 0.0,
    st_period: int = 10,
    st_multiplier: float = 2.5,
    adx_period: int = 14,
    adx_threshold: float = 20.0,
) -> dict[str, float | str] | None:
    """Compute behind-the-scenes Supertrend + 4h ADX readiness state for dashboard & Telegram radar."""
    if ltf_df is None or len(ltf_df) < max(st_period, adx_period) + 5:
        return None
    ltf = _fast_std_df(ltf_df)
    htf = (
        _fast_std_df(htf_df)
        if (htf_df is not None and not htf_df.empty and len(htf_df) >= max(st_period, adx_period) + 3)
        else _resample_ohlcv(ltf, "4h")
    )
    if len(htf) < max(st_period, adx_period) + 3:
        return None

    ltf_st, ltf_dir = compute_supertrend(ltf, st_period, st_multiplier)
    _, htf_dir = compute_supertrend(htf, st_period, st_multiplier)
    htf_adx = float(compute_adx_series(htf, adx_period)[-1])
    ref_px = float(live_price) if (live_price is not None and live_price > 0) else float(ltf["close"].iloc[-1])
    st_val = float(ltf_st[-1])
    flip_pct = abs(ref_px - st_val) / max(ref_px, 1e-12) * 100.0
    htf_trend = "BULL" if int(htf_dir[-1]) == 1 else "BEAR"

    if abs(in_position_qty) > 1e-12:
        state = "IN_LONG" if in_position_qty > 0 else "IN_SHORT"
    elif htf_adx < adx_threshold:
        state = "CHOP"
    elif int(ltf_dir[-1]) != int(htf_dir[-1]):
        # Pulled back against strong 4h trend -> cocked & waiting for 1h Supertrend flip!
        if int(htf_dir[-1]) == 1:
            state = "READY_LONG" if flip_pct <= 2.5 else "WAIT_LONG"
        else:
            state = "READY_SHORT" if flip_pct <= 2.5 else "WAIT_SHORT"
    else:
        state = "MID_TREND"

    return {
        "htf_trend": htf_trend,
        "htf_adx": round(htf_adx, 1),
        "flip_pct": round(flip_pct, 2),
        "scan_state": state,
    }


# ---------------------------------------------------------------------------
# Strategy 1: Supertrend + ADX Regime-Filtered Trend Follower
# ---------------------------------------------------------------------------


class SupertrendADXConfig(BaseModel):
    strategy_id: str = "supertrend_adx"
    entry_timeframe: str = "1h"
    trend_timeframe: str = "4h"
    st_period: int = Field(default=10, ge=3)
    st_multiplier: float = Field(default=3.0, gt=0.5)
    adx_period: int = Field(default=14, ge=3)
    adx_threshold: float = Field(default=25.0, ge=0.0)
    atr_period: int = Field(default=14, ge=2)
    atr_stop_multiplier: float = Field(default=2.0, gt=0.0)
    allow_short: bool = True


class SupertrendADXStrategy(BaseStrategy):
    """4h Supertrend + ADX trend strength filter with 1h Supertrend entries & trailing exits."""

    def __init__(self, config: SupertrendADXConfig | None = None) -> None:
        self._config = config or SupertrendADXConfig()

    @property
    def strategy_id(self) -> str:
        return self._config.strategy_id

    @property
    def timeframes(self) -> tuple[str, ...]:
        return (self._config.entry_timeframe, self._config.trend_timeframe)

    @property
    def lookback_bars(self) -> int:
        return max(self._config.st_period, self._config.adx_period) * 6

    def on_bars(
        self,
        instrument: Instrument,
        bars_by_tf: dict[str, pd.DataFrame],
        current_position: Position | None = None,
    ) -> Signal | None:
        cfg = self._config
        if cfg.entry_timeframe not in bars_by_tf:
            return None

        ltf = _fast_std_df(bars_by_tf[cfg.entry_timeframe])
        if len(ltf) < max(cfg.st_period, cfg.atr_period) + 5:
            return None

        htf = (
            _fast_std_df(bars_by_tf[cfg.trend_timeframe])
            if cfg.trend_timeframe in bars_by_tf and not bars_by_tf[cfg.trend_timeframe].empty
            else _resample_ohlcv(ltf, cfg.trend_timeframe)
        )
        if len(htf) < max(cfg.st_period, cfg.adx_period) + 3:
            return None

        ltf_st, ltf_dir = compute_supertrend(ltf, cfg.st_period, cfg.st_multiplier)
        _, htf_dir = compute_supertrend(htf, cfg.st_period, cfg.st_multiplier)
        htf_adx = compute_adx_series(htf, cfg.adx_period)[-1]
        atr = float(compute_atr_series(ltf, cfg.atr_period)[-1])

        close = float(ltf["close"].iloc[-1])
        ts = ltf["timestamp"].iloc[-1].to_pydatetime()
        pos_qty = current_position.quantity if current_position is not None else 0.0

        # Exit when 1h Supertrend flips against position
        if pos_qty > 0 and (ltf_dir[-1] == -1 or htf_dir[-1] == -1):
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.FLAT,
                timestamp=ts,
                entry_price=close,
                metadata={"reason": "supertrend_flip_exit_long"},
            )
        if pos_qty < 0 and (ltf_dir[-1] == 1 or htf_dir[-1] == 1):
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.FLAT,
                timestamp=ts,
                entry_price=close,
                metadata={"reason": "supertrend_flip_exit_short"},
            )

        if pos_qty != 0.0 or htf_adx < cfg.adx_threshold:
            return None

        # Enter when 1h Supertrend flips into alignment with strong 4h Supertrend
        if htf_dir[-1] == 1 and ltf_dir[-1] == 1 and ltf_dir[-2] == -1:
            stop = max(1e-8, min(float(ltf_st[-1]), close - atr * cfg.atr_stop_multiplier))
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.LONG,
                timestamp=ts,
                entry_price=close,
                stop_loss_price=stop,
                metadata={"htf_adx": float(htf_adx), "atr": atr},
            )

        if cfg.allow_short and htf_dir[-1] == -1 and ltf_dir[-1] == -1 and ltf_dir[-2] == 1:
            stop = max(float(ltf_st[-1]), close + atr * cfg.atr_stop_multiplier)
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.SHORT,
                timestamp=ts,
                entry_price=close,
                stop_loss_price=stop,
                metadata={"htf_adx": float(htf_adx), "atr": atr},
            )

        return None


# ---------------------------------------------------------------------------
# Strategy 2: 4h Trend + 1h EMA Pullback Continuation
# ---------------------------------------------------------------------------


class TrendPullbackConfig(BaseModel):
    strategy_id: str = "trend_pullback"
    entry_timeframe: str = "1h"
    trend_timeframe: str = "4h"
    htf_ema_fast: int = Field(default=10, ge=2)
    htf_ema_slow: int = Field(default=30, ge=3)
    ltf_ema_period: int = Field(default=20, ge=3)
    adx_period: int = Field(default=14, ge=3)
    adx_threshold: float = Field(default=22.0, ge=0.0)
    atr_period: int = Field(default=14, ge=2)
    atr_stop_multiplier: float = Field(default=1.8, gt=0.0)
    atr_tp_multiplier: float = Field(default=3.0, gt=0.0)
    allow_short: bool = True


class TrendPullbackStrategy(BaseStrategy):
    """4h EMA+ADX trend filter with 1h EMA pullback-and-resumption entries and ATR SL/TP."""

    def __init__(self, config: TrendPullbackConfig | None = None) -> None:
        self._config = config or TrendPullbackConfig()

    @property
    def strategy_id(self) -> str:
        return self._config.strategy_id

    @property
    def timeframes(self) -> tuple[str, ...]:
        return (self._config.entry_timeframe, self._config.trend_timeframe)

    @property
    def lookback_bars(self) -> int:
        return max(self._config.ltf_ema_period + 5, (self._config.htf_ema_slow + 2) * 4)

    def on_bars(
        self,
        instrument: Instrument,
        bars_by_tf: dict[str, pd.DataFrame],
        current_position: Position | None = None,
    ) -> Signal | None:
        cfg = self._config
        if cfg.entry_timeframe not in bars_by_tf:
            return None

        ltf = _fast_std_df(bars_by_tf[cfg.entry_timeframe])
        if len(ltf) < max(cfg.ltf_ema_period, cfg.atr_period) + 3:
            return None

        htf = (
            _fast_std_df(bars_by_tf[cfg.trend_timeframe])
            if cfg.trend_timeframe in bars_by_tf and not bars_by_tf[cfg.trend_timeframe].empty
            else _resample_ohlcv(ltf, cfg.trend_timeframe)
        )
        if len(htf) < max(cfg.htf_ema_slow, cfg.adx_period) + 2:
            return None

        htf_fast = float(htf["close"].ewm(span=cfg.htf_ema_fast, adjust=False).mean().iloc[-1])
        htf_slow = float(htf["close"].ewm(span=cfg.htf_ema_slow, adjust=False).mean().iloc[-1])
        htf_adx = float(compute_adx_series(htf, cfg.adx_period)[-1])

        ltf_ema = ltf["close"].ewm(span=cfg.ltf_ema_period, adjust=False).mean().to_numpy(dtype=float)
        closes = ltf["close"].to_numpy(dtype=float)
        atr = float(compute_atr_series(ltf, cfg.atr_period)[-1])
        close = float(closes[-1])
        prev_close = float(closes[-2])
        ts = ltf["timestamp"].iloc[-1].to_pydatetime()

        pos_qty = current_position.quantity if current_position is not None else 0.0
        trend_up = htf_fast > htf_slow
        trend_down = htf_fast < htf_slow

        # Exit if macro 4h trend flips against open position
        if pos_qty > 0 and trend_down:
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.FLAT,
                timestamp=ts,
                entry_price=close,
                metadata={"reason": "htf_trend_flip_exit_long"},
            )
        if pos_qty < 0 and trend_up:
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.FLAT,
                timestamp=ts,
                entry_price=close,
                metadata={"reason": "htf_trend_flip_exit_short"},
            )

        if pos_qty != 0.0 or htf_adx < cfg.adx_threshold:
            return None

        # Pullback below 1h EMA then reclaim above 1h EMA in confirmed 4h uptrend
        if trend_up and prev_close < ltf_ema[-2] and close > ltf_ema[-1]:
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.LONG,
                timestamp=ts,
                entry_price=close,
                stop_loss_price=max(1e-8, close - atr * cfg.atr_stop_multiplier),
                take_profit=close + atr * cfg.atr_tp_multiplier,
                metadata={"htf_adx": htf_adx, "atr": atr},
            )

        # Bounce above 1h EMA then reject below 1h EMA in confirmed 4h downtrend
        if cfg.allow_short and trend_down and prev_close > ltf_ema[-2] and close < ltf_ema[-1]:
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.SHORT,
                timestamp=ts,
                entry_price=close,
                stop_loss_price=close + atr * cfg.atr_stop_multiplier,
                take_profit=max(1e-8, close - atr * cfg.atr_tp_multiplier),
                metadata={"htf_adx": htf_adx, "atr": atr},
            )

        return None


# ---------------------------------------------------------------------------
# Strategy 3: Low-ADX Bollinger Band + RSI Mean Reversion
# ---------------------------------------------------------------------------


class BBMeanReversionConfig(BaseModel):
    strategy_id: str = "bb_mean_reversion"
    entry_timeframe: str = "1h"
    trend_timeframe: str = "4h"
    bb_period: int = Field(default=20, ge=5)
    bb_std: float = Field(default=2.0, gt=0.5)
    rsi_period: int = Field(default=14, ge=2)
    rsi_oversold: float = Field(default=32.0, gt=0.0, lt=50.0)
    rsi_overbought: float = Field(default=68.0, gt=50.0, lt=100.0)
    adx_period: int = Field(default=14, ge=3)
    max_adx: float = Field(default=22.0, gt=0.0)
    atr_period: int = Field(default=14, ge=2)
    atr_stop_multiplier: float = Field(default=1.8, gt=0.0)
    allow_short: bool = True


class BBMeanReversionStrategy(BaseStrategy):
    """Range-regime Bollinger Band + RSI mean reversion gated by low 4h ADX."""

    def __init__(self, config: BBMeanReversionConfig | None = None) -> None:
        self._config = config or BBMeanReversionConfig()

    @property
    def strategy_id(self) -> str:
        return self._config.strategy_id

    @property
    def timeframes(self) -> tuple[str, ...]:
        return (self._config.entry_timeframe, self._config.trend_timeframe)

    @property
    def lookback_bars(self) -> int:
        return max(self._config.bb_period + 5, self._config.adx_period * 5)

    def on_bars(
        self,
        instrument: Instrument,
        bars_by_tf: dict[str, pd.DataFrame],
        current_position: Position | None = None,
    ) -> Signal | None:
        cfg = self._config
        if cfg.entry_timeframe not in bars_by_tf:
            return None

        ltf = _fast_std_df(bars_by_tf[cfg.entry_timeframe])
        if len(ltf) < max(cfg.bb_period, cfg.rsi_period, cfg.atr_period) + 2:
            return None

        htf = (
            _fast_std_df(bars_by_tf[cfg.trend_timeframe])
            if cfg.trend_timeframe in bars_by_tf and not bars_by_tf[cfg.trend_timeframe].empty
            else _resample_ohlcv(ltf, cfg.trend_timeframe)
        )
        if len(htf) < cfg.adx_period + 2:
            return None

        closes = ltf["close"].to_numpy(dtype=float)
        close = float(closes[-1])
        ts = ltf["timestamp"].iloc[-1].to_pydatetime()

        window = closes[-cfg.bb_period :]
        sma = float(np.mean(window))
        std = float(np.std(window, ddof=0))
        upper_bb = sma + cfg.bb_std * std
        lower_bb = sma - cfg.bb_std * std
        rsi = float(compute_rsi_series(closes, cfg.rsi_period)[-1])
        atr = float(compute_atr_series(ltf, cfg.atr_period)[-1])
        htf_adx = float(compute_adx_series(htf, cfg.adx_period)[-1])

        pos_qty = current_position.quantity if current_position is not None else 0.0

        # Take profit at mean reversion to middle band (SMA)
        if pos_qty > 0 and close >= sma:
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.FLAT,
                timestamp=ts,
                entry_price=close,
                metadata={"reason": "bb_mid_mean_reversion_long"},
            )
        if pos_qty < 0 and close <= sma:
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.FLAT,
                timestamp=ts,
                entry_price=close,
                metadata={"reason": "bb_mid_mean_reversion_short"},
            )

        if pos_qty != 0.0 or htf_adx > cfg.max_adx:
            return None

        if close < lower_bb and rsi < cfg.rsi_oversold:
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.LONG,
                timestamp=ts,
                entry_price=close,
                stop_loss_price=max(1e-8, close - atr * cfg.atr_stop_multiplier),
                take_profit=sma,
                metadata={"rsi": rsi, "htf_adx": htf_adx},
            )

        if cfg.allow_short and close > upper_bb and rsi > cfg.rsi_overbought:
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.SHORT,
                timestamp=ts,
                entry_price=close,
                stop_loss_price=close + atr * cfg.atr_stop_multiplier,
                take_profit=sma,
                metadata={"rsi": rsi, "htf_adx": htf_adx},
            )

        return None


# ---------------------------------------------------------------------------
# Strategy 4: ADX Regime-Switching Hybrid (Trend Pullback + Mean Reversion)
# ---------------------------------------------------------------------------


class RegimeSwitchingConfig(BaseModel):
    strategy_id: str = "regime_switching"
    entry_timeframe: str = "1h"
    trend_timeframe: str = "4h"
    trend_adx_min: float = Field(default=24.0, ge=0.0)
    range_adx_max: float = Field(default=20.0, ge=0.0)


class RegimeSwitchingStrategy(BaseStrategy):
    """Synthesizes TrendPullback (4h ADX >= 24) and BBMeanReversion (4h ADX <= 20)."""

    def __init__(self, config: RegimeSwitchingConfig | None = None) -> None:
        self._config = config or RegimeSwitchingConfig()
        self._trend = TrendPullbackStrategy(
            TrendPullbackConfig(
                strategy_id=self._config.strategy_id,
                entry_timeframe=self._config.entry_timeframe,
                trend_timeframe=self._config.trend_timeframe,
                adx_threshold=self._config.trend_adx_min,
            )
        )
        self._range = BBMeanReversionStrategy(
            BBMeanReversionConfig(
                strategy_id=self._config.strategy_id,
                entry_timeframe=self._config.entry_timeframe,
                trend_timeframe=self._config.trend_timeframe,
                max_adx=self._config.range_adx_max,
            )
        )
        self._active_mode: dict[str, str] = {}

    @property
    def strategy_id(self) -> str:
        return self._config.strategy_id

    @property
    def timeframes(self) -> tuple[str, ...]:
        return (self._config.entry_timeframe, self._config.trend_timeframe)

    @property
    def lookback_bars(self) -> int:
        return max(self._trend.lookback_bars, self._range.lookback_bars)

    def on_bars(
        self,
        instrument: Instrument,
        bars_by_tf: dict[str, pd.DataFrame],
        current_position: Position | None = None,
    ) -> Signal | None:
        pos_qty = current_position.quantity if current_position is not None else 0.0
        symbol = instrument.symbol

        # Manage exit using whichever sub-strategy opened the position
        if pos_qty != 0.0:
            mode = self._active_mode.get(symbol, "trend")
            sig = (
                self._trend.on_bars(instrument, bars_by_tf, current_position)
                if mode == "trend"
                else self._range.on_bars(instrument, bars_by_tf, current_position)
            )
            if sig is not None and sig.action in {SignalAction.FLAT, SignalAction.EXIT}:
                self._active_mode.pop(symbol, None)
            return sig

        self._active_mode.pop(symbol, None)
        sig_trend = self._trend.on_bars(instrument, bars_by_tf, current_position)
        if sig_trend is not None:
            self._active_mode[symbol] = "trend"
            return sig_trend

        sig_range = self._range.on_bars(instrument, bars_by_tf, current_position)
        if sig_range is not None:
            self._active_mode[symbol] = "range"
            return sig_range

        return None


# ---------------------------------------------------------------------------
# Strategy 5: Multi-Sleeve Ensemble (SupertrendADX Trend + BB/RSI Range)
# ---------------------------------------------------------------------------


class SupertrendEnsembleConfig(BaseModel):
    strategy_id: str = "supertrend_ensemble"
    entry_timeframe: str = "1h"
    trend_timeframe: str = "4h"
    st_multiplier: float = Field(default=2.5, gt=0.5)
    trend_adx_min: float = Field(default=20.0, ge=0.0)
    range_adx_max: float = Field(default=18.0, ge=0.0)


class SupertrendEnsembleStrategy(BaseStrategy):
    """Multi-sleeve institutional ensemble routing trending regimes to SupertrendADX
    (4h ADX >= 20) and choppy range-bound regimes to BBMeanReversion (4h ADX <= 18).
    """

    def __init__(self, config: SupertrendEnsembleConfig | None = None) -> None:
        self._config = config or SupertrendEnsembleConfig()
        self._trend = SupertrendADXStrategy(
            SupertrendADXConfig(
                strategy_id=self._config.strategy_id,
                entry_timeframe=self._config.entry_timeframe,
                trend_timeframe=self._config.trend_timeframe,
                st_multiplier=self._config.st_multiplier,
                adx_threshold=self._config.trend_adx_min,
            )
        )
        self._range = BBMeanReversionStrategy(
            BBMeanReversionConfig(
                strategy_id=self._config.strategy_id,
                entry_timeframe=self._config.entry_timeframe,
                trend_timeframe=self._config.trend_timeframe,
                max_adx=self._config.range_adx_max,
            )
        )
        self._active_sleeve: dict[str, str] = {}

    @property
    def strategy_id(self) -> str:
        return self._config.strategy_id

    @property
    def timeframes(self) -> tuple[str, ...]:
        return (self._config.entry_timeframe, self._config.trend_timeframe)

    @property
    def lookback_bars(self) -> int:
        return max(self._trend.lookback_bars, self._range.lookback_bars)

    def on_bars(
        self,
        instrument: Instrument,
        bars_by_tf: dict[str, pd.DataFrame],
        current_position: Position | None = None,
    ) -> Signal | None:
        pos_qty = current_position.quantity if current_position is not None else 0.0
        symbol = instrument.symbol

        if pos_qty != 0.0:
            sleeve = self._active_sleeve.get(symbol, "trend")
            sig = (
                self._trend.on_bars(instrument, bars_by_tf, current_position)
                if sleeve == "trend"
                else self._range.on_bars(instrument, bars_by_tf, current_position)
            )
            if sig is not None and sig.action in {SignalAction.FLAT, SignalAction.EXIT}:
                self._active_sleeve.pop(symbol, None)
            return sig

        self._active_sleeve.pop(symbol, None)
        sig_trend = self._trend.on_bars(instrument, bars_by_tf, current_position)
        if sig_trend is not None:
            self._active_sleeve[symbol] = "trend"
            sig_trend.metadata["sleeve"] = "supertrend_trend"
            return sig_trend

        sig_range = self._range.on_bars(instrument, bars_by_tf, current_position)
        if sig_range is not None:
            self._active_sleeve[symbol] = "range"
            sig_range.metadata["sleeve"] = "bb_mean_reversion"
            return sig_range

        return None
