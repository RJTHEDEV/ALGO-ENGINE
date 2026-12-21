"""Information-Driven Adaptive Dollar-Volume Bars (Revolutionary Step 2 — Lopez de Prado).

Replaces rigid wall-clock sampling with causal Dollar-Volume sampling:
- During institutional breakout surges, cumulative dollar volume crosses the adaptive threshold
  ``theta_t`` in minutes (firing intra-hour bars early before half the move is gone).
- During dead weekend / overnight chop, low-volume hours merge into a single dollar bar until
  real capital actually transacts, eliminating empty-volume indicator whipsaws.

Strictly causal: ``theta_t`` is computed exclusively from *prior* completed dollar turnover EWMA.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
from numba import njit

from core.models import Bar, Instrument, OHLCV_COLUMNS, TradeTick, ensure_utc, standardize_ohlcv_df


@njit(cache=True)
def _jit_aggregate_dollar_bars(
    ts_ns: np.ndarray,
    open_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    close_arr: np.ndarray,
    vol_arr: np.ndarray,
    bucket_mult: float = 1.25,
    ewma_span: int = 168,
    max_merge_bars: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Causally compress low-volume time bars into adaptive dollar-volume bars in native machine code.

    Returns arrays of ``(emit_source_idx, ts_ns, open, high, low, close, volume)`` where each
    emitted bar is stamped with the timestamp of its *closing* constituent bar (zero lookahead).
    """
    n = len(close_arr)
    out_idx = np.empty(n, dtype=np.int64)
    out_ts = np.empty(n, dtype=np.int64)
    out_o = np.empty(n, dtype=np.float64)
    out_h = np.empty(n, dtype=np.float64)
    out_l = np.empty(n, dtype=np.float64)
    out_c = np.empty(n, dtype=np.float64)
    out_v = np.empty(n, dtype=np.float64)
    if n == 0:
        return out_idx[:0], out_ts[:0], out_o[:0], out_h[:0], out_l[:0], out_c[:0], out_v[:0]

    alpha = 2.0 / (float(ewma_span) + 1.0)
    typ0 = (high_arr[0] + low_arr[0] + close_arr[0]) / 3.0
    ewma_dvol = max(typ0 * vol_arr[0], 1e-6)

    k = 0
    in_bucket = False
    b_o = 0.0
    b_h = 0.0
    b_l = 0.0
    b_v = 0.0
    b_dvol = 0.0
    b_cnt = 0

    for i in range(n):
        typ = (high_arr[i] + low_arr[i] + close_arr[i]) / 3.0
        dvol = max(0.0, typ * vol_arr[i])
        # Strictly causal threshold: uses ewma_dvol BEFORE assimilating bar i!
        thresh = max(1e-6, ewma_dvol * bucket_mult)

        if not in_bucket:
            b_o = open_arr[i]
            b_h = high_arr[i]
            b_l = low_arr[i]
            b_v = vol_arr[i]
            b_dvol = dvol
            b_cnt = 1
            in_bucket = True
        else:
            if high_arr[i] > b_h:
                b_h = high_arr[i]
            if low_arr[i] < b_l:
                b_l = low_arr[i]
            b_v += vol_arr[i]
            b_dvol += dvol
            b_cnt += 1

        if b_dvol >= thresh or b_cnt >= max_merge_bars:
            out_idx[k] = i
            out_ts[k] = ts_ns[i]
            out_o[k] = b_o
            out_h[k] = b_h
            out_l[k] = b_l
            out_c[k] = close_arr[i]
            out_v[k] = b_v
            k += 1
            in_bucket = False

        if dvol > 0.0:
            ewma_dvol = (1.0 - alpha) * ewma_dvol + alpha * dvol

    return out_idx[:k], out_ts[:k], out_o[:k], out_h[:k], out_l[:k], out_c[:k], out_v[:k]


def build_adaptive_dollar_bars(
    df: pd.DataFrame,
    *,
    bucket_mult: float = 1.25,
    ewma_span: int = 168,
    max_merge_bars: int = 6,
) -> pd.DataFrame:
    """Convert a standardized UTC OHLCV DataFrame into strictly causal Adaptive Dollar-Volume Bars."""
    clean = standardize_ohlcv_df(df)
    if clean.empty:
        return clean
    ts_ns = clean["timestamp"].astype("int64").to_numpy()
    _, out_ts, o, h, l, c, v = _jit_aggregate_dollar_bars(
        ts_ns,
        clean["open"].to_numpy(np.float64),
        clean["high"].to_numpy(np.float64),
        clean["low"].to_numpy(np.float64),
        clean["close"].to_numpy(np.float64),
        clean["volume"].to_numpy(np.float64),
        float(bucket_mult),
        int(ewma_span),
        int(max_merge_bars),
    )
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(out_ts, utc=True),
            "open": o,
            "high": h,
            "low": l,
            "close": c,
            "volume": v,
        },
        columns=list(OHLCV_COLUMNS),
    )


class AdaptiveDollarBarAggregator:
    """Real-time tick-by-tick Dollar-Volume Bar emitter for intra-hour breakout responsiveness."""

    def __init__(
        self,
        instrument: Instrument,
        *,
        initial_target_dollar_vol: float = 100_000.0,
        bucket_mult: float = 1.0,
        ewma_alpha: float = 0.05,
        min_interval_seconds: float = 60.0,
    ) -> None:
        self._instrument = instrument
        self._ewma_dvol = max(100.0, float(initial_target_dollar_vol))
        self._bucket_mult = max(0.2, float(bucket_mult))
        self._ewma_alpha = min(0.5, max(0.005, float(ewma_alpha)))
        self._min_secs = max(1.0, float(min_interval_seconds))

        self._open: float = 0.0
        self._high: float = 0.0
        self._low: float = 0.0
        self._close: float = 0.0
        self._vol: float = 0.0
        self._dvol: float = 0.0
        self._start_ts: datetime | None = None
        self._last_emit_ts: datetime | None = None

    @property
    def current_threshold_usd(self) -> float:
        return self._ewma_dvol * self._bucket_mult

    def seed_from_hourly_df(self, df: pd.DataFrame) -> None:
        """Calibrate causal hourly dollar-volume baseline from historical 1h bars."""
        clean = standardize_ohlcv_df(df)
        if clean.empty:
            return
        dvols = ((clean["high"] + clean["low"] + clean["close"]) / 3.0) * clean["volume"]
        pos = dvols[dvols > 0]
        if not pos.empty:
            self._ewma_dvol = float(pos.ewm(span=168, adjust=False).mean().iloc[-1])

    def on_trade(self, tick: TradeTick) -> Bar | None:
        """Ingest a live ``TradeTick`` and emit a ``Bar`` early whenever cumulative USD turnover >= threshold."""
        ts = ensure_utc(tick.timestamp_utc)
        px = float(tick.price)
        sz = float(tick.size)
        if px <= 0.0 or sz <= 0.0:
            return None

        if self._start_ts is None:
            self._start_ts = ts
            self._open = px
            self._high = px
            self._low = px
        else:
            if px > self._high:
                self._high = px
            if px < self._low:
                self._low = px

        self._close = px
        self._vol += sz
        self._dvol += px * sz

        if self._dvol < self.current_threshold_usd:
            return None
        if self._last_emit_ts is not None and (ts - self._last_emit_ts).total_seconds() < self._min_secs:
            return None

        emitted = Bar(
            timestamp=ts,
            open=self._open,
            high=self._high,
            low=self._low,
            close=self._close,
            volume=self._vol,
            instrument=self._instrument,
            timeframe="1h",
        )
        self._ewma_dvol = (1.0 - self._ewma_alpha) * self._ewma_dvol + self._ewma_alpha * self._dvol
        self._last_emit_ts = ts
        self._start_ts = None
        self._vol = 0.0
        self._dvol = 0.0
        return emitted
