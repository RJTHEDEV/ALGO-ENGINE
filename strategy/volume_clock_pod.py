"""Volume-Clock Strategy Adapter & Intra-Hour Volume-Surge Breakout Confirmation (Revolutionary Step 2).

1. ``VolumeClockStrategyAdapter``:
   Transforms incoming fixed-clock ``1h`` bars into causal Adaptive Dollar-Volume Bars before
   evaluating the inner ``BaseStrategy``, while keeping ``4h`` trend confirmation on strictly
   completed causal ``4h`` bars (zero lookahead).
2. ``check_intrahour_volume_surge_breakout``:
   Pure microstructure + volume-clock trigger helper allowing confirmed 4h-aligned breakouts
   to fire mid-hour when cumulative intra-hour dollar turnover >= ``surge_mult`` x baseline AND
   multi-level ``OFI`` confirms aggressive institutional flow.

Strictly decoupled from ``brokers/``, ``execution/``, and ``ui/``.
"""

from __future__ import annotations

import pandas as pd

from core.models import Instrument, MicrostructureState, Position, Signal, SignalAction
from data.volume_bars import build_adaptive_dollar_bars
from strategy.base import BaseStrategy
from strategy.crypto_algos import _fast_std_df, _resample_ohlcv, compute_adx_series, compute_atr_series, compute_supertrend


class VolumeClockStrategyAdapter(BaseStrategy):
    """Evaluates an inner ``BaseStrategy`` on causal Adaptive Dollar-Volume Bars."""

    def __init__(
        self,
        inner: BaseStrategy,
        *,
        entry_timeframe: str = "1h",
        trend_timeframe: str = "4h",
        bucket_mult: float = 1.25,
        max_merge_bars: int = 4,
    ) -> None:
        self._inner = inner
        self._entry_tf = entry_timeframe
        self._trend_tf = trend_timeframe
        self._bucket_mult = float(bucket_mult)
        self._max_merge = int(max_merge_bars)
        self._last_emitted_ts: dict[str, pd.Timestamp] = {}

    @property
    def strategy_id(self) -> str:
        return f"{self._inner.strategy_id}_volclock"

    @property
    def timeframes(self) -> tuple[str, ...]:
        return self._inner.timeframes

    @property
    def lookback_bars(self) -> int:
        return max(self._inner.lookback_bars * 2, 240)

    def update_microstructure(self, symbol: str, state: object, mark_price: float | None = None) -> None:
        if hasattr(self._inner, "update_microstructure"):
            self._inner.update_microstructure(symbol, state, mark_price)

    def on_bars(
        self,
        instrument: Instrument,
        bars_by_tf: dict[str, pd.DataFrame],
        current_position: Position | None = None,
    ) -> Signal | None:
        raw_ltf = bars_by_tf.get(self._entry_tf)
        if raw_ltf is None or raw_ltf.empty:
            return None

        ltf = _fast_std_df(raw_ltf)
        latest_wall_ts = ltf["timestamp"].iloc[-1]

        # Build strictly causal completed 4h bars from wall-clock series so HTF never suffers irregular timestamps
        htf = bars_by_tf.get(self._trend_tf)
        if htf is None or htf.empty:
            htf_causal = _resample_ohlcv(ltf, self._trend_tf, drop_incomplete=True)
        else:
            htf_std = _fast_std_df(htf)
            ltf_close_end = latest_wall_ts + pd.Timedelta(self._entry_tf)
            htf_dur = pd.Timedelta(self._trend_tf)
            htf_causal = htf_std[(htf_std["timestamp"] + htf_dur) <= ltf_close_end]

        dvol_bars = build_adaptive_dollar_bars(
            ltf,
            bucket_mult=self._bucket_mult,
            max_merge_bars=self._max_merge,
        )
        if len(dvol_bars) < 35:
            return None

        last_dbar_ts = dvol_bars["timestamp"].iloc[-1]
        is_new_dollar_bar = last_dbar_ts == latest_wall_ts
        has_open_pos = current_position is not None and not current_position.is_flat

        # During dead low-volume chop (no dollar bar closed on this wall-clock hour),
        # stay asleep for new entries while still allowing emergency FLAT/EXIT checks!
        if not is_new_dollar_bar and not has_open_pos:
            return None

        sig = self._inner.on_bars(
            instrument,
            {self._entry_tf: dvol_bars, self._trend_tf: htf_causal},
            current_position,
        )
        if sig is None:
            return None
        if not is_new_dollar_bar and sig.action not in {SignalAction.FLAT, SignalAction.EXIT}:
            return None
        return sig.model_copy(update={"strategy_id": self.strategy_id})


def check_intrahour_volume_surge_breakout(
    instrument: Instrument,
    ltf_df: pd.DataFrame,
    *,
    live_price: float,
    intrahour_dollar_vol: float,
    micro: MicrostructureState | None,
    st_multiplier: float = 3.5,
    adx_threshold: float = 28.0,
    surge_mult: float = 1.50,
    min_ofi: float = 0.20,
) -> Signal | None:
    """Detect an early mid-hour breakout when dollar volume surges >= ``surge_mult`` x 7d average + OFI confirms."""
    if live_price <= 0.0 or intrahour_dollar_vol <= 0.0:
        return None
    if micro is not None and (micro.is_feed_stale or micro.hawkes_intensity >= 2.50):
        return None

    ltf = _fast_std_df(ltf_df)
    if len(ltf) < 90:
        return None
    htf = _resample_ohlcv(ltf, "4h", drop_incomplete=True)
    if len(htf) < 25:
        return None

    # Causal baseline hourly dollar turnover
    hist_dvol = ((ltf["high"] + ltf["low"] + ltf["close"]) / 3.0) * ltf["volume"]
    avg_hourly_dvol = float(hist_dvol.ewm(span=168, adjust=False).mean().iloc[-1])
    if avg_hourly_dvol <= 0.0 or intrahour_dollar_vol < avg_hourly_dvol * surge_mult:
        return None

    _, htf_dir = compute_supertrend(htf, 10, st_multiplier)
    htf_adx = float(compute_adx_series(htf, 14)[-1])
    if htf_adx < adx_threshold:
        return None

    ltf_st, ltf_dir = compute_supertrend(ltf, 10, st_multiplier)
    atr_now = float(compute_atr_series(ltf, 14)[-1])
    st_flip_level = float(ltf_st[-1])
    ts = ltf["timestamp"].iloc[-1].to_pydatetime()
    ofi_val = micro.ofi if micro is not None else 0.0

    # 4h BULL + prior 1h BEAR pulled back + live price breaks above Supertrend line on volume surge + positive OFI
    if int(htf_dir[-1]) == 1 and int(ltf_dir[-1]) == -1 and live_price > st_flip_level:
        if micro is None or ofi_val >= min_ofi:
            sl = max(1e-8, live_price - 2.0 * atr_now)
            return Signal(
                strategy_id="volclock_intrahour_surge",
                instrument=instrument,
                action=SignalAction.LONG,
                timestamp=ts,
                entry_price=live_price,
                stop_loss_price=sl,
                metadata={
                    "trigger": "intrahour_dollar_surge",
                    "dvol_ratio": round(intrahour_dollar_vol / avg_hourly_dvol, 2),
                    "htf_adx": round(htf_adx, 1),
                    "ofi": round(ofi_val, 3),
                },
            )

    if int(htf_dir[-1]) == -1 and int(ltf_dir[-1]) == 1 and live_price < st_flip_level:
        if micro is None or ofi_val <= -min_ofi:
            sl = live_price + 2.0 * atr_now
            return Signal(
                strategy_id="volclock_intrahour_surge",
                instrument=instrument,
                action=SignalAction.SHORT,
                timestamp=ts,
                entry_price=live_price,
                stop_loss_price=sl,
                metadata={
                    "trigger": "intrahour_dollar_surge",
                    "dvol_ratio": round(intrahour_dollar_vol / avg_hourly_dvol, 2),
                    "htf_adx": round(htf_adx, 1),
                    "ofi": round(ofi_val, 3),
                },
            )
    return None
