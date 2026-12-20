"""5m Maker-Only L2-Confirmed Micro-Scalper Strategy.

Designed specifically to clear retail VIP0 maker fees (4 bps round-trip) by targeting
asymmetric 50-100 bps micro-moves (default +70 bps TP / -35 bps SL = 2:1 R:R) only when:
1. Higher-timeframe EMA trend aligns with direction (never fights macro impulse).
2. Live L2 Order Book Imbalance (OBI) AND rolling CVD confirm active absorption.
3. Cross-venue Binance Lead-Lag confirms directional impulse (when active).
4. L2 feed is fresh (not stale) and VPIN toxicity is below exhaustion threshold.

Strictly decoupled from brokers/ and execution/.
"""

from __future__ import annotations

import pandas as pd
from pydantic import BaseModel, Field

from core.models import Instrument, MicrostructureState, Position, Signal, SignalAction
from strategy.base import BaseStrategy
from strategy.crypto_algos import _fast_std_df, _resample_ohlcv


class L2MakerScalperConfig(BaseModel):
    """Parameters for the 5m Maker-Only L2-confirmed micro-scalper."""

    strategy_id: str = "l2_maker_scalper"
    entry_timeframe: str = "5m"
    trend_timeframe: str = "15m"
    htf_ema_fast: int = Field(default=8, ge=2)
    htf_ema_slow: int = Field(default=21, ge=4)
    obi_threshold: float = Field(default=0.30, gt=0.0, le=1.0)
    obi_exit_flip: float = Field(default=0.45, gt=0.0, le=1.0)
    min_hold_seconds: float = Field(
        default=120.0,
        ge=0.0,
        description="Minimum hold duration before allowing soft OBI-flip exit (SL/TP always fire immediately).",
    )
    entry_cooldown_seconds: float = Field(
        default=300.0,
        ge=0.0,
        description="Cooldown period per symbol after closing before allowing a new scalp entry.",
    )
    min_lead_lag_bps: float = Field(
        default=3.0,
        ge=0.0,
        description="Minimum Binance lead-lag confirmation (bps) when external feed is active.",
    )
    max_entry_toxicity: float = Field(default=0.72, gt=0.0, le=1.0)
    tp_pct: float = Field(default=0.0070, gt=0.0005, le=0.10, description="Passive maker TP (+70 bps).")
    sl_pct: float = Field(default=0.0035, gt=0.0005, le=0.10, description="Protective SL (-35 bps).")
    target_risk_pct: float | None = Field(default=0.02, gt=0.0, le=0.15)


class L2MakerScalperStrategy(BaseStrategy):
    """5m Maker-Only micro-scalper gated by HTF trend, L2 OBI/CVD, and Binance lead-lag."""

    def __init__(self, config: L2MakerScalperConfig | None = None) -> None:
        self._config = config or L2MakerScalperConfig()
        self._latest_micro: dict[str, MicrostructureState] = {}
        self._last_exit_ts: dict[str, object] = {}

    @property
    def strategy_id(self) -> str:
        return self._config.strategy_id

    @property
    def timeframes(self) -> tuple[str, ...]:
        return (self._config.entry_timeframe, self._config.trend_timeframe)

    @property
    def lookback_bars(self) -> int:
        return max(self._config.htf_ema_slow * 4, 60)

    def update_microstructure(self, symbol: str, state: MicrostructureState, mark_price: float | None = None) -> None:
        self._latest_micro[symbol.upper()] = state

    def on_microstructure(
        self,
        instrument: Instrument,
        state: MicrostructureState,
        bars_by_tf: dict[str, pd.DataFrame],
        current_position: Position | None = None,
    ) -> Signal | None:
        self.update_microstructure(instrument.symbol, state)
        return self.on_bars(instrument, bars_by_tf, current_position)

    def on_bars(
        self,
        instrument: Instrument,
        bars_by_tf: dict[str, pd.DataFrame],
        current_position: Position | None = None,
    ) -> Signal | None:
        cfg = self._config
        sym = instrument.symbol.upper()
        state = self._latest_micro.get(sym)
        if state is None or state.is_feed_stale:
            return None

        tf = cfg.entry_timeframe if cfg.entry_timeframe in bars_by_tf else next(iter(bars_by_tf), None)
        if tf is None:
            return None
        ltf = _fast_std_df(bars_by_tf[tf])
        if len(ltf) < 25:
            return None

        htf = (
            _fast_std_df(bars_by_tf[cfg.trend_timeframe])
            if cfg.trend_timeframe in bars_by_tf and len(bars_by_tf[cfg.trend_timeframe]) >= cfg.htf_ema_slow
            else _resample_ohlcv(ltf, cfg.trend_timeframe)
        )
        if len(htf) < cfg.htf_ema_slow:
            # Fall back to LTF EMA bias when short L2 replay window has fewer resampled HTF bars
            htf = ltf

        ema_fast = float(htf["close"].ewm(span=cfg.htf_ema_fast, adjust=False).mean().iloc[-1])
        ema_slow = float(htf["close"].ewm(span=cfg.htf_ema_slow, adjust=False).mean().iloc[-1])
        trend_up = ema_fast > ema_slow
        trend_down = ema_fast < ema_slow

        close = float(ltf["close"].iloc[-1])
        ts = state.timestamp_utc
        pos_qty = current_position.quantity if current_position is not None else 0.0
        entry_px = current_position.avg_entry_price if current_position is not None else 0.0
        hold_s = (
            (ts - current_position.updated_at).total_seconds()
            if (current_position is not None and current_position.updated_at is not None)
            else 9e9
        )

        # 1. Protective SL / TP exits always fire immediately (no min-hold delay)
        if pos_qty > 0 and entry_px > 0:
            if close <= entry_px * (1.0 - cfg.sl_pct) or close >= entry_px * (1.0 + cfg.tp_pct):
                self._last_exit_ts[sym] = ts
                return Signal(
                    strategy_id=self.strategy_id,
                    instrument=instrument,
                    action=SignalAction.FLAT,
                    timestamp=ts,
                    entry_price=close,
                    metadata={"reason": "l2_scalp_sl_tp_long"},
                )
        if pos_qty < 0 and entry_px > 0:
            if close >= entry_px * (1.0 + cfg.sl_pct) or close <= entry_px * (1.0 - cfg.tp_pct):
                self._last_exit_ts[sym] = ts
                return Signal(
                    strategy_id=self.strategy_id,
                    instrument=instrument,
                    action=SignalAction.FLAT,
                    timestamp=ts,
                    entry_price=close,
                    metadata={"reason": "l2_scalp_sl_tp_short"},
                )

        # 2. Early exit if order-book imbalance strongly flips against open scalp (after min hold)
        if pos_qty > 0 and hold_s >= cfg.min_hold_seconds and state.obi <= -cfg.obi_exit_flip:
            self._last_exit_ts[sym] = ts
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.FLAT,
                timestamp=ts,
                entry_price=close,
                metadata={"reason": "l2_scalp_obi_flip_long", "obi": state.obi},
            )
        if pos_qty < 0 and hold_s >= cfg.min_hold_seconds and state.obi >= cfg.obi_exit_flip:
            self._last_exit_ts[sym] = ts
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.FLAT,
                timestamp=ts,
                entry_price=close,
                metadata={"reason": "l2_scalp_obi_flip_short", "obi": state.obi},
            )

        if pos_qty != 0.0 or state.toxicity_score >= cfg.max_entry_toxicity:
            return None

        last_exit = self._last_exit_ts.get(sym)
        if last_exit is not None and (ts - last_exit).total_seconds() < cfg.entry_cooldown_seconds:
            return None

        # Cross-venue lead-lag confirmation (if external feed is live; 0.0 = offline replay bypass)
        ll = state.lead_lag_dislocation_bps
        ll_long_ok = (ll == 0.0) or (ll >= cfg.min_lead_lag_bps)
        ll_short_ok = (ll == 0.0) or (ll <= -cfg.min_lead_lag_bps)

        if trend_up and state.obi >= cfg.obi_threshold and state.cvd > 0 and ll_long_ok:
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.LONG,
                timestamp=ts,
                target_risk_pct=cfg.target_risk_pct,
                entry_price=close,
                stop_loss_price=max(1e-8, close * (1.0 - cfg.sl_pct)),
                take_profit=close * (1.0 + cfg.tp_pct),
                metadata={
                    "sleeve": "l2_scalper",
                    "maker_only": True,
                    "obi": round(state.obi, 3),
                    "cvd": round(state.cvd, 2),
                    "lead_lag_bps": round(ll, 2),
                },
            )

        if trend_down and state.obi <= -cfg.obi_threshold and state.cvd < 0 and ll_short_ok:
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.SHORT,
                timestamp=ts,
                target_risk_pct=cfg.target_risk_pct,
                entry_price=close,
                stop_loss_price=close * (1.0 + cfg.sl_pct),
                take_profit=max(1e-8, close * (1.0 - cfg.tp_pct)),
                metadata={
                    "sleeve": "l2_scalper",
                    "maker_only": True,
                    "obi": round(state.obi, 3),
                    "cvd": round(state.cvd, 2),
                    "lead_lag_bps": round(ll, 2),
                },
            )

        return None
