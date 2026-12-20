"""Pod C — Forced-Liquidation Exhaustion Sniper Strategy.

Orthogonal contrarian mean-reversion pod designed to stay flat ~98% of the time and fire ONLY
during violent forced-liquidation cascades once order-book absorption flips back:

1. Extreme Stretch: Price extends >= ``stretch_atr_mult`` (default 3.0x ATR) away from EMA-20
   with extreme RSI exhaustion (<= 28 for capitulation longs, >= 72 for blow-off shorts).
2. Forced-Liquidation / Volume Climax:
   - Live mode (``MicrostructureState`` attached): requires either real Bybit ``allLiquidation``
     cascade volume + directional liquidation imbalance OR >= 2.0-sigma volume climax, PLUS
     live L2 passive absorption (``OBI`` or Stoikov ``micro_price_edge_bps`` flipping toward reversion).
   - Historical OHLCV mode (when ``allow_ohlcv_fallback=True`` and no L2 state is attached):
     requires >= 2.0-sigma volume climax AND >= 40% rejection wick proving intrabar exhaustion.
3. Tight Asymmetric Exit:
   - Protective stop-loss placed ``1.2x ATR`` beyond the exhaustion wick extreme.
   - Fast mean-reversion exit (``FLAT``) as soon as price snaps back to ``EMA-20`` or RSI normalizes.

Strictly decoupled from ``brokers/``, ``execution/``, and ``ui/``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from core.models import Instrument, MicrostructureState, Position, Signal, SignalAction
from strategy.base import BaseStrategy
from strategy.crypto_algos import _fast_std_df, compute_atr_series, compute_rsi_series


class LiquidationExhaustionConfig(BaseModel):
    """Hyperparameters for Pod C Forced-Liquidation Exhaustion Sniper."""

    strategy_id: str = "liq_exhaustion_sniper"
    entry_timeframe: str = "1h"
    ema_period: int = Field(default=20, ge=5, le=200)
    atr_period: int = Field(default=14, ge=5, le=100)
    rsi_period: int = Field(default=14, ge=5, le=100)
    vol_z_window: int = Field(default=20, ge=10, le=200)

    stretch_atr_mult: float = Field(
        default=3.0,
        ge=1.5,
        le=8.0,
        description="Minimum ATR distance from EMA required to qualify as a liquidation tail stretch.",
    )
    oversold_rsi: float = Field(default=28.0, ge=5.0, le=45.0)
    overbought_rsi: float = Field(default=72.0, ge=55.0, le=95.0)
    exit_rsi_long: float = Field(default=58.0, ge=45.0, le=80.0)
    exit_rsi_short: float = Field(default=42.0, ge=20.0, le=55.0)

    volume_z_threshold: float = Field(
        default=2.0,
        ge=0.5,
        le=10.0,
        description="Rolling volume z-score threshold confirming panic climax.",
    )
    min_rejection_wick_ratio: float = Field(
        default=0.40,
        ge=0.05,
        le=0.95,
        description="Minimum rejection wick fraction of bar range in OHLCV fallback mode.",
    )

    min_liquidation_usd: float = Field(
        default=10_000.0,
        ge=0.0,
        description="Rolling 60s forced-liquidation notional ($ USD) confirming cascade flush.",
    )
    min_liquidation_imbalance: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        description="Directional liquidation imbalance magnitude confirming one-sided forced flush.",
    )
    min_reversal_obi: float = Field(
        default=0.12,
        ge=-0.5,
        le=1.0,
        description="Minimum L2 Order Book Imbalance confirming passive absorption in reversal direction.",
    )
    min_micro_edge_bps: float = Field(
        default=0.8,
        ge=0.0,
        le=50.0,
        description="Stoikov micro-price lead over mid-price (bps) confirming top-of-book reversal.",
    )
    allow_ohlcv_fallback: bool = Field(
        default=True,
        description="Allow OHLCV volume-climax + rejection-wick proxy when live MicrostructureState is absent.",
    )

    stop_atr_mult: float = Field(default=1.2, gt=0.2, le=5.0)
    target_risk_pct: float = Field(default=0.03, gt=0.001, le=0.15)


class LiquidationExhaustionStrategy(BaseStrategy):
    """Pod C contrarian liquidation-cascade sniper."""

    def __init__(self, config: LiquidationExhaustionConfig | None = None) -> None:
        self._config = config or LiquidationExhaustionConfig()
        self._latest_micro: dict[str, MicrostructureState] = {}

    @property
    def strategy_id(self) -> str:
        return self._config.strategy_id

    @property
    def timeframes(self) -> tuple[str, ...]:
        return (self._config.entry_timeframe,)

    @property
    def lookback_bars(self) -> int:
        return max(self._config.ema_period, self._config.atr_period, self._config.vol_z_window) + 15

    def update_microstructure(
        self,
        symbol: str,
        state: MicrostructureState,
        mark_price: float | None = None,
    ) -> None:
        """Attach latest live L2 + liquidation cascade telemetry for ``symbol``."""
        _ = mark_price
        self._latest_micro[symbol.upper()] = state

    def on_bars(
        self,
        instrument: Instrument,
        bars_by_tf: dict[str, pd.DataFrame],
        current_position: Position | None = None,
    ) -> Signal | None:
        cfg = self._config
        tf = cfg.entry_timeframe if cfg.entry_timeframe in bars_by_tf else next(iter(bars_by_tf), None)
        if tf is None:
            return None

        df = _fast_std_df(bars_by_tf[tf])
        min_len = max(cfg.ema_period, cfg.atr_period, cfg.vol_z_window) + 5
        if len(df) < min_len:
            return None

        close_arr = df["close"].to_numpy(dtype=float)
        high_arr = df["high"].to_numpy(dtype=float)
        low_arr = df["low"].to_numpy(dtype=float)
        vol_arr = df["volume"].to_numpy(dtype=float)

        ema_arr = pd.Series(close_arr).ewm(span=cfg.ema_period, adjust=False).mean().to_numpy(dtype=float)
        atr_arr = compute_atr_series(df, cfg.atr_period)
        rsi_arr = compute_rsi_series(close_arr, cfg.rsi_period)

        close_now = float(close_arr[-1])
        high_now = float(high_arr[-1])
        low_now = float(low_arr[-1])
        ema_now = float(ema_arr[-1])
        atr_now = float(atr_arr[-1])
        rsi_now = float(rsi_arr[-1])
        if atr_now <= 1e-12 or close_now <= 0:
            return None

        ts = df["timestamp"].iloc[-1].to_pydatetime()
        pos_qty = current_position.quantity if (current_position is not None and not current_position.is_flat) else 0.0

        # 1. Fast Mean-Reversion Exit once price snaps back to EMA-20 or RSI normalizes
        if pos_qty > 0 and (close_now >= ema_now or rsi_now >= cfg.exit_rsi_long):
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.FLAT,
                timestamp=ts,
                entry_price=close_now,
                confidence=1.0,
                metadata={"exit_reason": "ema_mean_reversion", "ema": round(ema_now, 6), "rsi": round(rsi_now, 2)},
            )
        if pos_qty < 0 and (close_now <= ema_now or rsi_now <= cfg.exit_rsi_short):
            return Signal(
                strategy_id=self.strategy_id,
                instrument=instrument,
                action=SignalAction.FLAT,
                timestamp=ts,
                entry_price=close_now,
                confidence=1.0,
                metadata={"exit_reason": "ema_mean_reversion", "ema": round(ema_now, 6), "rsi": round(rsi_now, 2)},
            )

        if abs(pos_qty) > 1e-12:
            return None

        # 2. Compute rolling volume climax z-score (strictly causal: prior vol_z_window bars)
        hist_vol = vol_arr[-(cfg.vol_z_window + 1) : -1]
        vol_mean = float(np.mean(hist_vol))
        vol_std = float(np.std(hist_vol))
        vol_z = (float(vol_arr[-1]) - vol_mean) / vol_std if vol_std > 1e-12 else 0.0

        bar_range = max(high_now - low_now, 1e-12)
        lower_wick_ratio = (min(float(df["open"].iloc[-1]), close_now) - low_now) / bar_range
        upper_wick_ratio = (high_now - max(float(df["open"].iloc[-1]), close_now)) / bar_range

        micro = self._latest_micro.get(instrument.symbol.upper())
        if micro is not None and micro.is_feed_stale:
            return None

        # 3. Capitulation LONG Sniper (Forced Long-Liquidation Flush + Bid Absorption)
        down_stretch_atr = (ema_now - low_now) / atr_now
        if down_stretch_atr >= cfg.stretch_atr_mult and rsi_now <= cfg.oversold_rsi and ema_now > close_now:
            confirmed, mode = self._confirm_long_exhaustion(
                micro=micro,
                vol_z=vol_z,
                lower_wick_ratio=lower_wick_ratio,
                ref_price=close_now,
            )
            if confirmed:
                sl_px = min(low_now, close_now) - cfg.stop_atr_mult * atr_now
                if sl_px > 0 and sl_px < close_now:
                    conf = float(np.clip(0.55 + 0.08 * (down_stretch_atr - cfg.stretch_atr_mult), 0.55, 0.95))
                    return Signal(
                        strategy_id=self.strategy_id,
                        instrument=instrument,
                        action=SignalAction.LONG,
                        timestamp=ts,
                        confidence=conf,
                        target_risk_pct=cfg.target_risk_pct,
                        entry_price=close_now,
                        stop_loss_price=sl_px,
                        take_profit=ema_now,
                        metadata={
                            "trigger": mode,
                            "stretch_atr": round(down_stretch_atr, 2),
                            "rsi": round(rsi_now, 2),
                            "vol_z": round(vol_z, 2),
                        },
                    )

        # 4. Short-Squeeze Blow-Off SHORT Sniper (Forced Short-Liquidation Spike + Ask Absorption)
        up_stretch_atr = (high_now - ema_now) / atr_now
        if up_stretch_atr >= cfg.stretch_atr_mult and rsi_now >= cfg.overbought_rsi and ema_now < close_now:
            confirmed, mode = self._confirm_short_exhaustion(
                micro=micro,
                vol_z=vol_z,
                upper_wick_ratio=upper_wick_ratio,
                ref_price=close_now,
            )
            if confirmed:
                sl_px = max(high_now, close_now) + cfg.stop_atr_mult * atr_now
                if sl_px > close_now:
                    conf = float(np.clip(0.55 + 0.08 * (up_stretch_atr - cfg.stretch_atr_mult), 0.55, 0.95))
                    return Signal(
                        strategy_id=self.strategy_id,
                        instrument=instrument,
                        action=SignalAction.SHORT,
                        timestamp=ts,
                        confidence=conf,
                        target_risk_pct=cfg.target_risk_pct,
                        entry_price=close_now,
                        stop_loss_price=sl_px,
                        take_profit=ema_now,
                        metadata={
                            "trigger": mode,
                            "stretch_atr": round(up_stretch_atr, 2),
                            "rsi": round(rsi_now, 2),
                            "vol_z": round(vol_z, 2),
                        },
                    )

        return None

    def _confirm_long_exhaustion(
        self,
        *,
        micro: MicrostructureState | None,
        vol_z: float,
        lower_wick_ratio: float,
        ref_price: float,
    ) -> tuple[bool, str]:
        cfg = self._config
        if micro is not None:
            # Never catch a falling knife while a self-exciting Hawkes waterfall is still accelerating
            if micro.hawkes_intensity >= 2.50 and not micro.hawkes_exhaustion:
                return False, ""
            est_liq_usd = max(micro.liquidation_usd_60s, abs(micro.liquidation_imbalance) * ref_price)
            liq_cascade = (
                (micro.liquidation_imbalance < 0.0 and est_liq_usd >= cfg.min_liquidation_usd)
                or micro.hawkes_exhaustion
            )
            climax = liq_cascade or (vol_z >= cfg.volume_z_threshold)
            l2_absorption = (
                micro.obi >= cfg.min_reversal_obi
                or micro.ofi >= cfg.min_reversal_obi
                or micro.micro_price_edge_bps >= cfg.min_micro_edge_bps
                or micro.hawkes_exhaustion
            )
            if climax and l2_absorption:
                if micro.hawkes_exhaustion:
                    return True, "l2_hawkes_rollover"
                return True, ("l2_liq_cascade" if liq_cascade else "l2_vol_climax")
            return False, ""

        if cfg.allow_ohlcv_fallback:
            if vol_z >= cfg.volume_z_threshold and lower_wick_ratio >= cfg.min_rejection_wick_ratio:
                return True, "ohlcv_climax_wick"
        return False, ""

    def _confirm_short_exhaustion(
        self,
        *,
        micro: MicrostructureState | None,
        vol_z: float,
        upper_wick_ratio: float,
        ref_price: float,
    ) -> tuple[bool, str]:
        cfg = self._config
        if micro is not None:
            if micro.hawkes_intensity >= 2.50 and not micro.hawkes_exhaustion:
                return False, ""
            est_liq_usd = max(micro.liquidation_usd_60s, abs(micro.liquidation_imbalance) * ref_price)
            liq_cascade = (
                (micro.liquidation_imbalance > 0.0 and est_liq_usd >= cfg.min_liquidation_usd)
                or micro.hawkes_exhaustion
            )
            climax = liq_cascade or (vol_z >= cfg.volume_z_threshold)
            l2_absorption = (
                micro.obi <= -cfg.min_reversal_obi
                or micro.ofi <= -cfg.min_reversal_obi
                or micro.micro_price_edge_bps <= -cfg.min_micro_edge_bps
                or micro.hawkes_exhaustion
            )
            if climax and l2_absorption:
                if micro.hawkes_exhaustion:
                    return True, "l2_hawkes_rollover"
                return True, ("l2_liq_cascade" if liq_cascade else "l2_vol_climax")
            return False, ""

        if cfg.allow_ohlcv_fallback:
            if vol_z >= cfg.volume_z_threshold and upper_wick_ratio >= cfg.min_rejection_wick_ratio:
                return True, "ohlcv_climax_wick"
        return False, ""
