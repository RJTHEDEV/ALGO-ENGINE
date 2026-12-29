"""Unified OrderSizingPipeline shared across LiveRunner and PortfolioBacktestEngine.

Eliminates sim-to-real drift by ensuring volatility risk parity, correlation scaling,
derivatives positioning overlays, CUSUM alpha-decay throttling, small-account minimum
notional guards, and RiskManager gate evaluation run through one canonical path.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from core.models import OrderRequest, Position, Side, Signal, SignalAction
from risk.manager import RiskDecision, RiskManager


@dataclass(frozen=True, slots=True)
class SizingBreakdown:
    """Audit breakdown of every multiplier applied by ``OrderSizingPipeline``."""

    vol_scale: float = 1.0
    annualized_vol: float = 0.0
    corr_scale: float = 1.0
    max_corr: float = 0.0
    sentiment_scale: float = 1.0
    decay_scale: float = 1.0
    breadth_scale: float = 1.0
    dvol_scale: float = 1.0
    combined_scale: float = 1.0


class OrderSizingPipeline:
    """Single canonical ``Signal -> Sized OrderRequest -> RiskDecision`` pipeline."""

    def __init__(self, risk_manager: RiskManager) -> None:
        self._risk = risk_manager

    @property
    def risk_manager(self) -> RiskManager:
        return self._risk

    def compute_combined_scale(
        self,
        *,
        signal: Signal,
        broker_equity: float,
        candidate_returns_72h: pd.Series | None = None,
        open_returns_48h: dict[str, pd.Series] | None = None,
        open_positions: list[Position] | None = None,
        sentiment_scale: float = 1.0,
        decay_scale: float = 1.0,
        is_symbol_decaying: bool = False,
        breadth_scale: float = 1.0,
        dvol_scale: float = 1.0,
    ) -> SizingBreakdown:
        """Compute all risk-parity, correlation, and market-intel multipliers consistently."""
        if signal.action not in {SignalAction.LONG, SignalAction.SHORT}:
            return SizingBreakdown()

        cand_side = Side.BUY if signal.action == SignalAction.LONG else Side.SELL
        vol_scale = 1.0
        ann_vol = 0.0
        if candidate_returns_72h is not None and not candidate_returns_72h.empty:
            vol_scale, ann_vol = self._risk.compute_vol_target_scale(candidate_returns_72h)

        corr_scale = 1.0
        max_corr = 0.0
        if open_positions and open_returns_48h and candidate_returns_72h is not None:
            corr_scale, max_corr = self._risk.compute_correlation_scale(
                candidate_returns=candidate_returns_72h.tail(48),
                open_returns=open_returns_48h,
                candidate_side=cand_side,
                open_positions=open_positions,
            )

        # Bound stacked auxiliary soft macro/intel haircuts (correlation, sentiment, breadth, DVOL/venue)
        # at >= 0.70x so 4-6 mild soft trims never compound down to 0.25x ($5.50 min-lot compression),
        # while preserving full 3Y-validated vol-target risk parity and CUSUM alpha-decay authority.
        aux_soft_raw = corr_scale * sentiment_scale * breadth_scale * dvol_scale
        aux_soft_bounded = max(0.70, min(1.25, aux_soft_raw)) if not is_symbol_decaying else max(0.25, min(1.25, aux_soft_raw))
        raw_combined = vol_scale * decay_scale * aux_soft_bounded
        combined = round(max(0.25, min(1.35, raw_combined)), 4)

        # Small-account exchange-minimum floor: keep soft multipliers above Bybit's ~$5-$6.50 min order floor
        slot_cap_usd = self._risk.effective_max_position_notional(broker_equity)
        if 6.50 < slot_cap_usd < 60.0 and not is_symbol_decaying:
            min_exchange_scale = min(1.0, 6.75 / slot_cap_usd)
            combined = max(combined, round(min_exchange_scale, 4))

        return SizingBreakdown(
            vol_scale=vol_scale,
            annualized_vol=ann_vol,
            corr_scale=corr_scale,
            max_corr=max_corr,
            sentiment_scale=sentiment_scale,
            decay_scale=decay_scale,
            breadth_scale=breadth_scale,
            dvol_scale=dvol_scale,
            combined_scale=combined,
        )

    def size_and_evaluate(
        self,
        signal: Signal,
        *,
        broker_equity: float,
        total_equity: float,
        mark_price: float,
        current_position: Position | None,
        open_positions: list[Position],
        now: datetime,
        candidate_returns_72h: pd.Series | None = None,
        open_returns_48h: dict[str, pd.Series] | None = None,
        sentiment_scale: float = 1.0,
        decay_scale: float = 1.0,
        is_symbol_decaying: bool = False,
        breadth_scale: float = 1.0,
        dvol_scale: float = 1.0,
    ) -> tuple[OrderRequest | None, RiskDecision | None, SizingBreakdown]:
        """Size ``signal`` and evaluate through ``RiskManager`` in one atomic call."""
        breakdown = self.compute_combined_scale(
            signal=signal,
            broker_equity=broker_equity,
            candidate_returns_72h=candidate_returns_72h,
            open_returns_48h=open_returns_48h,
            open_positions=open_positions,
            sentiment_scale=sentiment_scale,
            decay_scale=decay_scale,
            is_symbol_decaying=is_symbol_decaying,
            breadth_scale=breadth_scale,
            dvol_scale=dvol_scale,
        )
        order = self._risk.build_order_from_signal(
            signal,
            equity=broker_equity,
            mark_price=mark_price,
            current_position=current_position,
            size_multiplier=breakdown.combined_scale,
        )
        if order is None:
            return None, None, breakdown

        decision = self._risk.evaluate(
            order,
            equity=total_equity,
            open_positions=open_positions,
            mark_price=mark_price,
            now=now,
        )
        return order, decision, breakdown
