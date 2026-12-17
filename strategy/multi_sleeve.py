"""Live Multi-Sleeve Coordinator blending Directional Trend, Market-Neutral Cross-Sectional L/S, and Carry.

Strictly decoupled from brokers/ and execution/: emits pure ``Signal`` objects whose
``target_risk_pct`` is dynamically weighted by ``RegimeAllocator`` before passing through
``RiskManager`` individually.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from core.models import Instrument, Position, Signal, SignalAction, ensure_utc
from strategy.beta_neutral_stat_arb import BetaNeutralStatArbConfig, BetaNeutralStatArbStrategy
from strategy.cross_sectional import CrossSectionalConfig, CrossSectionalMomentumStrategy
from strategy.funding_basis_arb import (
    BasisMarketSnapshot,
    FundingBasisArbConfig,
    FundingBasisArbStrategy,
)
from strategy.regime_allocator import MarketRegime, RegimeAllocation, RegimeAllocator


class MultiSleeveConfig(BaseModel):
    """Configuration for coordinating uncorrelated alpha sleeves under one RiskManager."""

    strategy_id: str = "multi_sleeve_coordinator"
    enable_cross_sectional: bool = True
    enable_carry: bool = True
    cs_rebalance_hours: int = Field(default=12, ge=1)
    cs_top_k: int = Field(default=2, ge=1)
    cs_bottom_k: int = Field(default=2, ge=1)
    cs_lookback_bars: int = Field(default=120, ge=24)
    use_beta_neutral_stat_arb: bool = True
    base_sleeve_risk_pct: float = Field(default=0.025, gt=0.0, le=0.25)


class MultiSleeveCoordinator:
    """Coordinates Market-Neutral Cross-Sectional L/S and Spot/Perp Carry sleeves alongside Trend."""

    def __init__(
        self,
        config: MultiSleeveConfig | None = None,
        *,
        regime_allocator: RegimeAllocator | None = None,
    ) -> None:
        self._config = config or MultiSleeveConfig()
        self._allocator = regime_allocator or RegimeAllocator()
        self._cs: Any = (
            BetaNeutralStatArbStrategy(
                BetaNeutralStatArbConfig(
                    momentum_lookback_bars=self._config.cs_lookback_bars,
                    beta_lookback_bars=self._config.cs_lookback_bars,
                    top_k=self._config.cs_top_k,
                    bottom_k=self._config.cs_bottom_k,
                    rebalance_hours=self._config.cs_rebalance_hours,
                    target_risk_pct=self._config.base_sleeve_risk_pct,
                )
            )
            if self._config.use_beta_neutral_stat_arb
            else CrossSectionalMomentumStrategy(
                CrossSectionalConfig(
                    lookback_bars=self._config.cs_lookback_bars,
                    top_k=self._config.cs_top_k,
                    bottom_k=self._config.cs_bottom_k,
                    target_risk_pct=self._config.base_sleeve_risk_pct,
                )
            )
        )
        self._carry = FundingBasisArbStrategy(FundingBasisArbConfig())
        self._last_cs_rebalance: datetime | None = None

    @property
    def config(self) -> MultiSleeveConfig:
        return self._config

    def should_rebalance_cross_sectional(self, now: datetime) -> bool:
        ts = ensure_utc(now)
        if self._last_cs_rebalance is None:
            return True
        return (ts - self._last_cs_rebalance) >= timedelta(hours=self._config.cs_rebalance_hours)

    def evaluate_sleeves(
        self,
        *,
        instruments: dict[str, Instrument],
        bars_by_symbol: dict[str, pd.DataFrame],
        open_positions: dict[str, Position],
        timestamp: datetime,
        current_spread_bps: float = 2.0,
        oi_delta_pct: float = 0.0,
        basis_snapshots: list[tuple[Instrument, Instrument, BasisMarketSnapshot]] | None = None,
    ) -> tuple[RegimeAllocation, list[Signal]]:
        """Classify live market regime and emit regime-weighted signals for active sleeves."""
        ts = ensure_utc(timestamp)
        ref_df = next((df for df in bars_by_symbol.values() if not df.empty), pd.DataFrame())
        allocation = self._allocator.classify(
            bars_df=ref_df,
            current_spread_bps=current_spread_bps,
            oi_delta_pct=oi_delta_pct,
        )
        signals: list[Signal] = []

        # 1. Market-Neutral Cross-Sectional Long/Short Sleeve (shines in chop & balanced regimes)
        if self._config.enable_cross_sectional and self.should_rebalance_cross_sectional(ts):
            cs_weight = allocation.weights.get("microstructure", 0.35)
            # In liquidity cascades, suppress new cross-sectional entries (allow exits only)
            cs_signals = self._cs.generate_rebalance_signals(
                instruments=instruments,
                bars_by_symbol=bars_by_symbol,
                open_positions=open_positions,
                timestamp=ts,
            )
            for sig in cs_signals:
                if allocation.regime == MarketRegime.LIQUIDITY_CASCADE and sig.action in {
                    SignalAction.LONG,
                    SignalAction.SHORT,
                }:
                    continue
                scaled_risk = (
                    round((sig.target_risk_pct or self._config.base_sleeve_risk_pct) * max(0.35, cs_weight), 5)
                    if sig.action in {SignalAction.LONG, SignalAction.SHORT}
                    else None
                )
                signals.append(
                    sig.model_copy(
                        update={
                            "target_risk_pct": scaled_risk,
                            "metadata": {
                                **sig.metadata,
                                "sleeve": "cross_sectional_ls",
                                "regime": allocation.regime.value,
                                "sleeve_weight": cs_weight,
                            },
                        }
                    )
                )
            self._last_cs_rebalance = ts

        # 2. Delta-Neutral Spot/Perp Carry Sleeve (activates automatically when bull funding > hurdle)
        if self._config.enable_carry and basis_snapshots:
            carry_weight = allocation.weights.get("carry", 0.25)
            for spot_inst, perp_inst, snap in basis_snapshots:
                spot_pos = open_positions.get(f"{spot_inst.symbol}:SPOT")
                perp_pos = open_positions.get(perp_inst.symbol)
                carry_sigs = self._carry.evaluate_pair(
                    spot_instrument=spot_inst,
                    perp_instrument=perp_inst,
                    snapshot=snap,
                    spot_position=spot_pos,
                    perp_position=perp_pos,
                )
                for sig in carry_sigs:
                    signals.append(
                        sig.model_copy(
                            update={
                                "metadata": {
                                    **sig.metadata,
                                    "sleeve": "funding_basis_carry",
                                    "regime": allocation.regime.value,
                                    "sleeve_weight": carry_weight,
                                }
                            }
                        )
                    )

        return allocation, signals
