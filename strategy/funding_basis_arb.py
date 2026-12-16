"""Delta-neutral spot-perpetual funding & basis carry arbitrage strategy with delta-drift rebalancing.

Strictly decoupled from brokers/ and execution/: emits paired ``Signal`` legs that are routed
individually through ``RiskManager`` before reaching any broker adapter.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from uuid import uuid4

from pydantic import BaseModel, Field

from core.models import Instrument, Position, Signal, SignalAction, ensure_utc, utc_now


@dataclass(frozen=True, slots=True)
class BasisMarketSnapshot:
    """Spot + perpetual pricing and funding/OI metrics for carry evaluation."""

    symbol: str
    spot_price: float
    perp_price: float
    funding_rate_8h: float
    open_interest_usd: float = 0.0
    timestamp_utc: datetime = utc_now()

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp_utc", ensure_utc(self.timestamp_utc))

    @property
    def basis_pct(self) -> float:
        if self.spot_price <= 0:
            return 0.0
        return (self.perp_price - self.spot_price) / self.spot_price

    @property
    def annualized_funding_pct(self) -> float:
        """3 funding settlements/day * 365 days."""
        return self.funding_rate_8h * 3.0 * 365.0 * 100.0


class FundingBasisArbConfig(BaseModel):
    """Parameters for delta-neutral spot/perp funding & basis arbitrage."""

    strategy_id: str = "funding_basis_arb"
    min_annualized_funding_pct: float = Field(
        default=15.0,
        gt=0.0,
        description="Minimum annualized 8h funding yield (%) required to open carry trade.",
    )
    exit_annualized_funding_pct: float = Field(
        default=3.0,
        description="Close carry trade if annualized funding decays below this level (%).",
    )
    round_trip_fee_bps: float = Field(
        default=14.0,
        ge=0.0,
        description="Combined spot + perp round-trip maker/taker fee + slippage hurdle in bps.",
    )
    expected_hold_days: float = Field(default=7.0, gt=0.0)
    max_delta_drift_pct: float = Field(
        default=0.03,
        gt=0.0,
        le=0.50,
        description="Rebalance leg if net delta / gross notional drifts above this fraction.",
    )
    leg_risk_pct: float = Field(default=0.02, gt=0.0, le=0.25)


class FundingBasisArbStrategy:
    """Evaluates spot-perp funding & basis spreads and emits paired delta-neutral ``Signal`` legs."""

    def __init__(self, config: FundingBasisArbConfig | None = None) -> None:
        self._config = config or FundingBasisArbConfig()

    @property
    def strategy_id(self) -> str:
        return self._config.strategy_id

    @property
    def config(self) -> FundingBasisArbConfig:
        return self._config

    def annualized_hurdle_pct(self) -> float:
        """Annualized fee + slippage hurdle (%) over ``expected_hold_days``."""
        fee_pct = self._config.round_trip_fee_bps / 100.0
        return fee_pct * (365.0 / self._config.expected_hold_days)

    def evaluate_pair(
        self,
        *,
        spot_instrument: Instrument,
        perp_instrument: Instrument,
        snapshot: BasisMarketSnapshot,
        spot_position: Position | None = None,
        perp_position: Position | None = None,
    ) -> list[Signal]:
        """Return paired ``[spot_signal, perp_signal]`` for entry, exit, or delta rebalance."""
        cfg = self._config
        ts = snapshot.timestamp_utc
        ann_funding = snapshot.annualized_funding_pct
        hurdle = self.annualized_hurdle_pct()
        net_ann_yield = ann_funding - hurdle

        spot_qty = spot_position.quantity if spot_position is not None else 0.0
        perp_qty = perp_position.quantity if perp_position is not None else 0.0
        has_open_arb = (spot_qty > 0 and perp_qty < 0)

        # 1. Exit existing carry pair when funding yield compresses below exit threshold
        if has_open_arb:
            if ann_funding <= cfg.exit_annualized_funding_pct:
                pair_id = f"arb_exit_{uuid4().hex[:8]}"
                return [
                    Signal(
                        strategy_id=self.strategy_id,
                        instrument=spot_instrument,
                        action=SignalAction.FLAT,
                        timestamp=ts,
                        entry_price=snapshot.spot_price,
                        metadata={
                            "arb_pair_id": pair_id,
                            "leg": "spot",
                            "reason": "funding_yield_compressed",
                            "ann_funding_pct": ann_funding,
                        },
                    ),
                    Signal(
                        strategy_id=self.strategy_id,
                        instrument=perp_instrument,
                        action=SignalAction.FLAT,
                        timestamp=ts,
                        entry_price=snapshot.perp_price,
                        metadata={
                            "arb_pair_id": pair_id,
                            "leg": "perp",
                            "reason": "funding_yield_compressed",
                            "ann_funding_pct": ann_funding,
                        },
                    ),
                ]
            # 2. Check delta-drift rebalancing while holding the pair
            return self.check_delta_rebalance(
                spot_instrument=spot_instrument,
                perp_instrument=perp_instrument,
                spot_position=spot_position,
                perp_position=perp_position,
                snapshot=snapshot,
            )

        # 3. Entry: Long Spot + Short Perp when positive funding clears fee/slippage hurdle
        if spot_qty == 0.0 and perp_qty == 0.0 and net_ann_yield >= cfg.min_annualized_funding_pct:
            pair_id = f"arb_{uuid4().hex[:8]}"
            # Protective catastrophe stops well outside normal basis noise (8% emergency stop)
            return [
                Signal(
                    strategy_id=self.strategy_id,
                    instrument=spot_instrument,
                    action=SignalAction.LONG,
                    timestamp=ts,
                    target_risk_pct=cfg.leg_risk_pct,
                    entry_price=snapshot.spot_price,
                    stop_loss_price=max(1e-8, snapshot.spot_price * 0.92),
                    metadata={
                        "arb_pair_id": pair_id,
                        "leg": "spot",
                        "delta_neutral": True,
                        "ann_funding_pct": round(ann_funding, 2),
                        "net_ann_yield_pct": round(net_ann_yield, 2),
                        "basis_pct": round(snapshot.basis_pct * 100.0, 4),
                    },
                ),
                Signal(
                    strategy_id=self.strategy_id,
                    instrument=perp_instrument,
                    action=SignalAction.SHORT,
                    timestamp=ts,
                    target_risk_pct=cfg.leg_risk_pct,
                    entry_price=snapshot.perp_price,
                    stop_loss_price=snapshot.perp_price * 1.08,
                    metadata={
                        "arb_pair_id": pair_id,
                        "leg": "perp",
                        "delta_neutral": True,
                        "ann_funding_pct": round(ann_funding, 2),
                        "net_ann_yield_pct": round(net_ann_yield, 2),
                        "basis_pct": round(snapshot.basis_pct * 100.0, 4),
                    },
                ),
            ]

        return []

    def check_delta_rebalance(
        self,
        *,
        spot_instrument: Instrument,
        perp_instrument: Instrument,
        spot_position: Position | None,
        perp_position: Position | None,
        snapshot: BasisMarketSnapshot,
    ) -> list[Signal]:
        """Emit a corrective perp-leg signal if spot/perp notional delta drifts past threshold."""
        if spot_position is None or perp_position is None:
            return []
        spot_notional = spot_position.quantity * snapshot.spot_price * spot_instrument.contract_multiplier
        perp_notional = perp_position.quantity * snapshot.perp_price * perp_instrument.contract_multiplier
        gross = abs(spot_notional) + abs(perp_notional)
        if gross <= 0.0:
            return []
        net_delta = spot_notional + perp_notional
        drift_pct = abs(net_delta) / (gross / 2.0)
        if drift_pct <= self._config.max_delta_drift_pct:
            return []

        # Net long delta -> sell more perp; net short delta -> buy back perp
        action = SignalAction.SHORT if net_delta > 0 else SignalAction.LONG
        return [
            Signal(
                strategy_id=self.strategy_id,
                instrument=perp_instrument,
                action=action,
                timestamp=snapshot.timestamp_utc,
                target_risk_pct=self._config.leg_risk_pct * min(1.0, drift_pct),
                entry_price=snapshot.perp_price,
                metadata={
                    "leg": "perp",
                    "rebalance": True,
                    "delta_drift_pct": round(drift_pct * 100.0, 2),
                    "net_delta_usd": round(net_delta, 2),
                },
            )
        ]
