"""Frontier 3 — Dynamic BTCUSDT Crash-Beta Overlay Hedger.

Computes real-time net portfolio dollar BTC-beta across open positions:
    Net_Beta_USD = sum_{i != hedge_sym} (Signed_Notional_i * Beta_i)

When Deribit Options IV (``DVOL``) enters ``TAIL_STRESS`` while the portfolio carries
unhedged directional beta above ``min_hedge_notional_usd``, constructs an offsetting
``BTCUSDT`` perpetual hedge ``OrderRequest`` (and emits a ``reduce_only=True`` unwind
once ``DVOL`` normalizes or underlying altcoin positions close).

Safety invariant: EVERY hedge entry and unwind order MUST pass ``RiskManager.evaluate()``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from core.models import (
    AssetClass,
    Instrument,
    OrderRequest,
    OrderType,
    Position,
    Side,
    ensure_utc,
    utc_now,
)
from risk.manager import RiskDecision, RiskManager


DEFAULT_BTC_HEDGE_INSTRUMENT = Instrument(
    symbol="BTCUSDT",
    exchange="BYBIT",
    currency="USDT",
    asset_class=AssetClass.CRYPTO_PERP,
    tick_size=0.10,
    qty_step=0.001,
    min_qty=0.001,
)


class BetaHedgeConfig(BaseModel):
    """Configuration for the dynamic BTCUSDT crash-beta overlay hedge."""

    enabled: bool = Field(
        default=False,
        description="Master enable flag for automatic BTCUSDT crash-beta overlay hedging.",
    )
    hedge_ratio: float = Field(
        default=0.70,
        gt=0.0,
        le=1.0,
        description="Fraction of net unhedged portfolio dollar beta to neutralize during TAIL_STRESS.",
    )
    default_alt_beta: float = Field(
        default=1.15,
        ge=0.1,
        le=3.0,
        description="Fallback beta vs BTC when fewer than min_lookback_bars are available.",
    )
    min_lookback_bars: int = Field(default=24, ge=10, le=500)
    beta_lookback_bars: int = Field(default=72, ge=12, le=720)
    min_hedge_notional_usd: float = Field(
        default=15.0,
        ge=5.5,
        description="Minimum unhedged portfolio dollar beta required before opening a hedge.",
    )
    min_rebalance_delta_usd: float = Field(
        default=25.0,
        ge=5.5,
        description="Minimum dollar change required before adjusting an already-open hedge leg.",
    )
    hedge_stop_loss_pct: float = Field(
        default=0.04,
        gt=0.005,
        le=0.20,
        description="Protective server-side stop-loss distance (4%) attached to non-reduce-only hedge legs.",
    )
    trigger_regimes: tuple[str, ...] = ("TAIL_STRESS",)


@dataclass(frozen=True, slots=True)
class BetaHedgeSnapshot:
    """Telemetry snapshot of live portfolio dollar beta and active overlay hedge status."""

    unhedged_beta_usd: float
    current_hedge_usd: float
    net_hedged_beta_usd: float
    stress_active: bool
    hedge_active: bool
    dvol_regime: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "unhedged_beta_usd": round(self.unhedged_beta_usd, 2),
            "current_hedge_usd": round(self.current_hedge_usd, 2),
            "net_hedged_beta_usd": round(self.net_hedged_beta_usd, 2),
            "stress_active": self.stress_active,
            "hedge_active": self.hedge_active,
            "dvol_regime": self.dvol_regime,
        }


def estimate_asset_betas(
    bars_by_symbol: dict[str, pd.DataFrame],
    *,
    benchmark_symbol: str = "BTCUSDT",
    lookback: int = 72,
    min_bars: int = 24,
    default_beta: float = 1.15,
) -> dict[str, float]:
    """Compute causal rolling return betas vs ``benchmark_symbol`` (or equal-weight market proxy)."""
    ret_map: dict[str, pd.Series] = {}
    for sym, df in bars_by_symbol.items():
        if df is None or df.empty or "close" not in df.columns:
            continue
        tail = df.tail(lookback + 1)
        if len(tail) < min_bars + 1:
            continue
        if "timestamp" in tail.columns:
            s = pd.Series(tail["close"].to_numpy(dtype=float), index=pd.to_datetime(tail["timestamp"], utc=True))
        else:
            s = pd.Series(tail["close"].to_numpy(dtype=float))
        rets = s.pct_change().dropna()
        if len(rets) >= min_bars:
            ret_map[sym.upper()] = rets

    if not ret_map:
        return {}

    bench_key = benchmark_symbol.upper()
    if bench_key in ret_map:
        bench = ret_map[bench_key]
    else:
        aligned = pd.DataFrame(ret_map)
        bench = aligned.mean(axis=1).dropna()

    betas: dict[str, float] = {}
    for sym, series in ret_map.items():
        if sym == bench_key:
            betas[sym] = 1.0
            continue
        joined = pd.concat([series.rename("asset"), bench.rename("mkt")], axis=1).dropna()
        if len(joined) < min_bars:
            betas[sym] = default_beta
            continue
        mkt_arr = joined["mkt"].to_numpy(dtype=float)
        var_m = float(np.var(mkt_arr))
        if var_m <= 1e-12:
            betas[sym] = default_beta
            continue
        cov = float(np.cov(joined["asset"].to_numpy(dtype=float), mkt_arr, ddof=0)[0, 1])
        betas[sym] = float(np.clip(cov / var_m, 0.30, 2.50))
    return betas


class PortfolioBetaHedger:
    """Evaluates portfolio BTC-beta exposure and generates RiskManager-gated overlay hedge orders."""

    def __init__(
        self,
        risk_manager: RiskManager,
        config: BetaHedgeConfig | None = None,
        *,
        hedge_instrument: Instrument = DEFAULT_BTC_HEDGE_INSTRUMENT,
    ) -> None:
        self._risk = risk_manager
        self._config = config or BetaHedgeConfig()
        self._hedge_inst = hedge_instrument
        self._managed_hedge_active: bool = False
        self._latest_snapshot: BetaHedgeSnapshot = BetaHedgeSnapshot(
            unhedged_beta_usd=0.0,
            current_hedge_usd=0.0,
            net_hedged_beta_usd=0.0,
            stress_active=False,
            hedge_active=False,
            dvol_regime="UNKNOWN",
        )

    @property
    def config(self) -> BetaHedgeConfig:
        return self._config

    @property
    def hedge_instrument(self) -> Instrument:
        return self._hedge_inst

    @property
    def latest_snapshot(self) -> BetaHedgeSnapshot:
        return self._latest_snapshot

    def compute_unhedged_beta_usd(
        self,
        open_positions: list[Position],
        betas: dict[str, float] | None = None,
    ) -> tuple[float, Position | None]:
        """Return ``(unhedged_dollar_beta, current_hedge_position)``."""
        hedge_sym = self._hedge_inst.symbol.upper()
        beta_lookup = betas or {}
        unhedged_usd = 0.0
        hedge_pos: Position | None = None

        for pos in open_positions:
            if pos.is_flat:
                continue
            sym = pos.instrument.symbol.upper()
            ref_px = pos.market_price if pos.market_price > 0 else pos.avg_entry_price
            signed_notional = (
                (1.0 if pos.quantity > 0 else -1.0)
                * pos.instrument.notional_value(abs(pos.quantity), ref_px)
            )
            if sym == hedge_sym:
                hedge_pos = pos
                continue
            beta_i = float(beta_lookup.get(sym, self._config.default_alt_beta))
            unhedged_usd += signed_notional * beta_i

        return unhedged_usd, hedge_pos

    def evaluate_hedge(
        self,
        *,
        equity: float,
        open_positions: list[Position],
        hedge_mark_price: float,
        dvol_regime: str,
        bars_by_symbol: dict[str, pd.DataFrame] | None = None,
        now: datetime | None = None,
    ) -> tuple[OrderRequest | None, RiskDecision | None, BetaHedgeSnapshot]:
        """Compute portfolio beta snapshot and emit a RiskManager-gated hedge/unwind order if required."""
        ts = ensure_utc(now) if now is not None else utc_now()
        regime_norm = (dvol_regime or "UNKNOWN").strip().upper()
        stress_active = regime_norm in {r.upper() for r in self._config.trigger_regimes}

        betas = (
            estimate_asset_betas(
                bars_by_symbol,
                benchmark_symbol=self._hedge_inst.symbol,
                lookback=self._config.beta_lookback_bars,
                min_bars=self._config.min_lookback_bars,
                default_beta=self._config.default_alt_beta,
            )
            if bars_by_symbol
            else {}
        )
        unhedged_usd, hedge_pos = self.compute_unhedged_beta_usd(open_positions, betas)

        current_hedge_usd = 0.0
        if hedge_pos is not None and not hedge_pos.is_flat:
            px = hedge_mark_price if hedge_mark_price > 0 else (hedge_pos.market_price or hedge_pos.avg_entry_price)
            current_hedge_usd = (
                (1.0 if hedge_pos.quantity > 0 else -1.0)
                * hedge_pos.instrument.notional_value(abs(hedge_pos.quantity), px)
            )
        else:
            self._managed_hedge_active = False

        snap = BetaHedgeSnapshot(
            unhedged_beta_usd=unhedged_usd,
            current_hedge_usd=current_hedge_usd,
            net_hedged_beta_usd=unhedged_usd + current_hedge_usd,
            stress_active=stress_active,
            hedge_active=bool(self._managed_hedge_active and hedge_pos is not None and not hedge_pos.is_flat),
            dvol_regime=regime_norm,
        )
        self._latest_snapshot = snap

        if not self._config.enabled or hedge_mark_price <= 0 or equity <= 0:
            return None, None, snap

        # 1. Auto-Unwind when stress ends OR underlying altcoin positions have closed
        should_unwind = (not stress_active) or (abs(unhedged_usd) < self._config.min_hedge_notional_usd * 0.5)
        if should_unwind:
            if self._managed_hedge_active and hedge_pos is not None and not hedge_pos.is_flat:
                qty = self._hedge_inst.round_qty(abs(hedge_pos.quantity))
                if qty >= self._hedge_inst.effective_min_qty:
                    unwind_side = Side.BUY if hedge_pos.quantity < 0 else Side.SELL
                    order = OrderRequest(
                        instrument=self._hedge_inst,
                        side=unwind_side,
                        order_type=OrderType.MARKET,
                        quantity=qty,
                        reduce_only=True,
                        strategy_id="risk_beta_hedge",
                        timestamp=ts,
                        metadata={"reason": "beta_hedge_unwind", "dvol_regime": regime_norm},
                    )
                    decision = self._risk.evaluate(
                        order,
                        equity=equity,
                        open_positions=open_positions,
                        mark_price=hedge_mark_price,
                        now=ts,
                    )
                    if decision.approved:
                        self._managed_hedge_active = False
                    return (order if decision.approved else None), decision, snap
            return None, None, snap

        # 2. TAIL_STRESS Active: size offsetting BTCUSDT hedge within RiskManager caps
        if abs(unhedged_usd) < self._config.min_hedge_notional_usd:
            return None, None, snap

        # Cap desired hedge notional to per-symbol max notional and remaining portfolio leverage headroom
        max_sym_notional = self._risk.effective_max_position_notional(equity)
        gross_open = sum(p.notional_value for p in open_positions if not p.is_flat and p.instrument.symbol.upper() != self._hedge_inst.symbol.upper())
        max_gross = equity * self._risk.config.max_portfolio_leverage * 0.98
        lev_headroom = max(0.0, max_gross - gross_open)
        cap_usd = min(max_sym_notional, lev_headroom)
        if cap_usd < self._config.min_hedge_notional_usd:
            return None, None, snap

        raw_target_usd = -self._config.hedge_ratio * unhedged_usd
        desired_hedge_usd = float(np.clip(raw_target_usd, -cap_usd, cap_usd))
        delta_usd = desired_hedge_usd - current_hedge_usd

        min_trigger = (
            self._config.min_rebalance_delta_usd
            if (hedge_pos is not None and not hedge_pos.is_flat)
            else self._config.min_hedge_notional_usd
        )
        if abs(delta_usd) < min_trigger:
            return None, None, snap

        side = Side.SELL if delta_usd < 0 else Side.BUY
        raw_qty = abs(delta_usd) / (hedge_mark_price * self._hedge_inst.contract_multiplier)
        qty = self._hedge_inst.round_qty(raw_qty)
        if qty < self._hedge_inst.effective_min_qty:
            return None, None, snap

        # Ensure rounded qty never exceeds cap_usd
        if abs(current_hedge_usd) + self._hedge_inst.notional_value(qty, hedge_mark_price) > cap_usd * 1.0001:
            return None, None, snap

        sl_px = (
            round(hedge_mark_price * (1.0 + self._config.hedge_stop_loss_pct), 2)
            if side == Side.SELL
            else round(hedge_mark_price * (1.0 - self._config.hedge_stop_loss_pct), 2)
        )
        order = OrderRequest(
            instrument=self._hedge_inst,
            side=side,
            order_type=OrderType.MARKET,
            quantity=qty,
            stop_loss=sl_px,
            reduce_only=False,
            strategy_id="risk_beta_hedge",
            timestamp=ts,
            metadata={
                "reason": "tail_stress_beta_hedge",
                "dvol_regime": regime_norm,
                "unhedged_beta_usd": round(unhedged_usd, 2),
            },
        )
        decision = self._risk.evaluate(
            order,
            equity=equity,
            open_positions=open_positions,
            mark_price=hedge_mark_price,
            now=ts,
        )
        if decision.approved:
            self._managed_hedge_active = True
            snap = BetaHedgeSnapshot(
                unhedged_beta_usd=unhedged_usd,
                current_hedge_usd=current_hedge_usd,
                net_hedged_beta_usd=unhedged_usd + desired_hedge_usd,
                stress_active=True,
                hedge_active=True,
                dvol_regime=regime_norm,
            )
            self._latest_snapshot = snap
        return (order if decision.approved else None), decision, snap
