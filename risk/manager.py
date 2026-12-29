"""Mandatory RiskManager gate that every order must pass before reaching any broker."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field, model_validator

from config.settings import Settings
from core.models import (
    AssetClass,
    Instrument,
    OrderRequest,
    OrderResult,
    OrderType,
    Position,
    Side,
    Signal,
    SignalAction,
    ensure_utc,
    utc_now,
)


class RiskRejectionError(RuntimeError):
    """Raised when an order fails a mandatory RiskManager gate check."""


class RiskConfig(BaseModel):
    """Configurable risk limits for both backtesting and live/paper execution."""

    max_risk_per_trade_pct: float = Field(default=0.01, gt=0.0, le=0.25)
    max_position_notional_usd: float = Field(default=25_000.0, gt=0.0)
    max_position_equity_pct: float | None = Field(
        default=None,
        gt=0.0,
        le=5.0,
        description="Dynamic equity-based cap per symbol (auto-compounds with account balance).",
    )
    max_portfolio_leverage: float = Field(default=6.0, gt=0.0)
    max_daily_drawdown_pct: float = Field(default=0.02, gt=0.0, le=0.50)
    max_open_positions: int = Field(default=5, ge=1)
    duplicate_order_window_seconds: int = Field(default=30, ge=0)
    soft_drawdown_throttle_pct: float = Field(default=0.08, gt=0.0, le=0.50)
    throttle_scale: float = Field(default=0.5, gt=0.0, le=1.0)
    max_correlation: float = Field(default=0.75, gt=0.0, le=1.0)
    correlation_scale: float = Field(default=0.5, gt=0.0, le=1.0)
    max_same_direction_positions: int | None = Field(default=None, ge=1)
    max_spread_bps: float = Field(default=35.0, gt=0.0)
    max_adverse_funding_rate: float = Field(default=0.0005, gt=0.0)
    max_stop_distance_pct: float = Field(
        default=0.30,
        gt=0.02,
        le=1.0,
        description="Reject new entries whose initial 1R stop distance exceeds 30% (impossible-R capitulation blow-off guard).",
    )
    vol_target_enabled: bool = Field(default=True)
    target_annual_vol: float = Field(default=0.80, gt=0.05, le=3.0)
    kelly_fraction: float = Field(default=0.25, gt=0.0, le=1.0)
    kelly_payoff_ratio: float = Field(default=1.65, gt=0.1, le=10.0)
    allow_beta_hedge_overlay_slot: bool = Field(
        default=True,
        description="Permit at most 1 verified counter-directional risk_beta_hedge leg above max_open_positions (still bounded by leverage & notional caps).",
    )

    @property
    def max_daily_loss_pct(self) -> float:
        return self.max_daily_drawdown_pct

    @model_validator(mode="before")
    @classmethod
    def _accept_max_daily_loss_alias(cls, data: Any) -> Any:
        if isinstance(data, dict) and "max_daily_loss_pct" in data and "max_daily_drawdown_pct" not in data:
            copied = dict(data)
            copied["max_daily_drawdown_pct"] = copied.pop("max_daily_loss_pct")
            return copied
        return data

    @classmethod
    def from_settings(cls, settings: Settings) -> "RiskConfig":
        return cls(
            max_risk_per_trade_pct=settings.risk_max_risk_per_trade_pct,
            max_position_notional_usd=settings.risk_max_position_notional_usd,
            max_position_equity_pct=settings.risk_max_position_equity_pct,
            max_portfolio_leverage=settings.risk_max_portfolio_leverage,
            max_daily_drawdown_pct=settings.risk_max_daily_drawdown_pct,
            max_open_positions=settings.risk_max_open_positions,
            duplicate_order_window_seconds=settings.risk_duplicate_order_window_seconds,
            soft_drawdown_throttle_pct=settings.risk_soft_drawdown_throttle_pct,
            throttle_scale=settings.risk_throttle_scale,
            max_correlation=settings.risk_max_correlation,
            correlation_scale=settings.risk_correlation_scale,
            max_same_direction_positions=settings.risk_max_same_direction_positions,
            max_spread_bps=settings.risk_max_spread_bps,
            max_adverse_funding_rate=settings.risk_max_adverse_funding_rate,
            vol_target_enabled=settings.risk_vol_target_enabled,
            target_annual_vol=settings.risk_target_annual_vol,
            kelly_fraction=settings.risk_kelly_fraction,
            kelly_payoff_ratio=settings.risk_kelly_payoff_ratio,
        )


class RiskDecision(BaseModel):
    """Outcome of a RiskManager evaluation."""

    approved: bool
    reason: str
    order: OrderRequest | None = None


class RiskManager:
    """Central pre-trade risk gate.

    Enforces:
    1. Position sizing from equity, risk_per_trade_pct, and stop-loss distance (floored to qty_step).
    2. Per-symbol notional exposure cap and total portfolio leverage cap.
    3. Daily loss kill switch tracking realized + unrealized PnL (blocks new entries and can
       cancel all open orders + flatten open positions via ``enforce_kill_switch``).
    4. Idempotency guard blocking duplicate ``client_order_id``, duplicate signals within the
       same bar timestamp, and identical orders within ``duplicate_order_window_seconds``.
    """

    def __init__(self, config: RiskConfig) -> None:
        self._config = config
        self._current_utc_day: date | None = None
        self._daily_start_equity: float | None = None
        self._daily_realized_pnl: float = 0.0
        self._daily_unrealized_pnl: float = 0.0
        self._kill_switch_active: bool = False
        self._kill_switch_reason: str = ""
        self._peak_equity: float = 0.0
        self._last_equity: float = 0.0
        self._throttle_active: bool = False

        self._seen_client_order_ids: set[str] = set()
        self._seen_bar_keys: set[tuple[str, AssetClass, Side, bool, datetime]] = set()
        self._recent_fingerprints: dict[tuple[str, AssetClass, Side, float, bool], datetime] = {}

    @property
    def config(self) -> RiskConfig:
        return self._config

    @property
    def kill_switch_active(self) -> bool:
        return self._kill_switch_active

    @property
    def kill_switch_reason(self) -> str:
        return self._kill_switch_reason

    @property
    def daily_total_pnl(self) -> float:
        return self._daily_realized_pnl + self._daily_unrealized_pnl

    @property
    def peak_equity(self) -> float:
        return self._peak_equity

    @property
    def current_peak_drawdown(self) -> float:
        if self._peak_equity <= 0 or self._last_equity <= 0:
            return 0.0
        return max(0.0, (self._peak_equity - self._last_equity) / self._peak_equity)

    @property
    def throttle_active(self) -> bool:
        return self._throttle_active

    @property
    def current_risk_scale(self) -> float:
        return self._config.throttle_scale if self._throttle_active else 1.0

    def update_equity(self, equity: float, now: datetime | None = None) -> bool:
        """Update equity tracking for the current UTC day, soft drawdown throttle, and kill switch."""
        ts = ensure_utc(now) if now is not None else utc_now()
        today = ts.date()

        if equity > 0:
            self._last_equity = equity
            if equity > self._peak_equity:
                self._peak_equity = equity
            peak_dd = (self._peak_equity - equity) / self._peak_equity
            if peak_dd >= self._config.soft_drawdown_throttle_pct:
                self._throttle_active = True
            elif peak_dd <= self._config.soft_drawdown_throttle_pct * 0.5:
                self._throttle_active = False

        if self._current_utc_day != today:
            self._current_utc_day = today
            self._daily_start_equity = equity
            self._daily_realized_pnl = 0.0
            self._daily_unrealized_pnl = 0.0
            self._kill_switch_active = False
            self._kill_switch_reason = ""
            return False

        if self._daily_start_equity is None or self._daily_start_equity <= 0:
            self._daily_start_equity = equity
            return self._kill_switch_active

        drawdown = (self._daily_start_equity - equity) / self._daily_start_equity
        if drawdown >= self._config.max_daily_drawdown_pct and not self._kill_switch_active:
            self._kill_switch_active = True
            self._kill_switch_reason = (
                f"Daily drawdown {drawdown:.2%} >= limit {self._config.max_daily_drawdown_pct:.2%} "
                f"(start={self._daily_start_equity:.2f}, current={equity:.2f})"
            )
        return self._kill_switch_active

    def update_daily_pnl(
        self,
        *,
        daily_start_equity: float,
        realized_pnl: float,
        unrealized_pnl: float,
        now: datetime | None = None,
    ) -> bool:
        """Track realized + unrealized daily PnL and trip kill switch if loss breaches limit."""
        ts = ensure_utc(now) if now is not None else utc_now()
        today = ts.date()
        if self._current_utc_day != today:
            self._current_utc_day = today
            self._daily_start_equity = daily_start_equity
            self._kill_switch_active = False
            self._kill_switch_reason = ""
        elif self._daily_start_equity is None or self._daily_start_equity <= 0:
            self._daily_start_equity = daily_start_equity

        self._daily_realized_pnl = realized_pnl
        self._daily_unrealized_pnl = unrealized_pnl
        current_equity = self._daily_start_equity + realized_pnl + unrealized_pnl
        return self.update_equity(current_equity, now=ts)

    def trip_kill_switch(self, reason: str) -> None:
        self._kill_switch_active = True
        self._kill_switch_reason = reason

    def reset_kill_switch(self, new_start_equity: float | None = None) -> None:
        self._kill_switch_active = False
        self._kill_switch_reason = ""
        self._daily_realized_pnl = 0.0
        self._daily_unrealized_pnl = 0.0
        if new_start_equity is not None:
            self._daily_start_equity = new_start_equity

    def export_runtime_state(self) -> dict[str, Any]:
        """Serialize daily kill-switch baseline and peak-drawdown state for crash/restart persistence."""
        return {
            "utc_day": self._current_utc_day.isoformat() if self._current_utc_day else None,
            "daily_start_equity": self._daily_start_equity,
            "peak_equity": self._peak_equity,
            "last_equity": self._last_equity,
            "throttle_active": self._throttle_active,
            "soft_drawdown_throttle_pct": self._config.soft_drawdown_throttle_pct,
            "kill_switch_active": self._kill_switch_active,
            "kill_switch_reason": self._kill_switch_reason,
        }

    def restore_runtime_state(self, payload: dict[str, Any] | None, *, now: datetime | None = None) -> None:
        """Restore persisted risk state; preserves peak equity always and daily baseline on the same UTC day."""
        if not isinstance(payload, dict):
            return
        ts = ensure_utc(now) if now is not None else utc_now()
        today_iso = ts.date().isoformat()

        peak = float(payload.get("peak_equity") or 0.0)
        if peak > self._peak_equity:
            self._peak_equity = peak
        last_eq = float(payload.get("last_equity") or 0.0)
        if last_eq > 0 and self._last_equity <= 0:
            self._last_equity = last_eq
        if payload.get("throttle_active") is not None:
            restored_thr = bool(payload["throttle_active"])
            saved_thr_cfg = payload.get("soft_drawdown_throttle_pct")
            cur_dd = self.current_peak_drawdown
            # If user raised soft_drawdown_throttle_pct above current drawdown, clear stale legacy throttle
            if (
                restored_thr
                and (saved_thr_cfg is None or float(saved_thr_cfg) != self._config.soft_drawdown_throttle_pct)
                and cur_dd < self._config.soft_drawdown_throttle_pct
            ):
                self._throttle_active = False
            else:
                self._throttle_active = restored_thr

        if payload.get("utc_day") == today_iso:
            d_start = payload.get("daily_start_equity")
            if d_start is not None and float(d_start) > 0:
                self._current_utc_day = ts.date()
                self._daily_start_equity = float(d_start)
            if payload.get("kill_switch_active"):
                self._kill_switch_active = True
                self._kill_switch_reason = str(payload.get("kill_switch_reason") or "Restored active kill switch")

    @staticmethod
    def build_flatten_orders(
        open_positions: list[Position],
        *,
        now: datetime | None = None,
    ) -> list[OrderRequest]:
        """Generate ``reduce_only=True`` market orders to flatten all non-flat open positions."""
        ts = ensure_utc(now) if now is not None else utc_now()
        orders: list[OrderRequest] = []
        for pos in open_positions:
            if pos.is_flat:
                continue
            qty = pos.instrument.round_qty(abs(pos.quantity))
            if qty <= 0:
                continue
            side = Side.SELL if pos.quantity > 0 else Side.BUY
            orders.append(
                OrderRequest(
                    instrument=pos.instrument,
                    side=side,
                    order_type=OrderType.MARKET,
                    quantity=qty,
                    reduce_only=True,
                    strategy_id="risk_kill_switch",
                    timestamp=ts,
                    metadata={"reason": "kill_switch_flatten"},
                )
            )
        return orders

    async def enforce_kill_switch(
        self,
        broker: Any,
        *,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Cancel all open orders and flatten all open positions on ``broker`` when kill switch trips."""
        if not self._kill_switch_active:
            return {"kill_switch_active": False, "cancelled_orders": 0, "flattened_orders": []}

        cancelled = await broker.cancel_all_orders(None)
        positions = await broker.get_positions()
        flatten_orders = self.build_flatten_orders(positions, now=now)

        results: list[OrderResult] = []
        for order in flatten_orders:
            res = await broker.place_order(order)
            results.append(res)

        return {
            "kill_switch_active": True,
            "reason": self._kill_switch_reason,
            "cancelled_orders": cancelled,
            "flattened_orders": results,
        }

    def effective_max_position_notional(self, equity: float) -> float:
        """Compute dynamic per-symbol notional cap (auto-compounds with equity when configured)."""
        cap = self._config.max_position_notional_usd
        if self._config.max_position_equity_pct is not None and equity > 0:
            cap = min(cap, equity * self._config.max_position_equity_pct)
        return cap

    def calculate_position_size(
        self,
        *,
        equity: float,
        entry_price: float,
        stop_loss: float | None,
        instrument: Instrument,
        risk_per_trade_pct: float | None = None,
        size_multiplier: float = 1.0,
    ) -> float:
        """Compute rounded order quantity bounded by risk-per-trade, throttle, and notional cap.

        Returns ``0.0`` if the computed quantity falls below ``instrument.effective_min_qty``.
        """
        if equity <= 0 or entry_price <= 0 or size_multiplier <= 0:
            return 0.0

        effective_scale = self.current_risk_scale * size_multiplier
        eff_risk_pct = (
            min(risk_per_trade_pct, self._config.max_risk_per_trade_pct)
            if risk_per_trade_pct is not None
            else self._config.max_risk_per_trade_pct
        )
        hard_notional_cap = self.effective_max_position_notional(equity)
        notional_cap = min(hard_notional_cap, hard_notional_cap * effective_scale)
        notional_cap_qty = notional_cap / (entry_price * instrument.contract_multiplier)

        risk_per_unit = 0.0
        if stop_loss is not None and stop_loss > 0 and abs(entry_price - stop_loss) > 0:
            stop_dist_pct = abs(entry_price - stop_loss) / entry_price
            if stop_dist_pct > self._config.max_stop_distance_pct:
                return 0.0
            risk_dollars = equity * eff_risk_pct * effective_scale
            risk_per_unit = abs(entry_price - stop_loss) * instrument.contract_multiplier
            risk_based_qty = risk_dollars / risk_per_unit
            raw_qty = min(risk_based_qty, notional_cap_qty)
        else:
            raw_qty = notional_cap_qty

        qty = instrument.round_qty(raw_qty)
        # Enforce Bybit linear perp $5.00 minimum order notional cleanly before submission,
        # WITHOUT ever letting the $5.50 minimum lot override the account's max dollar stop risk!
        if instrument.asset_class == AssetClass.CRYPTO_PERP and equity >= 8.0 and qty > 0:
            min_notional_usd = 5.50
            unit_notional = entry_price * instrument.contract_multiplier
            if qty * unit_notional < min_notional_usd:
                step = max(instrument.qty_step, 1e-8)
                min_lot_qty = instrument.round_qty(((min_notional_usd / unit_notional) // step + 1) * step)
                max_allowed_risk_usd = equity * max(self._config.max_risk_per_trade_pct * 1.25, 0.02)
                within_notional = min_lot_qty * unit_notional <= self.effective_max_position_notional(equity) * 1.0001
                within_risk = (risk_per_unit <= 0.0) or (min_lot_qty * risk_per_unit <= max_allowed_risk_usd)
                if within_notional and within_risk:
                    qty = min_lot_qty
                else:
                    return 0.0
        return qty

    def compute_correlation_scale(
        self,
        *,
        candidate_returns: pd.Series,
        open_returns: dict[str, pd.Series],
        candidate_side: Side,
        open_positions: list[Position],
        min_periods: int = 15,
    ) -> tuple[float, float]:
        """Scale down new entries that are highly correlated with existing same-direction positions."""
        if candidate_returns.empty or not open_returns:
            return 1.0, 0.0

        max_corr = 0.0
        for pos in open_positions:
            if pos.is_flat:
                continue
            same_dir = (candidate_side == Side.BUY and pos.quantity > 0) or (
                candidate_side == Side.SELL and pos.quantity < 0
            )
            if not same_dir:
                continue
            other = open_returns.get(pos.instrument.symbol)
            if other is None or other.empty:
                continue
            joined = pd.concat([candidate_returns.rename("a"), other.rename("b")], axis=1).dropna()
            if len(joined) < min_periods:
                continue
            corr = float(joined["a"].corr(joined["b"]))
            if pd.notna(corr) and corr > max_corr:
                max_corr = corr

        if max_corr >= self._config.max_correlation:
            return self._config.correlation_scale, max_corr
        return 1.0, max_corr

    def compute_vol_target_scale(
        self,
        returns: pd.Series,
        *,
        periods_per_year: float = 8760.0,
        min_periods: int = 20,
        min_scale: float = 0.50,
        max_scale: float = 1.35,
    ) -> tuple[float, float]:
        """Volatility-Targeted Risk Parity multiplier: equalizes dollar volatility across assets.

        Returns ``(scale, annualized_vol)``. Quiet assets scale up slightly (up to ``max_scale``),
        while hyper-volatile altcoins scale down (to ``min_scale``).
        """
        if not self._config.vol_target_enabled or returns.empty or len(returns) < min_periods:
            return 1.0, 0.0
        vol_step = float(returns.std(ddof=1))
        if not pd.notna(vol_step) or vol_step <= 1e-9:
            return 1.0, 0.0
        ann_vol = vol_step * (periods_per_year ** 0.5)
        raw_scale = self._config.target_annual_vol / ann_vol
        scale = max(min_scale, min(max_scale, raw_scale))
        return round(scale, 4), round(ann_vol, 4)

    def compute_fractional_kelly_scale(
        self,
        win_prob: float,
        *,
        payoff_ratio: float | None = None,
        kelly_fraction: float | None = None,
        min_scale: float = 0.50,
        max_scale: float = 1.30,
    ) -> float:
        """Compute Fractional Kelly conviction multiplier from calibrated ``P(win)`` and payoff ratio ``b``.

        Formula: ``f* = (p * b - (1 - p)) / b``, scaled by ``kelly_fraction`` (default 0.25 Quarter-Kelly)
        and normalized to ``max_risk_per_trade_pct``. Returns ``0.0`` if expected edge is non-positive.
        """
        p = max(0.0, min(1.0, float(win_prob)))
        b = float(payoff_ratio if payoff_ratio is not None else self._config.kelly_payoff_ratio)
        kf = float(kelly_fraction if kelly_fraction is not None else self._config.kelly_fraction)
        if b <= 0.0 or kf <= 0.0:
            return 1.0
        full_kelly = (p * b - (1.0 - p)) / b
        if full_kelly <= 0.0:
            return 0.0
        target_risk = full_kelly * kf
        base_risk = max(self._config.max_risk_per_trade_pct, 1e-6)
        return round(max(min_scale, min(max_scale, target_risk / base_risk)), 4)

    def check_microstructure(
        self,
        *,
        side: Side,
        spread_bps: float | None = None,
        funding_rate: float | None = None,
    ) -> tuple[bool, str]:
        """Pre-trade liquidity and funding-rate sanity gate."""
        if spread_bps is not None and spread_bps > self._config.max_spread_bps:
            return (
                False,
                f"WIDE_SPREAD: {spread_bps:.1f} bps > limit {self._config.max_spread_bps:.1f} bps",
            )
        if funding_rate is not None:
            adverse = funding_rate if side == Side.BUY else -funding_rate
            if adverse > self._config.max_adverse_funding_rate:
                return (
                    False,
                    f"ADVERSE_FUNDING: paying {adverse * 100:.4f}%/8h > limit "
                    f"{self._config.max_adverse_funding_rate * 100:.4f}%/8h",
                )
        return True, "OK"

    def build_order_from_signal(
        self,
        signal: Signal,
        *,
        equity: float,
        mark_price: float,
        current_position: Position | None = None,
        size_multiplier: float = 1.0,
    ) -> OrderRequest | None:
        """Translate a pure strategy ``Signal`` into a sized ``OrderRequest``."""
        instrument = signal.instrument
        price = signal.entry_price or mark_price

        if signal.action in {SignalAction.EXIT, SignalAction.FLAT}:
            if current_position is None or current_position.is_flat:
                return None
            side = Side.SELL if current_position.quantity > 0 else Side.BUY
            qty = instrument.round_qty(abs(current_position.quantity))
            if qty <= 0:
                return None
            return OrderRequest(
                instrument=instrument,
                side=side,
                quantity=qty,
                order_type=OrderType.MARKET,
                reduce_only=True,
                strategy_id=signal.strategy_id,
                timestamp=signal.timestamp,
                metadata={"signal_action": signal.action.value, **signal.metadata},
            )

        if signal.action in {SignalAction.LONG, SignalAction.SHORT}:
            qty = self.calculate_position_size(
                equity=equity,
                entry_price=price,
                stop_loss=signal.stop_loss_price,
                instrument=instrument,
                risk_per_trade_pct=signal.target_risk_pct,
                size_multiplier=size_multiplier,
            )
            if qty <= 0:
                return None
            side = Side.BUY if signal.action == SignalAction.LONG else Side.SELL
            return OrderRequest(
                instrument=instrument,
                side=side,
                quantity=qty,
                order_type=OrderType.MARKET,
                stop_loss=signal.stop_loss_price,
                take_profit=signal.take_profit,
                reduce_only=False,
                strategy_id=signal.strategy_id,
                timestamp=signal.timestamp,
                metadata={
                    "signal_action": signal.action.value,
                    "stop_loss": signal.stop_loss_price,
                    "take_profit": signal.take_profit,
                    **signal.metadata,
                },
            )

        return None

    def _prune_recent_orders(self, now: datetime) -> None:
        cutoff = now - timedelta(seconds=self._config.duplicate_order_window_seconds)
        expired = [k for k, ts in self._recent_fingerprints.items() if ts < cutoff]
        for key in expired:
            self._recent_fingerprints.pop(key, None)

    def evaluate(
        self,
        order: OrderRequest,
        *,
        equity: float,
        open_positions: list[Position],
        mark_price: float,
        now: datetime | None = None,
    ) -> RiskDecision:
        """Validate an order against all risk rules. Every order must pass this gate."""
        ts = ensure_utc(now) if now is not None else ensure_utc(order.timestamp)
        bar_ts = ensure_utc(order.timestamp)
        self.update_equity(equity, now=ts)

        # 1. Minimum tradable quantity check
        rounded_qty = order.instrument.round_qty(order.quantity)
        if rounded_qty < order.instrument.effective_min_qty:
            return RiskDecision(
                approved=False,
                reason=(
                    f"BELOW_MIN_QTY: quantity={order.quantity} rounds to {rounded_qty} "
                    f"< min_qty={order.instrument.effective_min_qty}"
                ),
            )

        # 2. Kill switch check (reduce-only exits remain permitted to flatten risk)
        if self._kill_switch_active and not order.reduce_only:
            return RiskDecision(
                approved=False,
                reason=f"KILL_SWITCH_ACTIVE: {self._kill_switch_reason}",
            )

        # 3. Idempotency guard: client_order_id + same-bar duplicate + rolling cooldown window
        if order.client_order_id in self._seen_client_order_ids:
            return RiskDecision(
                approved=False,
                reason=f"DUPLICATE_CLIENT_ORDER_ID: {order.client_order_id}",
            )

        bar_key = (
            order.instrument.symbol,
            order.instrument.asset_class,
            order.side,
            order.reduce_only,
            bar_ts,
        )
        if bar_key in self._seen_bar_keys:
            return RiskDecision(
                approved=False,
                reason=(
                    f"DUPLICATE_BAR_SIGNAL: duplicate order for {order.instrument.symbol} "
                    f"at bar timestamp {bar_ts.isoformat()}"
                ),
            )

        self._prune_recent_orders(ts)
        fingerprint = (
            order.instrument.symbol,
            order.instrument.asset_class,
            order.side,
            round(order.quantity, 8),
            order.reduce_only,
        )
        if self._config.duplicate_order_window_seconds > 0 and fingerprint in self._recent_fingerprints:
            return RiskDecision(
                approved=False,
                reason=(
                    f"DUPLICATE_ORDER_WINDOW: identical order for {order.instrument.symbol} "
                    f"submitted within {self._config.duplicate_order_window_seconds}s"
                ),
            )

        # 4. Open positions count limit & directional concentration cap (for new non-reduce-only symbols)
        active_positions = [p for p in open_positions if not p.is_flat]
        active_symbols = {p.instrument.symbol for p in active_positions}
        net_other_signed_notional = sum(
            (1.0 if p.quantity > 0 else -1.0) * p.notional_value
            for p in active_positions
            if p.instrument.symbol != order.instrument.symbol
        )
        is_verified_counter_hedge = (
            self._config.allow_beta_hedge_overlay_slot
            and order.strategy_id == "risk_beta_hedge"
            and len(active_symbols) <= self._config.max_open_positions
            and (
                (order.side == Side.SELL and net_other_signed_notional > 0.0)
                or (order.side == Side.BUY and net_other_signed_notional < 0.0)
            )
        )
        if not order.reduce_only and order.instrument.symbol not in active_symbols and not is_verified_counter_hedge:
            if len(active_symbols) >= self._config.max_open_positions:
                return RiskDecision(
                    approved=False,
                    reason=(
                        f"MAX_OPEN_POSITIONS: {len(active_symbols)} >= "
                        f"{self._config.max_open_positions}"
                    ),
                )
            if self._config.max_same_direction_positions is not None:
                same_dir_count = sum(
                    1
                    for p in active_positions
                    if (order.side == Side.BUY and p.quantity > 0)
                    or (order.side == Side.SELL and p.quantity < 0)
                )
                if same_dir_count >= self._config.max_same_direction_positions:
                    return RiskDecision(
                        approved=False,
                        reason=(
                            f"MAX_SAME_DIRECTION_POSITIONS: {same_dir_count} >= "
                            f"{self._config.max_same_direction_positions} ({order.side.value})"
                        ),
                    )

        # 5. Per-symbol notional exposure cap & blown-out stop-distance sanity gate
        ref_price = order.limit_price or mark_price
        if (
            not order.reduce_only
            and order.stop_loss is not None
            and order.stop_loss > 0
            and ref_price > 0
        ):
            stop_dist_pct = abs(ref_price - order.stop_loss) / ref_price
            if stop_dist_pct > self._config.max_stop_distance_pct:
                return RiskDecision(
                    approved=False,
                    reason=(
                        f"BLOWN_OUT_STOP: stop_dist={stop_dist_pct:.1%} > "
                        f"limit={self._config.max_stop_distance_pct:.1%}"
                    ),
                )
        proposed_notional = order.instrument.notional_value(order.quantity, ref_price)
        if not order.reduce_only:
            existing_symbol_notional = sum(
                p.notional_value
                for p in active_positions
                if p.instrument.symbol == order.instrument.symbol
            )
            total_symbol_notional = existing_symbol_notional + proposed_notional
            notional_limit = self.effective_max_position_notional(equity)
            if total_symbol_notional > notional_limit * 1.0001:
                return RiskDecision(
                    approved=False,
                    reason=(
                        f"MAX_NOTIONAL_EXCEEDED: symbol_notional={total_symbol_notional:.2f} > "
                        f"limit={notional_limit:.2f}"
                    ),
                )

            # 6. Total portfolio leverage cap
            if equity <= 0:
                return RiskDecision(approved=False, reason="INVALID_EQUITY: equity <= 0")
            total_portfolio_notional = sum(p.notional_value for p in active_positions) + proposed_notional
            resulting_leverage = total_portfolio_notional / equity
            if resulting_leverage > self._config.max_portfolio_leverage * 1.0001:
                return RiskDecision(
                    approved=False,
                    reason=(
                        f"MAX_PORTFOLIO_LEVERAGE_EXCEEDED: leverage={resulting_leverage:.2f}x > "
                        f"limit={self._config.max_portfolio_leverage:.2f}x"
                    ),
                )

        # Approved: register in idempotency stores
        self._seen_client_order_ids.add(order.client_order_id)
        self._seen_bar_keys.add(bar_key)
        if self._config.duplicate_order_window_seconds > 0:
            self._recent_fingerprints[fingerprint] = ts

        return RiskDecision(approved=True, reason="APPROVED", order=order)
