"""Dynamic BBO-pegged PostOnly maker execution engine with toxicity & queue-evaporation protection."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from pydantic import BaseModel, Field

from core.models import (
    MicrostructureState,
    OrderBookSnapshot,
    OrderRequest,
    OrderResult,
    OrderStatus,
    OrderType,
    Side,
    TimeInForce,
)

logger = logging.getLogger(__name__)


class MakerExecutionConfig(BaseModel):
    """Configuration for Dynamic BBO-Pegged PostOnly maker execution."""

    enabled: bool = True
    timeout_seconds: float = Field(default=45.0, gt=0.0)
    poll_interval_seconds: float = Field(default=0.5, gt=0.0)
    max_chase_bps: float = Field(
        default=16.0,
        ge=0.0,
        description="Maximum basis points to chase moving BBO via amend_order from initial anchor price.",
    )
    max_amends: int = Field(default=10, ge=0)
    min_queue_volume_ratio: float = Field(
        default=0.20,
        ge=0.0,
        le=1.0,
        description="Pull resting quote if queue volume at our price collapses below this fraction of initial queue.",
    )
    max_toxicity_score: float = Field(
        default=0.75,
        gt=0.0,
        le=1.0,
        description="Pull resting quote immediately if MicrostructureState.toxicity_score >= this threshold.",
    )
    max_adverse_lead_lag_bps: float = Field(
        default=16.0,
        gt=0.0,
        description="Pull resting quote immediately if external reference venue moves against us by >= this bps.",
    )
    max_adverse_ofi: float = Field(
        default=0.70,
        gt=0.0,
        le=1.0,
        description="Pull resting quote if multi-level CKS Order Flow Imbalance dumps against our side by >= this magnitude.",
    )
    max_hawkes_intensity: float = Field(
        default=2.50,
        gt=0.0,
        description="Pull resting quote during an active self-exciting Hawkes liquidation cascade.",
    )
    fallback_to_market_on_exit: bool = True
    fallback_to_market_on_entry: bool = False
    max_entry_fallback_slippage_bps: float = Field(
        default=25.0,
        ge=0.0,
        description="Maximum adverse drift (bps) from initial anchor allowed when falling back to IOC after a clean maker timeout.",
    )
    enable_expected_alpha_ioc: bool = Field(
        default=True,
        description="Route high-conviction entries via IOC when expected alpha exceeds 2x taker cost + runaway drift.",
    )
    taker_fee_bps: float = Field(default=5.5, ge=0.0)
    inventory_skew_bps: float = Field(
        default=1.5,
        ge=0.0,
        description="Avellaneda-Stoikov inventory/adverse-flow skew applied to passive PostOnly quotes (bps).",
    )


class MakerOrderExecutor:
    """Dynamic BBO-Pegged Maker Execution Engine.

    - Posts ``LIMIT`` ``PostOnly`` (``GTX``) at top-of-book (``best_bid`` for BUY, ``best_ask`` for SELL).
    - Tracks live ``OrderBookSnapshot`` & ``MicrostructureState`` while resting:
      1. **Dynamic BBO Chasing:** When BBO moves within ``max_chase_bps`` of the initial anchor,
         amends the resting order in-place via ``broker.amend_order(...)`` (never crossing the spread).
         If a ``risk_manager`` is supplied, amended child orders are validated against risk limits.
      2. **Queue-Evaporation Pull:** If resting volume at our price level collapses below
         ``min_queue_volume_ratio`` of the initial queue, cancels immediately to avoid adverse selection.
      3. **Toxicity & Lead-Lag Pull:** If ``toxicity_score >= max_toxicity_score`` or external
         venue lead-lag dislocation moves adversely by ``>= max_adverse_lead_lag_bps``, cancels immediately.
    - Only falls back to IOC/taker execution on urgent risk exits (``reduce_only`` with
      ``fallback_to_market_on_exit=True`` or ``urgent_exit`` / kill-switch / panic-flatten).
    """

    def __init__(
        self,
        config: MakerExecutionConfig | None = None,
        *,
        stream_manager: Any | None = None,
        risk_manager: Any | None = None,
    ) -> None:
        self._config = config or MakerExecutionConfig()
        self._stream_manager = stream_manager
        self._risk_manager = risk_manager
        self._last_pull_reason: str = ""
        self._total_maker_attempts: int = 0
        self._total_maker_fills: int = 0
        self._total_amends: int = 0
        self._total_toxicity_pulls: int = 0
        self._total_alpha_ioc_routes: int = 0

    @property
    def config(self) -> MakerExecutionConfig:
        return self._config

    @property
    def last_pull_reason(self) -> str:
        return self._last_pull_reason

    @property
    def maker_fill_ratio(self) -> float:
        return (
            self._total_maker_fills / self._total_maker_attempts
            if self._total_maker_attempts > 0
            else 0.0
        )

    def _get_live_book(self, symbol: str) -> OrderBookSnapshot | None:
        if self._stream_manager is not None and hasattr(self._stream_manager, "get_orderbook"):
            return self._stream_manager.get_orderbook(symbol)
        return None

    def _get_microstructure(self, symbol: str) -> MicrostructureState | None:
        if self._stream_manager is not None and hasattr(self._stream_manager, "get_microstructure"):
            return self._stream_manager.get_microstructure(symbol)
        return None

    async def _fetch_bbo(self, broker: Any, order: OrderRequest) -> tuple[float, float, OrderBookSnapshot | None]:
        book = self._get_live_book(order.instrument.symbol)
        if book is not None and book.best_bid > 0 and book.best_ask > 0:
            return book.best_bid, book.best_ask, book
        bid, ask = await broker.get_best_bid_ask(order.instrument)
        return bid, ask, None

    def _check_adverse_pull(
        self,
        *,
        order: OrderRequest,
        quote_price: float,
        initial_queue_vol: float,
        book: OrderBookSnapshot | None,
        micro: MicrostructureState | None,
    ) -> str:
        """Return a non-empty pull reason if resting quote is exposed to adverse selection."""
        if micro is not None:
            if micro.is_feed_stale:
                return "FEED_STALE_PULL"
            if micro.toxicity_score >= self._config.max_toxicity_score:
                return f"TOXICITY_PULL({micro.toxicity_score:.2f}>={self._config.max_toxicity_score:.2f})"
            # Adverse cross-venue lead-lag: external venue dropped below local while we are bidding,
            # or jumped above local while we are offering.
            adverse_ll = (
                -micro.lead_lag_dislocation_bps
                if order.side == Side.BUY
                else micro.lead_lag_dislocation_bps
            )
            if adverse_ll >= self._config.max_adverse_lead_lag_bps:
                return f"LEAD_LAG_PULL({adverse_ll:.1f}bps>={self._config.max_adverse_lead_lag_bps:.1f}bps)"
            if micro.hawkes_intensity >= self._config.max_hawkes_intensity:
                # Only pull when liquidation cascade pushes adversely into our passive resting side
                adverse_cascade = (
                    (order.side == Side.BUY and micro.liquidation_imbalance <= 0.0)
                    or (order.side == Side.SELL and micro.liquidation_imbalance >= 0.0)
                )
                if adverse_cascade:
                    return f"HAWKES_CASCADE_PULL({micro.hawkes_intensity:.2f}>={self._config.max_hawkes_intensity:.2f})"
            adverse_ofi = -micro.ofi if order.side == Side.BUY else micro.ofi
            if adverse_ofi >= self._config.max_adverse_ofi:
                return f"OFI_ADVERSE_PULL({adverse_ofi:.2f}>={self._config.max_adverse_ofi:.2f})"

        if book is not None and initial_queue_vol > 0.0 and self._config.min_queue_volume_ratio > 0.0:
            cur_vol = book.volume_at_price(order.side, quote_price)
            if cur_vol < initial_queue_vol * self._config.min_queue_volume_ratio:
                return f"QUEUE_EVAPORATION({cur_vol:.4f}<{initial_queue_vol * self._config.min_queue_volume_ratio:.4f})"

        return ""

    def should_route_expected_alpha_ioc(
        self,
        order: OrderRequest,
        micro: MicrostructureState | None,
    ) -> tuple[bool, str]:
        """Expected-Alpha Execution Router: cross spread via IOC only on runaway high-conviction alpha."""
        if not self._config.enable_expected_alpha_ioc or order.reduce_only or micro is None or micro.is_feed_stale:
            return False, ""
        meta = order.metadata or {}
        if "expected_alpha_bps" in meta:
            expected_alpha_bps = float(meta["expected_alpha_bps"])
        elif "meta_prob" in meta:
            meta_prob = float(meta["meta_prob"])
            expected_alpha_bps = max(0.0, (meta_prob - 0.50) * 180.0)
        elif "htf_adx" in meta or "adx" in meta:
            adx_val = float(meta.get("htf_adx") or meta.get("adx") or 0.0)
            if adx_val < 28.0:
                return False, ""
            expected_alpha_bps = min(40.0, 12.0 + (adx_val - 28.0) * 1.2)
        else:
            return False, ""

        # Favorable runaway drift: book & external venue moving away in our trade direction
        sign = 1.0 if order.side == Side.BUY else -1.0
        favorable_drift_bps = sign * (micro.lead_lag_dislocation_bps + micro.micro_price_edge_bps)
        taker_cost_bps = self._config.taker_fee_bps + 0.5 * max(micro.spread_bps, 0.0)
        if favorable_drift_bps >= 4.0 and expected_alpha_bps >= taker_cost_bps * 2.0:
            return True, f"ALPHA_IOC(alpha={expected_alpha_bps:.1f}bp,drift={favorable_drift_bps:.1f}bp)"
        return False, ""

    def compute_avellaneda_stoikov_quote(
        self,
        *,
        order: OrderRequest,
        bid: float,
        ask: float,
        micro: MicrostructureState | None,
        inventory_ratio: float = 0.0,
    ) -> float:
        """Compute strictly passive PostOnly quote skewed by Stoikov micro-price & inventory risk."""
        base_px = bid if order.side == Side.BUY else ask
        if bid <= 0.0 or ask <= 0.0 or base_px <= 0.0:
            return order.instrument.round_price(base_px)

        mid = 0.5 * (bid + ask)
        tick = max(order.instrument.tick_size, 1e-8)
        skew_bps = inventory_ratio * self._config.inventory_skew_bps
        if micro is not None and not micro.is_feed_stale:
            # Lean 1 tick passive if Stoikov micro-price is actively pushing against our resting side
            adverse_micro = -micro.micro_price_edge_bps if order.side == Side.BUY else micro.micro_price_edge_bps
            if adverse_micro >= 3.0:
                skew_bps += self._config.inventory_skew_bps

        if order.side == Side.BUY:
            raw_px = base_px - (mid * max(0.0, skew_bps) / 10_000.0)
            clamped = min(raw_px, ask - tick)
            return order.instrument.round_price(max(tick, clamped))

        raw_px = base_px + (mid * max(0.0, -skew_bps if inventory_ratio < 0 else skew_bps) / 10_000.0)
        clamped = max(raw_px, bid + tick)
        return order.instrument.round_price(clamped)

    async def execute(
        self,
        broker: Any,
        order: OrderRequest,
        *,
        equity: float | None = None,
    ) -> OrderResult:
        """Execute ``order`` via Dynamic BBO Pegging with toxicity & queue-evaporation guards."""
        self._last_pull_reason = ""
        is_urgent_exit = bool(
            order.reduce_only
            and (
                order.metadata.get("urgent_exit")
                or order.metadata.get("reason") in {"kill_switch_flatten", "panic_flatten"}
            )
        )
        if is_urgent_exit or not self._config.enabled:
            return await broker.place_order(order)

        if not hasattr(broker, "get_best_bid_ask") and self._get_live_book(order.instrument.symbol) is None:
            return await broker.place_order(order)

        # Pre-post toxicity / stale-feed guard & Expected-Alpha IOC router for new entries
        micro = self._get_microstructure(order.instrument.symbol)
        if not order.reduce_only and micro is not None:
            route_ioc, ioc_reason = self.should_route_expected_alpha_ioc(order, micro)
            if route_ioc:
                self._total_alpha_ioc_routes += 1
                logger.info("Expected-Alpha router crossing spread for %s: %s", order.instrument.symbol, ioc_reason)
                ioc_order = order.model_copy(
                    update={"order_type": OrderType.MARKET, "limit_price": None, "time_in_force": TimeInForce.IOC}
                )
                return await broker.place_order(ioc_order)

            pre_pull = self._check_adverse_pull(
                order=order,
                quote_price=0.0,
                initial_queue_vol=0.0,
                book=None,
                micro=micro,
            )
            if pre_pull:
                self._last_pull_reason = pre_pull
                self._total_toxicity_pulls += 1
                logger.warning("MakerExecutor aborted %s before posting: %s", order.instrument.symbol, pre_pull)
                return OrderResult(
                    client_order_id=order.client_order_id,
                    instrument=order.instrument,
                    side=order.side,
                    order_type=OrderType.LIMIT,
                    quantity=order.quantity,
                    status=OrderStatus.CANCELLED,
                    raw={"pull_reason": pre_pull},
                )

        try:
            bid, ask, book = await self._fetch_bbo(broker, order)
        except Exception as exc:
            logger.warning("Failed to fetch BBO for %s (%s); falling back to direct order.", order.instrument.symbol, exc)
            return await broker.place_order(order)

        anchor_price = self.compute_avellaneda_stoikov_quote(
            order=order,
            bid=bid,
            ask=ask,
            micro=micro,
        )
        current_quote_price = anchor_price
        initial_queue_vol = book.volume_at_price(order.side, current_quote_price) if book is not None else 0.0

        maker_order = order.model_copy(
            update={
                "order_type": OrderType.LIMIT,
                "limit_price": current_quote_price,
                "time_in_force": TimeInForce.POST_ONLY,
            }
        )
        self._total_maker_attempts += 1
        placed = await broker.place_order(maker_order)
        if placed.status == OrderStatus.FILLED:
            self._total_maker_fills += 1
            return placed
        if placed.status in {OrderStatus.REJECTED, OrderStatus.CANCELLED} or not hasattr(broker, "get_order_status"):
            return placed

        elapsed = 0.0
        amends_used = 0
        latest = placed
        pulled_reason = ""

        while elapsed < self._config.timeout_seconds:
            sleep_for = min(self._config.poll_interval_seconds, self._config.timeout_seconds - elapsed)
            await asyncio.sleep(sleep_for)
            elapsed += sleep_for

            latest = await broker.get_order_status(placed.broker_order_id, order.instrument)
            if latest.status == OrderStatus.FILLED:
                self._total_maker_fills += 1
                return latest
            if latest.status in {OrderStatus.CANCELLED, OrderStatus.REJECTED}:
                return latest

            # Inspect live microstructure & book for adverse-selection pull or BBO chase
            try:
                cur_bid, cur_ask, cur_book = await self._fetch_bbo(broker, order)
            except Exception:
                continue

            cur_micro = self._get_microstructure(order.instrument.symbol)
            pull_reason = self._check_adverse_pull(
                order=order,
                quote_price=current_quote_price,
                initial_queue_vol=initial_queue_vol,
                book=cur_book,
                micro=cur_micro,
            )
            if pull_reason and not order.reduce_only:
                pulled_reason = pull_reason
                self._last_pull_reason = pull_reason
                self._total_toxicity_pulls += 1
                logger.warning("Pulling resting quote on %s: %s", order.instrument.symbol, pull_reason)
                break

            # Dynamic BBO pegging via amend_order within max_chase_bps ceiling
            target_price = order.instrument.round_price(cur_bid if order.side == Side.BUY else cur_ask)
            if (
                target_price > 0
                and target_price != current_quote_price
                and amends_used < self._config.max_amends
                and hasattr(broker, "amend_order")
            ):
                # Never cross opposite side of the book (stay strictly passive PostOnly)
                if order.side == Side.BUY and cur_ask > 0 and target_price >= cur_ask:
                    continue
                if order.side == Side.SELL and cur_bid > 0 and target_price <= cur_bid:
                    continue

                chase_bps = (
                    ((target_price - anchor_price) / anchor_price * 10_000.0)
                    if order.side == Side.BUY
                    else ((anchor_price - target_price) / anchor_price * 10_000.0)
                )
                if chase_bps <= self._config.max_chase_bps:
                    # Validate amended notional against dynamic equity-based RiskManager cap if wired
                    if self._risk_manager is not None and not order.reduce_only:
                        notional = order.instrument.notional_value(order.quantity, target_price)
                        eff_eq = (
                            equity
                            if (equity is not None and equity > 0)
                            else float(getattr(self._risk_manager, "_last_equity", 0.0) or 0.0)
                        )
                        max_notional = (
                            self._risk_manager.effective_max_position_notional(eff_eq)
                            * float(getattr(self._risk_manager, "current_risk_scale", 1.0))
                            if eff_eq > 0 and hasattr(self._risk_manager, "effective_max_position_notional")
                            else self._risk_manager.config.max_position_notional_usd
                        )
                        if notional > max_notional * 1.0001:
                            logger.warning(
                                "Skipping amend on %s: notional $%.2f exceeds dynamic risk cap $%.2f.",
                                order.instrument.symbol,
                                notional,
                                max_notional,
                            )
                            continue
                    amend_res = await broker.amend_order(
                        placed.broker_order_id,
                        order.instrument,
                        new_price=target_price,
                    )
                    if amend_res.status != OrderStatus.REJECTED:
                        current_quote_price = target_price
                        amends_used += 1
                        self._total_amends += 1
                        if cur_book is not None:
                            initial_queue_vol = cur_book.volume_at_price(order.side, current_quote_price)

        # Cancel remaining resting order, then re-poll status once to capture any in-flight partial/full fill
        if hasattr(broker, "cancel_order"):
            await broker.cancel_order(placed.broker_order_id, order.instrument)
            if hasattr(broker, "get_order_status"):
                try:
                    post_cancel = await broker.get_order_status(placed.broker_order_id, order.instrument)
                    if post_cancel.filled_qty >= latest.filled_qty:
                        latest = post_cancel
                except Exception:
                    pass

        if latest.status == OrderStatus.FILLED or latest.filled_qty >= order.quantity - 1e-9:
            self._total_maker_fills += 1
            return latest.model_copy(update={"status": OrderStatus.FILLED})

        remaining_qty = order.instrument.round_qty(max(0.0, order.quantity - latest.filled_qty))
        is_maker_only = bool((order.metadata or {}).get("maker_only", False))
        entry_drift_ok = True
        if not order.reduce_only and self._config.fallback_to_market_on_entry and anchor_price > 0:
            try:
                fb_bid, fb_ask, _ = await self._fetch_bbo(broker, order)
                cross_px = fb_ask if order.side == Side.BUY else fb_bid
                if cross_px > 0:
                    drift_bps = (
                        ((cross_px - anchor_price) / anchor_price * 10_000.0)
                        if order.side == Side.BUY
                        else ((anchor_price - cross_px) / anchor_price * 10_000.0)
                    )
                    if drift_bps > self._config.max_entry_fallback_slippage_bps:
                        entry_drift_ok = False
                    elif self._risk_manager is not None:
                        eff_eq = (
                            equity
                            if (equity is not None and equity > 0)
                            else float(getattr(self._risk_manager, "_last_equity", 0.0) or 0.0)
                        )
                        if eff_eq > 0 and hasattr(self._risk_manager, "effective_max_position_notional"):
                            cap = self._risk_manager.effective_max_position_notional(eff_eq) * float(
                                getattr(self._risk_manager, "current_risk_scale", 1.0)
                            )
                            if order.instrument.notional_value(remaining_qty, cross_px) > cap * 1.0001:
                                entry_drift_ok = False
            except Exception:
                pass

        should_fallback = (
            not pulled_reason
            and (
                (order.reduce_only and self._config.fallback_to_market_on_exit)
                or (
                    not order.reduce_only
                    and self._config.fallback_to_market_on_entry
                    and not is_maker_only
                    and entry_drift_ok
                )
            )
        )
        if should_fallback and remaining_qty > 0:
            logger.info(
                "Maker order timed out for %s; falling back to IOC/MARKET for remaining qty=%s",
                order.instrument.symbol,
                remaining_qty,
            )
            fallback_order = order.model_copy(
                update={
                    "client_order_id": f"{order.client_order_id[:28]}_ioc",
                    "order_type": OrderType.MARKET,
                    "limit_price": None,
                    "quantity": remaining_qty,
                    "time_in_force": TimeInForce.IOC,
                }
            )
            fb_res = await broker.place_order(fallback_order)
            if latest.filled_qty > 0 and fb_res.filled_qty > 0:
                tot_qty = latest.filled_qty + fb_res.filled_qty
                vwap = (
                    (latest.filled_qty * latest.avg_fill_price)
                    + (fb_res.filled_qty * fb_res.avg_fill_price)
                ) / tot_qty
                return fb_res.model_copy(
                    update={
                        "quantity": order.quantity,
                        "filled_qty": tot_qty,
                        "avg_fill_price": vwap,
                        "commission": latest.commission + fb_res.commission,
                    }
                )
            return fb_res if fb_res.filled_qty > 0 else (
                latest.model_copy(update={"status": OrderStatus.PARTIALLY_FILLED})
                if latest.filled_qty > 0
                else fb_res
            )

        raw = dict(latest.raw)
        if pulled_reason:
            raw["pull_reason"] = pulled_reason
        final_status = OrderStatus.PARTIALLY_FILLED if latest.filled_qty > 0 else OrderStatus.CANCELLED
        return latest.model_copy(update={"status": final_status, "raw": raw})
