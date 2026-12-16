"""Passive PostOnly maker order execution helper to minimize fee & slippage drag."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from pydantic import BaseModel, Field

from core.models import OrderRequest, OrderResult, OrderStatus, OrderType, Side, TimeInForce

logger = logging.getLogger(__name__)


class MakerExecutionConfig(BaseModel):
    """Configuration for passive PostOnly limit order execution."""

    enabled: bool = True
    timeout_seconds: float = Field(default=30.0, gt=0.0)
    poll_interval_seconds: float = Field(default=2.0, gt=0.0)
    fallback_to_market_on_exit: bool = True
    fallback_to_market_on_entry: bool = False


class MakerOrderExecutor:
    """Executes orders passively as ``PostOnly`` limits at best bid/ask to capture maker fees.

    - For ``BUY`` orders: posts ``LIMIT`` ``PostOnly`` at ``best_bid``.
    - For ``SELL`` orders: posts ``LIMIT`` ``PostOnly`` at ``best_ask``.
    - Polls order status until filled or ``timeout_seconds`` elapses.
    - If unfilled at timeout: cancels the resting limit order. For ``reduce_only`` protective
      exits (or if ``fallback_to_market_on_entry=True``), submits a ``MARKET`` order for the
      remaining unfilled quantity.
    """

    def __init__(self, config: MakerExecutionConfig | None = None) -> None:
        self._config = config or MakerExecutionConfig()

    @property
    def config(self) -> MakerExecutionConfig:
        return self._config

    async def execute(self, broker: Any, order: OrderRequest) -> OrderResult:
        """Route ``order`` through passive PostOnly limit logic if broker supports it."""
        if not self._config.enabled or not hasattr(broker, "get_best_bid_ask"):
            return await broker.place_order(order)

        try:
            bid, ask = await broker.get_best_bid_ask(order.instrument)
        except Exception as exc:
            logger.warning("Failed to fetch bid/ask for %s (%s); falling back to direct order.", order.instrument.symbol, exc)
            return await broker.place_order(order)

        passive_price = order.instrument.round_price(bid if order.side == Side.BUY else ask)
        maker_order = order.model_copy(
            update={
                "order_type": OrderType.LIMIT,
                "limit_price": passive_price,
                "time_in_force": TimeInForce.POST_ONLY,
            }
        )
        placed = await broker.place_order(maker_order)
        if placed.status == OrderStatus.FILLED or not hasattr(broker, "get_order_status"):
            return placed

        elapsed = 0.0
        latest = placed
        while elapsed < self._config.timeout_seconds:
            sleep_for = min(self._config.poll_interval_seconds, self._config.timeout_seconds - elapsed)
            await asyncio.sleep(sleep_for)
            elapsed += sleep_for
            latest = await broker.get_order_status(placed.broker_order_id, order.instrument)
            if latest.status in {OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.REJECTED}:
                return latest

        # Timed out without full fill -> cancel resting limit order
        if hasattr(broker, "cancel_order"):
            await broker.cancel_order(placed.broker_order_id, order.instrument)

        remaining_qty = order.instrument.round_qty(max(0.0, order.quantity - latest.filled_qty))
        should_fallback = (
            (order.reduce_only and self._config.fallback_to_market_on_exit)
            or (not order.reduce_only and self._config.fallback_to_market_on_entry)
        )
        if should_fallback and remaining_qty > 0:
            logger.info(
                "Maker order timed out for %s; falling back to MARKET for remaining qty=%s",
                order.instrument.symbol,
                remaining_qty,
            )
            fallback_order = order.model_copy(
                update={
                    "client_order_id": f"{order.client_order_id[:28]}_mkt",
                    "order_type": OrderType.MARKET,
                    "limit_price": None,
                    "quantity": remaining_qty,
                    "time_in_force": TimeInForce.IOC,
                }
            )
            return await broker.place_order(fallback_order)

        return latest.model_copy(update={"status": OrderStatus.CANCELLED})
