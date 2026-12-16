"""Abstract BaseBroker / BrokerAdapter interface decoupling strategies from execution."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any, Optional

from core.models import (
    AssetClass,
    Bar,
    Instrument,
    OrderRequest,
    OrderResult,
    Position,
    PrivateExecutionEvent,
)

BarCallback = Callable[[Bar], Awaitable[None] | None]
PrivateExecutionCallback = Callable[[PrivateExecutionEvent], Awaitable[None] | None]


class BaseBroker(ABC):
    """Unified asynchronous broker interface implemented by IBKR and Bybit adapters."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable broker identifier (e.g., ``ibkr``, ``bybit``)."""

    @property
    @abstractmethod
    def supported_asset_classes(self) -> frozenset[AssetClass]:
        """Asset classes supported by this broker adapter."""

    def validate_instrument(self, instrument: Instrument) -> None:
        if instrument.asset_class not in self.supported_asset_classes:
            raise ValueError(
                f"Broker '{self.name}' does not support asset_class={instrument.asset_class.value}. "
                f"Supported: {sorted(a.value for a in self.supported_asset_classes)}"
            )

    @abstractmethod
    async def connect(self) -> None:
        """Establish connection/session with the broker."""

    @abstractmethod
    async def disconnect(self) -> None:
        """Gracefully close connections and active streams."""

    @abstractmethod
    async def health_check(self) -> bool:
        """Return True if the broker connection/session is currently healthy."""

    @abstractmethod
    async def fetch_historical_bars(
        self,
        instrument: Instrument,
        timeframe: str,
        start_utc: datetime,
        end_utc: datetime,
    ) -> list[Bar]:
        """Fetch historical OHLCV bars normalized to UTC."""

    @abstractmethod
    async def subscribe_bars(
        self,
        instrument: Instrument,
        timeframe: str,
        callback: BarCallback,
    ) -> None:
        """Subscribe to real-time bars and invoke ``callback`` on each normalized UTC Bar."""

    @abstractmethod
    async def place_order(self, order: OrderRequest) -> OrderResult:
        """Submit a risk-approved order to the broker."""

    @abstractmethod
    async def amend_order(
        self,
        broker_order_id: str,
        instrument: Instrument,
        *,
        new_price: float | None = None,
        new_quantity: float | None = None,
    ) -> OrderResult:
        """Amend price and/or quantity of an open working order in-place."""

    @abstractmethod
    async def subscribe_private_executions(
        self,
        callback: PrivateExecutionCallback,
    ) -> None:
        """Subscribe to real-time authenticated execution, order, and position updates."""

    @abstractmethod
    async def cancel_all_orders(self, instrument: Optional[Instrument] = None) -> int:
        """Cancel all open orders (optionally scoped to a single instrument). Returns count cancelled."""

    @abstractmethod
    async def get_positions(self) -> list[Position]:
        """Return current open positions."""

    @abstractmethod
    async def get_account_balance(self) -> dict[str, Any]:
        """Return normalized account balance dictionary (e.g., equity, cash, buying_power, currency)."""


# Alias aligned with PROJECT_SPEC.md
BrokerAdapter = BaseBroker
