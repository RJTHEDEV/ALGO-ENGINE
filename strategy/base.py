"""Abstract base class for pure, broker-decoupled trading strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from core.models import Instrument, Position, Signal


class BaseStrategy(ABC):
    """Base strategy interface.

    Architectural rule: strategies MUST NEVER import from ``brokers`` or ``execution``.
    They consume historical lookback windows (standardized UTC OHLCV DataFrames) and
    optional ``Position`` snapshots, and emit target ``Signal`` objects (``LONG``,
    ``SHORT``, ``FLAT`` / ``EXIT``, ``target_risk_pct``, ``stop_loss_price``).
    """

    @property
    @abstractmethod
    def strategy_id(self) -> str:
        """Unique identifier for this strategy instance."""

    @property
    @abstractmethod
    def timeframes(self) -> tuple[str, ...]:
        """Ordered tuple of timeframes required by the strategy (entry timeframe first)."""

    @property
    def lookback_bars(self) -> int:
        """Minimum number of historical bars needed before emitting signals."""
        return 1

    @abstractmethod
    def on_bars(
        self,
        instrument: Instrument,
        bars_by_tf: dict[str, pd.DataFrame],
        current_position: Position | None = None,
    ) -> Signal | None:
        """Evaluate historical lookback windows and emit a target ``Signal`` or ``None``."""
