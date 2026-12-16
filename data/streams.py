"""Live market data stream manager with rolling UTC OHLCV buffers."""

from __future__ import annotations

import inspect
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable

import pandas as pd

from brokers.base import BaseBroker
from core.models import AssetClass, Bar, Instrument, bars_to_dataframe, standardize_ohlcv_df

StreamListener = Callable[[Bar, pd.DataFrame], Awaitable[None] | None]


class LiveStreamManager:
    """Subscribes to live bars via ``BaseBroker`` and maintains rolling OHLCV DataFrames."""

    def __init__(self, broker: BaseBroker, max_bars_per_stream: int = 500) -> None:
        self._broker = broker
        self._max_bars = max_bars_per_stream
        self._buffers: dict[tuple[str, AssetClass, str], deque[Bar]] = defaultdict(
            lambda: deque(maxlen=self._max_bars)
        )
        self._listeners: dict[tuple[str, AssetClass, str], list[StreamListener]] = defaultdict(list)

    def seed_bars(self, instrument: Instrument, timeframe: str, df: pd.DataFrame) -> None:
        """Preload historical bars into the rolling buffer before starting live streaming."""
        clean = standardize_ohlcv_df(df).tail(self._max_bars)
        buf = self._buffers[(instrument.symbol, instrument.asset_class, timeframe)]
        buf.clear()
        for row in clean.itertuples(index=False):
            buf.append(
                Bar(
                    timestamp=row.timestamp.to_pydatetime(),
                    open=float(row.open),
                    high=float(row.high),
                    low=float(row.low),
                    close=float(row.close),
                    volume=float(row.volume),
                    instrument=instrument,
                    timeframe=timeframe,
                )
            )

    def get_dataframe(self, instrument: Instrument, timeframe: str) -> pd.DataFrame:
        """Return the current rolling buffer as a standardized UTC OHLCV DataFrame."""
        bars = self._buffers.get((instrument.symbol, instrument.asset_class, timeframe))
        return bars_to_dataframe(list(bars)) if bars else standardize_ohlcv_df(pd.DataFrame())

    async def subscribe(
        self,
        instrument: Instrument,
        timeframe: str,
        listener: StreamListener,
    ) -> None:
        """Register a listener and subscribe to live bars on the underlying broker."""
        key = (instrument.symbol, instrument.asset_class, timeframe)
        first_listener = len(self._listeners[key]) == 0
        self._listeners[key].append(listener)
        if first_listener:
            await self._broker.subscribe_bars(instrument, timeframe, self._on_bar)

    async def _on_bar(self, bar: Bar) -> None:
        key = (bar.instrument.symbol, bar.instrument.asset_class, bar.timeframe)
        self._buffers[key].append(bar)
        df = self.get_dataframe(bar.instrument, bar.timeframe)
        for listener in list(self._listeners.get(key, [])):
            res = listener(bar, df)
            if inspect.isawaitable(res):
                await res
