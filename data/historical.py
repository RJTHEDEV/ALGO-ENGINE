"""Broker-agnostic historical OHLCV data fetcher."""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from brokers.base import BaseBroker
from core.models import Instrument, bars_to_dataframe, ensure_utc, utc_now
from data.storage import ParquetOHLCVStore


class HistoricalDataFetcher:
    """Fetches historical bars via any ``BaseBroker`` and persists them to Parquet."""

    def __init__(self, broker: BaseBroker, store: ParquetOHLCVStore) -> None:
        self._broker = broker
        self._store = store

    async def fetch_and_store(
        self,
        instrument: Instrument,
        timeframe: str,
        start_utc: datetime,
        end_utc: datetime | None = None,
        *,
        merge: bool = True,
    ) -> pd.DataFrame:
        """Fetch historical OHLCV bars, enforce UTC schema, and save to Parquet."""
        start_dt = ensure_utc(start_utc)
        end_dt = ensure_utc(end_utc) if end_utc is not None else utc_now()
        bars = await self._broker.fetch_historical_bars(
            instrument=instrument,
            timeframe=timeframe,
            start_utc=start_dt,
            end_utc=end_dt,
        )
        df = bars_to_dataframe(bars)
        if not df.empty:
            self._store.save_bars(instrument, timeframe, df, merge=merge)
        return df
