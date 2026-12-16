"""Parquet OHLCV storage and async SQLite market metadata/bar storage."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import aiosqlite
import pandas as pd

from core.models import AssetClass, Bar, Instrument, ensure_utc, standardize_ohlcv_df


class ParquetOHLCVStore:
    """Stores standardized UTC OHLCV DataFrames in Parquet files."""

    def __init__(self, base_dir: Path | str) -> None:
        self._base_dir = Path(base_dir)
        self._base_dir.mkdir(parents=True, exist_ok=True)

    def path_for(self, instrument: Instrument, timeframe: str) -> Path:
        safe_symbol = instrument.symbol.replace("/", "_").replace(":", "_").upper()
        return self._base_dir / instrument.asset_class.value.lower() / safe_symbol / f"{timeframe}.parquet"

    def save_bars(
        self,
        instrument: Instrument,
        timeframe: str,
        df: pd.DataFrame,
        *,
        merge: bool = True,
    ) -> Path:
        """Persist standardized UTC OHLCV bars to Parquet, optionally merging with existing data."""
        clean_df = standardize_ohlcv_df(df)
        target = self.path_for(instrument, timeframe)
        target.parent.mkdir(parents=True, exist_ok=True)

        if merge and target.exists():
            existing = self.load_bars(instrument, timeframe)
            if not existing.empty:
                clean_df = standardize_ohlcv_df(pd.concat([existing, clean_df], ignore_index=True))

        clean_df.to_parquet(target, index=False)
        return target

    def load_bars(
        self,
        instrument: Instrument,
        timeframe: str,
        *,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> pd.DataFrame:
        """Load standardized UTC OHLCV bars from Parquet."""
        target = self.path_for(instrument, timeframe)
        if not target.exists():
            return standardize_ohlcv_df(pd.DataFrame())

        df = standardize_ohlcv_df(pd.read_parquet(target))
        if start is not None:
            df = df[df["timestamp"] >= pd.Timestamp(ensure_utc(start))]
        if end is not None:
            df = df[df["timestamp"] <= pd.Timestamp(ensure_utc(end))]
        return df.reset_index(drop=True)


class SQLiteMarketStore:
    """Lightweight async SQLite store for OHLCV bars (UTC ISO-8601 timestamps)."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)

    async def initialize(self) -> None:
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS ohlcv_bars (
                    symbol TEXT NOT NULL,
                    asset_class TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    volume REAL NOT NULL,
                    PRIMARY KEY (symbol, asset_class, timeframe, timestamp)
                )
                """
            )
            await db.commit()

    async def upsert_bar(self, bar: Bar) -> None:
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                """
                INSERT OR REPLACE INTO ohlcv_bars
                    (symbol, asset_class, timeframe, timestamp, open, high, low, close, volume)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    bar.instrument.symbol,
                    bar.instrument.asset_class.value,
                    bar.timeframe,
                    bar.timestamp.isoformat(),
                    bar.open,
                    bar.high,
                    bar.low,
                    bar.close,
                    bar.volume,
                ),
            )
            await db.commit()

    async def load_bars(
        self,
        symbol: str,
        asset_class: AssetClass,
        timeframe: str,
    ) -> pd.DataFrame:
        async with aiosqlite.connect(self._db_path) as db:
            cursor = await db.execute(
                """
                SELECT timestamp, open, high, low, close, volume
                FROM ohlcv_bars
                WHERE symbol = ? AND asset_class = ? AND timeframe = ?
                ORDER BY timestamp ASC
                """,
                (symbol, asset_class.value, timeframe),
            )
            rows = await cursor.fetchall()
        if not rows:
            return standardize_ohlcv_df(pd.DataFrame())
        df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
        return standardize_ohlcv_df(df)
