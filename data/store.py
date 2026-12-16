"""Local Parquet storage for historical Bar series with gap and timezone validation."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field

from core.models import (
    Bar,
    Instrument,
    OrderBookLevel,
    OrderBookSnapshot,
    Side,
    TradeTick,
    bars_to_dataframe,
    ensure_utc,
    standardize_ohlcv_df,
)

TIMEFRAME_TO_TIMEDELTA: dict[str, timedelta] = {
    "1m": timedelta(minutes=1),
    "5m": timedelta(minutes=5),
    "15m": timedelta(minutes=15),
    "30m": timedelta(minutes=30),
    "1h": timedelta(hours=1),
    "4h": timedelta(hours=4),
    "1d": timedelta(days=1),
}


class CandleGap(BaseModel):
    """Represents a missing interval between two consecutive candles."""

    start_utc: datetime
    end_utc: datetime
    missing_candles: int = Field(ge=1)


class GapReport(BaseModel):
    """Result of validating a Bar series or DataFrame for gaps and timezone integrity."""

    timeframe: str
    total_bars: int
    timezone_errors: list[str] = Field(default_factory=list)
    duplicate_timestamps: list[datetime] = Field(default_factory=list)
    out_of_order_count: int = 0
    gaps: list[CandleGap] = Field(default_factory=list)

    @property
    def total_missing_candles(self) -> int:
        return sum(g.missing_candles for g in self.gaps)

    @property
    def is_clean(self) -> bool:
        return (
            not self.timezone_errors
            and not self.duplicate_timestamps
            and self.out_of_order_count == 0
            and not self.gaps
        )


def detect_gaps(
    data: Sequence[Bar] | pd.DataFrame,
    timeframe: str,
) -> GapReport:
    """Inspect a Bar sequence or OHLCV DataFrame for missing candles and timezone mismatches.

    Flags:
    - Naive timestamps or non-UTC timezone offsets / dtypes.
    - Duplicate or out-of-order candle timestamps.
    - Missing candles where ``t[i] - t[i-1] > timeframe_delta``.
    """
    expected_delta = TIMEFRAME_TO_TIMEDELTA.get(timeframe)
    if expected_delta is None:
        raise ValueError(f"Unsupported timeframe for gap detection: {timeframe!r}")

    timezone_errors: list[str] = []
    timestamps: list[datetime] = []

    if isinstance(data, pd.DataFrame):
        if data.empty:
            return GapReport(timeframe=timeframe, total_bars=0)
        if "timestamp" not in data.columns:
            raise ValueError("DataFrame must contain a 'timestamp' column.")

        ts_col = data["timestamp"]
        dtype_str = str(ts_col.dtype)
        if dtype_str != "datetime64[ns, UTC]":
            if "UTC" not in dtype_str:
                timezone_errors.append(
                    f"DataFrame timestamp column dtype is {dtype_str!r}; expected 'datetime64[ns, UTC]'."
                )

        for idx, raw_ts in enumerate(ts_col):
            if isinstance(raw_ts, pd.Timestamp):
                if raw_ts.tzinfo is None:
                    timezone_errors.append(f"Row {idx} has naive timestamp: {raw_ts!r}")
                    timestamps.append(raw_ts.tz_localize("UTC").to_pydatetime())
                else:
                    if raw_ts.utcoffset() != timedelta(0):
                        timezone_errors.append(
                            f"Row {idx} timestamp is not UTC (offset={raw_ts.utcoffset()}): {raw_ts!r}"
                        )
                    timestamps.append(raw_ts.tz_convert("UTC").to_pydatetime())
            elif isinstance(raw_ts, datetime):
                if raw_ts.tzinfo is None:
                    timezone_errors.append(f"Row {idx} has naive datetime: {raw_ts!r}")
                    timestamps.append(raw_ts.replace(tzinfo=timezone.utc))
                else:
                    if raw_ts.utcoffset() != timedelta(0):
                        timezone_errors.append(
                            f"Row {idx} datetime is not UTC (offset={raw_ts.utcoffset()}): {raw_ts!r}"
                        )
                    timestamps.append(raw_ts.astimezone(timezone.utc))
            else:
                timezone_errors.append(f"Row {idx} has non-datetime timestamp: {raw_ts!r}")
    else:
        for idx, bar in enumerate(data):
            ts = bar.timestamp
            if ts.tzinfo is None:
                timezone_errors.append(f"Bar {idx} has naive timestamp: {ts!r}")
                timestamps.append(ts.replace(tzinfo=timezone.utc))
            else:
                if ts.utcoffset() != timedelta(0):
                    timezone_errors.append(
                        f"Bar {idx} timestamp is not UTC (offset={ts.utcoffset()}): {ts!r}"
                    )
                timestamps.append(ts.astimezone(timezone.utc))

    duplicates: list[datetime] = []
    seen: set[datetime] = set()
    out_of_order = 0
    for i, ts in enumerate(timestamps):
        if ts in seen:
            duplicates.append(ts)
        seen.add(ts)
        if i > 0 and ts < timestamps[i - 1]:
            out_of_order += 1

    sorted_unique = sorted(seen)
    gaps: list[CandleGap] = []
    step_sec = expected_delta.total_seconds()
    for prev_ts, curr_ts in zip(sorted_unique, sorted_unique[1:]):
        diff_sec = (curr_ts - prev_ts).total_seconds()
        if diff_sec > step_sec:
            missing = int(round(diff_sec / step_sec)) - 1
            if missing >= 1:
                gaps.append(
                    CandleGap(
                        start_utc=prev_ts + expected_delta,
                        end_utc=curr_ts - expected_delta,
                        missing_candles=missing,
                    )
                )

    return GapReport(
        timeframe=timeframe,
        total_bars=len(timestamps),
        timezone_errors=timezone_errors,
        duplicate_timestamps=duplicates,
        out_of_order_count=out_of_order,
        gaps=gaps,
    )


class ParquetBarStore:
    """Persists historical ``Bar`` series as Parquet partitioned by ``asset_class/symbol/timeframe``."""

    def __init__(self, base_dir: Path | str = Path("data_store/parquet")) -> None:
        self._base_dir = Path(base_dir)
        self._base_dir.mkdir(parents=True, exist_ok=True)

    @property
    def base_dir(self) -> Path:
        return self._base_dir

    def path_for(self, instrument: Instrument, timeframe: str) -> Path:
        safe_symbol = instrument.symbol.replace("/", "_").replace(":", "_").upper()
        return self._base_dir / instrument.asset_class.value.lower() / safe_symbol / f"{timeframe}.parquet"

    def save_bars(
        self,
        instrument: Instrument,
        timeframe: str,
        bars: Sequence[Bar] | pd.DataFrame,
        *,
        merge: bool = True,
    ) -> Path:
        """Save historical ``Bar`` objects or an OHLCV DataFrame to partitioned Parquet."""
        new_df = standardize_ohlcv_df(bars) if isinstance(bars, pd.DataFrame) else bars_to_dataframe(list(bars))
        target = self.path_for(instrument, timeframe)
        target.parent.mkdir(parents=True, exist_ok=True)

        if merge and target.exists():
            existing = self.load_dataframe(instrument, timeframe)
            if not existing.empty:
                new_df = standardize_ohlcv_df(pd.concat([existing, new_df], ignore_index=True))

        new_df.to_parquet(target, index=False)
        return target

    def load_dataframe(
        self,
        instrument: Instrument,
        timeframe: str,
        *,
        start_utc: datetime | None = None,
        end_utc: datetime | None = None,
    ) -> pd.DataFrame:
        """Load stored bars as a standardized ``datetime64[ns, UTC]`` OHLCV DataFrame."""
        target = self.path_for(instrument, timeframe)
        if not target.exists():
            return standardize_ohlcv_df(pd.DataFrame())

        df = standardize_ohlcv_df(pd.read_parquet(target))
        if start_utc is not None:
            df = df[df["timestamp"] >= pd.Timestamp(ensure_utc(start_utc))]
        if end_utc is not None:
            df = df[df["timestamp"] <= pd.Timestamp(ensure_utc(end_utc))]
        return df.reset_index(drop=True)

    def load_bars(
        self,
        instrument: Instrument,
        timeframe: str,
        *,
        start_utc: datetime | None = None,
        end_utc: datetime | None = None,
    ) -> list[Bar]:
        """Load stored bars as a chronologically sorted list of UTC ``Bar`` objects."""
        df = self.load_dataframe(instrument, timeframe, start_utc=start_utc, end_utc=end_utc)
        return [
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
            for row in df.itertuples(index=False)
        ]

    def check_gaps(
        self,
        instrument: Instrument,
        timeframe: str,
        *,
        start_utc: datetime | None = None,
        end_utc: datetime | None = None,
    ) -> GapReport:
        """Load stored bars and run gap + timezone validation."""
        df = self.load_dataframe(instrument, timeframe, start_utc=start_utc, end_utc=end_utc)
        return detect_gaps(df, timeframe)

    # --- Phase 1: Optional Partitioned L2 Order Book & Trade Tick Parquet Storage ---

    def l2_path_for(self, instrument: Instrument) -> Path:
        asset_dir = instrument.asset_class.value.lower()
        symbol_dir = instrument.symbol.upper().replace("/", "_")
        return self._base_dir / "l2" / asset_dir / symbol_dir / "snapshots.parquet"

    def ticks_path_for(self, instrument: Instrument) -> Path:
        asset_dir = instrument.asset_class.value.lower()
        symbol_dir = instrument.symbol.upper().replace("/", "_")
        return self._base_dir / "ticks" / asset_dir / symbol_dir / "trades.parquet"

    def save_orderbook_snapshots(
        self,
        instrument: Instrument,
        snapshots: Sequence[OrderBookSnapshot],
        *,
        merge_existing: bool = True,
    ) -> Path:
        """Persist L2 ``OrderBookSnapshot`` records to partitioned Parquet."""
        target = self.l2_path_for(instrument)
        target.parent.mkdir(parents=True, exist_ok=True)
        rows = [
            {
                "timestamp": s.timestamp_utc,
                "symbol": s.symbol,
                "update_id": int(s.update_id),
                "checksum": int(s.checksum) if s.checksum is not None else -1,
                "best_bid": s.best_bid,
                "best_ask": s.best_ask,
                "mid_price": s.mid_price,
                "spread_bps": s.spread_bps,
                "imbalance_5": s.imbalance(5),
                "bids": [[lvl.price, lvl.size] for lvl in s.bids],
                "asks": [[lvl.price, lvl.size] for lvl in s.asks],
            }
            for s in snapshots
        ]
        new_df = pd.DataFrame(rows)
        if not new_df.empty:
            new_df["timestamp"] = pd.to_datetime(new_df["timestamp"], utc=True).astype("datetime64[ns, UTC]")
        if merge_existing and target.exists():
            existing = pd.read_parquet(target)
            new_df = pd.concat([existing, new_df], ignore_index=True)
            new_df["timestamp"] = pd.to_datetime(new_df["timestamp"], utc=True).astype("datetime64[ns, UTC]")
            new_df = new_df.sort_values(["timestamp", "update_id"]).drop_duplicates(
                subset=["update_id"], keep="last"
            ).reset_index(drop=True)
        new_df.to_parquet(target, index=False)
        return target

    def load_orderbook_snapshots(
        self,
        instrument: Instrument,
        *,
        start_utc: datetime | None = None,
        end_utc: datetime | None = None,
    ) -> list[OrderBookSnapshot]:
        """Load persisted L2 snapshots as chronological ``OrderBookSnapshot`` objects."""
        target = self.l2_path_for(instrument)
        if not target.exists():
            return []
        df = pd.read_parquet(target)
        if df.empty:
            return []
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).astype("datetime64[ns, UTC]")
        if start_utc is not None:
            df = df[df["timestamp"] >= pd.Timestamp(ensure_utc(start_utc))]
        if end_utc is not None:
            df = df[df["timestamp"] <= pd.Timestamp(ensure_utc(end_utc))]
        out: list[OrderBookSnapshot] = []
        for row in df.itertuples(index=False):
            raw_bids = row.bids if row.bids is not None else []
            raw_asks = row.asks if row.asks is not None else []
            bids = tuple(OrderBookLevel(price=float(p), size=float(s)) for p, s in raw_bids)
            asks = tuple(OrderBookLevel(price=float(p), size=float(s)) for p, s in raw_asks)
            cs = int(row.checksum)
            out.append(
                OrderBookSnapshot(
                    symbol=str(row.symbol),
                    timestamp_utc=row.timestamp.to_pydatetime(),
                    update_id=int(row.update_id),
                    bids=bids,
                    asks=asks,
                    checksum=cs if cs >= 0 else None,
                )
            )
        return out

    def save_trade_ticks(
        self,
        instrument: Instrument,
        ticks: Sequence[TradeTick],
        *,
        merge_existing: bool = True,
    ) -> Path:
        """Persist public ``TradeTick`` records to partitioned Parquet."""
        target = self.ticks_path_for(instrument)
        target.parent.mkdir(parents=True, exist_ok=True)
        rows = [
            {
                "timestamp": t.timestamp_utc,
                "symbol": t.symbol,
                "price": float(t.price),
                "size": float(t.size),
                "side": t.side.value,
                "is_liquidation": bool(t.is_liquidation),
            }
            for t in ticks
        ]
        new_df = pd.DataFrame(rows)
        if not new_df.empty:
            new_df["timestamp"] = pd.to_datetime(new_df["timestamp"], utc=True).astype("datetime64[ns, UTC]")
        if merge_existing and target.exists():
            existing = pd.read_parquet(target)
            new_df = pd.concat([existing, new_df], ignore_index=True)
            new_df["timestamp"] = pd.to_datetime(new_df["timestamp"], utc=True).astype("datetime64[ns, UTC]")
            new_df = new_df.sort_values("timestamp").reset_index(drop=True)
        new_df.to_parquet(target, index=False)
        return target

    def load_trade_ticks(
        self,
        instrument: Instrument,
        *,
        start_utc: datetime | None = None,
        end_utc: datetime | None = None,
    ) -> list[TradeTick]:
        """Load persisted trade ticks as chronological ``TradeTick`` objects."""
        target = self.ticks_path_for(instrument)
        if not target.exists():
            return []
        df = pd.read_parquet(target)
        if df.empty:
            return []
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).astype("datetime64[ns, UTC]")
        if start_utc is not None:
            df = df[df["timestamp"] >= pd.Timestamp(ensure_utc(start_utc))]
        if end_utc is not None:
            df = df[df["timestamp"] <= pd.Timestamp(ensure_utc(end_utc))]
        return [
            TradeTick(
                symbol=str(row.symbol),
                timestamp_utc=row.timestamp.to_pydatetime(),
                price=float(row.price),
                size=float(row.size),
                side=Side(str(row.side).upper()),
                is_liquidation=bool(row.is_liquidation),
            )
            for row in df.itertuples(index=False)
        ]
