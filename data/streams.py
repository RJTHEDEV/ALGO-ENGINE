"""Live market data stream manager with rolling UTC OHLCV buffers, L2 order-book delta maintenance, and trade-tape microstructure tracking."""

from __future__ import annotations

import asyncio
import inspect
import logging
import zlib
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta
from typing import Any

import pandas as pd

from brokers.base import BaseBroker
from data.ofi_hawkes import HawkesCascadeDetector, MultiLevelOFITracker
from core.models import (
    AssetClass,
    Bar,
    Instrument,
    MicrostructureState,
    OrderBookLevel,
    OrderBookSnapshot,
    Side,
    TradeTick,
    bars_to_dataframe,
    ensure_utc,
    standardize_ohlcv_df,
    utc_now,
)

logger = logging.getLogger(__name__)

StreamListener = Callable[[Bar, pd.DataFrame], Awaitable[None] | None]
OrderBookListener = Callable[[OrderBookSnapshot, MicrostructureState], Awaitable[None] | None]
TradeTickListener = Callable[[TradeTick, MicrostructureState], Awaitable[None] | None]


class LocalOrderBook:
    """Maintains an in-memory L2 order book from exchange snapshots and incremental deltas.

    Enforces strict ``update_id`` monotonicity and optional sequence-gap / CRC32 checksum checks.
    When a gap or checksum mismatch is detected, ``is_stale`` is set to ``True`` immediately
    so downstream strategies pause new signals until a fresh REST snapshot resyncs the book.
    """

    def __init__(
        self,
        symbol: str,
        *,
        depth: int = 50,
        strict_sequence: bool = True,
    ) -> None:
        self.symbol = symbol
        self._depth = max(1, depth)
        self._strict_sequence = strict_sequence
        self._bids: dict[float, float] = {}
        self._asks: dict[float, float] = {}
        self._last_update_id: int = 0
        self._last_seq: int | None = None
        self._last_timestamp: datetime = utc_now()
        self._checksum: int | None = None
        self._is_stale: bool = True
        self._gap_count: int = 0

    @property
    def is_stale(self) -> bool:
        return self._is_stale

    @property
    def last_update_id(self) -> int:
        return self._last_update_id

    @property
    def gap_count(self) -> int:
        return self._gap_count

    def mark_stale(self) -> None:
        self._is_stale = True

    def apply_snapshot(
        self,
        snapshot: OrderBookSnapshot | None = None,
        *,
        bids: list[tuple[float, float]] | None = None,
        asks: list[tuple[float, float]] | None = None,
        update_id: int | None = None,
        timestamp_utc: datetime | None = None,
        seq: int | None = None,
        checksum: int | None = None,
    ) -> OrderBookSnapshot:
        """Replace the local book with an authoritative snapshot and clear the stale flag."""
        if snapshot is not None:
            raw_bids = [(lvl.price, lvl.size) for lvl in snapshot.bids]
            raw_asks = [(lvl.price, lvl.size) for lvl in snapshot.asks]
            eff_uid = snapshot.update_id if update_id is None else update_id
            eff_ts = snapshot.timestamp_utc if timestamp_utc is None else timestamp_utc
            eff_checksum = snapshot.checksum if checksum is None else checksum
        else:
            raw_bids = bids or []
            raw_asks = asks or []
            eff_uid = 1 if update_id is None else update_id
            eff_ts = utc_now() if timestamp_utc is None else timestamp_utc
            eff_checksum = checksum
        self._bids = {float(p): float(s) for p, s in raw_bids if float(p) > 0 and float(s) > 0}
        self._asks = {float(p): float(s) for p, s in raw_asks if float(p) > 0 and float(s) > 0}
        self._last_update_id = int(eff_uid)
        self._last_seq = int(seq) if seq is not None else None
        self._last_timestamp = ensure_utc(eff_ts)
        self._checksum = eff_checksum
        self._is_stale = False
        return self.snapshot()

    def apply_delta(
        self,
        *,
        bids: list[tuple[float, float]],
        asks: list[tuple[float, float]],
        update_id: int,
        timestamp_utc: datetime,
        seq: int | None = None,
        checksum: int | None = None,
    ) -> tuple[OrderBookSnapshot | None, bool]:
        """Apply an incremental L2 delta.

        Returns:
            ``(snapshot_or_none, needs_resync)``. When ``needs_resync`` is ``True``, the book
            has been marked stale due to a sequence gap, out-of-order update, or checksum mismatch.
        """
        uid = int(update_id)

        # If book was never initialized or is currently stale, wait for a fresh snapshot
        if self._is_stale or self._last_update_id <= 0:
            return None, True

        # Ignore duplicate/stale frames older than current state
        if uid <= self._last_update_id:
            return None, False

        # Strict sequence-gap check: update_id must advance by 1 (or seq must be monotonic)
        if self._strict_sequence and uid != self._last_update_id + 1:
            self._is_stale = True
            self._gap_count += 1
            logger.warning(
                "OrderBook sequence gap on %s: expected update_id=%d, got %d; marking feed stale.",
                self.symbol,
                self._last_update_id + 1,
                uid,
            )
            return None, True

        if seq is not None and self._last_seq is not None and int(seq) < self._last_seq:
            self._is_stale = True
            self._gap_count += 1
            logger.warning(
                "OrderBook seq regression on %s: prev=%d, got=%d; marking feed stale.",
                self.symbol,
                self._last_seq,
                int(seq),
            )
            return None, True

        for raw_p, raw_s in bids:
            p, s = float(raw_p), float(raw_s)
            if p <= 0:
                continue
            if s <= 0:
                self._bids.pop(p, None)
            else:
                self._bids[p] = s

        for raw_p, raw_s in asks:
            p, s = float(raw_p), float(raw_s)
            if p <= 0:
                continue
            if s <= 0:
                self._asks.pop(p, None)
            else:
                self._asks[p] = s

        self._last_update_id = uid
        if seq is not None:
            self._last_seq = int(seq)
        self._last_timestamp = ensure_utc(timestamp_utc)
        self._checksum = checksum

        snap = self.snapshot()
        if checksum is not None and not self.verify_checksum(snap, checksum):
            self._is_stale = True
            self._gap_count += 1
            logger.warning(
                "OrderBook checksum mismatch on %s (expected=%s); marking feed stale.",
                self.symbol,
                checksum,
            )
            return None, True

        return snap, False

    @staticmethod
    def compute_checksum(snap: OrderBookSnapshot, levels: int = 25) -> int:
        """Compute deterministic CRC32 checksum across top-N alternating bid/ask levels."""
        parts: list[str] = []
        n = min(levels, max(len(snap.bids), len(snap.asks)))
        for i in range(n):
            if i < len(snap.bids):
                parts.append(f"{snap.bids[i].price:g}:{snap.bids[i].size:g}")
            if i < len(snap.asks):
                parts.append(f"{snap.asks[i].price:g}:{snap.asks[i].size:g}")
        payload = ":".join(parts).encode("ascii")
        return zlib.crc32(payload) & 0xFFFFFFFF

    @classmethod
    def verify_checksum(cls, snap: OrderBookSnapshot, expected_checksum: int, levels: int = 25) -> bool:
        return cls.compute_checksum(snap, levels=levels) == (expected_checksum & 0xFFFFFFFF)

    def snapshot(self) -> OrderBookSnapshot:
        top_bids = tuple(
            OrderBookLevel(price=p, size=s)
            for p, s in sorted(self._bids.items(), key=lambda kv: kv[0], reverse=True)[: self._depth]
        )
        top_asks = tuple(
            OrderBookLevel(price=p, size=s)
            for p, s in sorted(self._asks.items(), key=lambda kv: kv[0])[: self._depth]
        )
        return OrderBookSnapshot(
            symbol=self.symbol,
            timestamp_utc=self._last_timestamp,
            update_id=self._last_update_id,
            bids=top_bids,
            asks=top_asks,
            checksum=self._checksum,
        )


class MicrostructureTracker:
    """Computes rolling OBI, CVD, trade intensity, VPIN, and composite toxicity per symbol."""

    def __init__(
        self,
        symbol: str,
        *,
        window_seconds: float = 60.0,
        obi_depth: int = 5,
        vpin_bucket_volume: float = 100.0,
        vpin_num_buckets: int = 20,
    ) -> None:
        self.symbol = symbol
        self._window = timedelta(seconds=max(1.0, window_seconds))
        self._obi_depth = max(1, obi_depth)
        self._vpin_bucket_vol = max(1e-6, vpin_bucket_volume)
        self._trades: deque[TradeTick] = deque(maxlen=5000)
        self._vpin_buckets: deque[float] = deque(maxlen=max(1, vpin_num_buckets))
        self._cur_bucket_buy = 0.0
        self._cur_bucket_sell = 0.0
        self._latest_book: OrderBookSnapshot | None = None
        self._lead_lag_bps: float = 0.0
        self._is_feed_stale: bool = False
        self._ofi_tracker = MultiLevelOFITracker(levels=self._obi_depth)
        self._hawkes = HawkesCascadeDetector()
        self._state = MicrostructureState(symbol=symbol, timestamp_utc=utc_now())

    @property
    def state(self) -> MicrostructureState:
        return self._state

    @property
    def latest_book(self) -> OrderBookSnapshot | None:
        return self._latest_book

    def set_feed_stale(self, stale: bool, now: datetime | None = None) -> MicrostructureState:
        self._is_feed_stale = stale
        if stale:
            self._ofi_tracker.reset()
        self._state = self._recompute(now or utc_now())
        return self._state

    def set_lead_lag_dislocation(self, dislocation_bps: float, now: datetime | None = None) -> MicrostructureState:
        self._lead_lag_bps = float(dislocation_bps)
        self._state = self._recompute(now or utc_now())
        return self._state

    def on_orderbook(self, snap: OrderBookSnapshot, *, is_stale: bool = False) -> MicrostructureState:
        self._latest_book = snap
        self._is_feed_stale = is_stale
        if is_stale:
            self._ofi_tracker.reset()
        else:
            self._ofi_tracker.update(snap)
        self._state = self._recompute(snap.timestamp_utc)
        return self._state

    def on_trade(self, tick: TradeTick) -> MicrostructureState:
        self._trades.append(tick)
        self._hawkes.on_event(
            tick.timestamp_utc,
            notional_usd=tick.size * tick.price,
            side=tick.side,
            is_liquidation=tick.is_liquidation,
        )
        if tick.side == Side.BUY:
            self._cur_bucket_buy += tick.size
        else:
            self._cur_bucket_sell += tick.size

        bucket_total = self._cur_bucket_buy + self._cur_bucket_sell
        if bucket_total >= self._vpin_bucket_vol:
            imbalance = abs(self._cur_bucket_buy - self._cur_bucket_sell) / bucket_total
            self._vpin_buckets.append(imbalance)
            self._cur_bucket_buy = 0.0
            self._cur_bucket_sell = 0.0

        self._state = self._recompute(tick.timestamp_utc)
        return self._state

    def _recompute(self, now: datetime) -> MicrostructureState:
        ts = ensure_utc(now)
        cutoff = ts - self._window
        while self._trades and self._trades[0].timestamp_utc < cutoff:
            self._trades.popleft()

        obi = self._latest_book.imbalance(self._obi_depth) if self._latest_book is not None else 0.0
        spread_bps = self._latest_book.spread_bps if self._latest_book is not None else 0.0
        micro_edge_bps = self._latest_book.micro_price_edge_bps if self._latest_book is not None else 0.0
        book_slope = self._latest_book.book_slope(20) if self._latest_book is not None else 0.0

        buy_vol = 0.0
        sell_vol = 0.0
        liq_imb = 0.0
        liq_usd = 0.0
        for t in self._trades:
            if t.side == Side.BUY:
                buy_vol += t.size
                if t.is_liquidation:
                    liq_imb += t.size
                    liq_usd += t.size * t.price
            else:
                sell_vol += t.size
                if t.is_liquidation:
                    liq_imb -= t.size
                    liq_usd += t.size * t.price

        cvd = buy_vol - sell_vol
        window_secs = max(1.0, self._window.total_seconds())
        trade_intensity = len(self._trades) / window_secs

        if self._vpin_buckets:
            vpin = sum(self._vpin_buckets) / len(self._vpin_buckets)
        elif (buy_vol + sell_vol) > 0:
            vpin = abs(cvd) / (buy_vol + sell_vol)
        else:
            vpin = 0.0

        # Composite adverse-selection toxicity score in [0, 1]
        # Blends VPIN (45%), OBI extremity (20%), lead-lag shock (20%), and forced liquidation cascade share (15%)
        lead_lag_component = min(1.0, abs(self._lead_lag_bps) / 15.0)
        total_vol = buy_vol + sell_vol
        liq_share = min(1.0, (abs(liq_imb) / total_vol) * 3.0) if total_vol > 0 else 0.0
        toxicity = min(
            1.0,
            max(0.0, 0.45 * vpin + 0.20 * abs(obi) + 0.20 * lead_lag_component + 0.15 * liq_share),
        )

        ofi_val = self._ofi_tracker.normalized_ofi
        hawkes_lam = self._hawkes.intensity_at(ts)
        hawkes_exh = self._hawkes.is_exhaustion_rollover(ts, ofi=ofi_val)

        return MicrostructureState(
            symbol=self.symbol,
            timestamp_utc=ts,
            obi=obi,
            cvd=cvd,
            trade_intensity=trade_intensity,
            vpin=vpin,
            toxicity_score=toxicity,
            lead_lag_dislocation_bps=self._lead_lag_bps,
            spread_bps=spread_bps,
            micro_price_edge_bps=micro_edge_bps,
            book_slope=book_slope,
            liquidation_imbalance=liq_imb,
            liquidation_usd_60s=liq_usd,
            ofi=ofi_val,
            hawkes_intensity=hawkes_lam,
            hawkes_exhaustion=hawkes_exh,
            is_feed_stale=self._is_feed_stale,
        )


class LiveStreamManager:
    """Subscribes to live bars, L2 order books, and trade tapes via ``BaseBroker``."""

    def __init__(self, broker: BaseBroker, max_bars_per_stream: int = 500) -> None:
        self._broker = broker
        self._max_bars = max_bars_per_stream
        self._buffers: dict[tuple[str, AssetClass, str], deque[Bar]] = defaultdict(
            lambda: deque(maxlen=self._max_bars)
        )
        self._listeners: dict[tuple[str, AssetClass, str], list[StreamListener]] = defaultdict(list)

        # Phase 1: L2 order-book & microstructure state per symbol
        self._orderbooks: dict[str, LocalOrderBook] = {}
        self._trackers: dict[str, MicrostructureTracker] = {}
        self._bar_subscribed: set[tuple[str, AssetClass, str]] = set()
        self._ob_subscribed: set[str] = set()
        self._trade_subscribed: set[str] = set()
        self._liq_subscribed: set[str] = set()
        self._unsubscribed_symbols: set[str] = set()
        self._book_listeners: dict[str, list[OrderBookListener]] = defaultdict(list)
        self._trade_listeners: dict[str, list[TradeTickListener]] = defaultdict(list)
        self._resync_locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    def reset_subscriptions(self) -> None:
        """Clear underlying broker WS subscription flags before a watchdog reconnect without losing buffers/listeners."""
        self._bar_subscribed.clear()
        self._ob_subscribed.clear()
        self._trade_subscribed.clear()
        self._liq_subscribed.clear()
        for book in self._orderbooks.values():
            book.mark_stale()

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

    def get_orderbook(self, symbol: str) -> OrderBookSnapshot | None:
        book = self._orderbooks.get(symbol)
        if book is None or book.is_stale:
            return None
        return book.snapshot()

    def get_microstructure(self, symbol: str) -> MicrostructureState | None:
        tracker = self._trackers.get(symbol)
        return tracker.state if tracker is not None else None

    def is_feed_stale(self, symbol: str) -> bool:
        book = self._orderbooks.get(symbol)
        return book.is_stale if book is not None else False

    def set_lead_lag_dislocation(self, symbol: str, dislocation_bps: float) -> MicrostructureState:
        tracker = self._trackers.setdefault(symbol, MicrostructureTracker(symbol))
        return tracker.set_lead_lag_dislocation(dislocation_bps)

    async def subscribe(
        self,
        instrument: Instrument,
        timeframe: str,
        listener: StreamListener,
    ) -> None:
        """Register a listener and subscribe to live bars on the underlying broker."""
        self._unsubscribed_symbols.discard(instrument.symbol)
        key = (instrument.symbol, instrument.asset_class, timeframe)
        if listener not in self._listeners[key]:
            self._listeners[key].append(listener)
        if key not in self._bar_subscribed:
            self._bar_subscribed.add(key)
            await self._broker.subscribe_bars(instrument, timeframe, self._on_bar)

    async def subscribe_orderbook(
        self,
        instrument: Instrument,
        listener: OrderBookListener | None = None,
        *,
        depth: int = 50,
    ) -> None:
        """Subscribe to L2 order book updates with automatic sequence-gap REST resync."""
        if not hasattr(self._broker, "subscribe_orderbook"):
            return
        sym = instrument.symbol
        self._unsubscribed_symbols.discard(sym)
        self._orderbooks.setdefault(sym, LocalOrderBook(sym, depth=depth))
        self._trackers.setdefault(sym, MicrostructureTracker(sym))
        if listener is not None and listener not in self._book_listeners[sym]:
            self._book_listeners[sym].append(listener)
        if sym not in self._ob_subscribed:
            self._ob_subscribed.add(sym)
            await self._broker.subscribe_orderbook(
                instrument,
                lambda msg: self._handle_orderbook_frame(instrument, msg),
                depth=depth,
            )

    async def subscribe_trades(
        self,
        instrument: Instrument,
        listener: TradeTickListener | None = None,
    ) -> None:
        """Subscribe to public trade tape ticks and update rolling CVD / VPIN state."""
        sym = instrument.symbol
        self._unsubscribed_symbols.discard(sym)
        self._trackers.setdefault(sym, MicrostructureTracker(sym))
        if listener is not None and listener not in self._trade_listeners[sym]:
            self._trade_listeners[sym].append(listener)
        if sym not in self._trade_subscribed and hasattr(self._broker, "subscribe_trades"):
            self._trade_subscribed.add(sym)
            await self._broker.subscribe_trades(instrument, self._handle_trade_tick)

    async def resync_orderbook(
        self,
        instrument: Instrument,
        *,
        depth: int = 50,
    ) -> OrderBookSnapshot | None:
        """Fetch a fresh REST order-book snapshot and apply it to both local book and microstructure tracker."""
        if not hasattr(self._broker, "fetch_orderbook_snapshot"):
            return None
        sym = instrument.symbol
        async with self._resync_locks[sym]:
            snap: OrderBookSnapshot = await self._broker.fetch_orderbook_snapshot(instrument, depth=depth)
            book = self._orderbooks.setdefault(sym, LocalOrderBook(sym, depth=depth))
            applied = book.apply_snapshot(snap)
            tracker = self._trackers.setdefault(sym, MicrostructureTracker(sym))
            state = tracker.on_orderbook(applied, is_stale=False)
            await self._dispatch_book(sym, applied, state)
            return applied

    async def subscribe_liquidations(self, instrument: Instrument) -> None:
        """Subscribe to real-time forced liquidation prints and route into ``MicrostructureTracker``."""
        sym = instrument.symbol
        self._unsubscribed_symbols.discard(sym)
        if sym in self._liq_subscribed or not hasattr(self._broker, "subscribe_liquidations"):
            return
        self._trackers.setdefault(sym, MicrostructureTracker(sym))
        self._liq_subscribed.add(sym)
        await self._broker.subscribe_liquidations(instrument, self._handle_trade_tick)

    async def unsubscribe_symbol(
        self,
        instrument: Instrument,
        timeframes: tuple[str, ...] = ("1h", "4h"),
        *,
        depth: int = 50,
    ) -> None:
        """Unsubscribe and release buffers/listeners for an evicted dynamic symbol."""
        sym = instrument.symbol
        self._unsubscribed_symbols.add(sym)
        for key in [k for k in list(self._listeners.keys()) if k[0] == sym]:
            self._listeners.pop(key, None)
        for key in [k for k in list(self._bar_subscribed) if k[0] == sym]:
            self._bar_subscribed.discard(key)
        for key in [k for k in list(self._buffers.keys()) if k[0] == sym]:
            self._buffers.pop(key, None)

        self._ob_subscribed.discard(sym)
        self._trade_subscribed.discard(sym)
        self._liq_subscribed.discard(sym)
        self._book_listeners.pop(sym, None)
        self._trade_listeners.pop(sym, None)
        self._orderbooks.pop(sym, None)
        self._trackers.pop(sym, None)
        self._resync_locks.pop(sym, None)

        if hasattr(self._broker, "unsubscribe_symbol"):
            await self._broker.unsubscribe_symbol(instrument, timeframes, depth=depth)

    async def _handle_orderbook_frame(self, instrument: Instrument, frame: dict[str, Any]) -> None:
        sym = instrument.symbol
        if sym in self._unsubscribed_symbols:
            return
        book = self._orderbooks.setdefault(sym, LocalOrderBook(sym))
        tracker = self._trackers.setdefault(sym, MicrostructureTracker(sym))

        frame_type = str(frame.get("type", "delta")).lower()
        bids = frame.get("bids", [])
        asks = frame.get("asks", [])
        uid = int(frame.get("update_id", 0))
        seq = frame.get("seq")
        checksum = frame.get("checksum")
        ts = ensure_utc(frame.get("timestamp_utc") or utc_now())

        if frame_type == "snapshot":
            snap = book.apply_snapshot(
                bids=bids,
                asks=asks,
                update_id=uid,
                timestamp_utc=ts,
                seq=seq,
                checksum=checksum,
            )
            state = tracker.on_orderbook(snap, is_stale=False)
            await self._dispatch_book(sym, snap, state)
            return

        snap, needs_resync = book.apply_delta(
            bids=bids,
            asks=asks,
            update_id=uid,
            timestamp_utc=ts,
            seq=seq,
            checksum=checksum,
        )
        if needs_resync:
            tracker.set_feed_stale(True, now=ts)
            await self._resync_orderbook(instrument)
            return

        if snap is not None:
            state = tracker.on_orderbook(snap, is_stale=False)
            await self._dispatch_book(sym, snap, state)

    async def _resync_orderbook(self, instrument: Instrument) -> None:
        """Trigger REST L2 snapshot resync under a per-symbol lock to recover from gaps."""
        sym = instrument.symbol
        if not hasattr(self._broker, "fetch_orderbook_snapshot"):
            return
        async with self._resync_locks[sym]:
            book = self._orderbooks.get(sym)
            if book is None or not book.is_stale:
                return
            try:
                snap: OrderBookSnapshot = await self._broker.fetch_orderbook_snapshot(instrument)
                book.apply_snapshot(
                    bids=[(lvl.price, lvl.size) for lvl in snap.bids],
                    asks=[(lvl.price, lvl.size) for lvl in snap.asks],
                    update_id=snap.update_id,
                    timestamp_utc=snap.timestamp_utc,
                    checksum=snap.checksum,
                )
                tracker = self._trackers.setdefault(sym, MicrostructureTracker(sym))
                state = tracker.on_orderbook(snap, is_stale=False)
                logger.info("Resynced L2 order book for %s via REST (update_id=%d)", sym, snap.update_id)
                await self._dispatch_book(sym, snap, state)
            except Exception as exc:
                logger.warning("L2 order-book REST resync failed for %s: %s", sym, exc)

    async def _dispatch_book(
        self,
        symbol: str,
        snap: OrderBookSnapshot,
        state: MicrostructureState,
    ) -> None:
        for listener in list(self._book_listeners.get(symbol, [])):
            res = listener(snap, state)
            if inspect.isawaitable(res):
                await res

    async def _handle_trade_tick(self, tick: TradeTick) -> None:
        if tick.symbol in self._unsubscribed_symbols:
            return
        tracker = self._trackers.setdefault(tick.symbol, MicrostructureTracker(tick.symbol))
        state = tracker.on_trade(tick)
        for listener in list(self._trade_listeners.get(tick.symbol, [])):
            res = listener(tick, state)
            if inspect.isawaitable(res):
                await res

    async def _on_bar(self, bar: Bar) -> None:
        if bar.instrument.symbol in self._unsubscribed_symbols:
            return
        key = (bar.instrument.symbol, bar.instrument.asset_class, bar.timeframe)
        self._buffers[key].append(bar)
        df = self.get_dataframe(bar.instrument, bar.timeframe)
        for listener in list(self._listeners.get(key, [])):
            res = listener(bar, df)
            if inspect.isawaitable(res):
                await res
