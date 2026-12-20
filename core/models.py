"""Core domain models, UTC timestamp normalization, tick/step rounding, and multiplier math."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP
from enum import Enum
from typing import Any
from uuid import uuid4

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

OHLCV_COLUMNS: tuple[str, ...] = ("timestamp", "open", "high", "low", "close", "volume")


class AssetClass(str, Enum):
    """Supported asset classes across Interactive Brokers and Bybit."""

    EQUITY = "EQUITY"
    FUTURE = "FUTURE"
    CRYPTO_SPOT = "CRYPTO_SPOT"
    CRYPTO_PERP = "CRYPTO_PERP"


# Backwards-compatible alias
AssetType = AssetClass


class Side(str, Enum):
    """Order execution side."""

    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    """Supported order types."""

    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP = "STOP"
    STOP_LIMIT = "STOP_LIMIT"


class TimeInForce(str, Enum):
    """Order time-in-force policies."""

    DAY = "DAY"
    GTC = "GTC"
    IOC = "IOC"
    FOK = "FOK"
    POST_ONLY = "PostOnly"


class OrderStatus(str, Enum):
    """Lifecycle states of an order."""

    PENDING = "PENDING"
    SUBMITTED = "SUBMITTED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


class SignalAction(str, Enum):
    """Strategy directional intent."""

    LONG = "LONG"
    SHORT = "SHORT"
    EXIT = "EXIT"
    FLAT = "FLAT"


def utc_now() -> datetime:
    """Return the current timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def ensure_utc(
    value: datetime | pd.Timestamp | int | float | str,
    *,
    assume_utc_if_naive: bool = False,
) -> datetime:
    """Normalize a timestamp to a timezone-aware UTC ``datetime``.

    Raises:
        ValueError: If ``value`` is a naive datetime/string and ``assume_utc_if_naive`` is False.
    """
    if isinstance(value, pd.Timestamp):
        if value.tzinfo is None:
            if not assume_utc_if_naive:
                raise ValueError("Naive pandas.Timestamp is not allowed; timestamps must be UTC.")
            return value.tz_localize("UTC").to_pydatetime()
        return value.tz_convert("UTC").to_pydatetime()

    if isinstance(value, datetime):
        if value.tzinfo is None:
            if not assume_utc_if_naive:
                raise ValueError("Naive datetime is not allowed; timestamps must be UTC.")
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    if isinstance(value, (int, float)):
        # Treat values > 1e12 as epoch milliseconds, otherwise epoch seconds.
        seconds = float(value) / 1000.0 if abs(value) > 1e12 else float(value)
        return datetime.fromtimestamp(seconds, tz=timezone.utc)

    if isinstance(value, str):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return ensure_utc(parsed, assume_utc_if_naive=assume_utc_if_naive)

    raise TypeError(f"Unsupported timestamp type: {type(value)!r}")


def standardize_ohlcv_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and standardize an OHLCV DataFrame across all asset classes.

    Enforces:
    - Canonical columns: ``timestamp, open, high, low, close, volume``
    - ``timestamp`` dtype: ``datetime64[ns, UTC]``
    - OHLCV numeric columns: ``float64``
    - Sorted ascending by ``timestamp`` with duplicate timestamps deduplicated.
    """
    if df.empty:
        return pd.DataFrame(
            {
                "timestamp": pd.Series(dtype="datetime64[ns, UTC]"),
                "open": pd.Series(dtype="float64"),
                "high": pd.Series(dtype="float64"),
                "low": pd.Series(dtype="float64"),
                "close": pd.Series(dtype="float64"),
                "volume": pd.Series(dtype="float64"),
            }
        )

    out = df.copy()
    if "timestamp" not in out.columns and isinstance(out.index, pd.DatetimeIndex):
        out = out.reset_index().rename(columns={out.index.name or "index": "timestamp"})

    missing = [col for col in OHLCV_COLUMNS if col not in out.columns]
    if missing:
        raise ValueError(f"OHLCV DataFrame is missing required columns: {missing}")

    out = out.loc[:, list(OHLCV_COLUMNS)].copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True).astype("datetime64[ns, UTC]")
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = out[col].astype("float64")

    out = out.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last")
    return out.reset_index(drop=True)


class Instrument(BaseModel):
    """Canonical instrument specification with tick/step rounding and contract multiplier math."""

    model_config = ConfigDict(frozen=True)

    symbol: str
    exchange: str = ""
    currency: str = "USD"
    asset_class: AssetClass
    tick_size: float = Field(default=0.01, gt=0.0)
    qty_step: float = Field(default=1.0, gt=0.0)
    contract_multiplier: float = Field(default=1.0, gt=0.0)
    expiry: str | None = None
    min_qty: float | None = Field(default=None, gt=0.0)

    @property
    def effective_min_qty(self) -> float:
        return self.min_qty if self.min_qty is not None else self.qty_step

    def round_price(self, price: float, *, mode: str = "nearest") -> float:
        """Round price to a valid tick increment using Decimal arithmetic.

        Args:
            price: Raw price value.
            mode: ``"nearest"`` (ROUND_HALF_UP), ``"down"`` (ROUND_DOWN), or ``"up"`` (ceiling).
        """
        d_price = Decimal(str(price))
        d_tick = Decimal(str(self.tick_size))
        ticks = d_price / d_tick
        if mode == "nearest":
            rounded_ticks = ticks.quantize(Decimal("1"), rounding=ROUND_HALF_UP)
        elif mode == "down":
            rounded_ticks = ticks.quantize(Decimal("1"), rounding=ROUND_DOWN)
        elif mode == "up":
            floored = ticks.quantize(Decimal("1"), rounding=ROUND_DOWN)
            rounded_ticks = floored if floored == ticks else floored + Decimal("1")
        else:
            raise ValueError(f"Unsupported rounding mode: {mode!r}")
        return float(rounded_ticks * d_tick)

    def round_qty(self, qty: float) -> float:
        """Floor quantity to a valid ``qty_step`` increment (returns 0.0 if below min_qty)."""
        if qty <= 0:
            return 0.0
        d_qty = Decimal(str(qty))
        d_step = Decimal(str(self.qty_step))
        rounded = (d_qty / d_step).quantize(Decimal("1"), rounding=ROUND_DOWN) * d_step
        result = float(rounded)
        return result if result >= self.effective_min_qty else 0.0

    def tick_value(self) -> float:
        """Dollar/quote value of a single tick movement for 1 contract/unit."""
        return float(Decimal(str(self.tick_size)) * Decimal(str(self.contract_multiplier)))

    def notional_value(self, quantity: float, price: float) -> float:
        """Gross notional exposure: ``|quantity| * price * contract_multiplier``."""
        return abs(quantity) * price * self.contract_multiplier

    def pnl(self, signed_quantity: float, entry_price: float, exit_price: float) -> float:
        """Compute PnL for a signed position: ``signed_quantity * (exit - entry) * multiplier``."""
        return signed_quantity * (exit_price - entry_price) * self.contract_multiplier


# Backwards-compatible alias
InstrumentSpec = Instrument


class Bar(BaseModel):
    """Standardized OHLCV bar with mandatory UTC timestamp and Instrument reference."""

    model_config = ConfigDict(frozen=True)

    timestamp: datetime
    open: float = Field(gt=0.0)
    high: float = Field(gt=0.0)
    low: float = Field(gt=0.0)
    close: float = Field(gt=0.0)
    volume: float = Field(ge=0.0)
    instrument: Instrument
    timeframe: str = "1m"

    @field_validator("timestamp", mode="before")
    @classmethod
    def _validate_utc(cls, value: Any) -> datetime:
        return ensure_utc(value, assume_utc_if_naive=False)

    @model_validator(mode="after")
    def _validate_ohlc_bounds(self) -> "Bar":
        if self.high < max(self.open, self.close):
            raise ValueError("Bar high must be >= max(open, close).")
        if self.low > min(self.open, self.close):
            raise ValueError("Bar low must be <= min(open, close).")
        return self


def bars_to_dataframe(bars: list[Bar]) -> pd.DataFrame:
    """Convert a list of ``Bar`` models into a standardized UTC OHLCV DataFrame."""
    if not bars:
        return standardize_ohlcv_df(pd.DataFrame())
    rows = [
        {
            "timestamp": b.timestamp,
            "open": b.open,
            "high": b.high,
            "low": b.low,
            "close": b.close,
            "volume": b.volume,
        }
        for b in bars
    ]
    return standardize_ohlcv_df(pd.DataFrame(rows))


class Signal(BaseModel):
    """Broker-agnostic trading signal emitted by a strategy."""

    model_config = ConfigDict(frozen=True)

    strategy_id: str
    instrument: Instrument
    action: SignalAction
    timestamp: datetime = Field(default_factory=utc_now)
    strength: float = Field(default=1.0, ge=0.0, le=1.0)
    target_risk_pct: float | None = Field(default=None, gt=0.0, le=0.25)
    entry_price: float | None = Field(default=None, gt=0.0)
    stop_loss: float | None = Field(default=None, gt=0.0)
    take_profit: float | None = Field(default=None, gt=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def stop_loss_price(self) -> float | None:
        """Canonical alias for ``stop_loss``."""
        return self.stop_loss

    @model_validator(mode="before")
    @classmethod
    def _accept_stop_loss_price_alias(cls, data: Any) -> Any:
        if isinstance(data, dict) and "stop_loss_price" in data and "stop_loss" not in data:
            copied = dict(data)
            copied["stop_loss"] = copied.pop("stop_loss_price")
            return copied
        return data

    @field_validator("timestamp", mode="before")
    @classmethod
    def _validate_utc(cls, value: Any) -> datetime:
        return ensure_utc(value, assume_utc_if_naive=False)


class OrderRequest(BaseModel):
    """Order instruction that MUST be approved by RiskManager before broker submission."""

    client_order_id: str = Field(default_factory=lambda: uuid4().hex)
    instrument: Instrument
    side: Side
    order_type: OrderType = OrderType.MARKET
    quantity: float = Field(gt=0.0)
    limit_price: float | None = Field(default=None, gt=0.0)
    stop_price: float | None = Field(default=None, gt=0.0)
    stop_loss: float | None = Field(default=None, gt=0.0)
    take_profit: float | None = Field(default=None, gt=0.0)
    time_in_force: TimeInForce = TimeInForce.GTC
    reduce_only: bool = False
    strategy_id: str = ""
    timestamp: datetime = Field(default_factory=utc_now)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("timestamp", mode="before")
    @classmethod
    def _validate_utc(cls, value: Any) -> datetime:
        return ensure_utc(value, assume_utc_if_naive=False)

    @model_validator(mode="after")
    def _validate_prices(self) -> "OrderRequest":
        if self.order_type in {OrderType.LIMIT, OrderType.STOP_LIMIT} and self.limit_price is None:
            raise ValueError(f"{self.order_type.value} order requires limit_price.")
        if self.order_type in {OrderType.STOP, OrderType.STOP_LIMIT} and self.stop_price is None:
            raise ValueError(f"{self.order_type.value} order requires stop_price.")
        return self


class OrderResult(BaseModel):
    """Normalized broker response for an order submission or status query."""

    client_order_id: str
    instrument: Instrument
    side: Side
    order_type: OrderType = OrderType.MARKET
    quantity: float = Field(default=0.0, ge=0.0)
    limit_price: float | None = Field(default=None, gt=0.0)
    stop_price: float | None = Field(default=None, gt=0.0)
    status: OrderStatus
    filled_qty: float = Field(default=0.0, ge=0.0)
    avg_fill_price: float = Field(default=0.0, ge=0.0)
    broker_order_id: str = ""
    commission: float = Field(default=0.0)  # Negative values represent maker rebates / fee credits
    timestamp: datetime = Field(default_factory=utc_now)
    raw: dict[str, Any] = Field(default_factory=dict)

    @field_validator("timestamp", mode="before")
    @classmethod
    def _validate_utc(cls, value: Any) -> datetime:
        return ensure_utc(value, assume_utc_if_naive=False)


class Position(BaseModel):
    """Normalized open position across equities, futures, and crypto."""

    instrument: Instrument
    quantity: float  # Signed: positive = long, negative = short, 0 = flat
    avg_entry_price: float = Field(ge=0.0)
    unrealized_pnl: float = 0.0
    market_price: float = Field(default=0.0, ge=0.0)
    realized_pnl: float = 0.0
    stop_loss: float | None = Field(default=None, ge=0.0)
    liq_price: float | None = Field(default=None, ge=0.0)
    updated_at: datetime = Field(default_factory=utc_now)

    @field_validator("updated_at", mode="before")
    @classmethod
    def _validate_utc(cls, value: Any) -> datetime:
        return ensure_utc(value, assume_utc_if_naive=False)

    @property
    def is_flat(self) -> bool:
        return self.quantity == 0.0

    @property
    def notional_value(self) -> float:
        mark = self.market_price if self.market_price > 0 else self.avg_entry_price
        return self.instrument.notional_value(self.quantity, mark)

    def compute_unrealized_pnl(self, mark_price: float) -> float:
        """Compute unrealized PnL at ``mark_price`` using the instrument's contract multiplier."""
        return self.instrument.pnl(self.quantity, self.avg_entry_price, mark_price)


# ---------------------------------------------------------------------------
# Phase 1: Tick-Level L2 Order Book & Trade Tape Microstructure Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class OrderBookLevel:
    """Single price level in an L2 order book."""

    price: float
    size: float

    def __post_init__(self) -> None:
        if self.price <= 0.0:
            raise ValueError(f"OrderBookLevel price must be > 0, got {self.price}")
        if self.size < 0.0:
            raise ValueError(f"OrderBookLevel size must be >= 0, got {self.size}")


@dataclass(frozen=True, slots=True)
class OrderBookSnapshot:
    """Immutable, slotted L2 order-book snapshot with UTC timestamp & microstructure helpers."""

    symbol: str
    timestamp_utc: datetime
    update_id: int
    bids: tuple[OrderBookLevel, ...]
    asks: tuple[OrderBookLevel, ...]
    checksum: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "timestamp_utc",
            ensure_utc(self.timestamp_utc, assume_utc_if_naive=False),
        )
        if not isinstance(self.bids, tuple):
            object.__setattr__(self, "bids", tuple(self.bids))
        if not isinstance(self.asks, tuple):
            object.__setattr__(self, "asks", tuple(self.asks))

    @property
    def best_bid(self) -> float:
        return self.bids[0].price if self.bids else 0.0

    @property
    def best_ask(self) -> float:
        return self.asks[0].price if self.asks else 0.0

    @property
    def best_bid_size(self) -> float:
        return self.bids[0].size if self.bids else 0.0

    @property
    def best_ask_size(self) -> float:
        return self.asks[0].size if self.asks else 0.0

    @property
    def mid_price(self) -> float:
        if self.best_bid > 0.0 and self.best_ask > 0.0:
            return 0.5 * (self.best_bid + self.best_ask)
        return self.best_bid or self.best_ask

    @property
    def spread_bps(self) -> float:
        mid = self.mid_price
        if mid <= 0.0 or self.best_bid <= 0.0 or self.best_ask <= 0.0:
            return 0.0
        return ((self.best_ask - self.best_bid) / mid) * 10_000.0

    @property
    def micro_price(self) -> float:
        """Stoikov volume-weighted micro-price incorporating top-of-book queue asymmetry."""
        if self.best_bid <= 0.0 or self.best_ask <= 0.0:
            return self.mid_price
        denom = self.best_bid_size + self.best_ask_size
        if denom <= 0.0:
            return self.mid_price
        return (self.best_bid * self.best_ask_size + self.best_ask * self.best_bid_size) / denom

    @property
    def micro_price_edge_bps(self) -> float:
        """Signed Stoikov micro-price dislocation vs mid-price in basis points."""
        mid = self.mid_price
        if mid <= 0.0:
            return 0.0
        return ((self.micro_price - mid) / mid) * 10_000.0

    def book_slope(self, depth: int = 20) -> float:
        """Distance-weighted multi-level book elasticity asymmetry in ``[-1.0, +1.0]``."""
        mid = self.mid_price
        if mid <= 0.0:
            return 0.0
        n = max(1, depth)
        bid_w = 0.0
        for lvl in self.bids[:n]:
            dist_bps = max(0.0, (mid - lvl.price) / mid * 10_000.0)
            bid_w += lvl.size / (1.0 + dist_bps / 5.0)
        ask_w = 0.0
        for lvl in self.asks[:n]:
            dist_bps = max(0.0, (lvl.price - mid) / mid * 10_000.0)
            ask_w += lvl.size / (1.0 + dist_bps / 5.0)
        tot = bid_w + ask_w
        if tot <= 0.0:
            return 0.0
        return (bid_w - ask_w) / tot

    def imbalance(self, depth: int = 5) -> float:
        """Top-N Order Book Imbalance in ``[-1.0, +1.0]``: ``(bid_vol - ask_vol) / (bid_vol + ask_vol)``."""
        n = max(1, depth)
        bid_vol = sum(lvl.size for lvl in self.bids[:n])
        ask_vol = sum(lvl.size for lvl in self.asks[:n])
        total = bid_vol + ask_vol
        if total <= 0.0:
            return 0.0
        return (bid_vol - ask_vol) / total

    def volume_at_price(self, side: Side, price: float, tol: float = 1e-9) -> float:
        """Return resting size at ``price`` on the given side of the book."""
        levels = self.bids if side == Side.BUY else self.asks
        for lvl in levels:
            if abs(lvl.price - price) <= tol:
                return lvl.size
        return 0.0


@dataclass(frozen=True, slots=True)
class TradeTick:
    """Single public trade print from the exchange trade tape."""

    symbol: str
    timestamp_utc: datetime
    price: float
    size: float
    side: Side
    is_liquidation: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "timestamp_utc",
            ensure_utc(self.timestamp_utc, assume_utc_if_naive=False),
        )
        if self.price <= 0.0:
            raise ValueError(f"TradeTick price must be > 0, got {self.price}")
        if self.size < 0.0:
            raise ValueError(f"TradeTick size must be >= 0, got {self.size}")


@dataclass(frozen=True, slots=True)
class MicrostructureState:
    """Rolling real-time order-book & trade-tape microstructure state for a symbol."""

    symbol: str
    timestamp_utc: datetime
    obi: float = 0.0  # Top-N Order Book Imbalance in [-1, +1]
    cvd: float = 0.0  # Rolling Cumulative Volume Delta (buy_vol - sell_vol)
    trade_intensity: float = 0.0  # Trades per second over rolling window
    vpin: float = 0.0  # Volume-Synchronized Probability of Informed Trading in [0, 1]
    toxicity_score: float = 0.0  # Composite adverse-selection toxicity score in [0, 1]
    lead_lag_dislocation_bps: float = 0.0  # External venue mid vs local mid (bps)
    spread_bps: float = 0.0
    micro_price_edge_bps: float = 0.0  # Stoikov micro-price vs mid-price (bps)
    book_slope: float = 0.0  # Distance-weighted 20-level liquidity asymmetry in [-1, +1]
    liquidation_imbalance: float = 0.0  # Signed liquidation volume (buy_liq - sell_liq)
    liquidation_usd_60s: float = 0.0  # Rolling window USD forced-liquidation notional
    ofi: float = 0.0  # Normalized Multi-Level Cont-Kukanov-Stoikov Order Flow Imbalance in [-1, +1]
    hawkes_intensity: float = 0.0  # Self-exciting Hawkes cascade intensity lambda(t)
    hawkes_exhaustion: bool = False  # True when a cascade peaked and rolled over with OFI absorption
    is_feed_stale: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "timestamp_utc",
            ensure_utc(self.timestamp_utc, assume_utc_if_naive=False),
        )


@dataclass(frozen=True, slots=True)
class PrivateExecutionEvent:
    """Normalized private WebSocket execution or position update event."""

    broker: str
    event_type: str  # "execution" | "order" | "position"
    symbol: str
    timestamp_utc: datetime
    broker_order_id: str = ""
    client_order_id: str = ""
    side: Side | None = None
    filled_qty: float = 0.0
    avg_fill_price: float = 0.0
    commission: float = 0.0
    status: OrderStatus | None = None
    position_qty: float | None = None
    position_entry_price: float | None = None
    stop_loss: float | None = None
    liq_price: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "timestamp_utc",
            ensure_utc(self.timestamp_utc, assume_utc_if_naive=False),
        )
