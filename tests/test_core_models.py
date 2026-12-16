"""Unit tests for core/models.py and brokers/base.py: UTC enforcement, tick/step rounding, and futures multiplier math."""

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest
from pydantic import ValidationError

from brokers.base import BaseBroker
from core.models import (
    OHLCV_COLUMNS,
    AssetClass,
    Bar,
    Instrument,
    OrderRequest,
    OrderResult,
    OrderStatus,
    OrderType,
    Position,
    Side,
    bars_to_dataframe,
    ensure_utc,
    standardize_ohlcv_df,
)


def _es_future() -> Instrument:
    return Instrument(
        symbol="ES",
        exchange="CME",
        currency="USD",
        asset_class=AssetClass.FUTURE,
        tick_size=0.25,
        qty_step=1.0,
        contract_multiplier=50.0,
        expiry="202606",
    )


def _btc_perp() -> Instrument:
    return Instrument(
        symbol="BTCUSDT",
        exchange="BYBIT",
        currency="USDT",
        asset_class=AssetClass.CRYPTO_PERP,
        tick_size=0.1,
        qty_step=0.001,
        contract_multiplier=1.0,
    )


def _aapl_equity() -> Instrument:
    return Instrument(
        symbol="AAPL",
        exchange="SMART",
        currency="USD",
        asset_class=AssetClass.EQUITY,
        tick_size=0.01,
        qty_step=1.0,
    )


# ---------------------------------------------------------------------------
# UTC Timestamp Enforcement
# ---------------------------------------------------------------------------


def test_bar_rejects_naive_timestamp() -> None:
    with pytest.raises(ValidationError, match="Naive datetime"):
        Bar(
            timestamp=datetime(2026, 1, 1, 10, 0, 0),
            open=100.0,
            high=101.0,
            low=99.0,
            close=100.5,
            volume=1000.0,
            instrument=_aapl_equity(),
        )


def test_bar_normalizes_offset_timestamp_to_utc() -> None:
    est = timezone(timedelta(hours=-5))
    bar = Bar(
        timestamp=datetime(2026, 1, 1, 9, 30, 0, tzinfo=est),
        open=5000.0,
        high=5005.0,
        low=4998.0,
        close=5002.0,
        volume=500.0,
        instrument=_es_future(),
    )
    assert bar.timestamp.tzinfo == timezone.utc
    assert bar.timestamp.hour == 14
    assert bar.timestamp.minute == 30


def test_order_request_and_position_reject_naive_timestamps() -> None:
    naive = datetime(2026, 5, 1, 12, 0, 0)
    with pytest.raises(ValidationError, match="Naive datetime"):
        OrderRequest(
            instrument=_aapl_equity(),
            side=Side.BUY,
            order_type=OrderType.MARKET,
            quantity=10.0,
            timestamp=naive,
        )

    with pytest.raises(ValidationError, match="Naive datetime"):
        Position(
            instrument=_aapl_equity(),
            quantity=10.0,
            avg_entry_price=150.0,
            updated_at=naive,
        )


def test_ensure_utc_handles_epoch_ms_seconds_and_iso() -> None:
    dt_sec = ensure_utc(1700000000)
    dt_ms = ensure_utc(1700000000000)
    assert dt_sec == dt_ms
    assert dt_sec.tzinfo == timezone.utc

    iso = ensure_utc("2026-06-01T10:00:00-04:00")
    assert iso == datetime(2026, 6, 1, 14, 0, 0, tzinfo=timezone.utc)


def test_standardize_ohlcv_df_enforces_ns_utc_and_dedupes() -> None:
    raw = pd.DataFrame(
        {
            "timestamp": ["2026-01-01T15:15:00Z", "2026-01-01T15:00:00Z", "2026-01-01T15:00:00Z"],
            "open": [101, 100, 100.5],
            "high": [102, 101, 101.5],
            "low": [100, 99, 99.5],
            "close": [101.5, 100.5, 101.0],
            "volume": [200, 100, 150],
            "extra_col": [1, 2, 3],
        }
    )
    df = standardize_ohlcv_df(raw)
    assert tuple(df.columns) == OHLCV_COLUMNS
    assert str(df["timestamp"].dtype) == "datetime64[ns, UTC]"
    assert len(df) == 2
    assert df["timestamp"].is_monotonic_increasing
    assert df.iloc[0]["close"] == 101.0


def test_bars_to_dataframe_preserves_ns_utc() -> None:
    inst = _btc_perp()
    bars = [
        Bar(
            timestamp=datetime(2026, 1, 1, 0, 15, tzinfo=timezone.utc),
            open=50000.0,
            high=50100.0,
            low=49950.0,
            close=50050.0,
            volume=12.0,
            instrument=inst,
        )
    ]
    df = bars_to_dataframe(bars)
    assert tuple(df.columns) == OHLCV_COLUMNS
    assert str(df["timestamp"].dtype) == "datetime64[ns, UTC]"
    assert len(df) == 1


# ---------------------------------------------------------------------------
# Tick & Step Rounding Helpers
# ---------------------------------------------------------------------------


def test_tick_rounding_futures_and_crypto() -> None:
    es = _es_future()
    assert es.round_price(5000.13) == 5000.25
    assert es.round_price(5000.12) == 5000.0
    assert es.round_price(5000.01, mode="up") == 5000.25
    assert es.round_price(5000.24, mode="down") == 5000.0

    btc = _btc_perp()
    assert btc.round_price(64251.16) == 64251.2
    assert btc.round_price(64251.14) == 64251.1


def test_qty_step_rounding_and_min_qty() -> None:
    es = _es_future()
    assert es.round_qty(3.9) == 3.0
    assert es.round_qty(0.99) == 0.0
    assert es.round_qty(-2.0) == 0.0

    btc = _btc_perp()
    assert btc.round_qty(0.1239) == 0.123
    assert btc.round_qty(0.0009) == 0.0


# ---------------------------------------------------------------------------
# Futures Contract Multiplier Math
# ---------------------------------------------------------------------------


def test_futures_multiplier_tick_value_notional_and_pnl() -> None:
    es = _es_future()  # tick_size=0.25, multiplier=50.0 -> $12.50 / tick
    assert es.tick_value() == pytest.approx(12.50)

    # 2 contracts at 5000.0 -> 2 * 5000 * 50 = $500,000 notional
    assert es.notional_value(2, 5000.0) == pytest.approx(500_000.0)
    assert es.notional_value(-2, 5000.0) == pytest.approx(500_000.0)

    # Long 2 ES from 5000.0 to 5010.5 (+10.5 pts * 50 * 2 = +$1,050)
    assert es.pnl(2.0, 5000.0, 5010.5) == pytest.approx(1050.0)
    # Short 2 ES from 5000.0 to 5010.5 (-$1,050)
    assert es.pnl(-2.0, 5000.0, 5010.5) == pytest.approx(-1050.0)
    # Short 2 ES from 5000.0 to 4990.0 (+10 pts * 50 * 2 = +$1,000)
    assert es.pnl(-2.0, 5000.0, 4990.0) == pytest.approx(1000.0)


def test_position_multiplier_notional_and_unrealized_pnl() -> None:
    nq = Instrument(
        symbol="NQ",
        exchange="CME",
        currency="USD",
        asset_class=AssetClass.FUTURE,
        tick_size=0.25,
        qty_step=1.0,
        contract_multiplier=20.0,
        expiry="202606",
    )
    pos = Position(
        instrument=nq,
        quantity=-3.0,
        avg_entry_price=20_000.0,
        market_price=19_950.0,
        unrealized_pnl=3_000.0,
    )
    # 3 contracts * 19,950 * 20 = $1,197,000
    assert pos.notional_value == pytest.approx(1_197_000.0)
    # Short 3 NQ from 20,000 -> 19,950 = +50 pts * 20 * 3 = +$3,000
    assert pos.compute_unrealized_pnl(19_950.0) == pytest.approx(3_000.0)


# ---------------------------------------------------------------------------
# OrderRequest / OrderResult / BaseBroker Contract Validation
# ---------------------------------------------------------------------------


def test_order_request_and_result_validation() -> None:
    inst = _aapl_equity()
    with pytest.raises(ValidationError, match="requires limit_price"):
        OrderRequest(
            instrument=inst,
            side=Side.BUY,
            order_type=OrderType.LIMIT,
            quantity=10.0,
        )

    req = OrderRequest(
        instrument=inst,
        side=Side.BUY,
        order_type=OrderType.LIMIT,
        quantity=10.0,
        limit_price=195.50,
    )
    res = OrderResult(
        client_order_id=req.client_order_id,
        instrument=inst,
        side=req.side,
        order_type=req.order_type,
        quantity=req.quantity,
        limit_price=req.limit_price,
        status=OrderStatus.FILLED,
        filled_qty=10.0,
        avg_fill_price=195.45,
    )
    assert res.filled_qty == 10.0
    assert res.status == OrderStatus.FILLED


def test_base_broker_cannot_be_instantiated_directly() -> None:
    with pytest.raises(TypeError):
        BaseBroker()  # type: ignore[abstract]
