"""Mocked unit tests for IBKRAdapter and BybitAdapter."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

import pytest

from brokers.bybit_adapter import BybitAdapter
from brokers.ibkr_adapter import IBKRAdapter
from config.settings import Settings
from core.models import AssetClass, Bar, Instrument, OrderRequest, OrderStatus, OrderType, Side


# ---------------------------------------------------------------------------
# Mock IBKR Client
# ---------------------------------------------------------------------------


class _FakeEvent:
    def __init__(self) -> None:
        self._handlers: list[Any] = []

    def __iadd__(self, handler: Any) -> "_FakeEvent":
        self._handlers.append(handler)
        return self

    def emit(self, *args: Any, **kwargs: Any) -> None:
        for handler in list(self._handlers):
            handler(*args, **kwargs)


class _FakeLiveBarList(list):
    def __init__(self) -> None:
        super().__init__()
        self.updateEvent = _FakeEvent()


class _MockIBClient:
    def __init__(self, *, fail_connect_times: int = 0, min_tick: float = 0.25) -> None:
        self._connected = False
        self._fail_connect_times = fail_connect_times
        self.connect_calls: list[dict[str, Any]] = []
        self.qualified_calls: list[Any] = []
        self.placed_orders: list[tuple[Any, Any]] = []
        self.cancelled_orders: list[Any] = []
        self.disconnectedEvent = _FakeEvent()
        self._min_tick = min_tick
        self._open_trades: list[Any] = []
        self._positions: list[Any] = []
        self.live_bars = _FakeLiveBarList()

    def isConnected(self) -> bool:
        return self._connected

    async def connectAsync(self, host: str, port: int, clientId: int, readonly: bool = False) -> None:
        self.connect_calls.append({"host": host, "port": port, "clientId": clientId, "readonly": readonly})
        if len(self.connect_calls) <= self._fail_connect_times:
            raise OSError("Transient IBKR connection error")
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    async def qualifyContractsAsync(self, *contracts: Any) -> list[Any]:
        self.qualified_calls.extend(contracts)
        return list(contracts)

    async def reqContractDetailsAsync(self, contract: Any) -> list[Any]:
        return [SimpleNamespace(minTick=self._min_tick)]

    async def reqHistoricalDataAsync(self, contract: Any, **kwargs: Any) -> Any:
        if kwargs.get("keepUpToDate"):
            return self.live_bars
        return [
            SimpleNamespace(
                date=datetime(2026, 1, 1, 14, 30, tzinfo=timezone.utc),
                open=5000.0,
                high=5005.0,
                low=4998.0,
                close=5002.0,
                volume=1200.0,
            )
        ]

    def placeOrder(self, contract: Any, ib_order: Any) -> Any:
        self.placed_orders.append((contract, ib_order))
        ib_order.orderId = 100 + len(self.placed_orders)
        trade = SimpleNamespace(
            contract=contract,
            order=ib_order,
            orderStatus=SimpleNamespace(status="Submitted", filled=0.0, avgFillPrice=0.0),
        )
        self._open_trades.append(trade)
        return trade

    def openTrades(self) -> list[Any]:
        return list(self._open_trades)

    def cancelOrder(self, order: Any) -> None:
        self.cancelled_orders.append(order)

    def positions(self) -> list[Any]:
        return list(self._positions)

    async def accountSummaryAsync(self, account: str = "") -> list[Any]:
        return [
            SimpleNamespace(account="DU123456", tag="NetLiquidation", value="100000.0"),
            SimpleNamespace(account="DU123456", tag="TotalCashValue", value="85000.0"),
            SimpleNamespace(account="DU123456", tag="BuyingPower", value="200000.0"),
        ]


# ---------------------------------------------------------------------------
# Mock Bybit Clients
# ---------------------------------------------------------------------------


class _MockBybitHTTP:
    def __init__(self, *, klines_by_call: list[list[list[str]]] | None = None) -> None:
        self._klines_by_call = list(klines_by_call or [])
        self.kline_calls: list[dict[str, Any]] = []
        self.placed_orders: list[dict[str, Any]] = []
        self.cancel_calls: list[dict[str, Any]] = []

    def get_server_time(self) -> dict[str, Any]:
        return {"retCode": 0, "result": {"timeSecond": "1767277800"}}

    def get_instruments_info(self, category: str, symbol: str) -> dict[str, Any]:
        if category == "spot":
            return {
                "retCode": 0,
                "result": {
                    "list": [
                        {
                            "symbol": symbol,
                            "priceFilter": {"tickSize": "0.01"},
                            "lotSizeFilter": {"basePrecision": "0.0001", "minOrderQty": "0.001"},
                        }
                    ]
                },
            }
        return {
            "retCode": 0,
            "result": {
                "list": [
                    {
                        "symbol": symbol,
                        "priceFilter": {"tickSize": "0.10"},
                        "lotSizeFilter": {"qtyStep": "0.001", "minOrderQty": "0.005"},
                    }
                ]
            },
        }

    def get_kline(self, **kwargs: Any) -> dict[str, Any]:
        self.kline_calls.append(kwargs)
        rows = self._klines_by_call.pop(0) if self._klines_by_call else []
        return {"retCode": 0, "result": {"list": rows}}

    def place_order(self, **kwargs: Any) -> dict[str, Any]:
        self.placed_orders.append(kwargs)
        return {"retCode": 0, "result": {"orderId": f"BYB-{len(self.placed_orders)}"}}

    def cancel_all_orders(self, **kwargs: Any) -> dict[str, Any]:
        self.cancel_calls.append(kwargs)
        return {"retCode": 0, "result": {"list": [{"orderId": "BYB-1"}]}}

    def get_positions(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "retCode": 0,
            "result": {
                "list": [
                    {
                        "symbol": "BTCUSDT",
                        "side": "Buy",
                        "size": "0.05",
                        "avgPrice": "60000.0",
                        "markPrice": "61000.0",
                        "unrealisedPnl": "50.0",
                    }
                ]
            },
        }

    def get_wallet_balance(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "retCode": 0,
            "result": {
                "list": [
                    {
                        "totalEquity": "50000.0",
                        "totalWalletBalance": "49950.0",
                        "totalAvailableBalance": "45000.0",
                        "totalPerpUPL": "50.0",
                    }
                ]
            },
        }


class _MockBybitWS:
    def __init__(self) -> None:
        self.subscriptions: list[tuple[str, str, Any]] = []
        self.exited = False

    def kline_stream(self, interval: str, symbol: str, callback: Any) -> None:
        self.subscriptions.append((interval, symbol, callback))

    def exit(self) -> None:
        self.exited = True


# ---------------------------------------------------------------------------
# IBKRAdapter Tests
# ---------------------------------------------------------------------------


async def test_ibkr_connect_uses_settings_and_exponential_backoff() -> None:
    settings = Settings(_env_file=None, ibkr_host="127.0.0.1", ibkr_port=7497, ibkr_client_id=42)
    mock_ib = _MockIBClient(fail_connect_times=2)
    adapter = IBKRAdapter(
        settings=settings,
        ib_client=mock_ib,
        max_reconnect_attempts=3,
        base_backoff_seconds=0.01,
        max_backoff_seconds=0.05,
    )

    await adapter.connect()
    assert await adapter.health_check() is True
    assert len(mock_ib.connect_calls) == 3
    assert mock_ib.connect_calls[0]["port"] == 7497
    assert mock_ib.connect_calls[0]["clientId"] == 42


async def test_ibkr_qualifies_stock_future_and_crypto_and_fetches_utc_bars() -> None:
    mock_ib = _MockIBClient()
    adapter = IBKRAdapter(settings=Settings(_env_file=None), ib_client=mock_ib)
    await adapter.connect()

    mes = Instrument(
        symbol="MES",
        exchange="CME",
        currency="USD",
        asset_class=AssetClass.FUTURE,
        tick_size=0.25,
        qty_step=1.0,
        contract_multiplier=5.0,
        expiry="202606",
    )
    bars = await adapter.fetch_historical_bars(
        instrument=mes,
        timeframe="1h",
        start_utc=datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc),
        end_utc=datetime(2026, 1, 2, 0, 0, tzinfo=timezone.utc),
    )
    assert len(bars) == 1
    assert bars[0].timestamp.tzinfo == timezone.utc
    assert len(mock_ib.qualified_calls) == 1
    assert mock_ib.qualified_calls[0].symbol == "MES"
    assert mock_ib.qualified_calls[0].lastTradeDateOrContractMonth == "202606"

    btc_ibkr = Instrument(
        symbol="BTC",
        exchange="PAXOS",
        currency="USD",
        asset_class=AssetClass.CRYPTO_SPOT,
    )
    crypto_contract = await adapter._qualify_contract(btc_ibkr)
    assert crypto_contract.symbol == "BTC"


async def test_ibkr_place_order_rounds_price_to_contract_min_tick() -> None:
    mock_ib = _MockIBClient(min_tick=0.25)
    adapter = IBKRAdapter(settings=Settings(_env_file=None), ib_client=mock_ib)
    await adapter.connect()

    mes = Instrument(
        symbol="MES",
        exchange="CME",
        currency="USD",
        asset_class=AssetClass.FUTURE,
        tick_size=0.01,  # intentionally coarser/finer than exchange minTick=0.25
        qty_step=1.0,
        contract_multiplier=5.0,
        expiry="202606",
    )
    req = OrderRequest(
        instrument=mes,
        side=Side.BUY,
        order_type=OrderType.LIMIT,
        quantity=2.0,
        limit_price=5000.13,
    )
    res = await adapter.place_order(req)
    assert res.status == OrderStatus.SUBMITTED
    assert res.limit_price == 5000.25
    assert mock_ib.placed_orders[0][1].lmtPrice == 5000.25

    cancelled = await adapter.cancel_all_orders(mes)
    assert cancelled == 1

    balance = await adapter.get_account_balance()
    assert balance["equity"] == 100_000.0


async def test_ibkr_subscribe_bars_emits_utc_bar() -> None:
    mock_ib = _MockIBClient()
    adapter = IBKRAdapter(settings=Settings(_env_file=None), ib_client=mock_ib)
    await adapter.connect()

    aapl = Instrument(symbol="AAPL", exchange="SMART", currency="USD", asset_class=AssetClass.EQUITY)
    received: list[Bar] = []

    await adapter.subscribe_bars(aapl, "1m", lambda bar: received.append(bar))
    mock_ib.live_bars.append(
        SimpleNamespace(
            date=datetime(2026, 1, 1, 15, 0, tzinfo=timezone.utc),
            open=200.0,
            high=201.0,
            low=199.5,
            close=200.5,
            volume=500.0,
        )
    )
    mock_ib.live_bars.updateEvent.emit(mock_ib.live_bars, True)
    assert len(received) == 1
    assert received[0].timestamp.tzinfo == timezone.utc
    assert received[0].close == 200.5


async def test_ibkr_rejects_crypto_perp() -> None:
    adapter = IBKRAdapter(settings=Settings(_env_file=None), ib_client=_MockIBClient())
    btc_perp = Instrument(symbol="BTCUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP)
    with pytest.raises(ValueError, match="does not support"):
        await adapter.fetch_historical_bars(
            instrument=btc_perp,
            timeframe="15m",
            start_utc=datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc),
            end_utc=datetime(2026, 1, 2, 0, 0, tzinfo=timezone.utc),
        )


# ---------------------------------------------------------------------------
# BybitAdapter Tests
# ---------------------------------------------------------------------------


async def test_bybit_fetch_historical_bars_paginates_and_sorts_utc() -> None:
    t0 = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    # Build 4 hourly bars across 2 pages (page_limit=2), newest-first per page
    ms = [int((t0 + timedelta(hours=i)).timestamp() * 1000) for i in range(4)]
    page_1 = [
        [str(ms[3]), "50300", "50400", "50200", "50350", "10", "503500"],
        [str(ms[2]), "50200", "50300", "50100", "50250", "11", "552750"],
    ]
    page_2 = [
        [str(ms[1]), "50100", "50200", "50000", "50150", "12", "601800"],
        [str(ms[0]), "50000", "50100", "49900", "50050", "13", "650650"],
    ]
    http = _MockBybitHTTP(klines_by_call=[page_1, page_2])
    adapter = BybitAdapter(settings=Settings(_env_file=None), http_client=http, kline_page_limit=2)
    await adapter.connect()
    assert await adapter.health_check() is True

    btc = Instrument(symbol="BTCUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP)
    bars = await adapter.fetch_historical_bars(btc, "1h", t0, t0 + timedelta(hours=3))

    assert len(http.kline_calls) == 2
    assert http.kline_calls[0]["category"] == "linear"
    assert http.kline_calls[1]["end"] == ms[2] - 1
    assert len(bars) == 4
    assert [b.timestamp for b in bars] == [t0 + timedelta(hours=i) for i in range(4)]


async def test_bybit_place_order_enforces_tick_size_qty_step_and_min_order_qty() -> None:
    http = _MockBybitHTTP()
    adapter = BybitAdapter(settings=Settings(_env_file=None), http_client=http)

    btc = Instrument(symbol="BTCUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP)
    # tickSize=0.10, qtyStep=0.001, minOrderQty=0.005
    req = OrderRequest(
        instrument=btc,
        side=Side.BUY,
        order_type=OrderType.LIMIT,
        quantity=0.0129,
        limit_price=60123.46,
    )
    res = await adapter.place_order(req)
    assert res.quantity == 0.012
    assert res.limit_price == 60123.5
    assert http.placed_orders[0]["qty"] == "0.012"
    assert http.placed_orders[0]["price"] == "60123.5"
    assert http.placed_orders[0]["category"] == "linear"

    # Below minOrderQty=0.005 must raise ValueError before hitting exchange
    too_small = OrderRequest(
        instrument=btc,
        side=Side.BUY,
        order_type=OrderType.MARKET,
        quantity=0.004,
    )
    with pytest.raises(ValueError, match="below Bybit minOrderQty"):
        await adapter.place_order(too_small)


async def test_bybit_spot_routing_websocket_positions_and_balance() -> None:
    http = _MockBybitHTTP()
    ws_spot = _MockBybitWS()
    adapter = BybitAdapter(
        settings=Settings(_env_file=None),
        http_client=http,
        ws_clients={"spot": ws_spot},
    )

    eth_spot = Instrument(symbol="ETHUSDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_SPOT)
    received: list[Bar] = []
    await adapter.subscribe_bars(eth_spot, "15m", lambda bar: received.append(bar))
    assert len(ws_spot.subscriptions) == 1
    _, _, cb = ws_spot.subscriptions[0]

    # Unconfirmed kline ignored; confirmed kline emitted
    cb({"data": [{"start": 1767276900000, "open": "3000", "high": "3010", "low": "2990", "close": "3005", "volume": "5", "confirm": False}]})
    assert len(received) == 0
    cb({"data": [{"start": 1767276900000, "open": "3000", "high": "3010", "low": "2990", "close": "3005", "volume": "5", "confirm": True}]})
    assert len(received) == 1
    assert received[0].timestamp.tzinfo == timezone.utc

    positions = await adapter.get_positions()
    assert len(positions) == 1
    assert positions[0].quantity == 0.05

    balance = await adapter.get_account_balance()
    assert balance["equity"] == 50_000.0

    cancelled = await adapter.cancel_all_orders(eth_spot)
    assert cancelled == 1
    assert http.cancel_calls[0]["category"] == "spot"

    await adapter.disconnect()
    assert ws_spot.exited is True


async def test_bybit_rejects_equity_asset_class() -> None:
    adapter = BybitAdapter(settings=Settings(_env_file=None), http_client=_MockBybitHTTP())
    aapl = Instrument(symbol="AAPL", exchange="SMART", currency="USD", asset_class=AssetClass.EQUITY)
    with pytest.raises(ValueError, match="does not support"):
        await adapter.fetch_historical_bars(
            instrument=aapl,
            timeframe="15m",
            start_utc=datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc),
            end_utc=datetime(2026, 1, 2, 0, 0, tzinfo=timezone.utc),
        )
