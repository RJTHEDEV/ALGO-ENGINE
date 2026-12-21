"""Tests for 50-pair WebSocket sharding, 1000* contract fair-value scaling, and 40-pair accretive watchlist."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from brokers.bybit_adapter import BybitAdapter
from config.settings import Settings
from core.models import AssetClass, Instrument
from data.lead_lag import CrossVenueLeadLagWatcher
from execution.runner import load_watchlist


class _DummyPybitWS:
    __module__ = "pybit.unified_trading"

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.l2_subs: list[str] = []
        self.trade_subs: list[str] = []
        self.kline_subs: list[tuple[str, str]] = []
        self.liq_subs: list[str] = []

    def orderbook_stream(self, depth: int, symbol: str, callback: Any) -> None:
        self.l2_subs.append(symbol)

    def trade_stream(self, symbol: str, callback: Any) -> None:
        self.trade_subs.append(symbol)

    def kline_stream(self, interval: str, symbol: str, callback: Any) -> None:
        self.kline_subs.append((interval, symbol))

    def all_liquidation_stream(self, symbol: str, callback: Any) -> None:
        self.liq_subs.append(symbol)


@pytest.mark.asyncio
async def test_bybit_ws_sharding_scales_cleanly_to_50_pairs() -> None:
    entries = load_watchlist(Path("config/watchlist.yaml"))
    assert len(entries) == 40
    symbols = [e.instrument.symbol for e in entries]
    assert len(set(symbols)) == 40
    assert {"XRPUSDT", "AEROUSDT", "POLUSDT", "LSKUSDT", "EDENUSDT", "APRUSDT", "FIGHTUSDT"}.issubset(set(symbols))

    # Pad to 50 synthetic pairs to prove 50-pair shard balance (< 15 pairs per L2 shard)
    instruments = [e.instrument for e in entries] + [
        Instrument(symbol=f"TEST{i}USDT", exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP)
        for i in range(10)
    ]
    assert len(instruments) == 50

    adapter = BybitAdapter(settings=Settings(_env_file=None))
    with patch("pybit.unified_trading.WebSocket", _DummyPybitWS):
        for inst in instruments:
            await adapter.subscribe_orderbook(inst, lambda _: None, depth=50)
            await adapter.subscribe_trades(inst, lambda _: None)
            await adapter.subscribe_bars(inst, "1h", lambda _: None)
            await adapter.subscribe_liquidations(inst, lambda _: None)

    l2_keys = [k for k in adapter._ws_clients if k.startswith("linear:l2:")]
    kline_keys = [k for k in adapter._ws_clients if k.startswith("linear:kline:")]
    assert len(l2_keys) == 8
    assert len(kline_keys) == 2
    for k in l2_keys:
        assert len(adapter._ws_clients[k].l2_subs) <= 7
    for k in kline_keys:
        assert len(adapter._ws_clients[k].liq_subs) == 25


def test_lead_lag_rejects_single_venue_ticker_collision_outlier() -> None:
    watcher = CrossVenueLeadLagWatcher(["INITUSDT"], local_mid_provider=lambda _: 0.316)
    # Different token on external spot trading 27% away (+2700 bps) must be ignored as a ticker collision
    assert watcher.on_external_bbo("INITUSDT", 0.401, 0.402) == 0.0
    assert watcher.get_dislocation_bps("INITUSDT") == 0.0


def test_lead_lag_1000x_contract_scaling() -> None:
    # 1000PEPEUSDT trades around $0.0100 while spot PEPEUSDT trades around $0.0000100
    watcher = CrossVenueLeadLagWatcher(
        ["1000PEPEUSDT", "XRPUSDT"],
        local_mid_provider=lambda s: 0.0100 if s == "1000PEPEUSDT" else 0.7700,
    )
    url = watcher._build_stream_url()
    assert "pepeusdt@bookTicker" in url
    assert "1000pepeusdt" not in url

    mapped_sym, mult = watcher._spot_to_perp["PEPEUSDT"]
    assert mapped_sym == "1000PEPEUSDT"
    assert mult == 1000.0
    disloc = watcher.on_external_bbo("1000PEPEUSDT", 0.00001001 * mult, 0.00001003 * mult)
    assert abs(disloc - 20.0) < 0.5
