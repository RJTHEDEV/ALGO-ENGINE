"""Unit & integration tests for Step 6: Gemini Structured-Output Catalyst & Black-Swan Veto Guard."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

import pytest

from core.models import AssetClass, Instrument, Position
from risk.catalyst_guard import CatalystGuard


class _MockInteractions:
    def __init__(self, payload: dict[str, Any] | Exception) -> None:
        self.payload = payload
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self.payload, Exception):
            raise self.payload
        return SimpleNamespace(output_text=json.dumps(self.payload))


class _MockGenAIClient:
    def __init__(self, payload: dict[str, Any] | Exception) -> None:
        self.interactions = _MockInteractions(payload)


def test_deterministic_fallback_vetoes_watchlist_delisting_and_ignores_benign() -> None:
    guard = CatalystGuard(
        watchlist_symbols=["BTCUSDT", "EGLDUSDT", "1000PEPEUSDT"],
        gemini_api_key="",
    )
    assert not guard.gemini_enabled

    # 1. Routine promo & completed maintenance -> NONE
    assert guard.classify_headline_sync("New Listing: XYZUSDT Perpetual with 50,000 USDT Prize Pool!").recommended_action == "NONE"
    assert guard.classify_headline_sync("Bybit Emergency Maintenance Completed and Trading Resumed").recommended_action == "NONE"

    # 2. Delisting of non-watchlist token -> NONE
    non_wl = guard.classify_headline_sync("Delisting of FOOBARUSDT Perpetual Contract")
    assert non_wl.recommended_action == "NONE"

    # 3. Delisting of watchlist token EGLD -> VETO_SYMBOL
    egld = guard.classify_headline_sync("Notice on Delisting of EGLDUSDT Perpetual Contract")
    assert egld.category == "DELISTING"
    assert egld.recommended_action == "VETO_SYMBOL"
    assert egld.affected_symbols == ["EGLDUSDT"]

    t0 = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
    guard.ingest_assessment(egld, now=t0)
    vetoed, reason = guard.is_entry_vetoed("EGLDUSDT", now=t0 + timedelta(hours=1))
    assert vetoed
    assert "DELISTING" in reason
    assert not guard.is_entry_vetoed("BTCUSDT", now=t0 + timedelta(hours=1))[0]
    # Expires cleanly after 12h TTL
    assert not guard.is_entry_vetoed("EGLDUSDT", now=t0 + timedelta(hours=13))[0]


def test_gemini_interactions_structured_output_schema_and_breakeven_lock() -> None:
    mock_client = _MockGenAIClient(
        {
            "category": "EXPLOIT",
            "severity": 9,
            "affected_symbols": ["1000PEPE"],
            "recommended_action": "VETO_SYMBOL",
            "rationale": "Active bridge exploit impacting 1000PEPE liquidity.",
        }
    )
    guard = CatalystGuard(
        watchlist_symbols=["BTCUSDT", "1000PEPEUSDT"],
        model="gemini-3.5-flash-lite",
        genai_client=mock_client,
    )
    assert guard.gemini_enabled

    res = guard.classify_headline_sync("Urgent Security Incident Notice Regarding 1000PEPE Bridge")
    assert res.category == "EXPLOIT"
    assert res.recommended_action == "VETO_SYMBOL"
    assert res.affected_symbols == ["1000PEPEUSDT"]

    # Verify exact current Interactions API parameters (no deprecated response_mime_type!)
    assert len(mock_client.interactions.calls) == 1
    call_kw = mock_client.interactions.calls[0]
    assert call_kw["model"] == "gemini-3.5-flash-lite"
    assert call_kw["store"] is False
    assert "response_mime_type" not in call_kw
    assert call_kw["response_format"]["type"] == "text"
    assert call_kw["response_format"]["mime_type"] == "application/json"
    assert "schema" in call_kw["response_format"]

    # Verify breakeven stop-loss tightening on profitable open position
    t0 = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
    guard.ingest_assessment(res, now=t0)
    inst = Instrument(symbol="1000PEPEUSDT", asset_class=AssetClass.CRYPTO_PERP, tick_size=0.0001, qty_step=100.0)
    pos = Position(
        instrument=inst,
        quantity=1000.0,
        avg_entry_price=0.0100,
        market_price=0.0108,
        stop_loss=0.0094,
        updated_at=t0,
    )
    be_sl, be_reason = guard.breakeven_stop_for(pos, mark_price=0.0108, now=t0 + timedelta(minutes=5))
    assert be_sl is not None
    assert be_sl > 0.0100
    assert "EXPLOIT" in be_reason


@pytest.mark.asyncio
async def test_catalyst_guard_async_refresh_and_error_fallback() -> None:
    # Simulate Gemini timeout -> must fall back gracefully to deterministic rules without crashing!
    failing_client = _MockGenAIClient(RuntimeError("429 quota exceeded"))

    def _fake_get(*_args: Any, **_kwargs: Any) -> Any:
        return SimpleNamespace(
            json=lambda: {
                "result": {
                    "list": [
                        {
                            "title": "Emergency Trading Halt on USDT Perpetuals",
                            "description": "Unscheduled matching engine pause.",
                            "url": "https://announcements.bybit.com/en-US/article/halt-1",
                        }
                    ]
                }
            }
        )

    guard = CatalystGuard(
        watchlist_symbols=["BTCUSDT", "SOLUSDT"],
        genai_client=failing_client,
        http_get_fn=_fake_get,
    )
    t0 = datetime(2026, 12, 20, 14, 0, tzinfo=timezone.utc)
    alerts = await guard.refresh(force=True, now=t0)
    assert len(alerts) == 1
    assert alerts[0].recommended_action == "PAUSE_ALL_ENTRIES"
    assert guard.is_entry_vetoed("SOLUSDT", now=t0 + timedelta(minutes=15))[0]
    assert guard.status(now=t0 + timedelta(minutes=15))["global_pause"] is True
