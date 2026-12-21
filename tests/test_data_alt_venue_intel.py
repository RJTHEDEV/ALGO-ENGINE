"""Unit tests for Per-Altcoin Spot-vs-Perp Basis & Hyperliquid Whale OI/Funding client."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from core.models import Side
from data.alt_venue_intel import AltVenueIntelClient


@pytest.mark.asyncio
async def test_alt_venue_intel_parses_spot_basis_1000pepe_and_hyperliquid_whales() -> None:
    def _fake_get(url: str, params: dict[str, Any] | None = None, **_kw: Any) -> Any:
        if "bybit.com" in url and (params or {}).get("category") == "linear":
            return SimpleNamespace(
                json=lambda: {
                    "result": {
                        "list": [
                            # SUI: spot-led accumulation (perp slightly below spot, strong spot volume)
                            {"symbol": "SUIUSDT", "bid1Price": "3.998", "ask1Price": "4.000", "turnover24h": "80000000", "fundingRate": "0.00005"},
                            # 1000PEPE: frothy leveraged perp squeeze (+30 bps over 1000*spot, tiny spot share, high funding)
                            {"symbol": "1000PEPEUSDT", "bid1Price": "0.02006", "ask1Price": "0.02006", "turnover24h": "250000000", "fundingRate": "0.00055"},
                        ]
                    }
                }
            )
        if "bybit.com" in url and (params or {}).get("category") == "spot":
            return SimpleNamespace(
                json=lambda: {
                    "result": {
                        "list": [
                            {"symbol": "SUIUSDT", "bid1Price": "4.000", "ask1Price": "4.000", "turnover24h": "35000000"},
                            {"symbol": "PEPEUSDT", "bid1Price": "0.00002000", "ask1Price": "0.00002000", "turnover24h": "5000000"},
                        ]
                    }
                }
            )
        if "binance.com" in url:
            return SimpleNamespace(
                json=lambda: [
                    {"symbol": "SUIUSDT", "lastFundingRate": "0.00004"},
                    {"symbol": "1000PEPEUSDT", "lastFundingRate": "0.00060"},
                ]
            )
        return SimpleNamespace(json=lambda: {})

    def _fake_post(url: str, json: dict[str, Any] | None = None, **_kw: Any) -> Any:
        assert "hyperliquid.xyz" in url
        assert (json or {}).get("type") == "metaAndAssetCtxs"
        return SimpleNamespace(
            json=lambda: [
                {"universe": [{"name": "SUI"}, {"name": "kPEPE"}]},
                [
                    {"oraclePx": "4.00", "markPx": "4.001", "openInterest": "12000000", "funding": "0.000008"},
                    {"oraclePx": "0.02000", "markPx": "0.02007", "openInterest": "3000000000", "funding": "0.000080"},
                ],
            ]
        )

    client = AltVenueIntelClient(
        ["SUIUSDT", "1000PEPEUSDT"],
        http_get_fn=_fake_get,
        http_post_fn=_fake_post,
    )
    snap = await client.fetch(force=True)

    sui = snap.for_symbol("SUIUSDT")
    assert sui is not None
    assert sui.spot_perp_basis_bps == pytest.approx(-2.5, abs=0.2)
    assert sui.spot_volume_share is not None and sui.spot_volume_share > 0.25
    assert sui.hyperliquid_oi_usd == pytest.approx(48_012_000.0, rel=1e-3)
    assert sui.entry_size_multiplier(Side.BUY) == pytest.approx(1.10)
    assert "SUI" in snap.spot_backed_leaders

    pepe = snap.for_symbol("1000PEPEUSDT")
    assert pepe is not None
    assert pepe.spot_perp_basis_bps == pytest.approx(30.0, abs=0.5)
    assert pepe.is_perp_froth_long_risk is True
    assert pepe.entry_size_multiplier(Side.BUY) == pytest.approx(0.65)
    assert "1000PEPE" in snap.perp_froth_warnings
