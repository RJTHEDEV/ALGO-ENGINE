"""Unit tests for StablecoinLiquidityClient (DefiLlama) & TokenUnlockShield."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import pytest

from core.models import Side
from data.stablecoin_liquidity import StablecoinLiquidityClient
from risk.token_unlock_shield import TokenUnlockEvent, TokenUnlockShield


@pytest.mark.asyncio
async def test_stablecoin_liquidity_detects_inflow_expansion_and_drain() -> None:
    def _fake_get_expansion(*_a: Any, **_kw: Any) -> Any:
        return SimpleNamespace(
            json=lambda: {
                "peggedAssets": [
                    {
                        "symbol": "USDT",
                        "circulating": {"peggedUSD": 145_000_000_000},
                        "circulatingPrevWeek": {"peggedUSD": 143_500_000_000},
                        "circulatingPrevMonth": {"peggedUSD": 140_000_000_000},
                    },
                    {
                        "symbol": "USDC",
                        "circulating": {"peggedUSD": 55_000_000_000},
                        "circulatingPrevWeek": {"peggedUSD": 54_800_000_000},
                        "circulatingPrevMonth": {"peggedUSD": 53_000_000_000},
                    },
                ]
            }
        )

    client = StablecoinLiquidityClient(http_get_fn=_fake_get_expansion)
    snap = await client.fetch(force=True)
    assert snap.total_supply_b == pytest.approx(200.0)
    assert snap.delta_7d_b == pytest.approx(1.7)
    assert snap.regime == "INFLOW_EXPANSION"
    assert snap.size_multiplier(Side.BUY) == 1.0

    def _fake_get_drain(*_a: Any, **_kw: Any) -> Any:
        return SimpleNamespace(
            json=lambda: {
                "peggedAssets": [
                    {
                        "symbol": "USDT",
                        "circulating": {"peggedUSD": 140_000_000_000},
                        "circulatingPrevWeek": {"peggedUSD": 141_600_000_000},
                    }
                ]
            }
        )

    drain_snap = await StablecoinLiquidityClient(http_get_fn=_fake_get_drain).fetch(force=True)
    assert drain_snap.regime == "LIQUIDITY_DRAIN"
    assert drain_snap.size_multiplier(Side.BUY) == pytest.approx(0.85)
    assert drain_snap.size_multiplier(Side.SELL) == pytest.approx(1.0)


def test_token_unlock_shield_blocks_longs_but_allows_shorts_during_cliff() -> None:
    cliff_dt = datetime(2026, 12, 24, 0, 0, tzinfo=timezone.utc)
    shield = TokenUnlockShield(
        events=[TokenUnlockEvent(symbol="SUIUSDT", unlock_time_utc=cliff_dt, pct_circulating=3.2)],
        pre_hours=24.0,
        post_hours=18.0,
    )

    # 12 hours before 3.2% SUI cliff unlock: LONG is vetoed, SHORT is allowed!
    t_pre = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)
    blocked_l, reason_l = shield.check_entry("SUIUSDT", Side.BUY, now=t_pre)
    blocked_s, _ = shield.check_entry("SUIUSDT", Side.SELL, now=t_pre)
    assert blocked_l is True
    assert "TOKEN_UNLOCK_VETO" in reason_l
    assert blocked_s is False

    # Other coins unaffected
    assert shield.check_entry("BTCUSDT", Side.BUY, now=t_pre)[0] is False
