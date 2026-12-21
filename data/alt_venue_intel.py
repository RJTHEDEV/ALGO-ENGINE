"""Per-Altcoin Spot-vs-Perp Basis, Hyperliquid On-Chain Whale OI & Binance Divergence (Tier 1 Intel).

Pulls 100% public, zero-API-key cross-venue derivatives & spot microstructure across all
33 watchlist altcoins in 4 lightweight bulk HTTP calls (cached with TTL, offloaded via
``asyncio.to_thread`` so the asyncio event loop never blocks):

1. **Per-Altcoin Spot-vs-Perp Basis & Spot Turnover Share (Bybit V5 Spot vs Linear Perp):**
   - Handles ``1000*`` multiplier contracts automatically (e.g. ``1000PEPEUSDT`` <-> ``1000 * PEPEUSDT``).
   - ``spot_perp_basis_bps = (perp_mid - spot_scaled) / spot_scaled * 10_000``:
     * Very high positive perp premium (``>= +18 bps``) with weak spot turnover share (``< 8%``)
       flags a **leveraged retail perp squeeze** vulnerable to long stop-outs.
     * Negative/tight basis (``<= +3 bps``) with healthy spot turnover share (``>= 15%``) confirms
       **genuine unleveraged spot accumulation** leading perps.

2. **Hyperliquid On-Chain Whale Positioning & Binance Futures Per-Altcoin Funding:**
   - Single bulk ``POST https://api.hyperliquid.xyz/info {"type": "metaAndAssetCtxs"}`` retrieves
     on-chain whale Open Interest ($ USD), 1h->8h normalized funding rate, and mark-oracle premium
     across 150+ coins in ~50ms.
   - Single bulk ``GET https://fapi.binance.com/fapi/v1/premiumIndex`` retrieves Binance Futures
     per-altcoin 8h funding & mark-index basis.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable

import requests

from core.models import Side, utc_now

logger = logging.getLogger(__name__)

BYBIT_TICKERS_URL = "https://api.bybit.com/v5/market/tickers"
HYPERLIQUID_INFO_URL = "https://api.hyperliquid.xyz/info"
BINANCE_PREMIUM_URL = "https://fapi.binance.com/fapi/v1/premiumIndex"


def _normalize_spot_lookup(perp_symbol: str) -> tuple[str, float]:
    """Map linear perp symbol (e.g. ``1000PEPEUSDT``) to ``(spot_symbol, price_multiplier)``."""
    sym = perp_symbol.strip().upper()
    if sym.startswith("10000") and sym.endswith("USDT") and len(sym) > 9:
        return sym[5:], 10_000.0
    if sym.startswith("1000") and sym.endswith("USDT") and len(sym) > 8:
        return sym[4:], 1_000.0
    return sym, 1.0


def _normalize_hl_coin(perp_symbol: str) -> list[str]:
    """Candidate Hyperliquid coin tickers for a Bybit ``*USDT`` perp symbol (e.g. ``kPEPE``, ``PEPE``)."""
    sym = perp_symbol.strip().upper()
    base = sym[:-4] if sym.endswith("USDT") else sym
    if base.startswith("1000"):
        stripped = base[4:]
        return [f"k{stripped}", stripped, base]
    return [base, f"k{base}"]


@dataclass(frozen=True, slots=True)
class CoinCrossVenueMetrics:
    """Per-altcoin spot-vs-perp & cross-venue whale positioning metrics."""

    symbol: str
    spot_perp_basis_bps: float | None = None  # (perp - spot) / spot * 10_000
    spot_volume_share: float | None = None  # spot_24h_usd / (spot_24h_usd + perp_24h_usd)
    bybit_funding_8h: float | None = None
    binance_funding_8h: float | None = None
    hyperliquid_funding_8h: float | None = None  # HL 1h funding * 8 for apples-to-apples comparison
    hyperliquid_oi_usd: float | None = None
    hyperliquid_oracle_basis_bps: float | None = None

    @property
    def funding_consensus_8h(self) -> float | None:
        vals = [v for v in (self.bybit_funding_8h, self.binance_funding_8h, self.hyperliquid_funding_8h) if v is not None]
        return float(sum(vals) / len(vals)) if vals else None

    @property
    def is_perp_froth_long_risk(self) -> bool:
        """True when perp trades at heavy premium over spot on thin spot volume + crowded positive whale funding."""
        basis_froth = self.spot_perp_basis_bps is not None and self.spot_perp_basis_bps >= 18.0
        thin_spot = self.spot_volume_share is None or self.spot_volume_share < 0.08
        f_cons = self.funding_consensus_8h
        crowded_longs = f_cons is not None and f_cons >= 0.00035  # >= +0.035% per 8h
        return bool((basis_froth and thin_spot) or (basis_froth and crowded_longs))

    @property
    def is_perp_froth_short_risk(self) -> bool:
        """True when perp trades at deep discount to spot while shorts pay heavy negative funding."""
        basis_disc = self.spot_perp_basis_bps is not None and self.spot_perp_basis_bps <= -18.0
        f_cons = self.funding_consensus_8h
        crowded_shorts = f_cons is not None and f_cons <= -0.00035
        return bool(basis_disc and crowded_shorts)

    def entry_size_multiplier(self, side: Side) -> float:
        """Return bounded ``[0.65, 1.12]`` sizing multiplier verifying spot backing & whale crowding."""
        if side == Side.BUY:
            if self.is_perp_froth_long_risk:
                return 0.65
            # Real spot accumulation: spot at par/premium to perp + strong spot volume share + non-crowded funding
            if (
                self.spot_perp_basis_bps is not None
                and self.spot_perp_basis_bps <= 3.0
                and (self.spot_volume_share or 0.0) >= 0.18
                and (self.funding_consensus_8h or 0.0) <= 0.00015
            ):
                return 1.10
            return 1.0
        else:
            if self.is_perp_froth_short_risk:
                return 0.65
            if (
                self.spot_perp_basis_bps is not None
                and self.spot_perp_basis_bps >= -3.0
                and (self.funding_consensus_8h or 0.0) >= -0.00015
            ):
                return 1.05 if (self.funding_consensus_8h or 0.0) >= 0.00025 else 1.0
            return 1.0


@dataclass(frozen=True, slots=True)
class AltVenueIntelSnapshot:
    timestamp_utc: datetime
    coins: dict[str, CoinCrossVenueMetrics] = field(default_factory=dict)
    hyperliquid_total_watchlist_oi_usd: float = 0.0
    spot_backed_leaders: tuple[str, ...] = ()
    perp_froth_warnings: tuple[str, ...] = ()

    def for_symbol(self, symbol: str) -> CoinCrossVenueMetrics | None:
        return self.coins.get(symbol.strip().upper())

    def summary_dict(self) -> dict[str, Any]:
        return {
            "tracked_coins": len(self.coins),
            "hl_watchlist_oi_m": round(self.hyperliquid_total_watchlist_oi_usd / 1_000_000.0, 1),
            "spot_backed": list(self.spot_backed_leaders[:6]),
            "perp_froth": list(self.perp_froth_warnings[:6]),
        }


class AltVenueIntelClient:
    """Bulk-fetches per-altcoin Spot-vs-Perp basis, Hyperliquid Whale OI/Funding, and Binance Funding."""

    def __init__(
        self,
        watchlist_symbols: list[str] | tuple[str, ...] = (),
        *,
        ttl_seconds: float = 60.0,
        http_get_fn: Callable[..., Any] | None = None,
        http_post_fn: Callable[..., Any] | None = None,
    ) -> None:
        self._symbols = tuple(sorted({s.strip().upper() for s in watchlist_symbols if s.strip()}))
        self._ttl = max(10.0, float(ttl_seconds))
        self._get = http_get_fn or requests.get
        self._post = http_post_fn or requests.post
        self._cache: tuple[float, AltVenueIntelSnapshot] | None = None

    @property
    def latest(self) -> AltVenueIntelSnapshot | None:
        return self._cache[1] if self._cache is not None else None

    def set_watchlist(self, symbols: list[str] | tuple[str, ...]) -> None:
        self._symbols = tuple(sorted({s.strip().upper() for s in symbols if s.strip()}))

    def _fetch_sync(self) -> AltVenueIntelSnapshot:
        bybit_perp: dict[str, dict[str, float]] = {}
        bybit_spot: dict[str, dict[str, float]] = {}
        binance_map: dict[str, float] = {}
        hl_map: dict[str, dict[str, float]] = {}

        # 1. Bybit Linear Perp bulk tickers
        try:
            r_perp = self._get(BYBIT_TICKERS_URL, params={"category": "linear"}, timeout=5)
            d_perp = r_perp.json() if hasattr(r_perp, "json") else r_perp
            for it in ((d_perp or {}).get("result") or {}).get("list") or []:
                sym = str(it.get("symbol") or "").upper()
                bid = float(it.get("bid1Price") or 0.0)
                ask = float(it.get("ask1Price") or 0.0)
                last = float(it.get("lastPrice") or 0.0)
                mid = 0.5 * (bid + ask) if (bid > 0 and ask > 0) else last
                if sym and mid > 0:
                    bybit_perp[sym] = {
                        "mid": mid,
                        "turnover24h": float(it.get("turnover24h") or 0.0),
                        "funding8h": float(it.get("fundingRate") or 0.0),
                    }
        except Exception as exc:
            logger.debug("AltVenueIntel Bybit linear fetch skipped: %s", exc)

        # 2. Bybit Spot bulk tickers
        try:
            r_spot = self._get(BYBIT_TICKERS_URL, params={"category": "spot"}, timeout=5)
            d_spot = r_spot.json() if hasattr(r_spot, "json") else r_spot
            for it in ((d_spot or {}).get("result") or {}).get("list") or []:
                sym = str(it.get("symbol") or "").upper()
                bid = float(it.get("bid1Price") or 0.0)
                ask = float(it.get("ask1Price") or 0.0)
                last = float(it.get("lastPrice") or 0.0)
                mid = 0.5 * (bid + ask) if (bid > 0 and ask > 0) else last
                if sym and mid > 0:
                    bybit_spot[sym] = {
                        "mid": mid,
                        "turnover24h": float(it.get("turnover24h") or 0.0),
                    }
        except Exception as exc:
            logger.debug("AltVenueIntel Bybit spot fetch skipped: %s", exc)

        # 3. Hyperliquid On-Chain Whale OI + Funding + Mark/Oracle Basis
        try:
            r_hl = self._post(HYPERLIQUID_INFO_URL, json={"type": "metaAndAssetCtxs"}, timeout=5)
            d_hl = r_hl.json() if hasattr(r_hl, "json") else r_hl
            if isinstance(d_hl, list) and len(d_hl) >= 2:
                universe = (d_hl[0] or {}).get("universe") or []
                ctxs = d_hl[1] or []
                for meta_item, ctx in zip(universe, ctxs):
                    if not isinstance(meta_item, dict) or not isinstance(ctx, dict):
                        continue
                    name = str(meta_item.get("name") or "").strip()
                    oracle_px = float(ctx.get("oraclePx") or 0.0)
                    mark_px = float(ctx.get("markPx") or oracle_px)
                    oi_coins = float(ctx.get("openInterest") or 0.0)
                    funding_1h = float(ctx.get("funding") or 0.0)
                    if name and oracle_px > 0:
                        hl_map[name] = {
                            "oi_usd": oi_coins * mark_px,
                            "funding8h": funding_1h * 8.0,
                            "oracle_basis_bps": ((mark_px - oracle_px) / oracle_px) * 10_000.0,
                        }
        except Exception as exc:
            logger.debug("AltVenueIntel Hyperliquid fetch skipped: %s", exc)

        # 4. Binance Futures bulk funding rates
        try:
            r_bn = self._get(BINANCE_PREMIUM_URL, timeout=5)
            d_bn = r_bn.json() if hasattr(r_bn, "json") else r_bn
            if isinstance(d_bn, list):
                for it in d_bn:
                    sym = str(it.get("symbol") or "").upper()
                    if sym and it.get("lastFundingRate") is not None:
                        binance_map[sym] = float(it["lastFundingRate"])
        except Exception as exc:
            logger.debug("AltVenueIntel Binance premiumIndex skipped: %s", exc)

        target_syms = self._symbols or tuple(sorted(bybit_perp.keys())[:35])
        coins_out: dict[str, CoinCrossVenueMetrics] = {}
        total_hl_oi = 0.0
        spot_leaders: list[str] = []
        froth_warns: list[str] = []

        for sym in target_syms:
            p_info = bybit_perp.get(sym)
            spot_sym, mult = _normalize_spot_lookup(sym)
            s_info = bybit_spot.get(spot_sym)

            basis_bps: float | None = None
            spot_share: float | None = None
            if p_info is not None and s_info is not None:
                spot_scaled = s_info["mid"] * mult
                if spot_scaled > 0:
                    basis_bps = round(((p_info["mid"] - spot_scaled) / spot_scaled) * 10_000.0, 2)
                tot_turn = s_info["turnover24h"] + p_info["turnover24h"]
                if tot_turn > 0:
                    spot_share = round(s_info["turnover24h"] / tot_turn, 4)

            hl_hit: dict[str, float] | None = None
            for cand_hl in _normalize_hl_coin(sym):
                if cand_hl in hl_map:
                    hl_hit = hl_map[cand_hl]
                    break
                if cand_hl.upper() in hl_map:
                    hl_hit = hl_map[cand_hl.upper()]
                    break

            if hl_hit is not None:
                total_hl_oi += hl_hit["oi_usd"]

            metric = CoinCrossVenueMetrics(
                symbol=sym,
                spot_perp_basis_bps=basis_bps,
                spot_volume_share=spot_share,
                bybit_funding_8h=p_info["funding8h"] if p_info is not None else None,
                binance_funding_8h=binance_map.get(sym),
                hyperliquid_funding_8h=hl_hit["funding8h"] if hl_hit is not None else None,
                hyperliquid_oi_usd=round(hl_hit["oi_usd"], 2) if hl_hit is not None else None,
                hyperliquid_oracle_basis_bps=round(hl_hit["oracle_basis_bps"], 2) if hl_hit is not None else None,
            )
            coins_out[sym] = metric
            short_lbl = sym.replace("USDT", "")
            if metric.entry_size_multiplier(Side.BUY) > 1.02:
                spot_leaders.append(short_lbl)
            if metric.is_perp_froth_long_risk or metric.is_perp_froth_short_risk:
                froth_warns.append(short_lbl)

        return AltVenueIntelSnapshot(
            timestamp_utc=utc_now(),
            coins=coins_out,
            hyperliquid_total_watchlist_oi_usd=round(total_hl_oi, 2),
            spot_backed_leaders=tuple(spot_leaders),
            perp_froth_warnings=tuple(froth_warns),
        )

    async def fetch(self, *, force: bool = False) -> AltVenueIntelSnapshot:
        now_m = time.monotonic()
        if not force and self._cache is not None and (now_m - self._cache[0]) < self._ttl:
            return self._cache[1]
        snap = await asyncio.to_thread(self._fetch_sync)
        self._cache = (now_m, snap)
        return snap
