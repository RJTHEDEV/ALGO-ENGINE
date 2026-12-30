"""Exchange-Wide Dynamic Hot-Mover & New-Listing Universe Scanner.

Scans all ~850+ Bybit USDT Linear Perpetuals in a single lightweight REST ticker pass
(plus cached ``get_instruments_info`` contract metadata) and selects the top surging,
hard-dumping, newly-graduated, and mega-volume perpetuals outside the static Core 40
watchlist for hot-plug L2 + kline streaming in ``LiveRunner``.

Built-in safety & small-account filters:
1. Small-Account Min-Lot Guard: ``max(min_qty * mid_price, min_notional) <= max_min_order_notional_usd`` ($12).
2. Liquidity & Spread Guard: ``turnover_24h >= $15M``, ``open_interest >= $1.5M``, ``spread_bps <= 12 bps``.
3. Graduated Listing Floor: ``listing_age_hours >= 96h`` (4 days, verified via Bybit server timestamp)
   so ``1h``/``4h`` Supertrend, Chandelier, ADX(14), and ER72 indicators are fully warmed up while avoiding
   hour-1 illiquid scam wicks.
4. Predatory Funding & Status Veto: ``status == "Trading"``, ``contractType == "LinearPerpetual"``,
   ``|funding_rate| <= 0.75%``, non-stablecoin base asset, and ``CatalystGuard`` clean.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field

from core.models import AssetClass, Instrument

logger = logging.getLogger(__name__)

_EXCLUDED_BASE_COINS: frozenset[str] = frozenset(
    {
        "USDC",
        "USDT",
        "DAI",
        "FDUSD",
        "TUSD",
        "USDE",
        "PYUSD",
        "USDD",
        "RLUSD",
        "USD1",
        "USDP",
        "EURC",
        "EUR",
    }
)


class DynamicUniverseConfig(BaseModel):
    """Configuration for the exchange-wide Dynamic Hot-Mover Radar."""

    enabled: bool = True
    max_dynamic_pairs: int = Field(default=15, ge=0, le=60)
    scan_interval_seconds: int = Field(default=900, ge=60, le=86400)
    min_turnover_24h_usd: float = Field(default=15_000_000.0, ge=0.0)
    high_volume_bypass_usd: float = Field(default=50_000_000.0, ge=0.0)
    min_open_interest_usd: float = Field(default=1_500_000.0, ge=0.0)
    min_abs_move_24h_pct: float = Field(default=6.0, ge=0.0)
    min_listing_age_hours: float = Field(default=96.0, ge=1.0)
    new_listing_window_hours: float = Field(default=720.0, ge=24.0)
    max_spread_bps: float = Field(default=12.0, gt=0.0)
    max_abs_funding_rate: float = Field(default=0.0075, gt=0.0)
    max_min_order_notional_usd: float = Field(default=12.0, gt=0.0)
    active_stickiness_mult: float = Field(default=1.15, ge=1.0, le=2.0)
    crypto_only: bool = True
    exclude_pre_listing: bool = True


@dataclass(frozen=True, slots=True)
class DynamicMoverCandidate:
    """Qualified dynamic watchlist candidate discovered by ``DynamicUniverseScanner``."""

    symbol: str
    instrument: Instrument
    category_tag: str
    turnover_24h_usd: float
    open_interest_usd: float
    price_change_24h_pct: float
    spread_bps: float
    funding_rate: float
    listing_age_days: float
    min_order_notional_usd: float
    activity_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "tag": self.category_tag,
            "vol_24h_m": round(self.turnover_24h_usd / 1_000_000.0, 2),
            "oi_m": round(self.open_interest_usd / 1_000_000.0, 2),
            "chg_24h_pct": round(self.price_change_24h_pct, 2),
            "spread_bps": round(self.spread_bps, 2),
            "funding_bps": round(self.funding_rate * 10_000.0, 2),
            "age_days": round(self.listing_age_days, 1),
            "min_notional_usd": round(self.min_order_notional_usd, 2),
            "score": round(self.activity_score, 3),
        }


class DynamicUniverseScanner:
    """Scans all Bybit USDT Linear Perpetuals for surging, dumping, and graduated new pairs."""

    def __init__(
        self,
        config: DynamicUniverseConfig | None = None,
        *,
        instruments_ttl_seconds: float = 1800.0,
    ) -> None:
        self._config = config or DynamicUniverseConfig()
        self._instruments_ttl = max(60.0, instruments_ttl_seconds)
        self._cached_Specs: dict[str, dict[str, Any]] = {}
        self._specs_fetched_mono: float = 0.0
        self._specs_server_time_ms: int = 0
        self._latest_candidates: dict[str, DynamicMoverCandidate] = {}
        self._total_universe_scanned: int = 0
        self._last_scan_summary: dict[str, Any] = {}

    @property
    def config(self) -> DynamicUniverseConfig:
        return self._config

    @property
    def latest_candidates(self) -> dict[str, DynamicMoverCandidate]:
        return dict(self._latest_candidates)

    @property
    def last_scan_summary(self) -> dict[str, Any]:
        return dict(self._last_scan_summary)

    async def _fetch_instrument_specs(self, http: Any) -> tuple[dict[str, dict[str, Any]], int]:
        now_mono = time.monotonic()
        if self._cached_Specs and (now_mono - self._specs_fetched_mono) < self._instruments_ttl:
            elapsed_ms = int((now_mono - self._specs_fetched_mono) * 1000.0)
            est_srv_ms = (self._specs_server_time_ms + elapsed_ms) if self._specs_server_time_ms > 0 else int(time.time() * 1000)
            return self._cached_Specs, est_srv_ms

        specs: dict[str, dict[str, Any]] = {}
        srv_time_ms = int(time.time() * 1000)
        cursor = ""
        for _ in range(4):
            kwargs: dict[str, Any] = {"category": "linear", "limit": 1000}
            if cursor:
                kwargs["cursor"] = cursor
            try:
                resp = await asyncio.to_thread(http.get_instruments_info, **kwargs)
            except TypeError:
                resp = await asyncio.to_thread(http.get_instruments_info, category="linear")
            if resp.get("time"):
                srv_time_ms = int(resp["time"])
            res = resp.get("result") or {}
            for item in res.get("list") or []:
                sym = str(item.get("symbol") or "").strip().upper()
                if sym:
                    specs[sym] = item
            cursor = str(res.get("nextPageCursor") or "").strip()
            if not cursor:
                break

        if specs:
            self._cached_Specs = specs
            self._specs_fetched_mono = now_mono
            self._specs_server_time_ms = srv_time_ms
        return specs, srv_time_ms

    def evaluate_universe(
        self,
        *,
        instrument_specs: dict[str, dict[str, Any]],
        ticker_rows: list[dict[str, Any]],
        server_time_ms: int,
        core_symbols: set[str],
        active_dynamic_symbols: set[str] | None = None,
        vetoed_symbols: set[str] | None = None,
        account_equity_usd: float | None = None,
    ) -> list[DynamicMoverCandidate]:
        """Pure deterministic ranking & safety-filter pass across exchange-wide specs + tickers."""
        cfg = self._config
        if not cfg.enabled or cfg.max_dynamic_pairs <= 0:
            return []

        active_dyn = {s.upper() for s in (active_dynamic_symbols or set())}
        core_set = {s.upper() for s in core_symbols}
        veto_set = {s.upper() for s in (vetoed_symbols or set())}

        # Adapt max min-lot ceiling for smaller accounts while allowing up to configured cap
        eff_max_min_notional = cfg.max_min_order_notional_usd
        if account_equity_usd is not None and account_equity_usd > 0:
            eff_max_min_notional = min(cfg.max_min_order_notional_usd, max(6.50, account_equity_usd * 0.22))

        qualified: list[DynamicMoverCandidate] = []
        scanned = 0

        for tkr in ticker_rows:
            sym = str(tkr.get("symbol") or "").strip().upper()
            if not sym.endswith("USDT") or sym in core_set or sym in veto_set:
                continue
            base_coin = sym[:-4]
            if not base_coin or base_coin in _EXCLUDED_BASE_COINS:
                continue
            spec = instrument_specs.get(sym)
            if spec is None:
                continue
            if str(spec.get("status") or "") != "Trading":
                continue
            ctype = str(spec.get("contractType") or "LinearPerpetual")
            if ctype and ctype != "LinearPerpetual":
                continue
            if cfg.exclude_pre_listing and bool(spec.get("isPreListing", False)):
                continue
            if cfg.crypto_only:
                sym_type = str(spec.get("symbolType") or "").strip().lower()
                if sym_type not in {"", "innovation", "crypto"}:
                    continue

            scanned += 1
            try:
                turnover = float(tkr.get("turnover24h") or 0.0)
                if turnover < cfg.min_turnover_24h_usd:
                    continue
                oi_usd = float(tkr.get("openInterestValue") or 0.0)
                if oi_usd < cfg.min_open_interest_usd:
                    continue

                last_px = float(tkr.get("lastPrice") or 0.0)
                bid = float(tkr.get("bid1Price") or last_px or 0.0)
                ask = float(tkr.get("ask1Price") or last_px or 0.0)
                if bid <= 0.0 or ask <= 0.0 or ask < bid:
                    continue
                mid = 0.5 * (bid + ask)
                spread_bps = ((ask - bid) / mid) * 10_000.0
                if spread_bps > cfg.max_spread_bps:
                    continue

                funding = float(tkr.get("fundingRate") or 0.0)
                if abs(funding) > cfg.max_abs_funding_rate:
                    continue

                launch_ms = int(spec.get("launchTime") or 0)
                if launch_ms > 0 and server_time_ms > launch_ms:
                    age_hours = (server_time_ms - launch_ms) / 3_600_000.0
                else:
                    age_hours = 9999.0
                if age_hours < cfg.min_listing_age_hours:
                    continue

                pf = spec.get("priceFilter") or {}
                lf = spec.get("lotSizeFilter") or {}
                tick_size = float(pf.get("tickSize") or 0.0001)
                qty_step = float(lf.get("qtyStep") or lf.get("basePrecision") or 1.0)
                min_qty = float(lf.get("minOrderQty") or qty_step)
                exch_min_notional = float(lf.get("minNotionalValue") or 5.0)
                if tick_size <= 0.0 or qty_step <= 0.0 or min_qty <= 0.0:
                    continue

                min_lot_usd = max(min_qty * mid, exch_min_notional)
                if min_lot_usd > eff_max_min_notional:
                    continue

                chg_ratio = float(tkr.get("price24hPcnt") or 0.0)
                chg_pct = chg_ratio * 100.0
                is_new = age_hours <= cfg.new_listing_window_hours
                is_surge = chg_pct >= cfg.min_abs_move_24h_pct
                is_dump = chg_pct <= -cfg.min_abs_move_24h_pct
                is_mega_vol = turnover >= cfg.high_volume_bypass_usd

                if not (is_new or is_surge or is_dump or is_mega_vol):
                    continue

                if is_new and is_surge:
                    tag = "NEW+SURGE"
                elif is_new and is_dump:
                    tag = "NEW+DUMP"
                elif is_new:
                    tag = "NEW"
                elif is_surge:
                    tag = "SURGE"
                elif is_dump:
                    tag = "DUMP"
                else:
                    tag = "HIGH_VOL"

                vol_factor = math.log1p(turnover / 10_000_000.0)
                move_factor = 1.0 + 2.5 * min(1.25, abs(chg_ratio))
                new_bonus = 1.25 if is_new else 1.0
                spread_bonus = 1.10 if spread_bps <= 4.0 else 1.0
                stickiness = cfg.active_stickiness_mult if sym in active_dyn else 1.0
                score = vol_factor * move_factor * new_bonus * spread_bonus * stickiness

                inst = Instrument(
                    symbol=sym,
                    exchange="BYBIT",
                    currency="USDT",
                    asset_class=AssetClass.CRYPTO_PERP,
                    tick_size=tick_size,
                    qty_step=qty_step,
                    min_qty=min_qty,
                    contract_multiplier=1.0,
                )
                qualified.append(
                    DynamicMoverCandidate(
                        symbol=sym,
                        instrument=inst,
                        category_tag=tag,
                        turnover_24h_usd=turnover,
                        open_interest_usd=oi_usd,
                        price_change_24h_pct=chg_pct,
                        spread_bps=spread_bps,
                        funding_rate=funding,
                        listing_age_days=age_hours / 24.0,
                        min_order_notional_usd=min_lot_usd,
                        activity_score=score,
                    )
                )
            except (TypeError, ValueError):
                continue

        qualified.sort(key=lambda c: c.activity_score, reverse=True)
        selected = qualified[: cfg.max_dynamic_pairs]
        self._total_universe_scanned = scanned
        self._latest_candidates = {c.symbol: c for c in selected}
        self._last_scan_summary = {
            "enabled": cfg.enabled,
            "scanned_perps": scanned,
            "qualified_count": len(qualified),
            "active_count": len(selected),
            "max_dynamic_pairs": cfg.max_dynamic_pairs,
            "movers": [c.to_dict() for c in selected],
        }
        return selected

    async def scan_bybit(
        self,
        http: Any,
        *,
        core_symbols: set[str],
        active_dynamic_symbols: set[str] | None = None,
        vetoed_symbols: set[str] | None = None,
        account_equity_usd: float | None = None,
    ) -> list[DynamicMoverCandidate]:
        """Fetch live Bybit USDT linear perpetual tickers + cached specs and return top movers."""
        if not self._config.enabled or self._config.max_dynamic_pairs <= 0:
            return []
        if not hasattr(http, "get_tickers") or not hasattr(http, "get_instruments_info"):
            return []

        specs, spec_srv_ms = await self._fetch_instrument_specs(http)
        if not specs:
            return []

        tkr_resp = await asyncio.to_thread(http.get_tickers, category="linear")
        srv_ms = int(tkr_resp.get("time") or spec_srv_ms or int(time.time() * 1000))
        ticker_rows = (tkr_resp.get("result") or {}).get("list") or []

        return self.evaluate_universe(
            instrument_specs=specs,
            ticker_rows=ticker_rows,
            server_time_ms=srv_ms,
            core_symbols=core_symbols,
            active_dynamic_symbols=active_dynamic_symbols,
            vetoed_symbols=vetoed_symbols,
            account_equity_usd=account_equity_usd,
        )
