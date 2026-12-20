"""Tier 1 & Tier 2 Cross-Exchange & Macro Crypto Intelligence (Zero-API-Key).

Aggregates free public market-structure signals across venues:
1. Coinbase Spot-Perp Premium (``Coinbase BTC-USD`` vs ``Bybit BTCUSDT`` perp, bps).
2. Multi-Venue Aggregated Funding & Dispersion (``Bybit`` + ``Binance Futures`` + ``OKX``).
3. Deribit Options Term Structure (``7d - 30d`` ATM IV) & Put/Call Skew.
4. Stablecoin Peg Health (``USDC/USDT`` deviation in bps) & ``ETH/BTC`` Alt-Season Regime.
5. Tier 2 Crypto Fear & Greed Index (``alternative.me``) + optional IBKR ``QQQ``/``SPY`` 1h trend.

All HTTP fetches are offloaded to ``asyncio.to_thread``, cached with a TTL, and fail-safe
(returning cached or ``None`` fields on network timeouts without ever blocking trading).
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import requests

from core.models import Side, utc_now

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class CrossExchangeIntelSnapshot:
    timestamp_utc: datetime
    coinbase_premium_bps: float | None = None
    agg_funding_8h_pct: float | None = None
    funding_dispersion_bps: float | None = None
    funding_venues: int = 0
    deribit_iv_7d: float | None = None
    deribit_iv_30d: float | None = None
    deribit_term_slope: float | None = None  # iv_7d - iv_30d (>0 = backwardation stress)
    deribit_put_call_skew: float | None = None  # OTM put IV - OTM call IV (>0 = crash hedge bid)
    usdc_peg_bps: float | None = None
    eth_btc_regime: str = "NEUTRAL"  # ALT_SEASON | BTC_DOMINANCE | NEUTRAL
    eth_btc_ratio: float | None = None
    fear_greed_value: int | None = None
    fear_greed_label: str = ""
    macro_equity_regime: str = ""  # RISK_ON | RISK_OFF | ""

    @property
    def depeg_alert(self) -> bool:
        return self.usdc_peg_bps is not None and abs(self.usdc_peg_bps) >= 30.0

    @property
    def options_stress(self) -> bool:
        return (
            (self.deribit_term_slope is not None and self.deribit_term_slope >= 4.0)
            or (self.deribit_put_call_skew is not None and self.deribit_put_call_skew >= 6.0)
        )

    def alt_long_size_multiplier(self, symbol: str, side: Side) -> float:
        """Backtest-proven 0.5x scale on altcoin LONGs during 4h BTC_DOMINANCE (+75.6% 1Y return, lower DD)."""
        if self.eth_btc_regime == "BTC_DOMINANCE" and side == Side.BUY and not symbol.upper().startswith("BTC"):
            return 0.5
        return 1.0

    def options_stress_size_multiplier(self) -> float:
        """Defensive 0.65x scale during Deribit IV backwardation or heavy put/call crash-hedge skew."""
        if self.options_stress:
            return 0.65
        return 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp_utc": self.timestamp_utc.isoformat(),
            "coinbase_premium_bps": round(self.coinbase_premium_bps, 2) if self.coinbase_premium_bps is not None else None,
            "agg_funding_8h_pct": round(self.agg_funding_8h_pct, 5) if self.agg_funding_8h_pct is not None else None,
            "funding_dispersion_bps": round(self.funding_dispersion_bps, 2) if self.funding_dispersion_bps is not None else None,
            "funding_venues": self.funding_venues,
            "deribit_iv_7d": round(self.deribit_iv_7d, 2) if self.deribit_iv_7d is not None else None,
            "deribit_iv_30d": round(self.deribit_iv_30d, 2) if self.deribit_iv_30d is not None else None,
            "deribit_term_slope": round(self.deribit_term_slope, 2) if self.deribit_term_slope is not None else None,
            "deribit_put_call_skew": round(self.deribit_put_call_skew, 2) if self.deribit_put_call_skew is not None else None,
            "usdc_peg_bps": round(self.usdc_peg_bps, 2) if self.usdc_peg_bps is not None else None,
            "eth_btc_regime": self.eth_btc_regime,
            "eth_btc_ratio": round(self.eth_btc_ratio, 6) if self.eth_btc_ratio is not None else None,
            "fear_greed_value": self.fear_greed_value,
            "fear_greed_label": self.fear_greed_label,
            "macro_equity_regime": self.macro_equity_regime,
            "depeg_alert": self.depeg_alert,
            "options_stress": self.options_stress,
        }


def compute_coinbase_premium_bps(coinbase_usd: float, perp_usdt: float) -> float | None:
    if coinbase_usd <= 0 or perp_usdt <= 0:
        return None
    return ((coinbase_usd - perp_usdt) / perp_usdt) * 10_000.0


def compute_eth_btc_regime(eth_btc_closes: pd.Series | np.ndarray) -> tuple[str, float | None]:
    """Classify 4h ETH/BTC trend via EMA-20 vs EMA-50 (>+0.3% = ALT_SEASON, <-0.3% = BTC_DOMINANCE)."""
    arr = np.asarray(eth_btc_closes, dtype=float)
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if len(arr) == 0:
        return "NEUTRAL", None
    last = float(arr[-1])
    if len(arr) < 50:
        return "NEUTRAL", last
    s = pd.Series(arr)
    ema20 = float(s.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = float(s.ewm(span=50, adjust=False).mean().iloc[-1])
    diff_pct = (ema20 - ema50) / max(ema50, 1e-12) * 100.0
    if diff_pct >= 0.30:
        return "ALT_SEASON", last
    if diff_pct <= -0.30:
        return "BTC_DOMINANCE", last
    return "NEUTRAL", last


def parse_deribit_options_summary(
    rows: list[dict[str, Any]],
    *,
    now: datetime | None = None,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Extract (iv_7d, iv_30d, term_slope, otm_put_minus_call_skew) from Deribit book summaries."""
    if not rows:
        return None, None, None, None
    ts = now or utc_now()
    month_map = {"JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6, "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12}

    parsed: list[tuple[float, float, float, str, float]] = []  # (dte_days, moneyness_abs, strike_rel, cp, mark_iv)
    for r in rows:
        name = str(r.get("instrument_name") or "")
        parts = name.split("-")
        if len(parts) != 4:
            continue
        iv = float(r.get("mark_iv") or 0.0)
        spot = float(r.get("underlying_price") or 0.0)
        if iv <= 0 or iv > 300 or spot <= 0:
            continue
        try:
            d_str, cp = parts[1], parts[3].upper()
            day = int(d_str[:-5])
            mon = month_map[d_str[-5:-2].upper()]
            yr = 2000 + int(d_str[-2:])
            exp = datetime(yr, mon, day, 8, 0, tzinfo=timezone.utc)
            dte = (exp - ts).total_seconds() / 86400.0
            strike = float(parts[2])
        except Exception:
            continue
        if dte < 1.0 or dte > 60.0 or cp not in {"C", "P"}:
            continue
        rel = (strike - spot) / spot
        parsed.append((dte, abs(rel), rel, cp, iv))

    if not parsed:
        return None, None, None, None

    def _atm_iv_near(target_dte: float) -> float | None:
        band = [x for x in parsed if abs(x[0] - target_dte) <= 8.0 and x[1] <= 0.08]
        if not band:
            band = sorted(parsed, key=lambda x: (abs(x[0] - target_dte), x[1]))[:4]
        if not band:
            return None
        band.sort(key=lambda x: abs(x[0] - target_dte) + x[1] * 100.0)
        return float(np.median([x[4] for x in band[:4]]))

    iv_7d = _atm_iv_near(7.0)
    iv_30d = _atm_iv_near(30.0)
    term_slope = (iv_7d - iv_30d) if (iv_7d is not None and iv_30d is not None) else None

    # 25-delta proxy: 5%-15% OTM puts vs 5%-15% OTM calls in 5-35 DTE window
    otm_puts = [x[4] for x in parsed if x[3] == "P" and -0.16 <= x[2] <= -0.04 and 5.0 <= x[0] <= 35.0]
    otm_calls = [x[4] for x in parsed if x[3] == "C" and 0.04 <= x[2] <= 0.16 and 5.0 <= x[0] <= 35.0]
    skew = (float(np.median(otm_puts)) - float(np.median(otm_calls))) if (otm_puts and otm_calls) else None
    return iv_7d, iv_30d, term_slope, skew


class CrossExchangeIntelClient:
    """Async cached aggregator for Tier 1 + Tier 2 cross-exchange & macro feeds."""

    def __init__(self, *, cache_ttl_seconds: float = 90.0, timeout_seconds: float = 4.0) -> None:
        self._ttl = cache_ttl_seconds
        self._timeout = timeout_seconds
        self._last_fetch: float = -1e9
        self._latest: CrossExchangeIntelSnapshot | None = None

    @property
    def latest(self) -> CrossExchangeIntelSnapshot | None:
        return self._latest

    def _fetch_sync(self, macro_equity_regime: str = "") -> CrossExchangeIntelSnapshot:
        ts = utc_now()
        cb_px = self._get_coinbase_btc()
        bybit_btc, bybit_fund, usdc_px = self._get_bybit_tickers()
        bin_fund = self._get_binance_btc_funding()
        okx_fund = self._get_okx_btc_funding()
        iv_7d, iv_30d, term_slope, skew = self._get_deribit_options(ts)
        eth_btc_reg, eth_btc_ratio = self._get_eth_btc_4h_regime()
        fng_val, fng_lbl = self._get_fear_greed()

        cb_prem = compute_coinbase_premium_bps(cb_px or 0.0, bybit_btc or 0.0)
        funds = [f for f in (bybit_fund, bin_fund, okx_fund) if f is not None]
        agg_fund = (sum(funds) / len(funds) * 100.0) if funds else None
        disp_bps = ((max(funds) - min(funds)) * 10_000.0) if len(funds) >= 2 else None
        usdc_peg_bps = ((usdc_px - 1.0) * 10_000.0) if (usdc_px is not None and usdc_px > 0) else None

        return CrossExchangeIntelSnapshot(
            timestamp_utc=ts,
            coinbase_premium_bps=cb_prem,
            agg_funding_8h_pct=agg_fund,
            funding_dispersion_bps=disp_bps,
            funding_venues=len(funds),
            deribit_iv_7d=iv_7d,
            deribit_iv_30d=iv_30d,
            deribit_term_slope=term_slope,
            deribit_put_call_skew=skew,
            usdc_peg_bps=usdc_peg_bps,
            eth_btc_regime=eth_btc_reg,
            eth_btc_ratio=eth_btc_ratio,
            fear_greed_value=fng_val,
            fear_greed_label=fng_lbl,
            macro_equity_regime=macro_equity_regime,
        )

    async def fetch(self, *, macro_equity_regime: str = "", force: bool = False) -> CrossExchangeIntelSnapshot | None:
        now_m = time.monotonic()
        if not force and self._latest is not None and (now_m - self._last_fetch) < self._ttl:
            return self._latest
        try:
            snap = await asyncio.to_thread(self._fetch_sync, macro_equity_regime)
            self._latest = snap
            self._last_fetch = now_m
            return snap
        except Exception as exc:
            logger.debug("CrossExchangeIntel refresh skipped: %s", exc)
            return self._latest

    def _get_json(self, url: str, params: dict[str, Any] | None = None) -> Any:
        resp = requests.get(url, params=params, timeout=self._timeout)
        resp.raise_for_status()
        return resp.json()

    def _get_coinbase_btc(self) -> float | None:
        try:
            data = self._get_json("https://api.exchange.coinbase.com/products/BTC-USD/ticker")
            return float(data.get("price") or 0.0) or None
        except Exception:
            return None

    def _get_bybit_tickers(self) -> tuple[float | None, float | None, float | None]:
        btc_px, btc_fr, usdc_px = None, None, None
        try:
            d = self._get_json("https://api.bybit.com/v5/market/tickers", {"category": "linear", "symbol": "BTCUSDT"})
            rows = (d.get("result") or {}).get("list") or []
            if rows:
                btc_px = float(rows[0].get("lastPrice") or 0.0) or None
                btc_fr = float(rows[0].get("fundingRate") or 0.0)
        except Exception:
            pass
        try:
            d2 = self._get_json("https://api.bybit.com/v5/market/tickers", {"category": "spot", "symbol": "USDCUSDT"})
            rows2 = (d2.get("result") or {}).get("list") or []
            if rows2:
                usdc_px = float(rows2[0].get("lastPrice") or 0.0) or None
        except Exception:
            pass
        return btc_px, btc_fr, usdc_px

    def _get_binance_btc_funding(self) -> float | None:
        try:
            d = self._get_json("https://fapi.binance.com/fapi/v1/premiumIndex", {"symbol": "BTCUSDT"})
            return float(d.get("lastFundingRate"))
        except Exception:
            return None

    def _get_okx_btc_funding(self) -> float | None:
        try:
            d = self._get_json("https://www.okx.com/api/v5/public/funding-rate", {"instId": "BTC-USDT-SWAP"})
            rows = d.get("data") or []
            return float(rows[0].get("fundingRate")) if rows else None
        except Exception:
            return None

    def _get_deribit_options(self, now: datetime) -> tuple[float | None, float | None, float | None, float | None]:
        try:
            d = self._get_json(
                "https://www.deribit.com/api/v2/public/get_book_summary_by_currency",
                {"currency": "BTC", "kind": "option"},
            )
            return parse_deribit_options_summary(d.get("result") or [], now=now)
        except Exception:
            return None, None, None, None

    def _get_eth_btc_4h_regime(self) -> tuple[str, float | None]:
        try:
            d = self._get_json(
                "https://api.bybit.com/v5/market/kline",
                {"category": "spot", "symbol": "ETHBTC", "interval": "240", "limit": 80},
            )
            rows = (d.get("result") or {}).get("list") or []
            if not rows:
                return "NEUTRAL", None
            # Bybit returns newest-first [ts, open, high, low, close, ...]
            closes = [float(r[4]) for r in reversed(rows)]
            return compute_eth_btc_regime(closes)
        except Exception:
            return "NEUTRAL", None

    def _get_fear_greed(self) -> tuple[int | None, str]:
        try:
            d = self._get_json("https://api.alternative.me/fng/", {"limit": 1})
            rows = d.get("data") or []
            if not rows:
                return None, ""
            return int(rows[0]["value"]), str(rows[0].get("value_classification") or "")
        except Exception:
            return None, ""
