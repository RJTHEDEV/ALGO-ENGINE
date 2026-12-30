"""US Spot BTC & ETH ETF Daily Inflow / Outflow Feed (Zero-API-Key).

Parses public institutional ETF flow tables from Farside Investors:
- ``https://farside.co.uk/btc/`` (IBIT, FBTC, BITB, TBIT, BTCO, EZBC, BRRR, HODL, BTCW, MSBT, GBTC, BTC)
- ``https://farside.co.uk/eth/`` (ETHA, ETHB, FETH, ETHW, TETH, ETHV, QETH, EZET, MSSE, ETHE, ETH)

Read-only with a 15-minute TTL cache and graceful fallback so dashboard/runner loops
never block or fail if upstream HTML is temporarily unreachable.
"""

from __future__ import annotations

import asyncio
import html as htmllib
import logging
import re
import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

import requests

logger = logging.getLogger(__name__)

_FARSIDE_BTC_URL = "https://farside.co.uk/btc/"
_FARSIDE_ETH_URL = "https://farside.co.uk/eth/"
_SUMMARY_LABELS = frozenset({"total", "average", "maximum", "minimum", "seed"})
_DATE_RE = re.compile(r"^\d{1,2}\s+[A-Za-z]{3}\s+\d{4}$")


def _parse_farside_number(raw: str) -> float | None:
    """Parse Farside cell values like ``'135.7'``, ``'(102.0)'``, ``'1,119.9'``, or ``'-'``."""
    s = raw.strip().replace(",", "")
    if not s or s in {"-", "—", "–", "N/A", "n/a"}:
        return None
    neg = False
    if s.startswith("(") and s.endswith(")"):
        neg = True
        s = s[1:-1].strip()
    try:
        val = float(s)
        return -val if neg else val
    except ValueError:
        return None


def _strip_html(fragment: str) -> str:
    return re.sub(r"<[^>]+>", "", htmllib.unescape(fragment)).strip()


def parse_farside_etf_html(html_text: str, asset: str) -> dict[str, Any]:
    """Parse Farside Investors ``<table class="etf">`` HTML into daily & summary ETF flows ($M)."""
    tables = re.findall(r"<table[^>]*class=[\"'][^\"']*etf[^\"']*[\"'][^>]*>(.*?)</table>", html_text, re.S | re.I)
    if not tables:
        tables = re.findall(r"<table[^>]*>(.*?)</table>", html_text, re.S | re.I)
    if not tables:
        return {
            "asset": asset.upper(),
            "regime": "UNAVAILABLE",
            "latest_reported": None,
            "pending_today": None,
            "net_5d_m": 0.0,
            "net_10d_m": 0.0,
            "streak_days": 0,
            "daily": [],
        }

    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", tables[0], re.S | re.I)
    headers: list[str] = []
    parsed_days: list[dict[str, Any]] = []
    pending_today: str | None = None

    for row_html in rows:
        cells = [_strip_html(c) for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", row_html, re.S | re.I)]
        if len(cells) < 3:
            continue
        c0 = cells[0].strip()
        c0_low = c0.lower()

        # Header row with ticker symbols (first cell blank, interior cells have ETF tickers)
        if not headers and not c0 and any(c and c.lower() != "total" for c in cells[1:-1]):
            headers = [c.strip() for c in cells]
            continue

        if c0_low in _SUMMARY_LABELS or not _DATE_RE.match(c0):
            continue

        fund_vals: dict[str, float] = {}
        reported_count = 0
        for idx in range(1, len(cells) - 1):
            val = _parse_farside_number(cells[idx])
            if val is not None:
                reported_count += 1
                if abs(val) > 1e-9:
                    ticker = headers[idx] if idx < len(headers) and headers[idx] else f"F{idx}"
                    fund_vals[ticker] = round(val, 2)

        total_val = _parse_farside_number(cells[-1])
        if reported_count == 0:
            # Today's placeholder row before issuers publish post-close numbers
            pending_today = c0
            continue

        if total_val is None:
            total_val = round(sum(fund_vals.values()), 2)

        try:
            dt = datetime.strptime(c0, "%d %b %Y")
            iso_date = dt.strftime("%Y-%m-%d")
            short_lbl = dt.strftime("%m-%d")
        except ValueError:
            iso_date = c0
            short_lbl = c0[:6]

        top_in = max(fund_vals.items(), key=lambda kv: kv[1]) if fund_vals else None
        top_out = min(fund_vals.items(), key=lambda kv: kv[1]) if fund_vals else None
        parsed_days.append(
            {
                "date": iso_date,
                "raw_date": c0,
                "label": short_lbl,
                "total_m": round(float(total_val), 2),
                "by_fund": fund_vals,
                "top_inflow": {"ticker": top_in[0], "m": top_in[1]} if top_in and top_in[1] > 0 else None,
                "top_outflow": {"ticker": top_out[0], "m": top_out[1]} if top_out and top_out[1] < 0 else None,
            }
        )

    parsed_days.sort(key=lambda d: d["date"])
    recent = parsed_days[-14:]
    latest_rep = parsed_days[-1] if parsed_days else None
    net_5d = round(sum(d["total_m"] for d in parsed_days[-5:]), 2)
    net_10d = round(sum(d["total_m"] for d in parsed_days[-10:]), 2)

    streak = 0
    if parsed_days:
        sign = 1 if parsed_days[-1]["total_m"] >= 0 else -1
        for d in reversed(parsed_days):
            if (d["total_m"] >= 0 and sign > 0) or (d["total_m"] < 0 and sign < 0):
                streak += sign
            else:
                break

    latest_m = latest_rep["total_m"] if latest_rep else 0.0
    if net_5d >= 150.0 or (net_5d >= 50.0 and latest_m >= 100.0):
        regime = "INFLOW"
    elif net_5d <= -150.0 or (net_5d <= -50.0 and latest_m <= -100.0):
        regime = "OUTFLOW"
    else:
        regime = "MIXED"

    return {
        "asset": asset.upper(),
        "regime": regime,
        "latest_reported": latest_rep,
        "pending_today": pending_today,
        "net_5d_m": net_5d,
        "net_10d_m": net_10d,
        "streak_days": streak,
        "daily": recent,
    }


class EtfFlowClient:
    """Cached async client fetching US Spot BTC & ETH ETF daily inflows/outflows."""

    def __init__(
        self,
        *,
        ttl_seconds: float = 900.0,
        get_fn: Callable[..., Any] | None = None,
    ) -> None:
        self._ttl_s = max(60.0, ttl_seconds)
        self._get_fn = get_fn or requests.get
        self._cache: tuple[float, dict[str, Any]] | None = None

    def _fetch_sync(self) -> dict[str, Any]:
        btc_resp = self._get_fn(_FARSIDE_BTC_URL, timeout=10, headers={"User-Agent": "AlgoEngine/1.0"})
        eth_resp = self._get_fn(_FARSIDE_ETH_URL, timeout=10, headers={"User-Agent": "AlgoEngine/1.0"})
        btc_html = btc_resp.text if hasattr(btc_resp, "text") else str(btc_resp)
        eth_html = eth_resp.text if hasattr(eth_resp, "text") else str(eth_resp)
        btc = parse_farside_etf_html(btc_html, "BTC")
        eth = parse_farside_etf_html(eth_html, "ETH")

        btc_last = float((btc.get("latest_reported") or {}).get("total_m") or 0.0)
        eth_last = float((eth.get("latest_reported") or {}).get("total_m") or 0.0)
        comb_last = round(btc_last + eth_last, 2)
        comb_5d = round(float(btc.get("net_5d_m") or 0.0) + float(eth.get("net_5d_m") or 0.0), 2)

        if comb_5d >= 150.0:
            regime = "INFLOW"
        elif comb_5d <= -150.0:
            regime = "OUTFLOW"
        else:
            regime = "MIXED"

        return {
            "source": "Farside Investors",
            "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "regime": regime,
            "combined_latest_m": comb_last,
            "combined_5d_m": comb_5d,
            "btc": btc,
            "eth": eth,
        }

    async def get_flows(self) -> dict[str, Any] | None:
        now_m = time.monotonic()
        if self._cache is not None and (now_m - self._cache[0]) < self._ttl_s:
            return self._cache[1]
        try:
            snap = await asyncio.to_thread(self._fetch_sync)
            self._cache = (now_m, snap)
            return snap
        except Exception as exc:
            logger.debug("ETF flow fetch skipped: %s", exc)
            return self._cache[1] if self._cache is not None else None
