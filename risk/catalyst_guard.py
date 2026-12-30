"""Gemini Structured-Output Catalyst & Black-Swan Veto Guard (New-Age Step 6).

Polls public exchange announcements (5-minute cached TTL) and evaluates candidate risk headlines
using a strict two-stage defensive pipeline:
  1. Fast deterministic keyword & ticker pre-filter (zero cost on routine marketing/campaign posts,
     and full offline fallback when ``GEMINI_API_KEY`` is not configured).
  2. Optional ``google-genai >= 3.8.0`` Interactions API (``client.interactions.create`` with
     ``model="gemini-3.5-flash-lite"`` and ``response_format={"type": "text", "mime_type": "application/json", "schema": ...}``)
     to distinguish genuine delistings, protocol exploits, stablecoin depegs, or exchange halts
     from benign feature deprecations or completed maintenance notices.

SAFETY INVARIANT:
  Never generates directional BUY/SELL signals. Can ONLY veto new entries (``VETO_SYMBOL`` /
  ``PAUSE_ALL_ENTRIES``) or request protective breakeven stop-loss tightening (``LOCK_BREAKEVEN``).
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from datetime import datetime, timedelta
from typing import Any, Callable, Literal

import requests
from pydantic import BaseModel, Field

from core.models import Position, ensure_utc, utc_now

logger = logging.getLogger(__name__)

BYBIT_ANNOUNCEMENTS_URL = "https://api.bybit.com/v5/announcements/index"

CatalystCategory = Literal["NONE", "DELISTING", "EXPLOIT", "STABLECOIN_DEPEG", "EXCHANGE_HALT"]
CatalystAction = Literal["NONE", "VETO_SYMBOL", "LOCK_BREAKEVEN", "PAUSE_ALL_ENTRIES"]

_CATALYST_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "category": {
            "type": "string",
            "enum": ["NONE", "DELISTING", "EXPLOIT", "STABLECOIN_DEPEG", "EXCHANGE_HALT"],
        },
        "severity": {"type": "integer", "minimum": 0, "maximum": 10},
        "affected_symbols": {"type": "array", "items": {"type": "string"}},
        "recommended_action": {
            "type": "string",
            "enum": ["NONE", "VETO_SYMBOL", "LOCK_BREAKEVEN", "PAUSE_ALL_ENTRIES"],
        },
        "rationale": {"type": "string"},
    },
    "required": ["category", "severity", "affected_symbols", "recommended_action", "rationale"],
}

_SYSTEM_INSTRUCTION = (
    "You are an institutional crypto perpetuals risk-veto classifier. "
    "Classify exchange announcement headlines strictly for tail-risk defence. "
    "Return VETO_SYMBOL only for perpetual/spot token delistings or token-specific hacks/exploits; "
    "PAUSE_ALL_ENTRIES only for active exchange-wide trading halts or USD/USDT/USDC stablecoin depegs; "
    "LOCK_BREAKEVEN for moderate uncertainty/unscheduled maintenance; "
    "and NONE for routine listings, promotions, copy-trading/UI notices, or already-completed maintenance."
)

_SUSPICIOUS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bdelist(?:ing|s|ed)?\b", re.IGNORECASE),
    re.compile(r"\b(?:exploit|hack(?:ed)?|security\s+incident|vulnerability)\b", re.IGNORECASE),
    re.compile(r"\b(?:depeg|de-peg)\b", re.IGNORECASE),
    re.compile(r"\b(?:trading\s+halt|suspend(?:ed|ing)?\s+trading|emergency\s+maintenance)\b", re.IGNORECASE),
)

_BENIGN_FALSE_POSITIVES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bcompleted\b", re.IGNORECASE),
    re.compile(r"\bresumed\b", re.IGNORECASE),
)


class CatalystAssessment(BaseModel):
    """Validated structured classification for a single announcement headline."""

    category: CatalystCategory = "NONE"
    severity: int = Field(default=0, ge=0, le=10)
    affected_symbols: list[str] = Field(default_factory=list)
    recommended_action: CatalystAction = "NONE"
    rationale: str = ""


class CatalystGuard:
    """Black-swan announcement veto & breakeven-lock guard with optional Gemini structured output."""

    def __init__(
        self,
        *,
        watchlist_symbols: list[str] | tuple[str, ...] = (),
        enabled: bool = True,
        gemini_api_key: str = "",
        model: str = "gemini-3.5-flash-lite",
        poll_ttl_seconds: float = 300.0,
        symbol_veto_hours: float = 12.0,
        global_pause_hours: float = 2.0,
        genai_client: Any | None = None,
        http_get_fn: Callable[..., Any] | None = None,
    ) -> None:
        self._enabled = bool(enabled)
        self._api_key = gemini_api_key.strip()
        self._model = model.strip() or "gemini-3.5-flash-lite"
        self._poll_ttl = max(30.0, float(poll_ttl_seconds))
        self._sym_veto_td = timedelta(hours=max(0.25, float(symbol_veto_hours)))
        self._global_pause_td = timedelta(hours=max(0.25, float(global_pause_hours)))
        self._http_get = http_get_fn or requests.get
        self._genai_client = genai_client

        # Map base ticker (e.g. "EGLD", "1000PEPE") and full symbol ("EGLDUSDT") -> canonical symbol
        self._ticker_to_symbol: dict[str, str] = {}
        self.register_symbols(watchlist_symbols)

        self._seen_headlines: set[str] = set()
        self._last_poll_mono: float = 0.0
        self._symbol_vetoes: dict[str, tuple[datetime, str]] = {}
        self._breakeven_locks: dict[str, tuple[datetime, str]] = {}
        self._global_pause_until: tuple[datetime, str] | None = None
        self._last_assessments: list[dict[str, Any]] = []

    def register_symbols(self, symbols: list[str] | tuple[str, ...] | set[str]) -> None:
        """Register additional dynamic watchlist symbols so delisting/exploit headlines match immediately."""
        for s in symbols:
            sym = str(s).strip().upper()
            if not sym:
                continue
            self._ticker_to_symbol[sym] = sym
            if sym.endswith("USDT") and len(sym) > 4:
                self._ticker_to_symbol[sym[:-4]] = sym

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def gemini_enabled(self) -> bool:
        return bool(self._api_key or self._genai_client is not None)

    def _get_client(self) -> Any | None:
        if self._genai_client is not None:
            return self._genai_client
        if not self._api_key:
            return None
        from google import genai

        self._genai_client = genai.Client(api_key=self._api_key)
        return self._genai_client

    def extract_watchlist_symbols(self, text: str) -> list[str]:
        """Match tokens in ``text`` against known watchlist symbols/base tickers."""
        tokens = {tok.upper() for tok in re.findall(r"[A-Z0-9]{2,15}", text.upper())}
        matched = {self._ticker_to_symbol[t] for t in tokens if t in self._ticker_to_symbol}
        return sorted(matched)

    @staticmethod
    def is_suspicious_headline(title: str) -> bool:
        if not title or any(p.search(title) for p in _BENIGN_FALSE_POSITIVES):
            return False
        return any(p.search(title) for p in _SUSPICIOUS_PATTERNS)

    def classify_deterministic(self, title: str, body: str = "") -> CatalystAssessment:
        """Zero-dependency deterministic classifier used as pre-filter & offline fallback."""
        combined = f"{title} {body}".strip()
        if not self.is_suspicious_headline(title):
            return CatalystAssessment()

        syms = self.extract_watchlist_symbols(combined)
        low = title.lower()

        if "depeg" in low or "de-peg" in low:
            return CatalystAssessment(
                category="STABLECOIN_DEPEG",
                severity=9,
                affected_symbols=syms,
                recommended_action="PAUSE_ALL_ENTRIES",
                rationale=f"Stablecoin depeg risk: {title[:90]}",
            )
        if "trading halt" in low or "emergency maintenance" in low or ("suspend" in low and not syms):
            return CatalystAssessment(
                category="EXCHANGE_HALT",
                severity=8,
                affected_symbols=syms,
                recommended_action="PAUSE_ALL_ENTRIES",
                rationale=f"Exchange halt/emergency maintenance: {title[:90]}",
            )
        if "exploit" in low or "hack" in low or "security incident" in low:
            action: CatalystAction = "VETO_SYMBOL" if syms else "LOCK_BREAKEVEN"
            return CatalystAssessment(
                category="EXPLOIT",
                severity=8,
                affected_symbols=syms,
                recommended_action=action,
                rationale=f"Security/exploit headline: {title[:90]}",
            )
        if "delist" in low:
            if syms:
                return CatalystAssessment(
                    category="DELISTING",
                    severity=8,
                    affected_symbols=syms,
                    recommended_action="VETO_SYMBOL",
                    rationale=f"Delisting notice for {', '.join(syms)}: {title[:80]}",
                )
            return CatalystAssessment(
                category="NONE",
                severity=1,
                affected_symbols=[],
                recommended_action="NONE",
                rationale="Delisting notice does not reference any watchlist symbol.",
            )
        return CatalystAssessment()

    def classify_headline_sync(self, title: str, body: str = "") -> CatalystAssessment:
        """Classify a headline using Gemini Interactions structured JSON when configured, else deterministic rules."""
        if not self.is_suspicious_headline(title):
            return CatalystAssessment()

        client = self._get_client()
        if client is None:
            return self.classify_deterministic(title, body)

        watchlist_preview = ", ".join(sorted(set(self._ticker_to_symbol.values())))
        prompt = (
            f"Watchlist symbols: [{watchlist_preview}]\n"
            f"Announcement title: {title}\n"
            f"Announcement summary: {body[:400]}\n"
            "Classify risk impact strictly according to the JSON schema."
        )
        try:
            interaction = client.interactions.create(
                model=self._model,
                input=prompt,
                system_instruction=_SYSTEM_INSTRUCTION,
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": _CATALYST_JSON_SCHEMA,
                },
                store=False,
            )
            raw_json = getattr(interaction, "output_text", None)
            if not raw_json and getattr(interaction, "outputs", None):
                raw_json = getattr(interaction.outputs[-1], "text", "")
            parsed = CatalystAssessment.model_validate_json(str(raw_json))
            # Canonicalize returned symbols against watchlist mapping
            norm_syms: list[str] = []
            for s in parsed.affected_symbols:
                clean = s.strip().upper()
                mapped = self._ticker_to_symbol.get(clean, clean if clean.endswith("USDT") else f"{clean}USDT")
                if mapped not in norm_syms:
                    norm_syms.append(mapped)
            return parsed.model_copy(update={"affected_symbols": norm_syms})
        except Exception as exc:
            logger.warning("Gemini catalyst classification fallback to deterministic rules (%s)", exc)
            return self.classify_deterministic(title, body)

    def ingest_assessment(self, assessment: CatalystAssessment, *, now: datetime | None = None) -> None:
        """Apply a ``CatalystAssessment`` to active symbol vetoes, global entry pauses, or BE locks."""
        ts = ensure_utc(now or utc_now())
        if assessment.recommended_action == "NONE" or assessment.severity < 5:
            return

        self._last_assessments.append(
            {
                "ts": ts.strftime("%Y-%m-%d %H:%M"),
                "category": assessment.category,
                "severity": assessment.severity,
                "symbols": assessment.affected_symbols,
                "action": assessment.recommended_action,
                "rationale": assessment.rationale[:120],
            }
        )
        self._last_assessments = self._last_assessments[-10:]

        if assessment.recommended_action == "PAUSE_ALL_ENTRIES":
            exp = ts + self._global_pause_td
            self._global_pause_until = (exp, f"CATALYST_{assessment.category}: {assessment.rationale[:80]}")
            for sym in set(self._ticker_to_symbol.values()):
                self._breakeven_locks[sym] = (exp, assessment.rationale[:80])
            return

        if assessment.recommended_action == "VETO_SYMBOL":
            exp = ts + self._sym_veto_td
            for sym in assessment.affected_symbols:
                reason = f"CATALYST_{assessment.category}({sym}): {assessment.rationale[:70]}"
                self._symbol_vetoes[sym.upper()] = (exp, reason)
                self._breakeven_locks[sym.upper()] = (exp, reason)
            return

        if assessment.recommended_action == "LOCK_BREAKEVEN":
            exp = ts + timedelta(hours=2)
            targets = assessment.affected_symbols or list(set(self._ticker_to_symbol.values()))
            for sym in targets:
                self._breakeven_locks[sym.upper()] = (exp, f"CATALYST_BE({assessment.category})")

    def _fetch_and_classify_sync(self) -> list[CatalystAssessment]:
        resp = self._http_get(
            BYBIT_ANNOUNCEMENTS_URL,
            params={"locale": "en-US", "limit": 10},
            timeout=6,
        )
        data = resp.json() if hasattr(resp, "json") else resp
        items = ((data or {}).get("result") or {}).get("list") or []
        results: list[CatalystAssessment] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "").strip()
            desc = str(item.get("description") or "").strip()
            dedup_key = str(item.get("url") or title)
            if not title or dedup_key in self._seen_headlines:
                continue
            self._seen_headlines.add(dedup_key)
            assessment = self.classify_headline_sync(title, desc)
            if assessment.recommended_action != "NONE":
                results.append(assessment)
        if len(self._seen_headlines) > 500:
            self._seen_headlines.clear()
        return results

    async def refresh(self, *, force: bool = False, now: datetime | None = None) -> list[CatalystAssessment]:
        """Poll announcements asynchronously (respecting 5m TTL) and activate any risk vetoes."""
        if not self._enabled:
            return []
        mono = time.monotonic()
        if not force and self._last_poll_mono > 0.0 and (mono - self._last_poll_mono) < self._poll_ttl:
            return []
        self._last_poll_mono = mono
        try:
            assessments = await asyncio.to_thread(self._fetch_and_classify_sync)
        except Exception as exc:
            logger.debug("CatalystGuard announcement poll skipped: %s", exc)
            return []
        ts = ensure_utc(now or utc_now())
        for a in assessments:
            self.ingest_assessment(a, now=ts)
        return assessments

    def is_entry_vetoed(self, symbol: str, now: datetime | None = None) -> tuple[bool, str]:
        if not self._enabled:
            return False, ""
        ts = ensure_utc(now or utc_now())
        if self._global_pause_until is not None:
            exp, reason = self._global_pause_until
            if ts < exp:
                return True, reason
            self._global_pause_until = None

        sym = symbol.upper()
        entry = self._symbol_vetoes.get(sym)
        if entry is not None:
            exp, reason = entry
            if ts < exp:
                return True, reason
            self._symbol_vetoes.pop(sym, None)
        return False, ""

    def breakeven_stop_for(
        self,
        position: Position,
        mark_price: float,
        *,
        fee_buffer_pct: float = 0.0012,
        now: datetime | None = None,
    ) -> tuple[float | None, str]:
        """Return tightened breakeven SL if ``position.instrument.symbol`` has an active catalyst BE lock."""
        if not self._enabled or position.is_flat or mark_price <= 0.0:
            return None, ""
        ts = ensure_utc(now or utc_now())
        sym = position.instrument.symbol.upper()
        lock = self._breakeven_locks.get(sym)
        if lock is None:
            return None, ""
        exp, reason = lock
        if ts >= exp:
            self._breakeven_locks.pop(sym, None)
            return None, ""

        entry = position.avg_entry_price
        cur_sl = position.stop_loss
        if position.quantity > 0:
            be_px = position.instrument.round_price(entry * (1.0 + fee_buffer_pct), mode="up")
            if mark_price <= be_px:
                return None, ""
            if cur_sl is not None and cur_sl >= be_px:
                return None, ""
            return be_px, reason
        else:
            be_px = position.instrument.round_price(entry * (1.0 - fee_buffer_pct), mode="down")
            if mark_price >= be_px:
                return None, ""
            if cur_sl is not None and cur_sl > 0.0 and cur_sl <= be_px:
                return None, ""
            return be_px, reason

    def status(self, now: datetime | None = None) -> dict[str, Any]:
        ts = ensure_utc(now or utc_now())
        active_vetoes = [s for s, (exp, _) in list(self._symbol_vetoes.items()) if ts < exp]
        global_active = bool(self._global_pause_until is not None and ts < self._global_pause_until[0])
        return {
            "enabled": self._enabled,
            "gemini_active": self.gemini_enabled,
            "model": self._model if self.gemini_enabled else "deterministic_fallback",
            "global_pause": global_active,
            "vetoed_symbols": sorted(active_vetoes),
            "recent": list(self._last_assessments[-3:]),
        }
