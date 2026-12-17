"""Interactive Telegram remote trading cockpit for Algo-Engine (Operation Freedom v2).

Capabilities over Telegram Bot API long-polling (no open ports or public webhooks required):
- Zero-spam in-place interactive cards via ``editMessageText`` (HTML formatted).
- ``/status``             — Combined equity, 24h delta, UPL, Pos/Pend, Kill-Switch bar, Regime, Meta & L2 health.
- ``/positions``          — Open positions with one-tap ``[Lock BE]``, ``[Close 50%]``, and 2-tap ``[Close 100%]`` buttons.
- ``/scorecard``          — Exchange-authoritative closed-trade Win/Loss, Realized PnL, Win% & Best/Worst trade.
- ``/radar``              — Mobile L2 Microstructure & Signal Radar across the 23-pair watchlist (OBI, Tox, Sprd, LL).
- ``/chart``              — Instant in-memory dark-mode 24h Equity & Drawdown PNG chart delivered via ``sendPhoto``.
- ``/alerts [mode]``      — Switch push alert verbosity (``all``, ``fills``, ``critical``).
- ``/lockbe <SYMBOL>``    — Ratchet server-side Bybit SL to breakeven (+ fee buffer) once a position is in profit.
- ``/close50 <SYMBOL>``   — Bank 50% of an open position via ``reduce_only`` market order.
- ``/close <SYMBOL>``     — Close 100% of a single open position.
- ``/pause`` / ``/resume``— Pause or resume new entries while keeping exits, trailing SLs & kill switch active.
- ``/flatten CONFIRM``    — Protected emergency cancel-all & market-flatten across all connected brokers.

Security invariant:
- Loads ``TELEGRAM_BOT_TOKEN`` and ``TELEGRAM_CHAT_ID`` exclusively from ``Settings``.
- Strictly rejects any message or inline button tap whose ``chat.id`` does not match ``TELEGRAM_CHAT_ID``.
"""

from __future__ import annotations

import asyncio
import html
import logging
import sqlite3
import struct
import zlib
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import requests

from config.settings import Settings
from core.models import OrderType, Position, Side, utc_now
from risk.manager import RiskManager
from strategy.crypto_algos import compute_pair_scanner_snapshot

logger = logging.getLogger(__name__)

_BOT_COMMANDS: list[dict[str, str]] = [
    {"command": "status", "description": "Live cockpit: equity, UPL, risk, regime & L2"},
    {"command": "positions", "description": "Open trades + one-tap Lock BE / 50% / Close"},
    {"command": "radar", "description": "Top watchlist L2 OBI, Toxicity & Signal radar"},
    {"command": "chart", "description": "24h Equity & Drawdown dark-mode PNG chart"},
    {"command": "scorecard", "description": "Closed-trade Win/Loss & realized PnL"},
    {"command": "shadow", "description": "Shadow Arena leaderboard & CUSUM decay guard"},
    {"command": "alerts", "description": "Alert mode: /alerts all | fills | critical"},
    {"command": "close", "description": "Close one position (e.g. /close TIA)"},
    {"command": "pause", "description": "Pause new entries (keep exits & SLs active)"},
    {"command": "resume", "description": "Resume new entries"},
    {"command": "flatten", "description": "Emergency flatten all (/flatten CONFIRM)"},
    {"command": "help", "description": "Show command reference"},
]

# Compact 5x7 pixel bitmap font for zero-dependency PNG chart labels
_FONT_5X7: dict[str, tuple[int, ...]] = {
    " ": (0, 0, 0, 0, 0, 0, 0),
    "0": (0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110),
    "1": (0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110),
    "2": (0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111),
    "3": (0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110),
    "4": (0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010),
    "5": (0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110),
    "6": (0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110),
    "7": (0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000),
    "8": (0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110),
    "9": (0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100),
    "A": (0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001),
    "B": (0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110),
    "C": (0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110),
    "D": (0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100),
    "E": (0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111),
    "F": (0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000),
    "G": (0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110),
    "H": (0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001),
    "I": (0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110),
    "K": (0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001),
    "L": (0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111),
    "M": (0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001),
    "N": (0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001),
    "O": (0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110),
    "P": (0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000),
    "Q": (0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101),
    "R": (0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001),
    "S": (0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110),
    "T": (0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100),
    "U": (0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110),
    "V": (0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100),
    "W": (0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001),
    "X": (0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001),
    "Y": (0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100),
    "Z": (0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111),
    ".": (0, 0, 0, 0, 0, 0b00110, 0b00110),
    ",": (0, 0, 0, 0, 0, 0b00110, 0b00100),
    ":": (0, 0b00100, 0b00100, 0, 0b00100, 0b00100, 0),
    "-": (0, 0, 0, 0b11111, 0, 0, 0),
    "+": (0, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0),
    "/": (0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000),
    "$": (0b00100, 0b01111, 0b10100, 0b01110, 0b00101, 0b11110, 0b00100),
    "%": (0b11001, 0b11010, 0b00010, 0b00100, 0b01000, 0b01011, 0b10011),
    "(": (0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010),
    ")": (0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000),
}


def _draw_text(
    canvas: np.ndarray,
    x: int,
    y: int,
    text: str,
    color: tuple[int, int, int],
    *,
    scale: int = 2,
) -> None:
    """Stamp crisp 5x7 bitmap text onto an RGB uint8 NumPy canvas."""
    h, w, _ = canvas.shape
    cx = x
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for row_idx, bits in enumerate(glyph):
            if bits == 0:
                continue
            for col_idx in range(5):
                if bits & (1 << (4 - col_idx)):
                    y0 = y + row_idx * scale
                    x0 = cx + col_idx * scale
                    y1 = min(h, y0 + scale)
                    x1 = min(w, x0 + scale)
                    if y0 < h and x0 < w and y1 > 0 and x1 > 0:
                        canvas[max(0, y0) : y1, max(0, x0) : x1] = color
        cx += 6 * scale


def _draw_segment(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: tuple[int, int, int],
    *,
    thickness: int = 2,
) -> None:
    """Draw a thick line segment onto an RGB uint8 NumPy canvas."""
    h, w, _ = canvas.shape
    steps = max(abs(x1 - x0), abs(y1 - y0), 1)
    xs = np.linspace(x0, x1, steps + 1).astype(int)
    ys = np.linspace(y0, y1, steps + 1).astype(int)
    r = max(0, thickness // 2)
    for px, py in zip(xs, ys):
        ymin = max(0, py - r)
        ymax = min(h, py + r + 1)
        xmin = max(0, px - r)
        xmax = min(w, px + r + 1)
        if ymin < ymax and xmin < xmax:
            canvas[ymin:ymax, xmin:xmax] = color


def _encode_rgb_png(canvas: np.ndarray) -> bytes:
    """Encode an ``(H, W, 3)`` uint8 RGB NumPy array into valid PNG bytes using stdlib ``zlib``."""
    h, w, _ = canvas.shape
    # Prepend PNG filter byte 0 (None) to each scanline
    filter_col = np.zeros((h, 1), dtype=np.uint8)
    raw_rows = np.hstack([filter_col, canvas.reshape(h, w * 3)]).tobytes()

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw_rows, level=6)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def render_equity_chart_png(equities: list[float], *, title: str = "ALGO-ENGINE 24H EQUITY") -> bytes:
    """Render an institutional dark-mode Equity + Drawdown PNG chart purely in memory."""
    w, h = 680, 360
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[:, :] = (11, 18, 32)  # Deep slate background (#0b1220)

    # Outer border
    canvas[0:2, :] = (30, 41, 59)
    canvas[-2:, :] = (30, 41, 59)
    canvas[:, 0:2] = (30, 41, 59)
    canvas[:, -2:] = (30, 41, 59)

    series = [float(x) for x in equities if float(x) > 0]
    if not series:
        _draw_text(canvas, 24, 20, title, (34, 211, 238), scale=2)
        _draw_text(canvas, 180, 170, "WAITING FOR HEARTBEAT DATA...", (148, 163, 184), scale=2)
        return _encode_rgb_png(canvas)

    if len(series) == 1:
        series = [series[0], series[0]]

    arr = np.array(series, dtype=float)
    cur_eq = float(arr[-1])
    start_eq = float(arr[0])
    chg_pct = ((cur_eq - start_eq) / start_eq * 100.0) if start_eq > 0 else 0.0
    peaks = np.maximum.accumulate(arr)
    dd_pct = np.where(peaks > 0, (peaks - arr) / peaks * 100.0, 0.0)
    max_dd = float(np.max(dd_pct))
    peak_eq = float(np.max(arr))

    # Header & key metrics banner
    _draw_text(canvas, 20, 16, title, (34, 211, 238), scale=2)
    chg_color = (34, 197, 94) if chg_pct >= 0 else (239, 68, 68)
    _draw_text(canvas, 20, 40, f"NOW ${cur_eq:.2f} ({chg_pct:+.2f}%)", chg_color, scale=2)
    _draw_text(canvas, 330, 40, f"PEAK ${peak_eq:.2f}  MAXDD -{max_dd:.2f}%", (203, 213, 225), scale=2)

    # Main Equity Plot Box: x in [86, 656], y in [70, 236]
    px0, px1 = 86, 656
    py0, py1 = 70, 236
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        gy = int(py0 + frac * (py1 - py0))
        canvas[gy : gy + 1, px0:px1] = (25, 36, 54)

    vmin = float(np.min(arr))
    vmax = float(np.max(arr))
    span = max(vmax - vmin, max(vmax * 0.004, 0.02))
    lo = vmin - span * 0.12
    hi = vmax + span * 0.12

    _draw_text(canvas, 12, py0 - 4, f"${hi:.2f}", (148, 163, 184), scale=1)
    _draw_text(canvas, 12, (py0 + py1) // 2 - 3, f"${(lo + hi) / 2:.2f}", (148, 163, 184), scale=1)
    _draw_text(canvas, 12, py1 - 6, f"${lo:.2f}", (148, 163, 184), scale=1)

    xs = np.linspace(px0, px1 - 1, len(arr)).astype(int)
    ys = np.clip((py1 - (arr - lo) / max(hi - lo, 1e-9) * (py1 - py0)).astype(int), py0, py1)

    # Soft cyan area fill under equity curve
    for i in range(len(xs) - 1):
        x_a, x_b = xs[i], xs[i + 1]
        if x_b <= x_a:
            continue
        seg_ys = np.linspace(ys[i], ys[i + 1], x_b - x_a + 1).astype(int)
        for col_x, top_y in zip(range(x_a, x_b + 1), seg_ys):
            if top_y < py1:
                canvas[top_y:py1, col_x] = (16, 52, 74)

    line_col = (34, 211, 238) if chg_pct >= 0 else (248, 113, 113)
    for i in range(len(xs) - 1):
        _draw_segment(canvas, int(xs[i]), int(ys[i]), int(xs[i + 1]), int(ys[i + 1]), line_col, thickness=2)

    # Drawdown Subplot Box: x in [86, 656], y in [262, 326]
    dy0, dy1 = 262, 326
    canvas[dy0 : dy0 + 1, px0:px1] = (30, 41, 59)
    canvas[dy1 : dy1 + 1, px0:px1] = (30, 41, 59)
    _draw_text(canvas, 12, dy0, "DD 0%", (148, 163, 184), scale=1)
    dd_cap = max(max_dd * 1.15, 1.0)
    _draw_text(canvas, 12, dy1 - 6, f"-{dd_cap:.1f}%", (239, 68, 68), scale=1)

    dys = np.clip((dy0 + (dd_pct / dd_cap) * (dy1 - dy0)).astype(int), dy0, dy1)
    for i in range(len(xs) - 1):
        x_a, x_b = xs[i], xs[i + 1]
        if x_b > x_a:
            seg_dys = np.linspace(dys[i], dys[i + 1], x_b - x_a + 1).astype(int)
            for col_x, bot_y in zip(range(x_a, x_b + 1), seg_dys):
                if bot_y > dy0:
                    canvas[dy0:bot_y, col_x] = (75, 24, 34)
        _draw_segment(canvas, int(xs[i]), int(dys[i]), int(xs[i + 1]), int(dys[i + 1]), (239, 68, 68), thickness=1)

    _draw_text(canvas, px0, 338, "-24H", (100, 116, 139), scale=1)
    _draw_text(canvas, (px0 + px1) // 2 - 12, 338, "-12H", (100, 116, 139), scale=1)
    _draw_text(canvas, px1 - 22, 338, "NOW", (148, 163, 184), scale=1)
    return _encode_rgb_png(canvas)


def _progress_bar(ratio: float, width: int = 10) -> str:
    clamped = max(0.0, min(1.0, ratio))
    filled = int(round(clamped * width))
    return "█" * filled + "░" * (width - filled)


class TelegramController:
    """Async Telegram long-polling remote trading cockpit bound to a ``LiveRunner`` instance."""

    def __init__(
        self,
        settings: Settings,
        runner: Any,
        *,
        get_fn: Callable[..., Any] | None = None,
        post_fn: Callable[..., Any] | None = None,
        poll_timeout_seconds: int = 20,
    ) -> None:
        self._token = settings.telegram_bot_token.get_secret_value().strip()
        self._chat_id = settings.telegram_chat_id.strip()
        self._runner = runner
        self._get_fn = get_fn or requests.get
        self._post_fn = post_fn or requests.post
        self._poll_timeout = max(1, poll_timeout_seconds)
        self._offset: int = 0
        self._running: bool = False
        self._task: asyncio.Task[Any] | None = None

    @property
    def enabled(self) -> bool:
        return bool(self._token and self._chat_id)

    def _api_url(self, method: str) -> str:
        return f"https://api.telegram.org/bot{self._token}/{method}"

    def _status_keyboard(self) -> dict[str, Any]:
        paused = getattr(self._runner, "entries_paused", False)
        toggle_btn = (
            {"text": "▶ Resume", "callback_data": "/resume"}
            if paused
            else {"text": "⏸ Pause", "callback_data": "/pause"}
        )
        return {
            "inline_keyboard": [
                [
                    {"text": "🔄 Refresh", "callback_data": "/status"},
                    {"text": "📊 Positions", "callback_data": "/positions"},
                    {"text": "📡 L2 Radar", "callback_data": "/radar"},
                ],
                [
                    {"text": "🏆 Scorecard", "callback_data": "/scorecard"},
                    {"text": "📈 24h Chart", "callback_data": "/chart"},
                    {"text": "🛡 Risk Menu", "callback_data": "/riskmenu"},
                ],
                [toggle_btn],
            ]
        }

    def _positions_keyboard(self) -> dict[str, Any]:
        positions = [p for p in self._runner.positions.values() if not p.is_flat]
        rows: list[list[dict[str, str]]] = []
        for p in sorted(positions, key=lambda x: x.unrealized_pnl, reverse=True)[:4]:
            short_sym = p.instrument.symbol.replace("USDT", "")
            rows.append(
                [
                    {"text": f"🔒 BE {short_sym}", "callback_data": f"/lockbe {short_sym}"},
                    {"text": f"½ 50% {short_sym}", "callback_data": f"/close50 {short_sym}"},
                    {"text": f"✖ Close {short_sym}", "callback_data": f"/askclose {short_sym}"},
                ]
            )
        rows.append(
            [
                {"text": "🔄 Refresh Pos", "callback_data": "/positions"},
                {"text": "⬅ Cockpit", "callback_data": "/status"},
            ]
        )
        return {"inline_keyboard": rows}

    def _confirm_close_keyboard(self, short_sym: str) -> dict[str, Any]:
        return {
            "inline_keyboard": [
                [
                    {"text": f"⚠ CONFIRM CLOSE {short_sym}", "callback_data": f"/close {short_sym}"},
                    {"text": "Cancel", "callback_data": "/positions"},
                ]
            ]
        }

    def _risk_menu_keyboard(self, *, confirm_flatten: bool = False) -> dict[str, Any]:
        if confirm_flatten:
            return {
                "inline_keyboard": [
                    [
                        {"text": "🚨 CONFIRM FLATTEN ALL", "callback_data": "/flatten CONFIRM"},
                        {"text": "Cancel", "callback_data": "/riskmenu"},
                    ]
                ]
            }
        alerter = getattr(self._runner, "_alerter", None)
        cur_mode = str(getattr(alerter, "alert_mode", "all")).upper()
        next_mode = {"ALL": "fills", "FILLS": "critical", "CRITICAL": "all"}.get(cur_mode, "all")
        paused = getattr(self._runner, "entries_paused", False)
        toggle_btn = (
            {"text": "▶ Resume Entries", "callback_data": "/resume"}
            if paused
            else {"text": "⏸ Pause Entries", "callback_data": "/pause"}
        )
        return {
            "inline_keyboard": [
                [
                    toggle_btn,
                    {"text": f"🔔 Alerts: {cur_mode}", "callback_data": f"/alerts {next_mode}"},
                ],
                [
                    {"text": "🚨 Emergency Flatten All", "callback_data": "/askflatten"},
                ],
                [
                    {"text": "⬅ Back to Cockpit", "callback_data": "/status"},
                ],
            ]
        }

    def _back_keyboard(self, refresh_cmd: str) -> dict[str, Any]:
        return {
            "inline_keyboard": [
                [
                    {"text": "🔄 Refresh", "callback_data": refresh_cmd},
                    {"text": "⬅ Cockpit", "callback_data": "/status"},
                ]
            ]
        }

    def _markup_for_command(self, raw_cmd: str) -> dict[str, Any] | None:
        parts = raw_cmd.strip().split()
        head = parts[0].split("@")[0].lower() if parts else ""
        arg = parts[1].upper() if len(parts) > 1 else ""

        if head in {"/status", "/start", "/help", "/pause", "/resume"}:
            return self._status_keyboard()
        if head in {"/positions", "/lockbe", "/close50", "/close"}:
            return self._positions_keyboard()
        if head == "/askclose" and arg:
            return self._confirm_close_keyboard(arg)
        if head in {"/riskmenu", "/alerts"}:
            return self._risk_menu_keyboard(confirm_flatten=False)
        if head == "/askflatten":
            return self._risk_menu_keyboard(confirm_flatten=True)
        if head == "/radar":
            return self._back_keyboard("/radar")
        if head == "/scorecard":
            return self._back_keyboard("/scorecard")
        if head == "/shadow":
            return self._back_keyboard("/shadow")
        if head == "/flatten":
            return self._status_keyboard() if arg == "CONFIRM" else self._risk_menu_keyboard(confirm_flatten=True)
        return None

    async def send_reply(
        self,
        text: str,
        *,
        reply_markup: dict[str, Any] | None = None,
        parse_mode: str | None = "HTML",
    ) -> None:
        if not self.enabled:
            return
        payload: dict[str, Any] = {"chat_id": self._chat_id, "text": text}
        if parse_mode:
            payload["parse_mode"] = parse_mode
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup
        try:
            await asyncio.to_thread(
                self._post_fn,
                self._api_url("sendMessage"),
                json=payload,
                timeout=10,
            )
        except Exception as exc:
            logger.warning("Telegram reply delivery failed: %s", exc)

    async def edit_or_send_reply(
        self,
        text: str,
        *,
        message_id: int | None,
        reply_markup: dict[str, Any] | None = None,
        parse_mode: str | None = "HTML",
    ) -> None:
        """Edit an existing interactive card in-place when ``message_id`` is available; otherwise send new."""
        if not self.enabled:
            return
        if message_id is None:
            await self.send_reply(text, reply_markup=reply_markup, parse_mode=parse_mode)
            return

        payload: dict[str, Any] = {
            "chat_id": self._chat_id,
            "message_id": message_id,
            "text": text,
        }
        if parse_mode:
            payload["parse_mode"] = parse_mode
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup

        try:
            resp = await asyncio.to_thread(
                self._post_fn,
                self._api_url("editMessageText"),
                json=payload,
                timeout=10,
            )
            data = resp.json() if hasattr(resp, "json") else resp
            if isinstance(data, dict) and not data.get("ok", True):
                desc = str(data.get("description") or "").lower()
                if "message is not modified" in desc:
                    return
                if "message can't be edited" in desc or "message to edit not found" in desc:
                    await self.send_reply(text, reply_markup=reply_markup, parse_mode=parse_mode)
        except Exception as exc:
            logger.debug("Telegram editMessageText fallback (%s)", exc)
            await self.send_reply(text, reply_markup=reply_markup, parse_mode=parse_mode)

    async def send_photo(self, png_bytes: bytes, *, caption: str = "") -> bool:
        """Send an in-memory PNG chart via Telegram ``sendPhoto``."""
        if not self.enabled:
            return False
        data_fields: dict[str, Any] = {"chat_id": self._chat_id}
        if caption:
            data_fields["caption"] = caption
        try:
            await asyncio.to_thread(
                self._post_fn,
                self._api_url("sendPhoto"),
                data=data_fields,
                files={"photo": ("equity_24h.png", png_bytes, "image/png")},
                timeout=15,
            )
            return True
        except TypeError:
            # Fallback if a custom mock post_fn only accepts (url, json=..., timeout=...)
            await self.send_reply(caption or "24h Equity Chart generated.", reply_markup=self._status_keyboard())
            return True
        except Exception as exc:
            logger.warning("Telegram sendPhoto failed: %s", exc)
            return False

    async def _register_commands(self) -> None:
        try:
            await asyncio.to_thread(
                self._post_fn,
                self._api_url("setMyCommands"),
                json={"commands": _BOT_COMMANDS},
                timeout=10,
            )
        except Exception as exc:
            logger.debug("Telegram setMyCommands skipped: %s", exc)

    async def start(self) -> None:
        if not self.enabled or self._running:
            return
        self._running = True
        await self._register_commands()
        self._task = asyncio.create_task(self._poll_loop(), name="telegram_control_loop")
        logger.info("TelegramController started (chat_id=%s)", self._chat_id)
        status_card = await self._cmd_status()
        await self.send_reply(
            f"<b>Algo-Engine Cockpit Online</b>\n\n{status_card}",
            reply_markup=self._status_keyboard(),
        )

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _poll_loop(self) -> None:
        backoff = 2.0
        while self._running:
            try:
                resp = await asyncio.to_thread(
                    self._get_fn,
                    self._api_url("getUpdates"),
                    params={"offset": self._offset, "timeout": self._poll_timeout},
                    timeout=self._poll_timeout + 5,
                )
                payload = resp.json() if hasattr(resp, "json") else resp
                if isinstance(payload, dict) and payload.get("ok"):
                    backoff = 2.0
                    for upd in payload.get("result") or []:
                        upd_id = int(upd.get("update_id", 0))
                        if upd_id >= self._offset:
                            self._offset = upd_id + 1
                        await self.handle_update(upd)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.debug("Telegram poll error (%s); retrying in %.1fs", exc, backoff)
                await asyncio.sleep(backoff)
                backoff = min(30.0, backoff * 2.0)

    async def handle_update(self, update: dict[str, Any]) -> str | None:
        """Validate sender chat_id and dispatch a Telegram message or inline button tap."""
        cb = update.get("callback_query")
        if isinstance(cb, dict):
            cb_msg = cb.get("message") or {}
            sender_chat_id = str((cb_msg.get("chat") or {}).get("id", "")).strip()
            if sender_chat_id != self._chat_id:
                logger.warning("Ignored unauthorized Telegram button tap from chat_id=%s", sender_chat_id)
                return None
            cb_id = str(cb.get("id") or "")
            if cb_id:
                try:
                    await asyncio.to_thread(
                        self._post_fn,
                        self._api_url("answerCallbackQuery"),
                        json={"callback_query_id": cb_id},
                        timeout=5,
                    )
                except Exception:
                    pass
            data_cmd = str(cb.get("data") or "").strip()
            if not data_cmd.startswith("/"):
                return None

            if data_cmd.split()[0].lower() == "/chart":
                return await self._deliver_chart()

            msg_id_raw = cb_msg.get("message_id")
            msg_id = int(msg_id_raw) if msg_id_raw is not None else None
            reply = await self.handle_command(data_cmd)
            if reply:
                await self.edit_or_send_reply(
                    reply,
                    message_id=msg_id,
                    reply_markup=self._markup_for_command(data_cmd),
                )
            return reply

        msg = update.get("message") or update.get("edited_message")
        if not isinstance(msg, dict):
            return None
        chat = msg.get("chat") or {}
        sender_chat_id = str(chat.get("id", "")).strip()
        if sender_chat_id != self._chat_id:
            logger.warning("Ignored unauthorized Telegram command from chat_id=%s", sender_chat_id)
            return None

        text = str(msg.get("text") or "").strip()
        if not text.startswith("/"):
            return None

        cmd_head = text.split()[0].split("@")[0].lower()
        if cmd_head == "/chart":
            return await self._deliver_chart()

        reply = await self.handle_command(text)
        if reply:
            await self.send_reply(reply, reply_markup=self._markup_for_command(text))
        return reply

    async def handle_command(self, raw_text: str) -> str:
        """Execute an authorized command string and return the formatted HTML reply."""
        parts = raw_text.strip().split()
        cmd = parts[0].split("@")[0].lower()
        arg = parts[1].upper() if len(parts) > 1 else ""

        if cmd in {"/help", "/start"}:
            return (
                "<b>Algo-Engine Remote Cockpit</b>\n"
                "<code>/status</code> — Equity, UPL, Risk, Regime &amp; L2\n"
                "<code>/positions</code> — Open trades + Lock BE / 50% / Close\n"
                "<code>/radar</code> — Top watchlist L2 OBI &amp; Toxicity radar\n"
                "<code>/chart</code> — 24h Equity &amp; Drawdown PNG chart\n"
                "<code>/scorecard</code> — Closed-trade Win/Loss &amp; PnL\n"
                "<code>/alerts [all|fills|critical]</code> — Push verbosity\n"
                "<code>/lockbe &lt;SYM&gt;</code> — Lock breakeven SL on winner\n"
                "<code>/close50 &lt;SYM&gt;</code> — Close 50% of position\n"
                "<code>/close &lt;SYM&gt;</code> — Close 100% of position\n"
                "<code>/pause</code> / <code>/resume</code> — Toggle new entries\n"
                "<code>/flatten CONFIRM</code> — Emergency close all"
            )

        if cmd == "/status":
            return await self._cmd_status()

        if cmd == "/positions":
            return self._cmd_positions()

        if cmd == "/radar":
            return self._cmd_radar()

        if cmd == "/scorecard":
            return await self._cmd_scorecard()

        if cmd == "/shadow":
            return self._cmd_shadow()

        if cmd == "/riskmenu":
            return self._cmd_risk_menu()

        if cmd == "/alerts":
            return self._cmd_alerts(arg)

        if cmd == "/askclose":
            return f"<b>Confirm Close {html.escape(arg)}?</b>\nTap below to market-close 100% of {html.escape(arg)}."

        if cmd == "/askflatten":
            return (
                "<b>⚠ EMERGENCY FLATTEN CONFIRMATION</b>\n"
                "This cancels all working orders and market-closes EVERY open position, then pauses entries."
            )

        if cmd == "/lockbe":
            if not arg:
                return "Usage: <code>/lockbe &lt;SYMBOL&gt;</code> (e.g. <code>/lockbe TIA</code>)"
            return await self._cmd_lock_breakeven(arg)

        if cmd == "/close50":
            if not arg:
                return "Usage: <code>/close50 &lt;SYMBOL&gt;</code> (e.g. <code>/close50 TIA</code>)"
            return await self._cmd_close_symbol(arg, fraction=0.5)

        if cmd == "/close":
            if not arg:
                return "Usage: <code>/close &lt;SYMBOL&gt;</code> (e.g. <code>/close TIA</code>)"
            return await self._cmd_close_symbol(arg, fraction=1.0)

        if cmd == "/pause":
            self._runner.pause_entries()
            return "<b>⏸ PAUSED:</b> New entries are paused. Exits, trailing SLs, and kill switch remain active."

        if cmd == "/resume":
            self._runner.resume_entries()
            return "<b>▶ RESUMED:</b> New entries are active again."

        if cmd == "/flatten":
            if arg != "CONFIRM":
                return (
                    "<b>⚠ WARNING:</b> This will cancel all open orders and market-close EVERY open position.\n"
                    "Reply with: <code>/flatten CONFIRM</code>"
                )
            return await self._cmd_flatten()

        return f"Unknown command: <code>{html.escape(cmd)}</code>. Send /help for available commands."

    def _load_24h_equities(self) -> list[float]:
        db_obj = getattr(self._runner, "_db", None)
        db_path = getattr(db_obj, "db_path", None) or getattr(self._runner._settings, "execution_sqlite_path", None)
        if db_path is None or not Path(db_path).exists():
            eq = sum(self._runner._broker_equities.values()) if self._runner._broker_equities else 0.0
            return [eq] if eq > 0 else []
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat()
        try:
            conn = sqlite3.connect(str(db_path))
            try:
                rows = conn.execute(
                    "SELECT equity FROM heartbeats WHERE timestamp >= ? AND equity > 0 ORDER BY id ASC",
                    (cutoff,),
                ).fetchall()
                vals = [float(r[0]) for r in rows]
                if not vals and self._runner._broker_equities:
                    vals = [sum(self._runner._broker_equities.values())]
                return vals
            finally:
                conn.close()
        except Exception:
            return []

    async def _deliver_chart(self) -> str:
        series = await asyncio.to_thread(self._load_24h_equities)
        png_bytes = await asyncio.to_thread(render_equity_chart_png, series)
        cur = series[-1] if series else 0.0
        peak = max(series) if series else 0.0
        dd = max(((peak - v) / peak * 100.0) for v in series) if peak > 0 and series else 0.0
        caption = f"ALGO-ENGINE 24h Equity: ${cur:,.2f} | Peak: ${peak:,.2f} | MaxDD: {dd:.2f}%"
        await self.send_photo(png_bytes, caption=caption)
        return caption

    def _cmd_risk_menu(self) -> str:
        r = self._runner
        alerter = getattr(r, "_alerter", None)
        amode = str(getattr(alerter, "alert_mode", "all")).upper()
        paused = getattr(r, "entries_paused", False)
        dd_pct = r._risk.current_peak_drawdown * 100.0
        return (
            "<b>🛡 Algo-Engine Risk &amp; Alert Controls</b>\n"
            f"Entries: <b>{'PAUSED' if paused else 'ACTIVE'}</b> | Alert Mode: <b>{amode}</b>\n"
            f"Peak Drawdown: <code>{dd_pct:.2f}%</code> (Soft Throttle @ <code>{r._settings.risk_soft_drawdown_throttle_pct * 100:.0f}%</code>)\n"
            f"Daily Kill-Switch Limit: <code>{r._settings.risk_max_daily_drawdown_pct * 100:.0f}%</code>\n"
            "<i>Note: Routine TRAILING_SL ratchets are always delivered silently.</i>"
        )

    def _cmd_alerts(self, raw_mode: str) -> str:
        alerter = getattr(self._runner, "_alerter", None)
        if alerter is None or not hasattr(alerter, "set_alert_mode"):
            return "Alert mode configuration unavailable."
        if not raw_mode:
            return (
                f"Current alert mode: <b>{alerter.alert_mode.upper()}</b>\n"
                "Modes: <code>/alerts all</code> | <code>/alerts fills</code> | <code>/alerts critical</code>"
            )
        try:
            new_mode = alerter.set_alert_mode(raw_mode)
            desc = {
                "all": "Entries, Closed Receipts, Digest, Critical + silent Trailing SL updates.",
                "fills": "Entries, Closed Receipts, Daily Digest & Critical alerts only (no SL ratchets).",
                "critical": "Kill-Switch, Disconnect & State Drift alerts only.",
            }[new_mode]
            return f"<b>🔔 Alert Mode → {new_mode.upper()}</b>\n{html.escape(desc)}"
        except ValueError as exc:
            return html.escape(str(exc))

    async def _cmd_status(self) -> str:
        r = self._runner
        total_eq = sum(r._broker_equities.values()) if r._broker_equities else 0.0
        positions = [p for p in r.positions.values() if not p.is_flat]
        total_upl = sum(p.unrealized_pnl for p in positions)
        total_notional = sum(p.notional_value for p in positions)
        lev = (total_notional / total_eq) if total_eq > 0 else 0.0
        longs = sum(1 for p in positions if p.quantity > 0)
        shorts = sum(1 for p in positions if p.quantity < 0)
        inflight_cnt = len(getattr(r, "_inflight_orders", {}))

        live_l2 = 0
        stale_l2 = 0
        obis: list[float] = []
        toxs: list[float] = []
        for e in r._entries:
            sm = r._streams.get(e.broker)
            if sm is None:
                continue
            micro = sm.get_microstructure(e.instrument.symbol)
            if micro is not None:
                if micro.is_feed_stale:
                    stale_l2 += 1
                else:
                    live_l2 += 1
                obis.append(micro.obi)
                toxs.append(micro.toxicity_score)

        avg_obi = (sum(obis) / len(obis)) if obis else 0.0
        avg_tox = (sum(toxs) / len(toxs)) if toxs else 0.0
        mode = "LIVE" if r._settings.is_live else "PAPER"
        state_tag = "PAUSED" if getattr(r, "entries_paused", False) else "RUNNING"
        risk_tag = (
            f"THROTTLED ({r._risk.current_risk_scale * 100:.0f}%)"
            if r._risk.throttle_active
            else "FULL (100%)"
        )
        if r._risk.kill_switch_active:
            risk_tag = f"KILL_SWITCH ({html.escape(r._risk.kill_switch_reason)})"

        dd = r._risk.current_peak_drawdown
        ks_lim = max(r._settings.risk_max_daily_drawdown_pct, 1e-6)
        ks_bar = _progress_bar(dd / ks_lim, width=10)

        strat = getattr(r, "_strategy", None)
        meta_line = ""
        if hasattr(strat, "signals_evaluated"):
            ev = int(getattr(strat, "signals_evaluated", 0))
            fl = int(getattr(strat, "signals_filtered", 0))
            meta_line = f"\nMeta Filter: <code>{fl}/{ev}</code> chop signals blocked"

        alerter = getattr(r, "_alerter", None)
        amode = str(getattr(alerter, "alert_mode", "all")).upper()
        brd = getattr(r, "_market_breadth", None)
        dvol_client = getattr(r, "_dvol_client", None)
        dvol_snap = dvol_client.latest if dvol_client is not None else None
        intel_parts: list[str] = []
        if brd is not None and brd.total_pairs > 0:
            intel_parts.append(f"Breadth: <code>{brd.regime} ({brd.bull_count}B/{brd.bear_count}S)</code>")
        if dvol_snap is not None:
            intel_parts.append(f"BTC DVOL: <code>{dvol_snap.dvol_now:.1f} ({dvol_snap.regime})</code>")
        intel_line = ("\n" + " | ".join(intel_parts)) if intel_parts else ""

        return (
            f"<b>ALGO-ENGINE [{mode} | {state_tag}]</b>\n"
            f"Equity: <b>${total_eq:,.2f}</b> | Open UPL: <b>${total_upl:+.2f}</b>\n"
            f"Positions: <code>{len(positions)}/{r._settings.risk_max_open_positions}</code> "
            f"(<code>{longs}L/{shorts}S</code>) | In-Flight: <code>{inflight_cnt}</code> | Lev: <code>{lev:.2f}x</code>\n"
            f"Kill Switch: <code>[{ks_bar}] {dd * 100:.1f}%/{ks_lim * 100:.0f}%</code>\n"
            f"Risk: <code>{risk_tag}</code> | Alerts: <code>{amode}</code>\n"
            f"L2 Feed: <code>{live_l2}/{len(r._entries)} LIVE</code> (stale={stale_l2} | OBI {avg_obi:+.2f} | Tox {avg_tox:.2f})"
            f"{intel_line}"
            f"{meta_line}\n"
            f"<i>UTC: {utc_now().strftime('%Y-%m-%d %H:%M:%S')}</i>"
        )

    def _cmd_positions(self) -> str:
        positions = [p for p in self._runner.positions.values() if not p.is_flat]
        if not positions:
            return "<b>Open Positions (0):</b>\nNo open positions."
        total_eq = sum(self._runner._broker_equities.values()) if self._runner._broker_equities else 0.0
        lines = [f"<b>Open Positions ({len(positions)}):</b>"]
        for p in sorted(positions, key=lambda x: x.unrealized_pnl, reverse=True):
            side = "LONG" if p.quantity > 0 else "SHORT"
            be_locked = bool(
                p.stop_loss
                and (
                    (p.quantity > 0 and p.stop_loss >= p.avg_entry_price)
                    or (p.quantity < 0 and p.stop_loss <= p.avg_entry_price)
                )
            )
            sl_str = f"{p.stop_loss:.5g}{' (BE✓)' if be_locked else ''}" if p.stop_loss else "NONE!"
            liq_str = f"{p.liq_price:.5g}" if p.liq_price else "-"
            eq_share = f" ({p.notional_value / total_eq * 100:.0f}% Eq)" if total_eq > 0 else ""
            lines.append(
                f"• <b>{html.escape(p.instrument.symbol)} {side} {abs(p.quantity):.4g}</b>{eq_share}\n"
                f"  <code>Entry {p.avg_entry_price:.5g} → Mark {p.market_price:.5g} | "
                f"SL {sl_str} | Liq {liq_str}</code> | UPL <b>${p.unrealized_pnl:+.2f}</b>"
            )
        return "\n".join(lines)

    def _cmd_radar(self) -> str:
        r = self._runner
        rows: list[tuple[int, float, str, str, float, str, float, float]] = []
        notes = getattr(r, "_last_symbol_note", {})
        prio_map = {
            "IN_LONG": 0,
            "IN_SHORT": 0,
            "READY_LONG": 1,
            "READY_SHORT": 1,
            "WAIT_LONG": 2,
            "WAIT_SHORT": 2,
            "MID_TREND": 3,
            "CHOP": 4,
        }
        for e in r._entries:
            sym = e.instrument.symbol
            sm = r._streams.get(e.broker)
            if sm is None:
                continue
            micro = sm.get_microstructure(sym)
            book = sm.get_orderbook(sym)
            live_px = book.mid_price if (book is not None and book.mid_price > 0) else None
            pos_obj = r.positions.get(sym)
            pos_qty = pos_obj.quantity if (pos_obj is not None and not pos_obj.is_flat) else 0.0
            df1 = sm.get_dataframe(e.instrument, e.timeframe)
            df4 = sm.get_dataframe(e.instrument, "4h") if e.timeframe != "4h" else None
            scan = compute_pair_scanner_snapshot(df1, df4, live_price=live_px, in_position_qty=pos_qty) or {}

            st = str(scan.get("scan_state") or "-")
            htf_lbl = f"{scan.get('htf_trend', '-')[:1]}{int(round(float(scan.get('htf_adx', 0.0))))}" if scan else "-"
            flip = float(scan.get("flip_pct", 99.9))
            obi = micro.obi if micro is not None else 0.0
            tox = micro.toxicity_score if micro is not None else 0.0
            if micro is not None and micro.is_feed_stale:
                st = "STALE"
            elif notes.get(sym) and st in {"MID_TREND", "CHOP", "-"}:
                st = str(notes[sym])[:10]
            rows.append((prio_map.get(st, 5), flip, sym.replace("USDT", ""), htf_lbl, flip, st, obi, tox))

        if not rows:
            return "<b>📡 Watchlist Scanner &amp; L2 Radar</b>\nWaiting for bar &amp; L2 streams..."

        rows.sort(key=lambda x: (x[0], x[1]))
        cocked = sum(1 for r_it in rows if r_it[5] in {"READY_LONG", "READY_SHORT", "WAIT_LONG", "WAIT_SHORT"})
        chop = sum(1 for r_it in rows if r_it[5] == "CHOP")
        table_lines = ["SYM      4H   FLIP%  STATE        OBI   TOX", "-------------------------------------------"]
        for _, _, sym, htf_lbl, flip, st, obi, tox in rows[:12]:
            fl_s = f"{flip:>4.1f}%" if flip < 99.0 else "   - "
            st_short = (
                st.replace("READY_LONG", "⚡RDY LONG")
                .replace("READY_SHORT", "⚡RDY SHRT")
                .replace("WAIT_LONG", "WAIT LONG")
                .replace("WAIT_SHORT", "WAIT SHRT")
            )[:10]
            table_lines.append(f"{sym:<8} {htf_lbl:<4} {fl_s}  {st_short:<10} {obi:>+5.2f}  {tox:>4.2f}")
        body = html.escape("\n".join(table_lines))
        return (
            f"<b>📡 Scanner &amp; L2 Radar ({cocked} Cocked • {chop} Chop / {len(r._entries)} Pairs)</b>\n"
            f"<pre>{body}</pre>"
        )

    def _cmd_shadow(self) -> str:
        arena = getattr(self._runner, "_shadow_arena", None)
        decay = getattr(self._runner, "_alpha_decay", None)
        lines = ["<b>🧪 Live Shadow Arena &amp; CUSUM Decay</b>"]
        if arena is not None:
            lb = arena.leaderboard()
            if lb:
                tbl = ["CHALLENGER         RET%    DD%    PF  TRD", "-----------------------------------------"]
                for r in lb:
                    sid = str(r["strategy_id"])[:16]
                    tbl.append(
                        f"{sid:<16} {r['return_pct']:>+6.2f}% {r['max_dd_pct']:>5.1f}% {r['profit_factor']:>5.2f} {r['trades']:>4d}"
                    )
                lines.append(f"<pre>{html.escape(chr(10).join(tbl))}</pre>")
            else:
                lines.append("No shadow challengers configured.")
        if decay is not None:
            dec = decay.decaying_symbols()
            if dec:
                lines.append(f"⚠ <b>CUSUM Throttled (25% size):</b> <code>{html.escape(', '.join(dec))}</code>")
            else:
                lines.append("CUSUM Alpha-Decay: <code>ALL PAIRS HEALTHY (100%)</code>")
        return "\n".join(lines)

    async def _cmd_scorecard(self) -> str:
        bybit = self._runner._brokers.get("bybit")
        if bybit is None or not hasattr(bybit, "_ensure_http"):
            return "Scorecard unavailable (no Bybit broker attached)."
        try:
            http = bybit._ensure_http()
            if not hasattr(http, "get_closed_pnl"):
                return "Scorecard unavailable on this broker client."
            resp = await asyncio.to_thread(http.get_closed_pnl, category="linear", limit=50)
            rows = resp.get("result", {}).get("list", []) or []
            if not rows:
                return "<b>Closed Scorecard:</b> No closed trades yet."
            pnls = [float(r.get("closedPnl") or 0.0) for r in rows]
            wins_list = [x for x in pnls if x > 0]
            loss_list = [x for x in pnls if x <= 0]
            wins = len(wins_list)
            losses = len(loss_list)
            wr = wins / len(pnls) * 100.0
            gross_w = sum(wins_list)
            gross_l = abs(sum(loss_list))
            pf_str = f"{gross_w / gross_l:.2f}" if gross_l > 1e-9 else "∞"
            recent_lines: list[str] = []
            for item in rows[:5]:
                sym = str(item.get("symbol") or "").replace("USDT", "")
                cpnl = float(item.get("closedPnl") or 0.0)
                recent_lines.append(f"  • {html.escape(sym)}: <code>${cpnl:+.2f}</code>")
            recent_block = ("\n<b>Recent Closes:</b>\n" + "\n".join(recent_lines)) if recent_lines else ""
            return (
                f"<b>🏆 Closed Scorecard (Last {len(pnls)} trades)</b>\n"
                f"Realized PnL: <b>${sum(pnls):+.2f}</b> | PF: <code>{pf_str}</code>\n"
                f"Record: <code>{wins}W / {losses}L</code> (<code>{wr:.0f}% Win</code>)\n"
                f"Best: <code>${max(pnls):+.2f}</code> | Worst: <code>${min(pnls):+.2f}</code>"
                f"{recent_block}"
            )
        except Exception as exc:
            return f"Failed to fetch scorecard: {html.escape(str(exc))}"

    async def _cmd_lock_breakeven(self, raw_sym: str) -> str:
        sym = raw_sym.upper()
        positions = self._runner.positions
        pos: Position | None = positions.get(sym) or positions.get(f"{sym}USDT")
        if pos is None or pos.is_flat:
            return f"No open position found for <code>{html.escape(sym)}</code>."

        target_sym = pos.instrument.symbol
        entry_cfg = self._runner._symbol_to_entry.get(target_sym)
        brk_name = entry_cfg.broker if entry_cfg is not None else next(iter(self._runner._brokers.keys()))
        brk = self._runner._brokers[brk_name]
        if not hasattr(brk, "modify_position_sl"):
            return f"Server-side SL modification not supported on {html.escape(brk_name)}."

        # Refresh live mark price from L2 orderbook if available
        sm = self._runner._streams.get(brk_name)
        book = sm.get_orderbook(target_sym) if sm is not None else None
        mark = book.mid_price if (book is not None and book.mid_price > 0) else pos.market_price
        fee_buf = 0.0012  # 12 bps covers round-trip fees + slight profit

        if pos.quantity > 0:
            be_px = pos.instrument.round_price(pos.avg_entry_price * (1.0 + fee_buf))
            if mark <= be_px:
                return (
                    f"Cannot lock BE on LONG <b>{html.escape(target_sym)}</b> yet: "
                    f"mark <code>{mark:.5g}</code> &lt;= breakeven+fee <code>{be_px:.5g}</code>."
                )
            if pos.stop_loss is not None and pos.stop_loss >= be_px:
                return f"<b>{html.escape(target_sym)}</b> SL <code>{pos.stop_loss:.5g}</code> is already at or above breakeven!"
        else:
            be_px = pos.instrument.round_price(pos.avg_entry_price * (1.0 - fee_buf))
            if mark >= be_px:
                return (
                    f"Cannot lock BE on SHORT <b>{html.escape(target_sym)}</b> yet: "
                    f"mark <code>{mark:.5g}</code> &gt;= breakeven-fee <code>{be_px:.5g}</code>."
                )
            if pos.stop_loss is not None and pos.stop_loss > 0 and pos.stop_loss <= be_px:
                return f"<b>{html.escape(target_sym)}</b> SL <code>{pos.stop_loss:.5g}</code> is already at or below breakeven!"

        ok = await brk.modify_position_sl(pos.instrument, be_px)
        if not ok:
            return f"Exchange rejected breakeven SL <code>{be_px:.5g}</code> on <b>{html.escape(target_sym)}</b>."
        pos.stop_loss = be_px
        return f"<b>🔒 LOCKED BREAKEVEN {html.escape(target_sym)}:</b> Server-side SL → <code>{be_px:.5g}</code>"

    async def _cmd_close_symbol(self, raw_sym: str, *, fraction: float = 1.0) -> str:
        sym = raw_sym.upper()
        positions = self._runner.positions
        pos = positions.get(sym) or positions.get(f"{sym}USDT")
        if pos is None or pos.is_flat:
            return f"No open position found for <code>{html.escape(sym)}</code>."

        target_sym = pos.instrument.symbol
        entry = self._runner._symbol_to_entry.get(target_sym)
        brk_name = entry.broker if entry is not None else next(iter(self._runner._brokers.keys()))
        brk = self._runner._brokers[brk_name]

        if fraction >= 0.999:
            flatten_orders = RiskManager.build_flatten_orders([pos])
            if not flatten_orders:
                return f"Could not build close order for {html.escape(target_sym)} (qty below step)."
            order = flatten_orders[0].model_copy(
                update={"metadata": {**flatten_orders[0].metadata, "reason": "telegram_close", "urgent_exit": True}}
            )
            label = "CLOSED"
        else:
            part_qty = pos.instrument.round_qty(abs(pos.quantity) * fraction)
            if part_qty < pos.instrument.effective_min_qty:
                return (
                    f"Cannot partial-close {fraction * 100:.0f}% of <b>{html.escape(target_sym)}</b>: "
                    f"qty <code>{part_qty}</code> &lt; min lot <code>{pos.instrument.effective_min_qty}</code>."
                )
            side = Side.SELL if pos.quantity > 0 else Side.BUY
            from core.models import OrderRequest

            order = OrderRequest(
                instrument=pos.instrument,
                side=side,
                order_type=OrderType.MARKET,
                quantity=part_qty,
                reduce_only=True,
                strategy_id="telegram_partial_close",
                metadata={"reason": "telegram_close_50", "urgent_exit": True},
            )
            label = f"PARTIAL CLOSED ({fraction * 100:.0f}%)"

        res = await brk.place_order(order)
        await self._runner.reconcile_once()
        return (
            f"<b>{label} {html.escape(target_sym)}:</b> {res.side.value} <code>{res.quantity}</code> "
            f"(status={res.status.value}, fill_px=<code>{res.avg_fill_price or 'MKT'}</code>)"
        )

    async def _cmd_flatten(self) -> str:
        self._runner.pause_entries()
        total_cancelled = 0
        total_closed = 0
        for name, brk in self._runner._brokers.items():
            try:
                if hasattr(brk, "cancel_all_orders"):
                    try:
                        total_cancelled += await brk.cancel_all_orders(None, include_stop_orders=True)
                    except TypeError:
                        total_cancelled += await brk.cancel_all_orders(None)
                positions = await brk.get_positions()
                flatten_orders = RiskManager.build_flatten_orders(positions)
                for order in flatten_orders:
                    order = order.model_copy(
                        update={"metadata": {**order.metadata, "reason": "panic_flatten", "urgent_exit": True}}
                    )
                    res = await brk.place_order(order)
                    if res.filled_qty > 0 or res.status.value in {"FILLED", "SUBMITTED"}:
                        total_closed += 1
            except Exception as exc:
                logger.exception("Telegram /flatten error on broker %s: %s", name, exc)
        await self._runner.reconcile_once()
        return (
            "<b>🚨 FLATTEN COMPLETE (entries PAUSED).</b>\n"
            f"Cancelled orders: <code>{total_cancelled}</code> | Flatten orders submitted: <code>{total_closed}</code>\n"
            "Send <code>/resume</code> when ready to trade again."
        )
