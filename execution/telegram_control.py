"""Interactive Telegram remote control bot for Algo-Engine (Operation Freedom).

Supports mobile commands & one-tap inline buttons over Telegram Bot API long-polling
(no open ports or webhooks required):
- ``/status``          — Equity, open UPL, position count, risk throttle, regime & L2 feed health (+ inline buttons)
- ``/positions``       — Detailed list of open positions with SL distance, Liq Px, and UPL
- ``/scorecard``       — Exchange-authoritative closed-trade Win/Loss, Realized PnL & Best/Worst trade
- ``/close <SYMBOL>``  — Surgically market-close a single open position (e.g. ``/close TIA``)
- ``/pause``           — Pause new entries (exits, trailing SLs & kill switch remain active)
- ``/resume``          — Resume new entries
- ``/flatten CONFIRM`` — Emergency cancel-all & market-flatten all open positions
- ``/help``            — Show command reference

Security invariant:
- Loads ``TELEGRAM_BOT_TOKEN`` and ``TELEGRAM_CHAT_ID`` exclusively from ``Settings``.
- Strictly rejects any message or button tap whose ``chat.id`` does not match ``TELEGRAM_CHAT_ID``.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

import requests

from config.settings import Settings
from core.models import utc_now
from risk.manager import RiskManager

logger = logging.getLogger(__name__)

_BOT_COMMANDS: list[dict[str, str]] = [
    {"command": "status", "description": "Live equity, UPL, risk, regime & L2 feed"},
    {"command": "positions", "description": "Open positions with SL, Liq & PnL"},
    {"command": "scorecard", "description": "Closed-trade Win/Loss & realized PnL"},
    {"command": "close", "description": "Close one position (e.g. /close TIA)"},
    {"command": "pause", "description": "Pause new entries (keep exits & SLs active)"},
    {"command": "resume", "description": "Resume new entries"},
    {"command": "flatten", "description": "Emergency flatten all (/flatten CONFIRM)"},
    {"command": "help", "description": "Show command reference"},
]


class TelegramController:
    """Async Telegram long-polling remote controller bound to a ``LiveRunner`` instance."""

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
            {"text": "Resume Entries", "callback_data": "/resume"}
            if paused
            else {"text": "Pause Entries", "callback_data": "/pause"}
        )
        return {
            "inline_keyboard": [
                [
                    {"text": "Refresh", "callback_data": "/status"},
                    {"text": "Positions", "callback_data": "/positions"},
                    {"text": "Scorecard", "callback_data": "/scorecard"},
                ],
                [toggle_btn],
            ]
        }

    async def send_reply(self, text: str, *, reply_markup: dict[str, Any] | None = None) -> None:
        if not self.enabled:
            return
        payload: dict[str, Any] = {"chat_id": self._chat_id, "text": text}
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
        await self.send_reply(
            "Algo-Engine online. Tap a button below or type / for commands.",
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
            reply = await self.handle_command(data_cmd)
            if reply:
                markup = self._status_keyboard() if data_cmd.startswith(("/status", "/pause", "/resume")) else None
                await self.send_reply(reply, reply_markup=markup)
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

        reply = await self.handle_command(text)
        if reply:
            cmd_head = text.split()[0].split("@")[0].lower()
            markup = self._status_keyboard() if cmd_head in {"/status", "/start", "/pause", "/resume"} else None
            await self.send_reply(reply, reply_markup=markup)
        return reply

    async def handle_command(self, raw_text: str) -> str:
        """Execute an authorized command string and return the formatted reply."""
        parts = raw_text.strip().split()
        cmd = parts[0].split("@")[0].lower()
        arg = parts[1].upper() if len(parts) > 1 else ""

        if cmd in {"/help", "/start"}:
            return (
                "Algo-Engine Remote Controls:\n"
                "/status — Equity, UPL, Risk, Regime & L2 Health\n"
                "/positions — Open positions with SL, Liq & PnL\n"
                "/scorecard — Closed-trade Win/Loss & realized PnL\n"
                "/close <SYM> — Close one position (e.g. /close TIA)\n"
                "/pause — Pause new entries (exits & SLs stay active)\n"
                "/resume — Resume new entries\n"
                "/flatten CONFIRM — Emergency cancel-all & close all positions"
            )

        if cmd == "/status":
            return await self._cmd_status()

        if cmd == "/positions":
            return self._cmd_positions()

        if cmd == "/scorecard":
            return await self._cmd_scorecard()

        if cmd == "/close":
            if not arg:
                return "Usage: /close <SYMBOL> (e.g. /close TIA or /close TIAUSDT)"
            return await self._cmd_close_symbol(arg)

        if cmd == "/pause":
            self._runner.pause_entries()
            return "PAUSED: New entries are paused. Exits, trailing SLs, and kill switch remain active."

        if cmd == "/resume":
            self._runner.resume_entries()
            return "RESUMED: New entries are active again."

        if cmd == "/flatten":
            if arg != "CONFIRM":
                return (
                    "WARNING: This will cancel all open orders and market-close EVERY open position.\n"
                    "Reply with: /flatten CONFIRM"
                )
            return await self._cmd_flatten()

        return f"Unknown command: {cmd}. Send /help for available commands."

    async def _cmd_status(self) -> str:
        r = self._runner
        total_eq = sum(r._broker_equities.values()) if r._broker_equities else 0.0
        positions = [p for p in r.positions.values() if not p.is_flat]
        total_upl = sum(p.unrealized_pnl for p in positions)
        total_notional = sum(p.notional_value for p in positions)
        lev = (total_notional / total_eq) if total_eq > 0 else 0.0
        longs = sum(1 for p in positions if p.quantity > 0)
        shorts = sum(1 for p in positions if p.quantity < 0)

        live_l2 = 0
        stale_l2 = 0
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

        mode = "LIVE" if r._settings.is_live else "PAPER"
        state_tag = "PAUSED" if getattr(r, "entries_paused", False) else "RUNNING"
        risk_tag = (
            f"THROTTLED ({r._risk.current_risk_scale * 100:.0f}%)"
            if r._risk.throttle_active
            else "FULL (100%)"
        )
        if r._risk.kill_switch_active:
            risk_tag = f"KILL_SWITCH ({r._risk.kill_switch_reason})"

        return (
            f"ALGO-ENGINE [{mode} | {state_tag}]\n"
            f"Equity: ${total_eq:,.2f} | Open UPL: ${total_upl:+.2f}\n"
            f"Positions: {len(positions)}/{r._settings.risk_max_open_positions} ({longs}L/{shorts}S) | Lev: {lev:.2f}x\n"
            f"Risk: {risk_tag}\n"
            f"L2 Feed: {live_l2}/{len(r._entries)} LIVE (stale={stale_l2})\n"
            f"UTC: {utc_now().strftime('%Y-%m-%d %H:%M:%S')}"
        )

    def _cmd_positions(self) -> str:
        positions = [p for p in self._runner.positions.values() if not p.is_flat]
        if not positions:
            return "No open positions."
        lines = [f"Open Positions ({len(positions)}):"]
        for p in sorted(positions, key=lambda x: x.unrealized_pnl, reverse=True):
            side = "LONG" if p.quantity > 0 else "SHORT"
            sl_str = f"{p.stop_loss:.5g}" if p.stop_loss else "NONE!"
            liq_str = f"{p.liq_price:.5g}" if p.liq_price else "-"
            lines.append(
                f"• {p.instrument.symbol} {side} {abs(p.quantity):.4g} | "
                f"Entry {p.avg_entry_price:.5g} / Mark {p.market_price:.5g} | "
                f"SL {sl_str} | Liq {liq_str} | UPL ${p.unrealized_pnl:+.2f}"
            )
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
                return "Closed Scorecard: No closed trades yet."
            pnls = [float(r.get("closedPnl") or 0.0) for r in rows]
            wins = sum(1 for x in pnls if x > 0)
            losses = len(pnls) - wins
            wr = wins / len(pnls) * 100.0
            return (
                f"Closed Scorecard (Last {len(pnls)} trades):\n"
                f"Realized PnL: ${sum(pnls):+.2f}\n"
                f"Record: {wins}W / {losses}L ({wr:.0f}% Win)\n"
                f"Best: ${max(pnls):+.2f} | Worst: ${min(pnls):+.2f}"
            )
        except Exception as exc:
            return f"Failed to fetch scorecard: {exc}"

    async def _cmd_close_symbol(self, raw_sym: str) -> str:
        sym = raw_sym.upper()
        positions = self._runner.positions
        pos = positions.get(sym) or positions.get(f"{sym}USDT")
        if pos is None or pos.is_flat:
            return f"No open position found for {sym}."

        target_sym = pos.instrument.symbol
        entry = self._runner._symbol_to_entry.get(target_sym)
        brk_name = entry.broker if entry is not None else next(iter(self._runner._brokers.keys()))
        brk = self._runner._brokers[brk_name]

        flatten_orders = RiskManager.build_flatten_orders([pos])
        if not flatten_orders:
            return f"Could not build close order for {target_sym} (qty below step)."

        order = flatten_orders[0].model_copy(
            update={"metadata": {**flatten_orders[0].metadata, "reason": "telegram_close", "urgent_exit": True}}
        )
        res = await brk.place_order(order)
        await self._runner.reconcile_once()
        return (
            f"CLOSED {target_sym}: {res.side.value} {res.quantity} "
            f"(status={res.status.value}, fill_px={res.avg_fill_price or 'MKT'})"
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
            f"FLATTEN COMPLETE (entries PAUSED).\n"
            f"Cancelled orders: {total_cancelled} | Flatten orders submitted: {total_closed}\n"
            f"Send /resume when ready to trade again."
        )
