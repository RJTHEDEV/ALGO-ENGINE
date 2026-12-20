"""Weekly Quant Performance & Shadow Arena Digest (CLI + optional Telegram push).

Usage:
    python scripts/weekly_digest.py
    python scripts/weekly_digest.py --notify
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import Settings
from execution.runner import WebhookAlerter


def build_weekly_digest(db_path: Path, *, days: int = 7) -> str:
    """Summarize live 7-day execution health, equity delta, Shadow Arena, and market intel."""
    now = datetime.now(timezone.utc)
    cutoff = (now - timedelta(days=days)).isoformat()
    if not db_path.exists():
        return f"WEEKLY DIGEST ({days}d): StateDB not found at {db_path}."

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        eq_rows = conn.execute(
            "SELECT equity, timestamp FROM heartbeats WHERE equity > 0 AND timestamp >= ? ORDER BY id ASC",
            (cutoff,),
        ).fetchall()
        ord_stats = conn.execute(
            "SELECT status, COUNT(*) as cnt FROM orders WHERE timestamp >= ? GROUP BY status",
            (cutoff,),
        ).fetchall()
        fill_row = conn.execute(
            "SELECT COUNT(*) as cnt, COALESCE(SUM(commission), 0.0) as fees FROM fills WHERE timestamp >= ?",
            (cutoff,),
        ).fetchone()
        rej_rows = conn.execute(
            "SELECT reason, COUNT(*) as cnt FROM risk_decisions WHERE approved = 0 AND timestamp >= ? "
            "GROUP BY reason ORDER BY cnt DESC LIMIT 3",
            (cutoff,),
        ).fetchall()
        kv: dict[str, Any] = {}
        for k, raw in conn.execute(
            "SELECT key, value_json FROM bot_state WHERE key IN ('active_strategy', 'shadow_leaderboard', 'market_intel', 'alpha_decay_state')"
        ).fetchall():
            try:
                kv[str(k)] = json.loads(raw)
            except Exception:
                kv[str(k)] = raw
    finally:
        conn.close()

    eq_start = float(eq_rows[0]["equity"]) if eq_rows else 0.0
    eq_end = float(eq_rows[-1]["equity"]) if eq_rows else 0.0
    eq_chg = ((eq_end - eq_start) / eq_start * 100.0) if eq_start > 0 else 0.0
    peak = 0.0
    max_dd = 0.0
    for r in eq_rows:
        v = float(r["equity"])
        if v > peak:
            peak = v
        if peak > 0:
            max_dd = max(max_dd, (peak - v) / peak * 100.0)

    ord_map = {str(r["status"]): int(r["cnt"]) for r in ord_stats}
    lines = [
        f"WEEKLY QUANT DIGEST ({days}d ending {now.strftime('%Y-%m-%d %H:%M UTC')})",
        f"Strategy: {kv.get('active_strategy', 'multipod_st_chand')}",
        f"Equity: ${eq_start:,.2f} -> ${eq_end:,.2f} ({eq_chg:+.2f}%) | Peak: ${peak:,.2f} | MaxDD: {max_dd:.2f}%",
        f"Orders: FILLED={ord_map.get('FILLED', 0)} CANCELLED={ord_map.get('CANCELLED', 0)} REJECTED={ord_map.get('REJECTED', 0)}",
        f"Fills: {int(fill_row['cnt'])} | Total Fees: ${float(fill_row['fees']):.4f}",
    ]
    if rej_rows:
        top_rej = ", ".join(f"{str(r['reason']).split(':')[0]} (x{r['cnt']})" for r in rej_rows)
        lines.append(f"Top Blocks: {top_rej}")

    shadow = kv.get("shadow_leaderboard")
    if isinstance(shadow, list) and shadow:
        sh_txt = " | ".join(f"{r.get('strategy_id')}: {float(r.get('return_pct', 0.0)):+.1f}% ({int(r.get('trades', 0))}t)" for r in shadow[:3])
        lines.append(f"Shadow Arena: {sh_txt}")

    mi = kv.get("market_intel") if isinstance(kv.get("market_intel"), dict) else {}
    cx = mi.get("cross_exchange") if isinstance(mi.get("cross_exchange"), dict) else {}
    if cx:
        lines.append(
            f"Intel: ETH/BTC={cx.get('eth_btc_regime', '?')} | OptStress={cx.get('options_stress', False)} | "
            f"F&G={cx.get('fear_greed_value', '?')} | CB={cx.get('coinbase_premium_bps', '?')}bp"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate weekly quant performance & Shadow Arena digest.")
    parser.add_argument("--db", type=Path, default=Path("data_store/trades.db"))
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--notify", action="store_true", help="Send digest to configured Telegram/Discord webhook.")
    args = parser.parse_args()

    digest = build_weekly_digest(args.db, days=args.days)
    print(digest)
    if args.notify:
        alerter = WebhookAlerter(Settings())
        asyncio.run(alerter.send("WEEKLY_DIGEST", digest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
