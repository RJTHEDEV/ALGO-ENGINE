"""CLI script to print (and optionally webhook-send) a live execution telemetry digest.

Usage:
    python scripts/daily_digest.py --hours 24
    python scripts/daily_digest.py --hours 24 --send-webhook
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import Settings
from execution.runner import WebhookAlerter
from execution.telemetry import TelemetryAnalyzer


async def _run(hours: int, send_webhook: bool) -> int:
    settings = Settings()
    analyzer = TelemetryAnalyzer(settings.execution_sqlite_path)
    report = await analyzer.generate_report(window_hours=hours)
    text = report.format_text()
    print(text)

    if send_webhook:
        alerter = WebhookAlerter(settings)
        await alerter.send("DAILY_DIGEST", text)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate live performance telemetry digest from StateDB.")
    parser.add_argument("--hours", type=int, default=24, help="Lookback window in hours (default: 24).")
    parser.add_argument("--send-webhook", action="store_true", help="Send digest to configured Discord/Telegram webhook.")
    args = parser.parse_args()
    return asyncio.run(_run(args.hours, args.send_webhook))


if __name__ == "__main__":
    raise SystemExit(main())
