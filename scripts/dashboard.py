"""CLI entrypoint for the institutional Rich terminal cockpit (strictly read-only).

Data loading lives in ``ui/data_loader.py`` and Rich layout rendering lives in ``ui/cockpit.py``.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rich.console import Console
from rich.live import Live

from config.settings import Settings
from ui.cockpit import _render_dashboard, render_dashboard
from ui.data_loader import (
    _deduplicate_decisions,
    _fetch_dashboard_data,
    deduplicate_decisions,
    fetch_dashboard_data,
    silence_tui_background_loggers,
)

__all__ = [
    "_deduplicate_decisions",
    "_fetch_dashboard_data",
    "_render_dashboard",
    "deduplicate_decisions",
    "fetch_dashboard_data",
    "main",
    "render_dashboard",
]


def _poll_key_nonblocking() -> str | None:
    """Read a single keypress without blocking (Windows msvcrt + POSIX fallback)."""
    try:
        if sys.platform == "win32":
            import msvcrt

            if msvcrt.kbhit():
                return msvcrt.getwch().lower()
            return None
        import select

        if select.select([sys.stdin], [], [], 0)[0]:
            return sys.stdin.read(1).lower()
    except Exception:
        pass
    return None



def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Institutional Rich terminal cockpit for Algo-Engine.")
    parser.add_argument("--refresh", type=float, default=5.0, help="Refresh interval in seconds (default: 5).")
    parser.add_argument("--hours", type=int, default=24, help="Telemetry lookback window in hours (default: 24).")
    parser.add_argument("--db", type=Path, default=None, help="Path to SQLite StateDB.")
    parser.add_argument("--once", action="store_true", help="Render a single snapshot and exit.")
    parser.add_argument("--offline", action="store_true", help="Skip live broker polling.")
    args = parser.parse_args(argv)

    settings = Settings()
    silence_tui_background_loggers()
    db_path = args.db or settings.execution_sqlite_path
    fetch_live = (not args.offline) and (args.db is None)
    console = Console()

    if args.once:
        data = asyncio.run(
            _fetch_dashboard_data(db_path, settings, hours=args.hours, fetch_live=fetch_live)
        )
        console.print(
            _render_dashboard(
                data,
                settings,
                console_width=console.size.width,
                console_height=console.size.height,
            )
        )
        return 0

    view_mode = "1"
    try:
        with Live(console=console, refresh_per_second=2, screen=True) as live:
            last_fetch = 0.0
            data: dict[str, Any] | None = None
            while True:
                now_m = time.monotonic()
                if data is None or (now_m - last_fetch) >= args.refresh:
                    data = asyncio.run(
                        _fetch_dashboard_data(db_path, settings, hours=args.hours, fetch_live=fetch_live)
                    )
                    last_fetch = time.monotonic()
                    live.update(
                        _render_dashboard(
                            data,
                            settings,
                            console_width=console.size.width,
                            console_height=console.size.height,
                            view_mode=view_mode,
                        )
                    )

                key = _poll_key_nonblocking()
                if key == "q":
                    break
                if key in {"1", "2", "3", "4"}:
                    view_mode = key
                    if data is not None:
                        live.update(
                            _render_dashboard(
                                data,
                                settings,
                                console_width=console.size.width,
                                console_height=console.size.height,
                                view_mode=view_mode,
                            )
                        )
                elif key == "r":
                    last_fetch = 0.0

                time.sleep(0.15)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
