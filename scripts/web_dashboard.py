"""Institutional Read-Only Web & Desktop-App Cockpit Launcher (``http://127.0.0.1:8501``).

Strictly read-only consumer of ``StateDB`` (SQLite WAL) and public market snapshots;
never submits, amends, or cancels orders and can be started/stopped independently of ``main.py``.
"""

from __future__ import annotations

import argparse
import asyncio
import shutil
import subprocess
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import get_settings
from ui.web_server import WebCockpitServer


def _open_cockpit_window(url: str, *, app_window: bool = True) -> None:
    """Open the cockpit as a frameless desktop app window in Edge/Chrome (or default browser fallback)."""
    if app_window and sys.platform == "win32":
        candidates = [
            shutil.which("msedge"),
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            shutil.which("chrome"),
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        ]
        for exe in candidates:
            if exe and Path(exe).exists():
                try:
                    subprocess.Popen(
                        [str(exe), f"--app={url}"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    return
                except Exception:
                    continue
    try:
        webbrowser.open(url)
    except Exception:
        pass


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Algo-Engine Read-Only Institutional Web Cockpit")
    p.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1 for local-only security)")
    p.add_argument("--port", type=int, default=8501, help="HTTP port (default 8501)")
    p.add_argument("--refresh", type=float, default=2.5, help="Live SSE refresh interval in seconds")
    p.add_argument("--goal", type=float, default=250.0, help="Target equity goal USD for progress bar")
    p.add_argument("--db", type=Path, default=None, help="Override SQLite trades.db path")
    p.add_argument("--open", action="store_true", help="Open cockpit automatically on startup")
    p.add_argument("--browser-tab", action="store_true", help="Open in a normal browser tab instead of frameless app window")
    p.add_argument("--no-live", action="store_true", help="Read StateDB/Parquet only without live broker REST polling")
    return p


async def _amain(args: argparse.Namespace) -> int:
    settings = get_settings()
    srv = WebCockpitServer(
        settings=settings,
        db_path=args.db or settings.execution_sqlite_path,
        host=args.host,
        port=args.port,
        refresh_seconds=args.refresh,
        goal_usd=args.goal,
        fetch_live=not args.no_live,
    )
    await srv.start()
    print(f"\n  Algo-Engine Institutional Web Cockpit running (READ-ONLY): {srv.url}")
    print("  Press Ctrl+C to stop the web cockpit (your running trading bot is unaffected).\n", flush=True)

    if args.open:
        _open_cockpit_window(srv.url, app_window=not args.browser_tab)

    stop_ev = asyncio.Event()
    try:
        await stop_ev.wait()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        await srv.stop()
    return 0


def main() -> int:
    args = build_parser().parse_args()
    try:
        return asyncio.run(_amain(args))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
