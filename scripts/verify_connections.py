"""Connectivity & market data smoke test for IBKR Paper and Bybit Testnet.

Usage:
    python scripts/verify_connections.py
"""

from __future__ import annotations

import asyncio
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Allow running directly via `python scripts/verify_connections.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from brokers.bybit_adapter import BybitAdapter
from brokers.ibkr_adapter import IBKRAdapter
from config.settings import Settings
from core.models import AssetClass, Instrument, utc_now

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("verify_connections")


def front_quarterly_expiry(ref_utc: datetime | None = None) -> str:
    """Return the CME front quarterly contract month (YYYYMM: 03, 06, 09, 12)."""
    now = ref_utc or utc_now()
    quarter_months = (3, 6, 9, 12)
    for month in quarter_months:
        # Roll forward if we are past the 14th of an expiry month
        if now.month < month or (now.month == month and now.day <= 14):
            return f"{now.year}{month:02d}"
    return f"{now.year + 1}03"


def _print_bars_summary(label: str, bars: list) -> None:
    recent = bars[-10:]
    print(f"\n[{label}] Retrieved {len(recent)} 1h bars (of {len(bars)} fetched):")
    for bar in recent:
        print(
            f"  {bar.timestamp.isoformat()} | O={bar.open:.2f} H={bar.high:.2f} "
            f"L={bar.low:.2f} C={bar.close:.2f} V={bar.volume:.2f}"
        )


async def verify_ibkr(settings: Settings) -> bool:
    adapter = IBKRAdapter(settings=settings, max_reconnect_attempts=2, base_backoff_seconds=1.0)
    end_utc = utc_now()
    # Request a 5-day window to guarantee at least 10 1h bars across weekends/holidays
    start_utc = end_utc - timedelta(days=5)
    try:
        await adapter.connect()
        balance = await adapter.get_account_balance()
        print(
            f"\n[IBKR Paper] Connected={await adapter.health_check()} | "
            f"Account={balance['account_id']} | Equity={balance['equity']:,.2f} {balance['currency']}"
        )

        aapl = Instrument(
            symbol="AAPL",
            exchange="SMART",
            currency="USD",
            asset_class=AssetClass.EQUITY,
            tick_size=0.01,
            qty_step=1.0,
        )
        aapl_bars = await adapter.fetch_historical_bars(aapl, "1h", start_utc, end_utc)
        _print_bars_summary("IBKR AAPL", aapl_bars)

        mes_expiry = front_quarterly_expiry(end_utc)
        mes = Instrument(
            symbol="MES",
            exchange="CME",
            currency="USD",
            asset_class=AssetClass.FUTURE,
            tick_size=0.25,
            qty_step=1.0,
            contract_multiplier=5.0,
            expiry=mes_expiry,
        )
        mes_bars = await adapter.fetch_historical_bars(mes, "1h", start_utc, end_utc)
        _print_bars_summary(f"IBKR MES ({mes_expiry})", mes_bars)
        return True
    except Exception as exc:
        logger.error("IBKR Paper verification failed: %s", exc)
        return False
    finally:
        await adapter.disconnect()


async def verify_bybit(settings: Settings) -> bool:
    adapter = BybitAdapter(settings=settings)
    end_utc = utc_now()
    start_utc = end_utc - timedelta(hours=12)
    try:
        await adapter.connect()
        healthy = await adapter.health_check()
        if settings.bybit_api_key.get_secret_value():
            balance = await adapter.get_account_balance()
            equity_str = f"{balance['equity']:,.2f} {balance['currency']}"
        else:
            equity_str = "N/A (no BYBIT_API_KEY configured; public market data only)"

        print(f"\n[Bybit Testnet] Connected={healthy} | Equity={equity_str}")

        btc = Instrument(
            symbol="BTCUSDT",
            exchange="BYBIT",
            currency="USDT",
            asset_class=AssetClass.CRYPTO_PERP,
            tick_size=0.1,
            qty_step=0.001,
        )
        btc_bars = await adapter.fetch_historical_bars(btc, "1h", start_utc, end_utc)
        _print_bars_summary("Bybit BTCUSDT", btc_bars)
        return True
    except Exception as exc:
        logger.error("Bybit Testnet verification failed: %s", exc)
        return False
    finally:
        await adapter.disconnect()


async def main() -> int:
    settings = Settings()
    if settings.is_live:
        logger.error("Refusing to run verify_connections.py with LIVE_TRADING enabled.")
        return 1

    print("=" * 72)
    print("Verifying Broker Connections (IBKR Paper & Bybit Testnet)")
    print(f"UTC Time: {datetime.now(timezone.utc).isoformat()}")
    print("=" * 72)

    ibkr_ok = await verify_ibkr(settings)
    bybit_ok = await verify_bybit(settings)

    print("\n" + "=" * 72)
    print(f"Summary -> IBKR Paper: {'OK' if ibkr_ok else 'FAILED'} | Bybit Testnet: {'OK' if bybit_ok else 'FAILED'}")
    print("=" * 72)
    return 0 if (ibkr_ok and bybit_ok) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
