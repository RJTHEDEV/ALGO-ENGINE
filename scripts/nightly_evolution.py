"""Autonomous Nightly Walk-Forward & Deflated-Sharpe Evolution Runner (Revolutionary Step 5).

Usage:
    python scripts/nightly_evolution.py
    python scripts/nightly_evolution.py --notify-telegram
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.evolution_tournament import run_evolution_tournament
from config.settings import Settings
from core.models import AssetClass, Instrument
from data.store import ParquetBarStore
from execution.runner import WebhookAlerter, load_watchlist


def main() -> int:
    parser = argparse.ArgumentParser(description="Autonomous Walk-Forward & Deflated-Sharpe Evolution Tournament.")
    parser.add_argument("--watchlist", type=Path, default=Path("config/watchlist.yaml"))
    parser.add_argument("--parquet-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("config/evolution_manifest.json"))
    parser.add_argument("--notify-telegram", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    pdir = args.parquet_dir or (
        Path("data_store/parquet_3y") if Path("data_store/parquet_3y").exists() else Path("data_store/parquet")
    )
    store = ParquetBarStore(pdir)
    entries = load_watchlist(args.watchlist)

    dfs = {}
    for e in entries:
        df = store.load_dataframe(e.instrument, e.timeframe)
        if not df.empty and len(df) >= 24_000:
            dfs[e.instrument.symbol] = df
    if not dfs:
        for e in entries:
            df = store.load_dataframe(e.instrument, e.timeframe)
            if not df.empty and len(df) >= 300:
                dfs[e.instrument.symbol] = df

    btc_df = store.load_dataframe(Instrument(symbol="BTCUSDT", asset_class=AssetClass.CRYPTO_PERP), "1h")
    eth_df = store.load_dataframe(Instrument(symbol="ETHUSDT", asset_class=AssetClass.CRYPTO_PERP), "1h")

    manifest = run_evolution_tournament(dfs, eth_df=eth_df, btc_df=btc_df)
    manifest.save(args.output)
    elapsed = time.perf_counter() - t0

    inc = manifest.incumbent
    print(f"\n=== Revolutionary Step 5: Autonomous Walk-Forward & DSR Evolution Tournament ({elapsed:.2f}s) ===")
    print(
        f"  Incumbent [{inc.genome.name}]: 3Y={inc.full_return_pct:+.1f}% | OOS(Last 1Y)={inc.oos_return_pct:+.1f}% | "
        f"DD={inc.full_max_dd_pct:.1f}% | Sharpe={inc.full_sharpe:.2f} | PF={inc.full_pf:.3f} | DSR={inc.deflated_sharpe:.3f}"
    )
    if manifest.top_challenger is not None:
        tc = manifest.top_challenger
        print(
            f"  Top Challenger [{tc.genome.name}]: 3Y={tc.full_return_pct:+.1f}% | OOS(Last 1Y)={tc.oos_return_pct:+.1f}% | "
            f"DD={tc.full_max_dd_pct:.1f}% | Sharpe={tc.full_sharpe:.2f} | PF={tc.full_pf:.3f} | DSR={tc.deflated_sharpe:.3f}"
        )
    print(f"  Shadow Promotion Recommended: {manifest.shadow_promotion_recommended}")
    print(f"  Verdict: {manifest.rationale}")
    print(f"  Saved manifest -> {args.output}")

    if args.notify_telegram:
        settings = Settings()
        alerter = WebhookAlerter(settings)
        asyncio.run(alerter.send("EVOLUTION_LAB", manifest.rationale, silent=True))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
