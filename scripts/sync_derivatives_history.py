"""Backfill 1-Year Bybit v5 Historical 1h Open Interest & 8h Funding Rates into Parquet.

Saves aligned UTC hourly DataFrames (`timestamp`, `open_interest`, `funding_rate`) to:
    ``data_store/parquet/derivatives/crypto_perp/{SYMBOL}_1h.parquet``
with strictly causal forward-filling of 8h funding rates onto the 1h grid (zero lookahead).
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from pybit.unified_trading import HTTP

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from execution.runner import load_watchlist


def fetch_symbol_derivatives_1year(symbol: str, *, days: int = 370) -> pd.DataFrame:
    """Download 1-year 1h Open Interest + 8h Funding Rate series for ``symbol`` from Bybit v5 public REST."""
    http = HTTP(testnet=False)
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_ms = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp() * 1000)

    # 1. Paginate 1h Open Interest backwards via nextPageCursor / endTime
    oi_rows: dict[int, float] = {}
    cursor = ""
    end_cursor_ms = now_ms
    for _ in range(60):
        kwargs: dict[str, Any] = {
            "category": "linear",
            "symbol": symbol,
            "intervalTime": "1h",
            "limit": 200,
            "endTime": end_cursor_ms,
        }
        if cursor:
            kwargs["cursor"] = cursor
        resp = http.get_open_interest(**kwargs)
        res = resp.get("result") or {}
        items = res.get("list") or []
        if not items:
            break
        min_ts = end_cursor_ms
        for it in items:
            ts_ms = int(it["timestamp"])
            oi_rows[ts_ms] = float(it["openInterest"])
            if ts_ms < min_ts:
                min_ts = ts_ms
        next_cur = str(res.get("nextPageCursor") or "")
        if min_ts <= start_ms or len(items) < 200:
            break
        if next_cur and next_cur != cursor:
            cursor = next_cur
        else:
            cursor = ""
            end_cursor_ms = min_ts - 1
        time.sleep(0.03)

    # 2. Paginate 8h Funding Rate history backwards via endTime
    fr_rows: dict[int, float] = {}
    fr_end_ms = now_ms
    for _ in range(15):
        resp_fr = http.get_funding_rate_history(
            category="linear",
            symbol=symbol,
            endTime=fr_end_ms,
            limit=200,
        )
        items_fr = (resp_fr.get("result") or {}).get("list") or []
        if not items_fr:
            break
        min_fr_ts = fr_end_ms
        for it in items_fr:
            ts_ms = int(it["fundingRateTimestamp"])
            fr_rows[ts_ms] = float(it["fundingRate"])
            if ts_ms < min_fr_ts:
                min_fr_ts = ts_ms
        if min_fr_ts <= start_ms or len(items_fr) < 200:
            break
        fr_end_ms = min_fr_ts - 1
        time.sleep(0.03)

    if not oi_rows and not fr_rows:
        return pd.DataFrame(columns=["timestamp", "open_interest", "funding_rate"])

    oi_df = (
        pd.DataFrame(
            {
                "timestamp": pd.to_datetime(list(oi_rows.keys()), unit="ms", utc=True),
                "open_interest": list(oi_rows.values()),
            }
        )
        .sort_values("timestamp")
        .drop_duplicates("timestamp")
    )
    fr_df = (
        pd.DataFrame(
            {
                "timestamp": pd.to_datetime(list(fr_rows.keys()), unit="ms", utc=True),
                "funding_rate": list(fr_rows.values()),
            }
        )
        .sort_values("timestamp")
        .drop_duplicates("timestamp")
    )

    if oi_df.empty:
        fr_df["open_interest"] = 0.0
        return fr_df[["timestamp", "open_interest", "funding_rate"]].reset_index(drop=True)

    if fr_df.empty:
        oi_df["funding_rate"] = 0.0
        return oi_df[["timestamp", "open_interest", "funding_rate"]].reset_index(drop=True)

    # Strictly causal backward merge_asof (direction='backward' = zero future lookahead!)
    merged = pd.merge_asof(oi_df, fr_df, on="timestamp", direction="backward")
    merged["funding_rate"] = merged["funding_rate"].fillna(0.0)
    return merged[["timestamp", "open_interest", "funding_rate"]].reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Backfill 1-year Bybit Open Interest & Funding history.")
    parser.add_argument("--watchlist", type=Path, default=Path("config/watchlist.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("data_store/parquet/derivatives/crypto_perp"))
    parser.add_argument("--days", type=int, default=370)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    entries = [e for e in load_watchlist(args.watchlist) if e.broker == "bybit"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"Syncing {args.days}d historical 1h OI + 8h Funding for {len(entries)} Bybit pairs...")

    def _job(sym: str) -> tuple[str, int]:
        df = fetch_symbol_derivatives_1year(sym, days=args.days)
        if not df.empty:
            df.to_parquet(args.out_dir / f"{sym}_1h.parquet", index=False)
        return sym, len(df)

    total_rows = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_job, e.instrument.symbol): e.instrument.symbol for e in entries}
        for fut in as_completed(futs):
            sym, rows = fut.result()
            total_rows += rows
            print(f"  {sym:14s} -> {rows:5d} hourly rows saved")

    print(f"Done in {time.perf_counter() - t0:.1f}s ({total_rows:,} total rows -> {args.out_dir})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
