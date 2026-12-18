"""Screen additional liquid Bybit USDT perpetuals for $63+ account with MultiPod Strict Meta (Preset 3).

1. Fetches all active Bybit linear USDT perpetuals & 24h tickers.
2. Filters out symbols already in ``config/watchlist.yaml`` and requires:
   - ``turnover24h >= $15,000,000``
   - ``spread_bps <= 8.0``
   - ``min_order_qty * price <= $10.00`` (clean fit for $63.50 equity & 60% slot cap = $38.10)
3. Downloads 365d of ``1h`` bars for the top 30 by 24h turnover and backtests each with
   ``MultiPod (Supertrend+Chandelier) + Meta(min_p=0.38)``.
"""

from __future__ import annotations

import asyncio
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.engine import BacktestConfig, BacktestEngine
from brokers.bybit_adapter import BybitAdapter
from config.settings import Settings
from core.models import AssetClass, Instrument, bars_to_dataframe, utc_now
from data.store import ParquetBarStore
from execution.runner import load_watchlist
from risk.manager import RiskConfig, RiskManager
from strategy.crypto_algos import SupertrendADXConfig, SupertrendADXStrategy
from strategy.crypto_research import ChandelierTrendConfig, ChandelierTrendStrategy
from strategy.meta_labeler import MetaLabeledStrategy, MetaLabelerModel, MetaLabelFilterConfig
from strategy.multi_pod import MultiPodStrategy


async def _fetch_candidates(max_candidates: int = 30) -> list[dict[str, Any]]:
    existing = {e.instrument.symbol for e in load_watchlist(Path("config/watchlist.yaml"))}
    s = Settings()
    store = ParquetBarStore(s.data_parquet_dir)
    bybit = BybitAdapter(s)
    await bybit.connect()
    try:
        http = bybit._ensure_http()
        info_resp = await asyncio.to_thread(http.get_instruments_info, category="linear", limit=1000)
        tick_resp = await asyncio.to_thread(http.get_tickers, category="linear")

        info_map = {
            it["symbol"]: it
            for it in (info_resp.get("result", {}).get("list") or [])
            if it.get("quoteCoin") == "USDT" and it.get("status") == "Trading" and it.get("contractType") == "LinearPerpetual"
        }

        cands: list[dict[str, Any]] = []
        for tk in tick_resp.get("result", {}).get("list") or []:
            sym = str(tk.get("symbol", ""))
            if sym in existing or sym not in info_map:
                continue
            turnover = float(tk.get("turnover24h") or 0.0)
            last = float(tk.get("lastPrice") or 0.0)
            bid = float(tk.get("bid1Price") or last or 0.0)
            ask = float(tk.get("ask1Price") or last or 0.0)
            if turnover < 15_000_000 or last <= 0 or bid <= 0 or ask <= 0:
                continue
            spread_bps = ((ask - bid) / ((ask + bid) / 2.0)) * 10_000.0
            if spread_bps > 8.0:
                continue
            it = info_map[sym]
            lot = it.get("lotSizeFilter") or {}
            pf = it.get("priceFilter") or {}
            min_qty = float(lot.get("minOrderQty") or 0.0)
            qty_step = float(lot.get("qtyStep") or 0.0)
            tick_size = float(pf.get("tickSize") or 0.0)
            if min_qty <= 0 or qty_step <= 0 or tick_size <= 0:
                continue
            min_notional = min_qty * last
            if min_notional > 10.0:
                continue
            cands.append(
                {
                    "symbol": sym,
                    "tick_size": tick_size,
                    "qty_step": qty_step,
                    "min_qty": min_qty,
                    "min_notional": min_notional,
                    "turnover24h": turnover,
                    "spread_bps": spread_bps,
                }
            )

        cands.sort(key=lambda x: x["turnover24h"], reverse=True)
        top = cands[:max_candidates]
        print(f"Found {len(cands)} eligible Bybit USDT perps; syncing 365d 1h bars for top {len(top)}...", flush=True)

        end_utc = utc_now()
        start_utc = end_utc - timedelta(days=365)
        sem = asyncio.Semaphore(5)

        async def _sync_one(spec: dict[str, Any]) -> dict[str, Any] | None:
            async with sem:
                inst = Instrument(
                    symbol=spec["symbol"],
                    exchange="BYBIT",
                    currency="USDT",
                    asset_class=AssetClass.CRYPTO_PERP,
                    tick_size=spec["tick_size"],
                    qty_step=spec["qty_step"],
                    min_qty=spec["min_qty"],
                )
                try:
                    existing_df = store.load_dataframe(inst, "1h")
                    if len(existing_df) >= 7500:
                        return spec
                    bars = await bybit.fetch_historical_bars(inst, "1h", start_utc, end_utc)
                    df = bars_to_dataframe(bars)
                    if len(df) < 6000:
                        return None
                    store.save_bars(inst, "1h", df, merge=False)
                    return spec
                except Exception:
                    return None

        synced = await asyncio.gather(*(_sync_one(sp) for sp in top))
        return [x for x in synced if x is not None]
    finally:
        await bybit.disconnect()


def _bt_one(spec: dict[str, Any]) -> dict[str, Any] | None:
    inst = Instrument(
        symbol=spec["symbol"],
        exchange="BYBIT",
        currency="USDT",
        asset_class=AssetClass.CRYPTO_PERP,
        tick_size=spec["tick_size"],
        qty_step=spec["qty_step"],
        min_qty=spec["min_qty"],
    )
    store = ParquetBarStore(Path("data_store/parquet"))
    bars = store.load_bars(inst, "1h")
    if len(bars) < 6000:
        return None
    model = MetaLabelerModel.load(Path("config/meta_labeler_weights.json"))
    multi = MultiPodStrategy(
        [
            SupertrendADXStrategy(SupertrendADXConfig(entry_timeframe="1h", trend_timeframe="4h", st_multiplier=2.5, adx_threshold=20.0)),
            ChandelierTrendStrategy(ChandelierTrendConfig(entry_timeframe="1h", trend_timeframe="4h")),
        ],
        strategy_id="multipod_st_chand",
    )
    strat = MetaLabeledStrategy(
        multi,
        model,
        MetaLabelFilterConfig(min_probability=0.38, high_conviction_probability=0.52, base_risk_pct=0.03),
    )
    rm = RiskManager(
        RiskConfig(
            max_risk_per_trade_pct=0.03,
            max_position_equity_pct=0.60,
            max_portfolio_leverage=3.0,
            max_daily_drawdown_pct=0.10,
            soft_drawdown_throttle_pct=0.05,
            throttle_scale=0.50,
            vol_target_enabled=True,
            target_annual_vol=0.60,
        )
    )
    cfg = BacktestConfig(initial_capital=1_000.0, max_lookback_window=200, bybit_perp_taker_bps=2.0, crypto_slippage_bps=1.0)
    s = BacktestEngine(strat, rm, cfg).run(inst, bars).summary()
    return {
        **spec,
        "bars": len(bars),
        "ret_pct": round(float(s["total_return_pct"]), 2),
        "max_dd": round(float(s["max_drawdown_pct"]), 2),
        "pf": round(float(s["profit_factor"]), 2),
        "win_pct": round(float(s["win_rate_pct"]), 1),
        "trades": int(s["trade_count"]),
    }


def main() -> int:
    ready = asyncio.run(_fetch_candidates(30))
    print(f"Backtesting {len(ready)} pairs with 365d history on MultiPod Strict Meta...", flush=True)
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        rows = [r for r in pool.map(_bt_one, ready) if r is not None]

    rows.sort(key=lambda r: (r["pf"], r["ret_pct"]), reverse=True)
    print("\n" + "=" * 110)
    print("CANDIDATE BYBIT PERPS (365d 1h MultiPod Strict Meta, 2bps Maker, min_notional <= $10)")
    print("=" * 110)
    for r in rows:
        tag = "PASS" if (r["ret_pct"] > 5.0 and r["pf"] >= 1.20 and r["trades"] >= 20 and r["max_dd"] <= 20.0) else "    "
        print(
            f"{tag} {r['symbol']:14s} | Ret={r['ret_pct']:+7.2f}% | MaxDD={r['max_dd']:5.2f}% | "
            f"PF={r['pf']:4.2f} | Win={r['win_pct']:4.1f}% | Trades={r['trades']:3d} | Min$={r['min_notional']:4.2f} | Sprd={r['spread_bps']:4.1f}bp"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
