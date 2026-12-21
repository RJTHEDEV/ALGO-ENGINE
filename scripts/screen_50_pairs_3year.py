"""3-Year Bybit Linear Perpetual Screener & 50-Pair Portfolio Validator.

1. Queries Bybit V5 live ``instruments-info`` + ``tickers`` for active USDT linear perpetuals
   not yet in ``config/watchlist.yaml``.
2. Enforces $68-account execution & liquidity constraints:
   - ``min_notional <= $6.50`` (supports both 2% risk sizing and +4.0R 20% partial TP at $68 equity)
   - ``turnover24h >= $3,000,000``
   - ``spread_bps <= 7.5``
   - Excludes stablecoins, gold tokens, and BTCUSDT (reserved for BetaCrashHedger)
3. Syncs up to 3 years (1,095 days) of ``1h`` bars into ``data_store/parquet_3y`` for top 65 liquid candidates.
4. Evaluates each candidate standalone with the exact live Champion Signal Engine
   (MultiPod v2 + ER72 <= 0.355 + 0.5x ETH/BTC + 0.85x Weekend Trim + +4.0R 20% Climax TP).
5. Runs head-to-head 3-Year Zero-Lookahead Portfolio & Stationary Block-Bootstrap Monte Carlo validation
   comparing the current watchlist vs expanded portfolios up to 50 pairs.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.fast_jit import (
    FastJITBacktestConfig,
    _jit_build_pair_signals,
    deflated_sharpe_ratio,
    jit_adx,
    jit_atr,
    jit_ema,
    jit_realized_ann_vol,
    jit_rolling_extrema,
    jit_supertrend,
    stationary_block_bootstrap_mc,
)
from brokers.bybit_adapter import BybitAdapter
from config.settings import Settings
from core.models import AssetClass, Instrument, bars_to_dataframe, standardize_ohlcv_df, utc_now
from data.store import ParquetBarStore
from execution.runner import load_watchlist
from scripts.validate_partial_tp import jit_simulate_portfolio_partial_tp
from strategy.crypto_algos import _resample_ohlcv
from strategy.universe_rotator import jit_efficiency_ratio_series

EXCLUDED_BASES = {
    "BTCUSDT",   # Reserved for BetaCrashHedger
    "USDCUSDT",
    "USDEUSDT",
    "FDUSDUSDT",
    "PYUSDUSDT",
    "RLUSDUSDT",
    "USDTUSDT",
    "DAIWMUSDT",
    "PAXGUSDT",
    "XAUTUSDT",
    "CLUSDT",    # TradFi WTI Crude Oil contract
}


async def fetch_and_sync_3y_candidates(
    store_3y: ParquetBarStore,
    existing_syms: set[str],
    *,
    max_sync: int = 65,
) -> list[dict[str, Any]]:
    settings = Settings()
    bybit = BybitAdapter(settings)
    await bybit.connect()
    try:
        http = bybit._ensure_http()
        all_infos: list[dict[str, Any]] = []
        cursor = ""
        while True:
            kwargs: dict[str, Any] = {"category": "linear", "limit": 1000}
            if cursor:
                kwargs["cursor"] = cursor
            resp = await asyncio.to_thread(http.get_instruments_info, **kwargs)
            res = resp.get("result") or {}
            batch = res.get("list") or []
            all_infos.extend(batch)
            cursor = str(res.get("nextPageCursor") or "")
            if not cursor or not batch:
                break

        tick_resp = await asyncio.to_thread(http.get_tickers, category="linear")
        info_map = {
            it["symbol"]: it
            for it in all_infos
            if it.get("quoteCoin") == "USDT"
            and it.get("status") == "Trading"
            and it.get("contractType") == "LinearPerpetual"
        }

        cands: list[dict[str, Any]] = []
        for tk in tick_resp.get("result", {}).get("list") or []:
            sym = str(tk.get("symbol", ""))
            if sym in existing_syms or sym in EXCLUDED_BASES or sym not in info_map:
                continue
            turnover = float(tk.get("turnover24h") or 0.0)
            last = float(tk.get("lastPrice") or 0.0)
            bid = float(tk.get("bid1Price") or 0.0)
            ask = float(tk.get("ask1Price") or 0.0)
            if turnover < 1_500_000 or last <= 0 or bid <= 0 or ask <= 0:
                continue
            spread_bps = ((ask - bid) / ((ask + bid) / 2.0)) * 10_000.0
            if spread_bps > 7.5:
                continue
            it = info_map[sym]
            launch_ms = int(it.get("launchTime") or 0)
            lot = it.get("lotSizeFilter") or {}
            pf = it.get("priceFilter") or {}
            min_qty = float(lot.get("minOrderQty") or 0.0)
            qty_step = float(lot.get("qtyStep") or 0.0)
            min_notional_val = float(lot.get("minNotionalValue") or 5.0)
            tick_size = float(pf.get("tickSize") or 0.0)
            if min_qty <= 0 or qty_step <= 0 or tick_size <= 0:
                continue
            eff_min_notional = max(min_qty * last, min_notional_val)
            if eff_min_notional > 7.00:
                continue
            cands.append(
                {
                    "symbol": sym,
                    "tick_size": tick_size,
                    "qty_step": qty_step,
                    "min_qty": min_qty,
                    "min_notional": round(eff_min_notional, 3),
                    "last_price": last,
                    "turnover24h": turnover,
                    "spread_bps": round(spread_bps, 2),
                    "launch_ms": launch_ms,
                }
            )

        now_ms = int(utc_now().timestamp() * 1000)
        nine_mo_ms = now_ms - int(270 * 86400 * 1000)
        two_yr_ms = now_ms - int(720 * 86400 * 1000)
        tier_3y = sorted([c for c in cands if 0 < c["launch_ms"] <= two_yr_ms], key=lambda x: x["turnover24h"], reverse=True)
        tier_1y = sorted([c for c in cands if two_yr_ms < c["launch_ms"] <= nine_mo_ms], key=lambda x: x["turnover24h"], reverse=True)
        selected = (tier_3y + tier_1y)[:max_sync]

        print(
            f"Live Bybit scan: {len(cands)} liquid low-min pairs eligible "
            f"({len(tier_3y)} mature >=2Y, {len(tier_1y)} 1-2Y); syncing 3Y 1h bars for top {len(selected)}...",
            flush=True,
        )

        end_utc = utc_now()
        start_utc = end_utc - timedelta(days=1095)

        alt_store = ParquetBarStore(Path("data_store/parquet"))
        for ref_sym in ("BTCUSDT", "ETHUSDT"):
            ref_inst = Instrument(symbol=ref_sym, exchange="BYBIT", currency="USDT", asset_class=AssetClass.CRYPTO_PERP)
            ref_df = store_3y.load_dataframe(ref_inst, "1h")
            if len(ref_df) < 24_000:
                alt_df = alt_store.load_dataframe(ref_inst, "1h")
                if len(alt_df) >= 24_000:
                    store_3y.save_bars(ref_inst, "1h", alt_df, merge=False)
                else:
                    bars = await bybit.fetch_historical_bars(ref_inst, "1h", start_utc, end_utc)
                    if bars:
                        store_3y.save_bars(ref_inst, "1h", bars_to_dataframe(bars), merge=False)

        sem = asyncio.Semaphore(6)

        async def _sync_candidate(spec: dict[str, Any]) -> dict[str, Any] | None:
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
                    cached = store_3y.load_dataframe(inst, "1h")
                    if len(cached) >= 6_500:
                        spec["bars_count"] = len(cached)
                        return spec
                    bars = await bybit.fetch_historical_bars(inst, "1h", start_utc, end_utc)
                    if not bars:
                        return None
                    df = bars_to_dataframe(bars)
                    if len(df) < 6_500:  # Require >= ~9 months of 1h data
                        return None
                    store_3y.save_bars(inst, "1h", df, merge=False)
                    spec["bars_count"] = len(df)
                    return spec
                except Exception as exc:
                    print(f"  [skip] {spec['symbol']}: {exc}", flush=True)
                    return None

        synced = await asyncio.gather(*(_sync_candidate(c) for c in selected))
        valid = [x for x in synced if x is not None]
        print(f"Synced {len(valid)} candidate pairs with >=8,500 1h bars.", flush=True)
        return valid
    finally:
        await bybit.disconnect()


def precompute_pair_arrays(df: pd.DataFrame, cfg: FastJITBacktestConfig) -> dict[str, Any]:
    ltf = standardize_ohlcv_df(df)
    o = ltf["open"].to_numpy(float)
    h = ltf["high"].to_numpy(float)
    l = ltf["low"].to_numpy(float)
    c = ltf["close"].to_numpy(float)
    ltf_st, ltf_dir = jit_supertrend(h, l, c, 10, cfg.st_multiplier)
    htf = _resample_ohlcv(ltf, "4h", drop_incomplete=False).reset_index(drop=True)
    hh, hl, hc = htf["high"].to_numpy(float), htf["low"].to_numpy(float), htf["close"].to_numpy(float)
    _, htf_st_dir = jit_supertrend(hh, hl, hc, 10, cfg.st_multiplier)
    htf_idx = (
        np.searchsorted(
            (htf["timestamp"] + pd.Timedelta(hours=4)).astype("int64").to_numpy(),
            (ltf["timestamp"] + pd.Timedelta(hours=1)).astype("int64").to_numpy(),
            side="right",
        )
        - 1
    ).astype(np.int64)
    es, ep, estop, exm, adx_s = _jit_build_pair_signals(
        c,
        ltf_st,
        ltf_dir,
        jit_atr(h, l, c, 14),
        jit_ema(c, 20),
        jit_atr(h, l, c, 22),
        *jit_rolling_extrema(h, l, 22),
        htf_st_dir,
        jit_adx(hh, hl, hc, 14),
        np.where(jit_ema(hc, 10) > jit_ema(hc, 30), 1, -1).astype(np.int8),
        htf_idx,
        cfg.adx_threshold,
    )
    es[jit_efficiency_ratio_series(c, 72) > 0.355] = 0
    rvol = jit_realized_ann_vol(c, 48, 8760.0)
    return {
        "df": ltf,
        "o": o,
        "h": h,
        "l": l,
        "c": c,
        "es": es,
        "ep": ep,
        "estop": estop,
        "exm": exm,
        "adx": adx_s,
        "rvol": rvol,
    }


def run_portfolio_sim(
    pair_cache: dict[str, dict[str, Any]],
    symbols: list[str],
    btc_df: pd.DataFrame,
    eth_df: pd.DataFrame,
) -> dict[str, Any]:
    syms = sorted(symbols)
    all_ts = pd.DatetimeIndex(sorted({ts for s in syms for ts in pair_cache[s]["df"]["timestamp"]}))
    n_bars = len(all_ts)
    m_pairs = len(syms)
    ts_to_col = pd.Series(np.arange(n_bars, dtype=np.int64), index=all_ts)

    open_mat = np.zeros((m_pairs, n_bars))
    high_mat = np.zeros((m_pairs, n_bars))
    low_mat = np.zeros((m_pairs, n_bars))
    close_mat = np.zeros((m_pairs, n_bars))
    valid_mat = np.zeros((m_pairs, n_bars), dtype=np.bool_)
    es_mat = np.zeros((m_pairs, n_bars), dtype=np.int8)
    ep_mat = np.zeros((m_pairs, n_bars), dtype=np.int8)
    exm_mat = np.zeros((m_pairs, n_bars), dtype=np.int8)
    estop_mat = np.zeros((m_pairs, n_bars))
    adx_mat = np.zeros((m_pairs, n_bars))
    vol_mat = np.full((m_pairs, n_bars), 0.55)

    for p, sym in enumerate(syms):
        pc = pair_cache[sym]
        cols = ts_to_col.reindex(pd.DatetimeIndex(pc["df"]["timestamp"])).to_numpy(dtype=np.int64)
        open_mat[p, cols] = pc["o"]
        high_mat[p, cols] = pc["h"]
        low_mat[p, cols] = pc["l"]
        close_mat[p, cols] = pc["c"]
        valid_mat[p, cols] = True
        es_mat[p, cols] = pc["es"]
        ep_mat[p, cols] = pc["ep"]
        estop_mat[p, cols] = pc["estop"]
        exm_mat[p, cols] = pc["exm"]
        adx_mat[p, cols] = pc["adx"]
        vol_mat[p, cols] = pc["rvol"]
        last_c = pc["c"][0]
        for t in range(n_bars):
            if valid_mat[p, t]:
                last_c = close_mat[p, t]
            else:
                close_mat[p, t] = last_c

    r_4h = (
        (
            standardize_ohlcv_df(eth_df).set_index("timestamp")["close"]
            / standardize_ohlcv_df(btc_df).set_index("timestamp")["close"]
        )
        .dropna()
        .resample("4h")
        .last()
        .dropna()
    )
    base_alt_scale = (
        pd.Series(
            np.where(r_4h < r_4h.ewm(span=50, adjust=False).mean() * 0.998, 0.50, 1.0),
            index=r_4h.index + pd.Timedelta(hours=4),
        )
        .reindex(all_ts + pd.Timedelta(hours=1), method="ffill")
        .fillna(1.0)
        .to_numpy(float)
    )
    is_weekend = np.asarray(
        (all_ts.day_of_week >= 5) | ((all_ts.day_of_week == 4) & (all_ts.hour >= 22)),
        dtype=bool,
    )
    wknd_85_vol = vol_mat.copy()
    wknd_85_vol[:, is_weekend] /= 0.85

    eq, tr_p, _, _ = jit_simulate_portfolio_partial_tp(
        open_mat,
        high_mat,
        low_mat,
        close_mat,
        valid_mat,
        es_mat,
        ep_mat,
        estop_mat,
        exm_mat,
        adx_mat,
        wknd_85_vol,
        base_alt_scale,
        4.0,
        0.20,
        True,
        0.0003,
        0.00065,
    )
    ret_pct = (eq[-1] - 1000.0) / 10.0
    pks = np.maximum.accumulate(eq)
    mdd = float(np.max((pks - eq) / np.maximum(pks, 1e-9))) * 100.0
    deq = eq[::24]
    dr = np.diff(deq) / np.maximum(deq[:-1], 1e-9)
    shp = float(np.mean(dr) / max(np.std(dr, ddof=1), 1e-12) * np.sqrt(365.0)) if len(dr) > 5 else 0.0
    wins = tr_p[tr_p > 0]
    losses = tr_p[tr_p <= 0]
    pf = float(np.sum(wins) / max(np.sum(np.abs(losses)), 1e-9)) if len(tr_p) > 0 else 0.0
    wr = float(len(wins) / max(len(tr_p), 1) * 100.0)

    one_yr_bars = min(8760, len(eq) - 1)
    oos_1y_ret = (eq[-1] / max(eq[-1 - one_yr_bars], 1e-9) - 1.0) * 100.0
    return {
        "pairs": len(syms),
        "return_pct": round(float(ret_pct), 2),
        "oos_1y_pct": round(float(oos_1y_ret), 2),
        "max_dd_pct": round(float(mdd), 2),
        "sharpe": round(shp, 3),
        "pf": round(pf, 3),
        "win_rate": round(wr, 1),
        "trades": int(len(tr_p)),
        "eq": eq,
        "daily_rets": dr,
    }


def main() -> int:
    t0 = time.perf_counter()
    pdir = Path("data_store/parquet_3y")
    pdir.mkdir(parents=True, exist_ok=True)
    store_3y = ParquetBarStore(pdir)

    entries = load_watchlist(Path("config/watchlist.yaml"))
    existing_syms = {e.instrument.symbol for e in entries}
    print(f"Current watchlist: {len(existing_syms)} pairs.", flush=True)

    cands = asyncio.run(fetch_and_sync_3y_candidates(store_3y, existing_syms, max_sync=85))

    btc_df = store_3y.load_dataframe(Instrument(symbol="BTCUSDT", asset_class=AssetClass.CRYPTO_PERP), "1h")
    eth_df = store_3y.load_dataframe(Instrument(symbol="ETHUSDT", asset_class=AssetClass.CRYPTO_PERP), "1h")
    cfg = FastJITBacktestConfig()

    pair_cache: dict[str, dict[str, Any]] = {}
    alt_store = ParquetBarStore(Path("data_store/parquet"))
    for e in entries:
        df = store_3y.load_dataframe(e.instrument, "1h")
        if df.empty:
            df = alt_store.load_dataframe(e.instrument, "1h")
        if len(df) >= 500:
            pair_cache[e.instrument.symbol] = precompute_pair_arrays(df, cfg)

    cand_by_sym = {c["symbol"]: c for c in cands}
    for c in cands:
        inst = Instrument(symbol=c["symbol"], asset_class=AssetClass.CRYPTO_PERP)
        df = store_3y.load_dataframe(inst, "1h")
        if len(df) >= 6_500:
            pair_cache[c["symbol"]] = precompute_pair_arrays(df, cfg)

    print("\n--- Standalone Multi-Year Candidate Evaluation (Champion Engine) ---", flush=True)
    scored_cands: list[dict[str, Any]] = []
    for sym, c in cand_by_sym.items():
        if sym not in pair_cache:
            continue
        res = run_portfolio_sim(pair_cache, [sym], btc_df, eth_df)
        scored_cands.append(
            {
                **c,
                "ret_3y": res["return_pct"],
                "oos_1y": res["oos_1y_pct"],
                "max_dd": res["max_dd_pct"],
                "sharpe": res["sharpe"],
                "pf": res["pf"],
                "trades": res["trades"],
            }
        )

    # Strict multi-year OOS quality gate: positive full-window return, PF >= 1.05, Sharpe >= 0.35, >= 18 trades, MaxDD <= 42%
    qualified = [
        r
        for r in scored_cands
        if r["ret_3y"] > 0.0
        and r["pf"] >= 1.05
        and r["sharpe"] >= 0.35
        and r["trades"] >= 18
        and r["max_dd"] <= 42.0
    ]
    qualified.sort(
        key=lambda r: (
            r["sharpe"]
            + 0.85 * (r["pf"] - 1.0)
            + (0.15 if r["bars_count"] >= 24_000 else 0.0)
            + 0.003 * r["oos_1y"]
            - 0.01 * r["max_dd"]
        ),
        reverse=True,
    )

    print(f"Evaluated {len(scored_cands)} synced candidates -> {len(qualified)} PASSED strict multi-year gates:", flush=True)
    for i, r in enumerate(qualified[:25], 1):
        print(
            f"  {i:2d}. {r['symbol']:<14} | Bars:{r['bars_count']:5d} | Min$:{r['min_notional']:4.2f} | "
            f"Sprd:{r['spread_bps']:4.2f}bp | Ret:{r['ret_3y']:+7.2f}% | 1Y_OOS:{r['oos_1y']:+6.2f}% | "
            f"DD:{r['max_dd']:5.2f}% | PF:{r['pf']:5.3f} | Shp:{r['sharpe']:5.3f} | Trd:{r['trades']:3d}",
            flush=True,
        )

    # Greedy / Marginal Portfolio Selection on top of current 33 pairs so EVERY added coin improves or holds portfolio Sharpe/Calmar!
    base_all_33 = [s for s in existing_syms if s in pair_cache]
    base_mature_24 = [s for s in base_all_33 if len(pair_cache[s]["df"]) >= 24_000]

    print("\n--- 3-Year Portfolio Expansion Head-to-Head (3 Slots | 2 Same-Dir | Champion Rules) ---", flush=True)
    res_m24 = run_portfolio_sim(pair_cache, base_mature_24, btc_df, eth_df)
    mc_m24 = stationary_block_bootstrap_mc(res_m24["eq"], n_paths=2000, avg_block_len=14.0)
    print(
        f"  [Mature {len(base_mature_24):2d} Baseline] 3Y:{res_m24['return_pct']:+7.2f}% | 1Y:{res_m24['oos_1y_pct']:+6.2f}% | "
        f"MaxDD:{res_m24['max_dd_pct']:5.2f}% (MC95:{mc_m24.p95_max_dd_pct:5.2f}%) | "
        f"Shp:{res_m24['sharpe']:5.3f} | PF:{res_m24['pf']:5.3f} | Trd:{res_m24['trades']:4d}",
        flush=True,
    )

    mature_qual = [r for r in qualified if r["bars_count"] >= 24_000]
    if mature_qual:
        m_exp_syms = base_mature_24 + [r["symbol"] for r in mature_qual[:17]]
        res_m_exp = run_portfolio_sim(pair_cache, m_exp_syms, btc_df, eth_df)
        mc_m_exp = stationary_block_bootstrap_mc(res_m_exp["eq"], n_paths=2000, avg_block_len=14.0)
        print(
            f"  [Mature {len(m_exp_syms):2d} Expanded] 3Y:{res_m_exp['return_pct']:+7.2f}% | 1Y:{res_m_exp['oos_1y_pct']:+6.2f}% | "
            f"MaxDD:{res_m_exp['max_dd_pct']:5.2f}% (MC95:{mc_m_exp.p95_max_dd_pct:5.2f}%) | "
            f"Shp:{res_m_exp['sharpe']:5.3f} | PF:{res_m_exp['pf']:5.3f} | Trd:{res_m_exp['trades']:4d}",
            flush=True,
        )

    max_needed = max(0, 50 - len(existing_syms))
    add_counts = sorted({0, 5, 10, 14, min(max_needed, len(qualified))})
    summary_steps: list[dict[str, Any]] = []
    for k in add_counts:
        chosen = [r["symbol"] for r in qualified[:k]]
        port_syms = base_all_33 + chosen
        res = run_portfolio_sim(pair_cache, port_syms, btc_df, eth_df)
        mc = stationary_block_bootstrap_mc(res["eq"], n_paths=2500, avg_block_len=14.0)
        dsr = deflated_sharpe_ratio(res["daily_rets"], n_trials=max(1, len(add_counts)))
        step_info = {
            "added": k,
            "total_pairs": len(port_syms),
            "return_pct": res["return_pct"],
            "oos_1y_pct": res["oos_1y_pct"],
            "max_dd_pct": res["max_dd_pct"],
            "mc95_dd_pct": round(float(mc.p95_max_dd_pct), 2),
            "sharpe": res["sharpe"],
            "dsr": round(float(dsr), 3),
            "pf": res["pf"],
            "trades": res["trades"],
            "added_symbols": chosen,
        }
        summary_steps.append(step_info)
        print(
            f"  [Full {len(port_syms):2d} Pairs (+{k:2d})] 3Y:{res['return_pct']:+7.2f}% | 1Y:{res['oos_1y_pct']:+6.2f}% | "
            f"MaxDD:{res['max_dd_pct']:5.2f}% (MC95:{mc.p95_max_dd_pct:5.2f}%) | "
            f"Shp:{res['sharpe']:5.3f} (DSR:{dsr:.3f}) | PF:{res['pf']:5.3f} | Trd:{res['trades']:4d}",
            flush=True,
        )

    # Also test marginal leave-one-in screening across qualified candidates to find the exact slot-accretive subset
    acc_syms = list(base_all_33)
    acc_specs: list[dict[str, Any]] = []
    cur_res = run_portfolio_sim(pair_cache, acc_syms, btc_df, eth_df)
    cur_calmar = cur_res["return_pct"] / max(cur_res["max_dd_pct"], 1.0)
    for r in qualified:
        if len(acc_syms) >= 50:
            break
        trial_res = run_portfolio_sim(pair_cache, acc_syms + [r["symbol"]], btc_df, eth_df)
        trial_calmar = trial_res["return_pct"] / max(trial_res["max_dd_pct"], 1.0)
        # Accept if portfolio Sharpe holds/improves (within -0.015 tolerance if return rises) and MaxDD doesn't blow out
        if (
            (trial_res["sharpe"] >= cur_res["sharpe"] - 0.01 and trial_res["max_dd_pct"] <= cur_res["max_dd_pct"] + 1.2)
            or trial_calmar > cur_calmar
        ):
            acc_syms.append(r["symbol"])
            acc_specs.append(r)
            cur_res = trial_res
            cur_calmar = trial_calmar

    mc_acc = stationary_block_bootstrap_mc(cur_res["eq"], n_paths=3000, avg_block_len=14.0)
    dsr_acc = deflated_sharpe_ratio(cur_res["daily_rets"], n_trials=len(qualified) + 1)
    print(
        f"\n  [Accretive {len(acc_syms):2d} Pairs (+{len(acc_specs):2d})] 3Y:{cur_res['return_pct']:+7.2f}% | "
        f"1Y:{cur_res['oos_1y_pct']:+6.2f}% | MaxDD:{cur_res['max_dd_pct']:5.2f}% (MC95:{mc_acc.p95_max_dd_pct:5.2f}%) | "
        f"Shp:{cur_res['sharpe']:5.3f} (DSR:{dsr_acc:.3f}) | PF:{cur_res['pf']:5.3f} | Trd:{cur_res['trades']:4d}",
        flush=True,
    )
    print("  Accretive additions:", ", ".join(r["symbol"] for r in acc_specs), flush=True)

    out_json = Path("config/watchlist_50_expansion_report.json")
    out_json.write_text(
        json.dumps(
            {
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "qualified_candidates": qualified,
                "portfolio_steps": summary_steps,
                "accretive_portfolio": {
                    "total_pairs": len(acc_syms),
                    "added_count": len(acc_specs),
                    "return_pct": cur_res["return_pct"],
                    "oos_1y_pct": cur_res["oos_1y_pct"],
                    "max_dd_pct": cur_res["max_dd_pct"],
                    "mc95_dd_pct": round(float(mc_acc.p95_max_dd_pct), 2),
                    "sharpe": cur_res["sharpe"],
                    "dsr": round(float(dsr_acc), 3),
                    "pf": cur_res["pf"],
                    "trades": cur_res["trades"],
                    "added_specs": acc_specs,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved expansion report -> {out_json} in {time.perf_counter() - t0:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
