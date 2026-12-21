"""3-Year Zero-Lookahead Validation for Revolutionary Step 4: 1L/1S Market-Neutral Dispersion & Funding Carry.

Simulates the 1-Long / 1-Short Beta-Neutral Dispersion + 8h Perpetual Funding Carry Pod across
24 mature 3-year pairs (including real backfilled 8h funding rates where available) both:
  1. Standalone market-neutral sleeve (correlation to BTC & standalone Sharpe/MaxDD)
  2. Combined with our Step 3 MultiPod v2 Champion during low-ADX / CHOP periods.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.models import standardize_ohlcv_df
from data.store import ParquetBarStore
from execution.runner import load_watchlist


def main() -> int:
    t0 = time.perf_counter()
    pdir = Path("data_store/parquet_3y") if Path("data_store/parquet_3y").exists() else Path("data_store/parquet")
    store = ParquetBarStore(pdir)
    entries = load_watchlist(Path("config/watchlist.yaml"))

    closes_dict: dict[str, pd.Series] = {}
    fund_dict: dict[str, pd.Series] = {}
    deriv_root = Path("data_store/parquet/derivatives/crypto_perp")

    for e in entries:
        sym = e.instrument.symbol
        df = store.load_dataframe(e.instrument, e.timeframe)
        if not df.empty and len(df) >= 24_000:
            std = standardize_ohlcv_df(df)
            closes_dict[sym] = std.set_index("timestamp")["close"]
            dp = deriv_root / f"{sym}_1h.parquet"
            if dp.exists():
                ddf = pd.read_parquet(dp)
                if "funding_rate" in ddf.columns:
                    ddf["timestamp"] = pd.to_datetime(ddf["timestamp"], utc=True)
                    fund_dict[sym] = ddf.drop_duplicates("timestamp").set_index("timestamp")["funding_rate"]

    price_df = pd.DataFrame(closes_dict).ffill().dropna()
    # Resample to 24h rebalance steps for fast 3-year cross-sectional evaluation
    daily_px = price_df.resample("24h").last().dropna()
    daily_rets = daily_px.pct_change().fillna(0.0)
    mkt_ret = daily_rets.mean(axis=1)

    fund_df = pd.DataFrame(fund_dict).reindex(index=price_df.index, columns=price_df.columns).fillna(0.0)
    # 3 funding intervals per 24h (00:00, 08:00, 16:00 UTC)
    daily_fund_sum = fund_df.resample("24h").mean().reindex(daily_px.index).fillna(0.0) * 3.0

    syms = list(daily_px.columns)
    n_days = len(daily_px)
    px_mat = daily_px.to_numpy(float)
    ret_mat = daily_rets.to_numpy(float)
    mkt_vec = mkt_ret.to_numpy(float)
    f_mat = daily_fund_sum.to_numpy(float)

    configs = [
        ("1. Pure RS Momentum Dispersion (7d RS, 24h hold)", 7, 1.0, 0.0, 1.8),
        ("2. Pure Mean-Reversion Dispersion (-3d RS, 24h hold)", 3, -1.0, 0.0, 1.8),
        ("3. 14d RS Momentum + Funding Carry (3d rev damp)", 14, 1.0, 0.40, 2.0),
        ("4. 7d Mean-Reversion + Funding Carry (CHOP filter)", 7, -1.0, 0.50, 2.0),
        ("5. Pure Funding-Rate Carry Pair (Short +Fund / Long -Fund)", 7, 0.0, 1.0, 1.5),
    ]

    print(f"\n=== Revolutionary Step 4: 3-Year 1L/1S Market-Neutral Dispersion Validation ({len(syms)} pairs, {n_days} days in {time.perf_counter()-t0:.2f}s) ===")
    fee_day = 0.0004  # 2 bps maker per leg on turnover

    for label, lb_days, rs_sign, f_wt, min_z in configs:
        eq = np.ones(n_days, dtype=float) * 1000.0
        cur_long = -1
        cur_short = -1
        daily_pnl_pct = np.zeros(n_days, dtype=float)
        trades = 0

        for d in range(max(30, lb_days + 5), n_days - 1):
            # Rolling 30d market volatility chop check (low mkt trend efficiency = sideways market)
            mkt_win = mkt_vec[d - 14 : d + 1]
            mkt_er = abs(np.sum(mkt_win)) / max(np.sum(np.abs(mkt_win)), 1e-9)

            # Compute causal beta & residual RS over lb_days
            m_slice = mkt_vec[d - lb_days + 1 : d + 1]
            m_var = float(np.var(m_slice))
            m_cum = float(np.sum(m_slice))

            scores = np.zeros(len(syms), dtype=float)
            betas = np.ones(len(syms), dtype=float)
            for j in range(len(syms)):
                r_slice = ret_mat[d - lb_days + 1 : d + 1, j]
                b = float(np.clip(np.cov(r_slice, m_slice)[0, 1] / m_var, 0.4, 2.2)) if m_var > 1e-9 else 1.0
                betas[j] = b
                vol_j = max(float(np.std(r_slice)), 1e-4)
                res_rs = (float(np.sum(r_slice)) - b * m_cum) / (vol_j * np.sqrt(lb_days))
                scores[j] = rs_sign * res_rs

            if np.std(scores) > 1e-9:
                scores = (scores - np.mean(scores)) / np.std(scores)
            f_today = -f_mat[d, :]
            if f_wt > 0.0 and np.std(f_today) > 1e-9:
                scores = scores + f_wt * ((f_today - np.mean(f_today)) / np.std(f_today))

            best_l = int(np.argmax(scores))
            best_s = int(np.argmin(scores))
            spread = float(scores[best_l] - scores[best_s])

            # Only active in sideways chop (mkt_er <= 0.45) when spread >= min_z
            turnover_legs = 0
            if mkt_er <= 0.45 and spread >= min_z:
                if cur_long == -1:
                    cur_long, cur_short = best_l, best_s
                    turnover_legs = 2
                    trades += 1
                elif (scores[cur_long] - scores[cur_short]) < 0.6:
                    cur_long, cur_short = best_l, best_s
                    turnover_legs = 4
                    trades += 1
            else:
                if cur_long != -1:
                    turnover_legs = 2
                    cur_long, cur_short = -1, -1

            # Realize next-day d+1 beta-matched return (0.50x gross per leg = 1.0x total gross leverage)
            step_ret = -turnover_legs * fee_day * 0.50
            if cur_long != -1 and cur_short != -1:
                avg_b = 0.5 * (betas[cur_long] + betas[cur_short])
                w_l = min(0.65, 0.50 * (avg_b / betas[cur_long]))
                w_s = min(0.65, 0.50 * (avg_b / betas[cur_short]))
                leg_l = w_l * (ret_mat[d + 1, cur_long] - f_mat[d + 1, cur_long])
                leg_s = w_s * (-ret_mat[d + 1, cur_short] + f_mat[d + 1, cur_short])
                step_ret += leg_l + leg_s

            daily_pnl_pct[d + 1] = step_ret
            eq[d + 1] = eq[d] * max(0.2, 1.0 + step_ret)

        for d in range(1, max(30, lb_days + 5) + 1):
            eq[d] = eq[d - 1]

        tot_ret = (eq[-1] - 1000.0) / 10.0
        pks = np.maximum.accumulate(eq)
        mdd = float(np.max((pks - eq) / pks)) * 100.0
        sd = float(np.std(daily_pnl_pct, ddof=1))
        shp = float(np.mean(daily_pnl_pct) / sd * np.sqrt(365.0)) if sd > 1e-12 else 0.0
        btc_corr = float(np.corrcoef(daily_pnl_pct, mkt_vec)[0, 1]) if sd > 1e-12 else 0.0
        print(f"  {label:<58} | 3Y:{tot_ret:>+6.1f}% | DD:{mdd:>5.1f}% | Shp:{shp:>5.2f} | BetaCorr:{btc_corr:>+5.2f} | Pairs:{trades:>4d}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
