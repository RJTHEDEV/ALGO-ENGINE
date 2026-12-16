"""Run a 2-year 15-minute historical backtest across config/watchlist.yaml instruments.

Loads cached Parquet bars from `data_store/parquet/` if present; otherwise generates
deterministic 2-year regime-switching benchmark OHLCV data (saved to Parquet) so the
full backtest pipeline can be validated offline without live broker connectivity.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backtest.engine import BacktestConfig, BacktestEngine
from config.settings import Settings
from core.models import AssetClass, Instrument, standardize_ohlcv_df
from data.store import ParquetBarStore
from execution.runner import load_watchlist
from risk.manager import RiskConfig, RiskManager
from strategy.starter_momentum import StarterDonchianATRConfig, StarterDonchianATRStrategy


def _generate_2yr_15m_benchmark_bars(instrument: Instrument) -> pd.DataFrame:
    """Generate deterministic 2-year 15m UTC OHLCV benchmark data tailored to the asset class."""
    end_utc = datetime(2026, 12, 16, 0, 0, tzinfo=timezone.utc)
    start_utc = datetime(2024, 12, 16, 0, 0, tzinfo=timezone.utc)
    all_ts = pd.date_range(start_utc, end_utc, freq="15min", tz="UTC")

    if instrument.asset_class == AssetClass.EQUITY:
        # US RTH approximate session (Mon-Fri 14:30-20:45 UTC)
        mask = (all_ts.day_of_week < 5) & (
            ((all_ts.hour == 14) & (all_ts.minute >= 30))
            | ((all_ts.hour >= 15) & (all_ts.hour <= 20))
        )
        ts = all_ts[mask]
        seed, start_price, vol_per_bar, drift_base, avg_vol = 101, 520.0, 0.0014, 0.00003, 180_000.0
    elif instrument.asset_class == AssetClass.FUTURE:
        # Globex approximate session (Mon-Fri excluding 21:00-22:00 UTC maintenance)
        mask = (all_ts.day_of_week < 5) & (all_ts.hour != 21)
        ts = all_ts[mask]
        seed, start_price, vol_per_bar, drift_base, avg_vol = 202, 5250.0, 0.0012, 0.000012, 4_500.0
    else:
        # 24/7 crypto perpetuals
        ts = all_ts
        seed, start_price, vol_per_bar, drift_base, avg_vol = 303, 62_000.0, 0.0032, 0.00001, 350.0

    rng = np.random.default_rng(seed)
    n = len(ts)

    # Regime-switching drift (multi-week trending & mean-reverting regimes)
    regime_len = max(120, n // 24)
    regime_drifts = np.zeros(n, dtype=float)
    for start_i in range(0, n, regime_len):
        end_i = min(n, start_i + regime_len)
        regime_drifts[start_i:end_i] = drift_base + rng.choice([-1.2, 0.0, 1.5]) * (vol_per_bar * 0.12)

    shocks = rng.normal(loc=regime_drifts, scale=vol_per_bar, size=n)
    log_prices = np.log(start_price) + np.cumsum(shocks)
    closes = np.exp(log_prices)
    opens = np.empty(n, dtype=float)
    opens[0] = start_price
    opens[1:] = closes[:-1]

    wick_up = np.abs(rng.normal(0.0, vol_per_bar * 0.45, size=n))
    wick_dn = np.abs(rng.normal(0.0, vol_per_bar * 0.45, size=n))
    highs = np.maximum(opens, closes) * (1.0 + wick_up)
    lows = np.minimum(opens, closes) * (1.0 - wick_dn)
    volumes = np.maximum(1.0, rng.lognormal(mean=np.log(avg_vol), sigma=0.35, size=n))

    # Snap prices to valid tick_size
    tick = instrument.tick_size
    opens = np.round(opens / tick) * tick
    closes = np.round(closes / tick) * tick
    highs = np.maximum(np.maximum(opens, closes), np.round(highs / tick) * tick)
    lows = np.minimum(np.minimum(opens, closes), np.round(lows / tick) * tick)

    return standardize_ohlcv_df(
        pd.DataFrame(
            {
                "timestamp": ts,
                "open": opens,
                "high": highs,
                "low": lows,
                "close": closes,
                "volume": volumes,
            }
        )
    )


def main() -> int:
    settings = Settings()
    entries = load_watchlist(settings.watchlist_path)
    store = ParquetBarStore(settings.data_parquet_dir)
    csv_dir = Path("data_store/backtest_logs")
    csv_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    for entry in entries:
        inst = entry.instrument
        tf = entry.timeframe
        df = store.load_dataframe(inst, tf)
        data_source = "parquet_cache"
        if df.empty or len(df) < 5_000:
            df = _generate_2yr_15m_benchmark_bars(inst)
            store.save_bars(inst, tf, df, merge=False)
            data_source = "synthetic_2yr_benchmark"

        strategy = StarterDonchianATRStrategy(
            StarterDonchianATRConfig(
                timeframe=tf,
                entry_lookback=40,
                atr_period=14,
                atr_stop_multiplier=2.5,
                target_risk_pct=0.01,
            )
        )
        risk_cfg = RiskConfig(
            max_risk_per_trade_pct=0.01,
            max_position_notional_usd=100_000.0,
            max_portfolio_leverage=4.0,
            max_daily_loss_pct=0.03,
            duplicate_order_window_seconds=0,
        )
        bt_cfg = BacktestConfig(
            initial_capital=100_000.0,
            fill_on_next_open=True,
            max_lookback_window=100,
        )
        engine = BacktestEngine(strategy, RiskManager(risk_cfg), bt_cfg)
        result = engine.run(inst, df)
        result.export_trade_log_csv(csv_dir / f"{inst.symbol}_{tf}_trades.csv")

        s = result.summary()
        rows.append(
            {
                "Symbol": inst.symbol,
                "Asset": inst.asset_class.value,
                "Source": data_source,
                "Bars": len(df),
                "Return %": f"{s['total_return_pct']:+.2f}%",
                "CAGR %": f"{s['cagr_pct']:+.2f}%",
                "Max DD %": f"{s['max_drawdown_pct']:.2f}%",
                "Sharpe": f"{s['sharpe_ratio']:.2f}",
                "Win Rate": f"{s['win_rate_pct']:.1f}%",
                "PF": f"{s['profit_factor']:.2f}",
                "Trades": s["trade_count"],
                "Fees ($)": f"{s['total_fees']:.2f}",
                "Funding ($)": f"{s['total_funding']:+.2f}",
            }
        )

    table_df = pd.DataFrame(rows)
    print("\n" + "=" * 120)
    print("2-Year 15-Minute Historical Backtest Comparison (StarterDonchianATRStrategy, $100,000 Initial Capital)")
    print("=" * 120)
    print(table_df.to_string(index=False))
    print("=" * 120)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
