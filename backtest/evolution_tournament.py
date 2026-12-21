"""Autonomous Walk-Forward & Deflated-Sharpe Evolution Tournament (Revolutionary Step 5).

Uses the Numba LLVM-JIT portfolio simulator to evaluate candidate parameter/universe/exit
genomes across:
  1. In-Sample Discovery Split (first 67% of timeline)
  2. Strict Out-of-Sample Unseen Holdout Split (final 33% of timeline)
  3. Full-Horizon Stationary Block-Bootstrap Monte Carlo (95th-percentile MaxDD)
  4. Bailey & Lopez de Prado Deflated Sharpe Ratio (DSR) penalized by total trials evaluated.

SAFETY INVARIANT:
  Never auto-overwrites live production parameters. Exports a transparent JSON manifest
  (``config/evolution_manifest.json``) recommending challengers for ``ShadowArena`` ONLY
  when all OOS return, Profit Factor, Monte Carlo tail-drawdown, and DSR gates pass.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backtest.fast_jit import (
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
from core.models import standardize_ohlcv_df
from scripts.validate_partial_tp import jit_simulate_portfolio_partial_tp
from strategy.crypto_algos import _resample_ohlcv
from strategy.universe_rotator import jit_efficiency_ratio_series


@dataclass(frozen=True, slots=True)
class CandidateGenome:
    name: str
    st_multiplier: float = 3.5
    adx_threshold: float = 28.0
    max_exhaustion_er: float = 0.355
    partial_tp_r: float = 4.0
    partial_tp_frac: float = 0.20


@dataclass(frozen=True, slots=True)
class GenomeScorecard:
    genome: CandidateGenome
    full_return_pct: float
    full_max_dd_pct: float
    full_sharpe: float
    full_pf: float
    is_return_pct: float
    oos_return_pct: float
    oos_max_dd_pct: float
    oos_pf: float
    mc_p95_max_dd_pct: float
    deflated_sharpe: float
    trades: int


@dataclass(frozen=True, slots=True)
class EvolutionManifest:
    generated_at_utc: str
    pairs_evaluated: int
    bars_evaluated: int
    n_trials: int
    incumbent: GenomeScorecard
    top_challenger: GenomeScorecard | None
    shadow_promotion_recommended: bool
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at_utc": self.generated_at_utc,
            "pairs_evaluated": self.pairs_evaluated,
            "bars_evaluated": self.bars_evaluated,
            "n_trials": self.n_trials,
            "incumbent": asdict(self.incumbent),
            "top_challenger": asdict(self.top_challenger) if self.top_challenger is not None else None,
            "shadow_promotion_recommended": self.shadow_promotion_recommended,
            "rationale": self.rationale,
        }

    def save(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target


def DEFAULT_EVOLUTION_GENOMES() -> list[CandidateGenome]:
    return [
        CandidateGenome("incumbent_v2_er355_tp4r", st_multiplier=3.5, adx_threshold=28.0, max_exhaustion_er=0.355, partial_tp_r=4.0, partial_tp_frac=0.20),
        CandidateGenome("tight_st32_adx28_er355", st_multiplier=3.2, adx_threshold=28.0, max_exhaustion_er=0.355, partial_tp_r=4.0, partial_tp_frac=0.20),
        CandidateGenome("wide_st38_adx28_er355", st_multiplier=3.8, adx_threshold=28.0, max_exhaustion_er=0.355, partial_tp_r=4.0, partial_tp_frac=0.20),
        CandidateGenome("strict_adx30_st35_er355", st_multiplier=3.5, adx_threshold=30.0, max_exhaustion_er=0.355, partial_tp_r=4.0, partial_tp_frac=0.20),
        CandidateGenome("fast_adx26_st35_er350", st_multiplier=3.5, adx_threshold=26.0, max_exhaustion_er=0.350, partial_tp_r=4.0, partial_tp_frac=0.20),
        CandidateGenome("pure_runner_er360_notp", st_multiplier=3.5, adx_threshold=28.0, max_exhaustion_er=0.360, partial_tp_r=0.0, partial_tp_frac=0.0),
        CandidateGenome("climax_tp45r_20pct_er355", st_multiplier=3.5, adx_threshold=28.0, max_exhaustion_er=0.355, partial_tp_r=4.5, partial_tp_frac=0.20),
    ]


def run_evolution_tournament(
    dfs_by_symbol: dict[str, pd.DataFrame],
    *,
    incumbent: CandidateGenome | None = None,
    challengers: list[CandidateGenome] | None = None,
    eth_df: pd.DataFrame | None = None,
    btc_df: pd.DataFrame | None = None,
    oos_fraction: float = 0.33,
    mc_paths: int = 1_500,
    min_dsr: float = 0.65,
) -> EvolutionManifest:
    """Evaluate incumbent vs challenger genomes with strict In-Sample / Out-of-Sample + DSR gating."""
    cleaned = {
        s: standardize_ohlcv_df(df)
        for s, df in dfs_by_symbol.items()
        if df is not None and not df.empty and len(df) >= 240
    }
    if not cleaned:
        raise ValueError("run_evolution_tournament requires at least one symbol with >= 240 bars.")

    champ = incumbent or DEFAULT_EVOLUTION_GENOMES()[0]
    pool = challengers if challengers is not None else DEFAULT_EVOLUTION_GENOMES()[1:]
    all_genomes = [champ] + [g for g in pool if g.name != champ.name]
    n_trials = max(len(all_genomes), 10)

    all_ts = pd.DatetimeIndex(sorted({ts for df in cleaned.values() for ts in df["timestamp"]}))
    n_bars = len(all_ts)
    syms = sorted(cleaned.keys())
    m_pairs = len(syms)
    ts_to_col = pd.Series(np.arange(n_bars, dtype=np.int64), index=all_ts)
    split_idx = max(100, min(n_bars - 50, int(round(n_bars * (1.0 - oos_fraction)))))

    open_mat = np.zeros((m_pairs, n_bars), dtype=np.float64)
    high_mat = np.zeros((m_pairs, n_bars), dtype=np.float64)
    low_mat = np.zeros((m_pairs, n_bars), dtype=np.float64)
    close_mat = np.zeros((m_pairs, n_bars), dtype=np.float64)
    valid_mat = np.zeros((m_pairs, n_bars), dtype=np.bool_)
    vol_mat = np.full((m_pairs, n_bars), 0.55, dtype=np.float64)
    er72_mat = np.full((m_pairs, n_bars), 0.25, dtype=np.float64)

    pair_cache: list[dict[str, Any]] = []
    for p, sym in enumerate(syms):
        ltf = cleaned[sym]
        cols = ts_to_col.reindex(pd.DatetimeIndex(ltf["timestamp"])).to_numpy(dtype=np.int64)
        o = ltf["open"].to_numpy(np.float64)
        h = ltf["high"].to_numpy(np.float64)
        l = ltf["low"].to_numpy(np.float64)
        c = ltf["close"].to_numpy(np.float64)

        htf = _resample_ohlcv(ltf, "4h", drop_incomplete=False).reset_index(drop=True)
        hh, hl, hc = htf["high"].to_numpy(np.float64), htf["low"].to_numpy(np.float64), htf["close"].to_numpy(np.float64)
        htf_adx = jit_adx(hh, hl, hc, 14)
        htf_bias = np.where(jit_ema(hc, 10) > jit_ema(hc, 30), 1, -1).astype(np.int8)
        ltf_end_ns = (ltf["timestamp"] + pd.Timedelta(hours=1)).astype("int64").to_numpy()
        htf_end_ns = (htf["timestamp"] + pd.Timedelta(hours=4)).astype("int64").to_numpy()
        htf_idx = (np.searchsorted(htf_end_ns, ltf_end_ns, side="right") - 1).astype(np.int64)

        open_mat[p, cols], high_mat[p, cols], low_mat[p, cols], close_mat[p, cols] = o, h, l, c
        valid_mat[p, cols] = True
        vol_mat[p, cols] = jit_realized_ann_vol(c, 48, 8760.0)
        er72_mat[p, cols] = jit_efficiency_ratio_series(c, 72)

        last_c = c[0]
        for t in range(n_bars):
            if valid_mat[p, t]:
                last_c = close_mat[p, t]
            else:
                close_mat[p, t] = last_c

        rmax22, rmin22 = jit_rolling_extrema(h, l, 22)
        pair_cache.append(
            {
                "cols": cols,
                "h": h,
                "l": l,
                "c": c,
                "atr14": jit_atr(h, l, c, 14),
                "ema20": jit_ema(c, 20),
                "atr22": jit_atr(h, l, c, 22),
                "rmax22": rmax22,
                "rmin22": rmin22,
                "hh": hh,
                "hl": hl,
                "hc": hc,
                "htf_adx": htf_adx,
                "htf_bias": htf_bias,
                "htf_idx": htf_idx,
            }
        )

    alt_scale = np.ones(n_bars, dtype=np.float64)
    if eth_df is not None and btc_df is not None and not eth_df.empty and not btc_df.empty:
        e_clean = standardize_ohlcv_df(eth_df).set_index("timestamp")["close"]
        b_clean = standardize_ohlcv_df(btc_df).set_index("timestamp")["close"]
        ratio = (e_clean / b_clean).dropna()
        if len(ratio) >= 240:
            r_4h = ratio.resample("4h").last().dropna()
            dom_4h = pd.Series(
                np.where(r_4h < r_4h.ewm(span=50, adjust=False).mean() * 0.998, 0.50, 1.0),
                index=r_4h.index + pd.Timedelta(hours=4),
            )
            alt_scale = dom_4h.reindex(all_ts + pd.Timedelta(hours=1), method="ffill").fillna(1.0).to_numpy(np.float64)

    scorecards: list[GenomeScorecard] = []
    for g in all_genomes:
        es_mat = np.zeros((m_pairs, n_bars), dtype=np.int8)
        ep_mat = np.zeros((m_pairs, n_bars), dtype=np.int8)
        estop_mat = np.zeros((m_pairs, n_bars), dtype=np.float64)
        exm_mat = np.zeros((m_pairs, n_bars), dtype=np.int8)
        adx_mat = np.zeros((m_pairs, n_bars), dtype=np.float64)

        for p, pc in enumerate(pair_cache):
            ltf_st, ltf_dir = jit_supertrend(pc["h"], pc["l"], pc["c"], 10, g.st_multiplier)
            _, htf_st_dir = jit_supertrend(pc["hh"], pc["hl"], pc["hc"], 10, g.st_multiplier)
            es, ep, estop, exm, adx_s = _jit_build_pair_signals(
                pc["c"],
                ltf_st,
                ltf_dir,
                pc["atr14"],
                pc["ema20"],
                pc["atr22"],
                pc["rmax22"],
                pc["rmin22"],
                htf_st_dir,
                pc["htf_adx"],
                pc["htf_bias"],
                pc["htf_idx"],
                g.adx_threshold,
            )
            cols = pc["cols"]
            es_mat[p, cols] = es
            ep_mat[p, cols] = ep
            estop_mat[p, cols] = estop
            exm_mat[p, cols] = exm
            adx_mat[p, cols] = adx_s

        if g.max_exhaustion_er < 1.0:
            es_mat[er72_mat > g.max_exhaustion_er] = 0

        eq_full, tr_full, n_tr, _ = jit_simulate_portfolio_partial_tp(
            open_mat, high_mat, low_mat, close_mat, valid_mat,
            es_mat, ep_mat, estop_mat, exm_mat, adx_mat, vol_mat, alt_scale,
            g.partial_tp_r, g.partial_tp_frac, g.partial_tp_r > 0.0, 0.0003, 0.00065,
        )
        # Strict unseen OOS slice simulation (starting fresh $1,000 capital at split_idx)
        eq_oos, tr_oos, _, _ = jit_simulate_portfolio_partial_tp(
            open_mat[:, split_idx:], high_mat[:, split_idx:], low_mat[:, split_idx:],
            close_mat[:, split_idx:], valid_mat[:, split_idx:],
            es_mat[:, split_idx:], ep_mat[:, split_idx:], estop_mat[:, split_idx:],
            exm_mat[:, split_idx:], adx_mat[:, split_idx:], vol_mat[:, split_idx:], alt_scale[split_idx:],
            g.partial_tp_r, g.partial_tp_frac, g.partial_tp_r > 0.0, 0.0003, 0.00065,
        )

        full_ret = (float(eq_full[-1]) - 1000.0) / 10.0
        is_ret = (float(eq_full[split_idx]) - 1000.0) / 10.0
        oos_ret = (float(eq_oos[-1]) - 1000.0) / 10.0

        pks_f = np.maximum.accumulate(eq_full)
        full_dd = float(np.max((pks_f - eq_full) / np.where(pks_f > 0, pks_f, 1.0))) * 100.0
        pks_o = np.maximum.accumulate(eq_oos)
        oos_dd = float(np.max((pks_o - eq_oos) / np.where(pks_o > 0, pks_o, 1.0))) * 100.0

        step = max(1, min(24, n_bars // 40))
        d_eq = eq_full[::step]
        dr = np.diff(d_eq) / np.where(d_eq[:-1] > 0, d_eq[:-1], 1.0)
        sd = float(np.std(dr, ddof=1)) if len(dr) > 2 else 0.0
        ann_factor = 8760.0 / float(step)
        shp = float((np.mean(dr) / sd) * math.sqrt(ann_factor)) if sd > 1e-12 else 0.0

        def _pf(arr: np.ndarray) -> float:
            w = arr[arr > 0.0]
            ls = np.abs(arr[arr <= 0.0])
            return float(np.sum(w) / np.sum(ls)) if len(ls) > 0 and np.sum(ls) > 0 else (9.99 if len(w) > 0 else 0.0)

        mc = stationary_block_bootstrap_mc(eq_full, subsample_step=step, n_paths=mc_paths, avg_block_len=10.0)
        dsr = deflated_sharpe_ratio(dr, n_trials=n_trials)

        scorecards.append(
            GenomeScorecard(
                genome=g,
                full_return_pct=round(full_ret, 2),
                full_max_dd_pct=round(full_dd, 2),
                full_sharpe=round(shp, 2),
                full_pf=round(_pf(tr_full), 3),
                is_return_pct=round(is_ret, 2),
                oos_return_pct=round(oos_ret, 2),
                oos_max_dd_pct=round(oos_dd, 2),
                oos_pf=round(_pf(tr_oos), 3),
                mc_p95_max_dd_pct=round(mc.p95_max_dd_pct, 2),
                deflated_sharpe=round(dsr, 4),
                trades=int(n_tr),
            )
        )

    inc_card = scorecards[0]
    chall_cards = sorted(
        scorecards[1:],
        key=lambda sc: (sc.oos_return_pct, sc.deflated_sharpe, -sc.mc_p95_max_dd_pct),
        reverse=True,
    )
    top_chall = chall_cards[0] if chall_cards else None

    promote = False
    if top_chall is not None:
        beats_oos = top_chall.oos_return_pct > inc_card.oos_return_pct and top_chall.oos_pf >= inc_card.oos_pf
        safe_dd = top_chall.mc_p95_max_dd_pct <= inc_card.mc_p95_max_dd_pct + 2.0
        passes_dsr = top_chall.deflated_sharpe >= min_dsr
        promote = bool(beats_oos and safe_dd and passes_dsr)
        if promote:
            rationale = (
                f"Challenger '{top_chall.genome.name}' beat incumbent strictly OOS "
                f"({top_chall.oos_return_pct:+.1f}% vs {inc_card.oos_return_pct:+.1f}%, DSR={top_chall.deflated_sharpe:.3f}) "
                "-> eligible for ShadowArena promotion."
            )
        else:
            rationale = (
                f"Incumbent '{inc_card.genome.name}' held: OOS={inc_card.oos_return_pct:+.1f}% "
                f"(Sharpe={inc_card.full_sharpe:.2f}, DSR={inc_card.deflated_sharpe:.3f})."
            )
    else:
        rationale = "No challenger genomes provided."

    return EvolutionManifest(
        generated_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        pairs_evaluated=m_pairs,
        bars_evaluated=n_bars,
        n_trials=n_trials,
        incumbent=inc_card,
        top_challenger=top_chall,
        shadow_promotion_recommended=promote,
        rationale=rationale,
    )
