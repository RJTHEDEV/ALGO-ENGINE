"""Unit tests for Revolutionary Step 5: Autonomous Walk-Forward & Deflated-Sharpe Evolution Tournament."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from backtest.evolution_tournament import CandidateGenome, run_evolution_tournament


def _trend_df(n: int = 500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    steps = 0.0015 + 0.014 * np.sin(np.linspace(0, 12 * np.pi, n)) + rng.normal(0.0, 0.005, size=n)
    c = 100.0 * np.exp(np.cumsum(steps))
    o = np.roll(c, 1)
    o[0] = c[0]
    sp = c * 0.008
    return pd.DataFrame(
        {
            "timestamp": [t0 + timedelta(hours=i) for i in range(n)],
            "open": o,
            "high": np.maximum(o, c) + sp,
            "low": np.minimum(o, c) - sp,
            "close": c,
            "volume": np.full(n, 2_000.0),
        }
    )


def test_evolution_tournament_evaluates_oos_and_saves_manifest(tmp_path: Path) -> None:
    dfs = {"MNTUSDT": _trend_df(500, 1), "WLDUSDT": _trend_df(500, 2), "SUIUSDT": _trend_df(500, 3)}
    inc = CandidateGenome("incumbent", st_multiplier=2.5, adx_threshold=18.0, max_exhaustion_er=0.50)
    ch1 = CandidateGenome("overly_strict", st_multiplier=5.0, adx_threshold=45.0, max_exhaustion_er=0.25)

    manifest = run_evolution_tournament(dfs, incumbent=inc, challengers=[ch1], mc_paths=300)
    assert manifest.pairs_evaluated == 3
    assert manifest.incumbent.genome.name == "incumbent"
    assert manifest.top_challenger is not None
    assert not manifest.shadow_promotion_recommended

    out_path = manifest.save(tmp_path / "evolution_manifest.json")
    assert out_path.exists()
