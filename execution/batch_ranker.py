"""Top-of-Hour Cross-Sectional Signal Batch Ranker.

Collects simultaneous closed-candle signals over a short micro-batch window (e.g. 1.2s),
ranks candidates descending by ``MetaLabeler P(win)``, low toxicity, tight spread, and 4h ADX,
and dispatches slot reservation in strict conviction order before concurrent execution.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any

import pandas as pd

from core.models import Bar, MicrostructureState, OrderResult, Signal

logger = logging.getLogger(__name__)


def score_entry_signal(
    signal_obj: Signal,
    micro: MicrostructureState | None,
    *,
    bandit_mult: float = 1.0,
) -> tuple[float, float, float, float]:
    """Rank simultaneous bar-close signals by calibrated meta_prob (if active) or 4h ADX * bandit_mult (3Y Champion)."""
    meta = signal_obj.metadata or {}
    b_mult = max(0.1, float(bandit_mult))
    htf_adx = float(meta.get("htf_adx") or meta.get("adx") or 0.0)
    er72 = float(meta.get("er72", 0.20))
    coil_freshness = max(0.0, 1.0 - er72)
    tox = micro.toxicity_score if micro is not None else 0.0
    sprd = micro.spread_bps if micro is not None else 0.0

    if "meta_prob" in meta:
        primary = float(meta["meta_prob"]) * b_mult
        secondary = htf_adx if htf_adx > 0.0 else coil_freshness
        return (round(primary, 4), round(secondary, 2), round(-tox, 3), round(-sprd, 2))

    # Unfiltered MultiPod v2: rank by 4h ADX * Bandit conviction first (matching 3-Year Champion fast_jit.py),
    # then coil freshness (1 - ER72), low L2 toxicity, and tight spread.
    adx_conviction = ((htf_adx if htf_adx > 0.0 else 25.0) / 100.0) * b_mult
    return (round(adx_conviction, 4), round(coil_freshness, 3), round(-tox, 3), round(-sprd, 2))


class SignalBatchRanker:
    """Micro-batches concurrent bar-close entry signals so top-conviction setups reserve slots first."""

    def __init__(self, *, window_seconds: float = 1.2) -> None:
        self._window = max(0.0, float(window_seconds))
        self._queue: list[dict[str, Any]] = []
        self._task: asyncio.Task[Any] | None = None

    @property
    def window_seconds(self) -> float:
        return self._window

    async def submit(
        self,
        *,
        symbol: str,
        bar: Bar,
        entry_df: pd.DataFrame,
        signal_obj: Signal,
        t_sig_ns: int,
        score: tuple[float, float, float, float],
        execute_fn: Callable[..., Awaitable[OrderResult | None]],
    ) -> OrderResult | None:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[OrderResult | None] = loop.create_future()
        self._queue.append(
            {
                "symbol": symbol,
                "bar": bar,
                "entry_df": entry_df,
                "signal_obj": signal_obj,
                "t_sig_ns": t_sig_ns,
                "score": score,
                "future": fut,
                "execute_fn": execute_fn,
            }
        )
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._flush(), name="flush_signal_batch")
        return await fut

    async def _flush(self) -> None:
        await asyncio.sleep(self._window)
        batch = list(self._queue)
        self._queue.clear()
        if not batch:
            return
        batch.sort(key=lambda x: x["score"], reverse=True)
        if len(batch) > 1:
            ranked_str = ", ".join(f"{b['symbol']}(p={b['score'][0]:.2f})" for b in batch)
            logger.info("Ranked %d concurrent signals: %s", len(batch), ranked_str)

        ready_events = [asyncio.Event() for _ in batch]

        async def _run_one(idx: int, item: dict[str, Any]) -> None:
            if idx > 0:
                await ready_events[idx - 1].wait()
            try:
                res = await item["execute_fn"](
                    bar=item["bar"],
                    entry_df=item["entry_df"],
                    signal_obj=item["signal_obj"],
                    t_sig_ns=item["t_sig_ns"],
                    slot_reserved_event=ready_events[idx],
                )
                if not item["future"].done():
                    item["future"].set_result(res)
            except Exception as exc:
                ready_events[idx].set()
                if not item["future"].done():
                    item["future"].set_exception(exc)

        await asyncio.gather(*(_run_one(i, it) for i, it in enumerate(batch)), return_exceptions=True)
