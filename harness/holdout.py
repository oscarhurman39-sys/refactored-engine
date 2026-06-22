"""
Hold-out set guard.

The last 30% of data is locked. Strategy development and parameter search
may only touch .dev. The hold-out is released exactly once via .final_eval().

Discipline enforced by API design: the hold-out slice is never a public
attribute. The only path to it is through .final_eval(), which:
  - errors on a second call (no peeking twice)
  - prints the number of dev evaluations logged before the unlock
"""

from __future__ import annotations

import sys
from typing import Callable

import pandas as pd

from .costs import CostModel, DEFAULT_COST
from .engine import Backtest, BacktestResult


class HoldOut:
    """
    Splits data into a development set (first 70%) and a locked hold-out
    (last 30%).

    Parameters
    ----------
    data : pd.DataFrame
        Full OHLCV dataset.
    holdout_frac : float
        Fraction reserved as hold-out (default 0.30).
    label : str
        Name used in printed output.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        holdout_frac: float = 0.30,
        label: str = "dataset",
    ) -> None:
        if not 0 < holdout_frac < 1:
            raise ValueError("holdout_frac must be in (0, 1)")

        cutoff = int(len(data) * (1 - holdout_frac))
        if cutoff < 30:
            raise ValueError("Development set too small after hold-out split.")

        self._dev: pd.DataFrame = data.iloc[:cutoff].copy()
        self._holdout: pd.DataFrame = data.iloc[cutoff:].copy()
        self._holdout_frac = holdout_frac
        self._label = label
        self._eval_count: int = 0
        self._consumed: bool = False

        print(
            f"[HoldOut] '{label}': {len(self._dev)} dev bars "
            f"({1-holdout_frac:.0%}) | {len(self._holdout)} hold-out bars "
            f"({holdout_frac:.0%}). "
            f"Hold-out locked until .final_eval()."
        )

    # ------------------------------------------------------------------
    # Public interface — development side
    # ------------------------------------------------------------------

    @property
    def dev(self) -> pd.DataFrame:
        """Development data. Safe to use freely for strategy/param research."""
        return self._dev

    @property
    def eval_count(self) -> int:
        """Number of (strategy, param) configs logged against dev data."""
        return self._eval_count

    def log_eval(self) -> None:
        """
        Call once per (strategy, param) configuration tested on dev data.
        Keeps an honest count of how many configs were tried before final eval.
        """
        self._eval_count += 1

    # ------------------------------------------------------------------
    # Hold-out gate — call exactly once
    # ------------------------------------------------------------------

    def final_eval(
        self,
        strategy: Callable[[pd.DataFrame], pd.Series],
        cost_model: CostModel = DEFAULT_COST,
        initial_capital: float = 100_000.0,
        label: str = "Final",
    ) -> BacktestResult:
        """
        Run strategy against the locked hold-out set. One-shot only.

        Raises RuntimeError on a second call — 'no peeking twice'.
        Prints the total number of dev evaluations logged before unlock.
        """
        if self._consumed:
            raise RuntimeError(
                "Hold-out already consumed — no peeking twice. "
                "The moment you look at hold-out performance to make another "
                "decision, it becomes in-sample."
            )

        self._consumed = True

        print(
            f"\n[HoldOut] UNLOCKING hold-out for '{self._label}'."
            f"\n          Configs tested on dev before this call: {self._eval_count}"
            f"\n          Hold-out period: {self._holdout.index[0].date()} "
            f"→ {self._holdout.index[-1].date()} ({len(self._holdout)} bars)"
        )
        if self._eval_count > 50:
            print(
                f"  WARNING: {self._eval_count} configs tested — high multiple-comparison "
                f"risk. Hold-out result may still be inflated."
            )

        bt = Backtest(
            self._holdout,
            strategy,
            cost_model=cost_model,
            initial_capital=initial_capital,
            label=label,
        )
        return bt.run()
