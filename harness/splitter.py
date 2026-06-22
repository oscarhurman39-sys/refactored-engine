"""
Data splitters for out-of-sample testing and walk-forward validation.

Walk-forward validation is the gold standard: parameters are fitted on the
training fold and evaluated *exactly once* on the unseen test fold. Fitting
on all data and then backtesting on all data is data leakage.
"""

from __future__ import annotations

import pandas as pd


def train_test_split(
    data: pd.DataFrame, train_frac: float = 0.70
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data into a training slice and a held-out test slice.

    train_frac=0.70 means the first 70% of dates form the training set.
    The split is strictly temporal — no shuffling.
    """
    if not 0 < train_frac < 1:
        raise ValueError("train_frac must be in (0, 1)")
    cutoff = int(len(data) * train_frac)
    return data.iloc[:cutoff].copy(), data.iloc[cutoff:].copy()


class WalkForwardSplitter:
    """
    Generates expanding-window (anchored) train/test folds.

    Each fold expands the training window by one test period.
    The test periods are non-overlapping and cover the entire dataset
    after the initial training window.

    Parameters
    ----------
    n_splits : int
        Number of folds.
    min_train_frac : float
        Minimum fraction of data required for the first training window.
    """

    def __init__(self, n_splits: int = 5, min_train_frac: float = 0.50):
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        self.n_splits = n_splits
        self.min_train_frac = min_train_frac

    def split(
        self, data: pd.DataFrame
    ) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
        """
        Returns list of (train, test) DataFrames.
        Training windows are anchored at the start (expanding).
        """
        n = len(data)
        min_train = int(n * self.min_train_frac)
        remaining = n - min_train
        if remaining <= 0:
            raise ValueError("Not enough data for walk-forward splits.")

        test_size = remaining // self.n_splits
        if test_size < 5:
            raise ValueError(
                f"Test fold too small ({test_size} rows). "
                "Reduce n_splits or min_train_frac."
            )

        folds = []
        for i in range(self.n_splits):
            train_end = min_train + i * test_size
            test_end = train_end + test_size
            if test_end > n:
                test_end = n
            train = data.iloc[:train_end].copy()
            test = data.iloc[train_end:test_end].copy()
            if len(test) > 0:
                folds.append((train, test))
        return folds
