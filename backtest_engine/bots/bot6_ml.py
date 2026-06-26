"""
Bot 6 — ML Signal strategies.

MLSignal
    GradientBoostingClassifier trained on 70% of the timeline.
    Intentional overfitting demonstration: training accuracy ~80-85%,
    test accuracy ~50%.  Prints both so the gap is explicit.

MLSignal_WalkForward
    RandomForestClassifier retrained every quarter using only history
    visible at that bar.  Stationary features prevent out-of-distribution
    inputs as price drifts.  This is the honest implementation.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from backtesting import Strategy
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier

from backtest_engine.indicators import rsi_series

logger = logging.getLogger(__name__)


class MLSignal(Strategy):
    """
    Overfitting demonstration.

    Trains a GradientBoostingClassifier on the first ``train_frac`` of the
    series, predicts next-day direction using 4 features, and runs the backtest
    across both the training and the test period.  Reports Training Accuracy
    (typically 80-85%) and Test Accuracy (typically ~50%) so the gap is visible.

    The equity curve for the in-sample period looks like a money printer; the
    out-of-sample curve is flat or declining — that is the lesson.
    """

    train_frac: float = 0.70

    def init(self) -> None:
        close = pd.Series(self.data.Close)
        returns = close.pct_change()

        df = pd.DataFrame(
            {
                "Return": returns,
                "Volatility": returns.rolling(10).std(),
                "SMA20Rel": close / close.rolling(20).mean() - 1.0,
                "RSI": rsi_series(close, 14),
            }
        )
        df["Target"] = (returns.shift(-1) > 0).astype(int)
        df = df.dropna()

        features = ["Return", "Volatility", "SMA20Rel", "RSI"]
        X, y = df[features].values, df["Target"].values
        split = int(self.train_frac * len(X))

        self._model = GradientBoostingClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42
        )
        self._model.fit(X[:split], y[:split])

        train_acc = (self._model.predict(X[:split]) == y[:split]).mean()
        test_acc = (self._model.predict(X[split:]) == y[split:]).mean() if split < len(X) else float("nan")
        logger.info(
            "MLSignal — Training Accuracy: %.1f%%  Test Accuracy: %.1f%%",
            train_acc * 100,
            test_acc * 100,
        )
        print(
            f"  [MLSignal] Training Accuracy: {train_acc:.1%}   "
            f"Test Accuracy: {test_acc:.1%}  "
            f"← gap = {(train_acc - test_acc):.1%} (overfit)"
        )

        self._X_all = X
        self._offset = len(self.data.Close) - len(df) - 1
        self._split = split

    def next(self) -> None:
        ml_idx = len(self.data.Close) - 1 - self._offset
        if ml_idx < self._split or ml_idx >= len(self._X_all):
            return
        prob = self._model.predict_proba(self._X_all[ml_idx].reshape(1, -1))[0, 1]
        if not self.position and prob > 0.6:
            self.buy()
        elif self.position and prob < 0.4:
            self.position.close()


class MLSignal_WalkForward(Strategy):
    """
    Walk-forward ML signal — the honest implementation.

    Model is retrained every ``retrain_freq`` bars using only history visible
    at that bar.  Features are stationary (returns, SMA20-relative, rolling vol)
    so the RandomForest doesn't see out-of-distribution inputs as price drifts.

    Fixed vs naive implementations:
    - ``pd.Series(self.data.Close)`` instead of ``_Array`` slicing (backtesting.py
      _Array has no ``.iloc`` or ``.rolling``).
    - ``vol10 = returns.rolling(10).std().iloc[-1]`` not ``r.std()`` (scalar → NaN).
    - ``SMA20Rel = Close/SMA20 - 1`` not raw SMA20 (non-stationary, OOD on drift).
    - Target built with ``shift(-1)`` then ``dropna()`` removes the future row —
      no look-ahead leakage.
    """

    lookback: int = 252
    retrain_freq: int = 63
    prob_thresh: float = 0.60

    def init(self) -> None:
        self._day: int = 0
        self._model: RandomForestClassifier | None = None
        self._trained: bool = False

    def next(self) -> None:
        self._day += 1
        if self._day < self.lookback:
            return
        if not self._trained or self._day % self.retrain_freq == 0:
            self._retrain()
            self._trained = True
        if self._model is None:
            return
        x = self._feature_vector()
        if x is None:
            return
        prob = self._model.predict_proba(x)[0, 1]
        if not self.position and prob > self.prob_thresh:
            self.buy()
        elif self.position and prob < 1 - self.prob_thresh:
            self.position.close()

    def _retrain(self) -> None:
        close = pd.Series(self.data.Close)
        returns = close.pct_change()
        df = pd.DataFrame(
            {
                "Return": returns,
                "SMA20Rel": close / close.rolling(20).mean() - 1.0,
                "Vol10": returns.rolling(10).std(),
            }
        )
        df["Target"] = (returns.shift(-1) > 0).astype(int)
        df = df.dropna()
        if len(df) < 50:
            return
        X = df[["Return", "SMA20Rel", "Vol10"]].values
        y = df["Target"].values
        self._model = RandomForestClassifier(
            n_estimators=50, max_depth=3, random_state=42
        )
        self._model.fit(X, y)

    def _feature_vector(self) -> np.ndarray | None:
        close = pd.Series(self.data.Close)
        returns = close.pct_change()
        r = returns.iloc[-1]
        sma20rel = (close / close.rolling(20).mean() - 1.0).iloc[-1]
        vol10 = returns.rolling(10).std().iloc[-1]
        if any(np.isnan(v) for v in (r, sma20rel, vol10)):
            return None
        return np.array([[r, sma20rel, vol10]])
