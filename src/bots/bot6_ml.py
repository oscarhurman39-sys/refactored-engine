"""
Bot 6 — ML Signal (the seductive, dangerous one)

Features: lagged returns, RSI, MACD histogram, rolling vol, price-to-MA ratio.
Target: next-day direction (1 = up, 0 = down).

Walk-forward validation with a rolling training window explicitly shows the
train vs test performance gap — demonstrating overfitting on daily public data.

Model: GradientBoostingClassifier (powerful enough to overfit convincingly).
Also reports LogisticRegression results as a sanity baseline.

Wins when: ... rarely, on free daily data.
Dies when: overfitting. The whole point is to show *how* it fools you.
"""
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _macd_hist(close: pd.Series,
               fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    sig = macd.ewm(span=signal, adjust=False).mean()
    return macd - sig


def build_features(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Construct feature matrix.  All features use only data available *before*
    the prediction date — returns are lagged, indicators use prices up to t-1.
    """
    close = prices["close"]

    feats = pd.DataFrame(index=close.index)

    # Lagged returns
    for lag in [1, 2, 3, 5, 10]:
        feats[f"ret_{lag}d"] = close.pct_change(lag).shift(1)

    # Momentum
    feats["rsi_14"] = _rsi(close).shift(1)
    feats["macd_hist"] = _macd_hist(close).shift(1)

    # Volatility ratio (recent vol / longer vol)
    feats["vol_5"] = close.pct_change().rolling(5).std().shift(1)
    feats["vol_20"] = close.pct_change().rolling(20).std().shift(1)
    feats["vol_ratio"] = feats["vol_5"] / feats["vol_20"].replace(0, np.nan)

    # Price relative to MAs
    feats["price_to_50ma"] = (close / close.rolling(50).mean() - 1).shift(1)
    feats["price_to_200ma"] = (close / close.rolling(200).mean() - 1).shift(1)

    # Target: next-day direction (1=up, 0=down) — never shifted, this IS the future
    feats["target"] = (close.pct_change().shift(-1) > 0).astype(int)

    return feats.dropna()


def run_walk_forward(
    prices: pd.DataFrame,
    train_days: int = 504,   # ~2 years
    test_days: int = 63,     # ~1 quarter
    model_type: str = "gbm",
) -> dict:
    """
    Rolling walk-forward backtest.  Trains on `train_days` bars, predicts
    the next `test_days` bars, then slides forward.

    Returns a dict with signals Series, train accuracies, test accuracies,
    and the final equity-like summary.  Overfitting shows as large train-test gap.
    """
    feats_all = build_features(prices)
    feature_cols = [c for c in feats_all.columns if c != "target"]
    close = prices["close"].reindex(feats_all.index)

    signals = pd.Series(0.0, index=feats_all.index, name="Bot6_ML")
    train_accs, test_accs = [], []

    idx = 0
    while idx + train_days + test_days <= len(feats_all):
        train = feats_all.iloc[idx: idx + train_days]
        test = feats_all.iloc[idx + train_days: idx + train_days + test_days]

        X_train = train[feature_cols].values
        y_train = train["target"].values
        X_test = test[feature_cols].values
        y_test = test["target"].values

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if model_type == "gbm":
                clf = GradientBoostingClassifier(
                    n_estimators=200, max_depth=3, learning_rate=0.05,
                    subsample=0.8, random_state=42
                )
            else:
                clf = LogisticRegression(max_iter=500, C=0.1, random_state=42)

            clf.fit(X_train_s, y_train)

        train_pred = clf.predict(X_train_s)
        test_pred = clf.predict(X_test_s)

        train_accs.append(accuracy_score(y_train, train_pred))
        test_accs.append(accuracy_score(y_test, test_pred))

        # Signal: +1 if model predicts up, 0 if down
        proba = clf.predict_proba(X_test_s)[:, 1]
        test_signals = pd.Series((proba > 0.5).astype(float),
                                  index=test.index)
        signals.update(test_signals)

        idx += test_days

    return {
        "signals": signals,
        "train_acc": np.mean(train_accs),
        "test_acc": np.mean(test_accs),
        "train_acc_series": train_accs,
        "test_acc_series": test_accs,
        "overfit_gap": np.mean(train_accs) - np.mean(test_accs),
    }


def generate_signals(prices: pd.DataFrame,
                     result: dict | None = None,
                     model_type: str = "gbm") -> pd.Series:
    """Return the signal series, reusing a pre-computed walk-forward result if given."""
    if result is None:
        result = run_walk_forward(prices, model_type=model_type)
    return result["signals"].rename("Bot6_ML")


def overfitting_report(prices: pd.DataFrame,
                       gbm_result: dict | None = None,
                       lr_result: dict | None = None) -> None:
    """Print the train vs test accuracy gap. Accepts pre-computed results to avoid re-running."""
    if gbm_result is None:
        gbm_result = run_walk_forward(prices, model_type="gbm")
    if lr_result is None:
        lr_result = run_walk_forward(prices, model_type="lr")

    print("\n=== Bot 6 Overfitting Diagnosis ===")
    print(f"{'Model':<25} {'Train Acc':>10} {'Test Acc':>10} {'Gap':>8}")
    print("-" * 55)
    for name, r in [("GradientBoosting", gbm_result), ("LogisticRegression", lr_result)]:
        print(f"{name:<25} {r['train_acc']:>9.1%} {r['test_acc']:>9.1%} {r['overfit_gap']:>+7.1%}")
    print()
    print("Takeaway: train accuracy looks decent; test accuracy is near 50% (coin-flip).")
    print("This is the hallmark of overfitting on noisy daily return data.")
