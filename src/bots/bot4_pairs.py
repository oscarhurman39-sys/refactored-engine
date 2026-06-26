"""
Bot 4 — Pairs / Statistical Arbitrage (Market-Neutral)

Uses XLE (Energy Select SPDR) and XOP (Oil & Gas Exploration ETF) as a
naturally cointegrated pair in the same sector.

Engle-Granger cointegration test verifies the relationship on the train split.
Spread z-score > +2 → short spread (short A, long B).
Spread z-score < -2 → long spread (long A, short B).
Exit when |z-score| < 0.5.

Market-neutral: long and short legs cancel out broad market exposure.
Wins when: the historical relationship holds.
Dies when: the relationship breaks (regime change, corporate event).
"""
import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from statsmodels.tsa.stattools import coint


def _compute_spread(price_a: pd.Series, price_b: pd.Series,
                    hedge_ratio: float) -> pd.Series:
    return price_a - hedge_ratio * price_b


def _zscore(spread: pd.Series, window: int = 60) -> pd.Series:
    mean = spread.rolling(window).mean()
    std = spread.rolling(window).std()
    return (spread - mean) / std.replace(0, np.nan)


def estimate_hedge_ratio(price_a: pd.Series, price_b: pd.Series) -> float:
    """OLS regression of A on B to find the hedge ratio."""
    model = OLS(price_a.values, add_constant(price_b.values)).fit()
    return float(model.params[1])


def test_cointegration(price_a: pd.Series, price_b: pd.Series) -> dict:
    """Engle-Granger cointegration test. Returns test stat, p-value, and verdict."""
    score, pvalue, _ = coint(price_a, price_b)
    return {
        "test_stat": round(float(score), 4),
        "p_value": round(float(pvalue), 4),
        "cointegrated": pvalue < 0.05,
    }


def generate_signals(price_a: pd.Series, price_b: pd.Series,
                     entry_z: float = 2.0,
                     exit_z: float = 0.5,
                     zscore_window: int = 60,
                     hedge_ratio: float | None = None) -> tuple[pd.Series, pd.Series]:
    """
    Returns (signal_a, signal_b): +1 long, -1 short, 0 flat.
    The two signals are combined so the pair is always market-neutral.

    If hedge_ratio is None, it is estimated from the full price history
    (note: for proper out-of-sample testing, estimate on the train set and
    pass it in here).
    """
    price_a, price_b = price_a.align(price_b, join="inner")

    if hedge_ratio is None:
        hedge_ratio = estimate_hedge_ratio(price_a, price_b)

    spread = _compute_spread(price_a, price_b, hedge_ratio)
    z = _zscore(spread, zscore_window)

    sig_a = pd.Series(0.0, index=price_a.index)
    sig_b = pd.Series(0.0, index=price_b.index)

    in_trade = 0  # +1 = long spread, -1 = short spread

    for i in range(1, len(z)):
        zi = z.iloc[i - 1]  # use previous bar's z-score (anti-look-ahead)
        if np.isnan(zi):
            continue

        if in_trade == 0:
            if zi > entry_z:
                in_trade = -1   # spread too high → short A, long B
            elif zi < -entry_z:
                in_trade = 1    # spread too low → long A, short B
        else:
            if abs(zi) < exit_z:
                in_trade = 0

        sig_a.iloc[i] = float(in_trade)
        sig_b.iloc[i] = float(-in_trade)

    return sig_a.rename("Bot4_A"), sig_b.rename("Bot4_B")


def run_pairs_backtest(price_a: pd.Series, price_b: pd.Series,
                       commission: float = 0.001,
                       slippage_bps: float = 5.0,
                       initial_capital: float = 10_000.0,
                       **kwargs) -> dict:
    """
    Runs the pairs backtest; returns combined equity curve.
    Capital is split equally between the two legs.
    """
    from src.harness import run_backtest

    sig_a, sig_b = generate_signals(price_a, price_b, **kwargs)

    half = initial_capital / 2
    res_a = run_backtest(price_a, sig_a, commission, slippage_bps, half)
    res_b = run_backtest(price_b, sig_b, commission, slippage_bps, half)

    # Align and combine
    eq_a, eq_b = res_a["equity"].align(res_b["equity"], join="inner")
    combined_equity = eq_a + eq_b

    combined_returns = combined_equity.pct_change().fillna(0.0)
    combined_position = (res_a["position"].abs() + res_b["position"].abs()) / 2

    return {
        "equity": combined_equity,
        "net_returns": combined_returns,
        "position": combined_position,
        "name": "Bot4_Pairs",
    }
