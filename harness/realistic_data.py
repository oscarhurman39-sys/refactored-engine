"""
Realistic market data generators for backtesting.

Three generators with empirically motivated structure that GBM lacks:

  generate_garch_ohlcv         — GARCH(1,1) with Student-t innovations
                                  → volatility clustering and fat tails
  generate_regime_switching_ohlcv — 2-state Markov (bull/bear) regimes
                                  → discrete structural breaks in mu/sigma
  generate_cointegrated_pair   — two I(1) assets with a stationary spread
                                  → genuine mean-reverting pair for stat-arb

All three return DataFrames with business-day DatetimeIndex named "Date"
and columns Open/High/Low/Close/Volume that are internally consistent
(High >= max(Open, Close), Low <= min(Open, Close)).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Internal helper — build OHLCV bars from a close price array
# ---------------------------------------------------------------------------

def _build_ohlcv_from_closes(
    closes: np.ndarray,
    start_price: float,
    annual_vol_for_range: float,
    rng: np.random.Generator,
    start: str,
) -> pd.DataFrame:
    """
    Given an array of close prices, build a full OHLCV DataFrame using the
    same bar construction as generate_synthetic_ohlcv in harness/data.py.

    Open  = previous close (first bar: start_price)
    High  = max(Open, Close) + intraday half-range
    Low   = min(Open, Close) - intraday half-range
    Volume = lognormal around 80 M shares/day

    Parameters
    ----------
    closes : np.ndarray
        Array of close prices, length n_days.
    start_price : float
        Price on day 0 (used as Open of the first bar).
    annual_vol_for_range : float
        Annualised vol used only to size the intraday range (cosmetic).
    rng : np.random.Generator
        Pre-seeded numpy Generator.
    start : str
        Start date for the business-day index.

    Returns
    -------
    pd.DataFrame with columns Open/High/Low/Close/Volume, DatetimeIndex.
    """
    n = len(closes)
    dt = 1 / 252
    sigma = annual_vol_for_range

    opens = np.empty(n)
    opens[0] = start_price
    opens[1:] = closes[:-1]

    intraday_z = rng.standard_normal(n)
    half_range = closes * sigma * np.sqrt(dt) * (0.5 + 0.5 * np.abs(intraday_z))
    highs = np.maximum(opens, closes) + half_range
    lows = np.minimum(opens, closes) - half_range

    volume = rng.lognormal(mean=np.log(80_000_000), sigma=0.3, size=n).astype(int)

    dates = pd.bdate_range(start=start, periods=n)
    df = pd.DataFrame(
        {"Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": volume},
        index=dates,
    )
    df.index.name = "Date"
    return df


# ---------------------------------------------------------------------------
# Generator 1: GARCH(1,1) with Student-t innovations
# ---------------------------------------------------------------------------

def generate_garch_ohlcv(
    n_days: int = 3650,
    start: str = "2010-01-01",
    annual_drift: float = 0.07,
    annual_vol_target: float = 0.16,
    alpha: float = 0.05,
    beta: float = 0.93,
    student_df: int = 5,
    start_price: float = 100.0,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Simulate OHLCV data using a GARCH(1,1) model with Student-t innovations.

    GARCH parameters
    ----------------
    sigma2[0] = target_daily_var = (annual_vol_target**2) / 252
    omega     = target_daily_var * (1 - alpha - beta)
    sigma2[t] = omega + alpha * r[t-1]**2 + beta * sigma2[t-1]

    The innovations z[t] are drawn from a standardised Student-t distribution
    (divided by sqrt(df/(df-2))) so that E[z^2] = 1 and the unconditional
    variance is determined solely by the GARCH parameters.

    Key statistical properties
    --------------------------
    - Volatility clustering: squared returns are positively autocorrelated.
    - Fat tails: excess kurtosis > 1 (kurtosis > 4).

    Parameters
    ----------
    n_days : int
        Number of trading days.
    start : str
        Start date (ISO format), business days.
    annual_drift : float
        Annualised log-return drift.
    annual_vol_target : float
        Annualised volatility target (sets the unconditional variance).
    alpha : float
        ARCH term — must satisfy alpha + beta < 1.
    beta : float
        GARCH term — must satisfy alpha + beta < 1.
    student_df : int
        Degrees of freedom for Student-t innovations (>2 required).
    start_price : float
        Starting price.
    seed : int
        RNG seed.

    Returns
    -------
    pd.DataFrame with columns Open/High/Low/Close/Volume.
    """
    if alpha + beta >= 1.0:
        raise ValueError(
            f"GARCH requires alpha + beta < 1 for stationarity; "
            f"got alpha={alpha}, beta={beta}, sum={alpha + beta}"
        )
    if student_df <= 2:
        raise ValueError("student_df must be > 2 (need finite variance)")

    rng = np.random.default_rng(seed)

    target_daily_var = (annual_vol_target ** 2) / 252
    omega = target_daily_var * (1.0 - alpha - beta)
    daily_drift = annual_drift / 252

    # Standardisation factor so that E[z^2] = 1
    # For Student-t: Var(t_df) = df / (df - 2), so divide by sqrt(df/(df-2))
    std_factor = np.sqrt(student_df / (student_df - 2))

    # Draw raw Student-t innovations
    raw_z = rng.standard_t(df=student_df, size=n_days)
    z = raw_z / std_factor  # standardised: E[z]=0, E[z^2]=1

    # GARCH recursion
    sigma2 = np.empty(n_days)
    log_returns = np.empty(n_days)

    sigma2[0] = target_daily_var
    log_returns[0] = daily_drift + np.sqrt(sigma2[0]) * z[0]

    for t in range(1, n_days):
        sigma2[t] = omega + alpha * log_returns[t - 1] ** 2 + beta * sigma2[t - 1]
        log_returns[t] = daily_drift + np.sqrt(sigma2[t]) * z[t]

    closes = start_price * np.exp(np.cumsum(log_returns))

    return _build_ohlcv_from_closes(
        closes=closes,
        start_price=start_price,
        annual_vol_for_range=annual_vol_target,
        rng=rng,
        start=start,
    )


# ---------------------------------------------------------------------------
# Generator 2: 2-state Markov regime-switching
# ---------------------------------------------------------------------------

def generate_regime_switching_ohlcv(
    n_days: int = 3650,
    start: str = "2010-01-01",
    start_price: float = 100.0,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Simulate OHLCV data via a 2-state Markov regime-switching model.

    Regime 0 — Bull:
        daily_mu    =  0.0006
        daily_sigma =  0.008
        stay_prob   =  0.98  (expected duration ≈ 50 days)

    Regime 1 — Bear:
        daily_mu    = -0.0003
        daily_sigma =  0.018
        stay_prob   =  0.92  (expected duration ≈ 12-13 days)

    Transition: at each bar, draw U(0,1); if > stay_prob, switch regime.

    Parameters
    ----------
    n_days : int
        Number of trading days.
    start : str
        Start date (ISO format), business days.
    start_price : float
        Starting price.
    seed : int
        RNG seed.

    Returns
    -------
    pd.DataFrame with columns Open/High/Low/Close/Volume/regime.
        ``regime`` (int 0 or 1) records the TRUE latent state for each bar.
        Strategies must NOT use ``regime`` as an input — it is future-leaky
        in practice. It is provided only to evaluate regime-detection quality.
    """
    # Regime parameters
    mu = np.array([0.0006, -0.0003])
    sigma = np.array([0.008, 0.018])
    stay_prob = np.array([0.98, 0.92])

    rng = np.random.default_rng(seed)

    regimes = np.empty(n_days, dtype=int)
    log_returns = np.empty(n_days)

    current_regime = 0  # start in bull
    for t in range(n_days):
        regimes[t] = current_regime
        log_returns[t] = mu[current_regime] + sigma[current_regime] * rng.standard_normal()
        # Transition
        if rng.uniform() > stay_prob[current_regime]:
            current_regime = 1 - current_regime  # flip

    closes = start_price * np.exp(np.cumsum(log_returns))

    # Use bear sigma as the range basis (conservative / more visible bars)
    df = _build_ohlcv_from_closes(
        closes=closes,
        start_price=start_price,
        annual_vol_for_range=sigma[1] * np.sqrt(252),
        rng=rng,
        start=start,
    )
    df["regime"] = regimes
    return df


# ---------------------------------------------------------------------------
# Generator 3: Cointegrated pair
# ---------------------------------------------------------------------------

def generate_cointegrated_pair(
    n_days: int = 3650,
    start: str = "2010-01-01",
    beta: float = 0.5,
    noise_sigma: float = 0.005,
    common_sigma: float = 0.010,
    start_price: float = 100.0,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Simulate a cointegrated pair (A, B) using a common I(1) factor.

    Construction
    ------------
    X_t  : common I(1) random walk, X_0=0, shocks ~ N(0, common_sigma)
    eps_A: AR(1) stationary process with rho=0.85 — idiosyncratic component of A
    eps_B: AR(1) stationary process with rho=0.85 — idiosyncratic component of B

    The spread S_t = log_A_t - beta * log_B_t is a linear combination of
    eps_A and eps_B, both of which are stationary AR(1). Their linear
    combination is therefore also stationary and mean-reverting (positive
    lag-1 autocorrelation), making the spread tradeable by a stat-arb strategy.

    log_price_A = log(start_price) + X_t + eps_A_t   → I(1), non-stationary
    log_price_B = log(start_price) + (1/beta)*X_t + eps_B_t → I(1), non-stationary

    Spread  S_t = log_price_A - beta * log_price_B
                = eps_A_t - beta * eps_B_t            → I(0), STATIONARY + mean-reverting

    Parameters
    ----------
    n_days : int
        Number of trading days.
    start : str
        Start date (ISO format), business days.
    beta : float
        Cointegration coefficient. Spread = log(A) - beta * log(B).
    noise_sigma : float
        Innovation standard deviation of each asset's idiosyncratic AR(1) process.
    common_sigma : float
        Daily standard deviation of the common I(1) factor shocks.
    start_price : float
        Starting price for both assets.
    seed : int
        RNG seed.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (df_A, df_B) — each is a full OHLCV DataFrame.
    """
    # AR(1) persistence — strong enough to give clearly positive lag-1 AC in spread
    ar_rho = 0.85

    rng = np.random.default_rng(seed)

    # Common I(1) factor — cumsum of iid shocks
    common_shocks = rng.normal(0.0, common_sigma, size=n_days)
    X = np.cumsum(common_shocks)  # X[0] = common_shocks[0], starts as 1 step

    # Stationary AR(1) idiosyncratic components
    # eps[t] = rho * eps[t-1] + innovation, innovation ~ N(0, noise_sigma)
    innov_A = rng.normal(0.0, noise_sigma, size=n_days)
    innov_B = rng.normal(0.0, noise_sigma, size=n_days)

    eps_A = np.empty(n_days)
    eps_B = np.empty(n_days)
    eps_A[0] = innov_A[0]
    eps_B[0] = innov_B[0]
    for t in range(1, n_days):
        eps_A[t] = ar_rho * eps_A[t - 1] + innov_A[t]
        eps_B[t] = ar_rho * eps_B[t - 1] + innov_B[t]

    log_A = np.log(start_price) + X + eps_A
    log_B = np.log(start_price) + (1.0 / beta) * X + eps_B

    closes_A = np.exp(log_A)
    closes_B = np.exp(log_B)

    annual_vol = common_sigma * np.sqrt(252)

    df_A = _build_ohlcv_from_closes(
        closes=closes_A,
        start_price=start_price,
        annual_vol_for_range=annual_vol,
        rng=rng,
        start=start,
    )
    df_B = _build_ohlcv_from_closes(
        closes=closes_B,
        start_price=start_price,
        annual_vol_for_range=annual_vol,
        rng=rng,
        start=start,
    )
    return df_A, df_B
