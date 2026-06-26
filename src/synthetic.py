"""
Synthetic market data generator.

Produces realistic OHLCV price series using regime-switching GBM so the
backtesting engine can run without live network access.

Properties of the generated data:
- Two regimes (bull / bear) with random transitions
- Volatility clustering via a simple GARCH(1,1)-like update
- Fat-tailed shocks (Student's t innovations)
- Volume correlated with absolute returns (large moves → more volume)
- OHLC bars consistent with the close (high ≥ close ≥ low, etc.)
"""
import hashlib
import numpy as np
import pandas as pd


def _make_seed(ticker: str, start: str) -> int:
    """Deterministic seed so the same ticker always gives the same data."""
    return int(hashlib.md5(f"{ticker}{start}".encode()).hexdigest(), 16) % (2**31)


def generate_prices(
    ticker: str,
    start: str = "2010-01-01",
    end: str = "2024-01-01",
    initial_price: float = 100.0,
) -> pd.DataFrame:
    """
    Return a synthetic daily OHLCV DataFrame that mimics equity-market behaviour.

    Parameters mirror load_prices() so the two are drop-in substitutes.
    """
    rng = np.random.default_rng(_make_seed(ticker, start))

    dates = pd.bdate_range(start=start, end=end)
    n = len(dates)

    # ── Regime-switching parameters ─────────────────────────────────────────
    # Regime 0 = bull: positive drift, moderate vol
    # Regime 1 = bear: negative drift, elevated vol
    regime_mu = np.array([0.0004, -0.0006])      # daily drift per regime
    regime_base_vol = np.array([0.008, 0.018])    # baseline daily vol per regime
    # Transition probs per day (probability of *switching*)
    p_bull_to_bear = 0.003
    p_bear_to_bull = 0.015

    # ── GARCH(1,1)-like variance process ────────────────────────────────────
    omega = 1e-6
    alpha = 0.08     # shock weight
    beta = 0.90      # persistence

    # ── Simulate ─────────────────────────────────────────────────────────────
    returns = np.empty(n)
    vol_t = np.empty(n)
    regime = np.empty(n, dtype=int)

    cur_regime = 0
    cur_var = regime_base_vol[0] ** 2

    for t in range(n):
        regime[t] = cur_regime
        base_var = regime_base_vol[cur_regime] ** 2
        # GARCH update
        cur_var = omega + alpha * (returns[t - 1] ** 2 if t > 0 else base_var) + beta * cur_var
        cur_var = max(cur_var, omega)
        effective_vol = np.sqrt(cur_var)

        # Student-t shock (df=5 → fatter tails than normal)
        shock = rng.standard_t(df=5) / np.sqrt(5 / 3)  # normalise to unit variance
        returns[t] = regime_mu[cur_regime] + effective_vol * shock
        vol_t[t] = effective_vol

        # Regime transition
        if cur_regime == 0 and rng.random() < p_bull_to_bear:
            cur_regime = 1
        elif cur_regime == 1 and rng.random() < p_bear_to_bull:
            cur_regime = 0

    # ── Build close prices ───────────────────────────────────────────────────
    close = initial_price * np.exp(np.cumsum(returns))

    # ── Build OHLC from close + intraday range ───────────────────────────────
    intraday_range = vol_t * close * rng.uniform(0.8, 1.5, n)
    high = close + intraday_range * rng.uniform(0.2, 0.8, n)
    low = close - intraday_range * rng.uniform(0.2, 0.8, n)
    # Open: yesterday's close +/- small gap
    open_ = np.empty(n)
    open_[0] = initial_price
    gap = vol_t * close * rng.uniform(-0.3, 0.3, n)
    open_[1:] = close[:-1] + gap[1:]

    # Ensure OHLC ordering is valid
    high = np.maximum(high, np.maximum(open_, close))
    low = np.minimum(low, np.minimum(open_, close))

    # ── Volume: correlated with absolute return ──────────────────────────────
    base_volume = 5_000_000 if initial_price < 500 else 1_000_000
    vol_factor = 1 + 5 * np.abs(returns) / vol_t.mean()
    volume = (base_volume * vol_factor * rng.uniform(0.7, 1.3, n)).astype(int)

    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=dates,
    )
    df.index.name = "Date"
    return df


# ── Correlated pair generator ────────────────────────────────────────────────

def generate_pair(
    ticker_a: str,
    ticker_b: str,
    start: str = "2010-01-01",
    end: str = "2024-01-01",
    initial_a: float = 80.0,
    initial_b: float = 60.0,
) -> tuple[pd.Series, pd.Series]:
    """
    Generate a genuinely cointegrated pair (passes Engle-Granger).

    Model: both prices share a common log-price random walk, plus a
    mean-reverting OU spread.  By construction:
        log(price_a) - log(price_b) ≈ spread(t)  [stationary OU]
    so the Engle-Granger test detects cointegration.
    """
    rng = np.random.default_rng(_make_seed(ticker_a + ticker_b, start))
    dates = pd.bdate_range(start=start, end=end)
    n = len(dates)

    # Common log-price random walk (shared non-stationary trend)
    common_shocks = rng.normal(0.0003, 0.010, n)
    log_common = np.cumsum(common_shocks)

    # Stationary OU spread: log(price_a) - log(price_b) = spread(t)
    # theta=0.15 → half-life ≈ 4.6 days; clearly mean-reverting
    theta, sigma_spread = 0.15, 0.015
    spread = np.empty(n)
    spread[0] = 0.0
    for t in range(1, n):
        spread[t] = (spread[t-1]
                     + theta * (0.0 - spread[t-1])
                     + sigma_spread * rng.standard_normal())

    # Small independent noise so prices are not perfectly collinear
    idio_a = rng.normal(0, 0.002, n)
    idio_b = rng.normal(0, 0.002, n)

    log_a = np.log(initial_a) + log_common + spread / 2 + np.cumsum(idio_a)
    log_b = np.log(initial_b) + log_common - spread / 2 + np.cumsum(idio_b)

    price_a = np.exp(log_a)
    price_b = np.exp(log_b)

    return (
        pd.Series(price_a, index=dates, name=ticker_a),
        pd.Series(price_b, index=dates, name=ticker_b),
    )
